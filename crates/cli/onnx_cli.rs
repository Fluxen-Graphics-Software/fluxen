//! Runs a model-bound ONNX graph with owned CPU tensors.

use std::{
    collections::{HashMap, HashSet},
    fs::File,
    io::Read,
    path::{Path, PathBuf},
};

use clap::Subcommand;
use motionforge::{
    ScalarType,
    graph::{
        HostTensorPayload, Pass, RenderGraph, TensorDescriptor, TensorMemory, TensorResource,
        TensorShape,
    },
    inference::{
        OnnxExternalExecutor, OnnxModel, ProviderKind, ProviderPolicy, RuntimeConfig, TensorLayout,
    },
    io::{Error, Result},
};
use serde::Serialize;

const MAX_TENSOR_BYTES: usize = 16 * 1024 * 1024;
const F32_BYTES: usize = size_of::<f32>();

#[derive(Debug, Subcommand)]
pub(crate) enum OnnxCommand {
    /// Run one CPU ONNX model with named static NHWC tensors.
    Run {
        /// Path to the ONNX model.
        #[arg(long)]
        model: PathBuf,
        /// One input binding in NAME:N,H,W,C=PATH form. PATH contains packed little-endian f32.
        #[arg(long, value_name = "NAME:N,H,W,C=PATH")]
        input: String,
        /// Output in NAME:N,H,W,C form. Repeat to select multiple outputs in order.
        #[arg(long, required = true, value_name = "NAME:N,H,W,C")]
        select: Vec<String>,
        /// New JSON destination. Declared input and output payloads must total at most 16 MiB.
        #[arg(short, long)]
        output: PathBuf,
    },
}

struct TensorSpec<'a> {
    name: &'a str,
    shape: [usize; 4],
    descriptor: TensorDescriptor,
    byte_len: usize,
}

#[derive(Serialize)]
struct TensorOutput<'a> {
    name: &'a str,
    shape: [usize; 4],
    values: Vec<f32>,
}

#[derive(Serialize)]
struct InferenceArtifact<'a> {
    outputs: Vec<TensorOutput<'a>>,
}

pub(crate) fn run(command: OnnxCommand) -> Result<()> {
    let OnnxCommand::Run {
        model,
        input,
        select,
        output,
    } = command;
    let (binding, input_path) = input
        .split_once('=')
        .filter(|(_, path)| !path.is_empty())
        .ok_or_else(|| argument_error("ONNX input must be NAME:N,H,W,C=PATH"))?;
    let input = parse_tensor(binding)?;
    let mut total_bytes = input.byte_len;
    let mut names = HashSet::new();
    let mut outputs = Vec::with_capacity(select.len());
    for selection in &select {
        let spec = parse_tensor(selection)?;
        if !names.insert(spec.name) {
            return Err(argument_error(format!(
                "duplicate ONNX output selection {:?}",
                spec.name
            )));
        }
        total_bytes = total_bytes
            .checked_add(spec.byte_len)
            .filter(|&bytes| bytes <= MAX_TENSOR_BYTES)
            .ok_or_else(|| argument_error("combined ONNX tensor payload exceeds 16 MiB"))?;
        outputs.push(spec);
    }

    let bytes = read_input(Path::new(input_path), &input)?;
    let outputs = execute(&model, input, bytes, &outputs)?;
    let mut json = serde_json::to_vec(&InferenceArtifact { outputs }).map_err(argument_error)?;
    json.push(b'\n');
    crate::run_report::write_atomic_bytes(&output, &json)?;
    Ok(())
}

fn parse_tensor(binding: &str) -> Result<TensorSpec<'_>> {
    let (name, dimensions) = binding
        .rsplit_once(':')
        .filter(|(name, _)| !name.trim().is_empty())
        .ok_or_else(|| argument_error(format!("invalid ONNX tensor binding {binding:?}")))?;
    let invalid_shape = || {
        argument_error(format!(
            "ONNX tensor {name:?} requires four positive NHWC dimensions"
        ))
    };
    let mut shape = [0; 4];
    let mut dimensions = dimensions.split(',');
    for extent in &mut shape {
        *extent = dimensions
            .next()
            .and_then(|dimension| dimension.parse::<usize>().ok())
            .filter(|&dimension| dimension > 0)
            .ok_or_else(invalid_shape)?;
    }
    if dimensions.next().is_some() {
        return Err(invalid_shape());
    }

    let mut strides = [0; 4];
    let mut byte_len = F32_BYTES;
    for (stride, extent) in strides.iter_mut().zip(shape).rev() {
        *stride = byte_len;
        byte_len = byte_len
            .checked_mul(extent)
            .filter(|&bytes| bytes <= MAX_TENSOR_BYTES)
            .ok_or_else(|| argument_error(format!("ONNX tensor {name:?} exceeds 16 MiB")))?;
    }
    let descriptor = TensorDescriptor {
        scalar: ScalarType::F32,
        shape: TensorShape::Static(shape.to_vec()),
        layout: TensorLayout::NHWC,
        strides: strides.to_vec(),
        alignment: align_of::<f32>(),
        memory: TensorMemory::Host,
    };
    Ok(TensorSpec {
        name,
        shape,
        descriptor,
        byte_len,
    })
}

fn read_input(path: &Path, spec: &TensorSpec<'_>) -> Result<Vec<u8>> {
    let limit = spec.byte_len + 1;
    let mut bytes = Vec::with_capacity(limit);
    File::open(path)?
        .take(limit as u64)
        .read_to_end(&mut bytes)?;
    if bytes.len() != spec.byte_len {
        return Err(argument_error(format!(
            "ONNX input {:?} requires exactly {} f32le bytes",
            spec.name, spec.byte_len
        )));
    }
    for (index, word) in bytes.as_chunks_mut::<F32_BYTES>().0.iter_mut().enumerate() {
        let value = f32::from_le_bytes(*word);
        if !value.is_finite() {
            return Err(argument_error(format!(
                "ONNX input {:?} has a nonfinite value at element {index}",
                spec.name
            )));
        }
        *word = value.to_ne_bytes();
    }
    Ok(bytes)
}

fn execute<'a>(
    model_path: &Path,
    input: TensorSpec<'_>,
    bytes: Vec<u8>,
    selections: &[TensorSpec<'a>],
) -> Result<Vec<TensorOutput<'a>>> {
    let mut graph = RenderGraph::new();
    let input_id = graph
        .import_tensor(TensorResource::new(input.name, input.descriptor.clone()))
        .map_err(argument_error)?;
    let payload =
        HostTensorPayload::new(input_id, input.descriptor, bytes).map_err(argument_error)?;
    let cpu = ProviderPolicy::required(ProviderKind::Cpu);
    let runtime = RuntimeConfig {
        provider_policy: cpu.clone(),
        ..RuntimeConfig::from_env().map_err(argument_error)?
    };
    let model = OnnxModel::load(model_path, runtime).map_err(argument_error)?;
    let mut operation = model.inference().input(input.name, input_id).provider(cpu);
    for selection in selections {
        operation = operation.output(selection.name, selection.descriptor.clone());
    }
    let bindings = operation.attach(&mut graph).map_err(argument_error)?;
    let plan = graph.finish().map_err(argument_error)?;
    let [Pass::ExternalInference(pass)] = plan.passes() else {
        return Err(argument_error("expected one ONNX inference pass"));
    };
    let mut executor = OnnxExternalExecutor::for_graph(model).map_err(argument_error)?;
    let (payloads, report) = executor
        .execute_host_staged_with_report(pass, &[payload])
        .map_err(argument_error)?;
    if report.decision.actual_provider != ProviderKind::Cpu || report.decision.fell_back {
        return Err(argument_error(
            "ONNX operation did not use the required CPU provider",
        ));
    }
    if payloads.len() != selections.len() {
        return Err(argument_error(
            "ONNX returned an unexpected number of output tensors",
        ));
    }
    let mut payloads = payloads
        .into_iter()
        .map(|payload| (payload.tensor(), payload))
        .collect::<HashMap<_, _>>();
    selections
        .iter()
        .map(|selection| {
            let id = bindings.tensor(selection.name).map_err(argument_error)?;
            let payload = payloads.remove(&id).ok_or_else(|| {
                argument_error(format!("ONNX output {:?} was not returned", selection.name))
            })?;
            decode_output(selection, payload)
        })
        .collect()
}

fn decode_output<'a>(
    spec: &TensorSpec<'a>,
    payload: HostTensorPayload,
) -> Result<TensorOutput<'a>> {
    if payload.descriptor() != &spec.descriptor || payload.bytes().len() != spec.byte_len {
        return Err(argument_error(format!(
            "ONNX output {:?} did not match its declared tensor descriptor",
            spec.name
        )));
    }
    let values = payload
        .bytes()
        .as_chunks::<F32_BYTES>()
        .0
        .iter()
        .map(|word| f32::from_ne_bytes(*word))
        .collect::<Vec<_>>();
    if values.iter().any(|value| !value.is_finite()) {
        return Err(argument_error(format!(
            "ONNX output {:?} contains a nonfinite f32 value",
            spec.name
        )));
    }
    Ok(TensorOutput {
        name: spec.name,
        shape: spec.shape,
        values,
    })
}

fn argument_error(message: impl std::fmt::Display) -> Error {
    Error::InvalidArgument(message.to_string())
}
