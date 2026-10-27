//! Demonstrate the deterministic ONNX staging contract without bundling model weights.

use motionforge::ScalarType;
use motionforge::graph::{
    RenderGraph, TensorDescriptor, TensorMemory, TensorResource, TensorShape,
};
use motionforge::inference::{
    InferenceBuildError, OnnxModel, ProviderKind, ProviderPolicy, RuntimeConfig, Tensor,
    TensorLayout,
};
use std::{fs, path::PathBuf};

#[derive(Debug)]
enum ExampleError {
    Io(std::io::Error),
    Tensor(motionforge::inference::TensorError),
    Inference(motionforge::inference::InferenceError),
    Build(InferenceBuildError),
    Output(motionforge::inference::OutputLookupError),
    Graph(motionforge::GraphError),
}

impl From<std::io::Error> for ExampleError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

impl From<motionforge::inference::TensorError> for ExampleError {
    fn from(error: motionforge::inference::TensorError) -> Self {
        Self::Tensor(error)
    }
}

impl From<motionforge::inference::InferenceError> for ExampleError {
    fn from(error: motionforge::inference::InferenceError) -> Self {
        Self::Inference(error)
    }
}

impl From<InferenceBuildError> for ExampleError {
    fn from(error: InferenceBuildError) -> Self {
        Self::Build(error)
    }
}

impl From<motionforge::inference::OutputLookupError> for ExampleError {
    fn from(error: motionforge::inference::OutputLookupError) -> Self {
        Self::Output(error)
    }
}

impl From<motionforge::GraphError> for ExampleError {
    fn from(error: motionforge::GraphError) -> Self {
        Self::Graph(error)
    }
}

impl std::fmt::Display for ExampleError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(formatter, "I/O error: {error}"),
            Self::Tensor(error) => write!(formatter, "tensor error: {error}"),
            Self::Inference(error) => write!(formatter, "inference error: {error}"),
            Self::Build(error) => write!(formatter, "inference build error: {error}"),
            Self::Output(error) => write!(formatter, "inference output error: {error}"),
            Self::Graph(error) => write!(formatter, "graph error: {error}"),
        }
    }
}

fn attach_model_graph(
    model: &OnnxModel,
    descriptor: TensorDescriptor,
) -> Result<(usize, usize), ExampleError> {
    let mut graph = RenderGraph::new();
    let mut input_resource = TensorResource::new("input", descriptor.clone());
    input_resource.external = true;
    let input = graph.import_tensor(input_resource)?;
    let outputs = model
        .inference()
        .input("input", input)
        .output("probabilities", descriptor)
        .provider(ProviderPolicy::preferred(vec![
            ProviderKind::Cuda,
            ProviderKind::Cpu,
        ]))
        .attach(&mut graph)?;
    let output = outputs.tensor("probabilities")?;
    let plan = graph.finish()?;
    Ok((output.index() as usize, plan.tensors().len()))
}

impl std::error::Error for ExampleError {}

fn main() -> Result<(), ExampleError> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let output = root.join("onnx_segmentation/output");
    fs::create_dir_all(&output)?;

    let input = Tensor::f32(
        vec![1, 4, 4, 1],
        TensorLayout::NHWC,
        (0..16).map(|value| value as f32 / 15.0).collect(),
    )?;
    let runtime_input = input.to_layout(TensorLayout::NCHW)?;
    let graph_descriptor = TensorDescriptor {
        scalar: ScalarType::F32,
        shape: TensorShape::Static(vec![1, 1, 4, 4]),
        layout: motionforge::TensorLayout::NCHW,
        strides: vec![64, 64, 16, 4],
        alignment: 16,
        memory: TensorMemory::Host,
    };
    let model_path = std::env::var_os("MOTIONFORGE_ONNX_MODEL");
    let attached = match model_path {
        Some(path) => {
            let model = OnnxModel::load(path, RuntimeConfig::from_env()?)?;
            let (output, tensors) = attach_model_graph(&model, graph_descriptor.clone())?;
            Some((output, tensors, model.descriptor().name().to_owned()))
        }
        None => None,
    };
    let (graph_output, graph_tensors, model_name, execution, reason) = match attached {
        Some((output, tensors, name)) => (
            output.to_string(),
            tensors.to_string(),
            name,
            "prepared",
            "Model loaded from MOTIONFORGE_ONNX_MODEL",
        ),
        None => (
            "not-attached".into(),
            "0".into(),
            "unbundled-model-placeholder".into(),
            "skipped",
            "No model weights bundled; set MOTIONFORGE_ONNX_MODEL to execute the model-bound graph API",
        ),
    };
    let metrics = format!(
        "input_shape={:?}\nruntime_shape={:?}\ninput_layout={:?}\nruntime_layout={:?}\nprovider_policy=Preferred(Cuda,Cpu)\nmodel_name={}\ngraph_output={}\ngraph_tensors={}\nexecution={}\nreason={}\n",
        input.shape(),
        runtime_input.shape(),
        input.layout(),
        runtime_input.layout(),
        model_name,
        graph_output,
        graph_tensors,
        execution,
        reason,
    );
    fs::write(output.join("metrics.txt"), metrics)?;
    println!("onnx model-bound graph contract prepared");
    Ok(())
}
