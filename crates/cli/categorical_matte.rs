//! Immutable categorical label transport and exact fitted matte graph lowering.

use std::{collections::HashMap, fmt, fs::File, io::Read, path::Path};

use motionforge::BufferId;
use motionforge::graph::{
    Access, BlendMaskFit, BufferBinding, MixedComputePass, RenderGraph, ShaderId, TextureId,
};
use motionforge::prelude::{BufferDesc, BufferUsage, Extent, TextureDesc, TextureUsage};

use crate::filtergraph::{BlendSettings, FilterGraph};

type Result<T> = std::result::Result<T, LabelMatteError>;

#[derive(Debug)]
pub(crate) struct LabelMatteError(String);

impl fmt::Display for LabelMatteError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

impl std::error::Error for LabelMatteError {}

const LABEL_HEADER_SIZE: usize = 24;
const MAX_LABEL_BYTES: u64 = 64 * 1024 * 1024;
const MAX_LOOKUP_BYTES: u64 = 64 * 1024 * 1024;
const OUTSIDE: u32 = u32::MAX;
const SHADER: &str = "mforge.matte.label-selection";
const WGSL: &str = r"
struct Parameters {
    label_width: u32,
    width: u32,
    height: u32,
    category: u32,
};

@group(0) @binding(0) var matte: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(1) var<storage, read> labels: array<u32>;
@group(0) @binding(2) var<storage, read> indices: array<u32>;
@group(0) @binding(3) var<uniform> parameters: Parameters;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= parameters.width || id.y >= parameters.height) {
        return;
    }
    let x = indices[id.x];
    let y = indices[parameters.width + id.y];
    var alpha = 0.0;
    if (x != 0xffffffffu && y != 0xffffffffu) {
        alpha = select(0.0, 1.0, labels[y * parameters.label_width + x] == parameters.category);
    }
    textureStore(matte, vec2<i32>(id.xy), vec4<f32>(0.0, 0.0, 0.0, alpha));
}
";

pub(crate) struct LabelSource {
    extent: Extent,
    samples: Vec<u8>,
}

pub(crate) struct LabelBuffer {
    pub(crate) extent: Extent,
    samples: BufferId,
}

pub(crate) fn read_sources(graph: &FilterGraph) -> Result<Vec<(&str, LabelSource)>> {
    let mut remaining_bytes = MAX_LABEL_BYTES;
    graph
        .inputs
        .iter()
        .filter_map(|input| Some((input.label.as_str(), input.label_path()?)))
        .map(|(name, path)| {
            let source = read_label_file(Path::new(path), remaining_bytes)?;
            remaining_bytes -= source.samples.len() as u64;
            Ok((name, source))
        })
        .collect()
}

fn read_label_file(path: &Path, remaining_bytes: u64) -> Result<LabelSource> {
    let invalid =
        |detail: &str| LabelMatteError(format!("label file {}: {detail}", path.display()));
    if !path
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("mflabel"))
    {
        return Err(invalid(
            "categorical label source must have the .mflabel extension",
        ));
    }
    let metadata = path
        .metadata()
        .map_err(|error| invalid(&error.to_string()))?;
    if !metadata.is_file() {
        return Err(invalid("expected a regular .mflabel file"));
    }
    let mut file = File::open(path).map_err(|error| invalid(&error.to_string()))?;
    let file_length = file
        .metadata()
        .map_err(|error| invalid(&error.to_string()))?
        .len();
    let mut header = [0_u8; LABEL_HEADER_SIZE];
    file.read_exact(&mut header)
        .map_err(|error| invalid(&format!("could not read label header: {error}")))?;
    if &header[..8] != b"MFLABEL\0" {
        return Err(invalid("invalid MFLABEL magic"));
    }
    let words = header[8..].as_chunks::<4>().0;
    let version = u32::from_le_bytes(words[0]);
    let width = u32::from_le_bytes(words[1]);
    let height = u32::from_le_bytes(words[2]);
    let status = u32::from_le_bytes(words[3]);
    if version != 1 {
        return Err(invalid(&format!("unsupported .mflabel version {version}")));
    }
    if width == 0 || height == 0 {
        return Err(invalid("label dimensions must be nonzero"));
    }
    if status != 0 {
        return Err(invalid(&format!("watershed label status is {status}")));
    }
    let sample_bytes = (u64::from(width) * u64::from(height))
        .checked_mul(4)
        .filter(|&bytes| bytes <= remaining_bytes)
        .ok_or_else(|| {
            invalid("categorical label payload exceeds the 64 MiB combined size limit")
        })?;
    if file_length != LABEL_HEADER_SIZE as u64 + sample_bytes {
        return Err(invalid(
            "label payload length does not match its declared dimensions",
        ));
    }
    let mut samples = Vec::with_capacity(sample_bytes as usize);
    file.take(sample_bytes + 1)
        .read_to_end(&mut samples)
        .map_err(|error| invalid(&error.to_string()))?;
    if samples.len() as u64 != sample_bytes {
        return Err(invalid("label payload length changed while reading"));
    }
    Ok(LabelSource {
        extent: Extent::new_2d(width, height),
        samples,
    })
}

pub(crate) fn attach_sources<'a>(
    graph: &mut RenderGraph,
    sources: Vec<(&'a str, LabelSource)>,
) -> Result<HashMap<&'a str, LabelBuffer>> {
    sources
        .into_iter()
        .map(|(name, source)| {
            let buffer = LabelBuffer {
                extent: source.extent,
                samples: upload_words(graph, source.samples)?,
            };
            Ok((name, buffer))
        })
        .collect()
}

pub(crate) fn add_coverage(
    graph: &mut RenderGraph,
    labels: &LabelBuffer,
    output: Extent,
    settings: BlendSettings,
    category: u32,
) -> Result<TextureId> {
    let lookup = upload_words(graph, nearest_lookup(labels.extent, output, settings)?)?;
    let texture = graph
        .create_texture(TextureDesc::rgba8_2d(
            output.width,
            output.height,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))
        .map_err(graph_error)?;
    let shader = ShaderId::new(SHADER);
    graph
        .register_wgsl(shader.clone(), WGSL)
        .map_err(graph_error)?;
    graph
        .add_mixed_compute_pass(MixedComputePass {
            label: "nearest categorical matte".into(),
            shader,
            reads: vec![],
            writes: vec![texture],
            buffer_bindings: vec![
                BufferBinding::storage(1, labels.samples, Access::Read),
                BufferBinding::storage(2, lookup, Access::Read),
            ],
            buffer_reads: vec![labels.samples, lookup],
            buffer_writes: vec![],
            workgroups: [output.width.div_ceil(16), output.height.div_ceil(16), 1],
            parameters: [labels.extent.width, output.width, output.height, category]
                .into_iter()
                .flat_map(u32::to_ne_bytes)
                .collect(),
        })
        .map_err(graph_error)?;
    Ok(texture)
}

fn upload_words(graph: &mut RenderGraph, data: Vec<u8>) -> Result<BufferId> {
    let descriptor = BufferDesc::new(
        data.len() as u64,
        BufferUsage::STORAGE | BufferUsage::COPY_DST,
    )
    .with_stride(4)
    .map_err(|error| LabelMatteError(format!("invalid categorical matte buffer: {error}")))?;
    let buffer = graph.create_buffer(descriptor).map_err(graph_error)?;
    graph.add_buffer_upload(buffer, data).map_err(graph_error)?;
    Ok(buffer)
}

fn graph_error(error: motionforge::graph::GraphError) -> LabelMatteError {
    LabelMatteError(format!("categorical matte graph: {error}"))
}

fn nearest_lookup(source: Extent, output: Extent, settings: BlendSettings) -> Result<Vec<u8>> {
    let bytes = (u64::from(output.width) + u64::from(output.height)) * 4;
    if bytes > MAX_LOOKUP_BYTES || output.width == 0 || output.height == 0 {
        return Err(LabelMatteError(
            "categorical matte output dimensions exceed the supported lookup size".into(),
        ));
    }
    let scales = fit_scales(source, output, settings.mask_fit);
    let mut lookup = Vec::with_capacity(bytes as usize);
    append_axis(
        &mut lookup,
        source.width,
        output.width,
        settings.mask_x,
        scales[0],
    );
    append_axis(
        &mut lookup,
        source.height,
        output.height,
        settings.mask_y,
        scales[1],
    );
    Ok(lookup)
}

/// Resolves the exact per-axis scale as numerator/denominator pairs.
pub(crate) fn fit_scales(source: Extent, output: Extent, fit: BlendMaskFit) -> [[u32; 2]; 2] {
    let x_scale = [output.width, source.width];
    let y_scale = [output.height, source.height];
    let x_is_smaller = u64::from(output.width) * u64::from(source.height)
        <= u64::from(output.height) * u64::from(source.width);
    match fit {
        BlendMaskFit::Native => [[1, 1]; 2],
        BlendMaskFit::Stretch => [x_scale, y_scale],
        BlendMaskFit::Contain if x_is_smaller => [x_scale; 2],
        BlendMaskFit::Cover if !x_is_smaller => [x_scale; 2],
        BlendMaskFit::Contain | BlendMaskFit::Cover => [y_scale; 2],
    }
}

fn append_axis(lookup: &mut Vec<u8>, source: u32, output: u32, offset: i32, scale: [u32; 2]) {
    let [n, q] = scale.map(i128::from);
    let denominator = 2 * n;
    let source = i128::from(source);
    let origin_numerator = (1 - i128::from(output) - 2 * i128::from(offset)) * q + source * n;
    let in_bounds = 0..source * denominator;
    for position in 0..output {
        // The source coordinate uses pixel edges, so exact integer ties choose the higher index.
        let numerator = origin_numerator + 2 * i128::from(position) * q;
        let sample = if in_bounds.contains(&numerator) {
            (numerator / denominator) as u32
        } else {
            OUTSIDE
        };
        lookup.extend_from_slice(&sample.to_ne_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use motionforge::algorithms::{Blend, BlendMode};
    use motionforge::graph::{BlendNode, Pass};

    #[test]
    fn categorical_matte_plan_preserves_typed_labels_and_binds_native_blend() {
        let mut graph = RenderGraph::new();
        let extent = Extent::new_2d(17, 13);
        let image = TextureDesc::rgba8_2d(extent.width, extent.height, TextureUsage::SAMPLED);
        let background = graph.import_texture(image).unwrap();
        let foreground = graph.import_texture(image).unwrap();
        let samples = [u32::MAX - 1, u32::MAX]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        let source = LabelSource {
            extent: Extent::new_2d(2, 1),
            samples: samples.clone(),
        };
        let buffers = attach_sources(&mut graph, vec![("matte", source)]).unwrap();
        let labels = buffers["matte"].samples;
        let settings = BlendSettings::new(Blend::new(BlendMode::Normal, 1.0).unwrap());
        let matte =
            add_coverage(&mut graph, &buffers["matte"], extent, settings, u32::MAX).unwrap();
        let output = graph
            .attach(BlendNode::new(background, foreground, settings.config).with_mask(matte))
            .unwrap();
        let (plan, _) = graph.finish().unwrap().optimize_for(output).unwrap();
        let [
            Pass::BufferUpload {
                buffer: label_upload,
                data,
            },
            Pass::BufferUpload {
                buffer: lookup,
                data: indices,
            },
            Pass::MixedCompute(selector),
            Pass::Compute(blend),
        ] = plan.passes()
        else {
            panic!("expected typed label and lookup uploads, nearest selection, and Blend");
        };
        assert_eq!(*label_upload, labels);
        assert_eq!(data, &samples);
        assert_eq!(indices.len(), (17 + 13) * 4);
        let index_words = indices.as_chunks::<4>().0;
        assert_eq!(u32::from_ne_bytes(index_words[7]), 0);
        assert_eq!(u32::from_ne_bytes(index_words[8]), 1);
        assert_eq!(u32::from_ne_bytes(index_words[17]), OUTSIDE);
        assert_eq!(selector.shader.as_str(), SHADER);
        assert!(selector.reads.is_empty());
        assert_eq!(selector.buffer_reads, [labels, *lookup]);
        assert_eq!(
            selector.buffer_bindings[0],
            BufferBinding::storage(1, labels, Access::Read)
        );
        assert_eq!(
            selector.buffer_bindings[1],
            BufferBinding::storage(2, *lookup, Access::Read)
        );
        assert_eq!(selector.writes, [matte]);
        assert_eq!(selector.workgroups, [2, 1, 1]);
        assert_eq!(
            selector.parameters,
            [2, 17, 13, u32::MAX]
                .into_iter()
                .flat_map(u32::to_ne_bytes)
                .collect::<Vec<_>>()
        );
        assert_eq!(
            plan.textures()
                .iter()
                .find(|resource| resource.id == matte)
                .unwrap()
                .desc
                .extent,
            extent
        );
        assert_eq!(blend.shader.as_str(), "motionforge.blend");
        assert_eq!(blend.reads, [background, foreground, matte]);
        assert_eq!(blend.writes, [output]);
        assert_eq!(
            blend.parameters,
            settings
                .config
                .parameters_with_mask(Some((BlendMaskFit::Native, [0, 0])))
        );
    }
}
