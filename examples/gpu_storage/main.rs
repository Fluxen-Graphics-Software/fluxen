use std::{fs, path::PathBuf};

use motionforge::{
    BufferBinding, BufferDesc, BufferRange, BufferUsage, ColorMetadata, ColorSpace, GraphSession,
    ImageBuffer,
    graph::{Access, MixedComputePass, RenderGraph, ShaderId},
};

const ELEMENTS: u32 = 37;
const SHADER: &str = r#"
@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> output_values: array<u32>;

@compute @workgroup_size(16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < arrayLength(&output_values)) {
        let pixel = textureLoad(input_texture, vec2<i32>(0, 0), 0);
        let base = u32(round(pixel.r * 255.0));
        output_values[id.x] = base + id.x * 3u + 1u;
    }
}
"#;

fn main() -> Result<(), String> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("gpu_storage");
    let output = root.join("output");
    fs::create_dir_all(&output).map_err(|error| error.to_string())?;

    let descriptor = ImageBuffer::rgba8(1, 1, vec![0, 0, 0, 255], color())
        .map_err(|error| error.to_string())?
        .as_frame_desc()
        .image;
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(descriptor)
        .map_err(|error| error.to_string())?;
    let buffer = graph
        .create_buffer(BufferDesc::new(
            u64::from(ELEMENTS * 4),
            BufferUsage::STORAGE | BufferUsage::COPY_SRC,
        ))
        .map_err(|error| error.to_string())?;
    graph
        .add_upload(input, vec![0, 0, 0, 255])
        .map_err(|error| error.to_string())?;
    let shader = ShaderId::new("examples.graph-session.buffer-output");
    graph
        .register_wgsl(shader.clone(), SHADER)
        .map_err(|error| error.to_string())?;
    graph
        .add_mixed_compute_pass(MixedComputePass {
            label: "texture to storage buffer".into(),
            shader,
            reads: vec![input],
            writes: vec![],
            buffer_bindings: vec![BufferBinding::storage(1, buffer, Access::Write)],
            buffer_reads: vec![],
            buffer_writes: vec![buffer],
            workgroups: [3, 1, 1],
            parameters: vec![],
        })
        .map_err(|error| error.to_string())?;

    let mut session = GraphSession::new_buffer_output(
        graph,
        input,
        buffer,
        BufferRange::new(0, u64::from(ELEMENTS * 4)),
        2,
    )
    .map_err(|error| error.to_string())?;
    let selected = session
        .buffer_output()
        .ok_or_else(|| "buffer output contract was not retained".to_string())?;
    if selected.2 != BufferRange::new(0, u64::from(ELEMENTS * 4)) {
        return Err("buffer output range changed during compilation".into());
    }

    let inputs = [(1_u64, 42_u8), (2_u64, 7_u8)];
    for (index, red) in inputs {
        let image = ImageBuffer::rgba8(1, 1, vec![red, 0, 0, 255], color())
            .map_err(|error| error.to_string())?;
        let mut frame = image.as_frame_desc();
        frame.index = index;
        session
            .submit_buffer(frame, image.pixels)
            .map_err(|error| error.to_string())?;
    }
    let completed = session
        .finish_buffer_output()
        .map_err(|error| error.to_string())?;
    if completed.len() != inputs.len() {
        return Err(format!(
            "expected {} completed frames, got {}",
            inputs.len(),
            completed.len()
        ));
    }

    let mut metrics = String::from(
        "api=GraphSession::new_buffer_output\ncapacity=2\nsubmissions=2\ncompletion_order=1,2\n",
    );
    for ((expected_index, red), (descriptor, readback)) in inputs.into_iter().zip(completed) {
        let values = readback
            .into_u32s()
            .map_err(|error| format!("buffer readback decoding failed: {error}"))?;
        let expected: Vec<u32> = (0..ELEMENTS)
            .map(|offset| u32::from(red) + offset * 3 + 1)
            .collect();
        if values != expected {
            return Err(format!(
                "GPU output for frame {expected_index} differs from CPU reference"
            ));
        }
        metrics.push_str(&format!(
            "frame_{expected_index}_index={}\nframe_{expected_index}_values={}\n",
            descriptor.index,
            values
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(",")
        ));
    }
    fs::write(output.join("metrics.txt"), metrics).map_err(|error| error.to_string())?;
    println!("verified GraphSession texture input to storage buffer output");
    Ok(())
}

fn color() -> ColorMetadata {
    ColorMetadata {
        color_space: ColorSpace::Srgb,
        alpha_mode: motionforge::AlphaMode::Opaque,
    }
}
