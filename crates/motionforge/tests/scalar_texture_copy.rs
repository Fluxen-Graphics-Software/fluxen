#![cfg(feature = "wgpu")]

use motionforge::graph::{Executor, Pass, RenderGraph, SubmissionStatus, TextureCopyNode};
use motionforge::wgpu::WgpuBackend;
use motionforge::{
    AlphaMode, ColorMetadata, ColorSpace, Extent, FrameDesc, PixelFormat, ResourceDimension,
    TextureDesc, TextureUsage, Timestamp,
};

fn descriptor(width: u32, height: u32, format: PixelFormat) -> TextureDesc {
    TextureDesc {
        dimension: ResourceDimension::D2,
        extent: Extent::new_2d(width, height),
        format,
        usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
        mip_levels: 1,
        array_layers: 1,
    }
}

fn scalar_payload(format: PixelFormat, pixels: usize) -> Vec<u8> {
    match format {
        PixelFormat::R16Float => (0..pixels)
            .flat_map(|index| {
                let words = [0x0000_u16, 0x3c00, 0xc000, 0x4300, 0xbc00];
                words[index % words.len()].to_le_bytes()
            })
            .collect(),
        PixelFormat::R32Float => (0..pixels)
            .flat_map(|index| {
                let samples = [0.0_f32, 1.0, -2.0, 3.5, -1.0];
                samples[index % samples.len()].to_le_bytes()
            })
            .collect(),
        _ => panic!("fixture requires scalar float format"),
    }
}

fn backend_or_skip(test_name: &str) -> Option<WgpuBackend> {
    match WgpuBackend::new() {
        Ok(backend) => Some(backend),
        Err(error) if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") => {
            eprintln!("SKIP {test_name}: no wgpu adapter: {error}");
            None
        }
        Err(error) => {
            panic!("MOTIONFORGE_REQUIRE_GPU=1 but {test_name} could not initialize: {error}")
        }
    }
}

fn execute_copy(
    width: u32,
    height: u32,
    format: PixelFormat,
    pixels: &[u8],
) -> Option<(Vec<u8>, Vec<u8>)> {
    let backend = backend_or_skip("scalar texture upload/copy/readback oracle")?;
    let source_descriptor = descriptor(width, height, format);
    let mut graph = RenderGraph::new();
    let source = graph.import_texture(source_descriptor).unwrap();
    graph.add_upload(source, pixels.to_vec()).unwrap();
    let copied = graph
        .attach(TextureCopyNode::new(source))
        .expect("compatible scalar texture copy should attach");
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: source_descriptor,
        color: ColorMetadata {
            color_space: ColorSpace::Linear,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };

    let mut executor = Executor::new(backend);
    let mut submission = executor.execute(&frame, &plan).unwrap();
    let mut source_ticket = executor
        .backend_mut()
        .begin_readback_for_submission(&submission, source, width, height)
        .unwrap();
    let mut copied_ticket = executor
        .backend_mut()
        .begin_readback_for_submission(&submission, copied, width, height)
        .unwrap();
    let source_output = loop {
        if let Some(bytes) = executor
            .backend_mut()
            .poll_readback(&mut source_ticket)
            .unwrap()
        {
            break bytes;
        }
        std::thread::yield_now();
    };
    let copied_output = loop {
        if let Some(bytes) = executor
            .backend_mut()
            .poll_readback(&mut copied_ticket)
            .unwrap()
        {
            break bytes;
        }
        std::thread::yield_now();
    };
    assert_eq!(
        executor.poll_submission(&mut submission).unwrap(),
        SubmissionStatus::Ready
    );
    Some((source_output, copied_output))
}

#[test]
fn scalar_copy_node_declares_native_resource_copy_and_dependency_closure() {
    let source_descriptor = descriptor(17, 9, PixelFormat::R32Float);
    let mut graph = RenderGraph::new();
    let source = graph.import_texture(source_descriptor).unwrap();
    let unrelated = graph
        .import_texture(descriptor(1, 1, PixelFormat::R16Float))
        .unwrap();
    graph.add_upload(source, vec![0; 17 * 9 * 4]).unwrap();
    graph.add_upload(unrelated, vec![0; 2]).unwrap();
    let copied = graph.attach(TextureCopyNode::new(source)).unwrap();
    assert_ne!(
        source, copied,
        "a materialized copy owns a distinct graph texture"
    );

    let full_plan = graph.finish().unwrap();
    assert_eq!(
        full_plan
            .textures()
            .iter()
            .find(|resource| resource.id == source)
            .map(|resource| resource.desc),
        Some(source_descriptor)
    );
    assert_eq!(
        full_plan
            .textures()
            .iter()
            .find(|resource| resource.id == copied)
            .map(|resource| resource.desc),
        Some(source_descriptor)
    );
    assert!(matches!(
        full_plan.passes().last(),
        Some(Pass::CopyTexture { source: actual_source, destination })
            if *actual_source == source && *destination == copied
    ));

    let (selected_plan, _) = full_plan.optimize_for(copied).unwrap();
    assert_eq!(selected_plan.passes().len(), 2);
    assert!(
        !selected_plan
            .passes()
            .iter()
            .any(|pass| matches!(pass, Pass::Upload { texture, .. } if *texture == unrelated))
    );
}

#[test]
fn scalar_texture_copy_preserves_values_and_source_for_tiny_and_partial_workgroups() {
    for format in [PixelFormat::R16Float, PixelFormat::R32Float] {
        for (width, height) in [(1, 1), (17, 9)] {
            let expected = scalar_payload(format, (width * height) as usize);
            let Some((source, copied)) = execute_copy(width, height, format, &expected) else {
                return;
            };
            assert_eq!(
                source, expected,
                "source upload changed for {format:?} {width}x{height}"
            );
            assert_eq!(
                copied, expected,
                "copy changed values for {format:?} {width}x{height}"
            );
        }
    }
}
