use motionforge::algorithms::HslThreshold;
use motionforge::graph::RenderGraph;
use motionforge::prelude::{TextureDesc, TextureUsage};

#[test]
fn hsl_threshold_declares_mask_pass_for_partial_workgroups() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(17, 3, TextureUsage::SAMPLED))
        .unwrap();
    let threshold = HslThreshold::new([350.0, 10.0], [0.5, 1.0], [0.2, 0.8]).unwrap();
    let output = threshold.add_to_graph(&mut graph, input).unwrap();
    assert_ne!(input, output);
    let plan = graph.finish().unwrap();
    let motionforge::graph::Pass::Compute(pass) = &plan.passes()[0] else {
        panic!("expected compute pass")
    };
    assert_eq!(pass.reads, [input]);
    assert_eq!(pass.writes, [output]);
    assert_eq!(pass.workgroups, [2, 1, 1]);
    assert_eq!(
        pass.shader,
        motionforge::graph::ShaderId::new("motionforge.hsl_threshold")
    );
    assert_eq!(pass.parameters.len(), 32);
    assert_eq!(&pass.parameters[8..12], &350.0_f32.to_ne_bytes());
}

#[test]
fn hsl_threshold_rejects_nonfinite_and_invalid_ranges() {
    assert!(HslThreshold::new([0.0, 360.0], [1.0, 0.0], [0.0, 1.0]).is_err());
    assert!(HslThreshold::new([f32::NAN, 10.0], [0.0, 1.0], [0.0, 1.0]).is_err());
}

#[test]
fn gpu_contour_decoder_rejects_incomplete_or_invalid_gpu_records() {
    use motionforge::algorithms::{GpuContourDecodeError, add_object_contour_edges_to_graph};
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(1, 1, TextureUsage::SAMPLED))
        .unwrap();
    let output = add_object_contour_edges_to_graph(&mut graph, input).unwrap();
    assert_eq!(output.byte_len, 3 * 4 * 4);
    assert!(matches!(
        output.decode(&[], Some(&[])),
        Err(GpuContourDecodeError::UnexpectedLabels)
    ));
    assert!(matches!(
        output.decode(&[], None),
        Err(GpuContourDecodeError::WordCount {
            expected: 12,
            actual: 0
        })
    ));
    let mut failed = vec![0; 12];
    failed[1] = 2;
    assert!(matches!(
        output.decode(&failed, None),
        Err(GpuContourDecodeError::InvalidEdgeState { slot: 0, state: 2 })
    ));
    let mut duplicate_rank = vec![0; 12];
    duplicate_rank[0..3].copy_from_slice(&[4, 0x8000_0000, 2]);
    duplicate_rank[3..6].copy_from_slice(&[4, 0x8000_0000, 2]);
    assert!(matches!(
        output.decode(&duplicate_rank, None),
        Err(GpuContourDecodeError::InvalidRing { cycle_id: 4 })
    ));
}

#[test]
fn adaptive_threshold_declares_resource_and_uniform_contract() {
    use motionforge::algorithms::GaussianAdaptiveThreshold;
    assert!(GaussianAdaptiveThreshold::new(0, 0.0).is_err());
    assert!(GaussianAdaptiveThreshold::new(16, 0.0).is_err());
    assert!(GaussianAdaptiveThreshold::new(1, f32::NAN).is_err());
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(17, 3, TextureUsage::SAMPLED))
        .unwrap();
    let output = GaussianAdaptiveThreshold::new(4, 1.0)
        .unwrap()
        .add_to_graph(&mut graph, input)
        .unwrap();
    let plan = graph.finish().unwrap();
    let motionforge::graph::Pass::Compute(pass) = &plan.passes()[0] else {
        panic!("expected compute pass")
    };
    assert_eq!(pass.reads, [input]);
    assert_eq!(pass.writes, [output]);
    assert_eq!(pass.workgroups, [2, 1, 1]);
    assert_eq!(
        pass.shader,
        motionforge::graph::ShaderId::new("motionforge.gaussian_adaptive_threshold")
    );
    assert_eq!(&pass.parameters[8..12], &4_u32.to_ne_bytes());
    assert_eq!(&pass.parameters[12..16], &1.0_f32.to_ne_bytes());
}

#[test]
fn elliptical_opening_declares_order_and_shape() {
    use motionforge::algorithms::{BinaryMorphologyConfig, MorphologyRadius, MorphologyTransform};
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(17, 3, TextureUsage::SAMPLED))
        .unwrap();
    let output = BinaryMorphologyConfig::new(128, MorphologyRadius::square(1).unwrap())
        .add_elliptical_to_graph(&mut graph, input, MorphologyTransform::Opening)
        .unwrap();
    let plan = graph.finish().unwrap();
    let motionforge::graph::Pass::Compute(first) = &plan.passes()[0] else {
        panic!("expected erode")
    };
    let motionforge::graph::Pass::Compute(second) = &plan.passes()[1] else {
        panic!("expected dilate")
    };
    assert_eq!(first.reads, [input]);
    assert_eq!(second.reads, first.writes);
    assert_eq!(second.writes, [output]);
    assert_eq!(first.workgroups, [2, 1, 1]);
    assert_eq!(&first.parameters[16..20], &1_u32.to_ne_bytes());
    assert_eq!(&second.parameters[16..20], &0_u32.to_ne_bytes());
    assert_eq!(&first.parameters[40..44], &1_u32.to_ne_bytes());
    assert_eq!(&second.parameters[40..44], &1_u32.to_ne_bytes());
}

#[cfg(feature = "scientific")]
#[test]
fn fills_holes_through_public_facade() {
    use motionforge::scientific::{BinaryMask, fill_holes};
    let mask = BinaryMask::from_bools(
        3,
        3,
        vec![true, true, true, true, false, true, true, true, true],
    )
    .unwrap();
    assert!(fill_holes(&mask).is_foreground(1, 1));
}

#[cfg(feature = "scientific")]
#[test]
fn external_contours_are_available_through_the_facade() {
    use motionforge::scientific::{BinaryMask, object_contours};
    let mask = BinaryMask::from_bools(4, 4, vec![true; 16]).unwrap();
    let contours = object_contours(&mask).unwrap();
    assert_eq!(contours.len(), 1);
    assert_eq!(contours[0].area, 9.0);
    assert_eq!(contours[0].vertices.len(), 4);
}

#[test]
fn gpu_distance_declares_two_graph_stages() {
    use motionforge::algorithms::add_object_distance_to_graph;
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(17, 3, TextureUsage::SAMPLED))
        .unwrap();
    let output = add_object_distance_to_graph(&mut graph, input).unwrap();
    let plan = graph.finish().unwrap();
    let motionforge::graph::Pass::Compute(first) = &plan.passes()[0] else {
        panic!("expected row stage")
    };
    let motionforge::graph::Pass::Compute(second) = &plan.passes()[1] else {
        panic!("expected column stage")
    };
    assert_eq!(first.reads, [input]);
    assert_eq!(second.reads, first.writes);
    assert_eq!(second.writes, [output]);
    assert_eq!(first.workgroups, [2, 1, 1]);
    assert_eq!(second.workgroups, [2, 1, 1]);
    assert_eq!(
        first.shader,
        motionforge::graph::ShaderId::new("motionforge.object_distance_rows")
    );
    assert_eq!(
        second.shader,
        motionforge::graph::ShaderId::new("motionforge.object_distance_columns")
    );
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_object_components_report_convergence_without_host_intermediate_steps() {
    use motionforge::algorithms::add_object_components_to_graph;
    use motionforge::prelude::{AlphaMode, ColorMetadata, ColorSpace, FrameDesc, Timestamp};
    use motionforge::{BufferRange, GraphSession};
    let width = 5;
    let height = 1;
    for (iterations, converged) in [(1, false), (5, true)] {
        let mut graph = RenderGraph::new();
        let desc = TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        );
        let input = graph.import_texture(desc).unwrap();
        let pixels = [
            [255, 255, 255, 255],
            [255, 255, 255, 255],
            [255, 255, 255, 255],
            [255, 255, 255, 255],
            [255, 255, 255, 255],
        ]
        .concat();
        graph.add_upload(input, pixels.clone()).unwrap();
        let output = add_object_components_to_graph(&mut graph, input, iterations).unwrap();
        let mut session =
            match GraphSession::new_buffer_output(graph, input, output, BufferRange::new(0, 24), 1)
            {
                Ok(s) => s,
                Err(error) => {
                    if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                        panic!("GPU required: {error}");
                    }
                    eprintln!("skipping GPU components: {error}");
                    return;
                }
            };
        let frame = FrameDesc {
            image: desc,
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Opaque,
            },
            timestamp: Timestamp(0.0),
            index: 0,
        };
        session.submit_buffer(frame, pixels).unwrap();
        let values = loop {
            if let Some((_, result)) = session.poll_buffer_completed().unwrap() {
                break result.into_u32s().unwrap();
            }
            std::thread::yield_now();
        };
        assert_eq!(
            values[5] == 0,
            converged,
            "incorrect convergence for {iterations} iterations: {values:?}"
        );
        if converged {
            assert_eq!(&values[..5], [1, 1, 1, 1, 1]);
        }
    }
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_marker_fallback_preserves_components_without_peaks() {
    use motionforge::algorithms::{
        add_object_components_to_graph, add_object_marker_fallback_to_graph,
    };
    use motionforge::graph::{GraphOutputs, OutputBinding, OutputResource};
    use motionforge::{
        AlphaMode, ColorMetadata, ColorSpace, FrameDesc, GraphOutputValue, GraphSession, Timestamp,
    };
    let width = 5;
    let height = 1;
    let mut graph = RenderGraph::new();
    let mask_desc = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mask = graph.import_texture(mask_desc).unwrap();
    let pixels = [
        [255, 255, 255, 255],
        [255, 255, 255, 255],
        [0, 0, 0, 255],
        [255, 255, 255, 255],
        [0, 0, 0, 255],
    ]
    .concat();
    graph.add_upload(mask, pixels.clone()).unwrap();
    let peak = graph.import_texture(mask_desc).unwrap();
    graph
        .add_upload(
            peak,
            [
                [255, 255, 255, 255],
                [0, 0, 0, 255],
                [0, 0, 0, 255],
                [0, 0, 0, 255],
                [0, 0, 0, 255],
            ]
            .concat(),
        )
        .unwrap();
    let dist = graph
        .import_texture(TextureDesc::rgba32_float_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    let values = [2.0_f32, 1.0, 0.0, 1.0, 0.0]
        .into_iter()
        .flat_map(|v| [v, 0.0, 0.0, 1.0])
        .flat_map(f32::to_ne_bytes)
        .collect();
    graph.add_upload(dist, values).unwrap();
    let labels = add_object_components_to_graph(&mut graph, mask, 5).unwrap();
    let output = add_object_marker_fallback_to_graph(&mut graph, dist, peak, labels).unwrap();
    let outputs = GraphOutputs::try_new(vec![
        OutputBinding::new("peaks", OutputResource::Texture(output)),
        OutputBinding::new("labels", OutputResource::Buffer(labels)),
    ])
    .unwrap();
    let mut session = match GraphSession::new_outputs(graph, mask, outputs, 1) {
        Ok(s) => s,
        Err(e) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("GPU required: {e}");
            }
            eprintln!("skipping marker fallback: {e}");
            return;
        }
    };
    let frame = FrameDesc {
        image: mask_desc,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    session.submit_outputs(frame, pixels).unwrap();
    let batch = loop {
        if let Some(batch) = session.poll_outputs_completed().unwrap() {
            break batch;
        }
        std::thread::yield_now();
    };
    let GraphOutputValue::Texture { pixels, .. } = &batch.outputs[0].value else {
        panic!("expected peak texture")
    };
    assert_eq!(
        *pixels,
        [
            [255, 255, 255, 255],
            [0, 0, 0, 255],
            [0, 0, 0, 255],
            [255, 255, 255, 255],
            [0, 0, 0, 255]
        ]
        .concat()
    );
    let GraphOutputValue::Buffer(labels) = &batch.outputs[1].value else {
        panic!("expected component buffer")
    };
    assert_eq!(labels.as_bytes()[20..24], 0_u32.to_ne_bytes());
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_watershed_reports_boundary_and_convergence() {
    use motionforge::algorithms::{add_object_components_to_graph, add_object_watershed_to_graph};
    use motionforge::{
        AlphaMode, BufferRange, ColorMetadata, ColorSpace, FrameDesc, GraphSession, Timestamp,
    };
    let width = 5;
    let height = 1;
    let mut graph = RenderGraph::new();
    let desc = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let foreground = graph.import_texture(desc).unwrap();
    let pixels = [255, 255, 255, 255].repeat(5);
    graph.add_upload(foreground, pixels.clone()).unwrap();
    let marker_mask = graph.import_texture(desc).unwrap();
    graph
        .add_upload(
            marker_mask,
            [
                [255, 255, 255, 255],
                [0, 0, 0, 255],
                [0, 0, 0, 255],
                [0, 0, 0, 255],
                [255, 255, 255, 255],
            ]
            .concat(),
        )
        .unwrap();
    let markers = add_object_components_to_graph(&mut graph, marker_mask, 2).unwrap();
    let output =
        add_object_watershed_to_graph(&mut graph, foreground, markers, markers, 5).unwrap();
    let mut session = match GraphSession::new_buffer_output(
        graph,
        foreground,
        output,
        BufferRange::new(0, 24),
        1,
    ) {
        Ok(s) => s,
        Err(e) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("GPU required: {e}");
            }
            eprintln!("skipping GPU watershed: {e}");
            return;
        }
    };
    let frame = FrameDesc {
        image: desc,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    session.submit_buffer(frame, pixels).unwrap();
    let values = loop {
        if let Some((_, result)) = session.poll_buffer_completed().unwrap() {
            break result.into_u32s().unwrap();
        }
        std::thread::yield_now();
    };
    assert_eq!(
        values,
        [2, 2, u32::MAX, 6, 6, 0],
        "watershed ownership, boundary or convergence mismatch"
    );
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_watershed_separates_even_width_objects() {
    use motionforge::algorithms::{add_object_components_to_graph, add_object_watershed_to_graph};
    use motionforge::{
        AlphaMode, BufferRange, ColorMetadata, ColorSpace, FrameDesc, GraphSession, Timestamp,
    };
    let width = 6;
    let height = 1;
    let mut graph = RenderGraph::new();
    let desc = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let foreground = graph.import_texture(desc).unwrap();
    let pixels = [255, 255, 255, 255].repeat(6);
    graph.add_upload(foreground, pixels.clone()).unwrap();
    let marker_mask = graph.import_texture(desc).unwrap();
    graph
        .add_upload(
            marker_mask,
            [
                [255, 255, 255, 255],
                [0, 0, 0, 255],
                [0, 0, 0, 255],
                [0, 0, 0, 255],
                [0, 0, 0, 255],
                [255, 255, 255, 255],
            ]
            .concat(),
        )
        .unwrap();
    let markers = add_object_components_to_graph(&mut graph, marker_mask, 2).unwrap();
    let output =
        add_object_watershed_to_graph(&mut graph, foreground, markers, markers, 5).unwrap();
    let mut session = match GraphSession::new_buffer_output(
        graph,
        foreground,
        output,
        BufferRange::new(0, 28),
        1,
    ) {
        Ok(s) => s,
        Err(e) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("GPU required: {e}");
            }
            eprintln!("skipping GPU watershed: {e}");
            return;
        }
    };
    let frame = FrameDesc {
        image: desc,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    session.submit_buffer(frame, pixels).unwrap();
    let values = loop {
        if let Some((_, result)) = session.poll_buffer_completed().unwrap() {
            break result.into_u32s().unwrap();
        }
        std::thread::yield_now();
    };
    assert_eq!(
        values,
        [2, 2, 2, u32::MAX, 7, 7, 0],
        "watershed ownership, boundary or convergence mismatch"
    );
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_watershed_propagates_unconverged_component_status() {
    use motionforge::algorithms::{add_object_components_to_graph, add_object_watershed_to_graph};
    use motionforge::{
        AlphaMode, BufferRange, ColorMetadata, ColorSpace, FrameDesc, GraphSession, Timestamp,
    };
    let width = 5;
    let height = 1;
    let mut graph = RenderGraph::new();
    let desc = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let foreground = graph.import_texture(desc).unwrap();
    let pixels = [255, 255, 255, 255].repeat(5);
    graph.add_upload(foreground, pixels.clone()).unwrap();
    let marker_mask = graph.import_texture(desc).unwrap();
    graph
        .add_upload(
            marker_mask,
            [
                [255, 255, 255, 255],
                [0, 0, 0, 255],
                [0, 0, 0, 255],
                [0, 0, 0, 255],
                [255, 255, 255, 255],
            ]
            .concat(),
        )
        .unwrap();
    let markers = add_object_components_to_graph(&mut graph, marker_mask, 2).unwrap();
    let components = add_object_components_to_graph(&mut graph, foreground, 1).unwrap();
    let output =
        add_object_watershed_to_graph(&mut graph, foreground, markers, components, 5).unwrap();
    let mut session = match GraphSession::new_buffer_output(
        graph,
        foreground,
        output,
        BufferRange::new(0, 24),
        1,
    ) {
        Ok(s) => s,
        Err(e) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("GPU required: {e}");
            }
            eprintln!("skipping GPU watershed: {e}");
            return;
        }
    };
    let frame = FrameDesc {
        image: desc,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    session.submit_buffer(frame, pixels).unwrap();
    let values = loop {
        if let Some((_, result)) = session.poll_buffer_completed().unwrap() {
            break result.into_u32s().unwrap();
        }
        std::thread::yield_now();
    };
    assert_eq!(
        values[5], 2,
        "unconverged foreground components must not appear successful"
    );
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_watershed_preserves_outer_foreground_extent() {
    use motionforge::algorithms::{add_object_components_to_graph, add_object_watershed_to_graph};
    use motionforge::{
        AlphaMode, BufferRange, ColorMetadata, ColorSpace, FrameDesc, GraphSession, Timestamp,
    };
    let width = 5;
    let height = 3;
    let mut graph = RenderGraph::new();
    let desc = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let foreground = graph.import_texture(desc).unwrap();
    let mut pixels = [0, 0, 0, 255].repeat(15);
    for index in [6, 7, 8] {
        pixels[index * 4..index * 4 + 4].copy_from_slice(&[255, 255, 255, 255]);
    }
    graph.add_upload(foreground, pixels.clone()).unwrap();
    let marker = graph.import_texture(desc).unwrap();
    let mut marker_pixels = [0, 0, 0, 255].repeat(15);
    marker_pixels[28..32].copy_from_slice(&[255, 255, 255, 255]);
    graph.add_upload(marker, marker_pixels).unwrap();
    let components = add_object_components_to_graph(&mut graph, foreground, 5).unwrap();
    let markers = add_object_components_to_graph(&mut graph, marker, 2).unwrap();
    let output =
        add_object_watershed_to_graph(&mut graph, foreground, markers, components, 5).unwrap();
    let mut session = match GraphSession::new_buffer_output(
        graph,
        foreground,
        output,
        BufferRange::new(0, 64),
        1,
    ) {
        Ok(s) => s,
        Err(e) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("GPU required: {e}");
            }
            eprintln!("skipping GPU watershed extent: {e}");
            return;
        }
    };
    let frame = FrameDesc {
        image: desc,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    session.submit_buffer(frame, pixels).unwrap();
    let labels = loop {
        if let Some((_, v)) = session.poll_buffer_completed().unwrap() {
            break v.into_u32s().unwrap();
        }
        std::thread::yield_now();
    };
    assert_eq!(
        &labels[6..9],
        &[9, 9, 9],
        "foreground extent should remain assigned"
    );
    assert_eq!(labels[15], 0);
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_autosplit_pipeline_separates_touching_disks() {
    use motionforge::algorithms::{
        BinaryMorphologyConfig, GaussianBlur, MorphologyRadius, MorphologyTransform,
        add_object_components_to_graph, add_object_distance_to_graph,
        add_object_marker_fallback_to_graph, add_object_peaks_to_graph,
        add_object_watershed_to_graph,
    };
    use motionforge::{
        AlphaMode, BufferRange, ColorMetadata, ColorSpace, FrameDesc, GraphSession, Timestamp,
    };
    let width = 17;
    let height = 11;
    let mut pixels = [0, 0, 0, 255].repeat((width * height) as usize);
    for y in 0..height {
        for x in 0..width {
            let inside = (x as i32 - 5).pow(2) + (y as i32 - 5).pow(2) <= 16
                || (x as i32 - 11).pow(2) + (y as i32 - 5).pow(2) <= 16;
            if inside {
                let index = ((y * width + x) * 4) as usize;
                pixels[index..index + 4].copy_from_slice(&[255, 255, 255, 255]);
            }
        }
    }
    let mut graph = RenderGraph::new();
    let desc = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let input = graph.import_texture(desc).unwrap();
    graph.add_upload(input, pixels.clone()).unwrap();
    let opened = BinaryMorphologyConfig::new(128, MorphologyRadius::square(1).unwrap())
        .add_elliptical_to_graph(&mut graph, input, MorphologyTransform::Opening)
        .unwrap();
    let distance = add_object_distance_to_graph(&mut graph, opened).unwrap();
    let peaks = add_object_peaks_to_graph(&mut graph, distance, 2).unwrap();
    let smooth = GaussianBlur::new(4, 1.0)
        .unwrap()
        .add_to_graph(&mut graph, distance)
        .unwrap();
    let components = add_object_components_to_graph(&mut graph, opened, 32).unwrap();
    let safe_peaks =
        add_object_marker_fallback_to_graph(&mut graph, smooth, peaks, components).unwrap();
    let markers = add_object_components_to_graph(&mut graph, safe_peaks, 32).unwrap();
    let output =
        add_object_watershed_to_graph(&mut graph, opened, markers, components, 32).unwrap();
    let bytes = u64::from(width * height + 1) * 4;
    let mut session = match GraphSession::new_buffer_output(
        graph,
        input,
        output,
        BufferRange::new(0, bytes),
        1,
    ) {
        Ok(s) => s,
        Err(e) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("GPU required: {e}");
            }
            eprintln!("skipping GPU autosplit: {e}");
            return;
        }
    };
    let frame = FrameDesc {
        image: desc,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    session.submit_buffer(frame, pixels).unwrap();
    let labels = loop {
        if let Some((_, v)) = session.poll_buffer_completed().unwrap() {
            break v.into_u32s().unwrap();
        }
        std::thread::yield_now();
    };
    assert_eq!(
        labels[(width * height) as usize],
        0,
        "autosplit failed to converge"
    );
    let left = labels[(5 * width + 5) as usize];
    let right = labels[(5 * width + 11) as usize];
    assert!(
        left > 1 && left != u32::MAX && right > 1 && right != u32::MAX && left != right,
        "disk centers need distinct labels: left={left}, right={right}"
    );
    assert!(
        labels.contains(&u32::MAX),
        "split must expose watershed boundary"
    );
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_hole_fill_preserves_external_background_and_reports_budget() {
    use motionforge::algorithms::add_object_fill_holes_to_graph;
    use motionforge::graph::{GraphOutputs, OutputBinding, OutputResource};
    use motionforge::{
        AlphaMode, ColorMetadata, ColorSpace, FrameDesc, GraphOutputValue, GraphSession, Timestamp,
    };
    for (iterations, converged) in [(1, false), (10, true)] {
        let width = 5;
        let height = 5;
        let mut pixels = [0, 0, 0, 255].repeat(25);
        for y in 1..4 {
            for x in 1..4 {
                if (x, y) != (2, 2) {
                    let index = (y * 5 + x) * 4;
                    pixels[index..index + 4].copy_from_slice(&[255, 255, 255, 255]);
                }
            }
        }
        let mut graph = RenderGraph::new();
        let desc = TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        );
        let input = graph.import_texture(desc).unwrap();
        graph.add_upload(input, pixels.clone()).unwrap();
        let (image, status) =
            add_object_fill_holes_to_graph(&mut graph, input, iterations).unwrap();
        let outputs = GraphOutputs::try_new(vec![
            OutputBinding::new("image", OutputResource::Texture(image)),
            OutputBinding::new("status", OutputResource::Buffer(status)),
        ])
        .unwrap();
        let mut session = match GraphSession::new_outputs(graph, input, outputs, 1) {
            Ok(s) => s,
            Err(e) => {
                if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                    panic!("GPU required: {e}");
                }
                eprintln!("skipping GPU hole fill: {e}");
                return;
            }
        };
        let frame = FrameDesc {
            image: desc,
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Opaque,
            },
            timestamp: Timestamp(0.0),
            index: 0,
        };
        session.submit_outputs(frame, pixels).unwrap();
        let batch = loop {
            if let Some(b) = session.poll_outputs_completed().unwrap() {
                break b;
            }
            std::thread::yield_now();
        };
        let GraphOutputValue::Texture { pixels, .. } = &batch.outputs[0].value else {
            panic!("expected image")
        };
        let GraphOutputValue::Buffer(status) = &batch.outputs[1].value else {
            panic!("expected status")
        };
        let labels = status.as_bytes();
        let code = u32::from_ne_bytes(labels[100..104].try_into().unwrap());
        assert_eq!(
            code == 0,
            converged,
            "unexpected convergence status: {code}"
        );
        if converged {
            assert_eq!(&pixels[48..52], &[255, 255, 255, 255]);
            assert_eq!(&pixels[0..4], &[0, 0, 0, 255]);
        } else {
            assert!(
                pixels
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .all(|p| *p == [0, 0, 0, 255]),
                "incomplete result must be visibly invalid"
            );
        }
    }
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_hole_fill_uses_four_connected_background() {
    use motionforge::algorithms::add_object_fill_holes_to_graph;
    use motionforge::graph::{GraphOutputs, OutputBinding, OutputResource};
    use motionforge::{
        AlphaMode, ColorMetadata, ColorSpace, FrameDesc, GraphOutputValue, GraphSession, Timestamp,
    };
    for (iterations, converged) in [(10, true)] {
        let width = 5;
        let height = 5;
        let mut pixels = [255, 255, 255, 255].repeat(25);
        pixels[0..4].copy_from_slice(&[0, 0, 0, 255]);
        pixels[24..28].copy_from_slice(&[0, 0, 0, 255]);
        let mut graph = RenderGraph::new();
        let desc = TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        );
        let input = graph.import_texture(desc).unwrap();
        graph.add_upload(input, pixels.clone()).unwrap();
        let (image, status) =
            add_object_fill_holes_to_graph(&mut graph, input, iterations).unwrap();
        let outputs = GraphOutputs::try_new(vec![
            OutputBinding::new("image", OutputResource::Texture(image)),
            OutputBinding::new("status", OutputResource::Buffer(status)),
        ])
        .unwrap();
        let mut session = match GraphSession::new_outputs(graph, input, outputs, 1) {
            Ok(s) => s,
            Err(e) => {
                if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                    panic!("GPU required: {e}");
                }
                eprintln!("skipping GPU hole fill: {e}");
                return;
            }
        };
        let frame = FrameDesc {
            image: desc,
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Opaque,
            },
            timestamp: Timestamp(0.0),
            index: 0,
        };
        session.submit_outputs(frame, pixels).unwrap();
        let batch = loop {
            if let Some(b) = session.poll_outputs_completed().unwrap() {
                break b;
            }
            std::thread::yield_now();
        };
        let GraphOutputValue::Texture { pixels, .. } = &batch.outputs[0].value else {
            panic!("expected image")
        };
        let GraphOutputValue::Buffer(status) = &batch.outputs[1].value else {
            panic!("expected status")
        };
        let labels = status.as_bytes();
        let code = u32::from_ne_bytes(labels[100..104].try_into().unwrap());
        assert_eq!(
            code == 0,
            converged,
            "unexpected convergence status: {code}"
        );
        if converged {
            assert_eq!(&pixels[24..28], &[255, 255, 255, 255]);
            assert_eq!(&pixels[0..4], &[0, 0, 0, 255]);
        } else {
            assert!(
                pixels
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .all(|p| *p == [0, 0, 0, 255]),
                "incomplete result must be visibly invalid"
            );
        }
    }
}

#[test]
fn gpu_object_components_rejects_unbounded_graph_budget() {
    use motionforge::algorithms::add_object_components_to_graph;
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(1, 1, TextureUsage::SAMPLED))
        .unwrap();
    assert!(
        add_object_components_to_graph(&mut graph, input, 4097).is_err(),
        "unbounded iteration budgets must be rejected"
    );
}

#[test]
fn gpu_hole_fill_invalid_budget_does_not_partially_modify_graph() {
    use motionforge::algorithms::add_object_fill_holes_to_graph;
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(1, 1, TextureUsage::SAMPLED))
        .unwrap();
    assert!(add_object_fill_holes_to_graph(&mut graph, input, 4097).is_err());
    assert!(
        graph.finish().unwrap().passes().is_empty(),
        "rejected graph operation must not leave a partial invert pass"
    );
}

#[test]
fn gpu_object_boundary_declares_graph_resource_contract() {
    use motionforge::algorithms::add_object_boundary_to_graph;
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(17, 3, TextureUsage::SAMPLED))
        .unwrap();
    let output = add_object_boundary_to_graph(&mut graph, input).unwrap();
    let plan = graph.finish().unwrap();
    let motionforge::graph::Pass::Compute(pass) = &plan.passes()[0] else {
        panic!("expected compute pass")
    };
    assert_eq!(pass.reads, [input]);
    assert_eq!(pass.writes, [output]);
    assert_eq!(pass.workgroups, [2, 1, 1]);
    assert_eq!(
        pass.shader,
        motionforge::graph::ShaderId::new("motionforge.object_boundary")
    );
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_cell_edge_contours_trace_rectangle() {
    use motionforge::algorithms::add_object_contour_edges_to_graph;
    use motionforge::{
        AlphaMode, BufferRange, ColorMetadata, ColorSpace, FrameDesc, GraphSession, Timestamp,
    };
    let mut graph = RenderGraph::new();
    let desc = TextureDesc::rgba8_2d(4, 4, TextureUsage::SAMPLED | TextureUsage::COPY_DST);
    let input = graph.import_texture(desc).unwrap();
    let pixels = [255, 255, 255, 255].repeat(16);
    graph.add_upload(input, pixels.clone()).unwrap();
    let output = add_object_contour_edges_to_graph(&mut graph, input).unwrap();
    let mut session = match GraphSession::new_buffer_output(
        graph,
        input,
        output.buffer,
        BufferRange::new(0, output.byte_len),
        1,
    ) {
        Ok(s) => s,
        Err(e) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("GPU required: {e}");
            }
            eprintln!("skipping GPU contours: {e}");
            return;
        }
    };
    let frame = FrameDesc {
        image: desc,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    session.submit_buffer(frame, pixels).unwrap();
    let words = loop {
        if let Some((_, r)) = session.poll_buffer_completed().unwrap() {
            break r.into_u32s().unwrap();
        }
        std::thread::yield_now();
    };
    let rings = output.decode(&words, None).unwrap();
    assert_eq!(rings.len(), 1);
    assert_eq!(rings[0].vertices.len(), 4);
    assert_eq!(rings[0].signed_area2, 32);
    assert_eq!(rings[0].label, None);
    for corner in [(0, 0), (4, 0), (4, 4), (0, 4)] {
        assert!(rings[0].vertices.iter().any(|p| (p.x, p.y) == corner));
    }
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_cell_edge_contours_preserve_hole_and_nested_island_cycles() {
    use motionforge::algorithms::add_object_contour_edges_to_graph;
    use motionforge::{
        AlphaMode, BufferRange, ColorMetadata, ColorSpace, FrameDesc, GraphSession, Timestamp,
    };
    let mut graph = RenderGraph::new();
    let desc = TextureDesc::rgba8_2d(11, 11, TextureUsage::SAMPLED | TextureUsage::COPY_DST);
    let input = graph.import_texture(desc).unwrap();
    let mut pixels = [0, 0, 0, 255].repeat(121);
    for y in 1..10 {
        for x in 1..10 {
            if x == 1 || x == 9 || y == 1 || y == 9 {
                let i = (y * 11 + x) * 4;
                pixels[i..i + 4].copy_from_slice(&[255, 255, 255, 255]);
            }
        }
    }
    for y in 4..7 {
        for x in 4..7 {
            let i = (y * 11 + x) * 4;
            pixels[i..i + 4].copy_from_slice(&[255, 255, 255, 255]);
        }
    }
    graph.add_upload(input, pixels.clone()).unwrap();
    let output = add_object_contour_edges_to_graph(&mut graph, input).unwrap();
    let mut session = match GraphSession::new_buffer_output(
        graph,
        input,
        output.buffer,
        BufferRange::new(0, output.byte_len),
        1,
    ) {
        Ok(s) => s,
        Err(e) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("GPU required: {e}");
            }
            eprintln!("skipping GPU contours: {e}");
            return;
        }
    };
    let frame = FrameDesc {
        image: desc,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    session.submit_buffer(frame, pixels).unwrap();
    let words = loop {
        if let Some((_, r)) = session.poll_buffer_completed().unwrap() {
            break r.into_u32s().unwrap();
        }
        std::thread::yield_now();
    };
    let rings = output.decode(&words, None).unwrap();
    assert_eq!(rings.len(), 3, "outer ring, hole ring, and nested island");
    let mut areas: Vec<_> = rings.iter().map(|ring| ring.signed_area2).collect();
    areas.sort_unstable();
    assert_eq!(areas, [-98, 18, 162]);
    assert!(rings.iter().all(|ring| ring.vertices.len() == 4));
}

#[test]
fn gpu_contours_reject_oversized_inputs_without_partial_graph() {
    use motionforge::algorithms::{
        MAX_GPU_OBJECT_CONTOUR_EDGE_PIXELS, ObjectThresholdError, add_object_contour_edges_to_graph,
    };
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(2048, 1025, TextureUsage::SAMPLED))
        .unwrap();
    assert!(matches!(
        add_object_contour_edges_to_graph(&mut graph, input),
        Err(ObjectThresholdError::ContourExtentTooLarge {
            pixels: 2_099_200,
            maximum: MAX_GPU_OBJECT_CONTOUR_EDGE_PIXELS
        })
    ));
    assert!(
        graph.finish().unwrap().passes().is_empty(),
        "oversized contour must not leave partial graph passes"
    );
}

#[test]
fn gpu_contours_accept_a_640_by_360_showcase_extent() {
    use motionforge::algorithms::add_object_contour_edges_to_graph;
    use motionforge::{
        AlphaMode, BufferRange, ColorMetadata, ColorSpace, FrameDesc, GraphSession, Timestamp,
    };
    use std::time::Instant;
    let (width, height) = (640_u32, 360_u32);
    let mut pixels = [0, 0, 0, 255].repeat((width * height) as usize);
    for y in 10..height - 10 {
        for x in 10..width - 10 {
            let index = ((y * width + x) * 4) as usize;
            pixels[index..index + 4].copy_from_slice(&[255, 255, 255, 255]);
        }
    }
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    graph.add_upload(input, pixels.clone()).unwrap();
    let output = add_object_contour_edges_to_graph(&mut graph, input).unwrap();
    assert!(output.byte_len < 128 * 1024 * 1024);
    let mut session = match GraphSession::new_buffer_output(
        graph,
        input,
        output.buffer,
        BufferRange::new(0, output.byte_len),
        1,
    ) {
        Ok(session) => session,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("GPU required: {error}");
            }
            eprintln!("skipping GPU 640x360 contour: {error}");
            return;
        }
    };
    let frame = FrameDesc {
        image: TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let start = Instant::now();
    session.submit_buffer(frame, pixels).unwrap();
    let words = loop {
        if let Some((_, readback)) = session.poll_buffer_completed().unwrap() {
            break readback.into_u32s().unwrap();
        }
        std::thread::yield_now();
    };
    let elapsed = start.elapsed();
    let active: Vec<_> = words
        .as_chunks::<3>()
        .0
        .iter()
        .filter(|r| r[1] & 0x8000_0000 != 0)
        .collect();
    assert_eq!(
        active.len(),
        4,
        "collinear boundary edges are compacted on GPU"
    );
    let cycle = 4 * (10 * width + 10);
    assert!(active.iter().all(|record| record[0] == cycle));
    let mut ranks: Vec<_> = active
        .iter()
        .map(|record| record[1] & 0x7fff_ffff)
        .collect();
    ranks.sort_unstable();
    assert_eq!(ranks, [0, 620, 960, 1580]);
    let rings = output.decode(&words, None).unwrap();
    assert_eq!(rings.len(), 1);
    assert_eq!(rings[0].vertices.len(), 4);
    assert_eq!(rings[0].signed_area2, 2 * 620 * 340);
    eprintln!(
        "GPU cell-edge 640x360 elapsed_ms={:.3} bytes={}",
        elapsed.as_secs_f64() * 1000.0,
        output.byte_len
    );
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_contours_accept_1920_by_1080_rectangle_with_bounded_edge_buffer() {
    use motionforge::algorithms::add_object_contour_edges_to_graph;
    use motionforge::{
        AlphaMode, BufferRange, ColorMetadata, ColorSpace, FrameDesc, GraphSession, Timestamp,
    };
    use std::time::Instant;
    let (width, height) = (1920_u32, 1080_u32);
    let mut pixels = [0, 0, 0, 255].repeat((width * height) as usize);
    for y in 10..height - 10 {
        for x in 10..width - 10 {
            let index = ((y * width + x) * 4) as usize;
            pixels[index..index + 4].copy_from_slice(&[255, 255, 255, 255]);
        }
    }
    let mut graph = RenderGraph::new();
    let desc = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let input = graph.import_texture(desc).unwrap();
    graph.add_upload(input, pixels.clone()).unwrap();
    let output = add_object_contour_edges_to_graph(&mut graph, input).unwrap();
    assert!(output.byte_len < 128 * 1024 * 1024);
    let mut session = match GraphSession::new_buffer_output(
        graph,
        input,
        output.buffer,
        BufferRange::new(0, output.byte_len),
        1,
    ) {
        Ok(session) => session,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("GPU required: {error}");
            }
            eprintln!("skipping GPU 1920x1080 contour: {error}");
            return;
        }
    };
    let start = Instant::now();
    session
        .submit_buffer(
            FrameDesc {
                image: desc,
                color: ColorMetadata {
                    color_space: ColorSpace::Srgb,
                    alpha_mode: AlphaMode::Opaque,
                },
                timestamp: Timestamp(0.0),
                index: 0,
            },
            pixels,
        )
        .unwrap();
    let words = loop {
        if let Some((_, readback)) = session.poll_buffer_completed().unwrap() {
            break readback.into_u32s().unwrap();
        }
        std::thread::yield_now();
    };
    let elapsed = start.elapsed();
    let rings = output.decode(&words, None).unwrap();
    assert_eq!(rings.len(), 1);
    assert_eq!(rings[0].vertices.len(), 4);
    assert_eq!(rings[0].signed_area2, 2 * 1900 * 1060);
    eprintln!(
        "GPU cell-edge 1920x1080 elapsed_ms={:.3} bytes={}",
        elapsed.as_secs_f64() * 1000.0,
        output.byte_len
    );
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_cell_edge_cycles_are_ordered_and_resolve_diagonal_saddles() {
    use motionforge::algorithms::add_object_contour_edges_to_graph;
    use motionforge::{
        AlphaMode, BufferRange, ColorMetadata, ColorSpace, FrameDesc, GraphSession, Timestamp,
    };
    let mut graph = RenderGraph::new();
    let desc = TextureDesc::rgba8_2d(2, 2, TextureUsage::SAMPLED | TextureUsage::COPY_DST);
    let input = graph.import_texture(desc).unwrap();
    let mut pixels = [0, 0, 0, 255].repeat(4);
    for index in [0, 3] {
        pixels[index * 4..index * 4 + 4].copy_from_slice(&[255, 255, 255, 255]);
    }
    graph.add_upload(input, pixels.clone()).unwrap();
    let output = add_object_contour_edges_to_graph(&mut graph, input).unwrap();
    let mut session = match GraphSession::new_buffer_output(
        graph,
        input,
        output.buffer,
        BufferRange::new(0, output.byte_len),
        1,
    ) {
        Ok(session) => session,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("GPU required: {error}");
            }
            eprintln!("skipping GPU cell-edge cycles: {error}");
            return;
        }
    };
    let frame = FrameDesc {
        image: desc,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    session.submit_buffer(frame, pixels).unwrap();
    let words = loop {
        if let Some((_, readback)) = session.poll_buffer_completed().unwrap() {
            break readback.into_u32s().unwrap();
        }
        std::thread::yield_now();
    };
    assert_eq!(words.len(), 48, "three u32 fields per edge slot");
    let records = words.as_chunks::<3>().0;
    let first: Vec<_> = records[..4]
        .iter()
        .filter(|record| record[1] & 0x8000_0000 != 0)
        .collect();
    let second: Vec<_> = records[12..16]
        .iter()
        .filter(|record| record[1] & 0x8000_0000 != 0)
        .collect();
    assert_eq!(
        first.len(),
        4,
        "first diagonal pixel has four exposed sides"
    );
    assert_eq!(
        second.len(),
        4,
        "second diagonal pixel has four exposed sides"
    );
    assert!(first.iter().all(|record| record[0] == first[0][0]));
    assert!(second.iter().all(|record| record[0] == second[0][0]));
    assert_ne!(first[0][0], second[0][0], "saddles form separate cycles");
    for cycle in [first, second] {
        let mut ranks: Vec<_> = cycle.iter().map(|record| record[1] & 0x7fff_ffff).collect();
        ranks.sort_unstable();
        assert_eq!(ranks, [0, 1, 2, 3], "cycle order is GPU assigned");
    }
    let rings = output.decode(&words, None).unwrap();
    assert_eq!(rings.len(), 2);
    assert!(rings.iter().all(|ring| ring.vertices.len() == 4));
    assert!(rings.iter().all(|ring| ring.signed_area2 == 2));
}

#[test]
fn gpu_label_contours_reject_mismatched_label_buffers_without_partial_graph() {
    use motionforge::algorithms::{ObjectThresholdError, add_object_label_contour_edges_to_graph};
    use motionforge::{BufferDesc, BufferUsage};
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(3, 2, TextureUsage::SAMPLED))
        .unwrap();
    let labels = graph
        .create_buffer(BufferDesc::new(4, BufferUsage::STORAGE))
        .unwrap();
    assert!(matches!(
        add_object_label_contour_edges_to_graph(&mut graph, input, labels),
        Err(ObjectThresholdError::InvalidRange)
    ));
    assert!(
        graph.finish().unwrap().passes().is_empty(),
        "invalid label buffer must be rejected before graph mutation"
    );
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_autosplit_produces_ordered_polygons_without_host_staging() {
    use motionforge::algorithms::{
        BinaryMorphologyConfig, GaussianBlur, MorphologyRadius, MorphologyTransform,
        add_object_components_to_graph, add_object_distance_to_graph,
        add_object_label_contour_edges_to_graph, add_object_marker_fallback_to_graph,
        add_object_peaks_to_graph, add_object_watershed_to_graph,
    };
    use motionforge::{
        AlphaMode, ColorMetadata, ColorSpace, FrameDesc, GraphOutputValue, GraphOutputs,
        GraphSession, OutputBinding, OutputResource, Timestamp,
    };
    let width = 17;
    let height = 11;
    let mut pixels = [0, 0, 0, 255].repeat((width * height) as usize);
    for y in 0..height {
        for x in 0..width {
            let inside = (x as i32 - 5).pow(2) + (y as i32 - 5).pow(2) <= 16
                || (x as i32 - 11).pow(2) + (y as i32 - 5).pow(2) <= 16;
            if inside {
                let index = ((y * width + x) * 4) as usize;
                pixels[index..index + 4].copy_from_slice(&[255, 255, 255, 255]);
            }
        }
    }
    let mut graph = RenderGraph::new();
    let desc = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let input = graph.import_texture(desc).unwrap();
    graph.add_upload(input, pixels.clone()).unwrap();
    let opened = BinaryMorphologyConfig::new(128, MorphologyRadius::square(1).unwrap())
        .add_elliptical_to_graph(&mut graph, input, MorphologyTransform::Opening)
        .unwrap();
    let distance = add_object_distance_to_graph(&mut graph, opened).unwrap();
    let peaks = add_object_peaks_to_graph(&mut graph, distance, 2).unwrap();
    let smooth = GaussianBlur::new(4, 1.0)
        .unwrap()
        .add_to_graph(&mut graph, distance)
        .unwrap();
    let components = add_object_components_to_graph(&mut graph, opened, 32).unwrap();
    let safe_peaks =
        add_object_marker_fallback_to_graph(&mut graph, smooth, peaks, components).unwrap();
    let markers = add_object_components_to_graph(&mut graph, safe_peaks, 32).unwrap();
    let output =
        add_object_watershed_to_graph(&mut graph, opened, markers, components, 32).unwrap();
    let contours = add_object_label_contour_edges_to_graph(&mut graph, opened, output).unwrap();
    let outputs = GraphOutputs::try_new(vec![
        OutputBinding::new("contours", OutputResource::Buffer(contours.buffer))
            .with_buffer_range(motionforge::BufferRange::new(0, contours.byte_len)),
        OutputBinding::new("labels", OutputResource::Buffer(output)),
    ])
    .unwrap();
    let mut session = match GraphSession::new_outputs(graph, input, outputs, 1) {
        Ok(s) => s,
        Err(e) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("GPU required: {e}");
            }
            eprintln!("skipping GPU autosplit: {e}");
            return;
        }
    };
    let frame = FrameDesc {
        image: desc,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    session.submit_outputs(frame, pixels).unwrap();
    let batch = loop {
        if let Some(batch) = session.poll_outputs_completed().unwrap() {
            break batch;
        }
        std::thread::yield_now();
    };
    let mut outputs = batch.outputs.into_iter();
    let GraphOutputValue::Buffer(edge_readback) = outputs.next().unwrap().value else {
        panic!("expected contour edge output");
    };
    let GraphOutputValue::Buffer(label_readback) = outputs.next().unwrap().value else {
        panic!("expected watershed label output");
    };
    let edges = edge_readback.into_u32s().unwrap();
    let labels = label_readback.into_u32s().unwrap();
    let rings = contours.decode(&edges, Some(&labels)).unwrap();
    assert_eq!(rings.len(), 2, "expected two GPU per-label cycles");
    let mut ring_labels: Vec<_> = rings.iter().map(|ring| ring.label.unwrap()).collect();
    ring_labels.sort_unstable();
    ring_labels.dedup();
    assert_eq!(
        ring_labels.len(),
        2,
        "each object gets a separate label ring"
    );
    assert!(rings.iter().all(|ring| ring.vertices.len() >= 4));
    assert!(rings.iter().all(|ring| ring.signed_area2 > 0));
}
