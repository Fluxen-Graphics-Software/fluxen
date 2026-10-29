#![cfg(feature = "wgpu")]

use motionforge::{
    Extent, PixelFormat, RenderGraph, TextureDesc, TextureUsage,
    algorithms::{
        MotionVector, PanoramaError, PanoramaGridAlignment, PanoramaRegistration, PanoramaStitch,
        stitch_panorama_grid_rgba8, stitch_panorama_rgba8,
    },
};

#[test]
fn panorama_registration_and_stitch_are_available_through_the_facade() {
    let descriptor = TextureDesc::rgba8_2d(8, 8, TextureUsage::SAMPLED | TextureUsage::COPY_DST);
    let mut registration_graph = RenderGraph::new();
    let reference = registration_graph.import_texture(descriptor).unwrap();
    let current = registration_graph.import_texture(descriptor).unwrap();
    let registration = PanoramaRegistration::new(8, 8).unwrap();
    let estimate_texture = registration
        .add_to_graph(&mut registration_graph, reference, current)
        .unwrap();
    let estimate_desc = registration_graph.texture_desc(estimate_texture).unwrap();
    assert_eq!(estimate_desc.format, PixelFormat::Rgba32Float);
    assert_eq!(estimate_desc.extent, Extent::new_2d(1, 1));
    let registration_plan = registration_graph.finish().unwrap();
    let motionforge::Pass::Compute(pack) = registration_plan
        .passes()
        .iter()
        .rev()
        .find(|pass| matches!(pass, motionforge::Pass::Compute(compute) if compute.shader.as_str() == "motionforge.panorama.peak_pack"))
        .unwrap()
    else {
        panic!("registration must end with an explicit compact control pack pass");
    };
    assert_eq!(pack.reads.len(), 2);
    assert_eq!(pack.writes, [estimate_texture]);
    assert_eq!(pack.workgroups, [1, 1, 1]);
    assert_eq!(pack.parameters.len(), 16);
    assert_eq!(&pack.parameters[..4], &8_u32.to_ne_bytes());
    assert_eq!(&pack.parameters[4..8], &8_u32.to_ne_bytes());
    assert!(registration_plan.passes().iter().any(|pass| {
        matches!(pass, motionforge::Pass::Compute(compute)
            if compute.shader.as_str() == "motionforge.phase_correlation.cross_power"
                && compute.reads.len() == 2
                && compute.writes.len() == 1
                && compute.workgroups == [1, 1, 1])
    }));

    let alignment = registration
        .decode(&peak_record(2.0, 0.0, 0.8, 0.2))
        .unwrap();
    assert_eq!(alignment.translation(), MotionVector { dx: 2, dy: 0 });

    let mut stitch_graph = RenderGraph::new();
    let reference = stitch_graph.import_texture(descriptor).unwrap();
    let current = stitch_graph.import_texture(descriptor).unwrap();
    let output = PanoramaStitch::new(2)
        .unwrap()
        .add_to_graph(&mut stitch_graph, reference, current, alignment)
        .unwrap();
    assert_eq!(output.extent, Extent::new_2d(10, 8));
    assert_eq!(output.origin, (-2, 0));
    let stitch_plan = stitch_graph.finish().unwrap();
    let motionforge::Pass::Compute(stitch) = &stitch_plan.passes()[0] else {
        panic!("pair stitch must be a declared compute pass");
    };
    assert_eq!(
        stitch.shader,
        motionforge::ShaderId::new("motionforge.panorama.stitch")
    );
    assert_eq!(stitch.reads, [reference, current]);
    assert_eq!(stitch.writes, [output.texture]);
    assert_eq!(stitch.workgroups, [1, 1, 1]);
    let expected_parameters = [8_i32, 8, 10, 8, -2, 0, -2, 0, 2, 0, 0, 0]
        .into_iter()
        .flat_map(i32::to_ne_bytes)
        .collect::<Vec<_>>();
    assert_eq!(stitch.parameters, expected_parameters);
}

#[test]
fn panorama_cpu_reference_and_typed_rejections_are_facade_visible() {
    let frame = [64_u8, 128, 192, 255].repeat(8 * 8);
    let result =
        stitch_panorama_rgba8(&frame, &frame, 8, 8, MotionVector { dx: 1, dy: 0 }, 2).unwrap();
    assert_eq!(result.extent, Extent::new_2d(9, 8));

    let registration = PanoramaRegistration::new(8, 8).unwrap();
    assert!(matches!(
        registration.decode(&peak_record(4.0, 4.0, 0.8, 0.2)),
        Err(PanoramaError::InsufficientOverlap { .. })
    ));
}

#[test]
fn panorama_grid_alignment_solves_vertical_and_horizontal_edges_and_rejects_open_cycles() {
    let horizontal = registration(-4.0, 0.0);
    let vertical = registration(0.0, -4.0);
    let alignment =
        PanoramaGridAlignment::from_2x2_edges([horizontal, vertical, vertical, horizontal])
            .unwrap();

    assert_eq!(alignment.origins(), [(0, 0), (4, 0), (0, 4), (4, 4)]);

    let inconsistent_cycle = PanoramaGridAlignment::from_2x2_edges([
        horizontal,
        vertical,
        registration(0.0, -2.0),
        horizontal,
    ]);
    assert!(matches!(
        inconsistent_cycle,
        Err(PanoramaError::InconsistentGridCycle { .. })
    ));
}

#[test]
fn panorama_grid_cpu_reference_covers_four_sources_and_blends_both_seams() {
    let width = 8_u32;
    let height = 8_u32;
    let sources = [
        solid_rgba(width as usize, height as usize, [240, 16, 16, 255]),
        solid_rgba(width as usize, height as usize, [16, 240, 16, 255]),
        solid_rgba(width as usize, height as usize, [16, 16, 240, 255]),
        solid_rgba(width as usize, height as usize, [240, 240, 16, 255]),
    ];
    let source_refs = sources.each_ref().map(Vec::as_slice);
    let alignment = PanoramaGridAlignment::from_2x2_edges([
        registration(-4.0, 0.0),
        registration(0.0, -4.0),
        registration(0.0, -4.0),
        registration(-4.0, 0.0),
    ])
    .unwrap();

    let panorama = stitch_panorama_grid_rgba8(&source_refs, width, height, alignment, 4).unwrap();

    assert_eq!(panorama.origin, (0, 0));
    assert_eq!(panorama.extent, Extent::new_2d(12, 12));
    assert_eq!(pixel(&panorama.pixels, 12, 0, 0), [240, 16, 16, 255]);
    assert_eq!(pixel(&panorama.pixels, 12, 11, 0), [16, 240, 16, 255]);
    assert_eq!(pixel(&panorama.pixels, 12, 0, 11), [16, 16, 240, 255]);
    assert_eq!(pixel(&panorama.pixels, 12, 11, 11), [240, 240, 16, 255]);

    for (x, y) in [(6, 2), (2, 6), (6, 6)] {
        let seam = pixel(&panorama.pixels, 12, x, y);
        assert!(seam[3] > 0, "grid seam at ({x}, {y}) must remain covered");
        if (x, y) == (6, 2) {
            assert!(seam[0] > 16 && seam[1] > 16 && seam[2] == 16);
        } else if (x, y) == (2, 6) {
            assert!(seam[0] > 16 && seam[1] == 16 && seam[2] > 16);
        } else {
            assert!(seam[0] > 16 && seam[1] > 16 && seam[2] > 16);
        }
    }
}

#[test]
fn panorama_grid_stitch_declares_four_sources_and_union_canvas_in_render_graph() {
    let descriptor = TextureDesc::rgba8_2d(8, 8, TextureUsage::SAMPLED | TextureUsage::COPY_DST);
    let mut graph = RenderGraph::new();
    let sources = std::array::from_fn(|_| graph.import_texture(descriptor).unwrap());
    let alignment = PanoramaGridAlignment::from_2x2_edges([
        registration(-4.0, 0.0),
        registration(0.0, -4.0),
        registration(0.0, -4.0),
        registration(-4.0, 0.0),
    ])
    .unwrap();

    let output = PanoramaStitch::new(4)
        .unwrap()
        .add_grid_to_graph(&mut graph, sources, alignment)
        .unwrap();
    let output_desc = graph.texture_desc(output.texture).unwrap();
    let plan = graph.finish().unwrap();

    assert_eq!(output.origin, (0, 0));
    assert_eq!(output.extent, Extent::new_2d(12, 12));
    assert_eq!(output_desc.extent, output.extent);
    assert_eq!(output_desc.format, PixelFormat::Rgba8);
    assert_eq!(plan.passes().len(), 1);
    let motionforge::Pass::Compute(stitch) = &plan.passes()[0] else {
        panic!("panorama grid must be one graph compute pass");
    };
    assert_eq!(
        stitch.shader,
        motionforge::ShaderId::new("motionforge.panorama.grid_stitch")
    );
    assert_eq!(stitch.reads, sources);
    assert_eq!(stitch.writes, vec![output.texture]);
    assert_eq!(stitch.workgroups, [1, 1, 1]);
    let expected_parameters = [8_i32, 8, 12, 12, 0, 0, 4, 0, 0, 0, 4, 0, 0, 4, 4, 4]
        .into_iter()
        .flat_map(i32::to_ne_bytes)
        .collect::<Vec<_>>();
    assert_eq!(stitch.parameters, expected_parameters);
}

fn registration(dx: f32, dy: f32) -> motionforge::algorithms::PanoramaAlignment {
    PanoramaRegistration::new(8, 8)
        .unwrap()
        .decode(&peak_record(dx, dy, 0.8, 0.2))
        .unwrap()
}

fn solid_rgba(width: usize, height: usize, color: [u8; 4]) -> Vec<u8> {
    color.repeat(width * height)
}

fn pixel(pixels: &[u8], width: usize, x: usize, y: usize) -> [u8; 4] {
    let offset = (y * width + x) * 4;
    pixels[offset..offset + 4].try_into().unwrap()
}

fn peak_record(dx: f32, dy: f32, peak: f32, runner_up: f32) -> [u8; 16] {
    let mut record = [0_u8; 16];
    for (index, value) in [dx, dy, peak, runner_up].into_iter().enumerate() {
        record[index * 4..index * 4 + 4].copy_from_slice(&value.to_ne_bytes());
    }
    record
}
