use motionforge_algorithms::{GaussianBlur, Sobel, blur_rgba8, sobel_rgba8};
use motionforge_core::{Extent, TextureDesc, TextureUsage};
use motionforge_gpu::RenderGraph;

#[test]
fn reference_algorithms_preserve_image_shape_and_alpha() {
    let mut input = vec![0_u8; 8 * 6 * 4];
    for (index, pixel) in input.chunks_exact_mut(4).enumerate() {
        pixel[0] = (index * 11) as u8;
        pixel[1] = 80;
        pixel[2] = 160;
        pixel[3] = (index % 255) as u8;
    }

    let blur = blur_rgba8(&input, 8, 6, GaussianBlur::new(2, 1.0).unwrap()).unwrap();
    let sobel = sobel_rgba8(&input, 8, 6).unwrap();

    assert_eq!(blur.len(), input.len());
    assert_eq!(sobel.len(), input.len());
    assert_eq!(
        sobel
            .chunks_exact(4)
            .map(|pixel| pixel[3])
            .collect::<Vec<_>>(),
        input
            .chunks_exact(4)
            .map(|pixel| pixel[3])
            .collect::<Vec<_>>()
    );
}

#[test]
fn algorithms_emit_backend_neutral_graph_passes() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            31,
            19,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    GaussianBlur::new(1, 1.0)
        .unwrap()
        .add_to_graph(&mut graph, input)
        .unwrap();
    Sobel.add_to_graph(&mut graph, input).unwrap();
    let plan = graph.finish().unwrap();

    assert_eq!(plan.passes().len(), 3);
    assert_eq!(
        GaussianBlur::new(1, 1.0)
            .unwrap()
            .workgroups(Extent::new_2d(31, 19), [16, 16]),
        [2, 2, 1]
    );
}
