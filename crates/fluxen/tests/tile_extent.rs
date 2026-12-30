use fluxen::{
    graph::{
        AutoTilePolicy, BorderPolicy, ExecutionSelection, ExecutionSelectionError, RenderGraph,
        RenderPlan, Roi, TextureId, TileGrid, TileGridError, TileLoweringError, TileShape,
    },
    prelude::{TextureDesc, TextureUsage},
};

fn imported_output() -> (RenderPlan, TextureId, TextureDesc) {
    let desc = TextureDesc::rgba8_2d(8, 8, TextureUsage::SAMPLED);
    let mut graph = RenderGraph::new();
    let output = graph.import_texture(desc).unwrap();
    (graph.finish().unwrap(), output, desc)
}

#[test]
fn automatic_selection_rejects_zero_tile_dimensions_only_when_tiling_is_required() {
    let (plan, output, _) = imported_output();
    let roi = Roi::new(0, 0, 8, 8).unwrap();
    for (width, height) in [(0, 4), (4, 0)] {
        let shape = TileShape {
            width,
            height,
            halo: 0,
        };
        let mut policy = AutoTilePolicy::new(256, shape, roi, BorderPolicy::Clamp).unwrap();
        assert_eq!(
            plan.select_execution(output, policy),
            Ok(ExecutionSelection::FullFrame)
        );
        policy.max_output_bytes = 255;
        assert_eq!(
            plan.select_execution(output, policy),
            Err(ExecutionSelectionError::TileLowering(
                TileLoweringError::Grid(TileGridError::InvalidExtent)
            ))
        );
    }
}

#[test]
fn explicit_lowering_rejects_a_mutated_grid_and_preserves_valid_edge_windows() {
    let (plan, output, desc) = imported_output();
    let valid = TileGrid::new(desc.extent, TileShape::new(3, 3, 1).unwrap()).unwrap();
    let roi = Roi::new(7, 7, 2, 2).unwrap();
    let schedule = plan.lower_tiles(output, valid, roi).unwrap();
    assert_eq!(schedule.output(), output);
    assert_eq!(schedule.windows().len(), 1);
    assert_eq!(schedule.windows()[0].core, Roi::new(6, 6, 2, 2).unwrap());
    assert_eq!(schedule.windows()[0].padding, [0, 0, 1, 1]);

    for (width, height) in [(0, 3), (3, 0)] {
        let mut grid = valid;
        grid.shape.width = width;
        grid.shape.height = height;
        assert_eq!(
            plan.lower_tiles(output, grid, roi),
            Err(TileLoweringError::Grid(TileGridError::InvalidExtent))
        );
    }
}
