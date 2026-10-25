//! Demonstrate semantic image descriptors, ROI validation, memory budgets, and tile lowering.

use std::{fs, path::PathBuf};

use motionforge::{
    ImageDesc, MemoryBudget, RenderGraph, Result, Roi, TextureDesc, TextureUsage, TileGrid,
    TileShape,
};

fn main() -> Result<()> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let image = ImageDesc::rgba8_color(320, 180)
        .map_err(|error| motionforge::Error::InvalidArgument(error.to_string()))?;
    let roi = Roi::new(24, 16, 192, 128)
        .map_err(|error| motionforge::Error::InvalidArgument(error.to_string()))?
        .clipped_to(image.texture.extent)
        .ok_or_else(|| motionforge::Error::InvalidArgument("ROI is outside image".into()))?;
    let budget = MemoryBudget::new(16 * 1024 * 1024);
    budget
        .check(image.texture.byte_size().unwrap_or(0))
        .map_err(|error| motionforge::Error::InvalidArgument(error.to_string()))?;

    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(
            image.texture.extent.width,
            image.texture.extent.height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .map_err(|error| motionforge::Error::InvalidArgument(error.to_string()))?;
    let output = graph
        .create_texture(TextureDesc::rgba8_2d(
            image.texture.extent.width,
            image.texture.extent.height,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))
        .map_err(|error| motionforge::Error::InvalidArgument(error.to_string()))?;
    let plan = graph
        .finish()
        .map_err(|error| motionforge::Error::InvalidArgument(error.to_string()))?;
    let grid = TileGrid::new(image.texture.extent, TileShape::new(64, 64, 4).unwrap())
        .map_err(|error| motionforge::Error::InvalidArgument(error.to_string()))?;
    let tiles = plan
        .lower_tiles(output, grid, roi)
        .map_err(|error| motionforge::Error::InvalidArgument(error.to_string()))?;

    let report = format!(
        "image={}x{} bytes={} roi={:?} input={input:?} output={output:?} tiles={} halo={}\n",
        image.texture.extent.width,
        image.texture.extent.height,
        image.texture.byte_size().unwrap_or(0),
        roi,
        tiles.windows().len(),
        tiles.grid().shape.halo,
    );
    fs::write(root.join("descriptors/output/plan.txt"), report)
        .map_err(|error| motionforge::Error::InvalidArgument(error.to_string()))?;
    println!("wrote semantic descriptor and tile-lowering report");
    Ok(())
}
