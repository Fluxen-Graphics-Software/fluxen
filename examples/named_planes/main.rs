//! Demonstrate named scalar graph planes and their ordered output mapping.

use std::{fs, path::PathBuf};

use motionforge::graph::{
    NamedPlane, NamedPlaneSet, OutputResource, Pass, RenderGraph, TextureCopyNode,
};
use motionforge::{Extent, PixelFormat, ResourceDimension, TextureDesc, TextureUsage};

fn main() -> Result<(), String> {
    let output_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("named_planes/output");
    fs::create_dir_all(&output_dir).map_err(|error| error.to_string())?;

    let mut graph = RenderGraph::new();
    let depth = graph
        .import_texture(scalar_texture(PixelFormat::R32Float))
        .map_err(|error| error.to_string())?;
    let confidence = graph
        .import_texture(scalar_texture(PixelFormat::R16Float))
        .map_err(|error| error.to_string())?;

    let depth_planes = NamedPlaneSet::try_new(&graph, vec![NamedPlane::new("Depth", depth)])
        .map_err(|error| error.to_string())?;
    let confidence_planes =
        NamedPlaneSet::try_new(&graph, vec![NamedPlane::new("Confidence", confidence)])
            .map_err(|error| error.to_string())?;
    let planes = NamedPlaneSet::merge([depth_planes, confidence_planes])
        .map_err(|error| error.to_string())?;
    let selected = planes
        .select("Confidence")
        .map_err(|error| error.to_string())?
        .texture;
    let outputs = planes.graph_outputs().map_err(|error| error.to_string())?;

    let mut manifest = format!(
        "extent={}x{}\n",
        planes.extent().width,
        planes.extent().height
    );
    for (index, plane) in planes.planes().iter().enumerate() {
        let descriptor = graph
            .texture_desc(plane.texture)
            .ok_or_else(|| "named plane texture disappeared from graph".to_owned())?;
        manifest.push_str(&format!(
            "plane={index} name={} texture={} format={:?}\n",
            plane.name,
            plane.texture.index(),
            descriptor.format
        ));
    }
    manifest.push_str(&format!(
        "selected={} texture={}\n",
        planes
            .select("Confidence")
            .map_err(|error| error.to_string())?
            .name,
        selected.index()
    ));
    for (index, binding) in outputs.bindings().iter().enumerate() {
        let OutputResource::Texture(texture) = binding.resource else {
            return Err("named plane output unexpectedly mapped to a buffer".into());
        };
        manifest.push_str(&format!(
            "output={index} name={} texture={}\n",
            binding.name,
            texture.index()
        ));
    }

    let copied = graph
        .attach(TextureCopyNode::new(selected))
        .map_err(|error| error.to_string())?;
    let plan = graph.finish().map_err(|error| error.to_string())?;
    let copy = plan
        .passes()
        .first()
        .ok_or_else(|| "expected one compiled texture copy pass".to_owned())?;
    if plan.passes().len() != 1
        || !matches!(copy, Pass::CopyTexture { source, destination } if *source == selected && *destination == copied)
    {
        return Err("compiled plan does not contain the selected-plane copy".into());
    }
    manifest.push_str(&format!(
        "copy=source:{} destination:{} passes:{}\n",
        selected.index(),
        copied.index(),
        plan.passes().len()
    ));
    fs::write(output_dir.join("manifest.txt"), manifest).map_err(|error| error.to_string())?;
    println!("wrote named scalar plane graph metadata manifest");
    Ok(())
}

fn scalar_texture(format: PixelFormat) -> TextureDesc {
    TextureDesc {
        dimension: ResourceDimension::D2,
        extent: Extent::new_2d(17, 9),
        format,
        usage: TextureUsage::SAMPLED | TextureUsage::COPY_SRC | TextureUsage::COPY_DST,
        mip_levels: 1,
        array_layers: 1,
    }
}
