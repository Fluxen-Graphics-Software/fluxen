//! Shared graph bindings and diagnostics for Panorama layout readback.

use motionforge::{
    GraphOutputBatch, GraphOutputValue,
    algorithms::{PanoramaDiagnostics, PanoramaReadback},
    graph::{OutputBinding, OutputResource},
    prelude::BufferRange,
};

use crate::graph_build::PanoramaLayoutOutput;

/// Selects the GPU status header and every ordered input placement.
pub(crate) fn layout_binding(layout: &PanoramaLayoutOutput) -> Result<OutputBinding, String> {
    let count = u64::try_from(layout.input_labels.len())
        .map_err(|_| "Panorama input count overflow".to_owned())?;
    let byte_len = count
        .checked_mul(8)
        .and_then(|placements| placements.checked_add(16))
        .ok_or_else(|| "Panorama layout size overflow".to_owned())?;
    Ok(OutputBinding::new(
        layout.binding_name.clone(),
        OutputResource::Buffer(layout.buffer),
    )
    .with_buffer_range(BufferRange::new(0, byte_len)))
}

/// Checks every required layout/status buffer and emits placements in declared input order.
pub(crate) fn validate_layout_batch(
    batch: &GraphOutputBatch,
    layouts: &[PanoramaLayoutOutput],
) -> Result<(), String> {
    for layout in layouts {
        let output = batch
            .outputs
            .iter()
            .find(|output| output.name == layout.binding_name)
            .ok_or_else(|| {
                format!(
                    "Panorama output {:?} did not return its required layout/status buffer",
                    layout.output_label
                )
            })?;
        let GraphOutputValue::Buffer(buffer) = &output.value else {
            return Err(format!(
                "Panorama output {:?} returned a non-buffer layout/status value",
                layout.output_label
            ));
        };
        let decoded = PanoramaReadback::decode_buffer(buffer.as_bytes(), layout.input_labels.len())
            .map_err(|error| {
                format!(
                    "Panorama output {:?} returned an invalid layout/status record: {error}",
                    layout.output_label
                )
            })?;
        if decoded.status != PanoramaDiagnostics::Ready {
            let inputs = layout
                .input_labels
                .iter()
                .enumerate()
                .map(|(index, label)| format!("{index}={label:?}"))
                .collect::<Vec<_>>()
                .join(", ");
            return Err(format!(
                "Panorama output {:?} failed layout validation ({:?}); ordered inputs: {inputs}",
                layout.output_label, decoded.status
            ));
        }
        let placements = decoded.placements.ok_or_else(|| {
            format!(
                "Panorama output {:?} reported Ready without placements",
                layout.output_label
            )
        })?;
        if placements.len() != layout.input_labels.len() {
            return Err(format!(
                "Panorama output {:?} returned {} placements for {} ordered inputs",
                layout.output_label,
                placements.len(),
                layout.input_labels.len()
            ));
        }
        for (label, (x, y)) in layout.input_labels.iter().zip(placements) {
            eprintln!(
                "Panorama output {:?}: input {:?} placement ({x}, {y})",
                layout.output_label, label
            );
        }
    }

    Ok(())
}
