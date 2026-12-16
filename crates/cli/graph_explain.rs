//! CPU-only inspection of the logical plan selected by a graph invocation.

use std::collections::HashSet;

use serde::Serialize;
use serde_json::{Value, json};

use motionforge::graph::{BlendMaskFit, OutputBinding, OutputResource, Pass, TextureId};
use motionforge::io::{Error, FrameStream, Output, Result};
use motionforge::{BufferId, Extent};

use crate::keyframes::AnimationSet;
use crate::{
    BlendMatteBinding, GraphDocument, GraphInputSource, InputPolicy, NodeId, StillArtifact,
    all_explicit_still_inputs, build_render_graph_for_animation_with_mattes,
    filtergraph::{BlendMaskChannel, FilterGraph},
    graph_args::GraphOptions,
    graph_contains_multifocus, graph_contains_object_marker, graph_outputs_for_mapped_textures,
    open_graph_input_source, parse_input_policies, preflight_still_artifact_destinations,
    resolve_graph_destinations, resolve_vfr_end,
    run_output::{RunOutput, RunOutputGroup},
    select_still_artifact_outputs, uses_timestamp_synchronization, validate_executable_graph,
    validate_moving_graph_primary, validate_multi_input_source_policy,
    validate_synchronized_frames,
};

#[derive(Serialize)]
struct PassSummary {
    kind: &'static str,
    label: String,
    shader: Option<String>,
    workgroups: Option<[u32; 3]>,
    reads: Vec<String>,
    writes: Vec<String>,
}

#[derive(Serialize)]
struct BlendMatteSummary<'a> {
    output: &'a str,
    input: &'a str,
    source_extent: [u32; 3],
    output_extent: [u32; 3],
    fit: &'static str,
    scale: [f64; 2],
    origin: [f64; 2],
    sampling: &'static str,
    channel: &'static str,
    outside: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    label: Option<u32>,
}

fn extent_dimensions(extent: Extent) -> [u32; 3] {
    [extent.width, extent.height, extent.depth]
}

fn matte_summary<'a>(matte: &BlendMatteBinding<'a>) -> BlendMatteSummary<'a> {
    let source = matte.source_extent;
    let output = matte.output_extent;
    let settings = matte.settings;
    let [x, y] = [settings.mask_x, settings.mask_y];
    let fit = settings.mask_fit;
    let (scale, origin, sampling, channel) = if settings.mask_label.is_some() {
        let scales = crate::categorical_matte::fit_scales(source, output, fit);
        let scale = scales.map(|[n, q]| f64::from(n) / f64::from(q));
        let origin = [
            rational_origin(source.width, output.width, x, scales[0]),
            rational_origin(source.height, output.height, y, scales[1]),
        ];
        (scale, origin, "nearest", "labels")
    } else {
        let source = [source.width as f32, source.height as f32];
        let output = [output.width as f32, output.height as f32];
        let ratios = [output[0] / source[0], output[1] / source[1]];
        let scale = match fit {
            BlendMaskFit::Native => [1.0; 2],
            BlendMaskFit::Contain => [ratios[0].min(ratios[1]); 2],
            BlendMaskFit::Cover => [ratios[0].max(ratios[1]); 2],
            BlendMaskFit::Stretch => ratios,
        };
        let origin = [
            (output[0] - source[0] * scale[0]) * 0.5 + x as f32,
            (output[1] - source[1] * scale[1]) * 0.5 + y as f32,
        ];
        let channel = match settings.mask_channel {
            BlendMaskChannel::Alpha => "alpha",
            BlendMaskChannel::Gray => "gray",
        };
        (
            scale.map(f64::from),
            origin.map(f64::from),
            "bilinear",
            channel,
        )
    };
    BlendMatteSummary {
        output: matte.output_label,
        input: matte.input_label,
        source_extent: extent_dimensions(source),
        output_extent: extent_dimensions(output),
        fit: match fit {
            BlendMaskFit::Native => "native",
            BlendMaskFit::Contain => "contain",
            BlendMaskFit::Cover => "cover",
            BlendMaskFit::Stretch => "stretch",
        },
        scale,
        origin,
        sampling,
        channel,
        outside: "zero",
        label: settings.mask_label,
    }
}

fn rational_origin(source: u32, output: u32, offset: i32, scale: [u32; 2]) -> f64 {
    let [n, q] = scale.map(i128::from);
    let numerator = (i128::from(output) + 2 * i128::from(offset)) * q - i128::from(source) * n;
    numerator as f64 / (2 * q) as f64
}

fn texture(id: TextureId) -> String {
    format!("texture:{}", id.index())
}

fn buffer(id: BufferId) -> String {
    format!("buffer:{}", id.index())
}

fn textures(ids: &[TextureId]) -> Vec<String> {
    ids.iter().copied().map(texture).collect()
}

fn buffers(ids: &[BufferId]) -> Vec<String> {
    ids.iter().copied().map(buffer).collect()
}

fn pass_summary(pass: &Pass) -> PassSummary {
    let (kind, label, shader, workgroups, reads, writes) = match pass {
        Pass::Upload { texture: id, .. } => (
            "upload",
            "Upload texture",
            None,
            None,
            vec![],
            vec![texture(*id)],
        ),
        Pass::CopyTexture {
            source,
            destination,
        } => (
            "copy_texture",
            "Copy texture",
            None,
            None,
            vec![texture(*source)],
            vec![texture(*destination)],
        ),
        Pass::BufferUpload { buffer: id, .. } => (
            "upload_buffer",
            "Upload buffer",
            None,
            None,
            vec![],
            vec![buffer(*id)],
        ),
        Pass::Compute(pass) => (
            "compute",
            pass.label.as_str(),
            Some(pass.shader.as_str()),
            Some(pass.workgroups),
            textures(&pass.reads),
            textures(&pass.writes),
        ),
        Pass::MixedCompute(pass) => {
            let reads = textures(&pass.reads)
                .into_iter()
                .chain(buffers(&pass.buffer_reads))
                .collect();
            let writes = textures(&pass.writes)
                .into_iter()
                .chain(buffers(&pass.buffer_writes))
                .collect();
            (
                "mixed_compute",
                pass.label.as_str(),
                Some(pass.shader.as_str()),
                Some(pass.workgroups),
                reads,
                writes,
            )
        }
        Pass::BufferCompute(pass) => (
            "buffer_compute",
            pass.label.as_str(),
            Some(pass.shader.as_str()),
            Some(pass.workgroups),
            buffers(&pass.reads),
            buffers(&pass.writes),
        ),
        Pass::IndirectBufferCompute(pass) => {
            let mut reads = buffers(&pass.reads);
            let dispatch = buffer(pass.dispatch.buffer);
            if !reads.contains(&dispatch) {
                reads.push(dispatch);
            }
            (
                "indirect_compute",
                pass.label.as_str(),
                Some(pass.shader.as_str()),
                None,
                reads,
                buffers(&pass.writes),
            )
        }
        Pass::ExternalInference(pass) => {
            let tensor = |id: motionforge::graph::TensorId| format!("tensor:{}", id.index());
            (
                "external_inference",
                pass.label.as_str(),
                None,
                None,
                pass.inputs
                    .iter()
                    .map(|binding| tensor(binding.tensor))
                    .collect(),
                pass.outputs
                    .iter()
                    .map(|binding| tensor(binding.tensor))
                    .collect(),
            )
        }
    };
    PassSummary {
        kind,
        label: label.to_owned(),
        shader: shader.map(str::to_owned),
        workgroups,
        reads,
        writes,
    }
}

fn invalid(error: impl std::fmt::Display) -> Error {
    Error::InvalidArgument(error.to_string())
}

fn preflight_destinations(outputs: &[Output], stills: bool, staged: bool) -> Result<()> {
    if stills
        && outputs
            .iter()
            .any(|output| matches!(output, Output::Video { .. } | Output::VideoVfr { .. }))
    {
        return Err(invalid(
            "all-still graph outputs require a PNG image path or a numbered image-sequence pattern",
        ));
    }
    match outputs {
        [] => Ok(()),
        [Output::Sequence { pattern, .. }] if !staged => {
            RunOutput::preflight_shared_sequence(pattern)?;
            Ok(())
        }
        [output] => RunOutput::preflight_new_destination(output),
        _ => RunOutputGroup::preflight(outputs),
    }
}

fn destination_summary(output: &Output) -> Value {
    let (path, kind) = match output {
        Output::Image { path, .. } => (path, "image"),
        Output::Sequence { pattern, .. } => (pattern, "sequence"),
        Output::Video { path, .. } => (path, "video"),
        Output::VideoVfr { path, .. } => (path, "video_vfr"),
    };
    json!({ "path": path.to_string_lossy(), "kind": kind })
}

fn readback_summary(binding: &OutputBinding) -> Value {
    let resource = match binding.resource {
        OutputResource::Texture(id) => texture(id),
        OutputResource::Buffer(id) => buffer(id),
        _ => unreachable!("still artifact bindings select textures or buffers"),
    };
    let range = binding
        .buffer_range
        .map(|range| json!({ "offset": range.offset, "size": range.size }));
    json!({ "resource": resource, "buffer_range": range })
}

pub(crate) fn print(
    document: GraphDocument,
    graph: FilterGraph,
    animation: AnimationSet,
    options: &GraphOptions,
) -> Result<()> {
    validate_executable_graph(&graph)?;
    let typed_artifacts = graph_contains_object_marker(&graph);
    if typed_artifacts {
        if !all_explicit_still_inputs(&graph) {
            return Err(invalid(
                "Object Marker typed artifact outputs currently require an all-still graph",
            ));
        }
        if options.audio_input.is_some() || options.audio_mix.is_some() {
            return Err(invalid(
                "--audio-input and --audio-mix apply to video output only",
            ));
        }
        if options.vfr {
            return Err(invalid(
                "--vfr requires an image output from a moving video graph",
            ));
        }
        if !animation.tracks().is_empty() {
            return Err(invalid(
                "Exposure keyframe rendering cannot be combined with typed Object Marker outputs yet",
            ));
        }
        if !options.outputs.is_empty() {
            preflight_still_artifact_destinations(&graph, &options.outputs)?;
        }
    }
    let stills = crate::all_static_graph_inputs(&graph);
    let timestamp_synchronization = !stills && uses_timestamp_synchronization(&graph);
    let synchronization = if stills {
        "still"
    } else if timestamp_synchronization {
        "timestamp"
    } else {
        "lockstep"
    };
    let destinations = if typed_artifacts || (options.outputs.is_empty() && !options.vfr) {
        Vec::new()
    } else {
        resolve_graph_destinations(&graph, &options.outputs, options.vfr)?
            .into_iter()
            .map(|(_, output)| output)
            .collect::<Vec<_>>()
    };
    if !stills {
        validate_moving_graph_primary(&graph)?;
        validate_multi_input_source_policy(&graph)?;
    }
    if options.vfr
        && (stills
            || graph
                .inputs
                .first()
                .is_some_and(|primary| primary.path.contains('%')))
    {
        return Err(invalid("--vfr requires a moving video primary"));
    }
    preflight_destinations(
        &destinations,
        stills,
        stills || options.vfr || timestamp_synchronization || !animation.tracks().is_empty(),
    )?;
    let policies = parse_input_policies(&graph, &options.input_policies)?;
    let mut sources = graph
        .color_inputs()
        .map(|input| {
            open_graph_input_source(&input.path, &options.input_frame_rate, None, None).map_err(
                |error| {
                    invalid(format!(
                        "input {:?} at {:?}: {error}",
                        input.label, input.path
                    ))
                },
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let frames = sources
        .iter_mut()
        .map(crate::GraphInputSource::first_frame)
        .collect::<Result<Vec<_>>>()?;
    if !stills {
        validate_synchronized_frames(&graph, &frames, &sources, None, !timestamp_synchronization)?;
    }
    let decoded = graph
        .color_inputs()
        .zip(frames.iter().zip(&sources))
        .map(|(input, (frame, source))| {
            frame
                .as_ref()
                .or_else(|| source.resident_frame())
                .ok_or_else(|| {
                    invalid(format!("input {:?} contains no decoded frame", input.label))
                })
        })
        .collect::<Result<Vec<_>>>()?;
    let descriptors = decoded
        .iter()
        .map(|frame| frame.descriptor())
        .collect::<Result<Vec<_>>>()?;
    let mut trim_end: Option<f64> = None;
    let mut input_report = Vec::with_capacity(graph.inputs.len());
    for (index, (input, (desc, source))) in graph
        .color_inputs()
        .zip(descriptors.iter().zip(&sources))
        .enumerate()
    {
        let temporal_policy = if source.is_still() {
            "broadcast"
        } else if index == 0 {
            "primary"
        } else if timestamp_synchronization {
            let GraphInputSource::Moving(stream) = source else {
                return Err(invalid(format!(
                    "input {:?} is not a moving video source",
                    input.label
                )));
            };
            let policy = InputPolicy::for_secondary(&policies, &input.label);
            let end_pts = stream.source_end_pts_seconds();
            policy.validate_source_end(&input.label, desc.timestamp.0, end_pts)?;
            if policy == InputPolicy::Trim
                && let Some(end) = end_pts
            {
                trim_end = Some(trim_end.map_or(end, |prior| prior.min(end)));
            }
            policy.name()
        } else {
            "lockstep"
        };
        input_report.push(json!({
            "label": input.label,
            "extent": extent_dimensions(desc.image.extent),
            "format": format!("{:?}", desc.image.format),
            "color": format!("{:?}", desc.color.color_space),
            "alpha": format!("{:?}", desc.color.alpha_mode),
            "nominal_frame_rate": source.frame_rate().map(|rate| format!("{}/{}", rate.numerator(), rate.denominator())),
            "first_frame_pts_seconds": desc.timestamp.0,
            "temporal_policy": temporal_policy,
        }));
    }
    if options.vfr {
        resolve_vfr_end(&sources[0], descriptors[0].timestamp.0, trim_end)?;
    }
    let still_images = if graph_contains_multifocus(&graph) {
        if !stills {
            return Err(invalid("Multifocus requires external still-image inputs"));
        }
        Some(
            graph
                .color_inputs()
                .zip(&decoded)
                .map(|(input, frame)| Ok((input.label.clone(), frame.packed()?)))
                .collect::<Result<std::collections::HashMap<_, _>>>()?,
        )
    } else {
        None
    };
    let animations: (Vec<NodeId>, AnimationSet) = (document.node_ids().to_vec(), animation);
    let mut matte_bindings = Vec::new();
    let (render_graph, _, outputs, layouts, marker_outputs) =
        build_render_graph_for_animation_with_mattes(
            &graph,
            &descriptors,
            still_images.as_ref(),
            Some(&animations),
            Some(&mut matte_bindings),
        )?;
    for (index, input) in graph.inputs.iter().enumerate() {
        if input.label_path().is_some() {
            let descriptor = matte_bindings
                .iter()
                .find(|matte| matte.input_label == input.label)
                .ok_or_else(|| {
                    invalid(format!(
                        "label input {:?} has no lowered matte",
                        input.label
                    ))
                })?;
            input_report.insert(
                index,
                json!({
                    "label": input.label,
                    "extent": extent_dimensions(descriptor.source_extent),
                    "format": "U32",
                    "source_kind": "categorical_labels",
                    "temporal_policy": "static",
                }),
            );
        }
    }
    if !animations.1.tracks().is_empty() {
        crate::bind_animation_parameters(
            &render_graph,
            &graph,
            &animations.0,
            &outputs,
            &animations.1,
        )?;
    }
    let labels = graph
        .outputs
        .iter()
        .map(|output| output.label.clone())
        .collect::<Vec<_>>();
    let (bindings, output_report) = if typed_artifacts {
        let selection = select_still_artifact_outputs(
            &graph,
            &render_graph,
            &outputs,
            &layouts,
            &marker_outputs,
        )?;
        let lookup = |name| {
            selection
                .outputs
                .bindings()
                .iter()
                .find(|binding| binding.name == name)
                .expect("selected still artifact references a generated binding")
        };
        let output_report =
            labels
                .iter()
                .zip(&selection.requested)
                .enumerate()
                .map(|(index, (label, (name, artifact)))| {
                    let (kind, dependencies) = match artifact {
                        StillArtifact::Png => ("image", Vec::new()),
                        StillArtifact::Labels(_) => ("labels", Vec::new()),
                        StillArtifact::Contours { labels_binding, .. } => (
                            "contours",
                            vec![readback_summary(lookup(labels_binding.as_str()))],
                        ),
                    };
                    let mut summary = readback_summary(lookup(name.as_str()));
                    summary["label"] = json!(label);
                    summary["destination"] =
                        json!(options.outputs.get(index).map(|path| {
                            json!({ "path": path.to_string_lossy(), "kind": kind })
                        }));
                    summary["readback_dependencies"] = json!(dependencies);
                    summary
                })
                .collect::<Vec<_>>();
        (selection.outputs, output_report)
    } else {
        let (bindings, _, _) = graph_outputs_for_mapped_textures(
            &graph,
            &labels,
            "explain-output",
            &outputs,
            &layouts,
        )?;
        let output_report = labels
            .iter()
            .enumerate()
            .map(|(index, label)| {
                json!({
                    "label": label,
                    "resource": texture(outputs[label]),
                    "destination": destinations.get(index).map(destination_summary),
                })
            })
            .collect::<Vec<_>>();
        (bindings, output_report)
    };
    let plan = render_graph.finish().map_err(invalid)?;
    plan.validate_output_bindings(bindings.bindings())
        .map_err(invalid)?;
    let requested = bindings
        .bindings()
        .iter()
        .map(|binding| binding.resource.clone())
        .collect::<Vec<OutputResource>>();
    let (mut plan, _) = plan.optimize_for_outputs(&requested).map_err(invalid)?;
    plan.fuse_pointwise();
    let retained_blends = plan
        .passes()
        .iter()
        .filter_map(|pass| match pass {
            Pass::Compute(pass) if pass.shader.as_str() == "motionforge.blend" => {
                Some(pass.writes.iter().copied())
            }
            _ => None,
        })
        .flatten()
        .collect::<HashSet<_>>();
    let blend_mattes = matte_bindings
        .iter()
        .filter(|matte| retained_blends.contains(&matte.output))
        .map(matte_summary)
        .collect::<Vec<_>>();
    let passes = plan.passes().iter().map(pass_summary).collect::<Vec<_>>();
    if options.explain_format == "json" {
        let report = json!({
            "schema_version": 1,
            "runtime": "unavailable_before_execution",
            "plan": "selected_logical_plan",
            "host_upload_passes": "added_during_session_setup",
            "synchronization": synchronization,
            "inputs": input_report,
            "outputs": output_report,
            "blend_mattes": blend_mattes,
            "textures": plan.textures().iter().map(|resource| json!({
                "id": texture(resource.id),
                "extent": extent_dimensions(resource.desc.extent),
                "format": format!("{:?}", resource.desc.format),
                "external": resource.external,
            })).collect::<Vec<_>>(),
            "buffers": plan.buffers().iter().map(|resource| json!({
                "id": buffer(resource.id), "bytes": resource.desc.size, "external": resource.external,
            })).collect::<Vec<_>>(),
            "passes": passes,
            "animation_slots": plan.parameter_slots().iter().map(|slot| json!({
                "name": slot.name, "unit": slot.unit, "minimum": slot.minimum(), "maximum": slot.maximum(),
            })).collect::<Vec<_>>(),
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(invalid)?
        );
    } else {
        print_text(
            synchronization,
            &input_report,
            &output_report,
            &passes,
            &blend_mattes,
        );
    }
    Ok(())
}

fn print_text(
    synchronization: &str,
    inputs: &[Value],
    outputs: &[Value],
    passes: &[PassSummary],
    blend_mattes: &[BlendMatteSummary<'_>],
) {
    println!("Selected logical graph plan ({synchronization} synchronization)");
    for input in inputs {
        println!(
            "Input {} {} {} ({})",
            input["label"], input["extent"], input["format"], input["temporal_policy"]
        );
    }
    for output in outputs {
        if let Some(destination) = output["destination"].as_object() {
            println!(
                "Output {} {} → {} ({})",
                output["label"], output["resource"], destination["path"], destination["kind"]
            );
        } else {
            println!("Output {} {}", output["label"], output["resource"]);
        }
        if output["buffer_range"].is_object() {
            println!("  Readback range {}", output["buffer_range"]);
        }
        if let Some(dependencies) = output["readback_dependencies"].as_array() {
            for dependency in dependencies {
                println!(
                    "  Also reads {} {}",
                    dependency["resource"], dependency["buffer_range"]
                );
            }
        }
    }
    for matte in blend_mattes {
        let label = matte
            .label
            .map_or_else(String::new, |label| format!(" label {label}"));
        println!(
            "Blend output {} uses {} matte {} {:?} → {:?}, {} scale {:?}, origin {:?}, {} sampling, outside {}{label}",
            matte.output,
            matte.channel,
            matte.input,
            matte.source_extent,
            matte.output_extent,
            matte.fit,
            matte.scale,
            matte.origin,
            matte.sampling,
            matte.outside
        );
    }
    for pass in passes {
        let shader = pass.shader.as_deref().unwrap_or(pass.kind);
        println!(
            "{} [{shader}] reads {:?}, writes {:?}, workgroups {:?}",
            pass.label, pass.reads, pass.writes, pass.workgroups
        );
    }
    println!("Runtime metrics require execution.");
}
