use motionforge::graph::{
    GraphOutputs, KnownPayloadBudget, KnownPayloadBudgetCategory, ObjectMarkerCleanupShape,
    ObjectMarkerComponentSolver, ObjectMarkerConfig, ObjectMarkerMaskSource, ObjectMarkerNode,
    OutputBinding, OutputResource, RenderGraph,
};
use motionforge::prelude::{Extent, PixelFormat, ResourceDimension, TextureDesc, TextureUsage};

#[test]
fn object_marker_graph_output_retains_the_attached_configuration() {
    let config = ObjectMarkerConfig {
        threshold: 73,
        mask_source: ObjectMarkerMaskSource::RedChannel,
        cleanup_shape: ObjectMarkerCleanupShape::Rectangle,
        component_solver: ObjectMarkerComponentSolver::PointerJumping,
        cleanup_radius: 3,
        peak_radius: 7,
        component_iteration_budget: 19,
        watershed_iteration_budget: 23,
        include_contours: false,
    };
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(33, 17, TextureUsage::SAMPLED))
        .unwrap();

    let output = graph
        .attach(ObjectMarkerNode::with_config(input, config))
        .expect("the valid Object Marker config attaches");

    assert_eq!(output.config, config);
    assert_eq!(output.extent, Extent::new_2d(33, 17));
}

#[test]
fn large_object_marker_graph_splits_linear_statistics_dispatch() {
    use motionforge::graph::Pass;

    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(3840, 2160, TextureUsage::SAMPLED))
        .unwrap();
    graph
        .attach(ObjectMarkerNode::for_contour_stream(input, ObjectMarkerConfig::default()).unwrap())
        .unwrap();
    let plan = graph.finish().unwrap();
    let stats = plan
        .passes()
        .iter()
        .find_map(|pass| match pass {
            Pass::BufferCompute(pass) if pass.label == "initialize marker statistics" => Some(pass),
            _ => None,
        })
        .expect("large-frame marker statistics pass");

    assert_eq!(stats.workgroups, [65_535, 2, 1]);
}

#[test]
fn object_marker_resident_tiled_solver_is_available_through_the_public_facade() {
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(33, 33, TextureUsage::SAMPLED))
        .unwrap();
    let output = graph
        .attach(ObjectMarkerNode::with_config(
            input,
            ObjectMarkerConfig {
                component_solver: ObjectMarkerComponentSolver::ResidentTiled,
                component_iteration_budget: 2,
                watershed_iteration_budget: 2,
                include_contours: false,
                ..ObjectMarkerConfig::default()
            },
        ))
        .unwrap();
    let plan = graph.finish().unwrap();

    assert_eq!(output.extent, Extent::new_2d(33, 33));
    assert_eq!(plan.runtime_repeat_regions().len(), 5);
    assert!(plan.passes().iter().any(|pass| matches!(
        pass,
        motionforge::graph::Pass::MixedCompute(pass)
            if pass.shader.as_str() == "motionforge.object_components_tiled_local_propagate"
    )));
}

#[test]
fn resident_tiled_ccl_builder_is_available_through_the_public_algorithm_facade() {
    use motionforge::algorithms::add_object_components_tiled_to_graph;

    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(17, 17, TextureUsage::SAMPLED))
        .unwrap();
    let output = add_object_components_tiled_to_graph(&mut graph, input).unwrap();

    assert_eq!(output.extent, Extent::new_2d(17, 17));
    assert!(output.max_seam_pair_count > 0);
    assert_eq!(
        graph.buffer_desc(output.local_labels).unwrap().size,
        17 * 17 * 4
    );
    assert_eq!(
        graph.buffer_desc(output.labels_and_status).unwrap().size,
        (17 * 17 + 1) * 4
    );
    let plan = graph.finish().unwrap();
    assert!(plan.passes().iter().any(|pass| matches!(
        pass,
        motionforge::graph::Pass::MixedCompute(pass)
            if pass.shader.as_str() == "motionforge.object_components_tiled_local_init"
    )));
}

#[test]
fn paged_watershed_shader_builder_has_a_public_facade_contract() {
    use motionforge::algorithms::add_object_watershed_jacobi_page_to_graph;
    use motionforge::graph::Pass;

    let descriptor = TextureDesc::rgba8_2d(18, 18, TextureUsage::SAMPLED | TextureUsage::COPY_DST);
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor).unwrap();
    graph.add_upload(input, vec![1; 18 * 18 * 4]).unwrap();
    let output = add_object_watershed_jacobi_page_to_graph(&mut graph, input, 16, 16).unwrap();
    assert_eq!(graph.buffer_desc(output).unwrap().size, 16 * 16 * 4);

    let plan = graph.finish().unwrap();
    let pass = plan
        .passes()
        .iter()
        .find_map(|pass| match pass {
            Pass::MixedCompute(pass)
                if pass.shader.as_str() == "motionforge.object_watershed.jacobi_page" =>
            {
                Some(pass)
            }
            _ => None,
        })
        .expect("page graph must declare the immutable-source watershed shader");
    assert_eq!(pass.reads, [input]);
    assert_eq!(pass.buffer_writes, [output]);
    assert_eq!(pass.workgroups, [1, 1, 1]);
    assert_eq!(
        pass.parameters,
        [16_u32, 16]
            .into_iter()
            .flat_map(u32::to_ne_bytes)
            .collect::<Vec<_>>()
    );
}

#[cfg(all(feature = "wgpu", feature = "internal-candidate-tests"))]
#[test]
fn gpu_active_pixel_worklist_matches_cpu_labels_on_partial_workgroups() {
    use motionforge::algorithms::add_object_watershed_worklist_to_graph_until_converged;
    use motionforge::prelude::{AlphaMode, ColorMetadata, ColorSpace, FrameDesc, Timestamp};
    use motionforge::{
        BufferDesc, BufferOutputStreamEvent, BufferRange, BufferUsage, GraphSession,
    };

    let width = 19_u32;
    let height = 13_u32;
    let fixture = full_foreground_fixture(width, height, &[(0, 6), (18, 6)]);
    let expected = cpu_watershed_reference(&fixture, width * height);
    assert_eq!(
        expected.last(),
        Some(&0),
        "CPU watershed reference must converge"
    );
    let pixel_count = (width * height) as usize;
    let output_bytes = ((pixel_count + 1) * 4) as u64;
    let image = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let pixels = fixture
        .foreground
        .iter()
        .flat_map(|foreground| {
            let value = if *foreground { 255 } else { 0 };
            [value, value, value, 255]
        })
        .collect::<Vec<_>>();

    let mut graph = RenderGraph::new();
    let foreground = graph.import_texture(image).unwrap();
    graph.add_upload(foreground, pixels.clone()).unwrap();
    let source_buffer = BufferDesc::new(output_bytes, BufferUsage::STORAGE | BufferUsage::COPY_DST);
    let markers = graph.create_buffer(source_buffer).unwrap();
    let components = graph.create_buffer(source_buffer).unwrap();
    graph
        .add_buffer_upload(
            markers,
            fixture
                .markers
                .iter()
                .flat_map(|label| label.to_ne_bytes())
                .collect(),
        )
        .unwrap();
    graph
        .add_buffer_upload(
            components,
            fixture
                .components
                .iter()
                .flat_map(|label| label.to_ne_bytes())
                .collect(),
        )
        .unwrap();
    let output = add_object_watershed_worklist_to_graph_until_converged(
        &mut graph, foreground, markers, components,
    )
    .expect("the worklist candidate graph must validate");
    let mut session = match GraphSession::new_buffer_output_stream(
        graph,
        foreground,
        output,
        BufferRange::new(0, output_bytes),
        output_bytes,
        1,
    ) {
        Ok(session) => session,
        Err(error) if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") => {
            panic!("required GPU cannot execute the active-pixel worklist: {error}");
        }
        Err(error) => {
            eprintln!("skipping active-pixel worklist GPU integration: {error}");
            return;
        }
    };
    let descriptor = FrameDesc {
        image,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    session
        .submit_buffer(descriptor, pixels)
        .expect("worklist frame submission must succeed");
    let mut actual = None;
    loop {
        match session
            .poll_buffer_page()
            .expect("worklist continuation and readback must succeed")
        {
            Some(BufferOutputStreamEvent::Page(page)) => {
                assert_eq!(page.range, BufferRange::new(0, output_bytes));
                let (words, remainder) = page.bytes.as_chunks::<4>();
                assert!(remainder.is_empty(), "label readback must be word aligned");
                actual = Some(
                    words
                        .iter()
                        .map(|word| u32::from_ne_bytes(*word))
                        .collect::<Vec<_>>(),
                );
            }
            Some(BufferOutputStreamEvent::Complete {
                continuation_submissions,
                ..
            }) => {
                assert_eq!(
                    continuation_submissions, 4,
                    "four-round repeat groups must continue through the final empty frontier"
                );
                break;
            }
            Some(BufferOutputStreamEvent::Cancelled { .. }) => {
                panic!("non-cancelled worklist run must not report cancellation");
            }
            None => std::thread::yield_now(),
        }
    }

    assert_eq!(
        actual.expect("worklist must publish its completed output"),
        expected,
        "the GPU worklist must match independent Jacobi labels, final boundary, and status"
    );
}

#[cfg(all(feature = "wgpu", feature = "internal-candidate-tests"))]
#[test]
fn active_pixel_worklist_fused_repeat_plan_survives_output_optimization() {
    use motionforge::algorithms::add_object_watershed_worklist_to_graph_until_converged;
    use motionforge::graph::{Access, BufferDesc, BufferUsage, OutputResource, Pass};

    let (width, height) = (5_u32, 3_u32);
    let pixel_count = (width * height) as usize;
    let image = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let buffer_desc = BufferDesc::new(
        ((pixel_count + 1) * 4) as u64,
        BufferUsage::STORAGE | BufferUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let foreground = graph.import_texture(image).unwrap();
    graph
        .add_upload(foreground, vec![255; pixel_count * 4])
        .unwrap();
    let markers = graph.create_buffer(buffer_desc).unwrap();
    let components = graph.create_buffer(buffer_desc).unwrap();
    let mut marker_words = vec![0_u32; pixel_count + 1];
    marker_words[0] = 1;
    let mut component_words = vec![1_u32; pixel_count + 1];
    component_words[pixel_count] = 0;
    graph
        .add_buffer_upload(
            markers,
            marker_words
                .iter()
                .flat_map(|word| word.to_ne_bytes())
                .collect(),
        )
        .unwrap();
    graph
        .add_buffer_upload(
            components,
            component_words
                .iter()
                .flat_map(|word| word.to_ne_bytes())
                .collect(),
        )
        .unwrap();
    let output = add_object_watershed_worklist_to_graph_until_converged(
        &mut graph, foreground, markers, components,
    )
    .unwrap();
    let (plan, _) = graph
        .finish()
        .unwrap()
        .optimize_for_outputs(&[OutputResource::Buffer(output)])
        .unwrap();

    let region = plan
        .runtime_repeat_regions()
        .first()
        .expect("the selected worklist output must retain its repeat region");
    assert_eq!(plan.runtime_repeat_regions().len(), 1);
    assert_eq!(region.condition_offset, 0);
    for pass_id in region.initial_passes.iter().chain(&region.passes) {
        assert!(
            plan.pass_ids().contains(pass_id),
            "optimized plan must retain runtime pass {pass_id:?}"
        );
    }

    let mut body = Vec::new();
    for pass_id in &region.passes {
        let index = plan
            .pass_ids()
            .iter()
            .position(|candidate| candidate == pass_id)
            .expect("repeat pass ID must be present after optimization");
        let pass = &plan.passes()[index];
        let shader = match pass {
            Pass::BufferCompute(pass) => pass.shader.as_str(),
            Pass::IndirectBufferCompute(pass) => pass.shader.as_str(),
            other => panic!("worklist repeat stage must be a buffer pass, got {other:?}"),
        };
        body.push((shader.to_owned(), pass));
    }
    assert_eq!(
        body.iter()
            .map(|(shader, _)| shader.as_str())
            .collect::<Vec<_>>(),
        [
            "motionforge.object_watershed_worklist.propagate",
            "motionforge.object_watershed_worklist.build_candidate_args",
            "motionforge.object_watershed_worklist.commit",
            "motionforge.object_watershed_worklist.build_next_args",
        ],
        "repeat body must fuse reset-layer into next-args and cleanup into commit"
    );
    assert!(!plan.passes().iter().any(|pass| match pass {
        Pass::BufferCompute(pass) => {
            pass.shader.as_str() == "motionforge.object_watershed_worklist.reset_layer"
                || pass.shader.as_str() == "motionforge.object_watershed_worklist.cleanup"
        }
        Pass::IndirectBufferCompute(pass) => {
            pass.shader.as_str() == "motionforge.object_watershed_worklist.reset_layer"
                || pass.shader.as_str() == "motionforge.object_watershed_worklist.cleanup"
        }
        _ => false,
    }));

    let Pass::IndirectBufferCompute(propagate) = body[0].1 else {
        panic!("propagation must use indirect dispatch");
    };
    assert_eq!(propagate.shader.as_str(), body[0].0);
    assert_eq!(propagate.bindings.len(), 6);
    assert_eq!(propagate.bindings[0].slot, 0);
    assert_eq!(propagate.bindings[0].access, Access::Read);
    assert_eq!(propagate.bindings[1].slot, 1);
    assert_eq!(propagate.bindings[1].access, Access::Read);
    let proposal_owners = propagate.bindings[2].buffer;
    let counters = propagate.bindings[4].buffer;
    let active_args = propagate.dispatch.buffer;
    assert_eq!(propagate.bindings[2].slot, 2);
    assert_eq!(propagate.bindings[2].access, Access::ReadWrite);
    assert!(propagate.reads.contains(&proposal_owners));
    assert!(propagate.writes.contains(&proposal_owners));
    assert_eq!(propagate.bindings[3].slot, 3);
    assert_eq!(propagate.bindings[3].access, Access::Write);
    assert_eq!(propagate.bindings[4].slot, 4);
    assert_eq!(propagate.bindings[4].buffer, counters);
    assert_eq!(propagate.bindings[4].access, Access::ReadWrite);
    assert_eq!(propagate.bindings[5].slot, 5);
    assert_eq!(propagate.bindings[5].access, Access::Read);
    assert_eq!(propagate.dispatch.offset, 0);
    assert!(propagate.parameters.is_empty());

    let Pass::BufferCompute(candidate_args) = body[1].1 else {
        panic!("candidate argument builder must use fixed dispatch");
    };
    assert_eq!(candidate_args.shader.as_str(), body[1].0);
    assert_eq!(candidate_args.reads, [counters]);
    assert_eq!(candidate_args.writes.len(), 1);
    assert_eq!(candidate_args.bindings.len(), 2);
    assert_eq!(candidate_args.bindings[0].buffer, counters);
    assert_eq!(candidate_args.bindings[0].access, Access::Read);
    assert_eq!(candidate_args.bindings[1].buffer, candidate_args.writes[0]);
    assert_eq!(candidate_args.bindings[1].access, Access::Write);
    assert_eq!(candidate_args.workgroups, [1, 1, 1]);
    assert!(candidate_args.parameters.is_empty());
    let candidate_dispatch_args = candidate_args.writes[0];

    let Pass::IndirectBufferCompute(commit) = body[2].1 else {
        panic!("fused commit must use indirect dispatch");
    };
    assert_eq!(commit.shader.as_str(), body[2].0);
    assert_eq!(commit.bindings.len(), 5);
    assert_eq!(commit.bindings[0].slot, 0);
    assert_eq!(commit.bindings[0].access, Access::Read);
    assert_eq!(commit.bindings[1].slot, 1);
    assert_eq!(commit.bindings[1].buffer, proposal_owners);
    assert_eq!(commit.bindings[1].access, Access::ReadWrite);
    assert_eq!(commit.bindings[2].slot, 2);
    assert_eq!(commit.bindings[2].access, Access::Write);
    assert_eq!(commit.bindings[3].slot, 3);
    assert_eq!(commit.bindings[3].access, Access::Write);
    assert_eq!(commit.bindings[4].slot, 4);
    assert_eq!(commit.bindings[4].buffer, counters);
    assert_eq!(commit.bindings[4].access, Access::ReadWrite);
    assert_eq!(
        commit.reads,
        [commit.bindings[0].buffer, proposal_owners, counters]
    );
    assert_eq!(
        commit.writes,
        [
            commit.bindings[2].buffer,
            commit.bindings[3].buffer,
            counters,
            proposal_owners,
        ]
    );
    assert_eq!(commit.dispatch.buffer, candidate_dispatch_args);
    assert_eq!(commit.dispatch.offset, 0);
    assert!(commit.parameters.is_empty());

    let Pass::BufferCompute(next_args) = body[3].1 else {
        panic!("fused next-args must use fixed dispatch");
    };
    assert_eq!(next_args.shader.as_str(), body[3].0);
    assert_eq!(next_args.reads, [counters]);
    assert_eq!(
        next_args.writes,
        [counters, active_args, region.condition_buffer]
    );
    assert_eq!(next_args.bindings.len(), 3);
    assert_eq!(next_args.bindings[0].slot, 0);
    assert_eq!(next_args.bindings[0].buffer, counters);
    assert_eq!(next_args.bindings[0].access, Access::ReadWrite);
    assert_eq!(next_args.bindings[1].slot, 1);
    assert_eq!(next_args.bindings[1].buffer, active_args);
    assert_eq!(next_args.bindings[1].access, Access::Write);
    assert_eq!(next_args.bindings[2].slot, 2);
    assert_eq!(next_args.bindings[2].buffer, region.condition_buffer);
    assert_eq!(next_args.bindings[2].access, Access::Write);
    assert_eq!(next_args.workgroups, [1, 1, 1]);
    assert!(next_args.parameters.is_empty());

    for dispatch_args in [active_args, candidate_dispatch_args] {
        assert!(plan.buffers().iter().any(|buffer| {
            buffer.id == dispatch_args && buffer.desc.usage.contains(BufferUsage::INDIRECT)
        }));
        assert!(
            plan.passes().iter().any(|pass| match pass {
                Pass::BufferCompute(pass) => pass.writes.contains(&dispatch_args),
                Pass::IndirectBufferCompute(pass) => pass.writes.contains(&dispatch_args),
                _ => false,
            }),
            "optimized plan must retain the producer of {dispatch_args:?}"
        );
    }
    assert!(plan.buffers().iter().any(|buffer| buffer.id == output));
}

#[cfg(all(feature = "wgpu", feature = "internal-candidate-tests"))]
#[test]
fn gpu_active_pixel_worklist_matches_cpu_on_128x64_benchmark_serpentine() {
    use motionforge::algorithms::add_object_watershed_worklist_to_graph_until_converged;
    use motionforge::prelude::{AlphaMode, ColorMetadata, ColorSpace, FrameDesc, Timestamp};
    use motionforge::{
        BufferDesc, BufferOutputStreamEvent, BufferRange, BufferUsage, GraphSession,
    };

    let (width, height) = (128_u32, 64_u32);
    let mut foreground = vec![false; (width * height) as usize];
    for y in (0..height).step_by(2) {
        for x in 0..width {
            foreground[(y * width + x) as usize] = true;
        }
        let connector_x = if (y / 2).is_multiple_of(2) {
            width - 1
        } else {
            0
        };
        if y + 1 < height {
            foreground[((y + 1) * width + connector_x) as usize] = true;
        }
    }
    let fixture = WatershedFixture::new(
        "128x64 benchmark serpentine long path",
        width,
        height,
        foreground,
    )
    .seed(0, 0, 1);
    assert_eq!(
        fixture.foreground.iter().filter(|pixel| **pixel).count(),
        128 * 32 + 32,
        "fixture must match the benchmark's alternating full rows and endpoint connectors"
    );
    let expected = cpu_watershed_reference(&fixture, width * height);
    assert_eq!(
        expected.last(),
        Some(&0),
        "the independent CPU oracle must reach the end of the single seeded path"
    );

    let pixel_count = (width * height) as usize;
    let output_bytes = ((pixel_count + 1) * 4) as u64;
    let image = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let pixels = fixture
        .foreground
        .iter()
        .flat_map(|is_foreground| {
            let value = if *is_foreground { 255 } else { 0 };
            [value, value, value, 255]
        })
        .collect::<Vec<_>>();
    let mut graph = RenderGraph::new();
    let foreground = graph.import_texture(image).unwrap();
    graph.add_upload(foreground, pixels.clone()).unwrap();
    let input_buffer = BufferDesc::new(output_bytes, BufferUsage::STORAGE | BufferUsage::COPY_DST);
    let markers = graph.create_buffer(input_buffer).unwrap();
    let components = graph.create_buffer(input_buffer).unwrap();
    graph
        .add_buffer_upload(
            markers,
            fixture
                .markers
                .iter()
                .flat_map(|label| label.to_ne_bytes())
                .collect(),
        )
        .unwrap();
    graph
        .add_buffer_upload(
            components,
            fixture
                .components
                .iter()
                .flat_map(|label| label.to_ne_bytes())
                .collect(),
        )
        .unwrap();
    let output = add_object_watershed_worklist_to_graph_until_converged(
        &mut graph, foreground, markers, components,
    )
    .expect("the long-path worklist graph must validate");
    let mut session = match GraphSession::new_buffer_output_stream(
        graph,
        foreground,
        output,
        BufferRange::new(0, output_bytes),
        output_bytes,
        1,
    ) {
        Ok(session) => session,
        Err(error) if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") => {
            panic!("required Metal cannot create the 128x64 worklist session: {error}");
        }
        Err(error) => {
            eprintln!("skipping 128x64 worklist GPU integration: {error}");
            return;
        }
    };
    let descriptor = FrameDesc {
        image,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    for frame_index in 0..3 {
        let frame = FrameDesc {
            timestamp: Timestamp(frame_index as f64),
            index: frame_index,
            ..descriptor
        };
        session
            .submit_buffer(frame, pixels.clone())
            .unwrap_or_else(|error| {
                panic!("long-path frame {frame_index} submission failed: {error}")
            });
        let mut actual = None;
        let continuation_submissions = loop {
            match session.poll_buffer_page().unwrap_or_else(|error| {
                panic!("long-path frame {frame_index} continuation and readback failed: {error}")
            }) {
                Some(BufferOutputStreamEvent::Page(page)) => {
                    assert_eq!(page.range, BufferRange::new(0, output_bytes));
                    let (words, remainder) = page.bytes.as_chunks::<4>();
                    assert!(remainder.is_empty(), "label output must be word aligned");
                    actual = Some(
                        words
                            .iter()
                            .map(|word| u32::from_ne_bytes(*word))
                            .collect::<Vec<_>>(),
                    );
                }
                Some(BufferOutputStreamEvent::Complete {
                    continuation_submissions,
                    ..
                }) => break continuation_submissions,
                Some(BufferOutputStreamEvent::Cancelled { .. }) => {
                    panic!("long-path frame {frame_index} must not be cancelled");
                }
                None => std::thread::yield_now(),
            }
        };

        assert!(
            continuation_submissions > 0,
            "long-path frame {frame_index} must exercise worklist continuation"
        );
        let actual = actual.expect("the long-path run must publish complete labels and status");
        assert_eq!(
            actual.len(),
            expected.len(),
            "frame {frame_index} output length"
        );
        assert_eq!(
            actual.last(),
            expected.last(),
            "frame {frame_index} must match the CPU convergence status"
        );
        if let Some((index, (actual_label, expected_label))) = actual
            .iter()
            .zip(&expected)
            .enumerate()
            .find(|(_, (actual_label, expected_label))| actual_label != expected_label)
        {
            panic!(
                "strict Metal frame {frame_index} differs from the CPU serpentine reference at word {index}: GPU={actual_label}, CPU={expected_label}"
            );
        }
    }
}

#[cfg(all(feature = "wgpu", feature = "internal-candidate-tests"))]
#[test]
fn gpu_active_pixel_worklist_group_64_matches_cpu_on_128x64_serpentine() {
    use std::num::NonZeroU32;

    use motionforge::algorithms::add_object_watershed_worklist_to_graph_until_converged_with_submission_group;
    use motionforge::prelude::{AlphaMode, ColorMetadata, ColorSpace, FrameDesc, Timestamp};
    use motionforge::{
        BufferDesc, BufferOutputStreamEvent, BufferRange, BufferUsage, GraphSession,
    };

    let (width, height) = (128_u32, 64_u32);
    let mut foreground = vec![false; (width * height) as usize];
    for y in (0..height).step_by(2) {
        for x in 0..width {
            foreground[(y * width + x) as usize] = true;
        }
        let connector_x = if (y / 2).is_multiple_of(2) {
            width - 1
        } else {
            0
        };
        if y + 1 < height {
            foreground[((y + 1) * width + connector_x) as usize] = true;
        }
    }
    let fixture = WatershedFixture::new(
        "128x64 benchmark serpentine long path, worklist group 64",
        width,
        height,
        foreground,
    )
    .seed(0, 0, 1);
    let expected = cpu_watershed_reference(&fixture, width * height);
    assert_eq!(expected.last(), Some(&0), "CPU oracle must converge");

    let pixel_count = (width * height) as usize;
    let output_bytes = ((pixel_count + 1) * 4) as u64;
    let image = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let pixels = fixture
        .foreground
        .iter()
        .flat_map(|is_foreground| {
            let value = if *is_foreground { 255 } else { 0 };
            [value, value, value, 255]
        })
        .collect::<Vec<_>>();
    let mut graph = RenderGraph::new();
    let foreground = graph.import_texture(image).unwrap();
    graph.add_upload(foreground, pixels.clone()).unwrap();
    let input_buffer = BufferDesc::new(output_bytes, BufferUsage::STORAGE | BufferUsage::COPY_DST);
    let markers = graph.create_buffer(input_buffer).unwrap();
    let components = graph.create_buffer(input_buffer).unwrap();
    graph
        .add_buffer_upload(
            markers,
            fixture
                .markers
                .iter()
                .flat_map(|label| label.to_ne_bytes())
                .collect(),
        )
        .unwrap();
    graph
        .add_buffer_upload(
            components,
            fixture
                .components
                .iter()
                .flat_map(|label| label.to_ne_bytes())
                .collect(),
        )
        .unwrap();
    let output = add_object_watershed_worklist_to_graph_until_converged_with_submission_group(
        &mut graph,
        foreground,
        markers,
        components,
        NonZeroU32::new(64).unwrap(),
    )
    .expect("the group-64 long-path worklist graph must validate");
    let mut session = match GraphSession::new_buffer_output_stream(
        graph,
        foreground,
        output,
        BufferRange::new(0, output_bytes),
        output_bytes,
        1,
    ) {
        Ok(session) => session,
        Err(error) if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") => {
            panic!("required Metal cannot create the group-64 128x64 worklist session: {error}");
        }
        Err(error) => {
            eprintln!("skipping group-64 128x64 worklist GPU integration: {error}");
            return;
        }
    };
    let descriptor = FrameDesc {
        image,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    for frame_index in 0..3 {
        let frame = FrameDesc {
            timestamp: Timestamp(frame_index as f64),
            index: frame_index,
            ..descriptor
        };
        session
            .submit_buffer(frame, pixels.clone())
            .unwrap_or_else(|error| {
                panic!("group-64 frame {frame_index} submission failed: {error}")
            });
        let mut actual = None;
        let continuation_submissions = loop {
            match session.poll_buffer_page().unwrap_or_else(|error| {
                panic!("group-64 frame {frame_index} continuation/readback failed: {error}")
            }) {
                Some(BufferOutputStreamEvent::Page(page)) => {
                    assert_eq!(page.range, BufferRange::new(0, output_bytes));
                    let (words, remainder) = page.bytes.as_chunks::<4>();
                    assert!(remainder.is_empty(), "label output must be word aligned");
                    actual = Some(
                        words
                            .iter()
                            .map(|word| u32::from_ne_bytes(*word))
                            .collect::<Vec<_>>(),
                    );
                }
                Some(BufferOutputStreamEvent::Complete {
                    continuation_submissions,
                    ..
                }) => break continuation_submissions,
                Some(BufferOutputStreamEvent::Cancelled { .. }) => {
                    panic!("group-64 frame {frame_index} must not be cancelled");
                }
                None => std::thread::yield_now(),
            }
        };
        assert!(
            continuation_submissions > 0,
            "group-64 frame {frame_index} must exercise runtime continuation"
        );
        let actual = actual.expect("group-64 execution must publish labels and status");
        assert_eq!(
            actual.len(),
            expected.len(),
            "frame {frame_index} output length"
        );
        assert_eq!(
            actual.last(),
            expected.last(),
            "frame {frame_index} convergence status"
        );
        if let Some((index, (actual_label, expected_label))) = actual
            .iter()
            .zip(&expected)
            .enumerate()
            .find(|(_, (actual_label, expected_label))| actual_label != expected_label)
        {
            panic!(
                "strict Metal group-64 frame {frame_index} differs at word {index}: GPU={actual_label}, CPU={expected_label}"
            );
        }
    }
}

#[cfg(all(feature = "wgpu", feature = "internal-candidate-tests"))]
#[test]
fn watershed_paged_session_experimental_api_is_reachable_through_motionforge_facade() {
    use motionforge::algorithms::{ObjectWatershedPagedSession, ObjectWatershedPagedSessionError};

    let error = match ObjectWatershedPagedSession::new(2, 2, vec![1; 4], 0, 0, 4, 1) {
        Ok(_) => panic!("one byte cannot admit the known page-session host payload"),
        Err(error) => error,
    };
    assert!(matches!(
        error,
        ObjectWatershedPagedSessionError::HostPayloadBudgetExceeded { limit_bytes: 1, .. }
    ));

    let upstream_error = match ObjectWatershedPagedSession::new_from_upstream_readbacks(
        1,
        1,
        &[255, 255, 255, 255],
        &[1, 2],
        &[0, 0],
        1,
        u64::MAX,
    ) {
        Ok(_) => panic!("nonzero upstream CCL status must stop before GPU page-session creation"),
        Err(error) => error,
    };
    assert!(matches!(
        upstream_error,
        ObjectWatershedPagedSessionError::UpstreamStatus { status: 2 }
    ));
}

#[test]
fn object_marker_node_accepts_every_declared_rgba_2d_format() {
    for format in [
        PixelFormat::Rgba8,
        PixelFormat::Rgba16,
        PixelFormat::Rgba16Float,
        PixelFormat::Rgba32Float,
    ] {
        let desc = TextureDesc {
            dimension: ResourceDimension::D2,
            extent: Extent::new_2d(17, 9),
            format,
            usage: TextureUsage::SAMPLED,
            mip_levels: 1,
            array_layers: 1,
        };
        let mut graph = RenderGraph::new();
        let input = graph.import_texture(desc).unwrap();
        let output = graph.attach(ObjectMarkerNode::with_config(
            input,
            ObjectMarkerConfig {
                include_contours: false,
                ..ObjectMarkerConfig::default()
            },
        ));
        assert!(
            output.is_ok(),
            "Object Marker should accept declared 2D format {format:?}"
        );
        let plan = graph.finish().unwrap();
        assert!(
            plan.passes().iter().any(|pass| match pass {
                motionforge::graph::Pass::Compute(pass) => {
                    pass.shader.as_str() == "motionforge.object_marker.threshold_float"
                        || pass.shader.as_str() == "motionforge.object_marker.threshold_uint"
                }
                _ => false,
            }) || format == PixelFormat::Rgba8,
            "non-RGBA8 format {format:?} must declare the canonical threshold conversion"
        );
    }
}

#[test]
fn out_of_core_ccl_plan_is_available_through_the_public_facade() {
    use motionforge::algorithms::{ObjectMarkerOutOfCoreCclPlan, ObjectMarkerOutOfCoreError};

    let plan = ObjectMarkerOutOfCoreCclPlan::new(33, 17, 16, 16).unwrap();
    assert_eq!(plan.scratch_bytes(), 6_020);
    assert_eq!(
        plan.check_scratch_quota(6_019),
        Err(ObjectMarkerOutOfCoreError::ScratchQuotaExceeded {
            required_bytes: 6_020,
            maximum_bytes: 6_019,
        })
    );
}

#[test]
fn out_of_core_ccl_execution_is_available_through_the_public_facade() {
    use motionforge::algorithms::{
        ObjectMarkerConnectivity, ObjectMarkerOutOfCoreCclOptions, ObjectMarkerOutOfCoreCclPlan,
        ObjectMarkerOutOfCorePageOrder, ObjectMarkerOutOfCorePageSink,
        ObjectMarkerOutOfCorePageSource,
    };
    use std::{
        io,
        time::{SystemTime, UNIX_EPOCH},
    };

    struct Source;
    impl ObjectMarkerOutOfCorePageSource for Source {
        fn read_page(
            &mut self,
            _page_index: u64,
            _origin: [u32; 2],
            _extent: [u32; 2],
            destination: &mut [u8],
        ) -> io::Result<()> {
            destination.copy_from_slice(&[1]);
            Ok(())
        }
    }

    #[derive(Default)]
    struct Sink(Option<Vec<u32>>);
    impl ObjectMarkerOutOfCorePageSink for Sink {
        fn begin(&mut self, _extent: [u32; 2], _page_count: u64) -> io::Result<()> {
            self.0 = Some(Vec::new());
            Ok(())
        }
        fn write_page(
            &mut self,
            _page_index: u64,
            _origin: [u32; 2],
            _extent: [u32; 2],
            labels: &[u32],
        ) -> io::Result<()> {
            self.0.as_mut().unwrap().extend_from_slice(labels);
            Ok(())
        }
        fn commit(&mut self) -> io::Result<()> {
            Ok(())
        }
        fn abort(&mut self) -> io::Result<()> {
            self.0 = None;
            Ok(())
        }
    }

    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let scratch = std::env::temp_dir().join(format!(
        "motionforge-facade-outcore-{}-{unique}",
        std::process::id()
    ));
    std::fs::create_dir(&scratch).unwrap();
    let plan = ObjectMarkerOutOfCoreCclPlan::new(1, 1, 1, 1).unwrap();
    let options = ObjectMarkerOutOfCoreCclOptions {
        scratch_directory: scratch.clone(),
        maximum_scratch_bytes: plan.scratch_bytes(),
        maximum_page_working_bytes: plan.maximum_page_working_bytes(),
        connectivity: ObjectMarkerConnectivity::Eight,
        page_order: ObjectMarkerOutOfCorePageOrder::RowMajor,
    };
    let mut source = Source;
    let mut sink = Sink::default();
    let report = plan
        .execute(&mut source, &mut sink, &options, |_| false)
        .unwrap();
    assert_eq!(report.component_count, 1);
    assert_eq!(sink.0.as_deref(), Some([1].as_slice()));
    assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
    std::fs::remove_dir(scratch).unwrap();
}

#[test]
fn out_of_core_marker_fallback_is_available_through_the_public_facade() {
    use motionforge::algorithms::{
        ObjectMarkerOutOfCoreFallbackOptions, ObjectMarkerOutOfCoreFallbackPlan,
        ObjectMarkerOutOfCorePageOrder, ObjectMarkerOutOfCoreStatsPageSink,
        ObjectMarkerOutOfCoreStatsPageSource,
    };
    use std::io;
    use std::time::{SystemTime, UNIX_EPOCH};

    struct Source {
        reads: Vec<u64>,
    }
    impl ObjectMarkerOutOfCoreStatsPageSource for Source {
        fn read_page(
            &mut self,
            page_index: u64,
            origin: [u32; 2],
            extent: [u32; 2],
            labels: &mut [u32],
            distances: &mut [f32],
            explicit_peaks: &mut [u8],
        ) -> io::Result<()> {
            self.reads.push(page_index);
            let source_labels = [1, 1, 0, 4, 4, 4];
            let source_distances = [1.0, 5.0, 9.0, 2.0, 7.0, 7.0];
            let source_peaks = [1, 0, 1, 0, 0, 0];
            for y in 0..extent[1] {
                for x in 0..extent[0] {
                    let global = ((origin[1] + y) * 3 + origin[0] + x) as usize;
                    let local = (y * extent[0] + x) as usize;
                    labels[local] = source_labels[global];
                    distances[local] = source_distances[global];
                    explicit_peaks[local] = source_peaks[global];
                }
            }
            Ok(())
        }
    }

    #[derive(Default)]
    struct Sink {
        output: Option<Vec<u8>>,
        page_origins: Vec<[u32; 2]>,
    }
    impl ObjectMarkerOutOfCoreStatsPageSink for Sink {
        fn begin(&mut self, extent: [u32; 2], _page_count: u64) -> io::Result<()> {
            self.output = Some(vec![u8::MAX; (extent[0] * extent[1]) as usize]);
            Ok(())
        }
        fn write_page(
            &mut self,
            _page_index: u64,
            origin: [u32; 2],
            extent: [u32; 2],
            markers: &[u8],
        ) -> io::Result<()> {
            self.page_origins.push(origin);
            let output = self.output.as_mut().unwrap();
            for y in 0..extent[1] {
                for x in 0..extent[0] {
                    let global = ((origin[1] + y) * 3 + origin[0] + x) as usize;
                    let local = (y * extent[0] + x) as usize;
                    output[global] = markers[local];
                }
            }
            Ok(())
        }
        fn commit(&mut self) -> io::Result<()> {
            Ok(())
        }
        fn abort(&mut self) -> io::Result<()> {
            self.output = None;
            Ok(())
        }
    }

    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let scratch = std::env::temp_dir().join(format!(
        "motionforge-facade-outcore-stats-{}-{unique}",
        std::process::id()
    ));
    std::fs::create_dir(&scratch).unwrap();
    let plan = ObjectMarkerOutOfCoreFallbackPlan::new(3, 2, 2, 1).unwrap();
    let options = ObjectMarkerOutOfCoreFallbackOptions {
        scratch_directory: scratch.clone(),
        maximum_scratch_bytes: plan.scratch_bytes(),
        maximum_page_working_bytes: plan.maximum_page_working_bytes(),
        page_order: ObjectMarkerOutOfCorePageOrder::Reverse,
        upstream_ccl_status: 0,
    };
    let mut source = Source { reads: Vec::new() };
    let mut sink = Sink::default();
    let report = plan
        .execute(&mut source, &mut sink, &options, |_| false)
        .unwrap();
    assert_eq!(report.fallback_component_count, 1);
    assert_eq!(source.reads, [3, 2, 1, 0]);
    assert_eq!(sink.page_origins, [[0, 0], [2, 0], [0, 1], [2, 1]]);
    assert_eq!(sink.output.as_deref(), Some([1, 0, 0, 0, 1, 0].as_slice()));
    assert_eq!(std::fs::read_dir(&scratch).unwrap().count(), 0);
    std::fs::remove_dir(scratch).unwrap();
}

#[test]
fn object_marker_watershed_inputs_retain_only_real_upstream_gpu_stages() {
    use motionforge::graph::{OutputResource, RenderGraph};

    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(33, 17, TextureUsage::SAMPLED))
        .unwrap();
    let output = graph.attach(ObjectMarkerNode::new(input)).unwrap();
    let upstream = output.watershed_inputs;
    assert_eq!(upstream.extent, Extent::new_2d(33, 17));
    assert_eq!(
        graph.texture_desc(upstream.foreground).unwrap().extent,
        Extent::new_2d(33, 17)
    );
    assert_eq!(
        graph
            .buffer_desc(upstream.components_and_status)
            .unwrap()
            .size,
        (33 * 17 + 1) * 4
    );
    assert_eq!(
        graph.buffer_desc(upstream.markers_and_status).unwrap().size,
        (33 * 17 + 1) * 4
    );

    let (plan, _) = graph
        .finish()
        .unwrap()
        .optimize_for_outputs(&[
            OutputResource::Texture(upstream.foreground),
            OutputResource::Buffer(upstream.components_and_status),
            OutputResource::Buffer(upstream.markers_and_status),
        ])
        .unwrap();
    let regions = plan.runtime_repeat_regions();
    assert_eq!(regions.len(), 2);
    assert_eq!(regions[0].condition_buffer, upstream.components_and_status);
    assert_eq!(regions[1].condition_buffer, upstream.markers_and_status);
    assert!(plan.passes().iter().any(|pass| matches!(
        pass,
        motionforge::graph::Pass::BufferCompute(pass)
            if pass.shader.as_str() == "motionforge.object_components_check"
    )));
    assert!(!plan.passes().iter().any(|pass| {
        let shader = match pass {
            motionforge::graph::Pass::Compute(pass) => pass.shader.as_str(),
            motionforge::graph::Pass::MixedCompute(pass) => pass.shader.as_str(),
            motionforge::graph::Pass::BufferCompute(pass) => pass.shader.as_str(),
            _ => return false,
        };
        shader.starts_with("motionforge.object_watershed_")
            || shader.starts_with("motionforge.object_label_contour_")
            || shader.starts_with("motionforge.object_cell_edges_")
    }));
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_object_marker_watershed_inputs_execute_upstream_and_read_back_statuses() {
    use motionforge::prelude::{AlphaMode, ColorMetadata, ColorSpace, FrameDesc, Timestamp};
    use motionforge::{GraphOutputValue, GraphSession};

    let (width, height) = (33_u32, 17_u32);
    let desc = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let pixels = vec![0_u8; (width * height * 4) as usize];
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(desc).unwrap();
    graph.add_upload(input, pixels.clone()).unwrap();
    let output = graph.attach(ObjectMarkerNode::new(input)).unwrap();
    let upstream = output.watershed_inputs;
    let outputs = GraphOutputs::try_new(vec![
        OutputBinding::new("foreground", OutputResource::Texture(upstream.foreground)),
        OutputBinding::new(
            "components_and_status",
            OutputResource::Buffer(upstream.components_and_status),
        ),
        OutputBinding::new(
            "markers_and_status",
            OutputResource::Buffer(upstream.markers_and_status),
        ),
    ])
    .unwrap();
    let mut session = match GraphSession::new_outputs(graph, input, outputs, 1) {
        Ok(session) => session,
        Err(error) if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") => {
            panic!("required GPU cannot execute Object Marker upstream outputs: {error}");
        }
        Err(error) => {
            eprintln!("skipping Object Marker upstream readback test: {error}");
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
    let GraphOutputValue::Texture { descriptor, pixels } = outputs.next().unwrap().value else {
        panic!("foreground must be returned as a texture");
    };
    assert_eq!(descriptor.extent, Extent::new_2d(width, height));
    assert_eq!(descriptor.format, PixelFormat::Rgba8);
    let (rgba_pixels, remainder) = pixels.as_chunks::<4>();
    assert!(remainder.is_empty(), "foreground texture must be RGBA8");
    assert!(
        rgba_pixels.iter().all(|pixel| pixel[0] == 0),
        "unexpected foreground pixel: {:?}",
        &pixels[..4]
    );
    for name in ["components_and_status", "markers_and_status"] {
        let GraphOutputValue::Buffer(buffer) = outputs.next().unwrap().value else {
            panic!("{name} must be returned as a buffer");
        };
        let words = buffer.into_u32s().unwrap();
        assert_eq!(words.len(), (width * height + 1) as usize);
        assert_eq!(words.last(), Some(&0), "{name} must converge successfully");
        assert!(
            words[..(width * height) as usize]
                .iter()
                .all(|label| *label == 0),
            "{name} must represent the empty input as zero labels"
        );
    }
}

#[cfg(all(feature = "wgpu", feature = "internal-candidate-tests"))]
#[test]
fn gpu_paged_watershed_consumes_real_object_marker_upstream_outputs() {
    use motionforge::algorithms::{
        ObjectWatershedPagedSession, add_object_label_contour_edges_to_graph,
    };
    use motionforge::prelude::{AlphaMode, ColorMetadata, ColorSpace, FrameDesc, Timestamp};
    use motionforge::{BufferDesc, BufferRange, BufferUsage, GraphOutputValue, GraphSession};

    let (width, height) = (33_u32, 17_u32);
    let mut input_pixels = [0, 0, 0, 255].repeat((width * height) as usize);
    for (minimum_x, maximum_x) in [(2_u32, 14_u32), (18, 30)] {
        for y in 3..14 {
            for x in minimum_x..=maximum_x {
                let offset = ((y * width + x) * 4) as usize;
                input_pixels[offset..offset + 4].copy_from_slice(&[255; 4]);
            }
        }
    }
    for y in 7..=9 {
        for x in 15..=17 {
            let offset = ((y * width + x) * 4) as usize;
            input_pixels[offset..offset + 4].copy_from_slice(&[255; 4]);
        }
    }

    let desc = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(desc).unwrap();
    graph.add_upload(input, input_pixels.clone()).unwrap();
    let output = graph.attach(ObjectMarkerNode::new(input)).unwrap();
    let upstream = output.watershed_inputs;
    let outputs = GraphOutputs::try_new(vec![
        OutputBinding::new("foreground", OutputResource::Texture(upstream.foreground)),
        OutputBinding::new(
            "components_and_status",
            OutputResource::Buffer(upstream.components_and_status),
        ),
        OutputBinding::new(
            "markers_and_status",
            OutputResource::Buffer(upstream.markers_and_status),
        ),
    ])
    .unwrap();
    let mut session = match GraphSession::new_outputs(graph, input, outputs, 1) {
        Ok(session) => session,
        Err(error) if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") => {
            panic!("required GPU cannot execute Object Marker upstream stages: {error}");
        }
        Err(error) => {
            eprintln!("skipping paged Object Marker watershed integration: {error}");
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
    session.submit_outputs(frame, input_pixels.clone()).unwrap();
    let batch = loop {
        if let Some(batch) = session.poll_outputs_completed().unwrap() {
            break batch;
        }
        std::thread::yield_now();
    };
    let mut values = batch.outputs.into_iter();
    let GraphOutputValue::Texture {
        pixels: foreground_rgba8,
        ..
    } = values.next().unwrap().value
    else {
        panic!("upstream foreground must be an RGBA8 texture");
    };
    let mut label_outputs = Vec::new();
    for name in ["components_and_status", "markers_and_status"] {
        let GraphOutputValue::Buffer(output) = values.next().unwrap().value else {
            panic!("{name} must be a CCL output buffer");
        };
        label_outputs.push(output.into_u32s().unwrap());
    }
    let components = label_outputs.remove(0);
    let markers = label_outputs.remove(0);
    assert_eq!(components.last(), Some(&0), "foreground CCL must converge");
    assert_eq!(markers.last(), Some(&0), "marker CCL must converge");

    let foreground = foreground_rgba8
        .as_chunks::<4>()
        .0
        .iter()
        .map(|pixel| pixel[0] >= 128)
        .collect::<Vec<_>>();
    let mut marker_ids = markers[..(width * height) as usize].to_vec();
    marker_ids.push(markers[(width * height) as usize]);
    let marker_labels = marker_ids[..(width * height) as usize]
        .iter()
        .copied()
        .filter(|label| *label != 0)
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(
        marker_labels.len(),
        2,
        "two separated distance maxima must produce two upstream marker components"
    );
    let fixture = WatershedFixture {
        name: "actual Object Marker upstream readbacks",
        width,
        height,
        foreground,
        markers: marker_ids,
        components,
    };
    let expected = cpu_watershed_reference(&fixture, width * height);
    assert_eq!(expected.last(), Some(&0), "CPU oracle must converge");

    let mut paged_session = ObjectWatershedPagedSession::new_from_upstream_readbacks(
        width,
        height,
        &foreground_rgba8,
        &fixture.components,
        &fixture.markers,
        width * height,
        1_000_000,
    )
    .unwrap_or_else(|error| panic!("actual upstream readbacks must be accepted: {error}"));
    let cancellation = motionforge::CancellationToken::new();
    let mut page_polls = 0;
    let paged = loop {
        page_polls += 1;
        if let Some(labels) = paged_session
            .poll(&cancellation)
            .unwrap_or_else(|error| panic!("paged recurrence must converge: {error}"))
        {
            break labels;
        }
        assert!(page_polls < 100_000, "paged recurrence must make progress");
    };
    assert!(
        page_polls > 1,
        "page execution must advance through polling"
    );
    assert_eq!(paged, expected[..(width * height) as usize]);

    let mut cancelled_page_session = ObjectWatershedPagedSession::new_from_upstream_readbacks(
        width,
        height,
        &foreground_rgba8,
        &fixture.components,
        &fixture.markers,
        width * height,
        1_000_000,
    )
    .expect("the converged upstream data must initialize a second pager");
    let cancellation = motionforge::CancellationToken::new();
    assert!(
        cancelled_page_session
            .poll(&cancellation)
            .expect("the first page submission should be accepted")
            .is_none()
    );
    cancellation.cancel();
    let mut cancellation_polls = 0;
    loop {
        cancellation_polls += 1;
        match cancelled_page_session.poll(&cancellation) {
            Err(motionforge::algorithms::ObjectWatershedPagedSessionError::Cancelled) => break,
            Err(error) => panic!("cancellation must retire the in-flight page: {error}"),
            Ok(Some(_)) => panic!("cancelled execution must not publish partial labels"),
            Ok(None) => assert!(
                cancellation_polls < 10_000,
                "in-flight page must eventually retire after cancellation"
            ),
        }
    }

    let full_frame = execute_gpu_object_marker_with_contours(
        width,
        height,
        &input_pixels,
        ObjectMarkerConfig::default(),
    )
    .expect("required GPU must execute the full-frame Object Marker reference");
    assert_eq!(
        full_frame.0, expected,
        "full-frame GPU must match CPU oracle"
    );
    assert!(
        full_frame.1.len() >= 2,
        "full-frame reference must expose both marker basins as contours"
    );

    let mut contour_graph = RenderGraph::new();
    let foreground_texture = contour_graph.import_texture(desc).unwrap();
    contour_graph
        .add_upload(foreground_texture, foreground_rgba8.clone())
        .unwrap();
    let labels_buffer = contour_graph
        .create_buffer(BufferDesc::new(
            ((width * height + 1) * 4) as u64,
            BufferUsage::STORAGE | BufferUsage::COPY_DST | BufferUsage::COPY_SRC,
        ))
        .unwrap();
    let mut paged_labels_with_status = paged;
    paged_labels_with_status.push(0);
    contour_graph
        .add_buffer_upload(
            labels_buffer,
            paged_labels_with_status
                .iter()
                .flat_map(|label| label.to_ne_bytes())
                .collect(),
        )
        .unwrap();
    let paged_contours = add_object_label_contour_edges_to_graph(
        &mut contour_graph,
        foreground_texture,
        labels_buffer,
    )
    .unwrap();
    let contour_outputs = GraphOutputs::try_new(vec![
        OutputBinding::new("contours", OutputResource::Buffer(paged_contours.buffer))
            .with_buffer_range(BufferRange::new(0, paged_contours.byte_len)),
        OutputBinding::new("labels", OutputResource::Buffer(labels_buffer))
            .with_buffer_range(BufferRange::new(0, ((width * height + 1) * 4) as u64)),
    ])
    .unwrap();
    let mut contour_session =
        GraphSession::new_outputs(contour_graph, foreground_texture, contour_outputs, 1)
            .unwrap_or_else(|error| {
                panic!("paged labels must feed the graph contour suffix: {error}")
            });
    contour_session
        .submit_outputs(FrameDesc { index: 1, ..frame }, foreground_rgba8)
        .unwrap();
    let contour_batch = loop {
        if let Some(batch) = contour_session.poll_outputs_completed().unwrap() {
            break batch;
        }
        std::thread::yield_now();
    };
    let mut contour_values = contour_batch.outputs.into_iter();
    let GraphOutputValue::Buffer(edge_records) = contour_values.next().unwrap().value else {
        panic!("paged contour records must be a storage buffer");
    };
    let GraphOutputValue::Buffer(paged_label_readback) = contour_values.next().unwrap().value
    else {
        panic!("paged labels must remain available for contour decoding");
    };
    let paged_label_readback = paged_label_readback.into_u32s().unwrap();
    let paged_rings = paged_contours
        .decode(
            &edge_records.into_u32s().unwrap(),
            Some(&paged_label_readback),
        )
        .unwrap();
    assert_eq!(
        paged_rings, full_frame.1,
        "paged contour suffix must match full-frame rings"
    );
}

#[cfg(feature = "wgpu")]
#[test]
fn object_marker_paged_session_rejects_host_budget_before_backend_creation() {
    use motionforge::GraphSession;
    use motionforge::graph::ObjectMarkerPagedOptions;

    let desc = TextureDesc::rgba8_2d(33, 17, TextureUsage::SAMPLED | TextureUsage::COPY_DST);
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(desc).unwrap();
    graph
        .add_upload(input, vec![0; desc.byte_size().unwrap()])
        .unwrap();
    let output = graph.attach(ObjectMarkerNode::new(input)).unwrap();
    let error = match GraphSession::new_object_marker_paged(
        graph,
        input,
        output,
        ObjectMarkerPagedOptions {
            scratch_directory: std::env::temp_dir(),
            maximum_scratch_payload_bytes: u64::MAX,
            maximum_host_payload_bytes: 1,
            maximum_gpu_payload_bytes: u64::MAX,
            maximum_transfer_staging_bytes: u64::MAX,
        },
    ) {
        Err(error) => error,
        Ok(_) => panic!("undersized host quota must fail before any backend is created"),
    };
    assert!(matches!(
        error,
        motionforge::ProcessingSessionError::KnownPayloadBudgetExceeded {
            category: KnownPayloadBudgetCategory::HostOwned,
            maximum_bytes: 1,
            ..
        }
    ));

    let make_graph = || {
        let mut graph = RenderGraph::new();
        let input = graph.import_texture(desc).unwrap();
        graph
            .add_upload(input, vec![0; desc.byte_size().unwrap()])
            .unwrap();
        let output = graph.attach(ObjectMarkerNode::new(input)).unwrap();
        (graph, input, output)
    };
    let (estimate_graph, _, _) = make_graph();
    let complete_plan_payload = estimate_graph
        .finish()
        .unwrap()
        .known_execution_payload_estimate(&[])
        .unwrap()
        .total_bytes;
    let (graph, input, output) = make_graph();
    let error = match GraphSession::new_object_marker_paged(
        graph,
        input,
        output,
        ObjectMarkerPagedOptions {
            scratch_directory: std::env::temp_dir(),
            maximum_scratch_payload_bytes: u64::MAX,
            maximum_host_payload_bytes: u64::MAX,
            maximum_gpu_payload_bytes: complete_plan_payload,
            maximum_transfer_staging_bytes: u64::MAX,
        },
    ) {
        Err(error) => error,
        Ok(_) => panic!("phase-overlap GPU quota must fail before backend creation"),
    };
    assert!(matches!(
        error,
        motionforge::ProcessingSessionError::PlanPayloadBudgetExceeded {
            limit_bytes,
            estimated_bytes,
        } if limit_bytes == complete_plan_payload && estimated_bytes > complete_plan_payload
    ));

    let (graph, input, output) = make_graph();
    let error = match GraphSession::new_object_marker_paged(
        graph,
        input,
        output,
        ObjectMarkerPagedOptions {
            scratch_directory: std::env::temp_dir(),
            maximum_scratch_payload_bytes: u64::MAX,
            maximum_host_payload_bytes: u64::MAX,
            maximum_gpu_payload_bytes: 0,
            maximum_transfer_staging_bytes: u64::MAX,
        },
    ) {
        Err(error) => error,
        Ok(_) => panic!("zero GPU quota must be rejected before backend creation"),
    };
    assert!(matches!(
        error,
        motionforge::ProcessingSessionError::PlanPayloadBudgetExceeded { limit_bytes: 0, .. }
    ));

    let (graph, input, output) = make_graph();
    let error = match GraphSession::new_object_marker_paged(
        graph,
        input,
        output,
        ObjectMarkerPagedOptions {
            scratch_directory: std::env::temp_dir(),
            maximum_scratch_payload_bytes: u64::MAX,
            maximum_host_payload_bytes: u64::MAX,
            maximum_gpu_payload_bytes: u64::MAX,
            maximum_transfer_staging_bytes: 0,
        },
    ) {
        Err(error) => error,
        Ok(_) => panic!("zero staging quota must be rejected before backend creation"),
    };
    assert!(matches!(
        error,
        motionforge::ProcessingSessionError::KnownPayloadBudgetExceeded {
            category: KnownPayloadBudgetCategory::TransferStaging,
            maximum_bytes: 0,
            ..
        }
    ));
}

#[cfg(feature = "wgpu")]
#[test]
fn object_marker_paged_session_preflights_exact_scratch_payload_before_backend_creation() {
    use motionforge::GraphSession;
    use motionforge::graph::ObjectMarkerPagedOptions;

    let (width, height) = (33_u32, 17_u32);
    let required_scratch_bytes = u64::from(width) * u64::from(height) * 8;
    let desc = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(desc).unwrap();
    graph
        .add_upload(input, vec![0; desc.byte_size().unwrap()])
        .unwrap();
    let output = graph.attach(ObjectMarkerNode::new(input)).unwrap();

    let result = GraphSession::new_object_marker_paged(
        graph,
        input,
        output,
        ObjectMarkerPagedOptions {
            scratch_directory: std::env::temp_dir(),
            maximum_scratch_payload_bytes: required_scratch_bytes - 1,
            maximum_host_payload_bytes: u64::MAX,
            maximum_gpu_payload_bytes: u64::MAX,
            maximum_transfer_staging_bytes: u64::MAX,
        },
    );
    let error = match result {
        Ok(_) => panic!("one byte below two full u32 generations must fail before backend setup"),
        Err(error) => error,
    };

    assert!(matches!(
        error,
        motionforge::ProcessingSessionError::KnownPayloadBudgetExceeded {
            category: KnownPayloadBudgetCategory::ScratchStorage,
            requested_bytes,
            maximum_bytes,
            ..
        } if requested_bytes == required_scratch_bytes && maximum_bytes == required_scratch_bytes - 1
    ));
}

#[cfg(feature = "wgpu")]
#[test]
fn object_marker_paged_gpu_preflight_is_stable_across_format_solver_contour_and_extent_matrix() {
    use motionforge::GraphSession;
    use motionforge::graph::ObjectMarkerPagedOptions;

    let scratch_directory = std::env::temp_dir();
    for (width, height) in [(33_u32, 17_u32), (65, 49)] {
        for format in [
            PixelFormat::Rgba8,
            PixelFormat::Rgba16,
            PixelFormat::Rgba16Float,
            PixelFormat::Rgba32Float,
        ] {
            for component_solver in [
                ObjectMarkerComponentSolver::Synchronous,
                ObjectMarkerComponentSolver::PointerJumping,
                ObjectMarkerComponentSolver::ResidentTiled,
            ] {
                for include_contours in [false, true] {
                    let descriptor = TextureDesc {
                        dimension: motionforge::ResourceDimension::D2,
                        extent: Extent::new_2d(width, height),
                        format,
                        usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
                        mip_levels: 1,
                        array_layers: 1,
                    };
                    let make_graph = || {
                        let mut graph = RenderGraph::new();
                        let input = graph.import_texture(descriptor).unwrap();
                        graph
                            .add_upload(input, vec![0; descriptor.byte_size().unwrap()])
                            .unwrap();
                        let output = graph
                            .attach(ObjectMarkerNode::with_config(
                                input,
                                ObjectMarkerConfig {
                                    component_solver,
                                    include_contours,
                                    ..ObjectMarkerConfig::default()
                                },
                            ))
                            .unwrap();
                        (graph, input, output)
                    };
                    let pixels = u64::from(width) * u64::from(height);
                    let options = |maximum_gpu_payload_bytes| ObjectMarkerPagedOptions {
                        scratch_directory: scratch_directory.clone(),
                        maximum_scratch_payload_bytes: pixels * 8,
                        maximum_host_payload_bytes: u64::MAX,
                        maximum_gpu_payload_bytes,
                        maximum_transfer_staging_bytes: u64::MAX,
                    };
                    let (graph, input, output) = make_graph();
                    let estimate = match GraphSession::new_object_marker_paged(
                        graph,
                        input,
                        output,
                        options(0),
                    ) {
                        Err(motionforge::ProcessingSessionError::PlanPayloadBudgetExceeded {
                            limit_bytes: 0,
                            estimated_bytes,
                        }) => estimated_bytes,
                        Err(error) => panic!(
                            "unexpected preflight failure for {width}x{height}, {format:?}, {component_solver:?}, contours={include_contours}: {error}"
                        ),
                        Ok(_) => panic!(
                            "zero GPU quota must reject {width}x{height}, {format:?}, {component_solver:?}, contours={include_contours} before backend initialization"
                        ),
                    };
                    assert!(estimate > 0);

                    if include_contours {
                        let (graph, _, _) = make_graph();
                        let full_plan_payload = graph
                            .finish()
                            .unwrap()
                            .known_execution_payload_estimate(&[])
                            .unwrap()
                            .total_bytes;
                        assert!(estimate >= full_plan_payload);
                        let (graph, input, output) = make_graph();
                        assert!(
                            matches!(
                                GraphSession::new_object_marker_paged(
                                    graph,
                                    input,
                                    output,
                                    options(full_plan_payload),
                                ),
                                Err(motionforge::ProcessingSessionError::PlanPayloadBudgetExceeded {
                                    limit_bytes,
                                    estimated_bytes,
                                }) if limit_bytes == full_plan_payload && estimated_bytes > full_plan_payload
                            ),
                            "contour child overlap must exceed the complete single-plan estimate"
                        );
                    }

                    let (graph, input, output) = make_graph();
                    assert!(
                        matches!(
                            GraphSession::new_object_marker_paged(
                                graph,
                                input,
                                output,
                                options(estimate - 1),
                            ),
                            Err(motionforge::ProcessingSessionError::PlanPayloadBudgetExceeded {
                                limit_bytes,
                                estimated_bytes,
                            }) if limit_bytes == estimate - 1 && estimated_bytes == estimate
                        ),
                        "one-byte-under aggregate GPU quota must reject the same plan estimate"
                    );
                }
            }
        }
    }
}

#[cfg(feature = "wgpu")]
#[test]
fn object_marker_paged_preflight_accounts_for_production_extent_phase_overlap() {
    use motionforge::GraphSession;
    use motionforge::graph::ObjectMarkerPagedOptions;

    let scratch_directory = std::env::temp_dir();
    for (width, height) in [(640_u32, 360_u32), (1920, 1080)] {
        for include_contours in [false, true] {
            let descriptor = TextureDesc {
                dimension: ResourceDimension::D2,
                extent: Extent::new_2d(width, height),
                format: PixelFormat::Rgba8,
                usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
                mip_levels: 1,
                array_layers: 1,
            };
            let make_graph = || {
                let mut graph = RenderGraph::new();
                let input = graph.import_texture(descriptor).unwrap();
                graph
                    .add_upload(input, vec![0; descriptor.byte_size().unwrap()])
                    .unwrap();
                let output = graph
                    .attach(ObjectMarkerNode::with_config(
                        input,
                        ObjectMarkerConfig {
                            component_solver: ObjectMarkerComponentSolver::ResidentTiled,
                            include_contours,
                            ..ObjectMarkerConfig::default()
                        },
                    ))
                    .unwrap();
                (graph, input, output)
            };
            let pixels = u64::from(width) * u64::from(height);
            let options = |maximum_gpu_payload_bytes| ObjectMarkerPagedOptions {
                scratch_directory: scratch_directory.clone(),
                maximum_scratch_payload_bytes: pixels * 8,
                maximum_host_payload_bytes: u64::MAX,
                maximum_gpu_payload_bytes,
                maximum_transfer_staging_bytes: u64::MAX,
            };

            let (graph, _, _) = make_graph();
            let full_plan_payload = graph
                .finish()
                .unwrap()
                .known_execution_payload_estimate(&[])
                .unwrap()
                .total_bytes;
            let (graph, input, output) = make_graph();
            let complete_plan_rejection = match GraphSession::new_object_marker_paged(
                graph,
                input,
                output,
                options(0),
            ) {
                Err(motionforge::ProcessingSessionError::PlanPayloadBudgetExceeded {
                    limit_bytes: 0,
                    estimated_bytes,
                }) => estimated_bytes,
                Err(error) => panic!(
                    "unexpected production-size preflight failure for {width}x{height}, contours={include_contours}: {error}"
                ),
                Ok(_) => panic!(
                    "zero GPU quota must reject {width}x{height}, contours={include_contours} before backend initialization"
                ),
            };

            assert_eq!(complete_plan_rejection, full_plan_payload);
            let estimated_bytes = if include_contours {
                let (graph, input, output) = make_graph();
                match GraphSession::new_object_marker_paged(
                    graph,
                    input,
                    output,
                    options(full_plan_payload),
                ) {
                    Err(motionforge::ProcessingSessionError::PlanPayloadBudgetExceeded {
                        limit_bytes,
                        estimated_bytes,
                    }) => {
                        assert_eq!(limit_bytes, full_plan_payload);
                        estimated_bytes
                    }
                    Err(error) => panic!(
                        "unexpected contour overlap preflight failure for {width}x{height}: {error}"
                    ),
                    Ok(_) => panic!(
                        "contour phase overlap must exceed single-plan payload at {width}x{height}"
                    ),
                }
            } else {
                complete_plan_rejection
            };

            assert!(
                estimated_bytes >= full_plan_payload,
                "paged phase estimate {estimated_bytes} must cover complete plan payload {full_plan_payload} at {width}x{height}"
            );
            if include_contours {
                assert!(
                    estimated_bytes > full_plan_payload,
                    "contour phase overlap must reserve more than the single-plan payload at {width}x{height}"
                );
            }

            let (graph, input, output) = make_graph();
            assert!(
                matches!(
                    GraphSession::new_object_marker_paged(
                        graph,
                        input,
                        output,
                        options(estimated_bytes - 1),
                    ),
                    Err(motionforge::ProcessingSessionError::PlanPayloadBudgetExceeded {
                        limit_bytes,
                        estimated_bytes: rejected_estimate,
                    }) if limit_bytes == estimated_bytes - 1 && rejected_estimate == estimated_bytes
                ),
                "one byte below the production-size estimate must reject before backend initialization"
            );
        }
    }
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_object_marker_paged_graph_session_publishes_only_final_labels_and_contours() {
    use motionforge::graph::{ObjectMarkerPagedOptions, ObjectMarkerPagedProgress};
    use motionforge::prelude::{AlphaMode, ColorMetadata, ColorSpace, FrameDesc, Timestamp};
    use motionforge::{GraphOutputValue, GraphSession};

    let (width, height) = (33_u32, 17_u32);
    let mut pixels = [0, 0, 0, 255].repeat((width * height) as usize);
    for (minimum_x, maximum_x) in [(2_u32, 14_u32), (18, 30)] {
        for y in 3..14 {
            for x in minimum_x..=maximum_x {
                let offset = ((y * width + x) * 4) as usize;
                pixels[offset..offset + 4].copy_from_slice(&[255; 4]);
            }
        }
    }
    for y in 7..=9 {
        for x in 15..=17 {
            let offset = ((y * width + x) * 4) as usize;
            pixels[offset..offset + 4].copy_from_slice(&[255; 4]);
        }
    }

    let descriptor = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor).unwrap();
    graph.add_upload(input, pixels.clone()).unwrap();
    let output = graph.attach(ObjectMarkerNode::new(input)).unwrap();
    let contours = output
        .contours
        .expect("the default Object Marker graph emits contours");
    let mut session = match GraphSession::new_object_marker_paged(
        graph,
        input,
        output,
        ObjectMarkerPagedOptions {
            scratch_directory: std::env::temp_dir(),
            maximum_scratch_payload_bytes: u64::from(width) * u64::from(height) * 8,
            maximum_host_payload_bytes: 1_000_000,
            maximum_gpu_payload_bytes: 1_000_000_000,
            maximum_transfer_staging_bytes: 1_000_000,
        },
    ) {
        Ok(session) => session,
        Err(error) if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") => {
            panic!("required GPU cannot create paged Object Marker session: {error}");
        }
        Err(error) => {
            eprintln!("skipping paged Object Marker GraphSession integration: {error}");
            return;
        }
    };
    let frame = FrameDesc {
        image: descriptor,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(12.5),
        index: 73,
    };
    assert!(matches!(
        session.known_payload_estimate(),
        Err(motionforge::ProcessingSessionError::UnsupportedCapability {
            capability: motionforge::SessionCapability::PagedObjectMarker
        })
    ));
    let mut oversized_input = Vec::with_capacity(1_000_001);
    oversized_input.extend_from_slice(&pixels);
    assert!(matches!(
        session.submit_outputs(frame, oversized_input),
        Err(
            motionforge::ProcessingSessionError::KnownPayloadBudgetExceeded {
                category: KnownPayloadBudgetCategory::HostOwned,
                ..
            }
        )
    ));
    assert_eq!(
        session.pending_len(),
        0,
        "budget rejection must not mutate session state"
    );
    session.submit_outputs(frame, pixels.clone()).unwrap();
    assert_eq!(
        session.pending_len(),
        1,
        "paged phases retain one frame lease"
    );
    assert!(matches!(
        session.submit_outputs(frame, pixels.clone()),
        Err(motionforge::ProcessingSessionError::QueueFull { capacity: 1 })
    ));
    let page_deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while session.object_marker_paged_progress()
        != Some(ObjectMarkerPagedProgress::WatershedPageInFlight)
    {
        assert!(
            std::time::Instant::now() < page_deadline,
            "pipeline must reach an in-flight watershed page before cancellation"
        );
        assert!(
            session.poll_outputs_completed().unwrap().is_none(),
            "intermediate phases must not publish a partial batch"
        );
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    session.cancel_object_marker_paged().unwrap();
    let mut cancelled = false;
    let cancellation_deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while std::time::Instant::now() < cancellation_deadline {
        match session.poll_outputs_completed() {
            Ok(Some(_)) => panic!("cancelled paged pipeline must not publish intermediate data"),
            Ok(None) => std::thread::sleep(std::time::Duration::from_millis(1)),
            Err(motionforge::ProcessingSessionError::ObjectMarkerPaged(error))
                if matches!(
                    *error,
                    motionforge::graph::ObjectWatershedPagedSessionError::Cancelled
                ) =>
            {
                cancelled = true;
                break;
            }
            Err(error) => panic!("unexpected paged cancellation error: {error}"),
        }
    }
    assert!(
        cancelled,
        "cancellation must retire active work within bounded polling"
    );
    assert_eq!(
        session.pending_len(),
        0,
        "cancellation retires the frame lease"
    );

    session.submit_outputs(frame, pixels.clone()).unwrap();
    let batch = loop {
        if let Some(batch) = session.poll_outputs_completed().unwrap() {
            break batch;
        }
        std::thread::yield_now();
    };
    assert_eq!(
        batch.descriptor, frame,
        "all phases retain the input frame identity"
    );
    assert_eq!(batch.outputs.len(), 2, "only final outputs are published");
    assert_eq!(batch.outputs[0].name, "labels_and_status");
    assert_eq!(batch.outputs[1].name, "contours");
    let mut outputs = batch.outputs.into_iter();
    let GraphOutputValue::Buffer(labels) = outputs.next().unwrap().value else {
        panic!("final labels must be a storage-buffer readback");
    };
    let labels = labels.into_u32s().unwrap();
    assert_eq!(labels.len(), (width * height + 1) as usize);
    assert_eq!(
        labels.last(),
        Some(&0),
        "the final watershed status must be zero"
    );
    let GraphOutputValue::Buffer(edge_records) = outputs.next().unwrap().value else {
        panic!("final contour records must be a storage-buffer readback");
    };
    let edge_records = edge_records.into_u32s().unwrap();
    assert_eq!(edge_records.len() * 4, contours.byte_len as usize);

    let reference = execute_gpu_object_marker_with_contours(
        width,
        height,
        &pixels,
        ObjectMarkerConfig::default(),
    )
    .expect("required GPU must execute the full-frame Object Marker reference");
    assert_eq!(
        labels, reference.0,
        "paged labels must match full-frame labels"
    );
    let actual_rings = contours.decode(&edge_records, Some(&labels)).unwrap();
    assert_eq!(
        actual_rings, reference.1,
        "final contour rings must match exactly"
    );
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_object_marker_paged_graph_session_supports_contours_disabled() {
    use motionforge::graph::ObjectMarkerPagedOptions;
    use motionforge::prelude::{AlphaMode, ColorMetadata, ColorSpace, FrameDesc, Timestamp};
    use motionforge::{GraphOutputValue, GraphSession};

    let (width, height) = (33_u32, 17_u32);
    let mut pixels = [0, 0, 0, 255].repeat((width * height) as usize);
    for (minimum_x, maximum_x) in [(3_u32, 12_u32), (20, 29)] {
        for y in 3..14 {
            for x in minimum_x..=maximum_x {
                let offset = ((y * width + x) * 4) as usize;
                pixels[offset..offset + 4].copy_from_slice(&[255; 4]);
            }
        }
    }
    let descriptor = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(descriptor).unwrap();
    graph.add_upload(input, pixels.clone()).unwrap();
    let output = graph
        .attach(ObjectMarkerNode::with_config(
            input,
            ObjectMarkerConfig {
                include_contours: false,
                ..ObjectMarkerConfig::default()
            },
        ))
        .unwrap();
    assert!(output.contours.is_none());
    let mut session = match GraphSession::new_object_marker_paged(
        graph,
        input,
        output,
        ObjectMarkerPagedOptions {
            scratch_directory: std::env::temp_dir(),
            maximum_scratch_payload_bytes: u64::from(width) * u64::from(height) * 8,
            maximum_host_payload_bytes: 1_000_000,
            maximum_gpu_payload_bytes: 1_000_000_000,
            maximum_transfer_staging_bytes: 1_000_000,
        },
    ) {
        Ok(session) => session,
        Err(error) if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") => {
            panic!("required GPU cannot create paged no-contour session: {error}");
        }
        Err(error) => {
            eprintln!("skipping paged no-contour integration: {error}");
            return;
        }
    };
    let frame = FrameDesc {
        image: descriptor,
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    session.submit_outputs(frame, pixels.clone()).unwrap();
    let batch = loop {
        if let Some(batch) = session.poll_outputs_completed().unwrap() {
            break batch;
        }
        std::thread::yield_now();
    };
    assert_eq!(batch.outputs.len(), 1);
    assert_eq!(batch.outputs[0].name, "labels_and_status");
    let GraphOutputValue::Buffer(labels) = batch.outputs.into_iter().next().unwrap().value else {
        panic!("final labels must be a storage-buffer readback");
    };
    let labels = labels.into_u32s().unwrap();
    assert_eq!(labels.last(), Some(&0));
    let reference = execute_gpu_object_marker_with_contours(
        width,
        height,
        &pixels,
        ObjectMarkerConfig::default(),
    )
    .expect("required GPU must execute full-frame contour reference");
    assert_eq!(labels, reference.0);
}

#[test]
fn object_marker_node_attaches_contours_above_the_previous_portable_pixel_ceiling() {
    let (width, height) = (2048, 1366);
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED))
        .unwrap();
    let output = graph
        .attach(ObjectMarkerNode::with_config(
            input,
            ObjectMarkerConfig::default(),
        ))
        .expect("high-level node must not impose the removed portable contour pixel ceiling");
    let contours = output.contours.expect("default node config emits contours");
    assert_eq!(contours.width, width);
    assert_eq!(contours.height, height);
    assert_eq!(contours.byte_len, u64::from(width) * u64::from(height) * 32);

    let plan = graph.finish().unwrap();
    assert!(plan.passes().iter().any(|pass| matches!(
        pass,
        motionforge::graph::Pass::BufferCompute(compute)
            if compute.shader.as_str() == "motionforge.object_cell_edges.cycle_jump"
    )));
    assert_eq!(contours.byte_len, u64::from(width) * u64::from(height) * 32);
    assert_eq!(
        plan.buffers().iter().map(|buffer| buffer.desc.size).max(),
        Some(contours.byte_len),
        "direct-index contour scratch must not exceed the public wire buffer"
    );
}

#[test]
fn object_marker_outputs_support_backend_free_known_payload_preflight() {
    let image = TextureDesc::rgba8_2d(1, 1, TextureUsage::SAMPLED | TextureUsage::COPY_DST);
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(image).unwrap();
    graph.add_upload(input, vec![255, 255, 255, 255]).unwrap();
    let output = graph
        .attach(ObjectMarkerNode::with_config(
            input,
            ObjectMarkerConfig::default(),
        ))
        .unwrap();
    let label_bytes = graph
        .buffer_desc(output.labels_and_status)
        .expect("Object Marker labels are a declared graph buffer")
        .size;
    let contours = output.contours.expect("default output includes contours");
    let outputs = GraphOutputs::try_new(vec![
        OutputBinding::new(
            "labels_and_status",
            OutputResource::Buffer(output.labels_and_status),
        )
        .with_buffer_range(motionforge::BufferRange::new(0, label_bytes)),
        OutputBinding::new("contours", OutputResource::Buffer(contours.buffer))
            .with_buffer_range(motionforge::BufferRange::new(0, contours.byte_len)),
    ])
    .unwrap();

    let result = motionforge::GraphSession::preflight_outputs_with_known_payload_budget(
        graph,
        input,
        outputs,
        1,
        KnownPayloadBudget {
            max_active_gpu_payload_bytes: 0,
            max_transfer_staging_bytes: u64::MAX,
            max_host_owned_payload_bytes: u64::MAX,
            max_idle_backend_pool_payload_bytes: 0,
        },
    );
    let error = match result {
        Ok(()) => panic!("Object Marker plan resources exceed a zero-byte active budget"),
        Err(error) => error,
    };
    assert!(matches!(
        error,
        motionforge::ProcessingSessionError::KnownPayloadBudgetExceeded {
            category: KnownPayloadBudgetCategory::ActiveGpu,
            current_bytes: 0,
            requested_bytes,
            maximum_bytes: 0,
        } if requested_bytes > 0
    ));
}

#[test]
fn object_marker_node_declares_named_gpu_outputs_and_rejects_invalid_budget_without_mutation() {
    assert_eq!(ObjectMarkerConfig::default().threshold, 128);
    assert_eq!(ObjectMarkerConfig::default().cleanup_radius, 1);
    assert_eq!(ObjectMarkerConfig::default().peak_radius, 2);
    assert_eq!(
        ObjectMarkerConfig::default().mask_source,
        ObjectMarkerMaskSource::Luminance
    );
    assert_eq!(
        ObjectMarkerConfig::default().cleanup_shape,
        ObjectMarkerCleanupShape::Ellipse
    );
    assert_eq!(
        ObjectMarkerConfig::default().component_solver,
        ObjectMarkerComponentSolver::PointerJumping
    );
    assert_eq!(ObjectMarkerConfig::default().component_iteration_budget, 32);
    assert_eq!(
        ObjectMarkerConfig::default().watershed_iteration_budget,
        256
    );
    assert!(ObjectMarkerConfig::default().include_contours);
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(17, 9, TextureUsage::SAMPLED))
        .unwrap();
    let error = graph
        .attach(ObjectMarkerNode::with_config(
            input,
            ObjectMarkerConfig {
                component_iteration_budget: 0,
                ..ObjectMarkerConfig::default()
            },
        ))
        .unwrap_err();
    assert!(matches!(
        error,
        motionforge::graph::ObjectMarkerError::InvalidSetting { .. }
    ));
    let error = graph
        .attach(ObjectMarkerNode::with_config(
            input,
            ObjectMarkerConfig {
                watershed_iteration_budget: 0,
                ..ObjectMarkerConfig::default()
            },
        ))
        .unwrap_err();
    assert!(matches!(
        error,
        motionforge::graph::ObjectMarkerError::InvalidSetting { .. }
    ));
    let output = graph
        .attach(ObjectMarkerNode::with_config(
            input,
            ObjectMarkerConfig {
                component_solver: ObjectMarkerComponentSolver::Synchronous,
                peak_radius: 3,
                component_iteration_budget: 3,
                watershed_iteration_budget: 7,
                ..ObjectMarkerConfig::default()
            },
        ))
        .unwrap();
    assert_eq!(
        graph.buffer_desc(output.labels_and_status).unwrap().size,
        (17 * 9 + 1) * 4
    );
    let contours = output.contours.unwrap();
    assert_eq!(contours.label_buffer, Some(output.labels_and_status));
    assert_eq!(contours.width, 17);
    assert_eq!(contours.height, 9);
    assert_eq!(contours.byte_len, 17 * 9 * 4 * 8);

    let plan = graph.finish().unwrap();
    let compute_passes: Vec<_> = plan
        .passes()
        .iter()
        .filter_map(|pass| match pass {
            motionforge::graph::Pass::Compute(pass) => Some(pass),
            _ => None,
        })
        .collect();
    let buffer_passes: Vec<_> = plan
        .passes()
        .iter()
        .filter_map(|pass| match pass {
            motionforge::graph::Pass::BufferCompute(pass) => Some(pass),
            _ => None,
        })
        .collect();
    let mixed_passes: Vec<_> = plan
        .passes()
        .iter()
        .filter_map(|pass| match pass {
            motionforge::graph::Pass::MixedCompute(pass) => Some(pass),
            _ => None,
        })
        .collect();
    let compute = |shader: &str| {
        compute_passes
            .iter()
            .copied()
            .find(|pass| pass.shader.as_str() == shader)
            .unwrap_or_else(|| panic!("missing compute shader {shader}"))
    };
    let buffer = |shader: &str| {
        buffer_passes
            .iter()
            .copied()
            .find(|pass| pass.shader.as_str() == shader)
            .unwrap_or_else(|| panic!("missing buffer shader {shader}"))
    };
    let mixed = |shader: &str| {
        mixed_passes
            .iter()
            .copied()
            .find(|pass| pass.shader.as_str() == shader)
            .unwrap_or_else(|| panic!("missing mixed shader {shader}"))
    };

    let opening: Vec<_> = compute_passes
        .iter()
        .copied()
        .filter(|pass| pass.shader.as_str() == "motionforge.morphology")
        .collect();
    assert_eq!(opening.len(), 2);
    assert_eq!(opening[0].reads, [input]);
    assert_eq!(opening[1].reads, opening[0].writes);
    assert_eq!(opening[0].writes, opening[1].reads);
    assert_eq!(opening[0].workgroups, [2, 1, 1]);
    assert_eq!(&opening[0].parameters[8..12], &1_u32.to_ne_bytes());
    assert_eq!(&opening[0].parameters[16..20], &1_u32.to_ne_bytes());
    assert_eq!(&opening[0].parameters[20..24], &0_u32.to_ne_bytes());
    assert_eq!(&opening[0].parameters[40..44], &1_u32.to_ne_bytes());
    assert_eq!(&opening[1].parameters[16..20], &0_u32.to_ne_bytes());

    let mut configurable_graph = RenderGraph::new();
    let configurable_input = configurable_graph
        .import_texture(TextureDesc::rgba8_2d(17, 9, TextureUsage::SAMPLED))
        .unwrap();
    configurable_graph
        .attach(ObjectMarkerNode::with_config(
            configurable_input,
            ObjectMarkerConfig {
                mask_source: ObjectMarkerMaskSource::RedChannel,
                cleanup_shape: ObjectMarkerCleanupShape::Rectangle,
                component_solver: ObjectMarkerComponentSolver::PointerJumping,
                component_iteration_budget: 3,
                include_contours: false,
                ..ObjectMarkerConfig::default()
            },
        ))
        .unwrap();
    let configurable_plan = configurable_graph.finish().unwrap();
    let configurable_opening = configurable_plan
        .passes()
        .iter()
        .filter_map(|pass| match pass {
            motionforge::graph::Pass::Compute(pass)
                if pass.shader.as_str() == "motionforge.morphology" =>
            {
                Some(pass)
            }
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(configurable_opening.len(), 2);
    assert_eq!(
        &configurable_opening[0].parameters[20..24],
        &1_u32.to_ne_bytes()
    );
    assert_eq!(
        &configurable_opening[0].parameters[40..44],
        &0_u32.to_ne_bytes()
    );
    let pointer_jump_rounds = configurable_plan
        .passes()
        .iter()
        .filter(|pass| match pass {
            motionforge::graph::Pass::BufferCompute(pass) => {
                pass.shader.as_str() == "motionforge.object_components_pointer_jump"
                    && pass.label.starts_with("object components iteration ")
            }
            _ => false,
        })
        .count();
    assert_eq!(
        pointer_jump_rounds, 6,
        "two component operations × three configured initial rounds"
    );
    assert_eq!(
        configurable_plan.runtime_repeat_regions().len(),
        3,
        "foreground and marker pointer-jump stages plus watershed have separate status regions"
    );

    let distance_rows = mixed("motionforge.object_distance_linear_rows");
    let distance_columns = mixed("motionforge.object_distance_linear_columns");
    assert_eq!(distance_rows.reads, opening[1].writes);
    assert_eq!(distance_columns.reads, distance_rows.writes);
    assert_eq!(distance_rows.workgroups, [1, 9, 1]);
    assert_eq!(distance_columns.workgroups, [3, 1, 1]);

    let gaussian_horizontal: Vec<_> = compute_passes
        .iter()
        .copied()
        .filter(|pass| pass.shader.as_str() == "motionforge.gaussian.horizontal")
        .collect();
    let gaussian_vertical: Vec<_> = compute_passes
        .iter()
        .copied()
        .filter(|pass| pass.shader.as_str() == "motionforge.gaussian.vertical")
        .collect();
    assert_eq!(gaussian_horizontal.len(), 1);
    assert_eq!(gaussian_vertical.len(), 1);
    assert_eq!(gaussian_horizontal[0].reads, distance_columns.writes);
    assert_eq!(gaussian_vertical[0].reads, gaussian_horizontal[0].writes);
    let smoothed_distance = gaussian_vertical[0].writes[0];

    let peaks = compute("motionforge.object_distance_peaks");
    assert_eq!(peaks.reads, [smoothed_distance, distance_columns.writes[0]]);
    assert_eq!(peaks.workgroups, [2, 1, 1]);
    assert_eq!(&peaks.parameters[..4], &3_u32.to_ne_bytes());

    let fallback = mixed("motionforge.object_marker_fallback");
    assert_eq!(fallback.reads, peaks.writes);
    assert_eq!(fallback.workgroups, [2, 1, 1]);
    assert_eq!(fallback.parameters, []);
    let component_initializers: Vec<_> = mixed_passes
        .iter()
        .copied()
        .filter(|pass| pass.shader.as_str() == "motionforge.object_components_init")
        .collect();
    assert_eq!(component_initializers.len(), 2);
    assert_eq!(component_initializers[0].reads, opening[1].writes);
    assert_eq!(component_initializers[1].reads, fallback.writes);

    for shader in [
        "motionforge.object_marker_max",
        "motionforge.object_marker_argmax",
    ] {
        let pass = mixed(shader);
        assert_eq!(
            pass.reads,
            [smoothed_distance],
            "marker fallback must reuse the distance texture already blurred for peak detection"
        );
    }
    assert!(
        component_initializers
            .iter()
            .all(|pass| pass.workgroups == [2, 1, 1])
    );
    assert_eq!(
        buffer_passes
            .iter()
            .filter(|pass| pass.shader.as_str() == "motionforge.object_components_propagate")
            .count(),
        134,
        "six initial rounds plus two 64-round repeat chunks"
    );
    assert!(
        buffer_passes
            .iter()
            .filter(|pass| pass.shader.as_str() == "motionforge.object_components_propagate")
            .all(|pass| pass.workgroups == [2, 1, 1] && pass.parameters.is_empty())
    );

    let watershed_init = mixed("motionforge.object_watershed_init");
    assert_eq!(watershed_init.reads, opening[1].writes);
    assert_eq!(watershed_init.workgroups, [2, 1, 1]);
    let watershed_iterations: Vec<_> = buffer_passes
        .iter()
        .copied()
        .filter(|pass| pass.shader.as_str() == "motionforge.object_watershed_propagate")
        .collect();
    assert_eq!(watershed_iterations.len(), 71);
    assert!(
        watershed_iterations
            .iter()
            .all(|pass| pass.workgroups == [2, 1, 1] && pass.parameters.is_empty())
    );
    let repeat_region = &plan.runtime_repeat_regions()[2];
    assert_eq!(repeat_region.rounds_per_chunk, 64);
    assert_eq!(repeat_region.chunks_per_submission, 4);
    assert_eq!(repeat_region.initial_passes.len(), 2);
    assert_eq!(repeat_region.passes.len(), 66);
    assert_eq!(repeat_region.condition_buffer, output.labels_and_status);
    assert_eq!(repeat_region.condition_offset, (17 * 9 * 4) as u64);
    assert!(repeat_region.maximum_repeats >= (17_u64 * 9).div_ceil(64));
    let watershed_check = buffer("motionforge.object_watershed_check");
    assert!(watershed_check.writes.contains(&output.labels_and_status));
    assert_eq!(watershed_check.workgroups, [2, 1, 1]);

    let contour_emit = mixed("motionforge.object_cell_edges.emit_labeled");
    assert_eq!(contour_emit.reads, opening[1].writes);
    assert_eq!(contour_emit.buffer_reads, [output.labels_and_status]);
    assert_eq!(contour_emit.workgroups, [2, 1, 1]);
    let contour_compact = mixed("motionforge.object_cell_edges.compact");
    assert_eq!(
        contour_compact.buffer_reads.len(),
        4,
        "compaction consumes direct-index successor, cycle, rank, and count arrays"
    );
    assert_eq!(contour_compact.buffer_writes.len(), 1);
    assert_eq!(contour_compact.workgroups, [3, 1, 1]);
    assert!(
        mixed_passes.iter().all(|pass| {
            pass.shader.as_str() != "motionforge.object_cell_edges.accumulate_area"
        })
    );
    assert_eq!(output.extent.width, 17);
    assert_eq!(output.extent.height, 9);
}

#[test]
fn object_marker_synchronous_components_register_ordered_runtime_regions() {
    let width = 17;
    let height = 9;
    let pixel_count = u64::from(width) * u64::from(height);
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED))
        .unwrap();
    graph
        .attach(ObjectMarkerNode::with_config(
            input,
            ObjectMarkerConfig {
                component_solver: ObjectMarkerComponentSolver::Synchronous,
                component_iteration_budget: 3,
                watershed_iteration_budget: 7,
                include_contours: false,
                ..ObjectMarkerConfig::default()
            },
        ))
        .unwrap();
    let plan = graph.finish().unwrap();

    let regions = plan.runtime_repeat_regions();
    assert_eq!(
        regions.len(),
        3,
        "foreground CCL, marker CCL, then watershed"
    );
    assert_ne!(regions[0].condition_buffer, regions[1].condition_buffer);
    assert_ne!(regions[1].condition_buffer, regions[2].condition_buffer);
    assert_ne!(regions[0].condition_buffer, regions[2].condition_buffer);
    assert_eq!(regions[0].condition_offset, pixel_count * 4);
    assert_eq!(regions[1].condition_offset, pixel_count * 4);
    assert_eq!(regions[2].condition_offset, pixel_count * 4);

    let pass_position = |pass_id| {
        plan.pass_ids()
            .iter()
            .position(|candidate| *candidate == pass_id)
            .expect("runtime pass must remain in the compiled plan")
    };
    let repeat_shader_names = regions
        .iter()
        .map(|region| {
            let positions = region
                .passes
                .iter()
                .map(|pass_id| pass_position(*pass_id))
                .collect::<Vec<_>>();
            assert!(positions.windows(2).all(|pair| pair[0] < pair[1]));
            positions
                .iter()
                .map(|position| match &plan.passes()[*position] {
                    motionforge::graph::Pass::BufferCompute(pass) => pass.shader.as_str(),
                    other => panic!("repeat region must contain buffer passes, got {other:?}"),
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    assert!(repeat_shader_names[0].contains(&"motionforge.object_components_propagate"));
    assert!(repeat_shader_names[1].contains(&"motionforge.object_components_propagate"));
    assert!(repeat_shader_names[2].contains(&"motionforge.object_watershed_propagate"));
    assert!(
        regions
            .iter()
            .all(|region| region.rounds_per_chunk % 2 == 0)
    );
    assert!(regions[0].maximum_repeats > 1);
    assert!(regions[1].maximum_repeats > 1);
    assert!(regions[2].maximum_repeats > 1);

    let initial_shader_names = regions
        .iter()
        .map(|region| {
            region
                .initial_passes
                .iter()
                .map(|pass_id| {
                    let position = pass_position(*pass_id);
                    match &plan.passes()[position] {
                        motionforge::graph::Pass::BufferCompute(pass) => pass.shader.as_str(),
                        other => {
                            panic!("initial convergence must use buffer passes, got {other:?}")
                        }
                    }
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    assert_eq!(
        initial_shader_names[0],
        [
            "motionforge.object_components_check",
            "motionforge.object_components_check_reduce",
        ]
    );
    assert_eq!(
        initial_shader_names[1],
        [
            "motionforge.object_components_check",
            "motionforge.object_components_check_reduce",
        ]
    );
    assert_eq!(
        initial_shader_names[2],
        [
            "motionforge.object_watershed_check",
            "motionforge.object_watershed_check_reduce",
        ]
    );

    let starts = regions
        .iter()
        .map(|region| {
            region
                .initial_passes
                .iter()
                .map(|pass_id| pass_position(*pass_id))
                .max()
                .expect("each runtime region has an initial convergence check")
        })
        .collect::<Vec<_>>();
    assert!(starts.windows(2).all(|pair| pair[0] < pair[1]));
}

#[test]
fn object_marker_resident_tiled_declares_five_ordered_convergence_regions() {
    use motionforge::graph::Pass;

    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(33, 33, TextureUsage::SAMPLED))
        .unwrap();
    let output = graph
        .attach(ObjectMarkerNode::with_config(
            input,
            ObjectMarkerConfig {
                component_solver: ObjectMarkerComponentSolver::ResidentTiled,
                component_iteration_budget: 2,
                watershed_iteration_budget: 2,
                include_contours: false,
                ..ObjectMarkerConfig::default()
            },
        ))
        .unwrap();
    let plan = graph.finish().unwrap();

    let regions = plan.runtime_repeat_regions();
    assert_eq!(
        regions.len(),
        5,
        "two CCL regions per candidate plus watershed"
    );
    assert_eq!(output.extent.width, 33);
    assert_eq!(output.extent.height, 33);
    assert!(output.contours.is_none());
    assert!(
        plan.buffers()
            .iter()
            .any(|buffer| buffer.id == output.labels_and_status)
    );

    let shaders_by_region = regions
        .iter()
        .map(|region| {
            region
                .passes
                .iter()
                .map(|pass_id| {
                    let position = plan
                        .pass_ids()
                        .iter()
                        .position(|candidate| candidate == pass_id)
                        .expect("runtime region pass remains in plan");
                    match &plan.passes()[position] {
                        Pass::BufferCompute(pass) => {
                            assert!(pass.workgroups.iter().all(|groups| *groups > 0));
                            pass.shader.as_str().to_owned()
                        }
                        Pass::MixedCompute(pass) => {
                            assert!(pass.workgroups.iter().all(|groups| *groups > 0));
                            if pass.shader.as_str()
                                == "motionforge.object_components_tiled_local_propagate"
                            {
                                assert_eq!(&pass.parameters[..8], &[33, 0, 0, 0, 33, 0, 0, 0]);
                            }
                            pass.shader.as_str().to_owned()
                        }
                        other => panic!("expected candidate compute pass, got {other:?}"),
                    }
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    assert!(
        shaders_by_region[0]
            .iter()
            .any(|shader| shader == "motionforge.object_components_tiled_local_propagate")
    );
    assert!(
        shaders_by_region[1]
            .iter()
            .any(|shader| shader == "motionforge.object_components_tiled_roots_merge")
    );
    assert!(
        shaders_by_region[2]
            .iter()
            .any(|shader| shader == "motionforge.object_components_tiled_local_propagate")
    );
    assert!(
        shaders_by_region[3]
            .iter()
            .any(|shader| shader == "motionforge.object_components_tiled_roots_merge")
    );
    assert!(
        shaders_by_region[4]
            .iter()
            .any(|shader| shader == "motionforge.object_watershed_propagate")
    );
    assert_eq!(
        plan.buffers()
            .iter()
            .find(|buffer| buffer.id == output.labels_and_status)
            .unwrap()
            .desc
            .size,
        4_360,
        "canonical output contains one word per pixel plus one status word"
    );
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_object_marker_mask_source_selects_luminance_or_red_channel() {
    let width = 17_u32;
    let height = 17_u32;
    let mut pixels = [0, 0, 0, 255].repeat((width * height) as usize);
    for y in 3..14 {
        for x in 3..14 {
            let offset = ((y * width + x) * 4) as usize;
            pixels[offset..offset + 4].copy_from_slice(&[255, 0, 0, 255]);
        }
    }

    let luminance =
        match execute_gpu_object_marker(width, height, &pixels, ObjectMarkerConfig::default()) {
            Some(labels) => labels,
            None => return,
        };
    let red = match execute_gpu_object_marker(
        width,
        height,
        &pixels,
        ObjectMarkerConfig {
            mask_source: ObjectMarkerMaskSource::RedChannel,
            include_contours: false,
            ..ObjectMarkerConfig::default()
        },
    ) {
        Some(labels) => labels,
        None => return,
    };
    let red_pointer_jump = match execute_gpu_object_marker(
        width,
        height,
        &pixels,
        ObjectMarkerConfig {
            mask_source: ObjectMarkerMaskSource::RedChannel,
            component_solver: ObjectMarkerComponentSolver::PointerJumping,
            component_iteration_budget: 24,
            include_contours: false,
            ..ObjectMarkerConfig::default()
        },
    ) {
        Some(labels) => labels,
        None => return,
    };
    let center = (height / 2 * width + width / 2) as usize;
    assert_eq!(
        luminance[center], 1,
        "red-only pixels are background under the luminance threshold"
    );
    assert_ne!(
        red[center], 1,
        "red-channel mode must retain the red foreground block"
    );
    assert_eq!(red[red.len() - 1], 0, "red-channel fixture must converge");
    assert_eq!(
        red_pointer_jump, red,
        "pointer-jump component solver must preserve converged Object Marker labels"
    );
}

#[cfg(feature = "wgpu")]
fn execute_gpu_object_marker(
    width: u32,
    height: u32,
    pixels: &[u8],
    config: ObjectMarkerConfig,
) -> Option<Vec<u32>> {
    let desc = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    execute_gpu_object_marker_format(desc, pixels, config)
}

#[cfg(feature = "wgpu")]
fn execute_gpu_object_marker_format(
    desc: TextureDesc,
    pixels: &[u8],
    config: ObjectMarkerConfig,
) -> Option<Vec<u32>> {
    use motionforge::graph::{GraphOutputs, OutputBinding, OutputResource};
    use motionforge::prelude::{AlphaMode, ColorMetadata, ColorSpace, FrameDesc, Timestamp};
    use motionforge::{GraphOutputValue, GraphSession};

    let mut graph = RenderGraph::new();
    let input = graph.import_texture(desc).unwrap();
    graph.add_upload(input, pixels.to_vec()).unwrap();
    let result = graph
        .attach(ObjectMarkerNode::with_config(input, config))
        .unwrap();
    let outputs = GraphOutputs::try_new(vec![OutputBinding::new(
        "labels",
        OutputResource::Buffer(result.labels_and_status),
    )])
    .unwrap();
    let mut session = match GraphSession::new_outputs(graph, input, outputs, 1) {
        Ok(session) => session,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("GPU required for Object Marker mask-source test: {error}");
            }
            eprintln!("skipping Object Marker mask-source GPU test: {error}");
            return None;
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
    session.submit_outputs(frame, pixels.to_vec()).unwrap();
    let batch = loop {
        if let Some(batch) = session.poll_outputs_completed().unwrap() {
            break batch;
        }
        std::thread::yield_now();
    };
    let GraphOutputValue::Buffer(labels) = batch.outputs.into_iter().next().unwrap().value else {
        panic!("Object Marker labels must be a buffer");
    };
    Some(labels.into_u32s().unwrap())
}

#[cfg(feature = "wgpu")]
fn execute_gpu_object_marker_with_contours(
    width: u32,
    height: u32,
    pixels: &[u8],
    config: ObjectMarkerConfig,
) -> Option<(Vec<u32>, Vec<motionforge::algorithms::GpuContourRing>)> {
    use motionforge::graph::{GraphOutputs, OutputBinding, OutputResource};
    use motionforge::prelude::{AlphaMode, ColorMetadata, ColorSpace, FrameDesc, Timestamp};
    use motionforge::{BufferRange, GraphOutputValue, GraphSession};

    let desc = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(desc).unwrap();
    graph.add_upload(input, pixels.to_vec()).unwrap();
    let output = graph
        .attach(ObjectMarkerNode::with_config(input, config))
        .unwrap();
    let contours = output.contours.expect("contours requested in config");
    let outputs = GraphOutputs::try_new(vec![
        OutputBinding::new("contours", OutputResource::Buffer(contours.buffer))
            .with_buffer_range(BufferRange::new(0, contours.byte_len)),
        OutputBinding::new("labels", OutputResource::Buffer(output.labels_and_status)),
    ])
    .unwrap();
    let mut session = match GraphSession::new_outputs(graph, input, outputs, 1) {
        Ok(session) => session,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("GPU required for tiled candidate full-node parity: {error}");
            }
            eprintln!("skipping tiled candidate full-node GPU parity: {error}");
            return None;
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
    session.submit_outputs(frame, pixels.to_vec()).unwrap();
    let batch = loop {
        if let Some(batch) = session.poll_outputs_completed().unwrap() {
            break batch;
        }
        std::thread::yield_now();
    };
    let mut output_values = batch.outputs.into_iter();
    let GraphOutputValue::Buffer(edge_readback) = output_values.next()?.value else {
        panic!("contour result must be a storage buffer");
    };
    let GraphOutputValue::Buffer(label_readback) = output_values.next()?.value else {
        panic!("watershed result must be a storage buffer");
    };
    let edge_words = edge_readback.into_u32s().unwrap();
    let labels = label_readback.into_u32s().unwrap();
    let rings = contours.decode(&edge_words, Some(&labels)).unwrap();
    Some((labels, rings))
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_object_marker_resident_tiled_matches_full_node_labels_and_contours() {
    let (width, height) = (65_u32, 49_u32);
    let mut pixels = [0, 0, 0, 255].repeat((width * height) as usize);
    for center_x in [23_i32, 41_i32] {
        for y in 9_i32..40 {
            for x in (center_x - 14)..=(center_x + 14) {
                let dx = x - center_x;
                let dy = y - 24;
                if dx * dx + dy * dy <= 14 * 14 {
                    let offset = ((y as u32 * width + x as u32) * 4) as usize;
                    pixels[offset..offset + 4].copy_from_slice(&[255, 255, 255, 255]);
                }
            }
        }
    }

    let synchronous = execute_gpu_object_marker_with_contours(
        width,
        height,
        &pixels,
        ObjectMarkerConfig {
            component_solver: ObjectMarkerComponentSolver::Synchronous,
            ..ObjectMarkerConfig::default()
        },
    );
    let Some((expected_labels, expected_rings)) = synchronous else {
        return;
    };
    let candidate = execute_gpu_object_marker_with_contours(
        width,
        height,
        &pixels,
        ObjectMarkerConfig {
            component_solver: ObjectMarkerComponentSolver::ResidentTiled,
            ..ObjectMarkerConfig::default()
        },
    )
    .expect("candidate execution must produce outputs");
    assert_eq!(candidate.0.len(), (width * height + 1) as usize);
    assert_eq!(candidate.0.last(), Some(&0), "watershed must converge");
    assert_eq!(candidate.0, expected_labels, "canonical labels must match");
    assert_eq!(
        candidate.1, expected_rings,
        "decoded contour topology must match"
    );
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_object_marker_resident_tiled_matches_full_node_on_cross_tile_serpentine() {
    let (width, height) = (65_u32, 49_u32);
    let mut pixels = [0, 0, 0, 255].repeat((width * height) as usize);
    let mut set_foreground = |x: u32, y: u32| {
        let offset = ((y * width + x) * 4) as usize;
        pixels[offset..offset + 4].copy_from_slice(&[255, 255, 255, 255]);
    };
    let rows = [7_u32, 17, 27, 37];
    for (path_index, center_y) in rows.iter().copied().enumerate() {
        for y in center_y - 1..=center_y + 1 {
            for x in 5..=60 {
                set_foreground(x, y);
            }
        }
        if let Some(&next_y) = rows.get(path_index + 1) {
            let connector_x = if path_index.is_multiple_of(2) { 60 } else { 5 };
            for y in center_y.min(next_y)..=center_y.max(next_y) {
                for x in connector_x - 1..=connector_x + 1 {
                    set_foreground(x, y);
                }
            }
        }
    }

    let synchronous = execute_gpu_object_marker_with_contours(
        width,
        height,
        &pixels,
        ObjectMarkerConfig {
            component_solver: ObjectMarkerComponentSolver::Synchronous,
            ..ObjectMarkerConfig::default()
        },
    )
    .expect("required GPU must execute synchronous serpentine fixture");
    let candidate = execute_gpu_object_marker_with_contours(
        width,
        height,
        &pixels,
        ObjectMarkerConfig {
            component_solver: ObjectMarkerComponentSolver::ResidentTiled,
            ..ObjectMarkerConfig::default()
        },
    )
    .expect("required GPU must execute tiled candidate serpentine fixture");
    assert_eq!(synchronous.0.last(), Some(&0), "baseline must converge");
    assert_eq!(candidate.0.last(), Some(&0), "candidate must converge");
    assert_eq!(
        candidate.0, synchronous.0,
        "final labels must match exactly"
    );
    assert_eq!(
        candidate.1, synchronous.1,
        "final contour topology must match"
    );
    assert!(
        !candidate.1.is_empty(),
        "the serpentine fixture must produce observable contours"
    );
}

#[cfg(feature = "wgpu")]
fn cpu_marker_fallback_reference(
    labels: &[u32],
    status: u32,
    peaks: &[u8],
    distances: &[f32],
) -> Vec<u8> {
    use std::collections::BTreeMap;

    assert_eq!(labels.len(), peaks.len());
    assert_eq!(labels.len(), distances.len());
    let mut output = vec![0_u8; labels.len() * 4];
    for pixel in output.as_chunks_mut::<4>().0.iter_mut() {
        pixel[3] = 255;
    }
    if status != 0 {
        return output;
    }

    let mut component_pixels = BTreeMap::<u32, Vec<usize>>::new();
    for (index, &label) in labels.iter().enumerate() {
        if label != 0 {
            component_pixels.entry(label).or_default().push(index);
        }
    }
    for pixels in component_pixels.values() {
        if pixels.iter().any(|&index| peaks[index] >= 128) {
            for &index in pixels {
                if peaks[index] >= 128 {
                    output[index * 4..index * 4 + 3].fill(255);
                }
            }
            continue;
        }

        let mut best: Option<(usize, f32)> = None;
        for &index in pixels {
            let score = distances[index].max(0.0);
            assert!(
                score.is_finite(),
                "fallback fixture distances must be finite"
            );
            if best.is_none_or(|(_, best_score)| score > best_score) {
                best = Some((index, score));
            }
        }
        if let Some((index, _)) = best {
            output[index * 4..index * 4 + 3].fill(255);
        }
    }
    output
}

#[cfg(feature = "wgpu")]
fn execute_gpu_marker_fallback_case(
    width: u32,
    height: u32,
    foreground: &[u8],
    peaks: &[u8],
    distances: &[f32],
    component_iterations: u32,
) -> Option<(Vec<u8>, Vec<u32>)> {
    use motionforge::algorithms::{
        add_object_components_to_graph, add_object_marker_fallback_to_graph,
    };
    use motionforge::graph::{GraphOutputs, OutputBinding, OutputResource, RenderGraph};
    use motionforge::prelude::{AlphaMode, ColorMetadata, ColorSpace, FrameDesc, Timestamp};
    use motionforge::{GraphOutputValue, GraphSession};

    let count = (width * height) as usize;
    assert_eq!(foreground.len(), count);
    assert_eq!(peaks.len(), count);
    assert_eq!(distances.len(), count);
    let frame_pixels = foreground
        .iter()
        .flat_map(|&value| {
            let channel = if value == 0 { 0 } else { 255 };
            [channel, channel, channel, 255]
        })
        .collect::<Vec<_>>();
    let desc = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(desc).unwrap();
    graph.add_upload(input, frame_pixels.clone()).unwrap();

    let peak_texture = graph.import_texture(desc).unwrap();
    let peak_pixels = peaks
        .iter()
        .flat_map(|&peak| [peak, peak, peak, 255])
        .collect::<Vec<_>>();
    graph.add_upload(peak_texture, peak_pixels).unwrap();

    let distance_desc = TextureDesc::rgba32_float_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let distance_texture = graph.import_texture(distance_desc).unwrap();
    let distance_bytes = distances
        .iter()
        .flat_map(|&distance| [distance, 0.0, 0.0, 1.0])
        .flat_map(f32::to_ne_bytes)
        .collect::<Vec<_>>();
    graph.add_upload(distance_texture, distance_bytes).unwrap();

    let labels = add_object_components_to_graph(&mut graph, input, component_iterations).unwrap();
    let fallback =
        add_object_marker_fallback_to_graph(&mut graph, distance_texture, peak_texture, labels)
            .unwrap();
    let outputs = GraphOutputs::try_new(vec![
        OutputBinding::new("fallback", OutputResource::Texture(fallback)),
        OutputBinding::new("component_labels", OutputResource::Buffer(labels)),
    ])
    .unwrap();
    let mut session = match GraphSession::new_outputs(graph, input, outputs, 1) {
        Ok(session) => session,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("GPU required for Object Marker fallback contract: {error}");
            }
            eprintln!("skipping Object Marker fallback contract: {error}");
            return None;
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
    session.submit_outputs(frame, frame_pixels).unwrap();
    let batch = loop {
        if let Some(batch) = session.poll_outputs_completed().unwrap() {
            break batch;
        }
        std::thread::yield_now();
    };
    let mut outputs = batch.outputs.into_iter();
    let GraphOutputValue::Texture { pixels, .. } = outputs.next().unwrap().value else {
        panic!("fallback result must be an RGBA8 texture");
    };
    let GraphOutputValue::Buffer(labels) = outputs.next().unwrap().value else {
        panic!("component labels must be a storage buffer");
    };
    Some((pixels, labels.into_u32s().unwrap()))
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_marker_fallback_matches_cpu_global_argmax_tie_and_explicit_peaks() {
    let (width, height) = (33_u32, 17_u32);
    let count = (width * height) as usize;
    let mut foreground = vec![0_u8; count];
    for x in 3..=7 {
        foreground[(2 * width + x) as usize] = 1;
    }
    for y in [7_u32, 13] {
        for x in 0..width {
            foreground[(y * width + x) as usize] = 1;
        }
    }

    let mut peaks = vec![0_u8; count];
    peaks[(2 * width + 4) as usize] = 255;
    peaks[(2 * width + 6) as usize] = 255;

    let mut distances = vec![0.0_f32; count];
    for x in 3..=7 {
        distances[(2 * width + x) as usize] = 2.0;
    }
    distances[(2 * width + 7) as usize] = 20.0;
    for x in 0..width {
        distances[(7 * width + x) as usize] = 1.0;
        distances[(13 * width + x) as usize] = 3.0;
    }
    distances[(7 * width + 15) as usize] = 9.0;
    distances[(7 * width + 16) as usize] = 9.0;
    distances[(13 * width + 31) as usize] = 12.0;

    let expected_labels = cpu_component_labels(width as usize, height as usize, &foreground, true);
    assert_eq!(expected_labels[(2 * width + 3) as usize], 70);
    assert_eq!(expected_labels[(7 * width) as usize], 232);
    assert_eq!(expected_labels[(13 * width) as usize], 430);
    let expected_fallback = cpu_marker_fallback_reference(&expected_labels, 0, &peaks, &distances);

    let (actual_fallback, actual_labels) =
        execute_gpu_marker_fallback_case(width, height, &foreground, &peaks, &distances, 64)
            .expect("required GPU must execute the component and fallback graph");
    assert_eq!(actual_labels.len(), count + 1);
    assert_eq!(actual_labels.last(), Some(&0), "CCL must converge");
    assert_eq!(
        &actual_labels[..count],
        expected_labels,
        "CCL labels must equal independent 8-connected flood fill and canonical row-major IDs"
    );
    assert_eq!(actual_fallback, expected_fallback);
    let selected = actual_fallback
        .as_chunks::<4>()
        .0
        .iter()
        .enumerate()
        .filter_map(|(index, pixel)| (pixel[0] == 255).then_some(index))
        .collect::<Vec<_>>();
    assert_eq!(
        selected,
        [
            (2 * width + 4) as usize,
            (2 * width + 6) as usize,
            (7 * width + 15) as usize,
            (13 * width + 31) as usize,
        ],
        "retain every explicit peak; choose one row-major argmax per unseeded component"
    );
    assert!(
        actual_fallback
            .as_chunks::<4>()
            .0
            .iter()
            .all(|pixel| pixel[3] == 255),
        "fallback output must retain opaque alpha at foreground and background pixels"
    );
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_marker_fallback_is_black_with_opaque_alpha_when_ccl_does_not_converge() {
    let (width, height) = (33_u32, 1_u32);
    let count = (width * height) as usize;
    let foreground = vec![1_u8; count];
    let peaks = vec![0_u8; count];
    let distances = vec![1.0_f32; count];
    let (actual_fallback, actual_labels) =
        execute_gpu_marker_fallback_case(width, height, &foreground, &peaks, &distances, 1)
            .expect("required GPU must execute the non-converged CCL fixture");

    assert_eq!(actual_labels.len(), count + 1);
    let status = *actual_labels.last().unwrap();
    assert_ne!(
        status, 0,
        "one CCL iteration must not converge across tile seams"
    );
    let expected_fallback =
        cpu_marker_fallback_reference(&actual_labels[..count], status, &peaks, &distances);
    assert_eq!(
        actual_fallback, expected_fallback,
        "an unconverged component map must not publish fallback markers"
    );
    assert!(
        actual_fallback
            .as_chunks::<4>()
            .0
            .iter()
            .all(|pixel| *pixel == [0, 0, 0, 255]),
        "unconverged output must have black RGB and opaque alpha"
    );
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_object_marker_normalizes_integer_and_float_formats_to_rgba8_labels() {
    use motionforge::prelude::{Extent, PixelFormat, ResourceDimension};

    let (width, height) = (33_u32, 25_u32);
    let mut rgba8 = vec![0_u8; (width * height * 4) as usize];
    for pixel in rgba8.as_chunks_mut::<4>().0 {
        pixel[3] = 255;
    }
    for (left, top, right, bottom) in [(4, 4, 13, 13), (20, 11, 29, 20)] {
        for y in top..bottom {
            for x in left..right {
                let offset = ((y * width + x) * 4) as usize;
                rgba8[offset..offset + 4].copy_from_slice(&[255, 255, 255, 255]);
            }
        }
    }
    let config = ObjectMarkerConfig {
        threshold: 128,
        component_iteration_budget: 256,
        watershed_iteration_budget: 1,
        include_contours: false,
        ..ObjectMarkerConfig::default()
    };
    let reference = execute_gpu_object_marker(width, height, &rgba8, config)
        .expect("RGBA8 GPU reference must run");
    assert_eq!(*reference.last().unwrap(), 0, "reference must converge");

    for format in [
        PixelFormat::Rgba16,
        PixelFormat::Rgba16Float,
        PixelFormat::Rgba32Float,
    ] {
        let bytes = match format {
            PixelFormat::Rgba16 => rgba8
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|pixel| {
                    pixel
                        .iter()
                        .flat_map(|channel| (u16::from(*channel) * 257).to_ne_bytes())
                })
                .collect::<Vec<_>>(),
            PixelFormat::Rgba16Float => rgba8
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|pixel| {
                    pixel.iter().flat_map(|channel| {
                        let half = if *channel == 0 { 0_u16 } else { 0x3c00_u16 };
                        half.to_ne_bytes()
                    })
                })
                .collect::<Vec<_>>(),
            PixelFormat::Rgba32Float => rgba8
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|pixel| {
                    pixel
                        .iter()
                        .flat_map(|channel| (f32::from(*channel) / 255.0).to_ne_bytes())
                })
                .collect::<Vec<_>>(),
            PixelFormat::Rgba8 => unreachable!(),
            PixelFormat::R16Float | PixelFormat::R32Float => {
                unreachable!("scalar formats are not RGBA object-marker fixtures")
            }
        };
        let desc = TextureDesc {
            dimension: ResourceDimension::D2,
            extent: Extent::new_2d(width, height),
            format,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            mip_levels: 1,
            array_layers: 1,
        };
        let actual = execute_gpu_object_marker_format(desc, &bytes, config)
            .unwrap_or_else(|| panic!("GPU support required for Object Marker format {format:?}"));
        assert_eq!(
            actual, reference,
            "Object Marker labels differ after normalized conversion from {format:?}"
        );
    }
}

#[test]
fn contour_decoder_derives_signed_area_from_compact_ranked_vertices() {
    let mut graph = RenderGraph::new();
    let buffer = graph
        .create_buffer(motionforge::BufferDesc::new(
            128,
            motionforge::BufferUsage::STORAGE | motionforge::BufferUsage::COPY_SRC,
        ))
        .unwrap();
    let contours = motionforge::algorithms::GpuObjectContourEdges {
        buffer,
        byte_len: 2 * 2 * 4 * 2 * 4,
        width: 2,
        height: 2,
        label_buffer: None,
    };
    let mut words = vec![u32::MAX; 32];
    for inactive in words.as_chunks_mut::<2>().0 {
        inactive[1] = 0;
    }
    words[..8].copy_from_slice(&[
        7,
        0x8000_0000,
        7,
        0x8000_0001,
        7,
        0x8000_0002,
        7,
        0x8000_0003,
    ]);

    let rings = contours.decode(&words, None).unwrap();

    assert_eq!(rings.len(), 1);
    assert_eq!(rings[0].cycle_id, 7);
    assert_eq!(
        rings[0].vertices,
        [
            motionforge::algorithms::GpuContourPoint { x: 0, y: 0 },
            motionforge::algorithms::GpuContourPoint { x: 1, y: 0 },
            motionforge::algorithms::GpuContourPoint { x: 1, y: 1 },
            motionforge::algorithms::GpuContourPoint { x: 0, y: 1 },
        ]
    );
    assert_eq!(rings[0].signed_area2, 2);
}

#[test]
fn object_components_check_reduces_parallel_tile_flags_into_the_existing_status_word() {
    use motionforge::algorithms::add_object_components_to_graph;
    use motionforge::graph::{Access, Pass};

    let (width, height, budget) = (17_u32, 9_u32, 3_u32);
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED))
        .unwrap();
    let labels_and_status = add_object_components_to_graph(&mut graph, input, budget).unwrap();
    let result_size = u64::from(width * height + 1) * 4;
    assert_eq!(
        graph.buffer_desc(labels_and_status).unwrap().size,
        result_size
    );

    let plan = graph.finish().unwrap();
    let check = plan
        .passes()
        .iter()
        .find_map(|pass| match pass {
            Pass::BufferCompute(pass)
                if pass.shader.as_str() == "motionforge.object_components_check" =>
            {
                Some(pass)
            }
            _ => None,
        })
        .expect("parallel component comparison pass");
    assert_eq!(check.workgroups, [2, 1, 1]);
    assert!(check.parameters.is_empty());
    let result_binding = check
        .bindings
        .iter()
        .find(|binding| binding.buffer == labels_and_status)
        .expect("check pass copies component labels into the returned buffer");
    assert_eq!(result_binding.access, Access::Write);
    let partial_binding = check
        .bindings
        .iter()
        .find(|binding| binding.slot == 4)
        .expect("one changed flag is written per workgroup");
    assert_eq!(partial_binding.access, Access::Write);
    assert_eq!(
        plan.buffers()
            .iter()
            .find(|resource| resource.id == partial_binding.buffer)
            .expect("partial status resource is in the graph")
            .desc
            .size,
        8,
        "two 16x16 workgroups require two u32 convergence flags"
    );

    let reduce = plan
        .passes()
        .iter()
        .find_map(|pass| match pass {
            Pass::BufferCompute(pass)
                if pass.shader.as_str() == "motionforge.object_components_check_reduce" =>
            {
                Some(pass)
            }
            _ => None,
        })
        .expect("status reduction pass");
    assert_eq!(reduce.workgroups, [1, 1, 1]);
    assert!(reduce.parameters.is_empty());
    assert_eq!(reduce.reads, [partial_binding.buffer]);
    assert_eq!(reduce.writes, [labels_and_status]);
    assert_eq!(reduce.bindings.len(), 2);
    assert_eq!(reduce.bindings[0].slot, 0);
    assert_eq!(reduce.bindings[0].buffer, partial_binding.buffer);
    assert_eq!(reduce.bindings[0].access, Access::Read);
    assert_eq!(reduce.bindings[1].slot, 1);
    assert_eq!(reduce.bindings[1].buffer, labels_and_status);
    assert_eq!(reduce.bindings[1].access, Access::Write);
    assert_eq!(
        plan.buffers()
            .iter()
            .find(|resource| resource.id == labels_and_status)
            .expect("returned label/status resource is in the graph")
            .desc
            .size,
        result_size,
        "the status word remains appended to the labels in the same buffer"
    );
}

#[test]
fn object_watershed_check_reduces_tile_flags_with_status_and_boundary_contract() {
    use motionforge::algorithms::add_object_watershed_to_graph;
    use motionforge::graph::{Access, Pass, ShaderId};
    use motionforge::{BufferDesc, BufferUsage};

    let (width, height, budget) = (17_u32, 9_u32, 3_u32);
    let pixel_count = width * height;
    let output_size = u64::from(pixel_count + 1) * 4;
    let mut graph = RenderGraph::new();
    let foreground = graph
        .import_texture(TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED))
        .unwrap();
    let marker_desc = BufferDesc::new(output_size, BufferUsage::STORAGE | BufferUsage::COPY_DST);
    let markers = graph.create_buffer(marker_desc).unwrap();
    let components = graph.create_buffer(marker_desc).unwrap();
    graph
        .add_buffer_upload(markers, vec![0; output_size as usize])
        .unwrap();
    graph
        .add_buffer_upload(components, vec![0; output_size as usize])
        .unwrap();
    let labels_and_status =
        add_object_watershed_to_graph(&mut graph, foreground, markers, components, budget).unwrap();
    assert_eq!(
        graph.buffer_desc(labels_and_status).unwrap().size,
        output_size
    );

    let plan = graph.finish().unwrap();
    let check = plan
        .passes()
        .iter()
        .find_map(|pass| match pass {
            Pass::BufferCompute(pass)
                if pass.shader.as_str() == "motionforge.object_watershed_check" =>
            {
                Some(pass)
            }
            _ => None,
        })
        .expect("tiled watershed label/status check");
    assert_eq!(check.workgroups, [2, 1, 1]);
    assert!(check.parameters.is_empty());
    assert!(check.reads.contains(&markers));
    assert!(check.reads.contains(&components));
    assert_eq!(check.writes, [labels_and_status, check.bindings[6].buffer]);
    let partial_flags = check.bindings[6].buffer;
    assert_eq!(check.bindings[0].access, Access::Read);
    assert_eq!(check.bindings[1].access, Access::Read);
    assert_eq!(check.bindings[2].buffer, markers);
    assert_eq!(check.bindings[2].access, Access::Read);
    assert_eq!(check.bindings[3].buffer, labels_and_status);
    assert_eq!(check.bindings[3].access, Access::Write);
    assert_eq!(check.bindings[4].access, Access::Read);
    assert_eq!(check.bindings[5].buffer, components);
    assert_eq!(check.bindings[5].access, Access::Read);
    assert_eq!(check.bindings[6].slot, 6);
    assert_eq!(check.bindings[6].access, Access::Write);
    assert_eq!(
        plan.buffers()
            .iter()
            .find(|resource| resource.id == partial_flags)
            .expect("tile flags are declared in the graph")
            .desc
            .size,
        8,
        "one packed changed/unreached/foreground/marker flag word per tile"
    );

    let check_source = plan
        .shader_source(&ShaderId::new("motionforge.object_watershed_check"))
        .expect("tiled watershed check shader source");
    assert!(check_source.contains("0xffffffffu"));
    assert!(check_source.contains("value > 1u"));
    assert!(check_source.contains("other < value"));

    let reduce = plan
        .passes()
        .iter()
        .find_map(|pass| match pass {
            Pass::BufferCompute(pass)
                if pass.shader.as_str() == "motionforge.object_watershed_check_reduce" =>
            {
                Some(pass)
            }
            _ => None,
        })
        .expect("parallel watershed status reduction");
    assert_eq!(reduce.workgroups, [1, 1, 1]);
    assert!(reduce.parameters.is_empty());
    assert_eq!(reduce.reads, [partial_flags, markers, components]);
    assert_eq!(reduce.writes, [labels_and_status]);
    assert_eq!(reduce.bindings.len(), 4);
    for (binding, slot, buffer) in [
        (&reduce.bindings[0], 0, partial_flags),
        (&reduce.bindings[1], 1, markers),
        (&reduce.bindings[2], 2, components),
    ] {
        assert_eq!(binding.slot, slot);
        assert_eq!(binding.buffer, buffer);
        assert_eq!(binding.access, Access::Read);
    }
    assert_eq!(reduce.bindings[3].slot, 3);
    assert_eq!(reduce.bindings[3].buffer, labels_and_status);
    assert_eq!(reduce.bindings[3].access, Access::Write);
    let reduce_source = plan
        .shader_source(&ShaderId::new("motionforge.object_watershed_check_reduce"))
        .expect("watershed status reducer shader source");
    assert!(reduce_source.contains("@workgroup_size(128)"));
    assert!(reduce_source.contains("markers"));
    assert!(reduce_source.contains("components"));
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_object_watershed_status_precedence_is_preserved_by_parallel_reduction() {
    let all_foreground = vec![true; 5];
    let mut seeded_markers = vec![0; 6];
    seeded_markers[0] = 1;
    let mut split_foreground = vec![false; 5];
    split_foreground[0] = true;
    split_foreground[1] = true;
    split_foreground[3] = true;
    split_foreground[4] = true;
    let mut split_components = vec![0; 6];
    for index in [0, 1, 3, 4] {
        split_components[index] = 1;
    }

    let cases = [
        (
            "budget exhausted outranks unreached pixels",
            all_foreground.clone(),
            seeded_markers,
            vec![1, 1, 1, 1, 1, 0],
            1,
            1,
        ),
        (
            "unreached disconnected foreground with a marker",
            split_foreground,
            vec![1, 0, 0, 0, 0, 0],
            split_components,
            5,
            3,
        ),
        (
            "missing marker outranks unreached pixels",
            all_foreground,
            vec![0; 6],
            vec![1, 1, 1, 1, 1, 0],
            1,
            4,
        ),
    ];

    for (name, foreground, markers, components, budget, expected_status) in cases {
        let output = match execute_gpu_watershed_case(&foreground, &markers, &components, budget) {
            Some(output) => output,
            None => return,
        };
        assert_eq!(
            output[5], expected_status,
            "{name}: watershed status precedence changed; labels={output:?}"
        );
    }
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_object_watershed_matches_synchronous_cpu_reference_across_tiles_and_budgets() {
    let cases = [
        corridor_fixture(),
        thin_fixture(35, 3),
        thin_fixture(3, 35),
        full_foreground_fixture(33, 17, &[(0, 8), (32, 8)]),
        full_foreground_fixture(29, 23, &[(1, 1), (27, 1), (14, 21)]),
        disconnected_fixture(),
        WatershedFixture::new("all background", 17, 17, vec![false; 17 * 17]),
        WatershedFixture::new(
            "full foreground without markers",
            17,
            17,
            vec![true; 17 * 17],
        ),
        irregular_fixture(31, 27),
    ];

    for fixture in cases {
        for budget in [1, 2, 3, 5, 64] {
            let expected = cpu_watershed_reference(&fixture, budget);
            let actual = execute_gpu_watershed_image(
                fixture.width,
                fixture.height,
                &fixture.foreground,
                &fixture.markers,
                &fixture.components,
                budget,
            )
            .unwrap_or_else(|| {
                panic!(
                    "MOTIONFORGE_REQUIRE_GPU=1 requires watershed fixture {} at budget {budget}",
                    fixture.name
                )
            });
            assert_eq!(
                actual.len(),
                expected.len(),
                "{} budget {budget}",
                fixture.name
            );
            for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(
                    actual,
                    expected,
                    "{} budget {budget} at ({}, {}): expected {expected}, got {actual}",
                    fixture.name,
                    index as u32 % fixture.width,
                    index as u32 / fixture.width,
                );
            }
        }
    }
}

#[cfg(feature = "wgpu")]
#[test]
fn certified_tile_local_watershed_matches_cpu_and_rejects_cross_tile_components() {
    use motionforge::algorithms::{
        ObjectWatershedTileCertificateError, certify_independent_watershed_tiles,
    };

    let checkerboard = block_checkerboard_fixture(32, 32);
    let certificate = certify_independent_watershed_tiles(
        checkerboard.width,
        checkerboard.height,
        &checkerboard.foreground,
        &checkerboard.markers,
    )
    .expect("8x8 checkerboard islands are independent within 16x16 tiles");
    assert_tile_local_watershed_matches_cpu(&checkerboard, &certificate);

    let partial = block_checkerboard_fixture(17, 19);
    let partial_certificate = certify_independent_watershed_tiles(
        partial.width,
        partial.height,
        &partial.foreground,
        &partial.markers,
    )
    .expect("partial edge tiles retain independent seeded components");
    assert_tile_local_watershed_matches_cpu(&partial, &partial_certificate);

    let tied = full_foreground_fixture(16, 16, &[(2, 8), (13, 8)]);
    let tied_certificate = certify_independent_watershed_tiles(
        tied.width,
        tied.height,
        &tied.foreground,
        &tied.markers,
    )
    .expect("one tile can contain competing markers");
    assert_tile_local_watershed_matches_cpu(&tied, &tied_certificate);

    let snake = long_tile_path_fixture();
    let snake_certificate = certify_independent_watershed_tiles(
        snake.width,
        snake.height,
        &snake.foreground,
        &snake.markers,
    )
    .expect("long connected path stays within one certified tile");
    assert_tile_local_watershed_matches_cpu(&snake, &snake_certificate);

    let crossing = corridor_fixture();
    assert!(matches!(
        certify_independent_watershed_tiles(
            crossing.width,
            crossing.height,
            &crossing.foreground,
            &crossing.markers,
        ),
        Err(ObjectWatershedTileCertificateError::TileBoundaryCrossing { .. })
    ));
}

#[cfg(feature = "wgpu")]
#[test]
fn watershed_jacobi_pages_match_whole_frame_generations_independent_of_page_order() {
    let (width, height) = (19, 7);
    let mut foreground = vec![false; (width * height) as usize];
    for x in 0..width {
        foreground[(3 * width + x) as usize] = true;
    }
    let fixture = WatershedFixture::new("paged synchronous corridor", width, height, foreground)
        .seed(0, 3, 1);
    let page_dimensions = [(1, 1), (4, 3), (7, 2), (32, 5)];
    let iterations = 12;

    for (page_width, page_height) in page_dimensions {
        let page_count_x = width.div_ceil(page_width);
        let page_count_y = height.div_ceil(page_height);
        let page_count = (page_count_x * page_count_y) as usize;
        let row_major = (0..page_count).collect::<Vec<_>>();
        let reverse = row_major.iter().rev().copied().collect::<Vec<_>>();
        let mut permuted = row_major.clone();
        permuted.rotate_left(page_count / 2);

        let expected_generations = (0..=iterations)
            .map(|generation| cpu_watershed_reference(&fixture, generation))
            .collect::<Vec<_>>();
        for order in [&row_major, &reverse, &permuted] {
            let actual_generations = cpu_watershed_paged_generations(
                &fixture,
                page_width,
                page_height,
                order,
                iterations,
            );
            assert_eq!(actual_generations.len(), expected_generations.len());
            for (generation, (actual, expected)) in actual_generations
                .iter()
                .zip(&expected_generations)
                .enumerate()
            {
                let pixel_count = (width * height) as usize;
                assert_eq!(
                    actual,
                    &expected[..pixel_count],
                    "{page_width}x{page_height} page, generation {generation}, order {order:?}"
                );
                let previous = generation
                    .checked_sub(1)
                    .map(|index| &actual_generations[index]);
                let changed = previous.is_some_and(|prior| prior != actual);
                let has_unreached = actual.contains(&0);
                let status = if changed {
                    1
                } else if has_unreached {
                    3
                } else {
                    0
                };
                assert_eq!(
                    expected[pixel_count], status,
                    "global changed/unreached status differs for generation {generation}"
                );
            }
        }

        let first_generation =
            cpu_watershed_paged_generations(&fixture, page_width, page_height, &row_major, 1);
        assert_eq!(
            first_generation[1][(3 * width + 2) as usize],
            0,
            "a page must not observe labels written to another page in this generation"
        );
    }

    let (width, height) = (5_u32, 3_u32);
    let mut foreground = vec![false; (width * height) as usize];
    for (x, y) in [(0, 0), (0, 1), (0, 2), (1, 1), (2, 1), (3, 1), (4, 1)] {
        foreground[(y * width + x) as usize] = true;
    }
    let mut conflict_fixture = WatershedFixture::new(
        "absorbing conflict blocks the downstream tail",
        width,
        height,
        foreground,
    )
    .seed(0, 0, 1);
    conflict_fixture.markers[(2 * width) as usize] = 2;
    for (page_width, page_height) in [(1, 1), (2, 2), (3, 1)] {
        let pages_x = width.div_ceil(page_width);
        let pages_y = height.div_ceil(page_height);
        let page_count = (pages_x * pages_y) as usize;
        let order = (0..page_count).rev().collect::<Vec<_>>();
        let actual_generations =
            cpu_watershed_paged_generations(&conflict_fixture, page_width, page_height, &order, 6);
        for (generation, actual) in actual_generations.iter().enumerate() {
            let expected = cpu_watershed_reference(&conflict_fixture, generation as u32);
            let pixel_count = (width * height) as usize;
            assert_eq!(
                actual,
                &expected[..pixel_count],
                "absorbing conflict, page {page_width}x{page_height}, generation {generation}"
            );
            let previous = generation
                .checked_sub(1)
                .map(|index| &actual_generations[index]);
            let changed = previous.is_some_and(|prior| prior != actual);
            let status = if changed {
                1
            } else if actual.contains(&0) {
                3
            } else {
                0
            };
            assert_eq!(expected[pixel_count], status);
        }
        assert_eq!(actual_generations[1][(width + 1) as usize], 0);
        assert_eq!(actual_generations[1][width as usize], u32::MAX);
    }
}

#[cfg(feature = "wgpu")]
#[test]
fn layered_watershed_frontier_matches_every_jacobi_generation() {
    let mut fixtures = vec![corridor_fixture(), irregular_fixture(13, 9)];

    let (width, height) = (9_u32, 7_u32);
    let mut branch = vec![false; (width * height) as usize];
    for x in 1..=7 {
        branch[(3 * width + x) as usize] = true;
    }
    for y in 1..=5 {
        branch[(y * width + 4) as usize] = true;
    }
    let branch = WatershedFixture::new("three-source branch", width, height, branch)
        .seed(1, 3, 1)
        .seed(7, 3, 2)
        .seed(4, 1, 3);
    fixtures.push(branch);

    let three_way_tie = WatershedFixture::new(
        "symmetric three-source tie",
        3,
        3,
        vec![false, true, false, true, true, true, false, false, false],
    )
    .seed(1, 0, 1)
    .seed(0, 1, 2)
    .seed(2, 1, 3);
    fixtures.push(three_way_tie);

    let mut conflict_tail = WatershedFixture::new(
        "absorbing conflict with downstream tail",
        5,
        3,
        vec![
            true, false, false, false, false, true, true, true, true, true, true, false, false,
            false, false,
        ],
    )
    .seed(0, 0, 1);
    conflict_tail.markers[2 * 5] = 2;
    fixtures.push(conflict_tail);

    let no_marker = WatershedFixture::new("foreground without a marker", 3, 1, vec![true; 3]);
    fixtures.push(no_marker);

    let mut upstream_failure =
        WatershedFixture::new("upstream status failure", 3, 1, vec![true; 3]).seed(0, 0, 1);
    let pixel_count = (upstream_failure.width * upstream_failure.height) as usize;
    upstream_failure.components[pixel_count] = 1;
    fixtures.push(upstream_failure);

    for fixture in &fixtures {
        if fixture.name == "absorbing conflict with downstream tail" {
            let output = cpu_watershed_reference(fixture, fixture.width * fixture.height);
            assert!(output[..fixture.foreground.len()].contains(&u32::MAX));
            assert!(output[..fixture.foreground.len()].contains(&0));
        }
        if fixture.name == "symmetric three-source tie" {
            let generations =
                cpu_watershed_paged_generations(fixture, fixture.width, fixture.height, &[0], 1);
            assert_eq!(generations[1][4], u32::MAX);
        }
        if fixture.name == "foreground without a marker" {
            assert_eq!(
                cpu_watershed_reference(fixture, fixture.width * fixture.height).last(),
                Some(&4)
            );
        }
        if fixture.name == "upstream status failure" {
            assert_eq!(
                cpu_watershed_reference(fixture, fixture.width * fixture.height).last(),
                Some(&2)
            );
        }
        assert_layered_frontier_matches_reference(fixture, true);
    }

    let (width, height) = (4_u32, 2_u32);
    for encoded in 0..4_u32.pow(width * height) {
        let mut state = encoded;
        let mut foreground = vec![false; (width * height) as usize];
        for pixel in &mut foreground {
            let value = state % 4;
            state /= 4;
            *pixel = value != 0;
        }
        let mut fixture = WatershedFixture::new(
            "exhaustive 4x2 foreground and two-marker states",
            width,
            height,
            foreground,
        );
        state = encoded;
        for marker in fixture.markers.iter_mut().take((width * height) as usize) {
            match state % 4 {
                2 => *marker = 1,
                3 => *marker = 2,
                _ => {}
            }
            state /= 4;
        }
        assert_layered_frontier_matches_reference(&fixture, false);
    }
}

#[cfg(feature = "wgpu")]
fn assert_layered_frontier_matches_reference(fixture: &WatershedFixture, check_sparse_work: bool) {
    let iterations = fixture.width * fixture.height;
    let page_order = [0];
    let reference = cpu_watershed_paged_generations(
        fixture,
        fixture.width,
        fixture.height,
        &page_order,
        iterations,
    );
    let final_oracle = cpu_watershed_reference(fixture, iterations);
    for reverse_frontier in [false, true] {
        let (candidate, neighbor_checks) =
            cpu_watershed_layered_frontier_generations(fixture, iterations, reverse_frontier);
        assert_eq!(candidate.len(), reference.len(), "{}", fixture.name);
        for (generation, (actual, expected)) in candidate.iter().zip(&reference).enumerate() {
            assert_eq!(
                actual, expected,
                "{} at generation {generation}, reverse frontier {reverse_frontier}",
                fixture.name
            );
            let candidate_status = cpu_watershed_generation_status(
                fixture,
                actual,
                generation
                    .checked_sub(1)
                    .map(|index| candidate[index].as_slice()),
            );
            let reference_status = cpu_watershed_reference(fixture, generation as u32)
                .last()
                .copied()
                .expect("CPU oracle appends its terminal status");
            assert_eq!(
                candidate_status, reference_status,
                "{} generation {generation}",
                fixture.name
            );
        }
        if check_sparse_work && fixture.name == "edge-reaching corridor across tile boundary" {
            let full_scan_neighbor_checks = reference[..iterations as usize]
                .iter()
                .map(|generation| {
                    generation
                        .iter()
                        .enumerate()
                        .filter(|(_, label)| **label == 0)
                        .map(|(index, _)| {
                            let x = index as u32 % fixture.width;
                            let y = index as u32 / fixture.width;
                            u64::from(x > 0)
                                + u64::from(x + 1 < fixture.width)
                                + u64::from(y > 0)
                                + u64::from(y + 1 < fixture.height)
                        })
                        .sum::<u64>()
                })
                .sum::<u64>();
            assert!(
                neighbor_checks < full_scan_neighbor_checks,
                "sparse fixture should inspect fewer neighbor slots: frontier={neighbor_checks}, full_scan={full_scan_neighbor_checks}"
            );
        }

        let final_generation = candidate.last().expect("candidate includes initial state");
        let final_status = cpu_watershed_generation_status(
            fixture,
            final_generation,
            candidate
                .get(candidate.len().saturating_sub(2))
                .map(Vec::as_slice),
        );
        let candidate_output = cpu_watershed_apply_final_boundary(fixture, final_generation);
        let mut candidate_output = candidate_output;
        candidate_output.push(final_status);
        assert_eq!(
            candidate_output, final_oracle,
            "{} final boundary output, reverse frontier {reverse_frontier}",
            fixture.name
        );
    }
}

#[cfg(feature = "wgpu")]
fn cpu_watershed_generation_status(
    fixture: &WatershedFixture,
    current: &[u32],
    previous: Option<&[u32]>,
) -> u32 {
    let count = fixture.foreground.len();
    let mut status = if current[..count].contains(&0) { 3 } else { 0 };
    if previous.is_some_and(|prior| prior != current) {
        status = 1;
    }
    if fixture.components[..count].iter().any(|label| *label != 0)
        && !fixture.markers[..count].iter().any(|label| *label != 0)
    {
        status = 4;
    }
    if fixture.components[count] != 0 || fixture.markers[count] != 0 {
        status = 2;
    }
    status
}

#[cfg(feature = "wgpu")]
fn cpu_watershed_apply_final_boundary(fixture: &WatershedFixture, current: &[u32]) -> Vec<u32> {
    let width = fixture.width as usize;
    let height = fixture.height as usize;
    let mut output = current.to_vec();
    for index in 0..current.len() {
        let label = current[index];
        if label <= 1 || label == u32::MAX {
            continue;
        }
        let x = index % width;
        let y = index / width;
        let neighbors = [
            (x > 0).then_some(index.wrapping_sub(1)),
            (x + 1 < width).then_some(index + 1),
            (y > 0).then_some(index.wrapping_sub(width)),
            (y + 1 < height).then_some(index + width),
        ];
        if neighbors.into_iter().flatten().any(|neighbor| {
            let other = current[neighbor];
            other > 1 && other != u32::MAX && other < label
        }) {
            output[index] = u32::MAX;
        }
    }
    output
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_object_watershed_foreground_pixel_count_is_a_sufficient_and_tight_round_bound() {
    let (width, height) = (17_u32, 17_u32);
    let mut foreground = vec![false; (width * height) as usize];
    for y in (0..height).step_by(2) {
        for x in 0..width {
            foreground[(y * width + x) as usize] = true;
        }
        if y + 1 < height {
            let connector_x = if (y / 2).is_multiple_of(2) {
                width - 1
            } else {
                0
            };
            foreground[((y + 1) * width + connector_x) as usize] = true;
        }
    }
    let fixture = WatershedFixture::new("17x17 foreground serpentine", width, height, foreground)
        .seed(0, 0, 1);
    let foreground_pixels = fixture.foreground.iter().filter(|pixel| **pixel).count() as u32;
    let before_bound = foreground_pixels - 1;

    let exhausted = cpu_watershed_reference(&fixture, before_bound);
    let converged = cpu_watershed_reference(&fixture, foreground_pixels);
    assert_eq!(
        exhausted.last(),
        Some(&1),
        "bound minus one must still be changing"
    );
    assert_eq!(
        converged.last(),
        Some(&0),
        "foreground pixel count must converge"
    );

    for (name, budget, expected) in [
        ("tight predecessor", before_bound, exhausted),
        ("universal foreground count", foreground_pixels, converged),
    ] {
        let actual = execute_gpu_watershed_image(
            width,
            height,
            &fixture.foreground,
            &fixture.markers,
            &fixture.components,
            budget,
        )
        .unwrap_or_else(|| panic!("MOTIONFORGE_REQUIRE_GPU=1 requires {name} watershed run"));
        assert_eq!(actual, expected, "{name}, budget {budget}");
    }
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_object_watershed_runtime_converges_beyond_4096_rounds() {
    use motionforge::algorithms::add_object_watershed_to_graph_until_converged;
    use motionforge::graph::{GraphOutputs, OutputBinding, OutputResource};
    use motionforge::prelude::{AlphaMode, ColorMetadata, ColorSpace, FrameDesc, Timestamp};
    use motionforge::{BufferDesc, BufferUsage, GraphOutputValue, GraphSession, ReportValue};

    let (width, height) = (4097_u32, 1_u32);
    let fixture =
        WatershedFixture::new("4097-pixel corridor", width, height, vec![true; 4097]).seed(0, 0, 1);
    let expected = cpu_watershed_reference(&fixture, width);
    assert_eq!(expected.last(), Some(&0));
    let pixels = vec![255_u8; (width * height * 4) as usize];
    let desc = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let foreground = graph.import_texture(desc).unwrap();
    graph.add_upload(foreground, pixels.clone()).unwrap();
    let buffer_desc = BufferDesc::new(
        ((width * height + 1) * 4) as u64,
        BufferUsage::STORAGE | BufferUsage::COPY_DST,
    );
    let markers = graph.create_buffer(buffer_desc).unwrap();
    let components = graph.create_buffer(buffer_desc).unwrap();
    graph
        .add_buffer_upload(
            markers,
            fixture
                .markers
                .iter()
                .flat_map(|label| label.to_ne_bytes())
                .collect(),
        )
        .unwrap();
    graph
        .add_buffer_upload(
            components,
            fixture
                .components
                .iter()
                .flat_map(|label| label.to_ne_bytes())
                .collect(),
        )
        .unwrap();
    let output = add_object_watershed_to_graph_until_converged(
        &mut graph, foreground, markers, components, 256,
    )
    .unwrap();
    let outputs = GraphOutputs::try_new(vec![OutputBinding::new(
        "watershed",
        OutputResource::Buffer(output),
    )])
    .unwrap();
    let mut session = match GraphSession::new_outputs(graph, foreground, outputs, 2) {
        Ok(session) => session,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("GPU required for >4096-round watershed proof: {error}");
            }
            eprintln!("SKIP: >4096-round watershed GPU unavailable: {error}");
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
    session.submit_outputs(frame, pixels.clone()).unwrap();
    session
        .submit_outputs(FrameDesc { index: 1, ..frame }, pixels)
        .unwrap();
    for expected_index in 0..2 {
        let mut poll_count = 0_u64;
        let batch = loop {
            poll_count += 1;
            if let Some(batch) = session.poll_outputs_completed().unwrap() {
                break batch;
            }
            std::thread::yield_now();
        };
        assert_eq!(batch.descriptor.index, expected_index);
        assert!(
            matches!(
                batch.report.submissions,
                ReportValue::Available(submissions) if submissions <= 6
            ),
            "4097-round convergence should use grouped GPU continuation submissions; got {:?}",
            batch.report.submissions
        );
        assert!(
            matches!(batch.report.submissions, ReportValue::Available(submissions) if poll_count >= submissions as u64),
            "runtime continuation must make progress across nonblocking polls: {poll_count} polls for {:?}",
            batch.report.submissions
        );
        let GraphOutputValue::Buffer(output) = batch.outputs.into_iter().next().unwrap().value
        else {
            panic!("expected watershed buffer output");
        };
        assert_eq!(
            output.into_u32s().unwrap(),
            expected,
            "runtime continuation must match CPU recurrence without reusing leased frame resources"
        );
    }
}

#[cfg(all(feature = "wgpu", feature = "internal-candidate-tests"))]
#[test]
fn resident_watershed_repeat_groups_converge_beyond_the_initial_prefix() {
    use std::num::NonZeroU32;

    use motionforge::algorithms::add_object_watershed_to_graph_until_converged_with_submission_group;
    use motionforge::prelude::{AlphaMode, ColorMetadata, ColorSpace, FrameDesc, Timestamp};
    use motionforge::{
        BufferDesc, BufferOutputStreamEvent, BufferRange, BufferUsage, GraphSession,
    };

    let width = 257_u32;
    let fixture = WatershedFixture::new("257-pixel resident corridor", width, 1, vec![true; 257])
        .seed(0, 0, 1);
    let expected = cpu_watershed_reference(&fixture, width);
    assert_eq!(expected.last(), Some(&0));
    let descriptor = FrameDesc {
        image: TextureDesc::rgba8_2d(width, 1, TextureUsage::SAMPLED | TextureUsage::COPY_DST),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };
    let pixels = vec![255_u8; width as usize * 4];
    let output_bytes = u64::from(width + 1) * 4;
    let mut observed_continuations = Vec::new();

    for group_size in [1, 2, 4] {
        let mut graph = RenderGraph::new();
        let foreground = graph.import_texture(descriptor.image).unwrap();
        graph.add_upload(foreground, pixels.clone()).unwrap();
        let buffer_desc =
            BufferDesc::new(output_bytes, BufferUsage::STORAGE | BufferUsage::COPY_DST);
        let markers = graph.create_buffer(buffer_desc).unwrap();
        let components = graph.create_buffer(buffer_desc).unwrap();
        graph
            .add_buffer_upload(
                markers,
                fixture
                    .markers
                    .iter()
                    .flat_map(|word| word.to_ne_bytes())
                    .collect(),
            )
            .unwrap();
        graph
            .add_buffer_upload(
                components,
                fixture
                    .components
                    .iter()
                    .flat_map(|word| word.to_ne_bytes())
                    .collect(),
            )
            .unwrap();
        let output = add_object_watershed_to_graph_until_converged_with_submission_group(
            &mut graph,
            foreground,
            markers,
            components,
            64,
            NonZeroU32::new(group_size).unwrap(),
        )
        .unwrap();
        let mut session = match GraphSession::new_buffer_output_stream(
            graph,
            foreground,
            output,
            BufferRange::new(0, output_bytes),
            output_bytes,
            1,
        ) {
            Ok(session) => session,
            Err(error) => {
                if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                    panic!("required GPU cannot create the {group_size}-group stream: {error}");
                }
                eprintln!("SKIP resident watershed repeat-group contract: {error}");
                return;
            }
        };
        session
            .submit_buffer(descriptor, pixels.clone())
            .expect("submit the exact corridor input");
        let mut words = Vec::new();
        let continuation_submissions = loop {
            match session.poll_buffer_page().unwrap() {
                Some(BufferOutputStreamEvent::Page(page)) => {
                    let (chunks, remainder) = page.bytes.as_chunks::<4>();
                    assert!(remainder.is_empty());
                    words.extend(chunks.iter().map(|chunk| u32::from_ne_bytes(*chunk)));
                }
                Some(BufferOutputStreamEvent::Complete {
                    continuation_submissions,
                    ..
                }) => break continuation_submissions,
                Some(BufferOutputStreamEvent::Cancelled { .. }) => {
                    panic!("successful corridor execution was cancelled")
                }
                None => std::thread::yield_now(),
            }
        };
        assert!(
            continuation_submissions > 0,
            "group {group_size} must exercise runtime convergence beyond the 64-round prefix"
        );
        observed_continuations.push(continuation_submissions);
        assert_eq!(
            words, expected,
            "group {group_size} must match the independent synchronous recurrence"
        );
    }
    assert_eq!(
        observed_continuations,
        [4, 2, 1],
        "smaller repeat groups must perform status continuation checks at the declared cadence"
    );
}

#[cfg(all(feature = "wgpu", feature = "internal-candidate-tests"))]
#[test]
fn resident_temporal_watershed_matches_cpu_across_tile_edges_and_conflicts() {
    use std::num::NonZeroU32;

    use motionforge::algorithms::add_object_watershed_to_graph_until_converged_with_temporal_block;
    use motionforge::prelude::{AlphaMode, ColorMetadata, ColorSpace, FrameDesc, Timestamp};
    use motionforge::{
        BufferDesc, BufferOutputStreamEvent, BufferRange, BufferUsage, GraphSession,
    };

    let fixtures = [
        full_foreground_fixture(65, 33, &[(0, 16), (64, 16)]),
        full_foreground_fixture(257, 1, &[(0, 0)]),
    ];

    for fixture in fixtures {
        let width = fixture.width;
        let height = fixture.height;
        let pixel_count = (width * height) as usize;
        let output_bytes = ((pixel_count + 1) * 4) as u64;
        let image_pixels = fixture
            .foreground
            .iter()
            .flat_map(|foreground| {
                let value = if *foreground { 255 } else { 0 };
                [value, value, value, 255]
            })
            .collect::<Vec<_>>();
        let descriptor = TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        );
        let mut graph = RenderGraph::new();
        let foreground = graph.import_texture(descriptor).unwrap();
        graph.add_upload(foreground, image_pixels.clone()).unwrap();
        let buffer_desc =
            BufferDesc::new(output_bytes, BufferUsage::STORAGE | BufferUsage::COPY_DST);
        let markers = graph.create_buffer(buffer_desc).unwrap();
        let components = graph.create_buffer(buffer_desc).unwrap();
        graph
            .add_buffer_upload(
                markers,
                fixture
                    .markers
                    .iter()
                    .flat_map(|word| word.to_ne_bytes())
                    .collect(),
            )
            .unwrap();
        graph
            .add_buffer_upload(
                components,
                fixture
                    .components
                    .iter()
                    .flat_map(|word| word.to_ne_bytes())
                    .collect(),
            )
            .unwrap();
        let labels = add_object_watershed_to_graph_until_converged_with_temporal_block(
            &mut graph,
            foreground,
            markers,
            components,
            64,
            NonZeroU32::new(4).unwrap(),
            2,
        )
        .unwrap();
        let expected = cpu_watershed_reference(&fixture, width * height);
        let mut session = match GraphSession::new_buffer_output_stream(
            graph,
            foreground,
            labels,
            BufferRange::new(0, output_bytes),
            output_bytes,
            1,
        ) {
            Ok(session) => session,
            Err(error) => {
                if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                    panic!("required GPU cannot create temporal watershed session: {error}");
                }
                eprintln!("SKIP temporal watershed contract: {error}");
                return;
            }
        };
        let frame = FrameDesc {
            image: descriptor,
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Opaque,
            },
            timestamp: Timestamp(0.0),
            index: 0,
        };
        session.submit_buffer(frame, image_pixels).unwrap();
        let mut actual = Vec::new();
        loop {
            match session.poll_buffer_page().unwrap() {
                Some(BufferOutputStreamEvent::Page(page)) => {
                    let (words, remainder) = page.bytes.as_chunks::<4>();
                    assert!(
                        remainder.is_empty(),
                        "temporal label readback must be word-aligned"
                    );
                    actual.extend(words.iter().map(|word| u32::from_ne_bytes(*word)));
                }
                Some(BufferOutputStreamEvent::Complete { .. }) => break,
                Some(BufferOutputStreamEvent::Cancelled { .. }) => {
                    panic!("temporal watershed execution was cancelled")
                }
                None => std::thread::yield_now(),
            }
        }
        assert_eq!(
            actual, expected,
            "two-step temporal tiles must preserve exact labels, boundary, and status for {}",
            fixture.name
        );
    }
}

#[cfg(all(feature = "wgpu", feature = "internal-candidate-tests"))]
#[test]
fn resident_temporal_watershed_preserves_absorbing_conflict_tail() {
    use motionforge::algorithms::add_object_watershed_to_graph_with_temporal_block;
    use motionforge::prelude::{AlphaMode, ColorMetadata, ColorSpace, FrameDesc, Timestamp};
    use motionforge::{
        BufferDesc, BufferOutputStreamEvent, BufferRange, BufferUsage, GraphSession,
    };

    let mut fixture = WatershedFixture::new(
        "temporal tile absorbing conflict tail",
        5,
        3,
        vec![
            true, false, false, false, false, true, true, true, true, true, true, false, false,
            false, false,
        ],
    )
    .seed(0, 0, 1);
    fixture.markers[10] = 2;
    let expected = cpu_watershed_reference(&fixture, 4);
    assert_eq!(
        expected.last(),
        Some(&3),
        "the CPU fixture must retain an unreached tail"
    );

    let pixel_count = (fixture.width * fixture.height) as usize;
    let output_bytes = ((pixel_count + 1) * 4) as u64;
    let image_pixels = fixture
        .foreground
        .iter()
        .flat_map(|foreground| {
            let value = if *foreground { 255 } else { 0 };
            [value, value, value, 255]
        })
        .collect::<Vec<_>>();
    let descriptor = TextureDesc::rgba8_2d(
        fixture.width,
        fixture.height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let foreground = graph.import_texture(descriptor).unwrap();
    graph.add_upload(foreground, image_pixels.clone()).unwrap();
    let buffer_desc = BufferDesc::new(output_bytes, BufferUsage::STORAGE | BufferUsage::COPY_DST);
    let markers = graph.create_buffer(buffer_desc).unwrap();
    let components = graph.create_buffer(buffer_desc).unwrap();
    graph
        .add_buffer_upload(
            markers,
            fixture
                .markers
                .iter()
                .flat_map(|word| word.to_ne_bytes())
                .collect(),
        )
        .unwrap();
    graph
        .add_buffer_upload(
            components,
            fixture
                .components
                .iter()
                .flat_map(|word| word.to_ne_bytes())
                .collect(),
        )
        .unwrap();
    let labels = add_object_watershed_to_graph_with_temporal_block(
        &mut graph, foreground, markers, components, 4, 2,
    )
    .unwrap();
    let mut session = GraphSession::new_buffer_output_stream(
        graph,
        foreground,
        labels,
        BufferRange::new(0, output_bytes),
        output_bytes,
        1,
    )
    .expect("required GPU must create the bounded conflict-tail session");
    session
        .submit_buffer(
            FrameDesc {
                image: descriptor,
                color: ColorMetadata {
                    color_space: ColorSpace::Srgb,
                    alpha_mode: AlphaMode::Opaque,
                },
                timestamp: Timestamp(0.0),
                index: 0,
            },
            image_pixels,
        )
        .unwrap();
    let mut actual = Vec::new();
    loop {
        match session.poll_buffer_page().unwrap() {
            Some(BufferOutputStreamEvent::Page(page)) => {
                let (words, remainder) = page.bytes.as_chunks::<4>();
                assert!(remainder.is_empty());
                actual.extend(words.iter().map(|word| u32::from_ne_bytes(*word)));
            }
            Some(BufferOutputStreamEvent::Complete { .. }) => break,
            Some(BufferOutputStreamEvent::Cancelled { .. }) => panic!("unexpected cancellation"),
            None => std::thread::yield_now(),
        }
    }
    assert_eq!(
        actual, expected,
        "conflict pixels must block downstream propagation"
    );
}

#[cfg(feature = "internal-candidate-tests")]
#[test]
fn resident_temporal_watershed_graph_declares_two_logical_rounds_per_dispatch() {
    use std::num::NonZeroU32;

    use motionforge::algorithms::add_object_watershed_to_graph_until_converged_with_temporal_block;
    use motionforge::graph::{Access, BufferDesc, BufferUsage};

    let (width, height) = (65_u32, 33_u32);
    let pixel_count = width * height;
    let mut graph = RenderGraph::new();
    let foreground = graph
        .import_texture(TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        ))
        .unwrap();
    graph
        .add_upload(
            foreground,
            vec![0; usize::try_from(pixel_count).unwrap() * 4],
        )
        .unwrap();
    let buffer_desc = BufferDesc::new(
        u64::from(pixel_count + 1) * 4,
        BufferUsage::STORAGE | BufferUsage::COPY_DST,
    );
    let labels = graph.create_buffer(buffer_desc).unwrap();
    let components = graph.create_buffer(buffer_desc).unwrap();
    graph
        .add_buffer_upload(labels, vec![0; ((pixel_count + 1) * 4) as usize])
        .unwrap();
    graph
        .add_buffer_upload(components, vec![0; ((pixel_count + 1) * 4) as usize])
        .unwrap();
    let watershed_output = add_object_watershed_to_graph_until_converged_with_temporal_block(
        &mut graph,
        foreground,
        labels,
        components,
        64,
        NonZeroU32::new(4).unwrap(),
        2,
    )
    .unwrap();

    let plan = graph.finish().unwrap();
    let temporal_passes = plan
        .buffer_passes()
        .into_iter()
        .filter(|pass| pass.shader.as_str() == "motionforge.object_watershed.temporal2")
        .collect::<Vec<_>>();
    assert_eq!(temporal_passes.len(), 64);
    let first = temporal_passes[0];
    assert_eq!(first.workgroups, [5, 3, 1]);
    assert!(first.parameters.is_empty());
    assert_eq!(first.reads.len(), 2);
    assert_eq!(first.writes.len(), 1);
    assert_ne!(first.reads[0], first.writes[0]);
    assert_eq!(first.bindings[0].slot, 0);
    assert_eq!(first.bindings[0].buffer, first.reads[0]);
    assert_eq!(first.bindings[0].access, Access::Read);
    assert_eq!(first.bindings[1].slot, 1);
    assert_eq!(first.bindings[1].buffer, first.writes[0]);
    assert_eq!(first.bindings[1].access, Access::Write);
    assert_eq!(first.bindings[2].slot, 2);
    assert_eq!(first.bindings[2].buffer, first.reads[1]);
    assert_eq!(first.bindings[2].access, Access::Read);
    let source = plan.shader_source(&first.shader).unwrap();
    assert_eq!(source.matches("array<u32, 400>").count(), 2);
    assert!(source.contains("workgroupBarrier()"));

    let region = plan.runtime_repeat_regions().first().unwrap();
    assert_eq!(region.rounds_per_chunk, 64);
    assert_eq!(region.chunks_per_submission, 4);
    assert_eq!(region.passes.len(), 34);
    assert_eq!(region.condition_buffer, watershed_output);
    assert_eq!(region.condition_offset, u64::from(pixel_count) * 4);
    assert_eq!(
        region.maximum_repeats,
        u64::from(pixel_count).div_ceil(64) + 1
    );
}

#[cfg(feature = "wgpu")]
struct WatershedFixture {
    name: &'static str,
    width: u32,
    height: u32,
    foreground: Vec<bool>,
    markers: Vec<u32>,
    components: Vec<u32>,
}

#[cfg(feature = "wgpu")]
impl WatershedFixture {
    fn new(name: &'static str, width: u32, height: u32, foreground: Vec<bool>) -> Self {
        let pixel_count = (width * height) as usize;
        assert_eq!(foreground.len(), pixel_count);
        let mut components = foreground
            .iter()
            .map(|is_foreground| u32::from(*is_foreground))
            .collect::<Vec<_>>();
        components.push(0);
        let markers = vec![0; pixel_count + 1];
        Self {
            name,
            width,
            height,
            foreground,
            markers,
            components,
        }
    }

    fn seed(mut self, x: u32, y: u32, label: u32) -> Self {
        let index = (y * self.width + x) as usize;
        assert!(self.foreground[index], "seed must lie on the foreground");
        self.markers[index] = label;
        self
    }
}

#[cfg(feature = "wgpu")]
fn corridor_fixture() -> WatershedFixture {
    let (width, height) = (19, 17);
    let mut foreground = vec![false; (width * height) as usize];
    for x in 0..width {
        foreground[(8 * width + x) as usize] = true;
    }
    for y in 0..height {
        foreground[(y * width + 9) as usize] = true;
    }
    WatershedFixture::new(
        "edge-reaching corridor across tile boundary",
        width,
        height,
        foreground,
    )
    .seed(0, 8, 1)
}

#[cfg(feature = "wgpu")]
fn thin_fixture(width: u32, height: u32) -> WatershedFixture {
    WatershedFixture::new(
        if width > height {
            "thin horizontal channel"
        } else {
            "thin vertical channel"
        },
        width,
        height,
        vec![true; (width * height) as usize],
    )
    .seed(0, 0, 1)
}

#[cfg(feature = "wgpu")]
fn full_foreground_fixture(width: u32, height: u32, seeds: &[(u32, u32)]) -> WatershedFixture {
    let mut fixture = WatershedFixture::new(
        if seeds.len() == 2 {
            "equidistant fronts across workgroup boundary"
        } else {
            "three fronts with unequal distances"
        },
        width,
        height,
        vec![true; (width * height) as usize],
    );
    for (index, (x, y)) in seeds.iter().copied().enumerate() {
        fixture.markers[(y * width + x) as usize] = index as u32 + 1;
    }
    fixture
}

#[cfg(feature = "wgpu")]
fn disconnected_fixture() -> WatershedFixture {
    let (width, height) = (21, 19);
    let mut foreground = vec![false; (width * height) as usize];
    for y in 2..17 {
        for x in 2..9 {
            foreground[(y * width + x) as usize] = true;
        }
        for x in 12..19 {
            foreground[(y * width + x) as usize] = true;
        }
    }
    WatershedFixture::new(
        "disconnected foreground with an unseeded basin",
        width,
        height,
        foreground,
    )
    .seed(5, 9, 1)
}

#[cfg(feature = "wgpu")]
fn irregular_fixture(width: u32, height: u32) -> WatershedFixture {
    let foreground = (0..height)
        .flat_map(|y| {
            (0..width).map(move |x| {
                let value = x.wrapping_mul(17) ^ y.wrapping_mul(31) ^ (x * y).wrapping_add(7);
                value % 7 != 0 || x == 15 || y == 13
            })
        })
        .collect();
    WatershedFixture::new("deterministic irregular mask", width, height, foreground).seed(1, 1, 1)
}

#[cfg(feature = "wgpu")]
fn block_checkerboard_fixture(width: u32, height: u32) -> WatershedFixture {
    let mut fixture = WatershedFixture::new(
        "8x8 block checkerboard",
        width,
        height,
        vec![false; (width * height) as usize],
    );
    let mut marker_label = 1_u32;
    for block_y in (0..height).step_by(8) {
        for block_x in (0..width).step_by(8) {
            if !(block_x / 8 + block_y / 8).is_multiple_of(2) {
                continue;
            }
            let end_x = (block_x + 8).min(width);
            let end_y = (block_y + 8).min(height);
            for y in block_y..end_y {
                for x in block_x..end_x {
                    let index = (y * width + x) as usize;
                    fixture.foreground[index] = true;
                    fixture.components[index] = 1;
                }
            }
            let seed_x = block_x + (end_x - block_x) / 2;
            let seed_y = block_y + (end_y - block_y) / 2;
            fixture.markers[(seed_y * width + seed_x) as usize] = marker_label;
            marker_label += 1;
        }
    }
    fixture
}

#[cfg(feature = "wgpu")]
fn long_tile_path_fixture() -> WatershedFixture {
    let width = 16;
    let height = 16;
    let mut foreground = vec![false; (width * height) as usize];
    for row in 0..8 {
        let y = row * 2;
        for x in 0..width {
            foreground[(y * width + x) as usize] = true;
        }
        if row < 7 {
            let connector_x = if row % 2 == 0 { width - 1 } else { 0 };
            foreground[((y + 1) * width + connector_x) as usize] = true;
        }
    }
    WatershedFixture::new(
        "long serpentine path inside one tile",
        width,
        height,
        foreground,
    )
    .seed(0, 0, 1)
}

#[cfg(feature = "wgpu")]
fn assert_tile_local_watershed_matches_cpu(
    fixture: &WatershedFixture,
    certificate: &motionforge::algorithms::ObjectWatershedTileIndependenceCertificate,
) {
    let expected = cpu_watershed_reference(fixture, 256);
    let actual = execute_gpu_watershed_tile_local(fixture, certificate)
        .unwrap_or_else(|| panic!("required GPU is unavailable for {}", fixture.name));
    assert_eq!(
        actual, expected,
        "tile-local labels/status differ from the independent recurrence for {}",
        fixture.name
    );
}

#[cfg(feature = "wgpu")]
fn cpu_watershed_reference(fixture: &WatershedFixture, iterations: u32) -> Vec<u32> {
    let count = fixture.foreground.len();
    let width = fixture.width as usize;
    let height = fixture.height as usize;
    let mut current = fixture
        .foreground
        .iter()
        .enumerate()
        .map(|(index, is_foreground)| {
            if !is_foreground {
                1
            } else if fixture.markers[index] != 0 {
                fixture.markers[index] + 1
            } else {
                0
            }
        })
        .collect::<Vec<_>>();
    let mut previous = current.clone();

    for _ in 0..iterations {
        let mut next = current.clone();
        for index in 0..count {
            if current[index] != 0 {
                continue;
            }
            let x = index % width;
            let y = index / width;
            let neighbors = [
                (x > 0).then_some(index.wrapping_sub(1)),
                (x + 1 < width).then_some(index + 1),
                (y > 0).then_some(index.wrapping_sub(width)),
                (y + 1 < height).then_some(index + width),
            ];
            let mut owner = 0;
            let mut conflict = false;
            for neighbor in neighbors.into_iter().flatten() {
                let label = current[neighbor];
                if label <= 1 || label == u32::MAX {
                    continue;
                }
                if owner != 0 && owner != label {
                    conflict = true;
                } else {
                    owner = label;
                }
            }
            next[index] = if conflict { u32::MAX } else { owner };
        }
        previous = std::mem::replace(&mut current, next);
    }

    let changed = current != previous;
    let has_unreached = current.contains(&0);
    let has_component_pixels = fixture.components[..count]
        .iter()
        .any(|component| *component != 0);
    let has_markers = fixture.markers[..count].iter().any(|label| *label != 0);
    let upstream_failure = fixture.components[count] != 0 || fixture.markers[count] != 0;
    let mut output = current.clone();
    for index in 0..count {
        let label = current[index];
        if label <= 1 || label == u32::MAX {
            continue;
        }
        let x = index % width;
        let y = index / width;
        let neighbors = [
            (x > 0).then_some(index.wrapping_sub(1)),
            (x + 1 < width).then_some(index + 1),
            (y > 0).then_some(index.wrapping_sub(width)),
            (y + 1 < height).then_some(index + width),
        ];
        if neighbors.into_iter().flatten().any(|neighbor| {
            let other = current[neighbor];
            other > 1 && other != u32::MAX && other < label
        }) {
            output[index] = u32::MAX;
        }
    }
    let mut status = 0;
    if has_unreached {
        status = 3;
    }
    if changed {
        status = 1;
    }
    if has_component_pixels && !has_markers {
        status = 4;
    }
    if upstream_failure {
        status = 2;
    }
    output.push(status);
    output
}

#[cfg(feature = "wgpu")]
fn cpu_watershed_paged_generations(
    fixture: &WatershedFixture,
    page_width: u32,
    page_height: u32,
    page_order: &[usize],
    iterations: u32,
) -> Vec<Vec<u32>> {
    assert!(page_width > 0 && page_height > 0);
    let width = fixture.width as usize;
    let height = fixture.height as usize;
    let page_width = page_width as usize;
    let page_height = page_height as usize;
    let pages_x = width.div_ceil(page_width);
    let pages_y = height.div_ceil(page_height);
    assert_eq!(page_order.len(), pages_x * pages_y);
    let mut current = fixture
        .foreground
        .iter()
        .enumerate()
        .map(|(index, foreground)| {
            if !foreground {
                1
            } else if fixture.markers[index] != 0 {
                fixture.markers[index] + 1
            } else {
                0
            }
        })
        .collect::<Vec<_>>();
    let mut generations = vec![current.clone()];

    for _ in 0..iterations {
        let mut next = current.clone();
        for page in page_order {
            let page_x = page % pages_x;
            let page_y = page / pages_x;
            let start_x = page_x * page_width;
            let start_y = page_y * page_height;
            let end_x = (start_x + page_width).min(width);
            let end_y = (start_y + page_height).min(height);
            for y in start_y..end_y {
                for x in start_x..end_x {
                    let index = y * width + x;
                    if current[index] != 0 {
                        continue;
                    }
                    let neighbors = [
                        (x > 0).then_some(index.wrapping_sub(1)),
                        (x + 1 < width).then_some(index + 1),
                        (y > 0).then_some(index.wrapping_sub(width)),
                        (y + 1 < height).then_some(index + width),
                    ];
                    let mut owner = 0;
                    let mut conflict = false;
                    for neighbor in neighbors.into_iter().flatten() {
                        let label = current[neighbor];
                        if label <= 1 || label == u32::MAX {
                            continue;
                        }
                        if owner != 0 && owner != label {
                            conflict = true;
                        } else {
                            owner = label;
                        }
                    }
                    next[index] = if conflict { u32::MAX } else { owner };
                }
            }
        }
        current = next;
        generations.push(current.clone());
    }
    generations
}

#[cfg(feature = "wgpu")]
fn cpu_watershed_layered_frontier_generations(
    fixture: &WatershedFixture,
    iterations: u32,
    reverse_frontier: bool,
) -> (Vec<Vec<u32>>, u64) {
    let width = fixture.width as usize;
    let height = fixture.height as usize;
    let pixel_count = width * height;
    let mut current = fixture
        .foreground
        .iter()
        .enumerate()
        .map(|(index, foreground)| {
            if !foreground {
                1
            } else if fixture.markers[index] != 0 {
                fixture.markers[index] + 1
            } else {
                0
            }
        })
        .collect::<Vec<_>>();
    let mut frontier = current
        .iter()
        .enumerate()
        .filter_map(|(index, label)| (*label > 1 && *label != u32::MAX).then_some(index))
        .collect::<Vec<_>>();
    let mut generations = vec![current.clone()];
    let mut candidate_owners = vec![0_u32; pixel_count];
    let mut touched = Vec::new();
    let mut neighbor_checks = 0;

    for _ in 0..iterations {
        if reverse_frontier {
            frontier.reverse();
        }
        touched.clear();
        for &index in &frontier {
            let x = index % width;
            let y = index / width;
            let neighbors = [
                (x > 0).then(|| index - 1),
                (x + 1 < width).then(|| index + 1),
                (y > 0).then(|| index - width),
                (y + 1 < height).then(|| index + width),
            ];
            for neighbor in neighbors.into_iter().flatten() {
                neighbor_checks += 1;
                if current[neighbor] != 0 {
                    continue;
                }
                let proposal = &mut candidate_owners[neighbor];
                if *proposal == 0 {
                    *proposal = current[index];
                    touched.push(neighbor);
                } else if *proposal != current[index] {
                    *proposal = u32::MAX;
                }
            }
        }

        let mut next_frontier = Vec::with_capacity(touched.len());
        for &index in &touched {
            let label = candidate_owners[index];
            current[index] = label;
            if label > 1 && label != u32::MAX {
                next_frontier.push(index);
            }
            candidate_owners[index] = 0;
        }
        frontier = next_frontier;
        generations.push(current.clone());
    }

    (generations, neighbor_checks)
}

#[cfg(feature = "wgpu")]
fn execute_gpu_watershed_image(
    width: u32,
    height: u32,
    foreground_mask: &[bool],
    marker_labels: &[u32],
    component_labels: &[u32],
    iterations: u32,
) -> Option<Vec<u32>> {
    use motionforge::algorithms::add_object_watershed_to_graph;
    use motionforge::prelude::{AlphaMode, ColorMetadata, ColorSpace, FrameDesc, Timestamp};
    use motionforge::{BufferDesc, BufferRange, BufferUsage, GraphSession};

    let pixel_count = (width * height) as usize;
    assert_eq!(foreground_mask.len(), pixel_count);
    assert_eq!(marker_labels.len(), pixel_count + 1);
    assert_eq!(component_labels.len(), pixel_count + 1);
    let image_pixels = foreground_mask
        .iter()
        .flat_map(|foreground| {
            let value = if *foreground { 255 } else { 0 };
            [value, value, value, 255]
        })
        .collect::<Vec<_>>();
    let desc = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let foreground = graph.import_texture(desc).unwrap();
    graph.add_upload(foreground, image_pixels.clone()).unwrap();
    let buffer_desc = BufferDesc::new(
        ((pixel_count + 1) * 4) as u64,
        BufferUsage::STORAGE | BufferUsage::COPY_DST,
    );
    let markers = graph.create_buffer(buffer_desc).unwrap();
    let components = graph.create_buffer(buffer_desc).unwrap();
    graph
        .add_buffer_upload(
            markers,
            marker_labels
                .iter()
                .flat_map(|label| label.to_ne_bytes())
                .collect(),
        )
        .unwrap();
    graph
        .add_buffer_upload(
            components,
            component_labels
                .iter()
                .flat_map(|label| label.to_ne_bytes())
                .collect(),
        )
        .unwrap();
    let output =
        add_object_watershed_to_graph(&mut graph, foreground, markers, components, iterations)
            .unwrap();
    let output_bytes = ((pixel_count + 1) * 4) as u64;
    let mut session = match GraphSession::new_buffer_output(
        graph,
        foreground,
        output,
        BufferRange::new(0, output_bytes),
        1,
    ) {
        Ok(session) => session,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("required GPU unavailable for {width}x{height} watershed: {error}");
            }
            eprintln!("SKIP: watershed GPU unavailable for {width}x{height}: {error}");
            return None;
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
    session.submit_buffer(frame, image_pixels).unwrap();
    loop {
        if let Some((_, output)) = session.poll_buffer_completed().unwrap() {
            return Some(output.into_u32s().unwrap());
        }
        std::thread::yield_now();
    }
}

#[cfg(feature = "wgpu")]
fn execute_gpu_watershed_tile_local(
    fixture: &WatershedFixture,
    certificate: &motionforge::algorithms::ObjectWatershedTileIndependenceCertificate,
) -> Option<Vec<u32>> {
    use motionforge::algorithms::add_object_watershed_to_graph_until_converged_for_independent_tiles;
    use motionforge::prelude::{AlphaMode, ColorMetadata, ColorSpace, FrameDesc, Timestamp};
    use motionforge::{BufferDesc, BufferRange, BufferUsage, GraphSession};

    let pixel_count = fixture.foreground.len();
    let image_pixels = fixture
        .foreground
        .iter()
        .flat_map(|foreground| {
            let value = if *foreground { 255 } else { 0 };
            [value, value, value, 255]
        })
        .collect::<Vec<_>>();
    let desc = TextureDesc::rgba8_2d(
        fixture.width,
        fixture.height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let foreground = graph.import_texture(desc).unwrap();
    graph.add_upload(foreground, image_pixels.clone()).unwrap();
    let buffer_desc = BufferDesc::new(
        ((pixel_count + 1) * 4) as u64,
        BufferUsage::STORAGE | BufferUsage::COPY_DST,
    );
    let markers = graph.create_buffer(buffer_desc).unwrap();
    graph
        .add_buffer_upload(
            markers,
            fixture
                .markers
                .iter()
                .flat_map(|label| label.to_ne_bytes())
                .collect(),
        )
        .unwrap();
    let output = add_object_watershed_to_graph_until_converged_for_independent_tiles(
        &mut graph,
        foreground,
        markers,
        *certificate,
    )
    .unwrap();
    let output_bytes = ((pixel_count + 1) * 4) as u64;
    let mut session = match GraphSession::new_buffer_output(
        graph,
        foreground,
        output,
        BufferRange::new(0, output_bytes),
        1,
    ) {
        Ok(session) => session,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("required GPU unavailable for tile-local watershed: {error}");
            }
            eprintln!("SKIP: tile-local watershed GPU unavailable: {error}");
            return None;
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
    session.submit_buffer(frame, image_pixels).unwrap();
    loop {
        if let Some((_, output)) = session.poll_buffer_completed().unwrap() {
            return Some(output.into_u32s().unwrap());
        }
        std::thread::yield_now();
    }
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_object_marker_default_budget_converges_on_large_foreground_disk() {
    use motionforge::graph::{GraphOutputs, OutputBinding, OutputResource};
    use motionforge::prelude::{AlphaMode, ColorMetadata, ColorSpace, FrameDesc, Timestamp};
    use motionforge::{BufferRange, GraphOutputValue, GraphSession};

    let (width, height) = (320_u32, 320_u32);
    let center = (width / 2, height / 2);
    let radius = 150_i32;
    let mut pixels = [0, 0, 0, 255].repeat((width * height) as usize);
    for y in 0..height {
        for x in 0..width {
            let dx = x as i32 - center.0 as i32;
            let dy = y as i32 - center.1 as i32;
            if dx * dx + dy * dy <= radius * radius {
                let offset = ((y * width + x) * 4) as usize;
                pixels[offset..offset + 4].copy_from_slice(&[255, 255, 255, 255]);
            }
        }
    }
    let center_row_start = (center.1 * width * 4) as usize;
    let vertical_diameter = pixels[center_row_start..center_row_start + (width * 4) as usize]
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|pixel| pixel[0] != 0)
        .count();
    assert!(vertical_diameter > 256);

    let desc = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(desc).unwrap();
    graph.add_upload(input, pixels.clone()).unwrap();
    let marker = graph
        .attach(ObjectMarkerNode::with_config(
            input,
            ObjectMarkerConfig {
                watershed_iteration_budget: 1,
                ..ObjectMarkerConfig::default()
            },
        ))
        .unwrap();
    let contours = marker.contours.expect("default config declares contours");
    let outputs = GraphOutputs::try_new(vec![
        OutputBinding::new("contours", OutputResource::Buffer(contours.buffer))
            .with_buffer_range(BufferRange::new(0, contours.byte_len)),
        OutputBinding::new("labels", OutputResource::Buffer(marker.labels_and_status)),
    ])
    .unwrap();
    let mut session = match GraphSession::new_outputs(graph, input, outputs, 1) {
        Ok(session) => session,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("GPU required: {error}");
            }
            eprintln!("skipping large-disk Object Marker GPU test: {error}");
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
        panic!("expected contour edge buffer");
    };
    let GraphOutputValue::Buffer(label_readback) = outputs.next().unwrap().value else {
        panic!("expected watershed label and status buffer");
    };
    let edges = edge_readback.into_u32s().unwrap();
    let labels_and_status = label_readback.into_u32s().unwrap();
    let pixel_count = (width * height) as usize;
    assert_eq!(labels_and_status.len(), pixel_count + 1);
    assert_eq!(
        labels_and_status[pixel_count], 0,
        "high-level Object Marker execution must continue in GPU chunks until stable"
    );
    assert!(
        labels_and_status[..pixel_count]
            .iter()
            .any(|&label| label != 0),
        "converged watershed must produce at least one non-background basin label"
    );
    assert_ne!(
        labels_and_status[(center.1 * width + center.0) as usize],
        0,
        "the disk center must belong to a foreground basin"
    );

    let rings = contours
        .decode(&edges, Some(&labels_and_status))
        .expect("converged labels and GPU contour records must decode");
    assert!(
        !rings.is_empty(),
        "the foreground disk must produce at least one contour ring"
    );
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_object_components_match_independent_eight_connected_flood_fill() {
    let mut fixtures = vec![
        ("empty", 19, 13, vec![0; 19 * 13], 1),
        ("full", 19, 13, vec![1; 19 * 13], 20),
        ("full-16x16-opposite-corners", 16, 16, vec![1; 16 * 16], 2),
        (
            "full-partial-19x17-opposite-corners",
            19,
            17,
            vec![1; 19 * 17],
            4,
        ),
    ];

    let mut one_tile_serpentine = vec![0; 16 * 16];
    for row in 0..8 {
        let y = row * 2;
        for step in 0..16 {
            let x = if row % 2 == 0 { step } else { 15 - step };
            one_tile_serpentine[y * 16 + x] = 1;
        }
        if row < 7 {
            let connector_x = if row % 2 == 0 { 15 } else { 0 };
            one_tile_serpentine[(y + 1) * 16 + connector_x] = 1;
        }
    }
    fixtures.push((
        "one-tile-serpentine",
        16,
        16,
        one_tile_serpentine.clone(),
        140,
    ));

    let mut diagonal = vec![0; 19 * 17];
    diagonal[15 * 19 + 15] = 1;
    diagonal[16 * 19 + 16] = 1;
    diagonal[2 * 19 + 2] = 1;
    let four_connected = cpu_component_labels(19, 17, &diagonal, false);
    let eight_connected = cpu_component_labels(19, 17, &diagonal, true);
    assert_ne!(four_connected[15 * 19 + 15], four_connected[16 * 19 + 16]);
    assert_eq!(eight_connected[15 * 19 + 15], eight_connected[16 * 19 + 16]);
    fixtures.push(("diagonal-eight-connected", 19, 17, diagonal, 3));

    let mut snake = vec![0; 17 * 17];
    for row in 0..8 {
        let y = 1 + row * 2;
        for step in 0..15 {
            let x = if row % 2 == 0 { 1 + step } else { 15 - step };
            snake[y * 17 + x] = 1;
        }
        if row < 7 {
            let connector_x = if row % 2 == 0 { 15 } else { 1 };
            snake[(y + 1) * 17 + connector_x] = 1;
        }
    }
    fixtures.push(("long-thin-serpentine", 17, 17, snake, 140));

    let mut tile_edges = vec![0; 19 * 19];
    tile_edges[19 + 1] = 1;
    tile_edges[4 * 19 + 15] = 1;
    tile_edges[4 * 19 + 16] = 1;
    tile_edges[15 * 19 + 4] = 1;
    tile_edges[16 * 19 + 4] = 1;
    tile_edges[15 * 19 + 15] = 1;
    tile_edges[16 * 19 + 16] = 1;
    fixtures.push(("disconnected-tile-edge-joins", 19, 19, tile_edges, 20));

    for (name, width, height, mask, budget) in fixtures {
        let expected = cpu_component_labels(width, height, &mask, true);
        let actual = match execute_gpu_components(width as u32, height as u32, &mask, budget) {
            Some(labels) => labels,
            None => return,
        };
        let status = actual[actual.len() - 1];
        assert_eq!(status, 0, "{name}: CCL did not converge");
        assert_eq!(
            &actual[..expected.len()],
            expected.as_slice(),
            "{name}: GPU labels differ from independent 8-connected flood fill"
        );
    }
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_object_components_pointer_jump_matches_flood_fill_and_reports_exhaustion() {
    let mut serpentine = vec![0; 16 * 16];
    for row in 0..8 {
        let y = row * 2;
        for step in 0..16 {
            let x = if row % 2 == 0 { step } else { 15 - step };
            serpentine[y * 16 + x] = 1;
        }
        if row < 7 {
            let connector_x = if row % 2 == 0 { 15 } else { 0 };
            serpentine[(y + 1) * 16 + connector_x] = 1;
        }
    }

    let mut cross_tile_serpentine = vec![0; 33 * 33];
    for y in (0..33).step_by(2) {
        for x in 0..33 {
            cross_tile_serpentine[y * 33 + x] = 1;
        }
        if y + 1 < 33 {
            let connector_x = if (y / 2) % 2 == 0 { 32 } else { 0 };
            cross_tile_serpentine[(y + 1) * 33 + connector_x] = 1;
        }
    }
    let mut diagonal = vec![0; 19 * 17];
    for coordinate in 0..17 {
        diagonal[coordinate * 19 + coordinate] = 1;
    }
    let fragmented = (0..33 * 29)
        .map(|index| {
            let x = index % 33;
            let y = index / 33;
            u8::from((x * 17 + y * 29 + x * y * 11) % 23 < 9)
        })
        .collect::<Vec<_>>();
    let fixtures = [
        ("empty", 19, 13, vec![0; 19 * 13], 24),
        ("full-partial", 19, 17, vec![1; 19 * 17], 24),
        ("serpentine", 16, 16, serpentine.clone(), 24),
        (
            "checkerboard",
            19,
            17,
            (0..19 * 17).map(|index| u8::from(index % 2 == 0)).collect(),
            24,
        ),
        ("diagonal-eight-connected", 19, 17, diagonal, 24),
        ("fragmented-partial-workgroups", 33, 29, fragmented, 48),
        (
            "cross-tile-serpentine",
            33,
            33,
            cross_tile_serpentine.clone(),
            48,
        ),
    ];
    for (name, width, height, mask, budget) in fixtures {
        let expected = cpu_component_labels(width, height, &mask, true);
        let actual =
            match execute_gpu_components_pointer_jump(width as u32, height as u32, &mask, budget) {
                Some(labels) => labels,
                None => return,
            };
        assert_eq!(
            actual.last(),
            Some(&0),
            "{name}: pointer-jump solver did not converge"
        );
        assert_eq!(
            &actual[..expected.len()],
            expected.as_slice(),
            "{name}: pointer-jump labels differ from independent 8-connected flood fill"
        );
    }

    let exhausted = match execute_gpu_components_pointer_jump(33, 33, &cross_tile_serpentine, 24) {
        Some(labels) => labels,
        None => return,
    };
    assert_eq!(
        exhausted.last(),
        Some(&1),
        "short cross-tile budget must report exhaustion"
    );
    assert_eq!(
        exhausted,
        cpu_component_pointer_jump_reference(33, 33, &cross_tile_serpentine, 24),
        "short cross-tile budget must preserve the pointer-jump recurrence"
    );

    let partial = match execute_gpu_components_pointer_jump(16, 16, &serpentine, 1) {
        Some(labels) => labels,
        None => return,
    };
    let expected_partial = cpu_component_pointer_jump_reference(16, 16, &serpentine, 1);
    assert_eq!(
        partial, expected_partial,
        "one-round intermediate labels/status"
    );
    assert_eq!(partial.last(), Some(&1), "one round must report exhaustion");
}

#[test]
fn object_components_pointer_jump_plan_declares_budget_and_shader_contract() {
    use motionforge::algorithms::add_object_components_pointer_jump_to_graph;
    use motionforge::graph::{Pass, ShaderId};

    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(19, 17, TextureUsage::SAMPLED))
        .unwrap();
    let labels = add_object_components_pointer_jump_to_graph(&mut graph, input, 3).unwrap();
    let plan = graph.finish().unwrap();
    let passes: Vec<_> = plan
        .passes()
        .iter()
        .filter_map(|pass| match pass {
            Pass::BufferCompute(pass)
                if pass.shader.as_str() == "motionforge.object_components_pointer_jump" =>
            {
                Some(pass)
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        passes.len(),
        3,
        "one graph pass per configured pointer-jump round"
    );
    assert!(passes.iter().all(|pass| pass.workgroups == [2, 2, 1]));
    assert!(passes.iter().all(|pass| pass.parameters.is_empty()));
    assert_eq!(passes[0].bindings.len(), 3);
    assert_eq!(passes[0].bindings[0].slot, 0);
    assert_eq!(passes[0].bindings[1].slot, 1);
    assert_eq!(passes[0].bindings[2].slot, 2);
    assert!(
        plan.shader_source(&ShaderId::new("motionforge.object_components_pointer_jump"))
            .is_some()
    );
    assert!(plan.buffers().iter().any(|buffer| buffer.id == labels));
}

#[test]
fn object_marker_pointer_jump_declares_ordered_convergent_component_stages() {
    use motionforge::graph::RuntimeRepeatRegion;

    let (width, height) = (33_u32, 33_u32);
    let pixel_count = u64::from(width) * u64::from(height);
    let mut graph = RenderGraph::new();
    let input = graph
        .import_texture(TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED))
        .unwrap();
    let output = graph
        .attach(ObjectMarkerNode::with_config(
            input,
            ObjectMarkerConfig {
                component_solver: ObjectMarkerComponentSolver::PointerJumping,
                component_iteration_budget: 1,
                watershed_iteration_budget: 1,
                include_contours: false,
                ..ObjectMarkerConfig::default()
            },
        ))
        .unwrap();
    let plan = graph.finish().unwrap();
    let regions = plan.runtime_repeat_regions();
    assert_eq!(
        regions.len(),
        3,
        "foreground CCL, marker CCL, then watershed"
    );

    let region_end = |region: &RuntimeRepeatRegion| {
        plan.pass_ids()
            .iter()
            .position(|pass| pass == region.passes.last().unwrap())
            .expect("runtime repeat passes are in the plan")
    };
    let region_start = |region: &RuntimeRepeatRegion| {
        plan.pass_ids()
            .iter()
            .position(|pass| pass == region.initial_passes.first().unwrap())
            .expect("runtime initial status passes are in the plan")
    };
    let shader_for = |pass_id| {
        let index = plan
            .pass_ids()
            .iter()
            .position(|candidate| *candidate == pass_id)
            .expect("runtime pass exists in plan");
        match &plan.passes()[index] {
            motionforge::graph::Pass::BufferCompute(pass) => pass.shader.as_str(),
            other => panic!("pointer-jump stages are buffer compute passes, got {other:?}"),
        }
    };

    for region in &regions[..2] {
        assert_eq!(region.condition_offset, pixel_count * 4);
        assert!(region.rounds_per_chunk > 0 && region.rounds_per_chunk % 2 == 0);
        assert!(
            1 + u64::from(region.rounds_per_chunk) * region.maximum_repeats >= pixel_count,
            "initial configured round plus runtime chunks covers the P-round proof"
        );
        assert_eq!(region.initial_passes.len(), 2);
        assert!(
            region
                .initial_passes
                .iter()
                .any(|pass| shader_for(*pass) == "motionforge.object_components_check")
        );
        assert!(
            region
                .initial_passes
                .iter()
                .any(|pass| shader_for(*pass) == "motionforge.object_components_check_reduce")
        );
        let propagation_passes = region
            .passes
            .iter()
            .filter(|pass| shader_for(**pass) == "motionforge.object_components_pointer_jump")
            .collect::<Vec<_>>();
        assert_eq!(propagation_passes.len(), region.rounds_per_chunk as usize);
        assert_eq!(
            region.passes.len(),
            propagation_passes.len() + 2,
            "every repeat chunk ends with a global convergence check and reduction"
        );
    }
    assert!(region_end(&regions[0]) < region_start(&regions[1]));
    assert!(region_end(&regions[1]) < region_start(&regions[2]));
    assert_eq!(
        regions[2].condition_buffer, output.labels_and_status,
        "watershed status remains the final label trailer"
    );
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_pointer_jump_runtime_matches_cpu_and_withholds_incomplete_labels() {
    use motionforge::algorithms::add_object_components_pointer_jump_until_converged_to_graph;
    use motionforge::prelude::{AlphaMode, ColorMetadata, ColorSpace, FrameDesc, Timestamp};
    use motionforge::{BufferRange, GraphSession};

    let mut serpentine = vec![0_u8; 33 * 33];
    for y in (0..33).step_by(2) {
        for x in 0..33 {
            serpentine[y * 33 + x] = 1;
        }
        if y + 1 < 33 {
            let connector_x = if (y / 2) % 2 == 0 { 32 } else { 0 };
            serpentine[(y + 1) * 33 + connector_x] = 1;
        }
    }
    let mut diagonal_corner = vec![0_u8; 33 * 33];
    diagonal_corner[15 * 33 + 15] = 1;
    diagonal_corner[16 * 33 + 16] = 1;
    let fixtures = [
        ("33x33 serpentine", serpentine, true),
        ("33x33 four-tile diagonal", diagonal_corner, false),
    ];

    for (name, mask, expect_initial_status_to_continue) in fixtures {
        let (width, height) = (33_u32, 33_u32);
        let pixels = mask
            .iter()
            .flat_map(|&value| [value * 255, value * 255, value * 255, 255])
            .collect::<Vec<_>>();
        let desc = TextureDesc::rgba8_2d(
            width,
            height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        );
        let mut graph = RenderGraph::new();
        let input = graph.import_texture(desc).unwrap();
        graph.add_upload(input, pixels.clone()).unwrap();
        let labels =
            add_object_components_pointer_jump_until_converged_to_graph(&mut graph, input, 1)
                .unwrap();
        let range = BufferRange::new(0, ((width * height + 1) * 4) as u64);
        let mut session = match GraphSession::new_buffer_output(graph, input, labels, range, 1) {
            Ok(session) => session,
            Err(error) => {
                if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                    panic!(
                        "MOTIONFORGE_REQUIRE_GPU=1 requires pointer-jump runtime fixture {name}: {error}"
                    );
                }
                eprintln!("skipping pointer-jump runtime GPU fixture {name}: {error}");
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
        let first_poll = session.poll_buffer_completed().unwrap();
        if expect_initial_status_to_continue {
            assert!(
                first_poll.is_none(),
                "incomplete initial pointer-jump status must not publish labels"
            );
        }
        let (_, actual) = match first_poll {
            Some(result) => result,
            None => loop {
                if let Some(result) = session.poll_buffer_completed().unwrap() {
                    break result;
                }
                std::thread::yield_now();
            },
        };
        let actual = actual.into_u32s().unwrap();
        let expected = cpu_component_labels(width as usize, height as usize, &mask, true);
        assert_eq!(
            actual.len(),
            expected.len() + 1,
            "{name}: label/status extent"
        );
        assert_eq!(
            actual.last(),
            Some(&0),
            "{name}: runtime convergence status"
        );
        assert_eq!(
            &actual[..expected.len()],
            expected,
            "{name}: CPU flood-fill parity"
        );
    }
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_pointer_jump_default_chunk_matches_cpu_on_long_corridor() {
    use motionforge::algorithms::add_object_components_pointer_jump_until_converged_to_graph;
    use motionforge::prelude::{AlphaMode, ColorMetadata, ColorSpace, FrameDesc, Timestamp};
    use motionforge::{BufferRange, GraphSession};

    let (width, height) = (129_u32, 97_u32);
    let mut mask = vec![0_u8; (width * height) as usize];
    for (row_index, y) in (0..height).step_by(3).enumerate() {
        for x in 0..width {
            mask[(y * width + x) as usize] = 1;
        }
        if y + 3 < height {
            let connector_x = if row_index.is_multiple_of(2) {
                width - 1
            } else {
                0
            };
            for connector_y in y + 1..=y + 3 {
                mask[(connector_y * width + connector_x) as usize] = 1;
            }
        }
    }

    let pixels = mask
        .iter()
        .flat_map(|&value| [value * 255, value * 255, value * 255, 255])
        .collect::<Vec<_>>();
    let Some(bounded) = execute_gpu_components_pointer_jump(
        width,
        height,
        &mask,
        ObjectMarkerConfig::default().component_iteration_budget,
    ) else {
        return;
    };
    assert_eq!(
        bounded.last(),
        Some(&1),
        "the corridor must require runtime continuation beyond the default chunk"
    );
    let desc = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(desc).unwrap();
    graph.add_upload(input, pixels.clone()).unwrap();
    let labels = add_object_components_pointer_jump_until_converged_to_graph(
        &mut graph,
        input,
        ObjectMarkerConfig::default().component_iteration_budget,
    )
    .unwrap();
    let range = BufferRange::new(0, ((width * height + 1) * 4) as u64);
    let mut session = match GraphSession::new_buffer_output(graph, input, labels, range, 1) {
        Ok(session) => session,
        Err(error) if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") => {
            panic!("required GPU cannot execute the default-chunk corridor fixture: {error}");
        }
        Err(error) => {
            eprintln!("skipping default-chunk corridor GPU fixture: {error}");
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
    let (_, actual) = loop {
        if let Some(result) = session.poll_buffer_completed().unwrap() {
            break result;
        }
        std::thread::yield_now();
    };
    let actual = actual.into_u32s().unwrap();
    let expected = cpu_component_labels(width as usize, height as usize, &mask, true);
    assert_eq!(actual.len(), expected.len() + 1, "label/status extent");
    assert_eq!(actual.last(), Some(&0), "the default chunk must converge");
    assert_eq!(&actual[..expected.len()], expected, "CPU flood-fill parity");
}

#[test]
fn object_marker_resident_tiled_known_payload_matrix_matches_complete_plan_descriptors() {
    for (width, height) in [(33_u32, 17_u32), (640, 360), (1920, 1080)] {
        for include_contours in [false, true] {
            let estimate = |solver| {
                let mut graph = RenderGraph::new();
                let input = graph
                    .import_texture(TextureDesc::rgba8_2d(width, height, TextureUsage::SAMPLED))
                    .unwrap();
                graph
                    .attach(ObjectMarkerNode::with_config(
                        input,
                        ObjectMarkerConfig {
                            component_solver: solver,
                            include_contours,
                            ..ObjectMarkerConfig::default()
                        },
                    ))
                    .unwrap();
                graph.finish().unwrap().known_payload_estimate().unwrap()
            };
            let synchronous = estimate(ObjectMarkerComponentSolver::Synchronous);
            let candidate = estimate(ObjectMarkerComponentSolver::ResidentTiled);
            assert!(
                candidate.total_bytes > synchronous.total_bytes,
                "candidate full-plan descriptors must include its resident merge state at {width}x{height}, contours={include_contours}"
            );
            eprintln!(
                "Object Marker payload matrix: {width}x{height}, contours={include_contours}, synchronous={} bytes, tiled_candidate={} bytes",
                synchronous.total_bytes, candidate.total_bytes
            );
        }
    }
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_object_components_preserve_finite_budget_on_one_tile_serpentine() {
    let width = 16;
    let height = 16;
    let mut mask = vec![0; width * height];
    for row in 0..8 {
        let y = row * 2;
        for step in 0..16 {
            let x = if row % 2 == 0 { step } else { 15 - step };
            mask[y * width + x] = 1;
        }
        if row < 7 {
            let connector_x = if row % 2 == 0 { 15 } else { 0 };
            mask[(y + 1) * width + connector_x] = 1;
        }
    }

    let actual = match execute_gpu_components(width as u32, height as u32, &mask, 1) {
        Some(labels) => labels,
        None => return,
    };
    let expected = cpu_component_tile_relaxation(&mask, width, height, 30);
    assert_eq!(
        actual[actual.len() - 1],
        1,
        "one global round must remain unconverged"
    );
    assert_eq!(
        &actual[..mask.len()],
        expected.as_slice(),
        "one global round must preserve all 30 synchronous local relaxations"
    );
    assert_ne!(
        expected[14 * width],
        1,
        "the minimum label must not cross the entire one-tile serpentine in 30 steps"
    );
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_object_components_preserve_cross_tile_finite_budget_recurrence() {
    let (width, height) = (33_usize, 33_usize);
    let mut mask = vec![0_u8; width * height];
    for y in 0..height {
        let row = y / 2;
        if y % 2 == 0 {
            for step in 0..width {
                let x = if row % 2 == 0 { step } else { width - 1 - step };
                mask[y * width + x] = 1;
            }
        } else if row < height / 2 {
            let x = if row % 2 == 0 { width - 1 } else { 0 };
            mask[y * width + x] = 1;
        }
    }
    for y in 0..height {
        for x in 0..width {
            if (x * 17 + y * 31 + x * y * 7) % 13 < 4 {
                mask[y * width + x] = 1;
            }
        }
    }

    for budget in [1_u32, 2, 3, 5] {
        let expected = cpu_component_budget_recurrence(width, height, &mask, budget, 8);
        let actual = match execute_gpu_components(width as u32, height as u32, &mask, budget) {
            Some(labels) => labels,
            None => return,
        };
        assert_eq!(
            actual, expected,
            "tile activity changed labels or status at finite budget {budget}"
        );
    }
}

fn cpu_component_budget_recurrence(
    width: usize,
    height: usize,
    mask: &[u8],
    budget: u32,
    connectivity: u32,
) -> Vec<u32> {
    let mut current = mask
        .iter()
        .enumerate()
        .map(|(index, &value)| if value == 0 { 0 } else { index as u32 + 1 })
        .collect::<Vec<_>>();
    let mut previous = current.clone();

    for _ in 0..budget {
        let mut next = current.clone();
        for tile_y in (0..height).step_by(16) {
            for tile_x in (0..width).step_by(16) {
                let tile_width = (width - tile_x).min(16);
                let tile_height = (height - tile_y).min(16);
                let mut first = vec![0_u32; 256];
                let mut second = vec![0_u32; 256];
                for local_y in 0..tile_height {
                    for local_x in 0..tile_width {
                        let x = tile_x + local_x;
                        let y = tile_y + local_y;
                        let index = y * width + x;
                        let mut label = current[index];
                        if label != 0 {
                            for dy in -1_i32..=1 {
                                for dx in -1_i32..=1 {
                                    if (dx == 0 && dy == 0)
                                        || (connectivity == 4 && dx != 0 && dy != 0)
                                    {
                                        continue;
                                    }
                                    let neighbor_x = local_x as i32 + dx;
                                    let neighbor_y = local_y as i32 + dy;
                                    if (0..16).contains(&neighbor_x)
                                        && (0..16).contains(&neighbor_y)
                                    {
                                        continue;
                                    }
                                    let global_x = x as i32 + dx;
                                    let global_y = y as i32 + dy;
                                    if global_x >= 0
                                        && global_y >= 0
                                        && global_x < width as i32
                                        && global_y < height as i32
                                    {
                                        let neighbor =
                                            current[global_y as usize * width + global_x as usize];
                                        if neighbor != 0 {
                                            label = label.min(neighbor);
                                        }
                                    }
                                }
                            }
                        }
                        first[local_y * 16 + local_x] = label;
                    }
                }

                let mut source_is_first = true;
                for _ in 0..30 {
                    let source = if source_is_first { &first } else { &second };
                    let mut target = source.clone();
                    for local_y in 0..tile_height {
                        for local_x in 0..tile_width {
                            let local_index = local_y * 16 + local_x;
                            let mut label = source[local_index];
                            if label == 0 {
                                continue;
                            }
                            for dy in -1_i32..=1 {
                                for dx in -1_i32..=1 {
                                    if (dx == 0 && dy == 0)
                                        || (connectivity == 4 && dx != 0 && dy != 0)
                                    {
                                        continue;
                                    }
                                    let neighbor_x = local_x as i32 + dx;
                                    let neighbor_y = local_y as i32 + dy;
                                    if (0..16).contains(&neighbor_x)
                                        && (0..16).contains(&neighbor_y)
                                    {
                                        let neighbor =
                                            source[neighbor_y as usize * 16 + neighbor_x as usize];
                                        if neighbor != 0 {
                                            label = label.min(neighbor);
                                        }
                                    }
                                }
                            }
                            target[local_index] = label;
                        }
                    }
                    let changed = target != *source;
                    if source_is_first {
                        second = target;
                    } else {
                        first = target;
                    }
                    source_is_first = !source_is_first;
                    if !changed {
                        break;
                    }
                }
                let result = if source_is_first { &first } else { &second };
                for local_y in 0..tile_height {
                    for local_x in 0..tile_width {
                        let index = (tile_y + local_y) * width + tile_x + local_x;
                        next[index] = result[local_y * 16 + local_x];
                    }
                }
            }
        }
        previous = current;
        current = next;
    }

    let mut result = current;
    result.push(u32::from(previous != result));
    result
}

fn cpu_component_tile_relaxation(
    mask: &[u8],
    width: usize,
    height: usize,
    rounds: usize,
) -> Vec<u32> {
    let mut labels = mask
        .iter()
        .enumerate()
        .map(|(index, &value)| if value == 0 { 0 } else { index as u32 + 1 })
        .collect::<Vec<_>>();
    for _ in 0..rounds {
        let mut next = labels.clone();
        for y in 0..height {
            for x in 0..width {
                let index = y * width + x;
                if labels[index] == 0 {
                    continue;
                }
                let y_start = y.saturating_sub(1);
                let y_end = (y + 1).min(height - 1);
                let x_start = x.saturating_sub(1);
                let x_end = (x + 1).min(width - 1);
                for neighbor_y in y_start..=y_end {
                    for neighbor_x in x_start..=x_end {
                        let neighbor = labels[neighbor_y * width + neighbor_x];
                        if neighbor != 0 {
                            next[index] = next[index].min(neighbor);
                        }
                    }
                }
            }
        }
        if next == labels {
            break;
        }
        labels = next;
    }
    labels
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_object_components_runtime_continuation_matches_flood_fill_across_tiles() {
    let (width, height) = (33_u32, 33_u32);
    let mut serpentine = vec![0_u8; (width * height) as usize];
    for y in (0..height).step_by(2) {
        for x in 0..width {
            serpentine[(y * width + x) as usize] = 1;
        }
        if y + 1 < height {
            let connector_x = if (y / 2) % 2 == 0 { width - 1 } else { 0 };
            serpentine[((y + 1) * width + connector_x) as usize] = 1;
        }
    }
    let expected = cpu_component_labels(width as usize, height as usize, &serpentine, true);
    let actual = execute_gpu_components_until_converged(width, height, &serpentine, 1)
        .expect("MOTIONFORGE_REQUIRE_GPU=1 requires runtime CCL execution");
    assert_eq!(
        actual.last(),
        Some(&0),
        "runtime continuation must report converged labels"
    );
    assert_eq!(
        &actual[..expected.len()],
        expected.as_slice(),
        "runtime CCL labels differ from independent 8-connected flood fill"
    );
}

#[cfg(feature = "wgpu")]
fn execute_gpu_components_until_converged(
    width: u32,
    height: u32,
    mask: &[u8],
    initial_iterations: u32,
) -> Option<Vec<u32>> {
    use motionforge::algorithms::add_object_components_until_converged_to_graph;
    use motionforge::prelude::{AlphaMode, ColorMetadata, ColorSpace, FrameDesc, Timestamp};
    use motionforge::{BufferRange, GraphSession};

    let pixels = mask
        .iter()
        .flat_map(|&value| [value * 255, value * 255, value * 255, 255])
        .collect::<Vec<_>>();
    let desc = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(desc).unwrap();
    graph.add_upload(input, pixels.clone()).unwrap();
    let labels =
        add_object_components_until_converged_to_graph(&mut graph, input, initial_iterations)
            .unwrap();
    let range = BufferRange::new(0, ((width * height + 1) * 4) as u64);
    let mut session = match GraphSession::new_buffer_output(graph, input, labels, range, 1) {
        Ok(session) => session,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("GPU required for runtime CCL continuation: {error}");
            }
            eprintln!("SKIP runtime CCL continuation: {error}");
            return None;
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
    loop {
        if let Some((_, output)) = session.poll_buffer_completed().unwrap() {
            return Some(output.into_u32s().unwrap());
        }
        std::thread::yield_now();
    }
}

#[cfg(feature = "wgpu")]
#[test]
fn gpu_object_components_converge_large_disk_with_default_budget() {
    let (width, height) = (320_u32, 320_u32);
    let center = (width / 2, height / 2);
    let radius = 150_i32;
    let mut mask = vec![0; (width * height) as usize];
    for y in 0..height {
        for x in 0..width {
            let dx = x as i32 - center.0 as i32;
            let dy = y as i32 - center.1 as i32;
            if dx * dx + dy * dy <= radius * radius {
                mask[(y * width + x) as usize] = 1;
            }
        }
    }

    let labels = match execute_gpu_components(width, height, &mask, 256) {
        Some(labels) => labels,
        None => return,
    };
    assert_eq!(
        labels.last().copied(),
        Some(0),
        "the isolated component stage must converge within its 256-round budget"
    );
    let expected = cpu_component_labels(width as usize, height as usize, &mask, true);
    assert_eq!(
        &labels[..expected.len()],
        expected.as_slice(),
        "GPU labels differ from independent 8-connected flood fill"
    );
}

fn execute_gpu_components(
    width: u32,
    height: u32,
    mask: &[u8],
    iterations: u32,
) -> Option<Vec<u32>> {
    use motionforge::algorithms::add_object_components_to_graph;
    use motionforge::prelude::{AlphaMode, ColorMetadata, ColorSpace, FrameDesc, Timestamp};
    use motionforge::{BufferRange, GraphSession};

    let pixels = mask
        .iter()
        .flat_map(|&value| [value * 255, value * 255, value * 255, 255])
        .collect::<Vec<_>>();
    let desc = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(desc).unwrap();
    graph.add_upload(input, pixels.clone()).unwrap();
    let labels = add_object_components_to_graph(&mut graph, input, iterations).unwrap();
    let range = BufferRange::new(0, ((width * height + 1) * 4) as u64);
    let mut session = match GraphSession::new_buffer_output(graph, input, labels, range, 1) {
        Ok(session) => session,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("GPU required: {error}");
            }
            eprintln!("skipping GPU connected-components fixture: {error}");
            return None;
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
    loop {
        if let Some((_, output)) = session.poll_buffer_completed().unwrap() {
            return Some(output.into_u32s().unwrap());
        }
        std::thread::yield_now();
    }
}

#[cfg(feature = "wgpu")]
fn execute_gpu_components_pointer_jump(
    width: u32,
    height: u32,
    mask: &[u8],
    iterations: u32,
) -> Option<Vec<u32>> {
    use motionforge::algorithms::add_object_components_pointer_jump_to_graph;
    use motionforge::prelude::{AlphaMode, ColorMetadata, ColorSpace, FrameDesc, Timestamp};
    use motionforge::{BufferRange, GraphSession};

    let pixels = mask
        .iter()
        .flat_map(|&value| [value * 255, value * 255, value * 255, 255])
        .collect::<Vec<_>>();
    let desc = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(desc).unwrap();
    graph.add_upload(input, pixels.clone()).unwrap();
    let labels =
        add_object_components_pointer_jump_to_graph(&mut graph, input, iterations).unwrap();
    let range = BufferRange::new(0, ((width * height + 1) * 4) as u64);
    let mut session = match GraphSession::new_buffer_output(graph, input, labels, range, 1) {
        Ok(session) => session,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("GPU required: {error}");
            }
            eprintln!("skipping GPU pointer-jump connected-components fixture: {error}");
            return None;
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
    loop {
        if let Some((_, output)) = session.poll_buffer_completed().unwrap() {
            return Some(output.into_u32s().unwrap());
        }
        std::thread::yield_now();
    }
}

fn cpu_component_pointer_jump_reference(
    width: usize,
    height: usize,
    mask: &[u8],
    iterations: u32,
) -> Vec<u32> {
    let mut current = mask
        .iter()
        .enumerate()
        .map(|(index, &value)| if value == 0 { 0 } else { index as u32 + 1 })
        .collect::<Vec<_>>();
    let mut changed = false;
    for _ in 0..iterations {
        let mut next = current.clone();
        changed = false;
        for y in 0..height {
            for x in 0..width {
                let index = y * width + x;
                if current[index] == 0 {
                    continue;
                }
                let mut best = current[index].min(current[current[index] as usize - 1]);
                for dy in -1_i32..=1 {
                    for dx in -1_i32..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nx = x as i32 + dx;
                        let ny = y as i32 + dy;
                        if nx < 0 || ny < 0 || nx >= width as i32 || ny >= height as i32 {
                            continue;
                        }
                        let neighbor = current[ny as usize * width + nx as usize];
                        if neighbor != 0 {
                            best = best.min(neighbor).min(current[neighbor as usize - 1]);
                        }
                    }
                }
                next[index] = best;
                changed |= best != current[index];
            }
        }
        current = next;
        if !changed {
            break;
        }
    }
    current.push(u32::from(changed));
    current
}

#[test]
fn cpu_pointer_jump_reference_converges_for_every_four_by_four_mask() {
    let (width, height) = (4, 4);
    for bits in 0_u32..(1 << (width * height)) {
        let mask = (0..width * height)
            .map(|index| u8::from(bits & (1 << index) != 0))
            .collect::<Vec<_>>();
        let actual = cpu_component_pointer_jump_reference(width, height, &mask, 16);
        let expected = cpu_component_labels(width, height, &mask, true);
        assert_eq!(
            actual.last(),
            Some(&0),
            "4x4 mask {bits:#06x} did not converge"
        );
        assert_eq!(
            &actual[..expected.len()],
            expected.as_slice(),
            "4x4 mask {bits:#06x} differs from flood-fill labels"
        );
    }
}

#[cfg(feature = "wgpu")]
fn execute_gpu_watershed_case(
    foreground_mask: &[bool],
    marker_labels: &[u32],
    component_labels: &[u32],
    iterations: u32,
) -> Option<Vec<u32>> {
    use motionforge::algorithms::add_object_watershed_to_graph;
    use motionforge::prelude::{AlphaMode, ColorMetadata, ColorSpace, FrameDesc, Timestamp};
    use motionforge::{BufferDesc, BufferRange, BufferUsage, GraphSession};

    let (width, height) = (5_u32, 1_u32);
    assert_eq!(foreground_mask.len(), 5);
    assert_eq!(marker_labels.len(), 6);
    assert_eq!(component_labels.len(), 6);
    let image_pixels = foreground_mask
        .iter()
        .flat_map(|foreground| {
            let value = if *foreground { 255 } else { 0 };
            [value, value, value, 255]
        })
        .collect::<Vec<_>>();
    let desc = TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let foreground = graph.import_texture(desc).unwrap();
    graph.add_upload(foreground, image_pixels.clone()).unwrap();
    let buffer_desc = BufferDesc::new(
        (marker_labels.len() * 4) as u64,
        BufferUsage::STORAGE | BufferUsage::COPY_DST,
    );
    let markers = graph.create_buffer(buffer_desc).unwrap();
    let components = graph.create_buffer(buffer_desc).unwrap();
    graph
        .add_buffer_upload(
            markers,
            marker_labels
                .iter()
                .flat_map(|label| label.to_ne_bytes())
                .collect(),
        )
        .unwrap();
    graph
        .add_buffer_upload(
            components,
            component_labels
                .iter()
                .flat_map(|label| label.to_ne_bytes())
                .collect(),
        )
        .unwrap();
    let output =
        add_object_watershed_to_graph(&mut graph, foreground, markers, components, iterations)
            .unwrap();
    let mut session = match GraphSession::new_buffer_output(
        graph,
        foreground,
        output,
        BufferRange::new(0, 24),
        1,
    ) {
        Ok(session) => session,
        Err(error) => {
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("GPU required for watershed status precedence: {error}");
            }
            eprintln!("skipping GPU watershed status precedence fixture: {error}");
            return None;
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
    session.submit_buffer(frame, image_pixels).unwrap();
    loop {
        if let Some((_, output)) = session.poll_buffer_completed().unwrap() {
            return Some(output.into_u32s().unwrap());
        }
        std::thread::yield_now();
    }
}

fn cpu_component_labels(
    width: usize,
    height: usize,
    mask: &[u8],
    eight_connected: bool,
) -> Vec<u32> {
    use std::collections::VecDeque;

    assert_eq!(mask.len(), width * height);
    let mut labels = vec![0; mask.len()];
    for seed in 0..mask.len() {
        if mask[seed] == 0 || labels[seed] != 0 {
            continue;
        }
        let label = seed as u32 + 1;
        labels[seed] = label;
        let mut queue = VecDeque::from([seed]);
        while let Some(index) = queue.pop_front() {
            let x = (index % width) as isize;
            let y = (index / width) as isize;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    if (dx == 0 && dy == 0) || (!eight_connected && dx != 0 && dy != 0) {
                        continue;
                    }
                    let nx = x + dx;
                    let ny = y + dy;
                    if nx < 0 || ny < 0 || nx >= width as isize || ny >= height as isize {
                        continue;
                    }
                    let neighbor = ny as usize * width + nx as usize;
                    if mask[neighbor] != 0 && labels[neighbor] == 0 {
                        labels[neighbor] = label;
                        queue.push_back(neighbor);
                    }
                }
            }
        }
    }
    labels
}
