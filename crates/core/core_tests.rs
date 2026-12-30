use std::num::NonZeroU32;

use super::*;

#[test]
fn matching_texture_layout_keeps_all_shape_constraints_but_allows_distinct_roles() {
    let input = TextureDesc::rgba8_2d(17, 9, TextureUsage::SAMPLED | TextureUsage::COPY_DST);
    let output = TextureDesc::rgba8_2d(17, 9, TextureUsage::STORAGE | TextureUsage::COPY_SRC);
    assert!(input.has_same_layout(output));
    for different in [
        TextureDesc::rgba8_2d(17, 8, output.usage),
        TextureDesc::rgba8_3d(17, 9, 1, output.usage),
        TextureDesc::rgba32_float_2d(17, 9, output.usage),
        TextureDesc {
            mip_levels: 2,
            ..output
        },
        TextureDesc {
            array_layers: 2,
            ..output
        },
    ] {
        assert!(!input.has_same_layout(different), "{different:?}");
    }
}

#[test]
fn validates_2d_frame_descriptor() {
    let descriptor = FrameDesc {
        image: TextureDesc::rgba8_2d(1920, 1080, TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(0.0),
        index: 0,
    };

    assert_eq!(descriptor.validate(), Ok(()));
}

#[test]
fn scalar_float_pixel_formats_report_packed_size_and_stable_cache_codes() {
    for (format, bytes_per_texel, cache_code) in
        [(PixelFormat::R16Float, 2, 5), (PixelFormat::R32Float, 4, 6)]
    {
        assert_eq!(format.bytes_per_texel(), bytes_per_texel);
        assert_eq!(format.bytes_per_pixel(), bytes_per_texel);
        assert_eq!(format.cache_code(), cache_code);
        assert_eq!(PixelFormat::from_cache_code(cache_code), Some(format));

        let descriptor = TextureDesc {
            dimension: ResourceDimension::D2,
            extent: Extent::new_2d(17, 9),
            format,
            usage: TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
            mip_levels: 1,
            array_layers: 1,
        };
        assert_eq!(descriptor.byte_size(), Some(17 * 9 * bytes_per_texel));
    }
}

#[test]
fn owned_frame_preserves_temporal_metadata() {
    let image = ImageBuffer::rgba8(
        2,
        2,
        vec![0; 16],
        ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Straight,
        },
    )
    .unwrap();
    let frame = Frame::new(image, 7, Timestamp(1.25)).unwrap();
    assert_eq!(frame.descriptor().index, 7);
    assert_eq!(frame.descriptor().timestamp, Timestamp(1.25));
}

#[test]
fn raw_image_constructor_supports_non_rgba8_formats() {
    let image = ImageBuffer::from_raw(
        2,
        1,
        PixelFormat::Rgba16,
        vec![0; 16],
        ColorMetadata {
            color_space: ColorSpace::Linear,
            alpha_mode: AlphaMode::Opaque,
        },
    )
    .unwrap();
    assert_eq!(image.pixel_format, PixelFormat::Rgba16);
}

#[test]
fn buffer_descriptor_preserves_storage_usage_and_stride() {
    let descriptor = BufferDesc::storage(256);
    assert_eq!(descriptor.size, 256);
    assert!(descriptor.usage.contains(BufferUsage::STORAGE));
    assert_eq!(descriptor.stride, None);

    let strided = BufferDesc::storage(256).with_stride(16).unwrap();
    assert_eq!(strided.stride.map(NonZeroU32::get), Some(16));
}

#[test]
fn buffer_range_validates_against_descriptor_size() {
    let descriptor = BufferDesc::storage(256);
    assert_eq!(BufferRange::new(32, 64).validate(descriptor), Ok(()));
    assert_eq!(
        BufferRange::new(240, 32).validate(descriptor),
        Err(BufferRangeError::OutOfBounds {
            offset: 240,
            size: 32,
            buffer_size: 256,
        })
    );
}

#[test]
fn accepts_3d_extent_but_rejects_it_as_a_video_frame() {
    let texture = TextureDesc {
        dimension: ResourceDimension::D3,
        extent: Extent::new_3d(16, 16, 8),
        format: PixelFormat::Rgba16Float,
        usage: TextureUsage::STORAGE,
        mip_levels: 1,
        array_layers: 1,
    };

    assert_eq!(texture.validate(), Ok(()));
    assert_eq!(
        (FrameDesc {
            image: texture,
            color: ColorMetadata {
                color_space: ColorSpace::Linear,
                alpha_mode: AlphaMode::Opaque,
            },
            timestamp: Timestamp(0.0),
            index: 0,
        })
        .validate(),
        Err(DescriptorError::FrameMustBeTwoDimensional)
    );
}

#[test]
fn cancellation_is_shared_and_progress_is_bounded() {
    let token = CancellationToken::new();
    let clone = token.clone();
    assert!(!clone.is_cancelled());
    token.cancel();
    assert!(clone.is_cancelled());

    let progress = Progress {
        processed_frames: 3,
        total_frames: Some(2),
    };
    assert_eq!(progress.fraction(), Some(1.0));
}

#[test]
fn frame_history_is_bounded_and_reset_changes_generation() {
    assert!(matches!(
        FrameHistory::<u8>::new(0),
        Err(HistoryError::ZeroCapacity)
    ));

    let mut history = FrameHistory::new(2).unwrap();
    assert_eq!(history.push(1), None);
    assert_eq!(history.push(2), None);
    assert_eq!(history.push(3), Some(1));
    assert_eq!(history.iter().copied().collect::<Vec<_>>(), vec![2, 3]);
    assert_eq!(history.newest(), Some(&3));

    let generation = history.generation();
    history.reset();
    assert!(history.is_empty());
    assert_ne!(history.generation(), generation);
}

#[test]
fn semantic_image_descriptors_preserve_channel_roles() {
    let color = ImageDesc::rgba8_color(1920, 1080).unwrap();
    assert_eq!(color.kind, ImageKind::Color);
    assert_eq!(color.channels.len(), 4);
    assert_eq!(color.extent(), Extent::new_2d(1920, 1080));

    let flow = ImageDesc::flow_rgba16_float(640, 480).unwrap();
    assert_eq!(flow.kind, ImageKind::Flow);
    assert_eq!(
        flow.channels,
        vec![ChannelRole::MotionX, ChannelRole::MotionY]
    );
}

#[test]
fn motion_and_confidence_contracts_are_explicit_and_validate_extent() {
    let field = MotionFieldDesc::new(
        Extent::new_2d(1920, 1080),
        MotionVectorConvention::CurrentToReference,
        MotionVectorUnits::PixelsPerFrame,
    )
    .unwrap();
    assert_eq!(field.extent, Extent::new_2d(1920, 1080));
    assert_eq!(field.convention, MotionVectorConvention::CurrentToReference);
    assert_eq!(field.units, MotionVectorUnits::PixelsPerFrame);

    assert!(
        ConfidenceFieldDesc::normalized(Extent::new_2d(1920, 1080))
            .unwrap()
            .normalized
    );
    assert_eq!(
        ImageDesc::confidence_rgba16_float(1920, 1080).unwrap().kind,
        ImageKind::Confidence
    );
    assert_eq!(
        MotionFieldDesc::new(
            Extent::new_2d(0, 1080),
            MotionVectorConvention::ReferenceToCurrent,
            MotionVectorUnits::Normalized,
        ),
        Err(DescriptorError::ZeroExtent)
    );
    assert_eq!(
        ConfidenceFieldDesc::validity(Extent::new_2d(1920, 0)),
        Err(DescriptorError::ZeroExtent)
    );
}

#[test]
fn roi_clipping_and_tile_halo_are_deterministic() {
    let roi = Roi::new(8, 6, 20, 12).unwrap();
    assert_eq!(
        roi.clipped_to(Extent::new_2d(16, 10)),
        Some(Roi {
            x: 8,
            y: 6,
            width: 8,
            height: 4,
        })
    );
    assert_eq!(
        Roi::new(20, 20, 2, 2)
            .unwrap()
            .clipped_to(Extent::new_2d(16, 16)),
        None
    );

    let tiles = TileShape::new(128, 64, 8).unwrap();
    assert_eq!(tiles.expanded_extent().unwrap(), Extent::new_2d(144, 80));
    assert!(matches!(
        TileShape::new(8, 8, 9),
        Err(TileError::HaloTooLarge { .. })
    ));
}

#[test]
fn tile_grid_rejects_zero_tile_dimensions() {
    let extent = Extent::new_2d(9, 7);
    for (width, height) in [(0, 3), (4, 0), (0, 0)] {
        assert_eq!(TileShape::new(width, height, 1), Err(TileError::Empty));
        let shape = TileShape {
            width,
            height,
            halo: 1,
        };
        assert_eq!(
            TileGrid::new(extent, shape),
            Err(TileGridError::InvalidExtent)
        );
    }
}

#[test]
fn tile_grid_with_zero_tile_dimensions_has_empty_traversal() {
    let extent = Extent::new_2d(9, 7);
    for (width, height, columns, rows) in [(0, 3, 0, 3), (4, 0, 3, 0), (0, 0, 0, 0)] {
        let shape = TileShape {
            width,
            height,
            halo: 1,
        };
        let grid = TileGrid { extent, shape };
        assert_eq!(grid.columns(), columns, "{shape:?}");
        assert_eq!(grid.rows(), rows, "{shape:?}");
        assert_eq!(grid.len(), Some(0));
        assert!(grid.is_empty());
        assert_eq!(grid.tiles().next(), None);
    }
}

#[test]
fn tile_grid_rejects_window_lookups_after_tile_dimension_mutation() {
    let extent = Extent::new_2d(9, 7);
    let valid = TileGrid::new(extent, TileShape::new(4, 3, 1).unwrap()).unwrap();
    let roi = Roi::new(8, 6, 2, 2).unwrap();
    for (width, height) in [(0, 3), (4, 0)] {
        let mut grid = valid;
        grid.shape.width = width;
        grid.shape.height = height;
        assert_eq!(
            grid.window(TileCoord { x: 0, y: 0 }),
            Err(TileGridError::InvalidExtent)
        );
        assert_eq!(grid.windows_for_roi(roi), Err(TileGridError::InvalidExtent));
    }
}

#[test]
fn tile_grid_iterates_row_major_and_reports_edge_padding() {
    let shape = TileShape::new(4, 3, 1).unwrap();
    let grid = TileGrid::new(Extent::new_2d(9, 7), shape).unwrap();
    assert_eq!(grid.columns(), 3);
    assert_eq!(grid.rows(), 3);
    assert_eq!(grid.len(), Some(9));
    assert_eq!(
        grid.tiles().collect::<Vec<_>>(),
        vec![
            TileCoord { x: 0, y: 0 },
            TileCoord { x: 1, y: 0 },
            TileCoord { x: 2, y: 0 },
            TileCoord { x: 0, y: 1 },
            TileCoord { x: 1, y: 1 },
            TileCoord { x: 2, y: 1 },
            TileCoord { x: 0, y: 2 },
            TileCoord { x: 1, y: 2 },
            TileCoord { x: 2, y: 2 },
        ]
    );

    let window = grid.window(TileCoord { x: 2, y: 2 }).unwrap();
    assert_eq!(
        window.core,
        Roi {
            x: 8,
            y: 6,
            width: 1,
            height: 1
        }
    );
    assert_eq!(
        window.source,
        Roi {
            x: 7,
            y: 5,
            width: 2,
            height: 2
        }
    );
    assert_eq!(window.padding, [0, 0, 1, 1]);
    assert!(matches!(
        grid.window(TileCoord { x: 3, y: 0 }),
        Err(TileGridError::OutOfBounds { .. })
    ));
}

#[test]
fn tile_grid_selects_only_roi_intersecting_cores() {
    let grid = TileGrid::new(Extent::new_2d(9, 7), TileShape::new(4, 3, 1).unwrap()).unwrap();
    let windows = grid.windows_for_roi(Roi::new(5, 4, 1, 1).unwrap()).unwrap();
    assert_eq!(windows.len(), 1);
    assert_eq!(windows[0].coord, TileCoord { x: 1, y: 1 });
    assert_eq!(
        windows[0].source,
        Roi {
            x: 3,
            y: 2,
            width: 6,
            height: 5
        }
    );
}

#[test]
fn memory_budget_rejects_overcommit() {
    let budget = MemoryBudget::new(1024);
    assert_eq!(budget.check(1024), Ok(()));
    assert_eq!(
        budget.check(1025),
        Err(AllocationError::BudgetExceeded {
            requested: 1025,
            budget: 1024,
        })
    );

    let texture = TextureDesc::rgba8_2d(16, 16, TextureUsage::SAMPLED);
    assert_eq!(texture.byte_size(), Some(1024));
    assert_eq!(texture.validate_with_budget(budget), Ok(()));
    assert!(matches!(
        TextureDesc::rgba8_2d(17, 16, TextureUsage::SAMPLED).validate_with_budget(budget),
        Err(DescriptorError::Budget(
            AllocationError::BudgetExceeded { .. }
        ))
    ));
}

#[test]
fn byte_size_includes_mips_and_array_layers() {
    let texture = TextureDesc {
        dimension: ResourceDimension::D2,
        extent: Extent::new_2d(4, 4),
        format: PixelFormat::Rgba8,
        usage: TextureUsage::SAMPLED,
        mip_levels: 3,
        array_layers: 2,
    };
    assert_eq!(texture.byte_size(), Some((16 + 4 + 1) * 4 * 2));
}

#[test]
fn frame_descriptor_rejects_non_finite_timestamps() {
    let image = TextureDesc::rgba8_2d(2, 2, TextureUsage::SAMPLED);
    for timestamp in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let frame = FrameDesc {
            image,
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Opaque,
            },
            timestamp: Timestamp(timestamp),
            index: 0,
        };
        assert_eq!(frame.validate(), Err(DescriptorError::InvalidTimestamp));
    }
}

#[test]
fn temporal_requirements_combine_sequential_effects() {
    let first = TemporalRequirements::new(3, 1, 2, DiscontinuityPolicy::HoldLast);
    let second = TemporalRequirements::new(1, 4, 5, DiscontinuityPolicy::ResetHistory);
    assert_eq!(
        first.combine(second),
        TemporalRequirements::new(3, 4, 7, DiscontinuityPolicy::ResetHistory)
    );
}

fn temporal_descriptor(index: u64, timestamp: f64) -> FrameDesc {
    FrameDesc {
        image: TextureDesc::rgba8_2d(2, 2, TextureUsage::SAMPLED),
        color: ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Opaque,
        },
        timestamp: Timestamp(timestamp),
        index,
    }
}

#[test]
fn frame_timeline_detects_index_and_timestamp_discontinuities() {
    let mut timeline = FrameTimeline::new(Some(1.0 / 24.0), 0.0001).unwrap();
    assert_eq!(
        timeline.observe(temporal_descriptor(0, 0.0)),
        FrameContinuity::Start
    );
    assert_eq!(
        timeline.observe(temporal_descriptor(1, 1.0 / 24.0)),
        FrameContinuity::Continuous
    );
    assert!(matches!(
        timeline.observe(temporal_descriptor(3, 0.2)),
        FrameContinuity::Discontinuity {
            previous_index: 1,
            current_index: 3,
            ..
        }
    ));
    timeline.reset();
    assert_eq!(timeline.generation(), 1);
    assert_eq!(
        timeline.observe(temporal_descriptor(10, 2.0)),
        FrameContinuity::Start
    );
}

#[test]
fn frame_timeline_rejects_invalid_configuration() {
    assert_eq!(
        FrameTimeline::new(Some(0.0), 0.0),
        Err(TimelineError::InvalidConfiguration)
    );
    assert_eq!(
        FrameTimeline::new(None, -1.0),
        Err(TimelineError::InvalidConfiguration)
    );
}

#[test]
fn temporal_scheduler_applies_discontinuity_policy_and_generation() {
    let requirements = TemporalRequirements::new(1, 0, 0, DiscontinuityPolicy::ResetHistory);
    let mut scheduler = TemporalScheduler::new(Some(1.0), 0.001, requirements).unwrap();

    assert_eq!(
        scheduler.observe(temporal_descriptor(0, 0.0)),
        Ok(TemporalFrameAction::Start)
    );
    assert_eq!(
        scheduler.observe(temporal_descriptor(1, 1.0)),
        Ok(TemporalFrameAction::Continue)
    );
    assert_eq!(
        scheduler.observe(temporal_descriptor(3, 3.0)),
        Ok(TemporalFrameAction::ResetHistory)
    );
    assert_eq!(scheduler.generation(), 1);

    let reject = TemporalRequirements::new(1, 0, 0, DiscontinuityPolicy::Reject);
    let mut rejecting = TemporalScheduler::new(Some(1.0), 0.001, reject).unwrap();
    rejecting.observe(temporal_descriptor(0, 0.0)).unwrap();
    assert!(matches!(
        rejecting.observe(temporal_descriptor(2, 2.0)),
        Err(TemporalScheduleError {
            discontinuity: FrameContinuity::Discontinuity { .. }
        })
    ));
    assert_eq!(
        rejecting.observe(temporal_descriptor(1, 1.0)),
        Ok(TemporalFrameAction::Continue),
        "retry must compare with the last accepted frame"
    );
    assert_eq!(rejecting.generation(), 0);
}

#[test]
fn fixed_rate_timeline_requires_a_representable_successor() {
    check_timeline_at_maximum_index(Some(1.0), 1.0, 2.0, 3.0);
}

#[test]
fn variable_rate_timeline_requires_a_representable_successor() {
    check_timeline_at_maximum_index(None, 0.5, 2.0, 4.0);
}

fn check_timeline_at_maximum_index(duration: Option<f64>, second: f64, third: f64, fourth: f64) {
    let mut timeline = FrameTimeline::new(duration, 0.0).unwrap();
    assert_eq!(
        timeline.observe(temporal_descriptor(u64::MAX - 1, 0.0)),
        FrameContinuity::Start
    );
    assert_eq!(
        timeline.observe(temporal_descriptor(u64::MAX, second)),
        FrameContinuity::Continuous
    );
    assert_eq!(
        timeline.observe(temporal_descriptor(u64::MAX, third)),
        FrameContinuity::Discontinuity {
            previous_index: u64::MAX,
            current_index: u64::MAX,
            previous_timestamp: second,
            current_timestamp: third,
        },
        "frame duration {duration:?}"
    );
    assert_eq!(
        timeline.observe(temporal_descriptor(0, fourth)),
        FrameContinuity::Discontinuity {
            previous_index: u64::MAX,
            current_index: 0,
            previous_timestamp: third,
            current_timestamp: fourth,
        }
    );
    assert_eq!(timeline.generation(), 0);
    timeline.reset();
    assert_eq!(timeline.generation(), 1);
    assert_eq!(
        timeline.observe(temporal_descriptor(u64::MAX, 0.0)),
        FrameContinuity::Start
    );
}

fn scheduler_at_maximum_index(
    duration: Option<f64>,
    policy: DiscontinuityPolicy,
) -> TemporalScheduler {
    let requirements = TemporalRequirements::new(1, 0, 0, policy);
    let mut scheduler = TemporalScheduler::new(duration, 0.0, requirements).unwrap();
    assert_eq!(
        scheduler.observe(temporal_descriptor(u64::MAX - 1, 0.0)),
        Ok(TemporalFrameAction::Start)
    );
    assert_eq!(
        scheduler.observe(temporal_descriptor(u64::MAX, 1.0)),
        Ok(TemporalFrameAction::Continue)
    );
    scheduler
}

#[test]
fn temporal_scheduler_resets_history_at_repeated_maximum_index() {
    for duration in [Some(1.0), None] {
        let mut scheduler = scheduler_at_maximum_index(duration, DiscontinuityPolicy::ResetHistory);
        assert_eq!(
            scheduler.observe(temporal_descriptor(u64::MAX, 2.0)),
            Ok(TemporalFrameAction::ResetHistory)
        );
        assert_eq!(scheduler.generation(), 1);
    }
}

#[test]
fn temporal_scheduler_holds_history_at_repeated_maximum_index() {
    for duration in [Some(1.0), None] {
        let mut scheduler = scheduler_at_maximum_index(duration, DiscontinuityPolicy::HoldLast);
        assert_eq!(
            scheduler.observe(temporal_descriptor(u64::MAX, 2.0)),
            Ok(TemporalFrameAction::HoldHistory)
        );
        assert_eq!(scheduler.generation(), 0);
    }
}

#[test]
fn temporal_scheduler_rejects_repeated_maximum_index_without_advancing() {
    for duration in [Some(1.0), None] {
        let mut scheduler = scheduler_at_maximum_index(duration, DiscontinuityPolicy::Reject);
        for seconds in [2.0, 3.0] {
            assert_eq!(
                scheduler.observe(temporal_descriptor(u64::MAX, seconds)),
                Err(TemporalScheduleError {
                    discontinuity: FrameContinuity::Discontinuity {
                        previous_index: u64::MAX,
                        current_index: u64::MAX,
                        previous_timestamp: 1.0,
                        current_timestamp: seconds,
                    },
                })
            );
            assert_eq!(scheduler.generation(), 0);
        }
        scheduler.reset();
        assert_eq!(scheduler.generation(), 1);
        assert_eq!(
            scheduler.observe(temporal_descriptor(u64::MAX, 2.0)),
            Ok(TemporalFrameAction::Start)
        );
    }
}
