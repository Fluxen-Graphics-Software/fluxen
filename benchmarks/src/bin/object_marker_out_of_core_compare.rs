use std::{
    error::Error,
    fs::{self, File},
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use motionforge::{
    AlphaMode, BufferDesc, BufferRange, BufferUsage, CancellationToken, ColorMetadata, ColorSpace,
    FrameDesc, GraphOutput, GraphOutputValue, GraphSession, Timestamp,
    algorithms::{
        ContourEdgeStitcher, ContourStitchBudget, GpuContourRing, ObjectContourLabelPages,
        ObjectMarkerOutOfCorePageOrder, StitchedContourRing, add_object_contour_edge_page_to_graph,
        add_object_label_contour_edges_sparse_slots_to_graph,
    },
    graph::{
        GraphOutputs, ObjectMarkerConfig, ObjectMarkerNode, ObjectMarkerOutOfCoreEvent,
        ObjectMarkerOutOfCoreOptions, ObjectMarkerOutOfCorePageSource,
        ObjectMarkerOutOfCoreResultSink, ObjectMarkerWatershedPageShape, OutputBinding,
        OutputResource, RenderGraph,
    },
    prelude::{Extent, TextureDesc, TextureUsage},
};

const PAGE_WIDTH: u32 = 128;
const PAGE_HEIGHT: u32 = 128;
const RSS_SAMPLE_INTERVAL: Duration = Duration::from_millis(2);
#[cfg(feature = "resident-candidate-bench")]
type ResourceObservation = (u64, u64, u64, u64, u64, u64, u64, u64);

fn main() -> Result<(), Box<dyn Error>> {
    if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") {
        return Err("set MOTIONFORGE_REQUIRE_GPU=1 to run this GPU benchmark".into());
    }

    let width = env_u32("MOTIONFORGE_OBJECT_MARKER_OOC_WIDTH", 640)?;
    let height = env_u32("MOTIONFORGE_OBJECT_MARKER_OOC_HEIGHT", 360)?;
    let warmups = env_usize("MOTIONFORGE_OBJECT_MARKER_OOC_WARMUPS", 5)?;
    let samples = env_usize("MOTIONFORGE_OBJECT_MARKER_OOC_SAMPLES", 31)?;
    let include_contours = env_bool("MOTIONFORGE_OBJECT_MARKER_OOC_CONTOURS", true)?;
    let gpu_resident_hybrid = env_bool("MOTIONFORGE_OBJECT_MARKER_OOC_GPU_HYBRID", false)?;
    let gpu_hybrid_paged_contours = env_bool(
        "MOTIONFORGE_OBJECT_MARKER_OOC_GPU_HYBRID_PAGED_CONTOURS",
        false,
    )?;
    if gpu_hybrid_paged_contours && !gpu_resident_hybrid {
        return Err("paged GPU hybrid contours require GPU hybrid mode".into());
    }
    let scratch_io_counting = env_bool("MOTIONFORGE_OBJECT_MARKER_OOC_SCRATCH_IO_COUNTS", false)?;
    let trace_stages = env_bool("MOTIONFORGE_OBJECT_MARKER_OOC_TRACE_STAGES", false)?;
    let compare_page_sizes = env_bool("MOTIONFORGE_OBJECT_MARKER_OOC_PAGE_SIZE_AB", false)?;
    let compare_source_page_sizes =
        env_bool("MOTIONFORGE_OBJECT_MARKER_OOC_SOURCE_PAGE_SIZE_AB", false)?;
    let source_candidate_width = env_u32(
        "MOTIONFORGE_OBJECT_MARKER_OOC_SOURCE_PAGE_CANDIDATE_WIDTH",
        2048,
    )?;
    let source_candidate_height = env_u32(
        "MOTIONFORGE_OBJECT_MARKER_OOC_SOURCE_PAGE_CANDIDATE_HEIGHT",
        2048,
    )?;
    let compare_frontier = env_bool("MOTIONFORGE_OBJECT_MARKER_OOC_FRONTIER_AB", false)?;
    let compare_resident = env_bool("MOTIONFORGE_OBJECT_MARKER_OOC_RESIDENT_JACOBI_AB", false)?;
    let compare_full_frame_hybrid =
        env_bool("MOTIONFORGE_OBJECT_MARKER_OOC_FULL_FRAME_HYBRID_AB", false)?;
    #[cfg(feature = "full-frame-hybrid-candidate-bench")]
    let compare_full_frame_auto_route = env_bool(
        "MOTIONFORGE_OBJECT_MARKER_OOC_FULL_FRAME_AUTO_ROUTE_AB",
        false,
    )?;
    #[cfg(feature = "full-frame-hybrid-candidate-bench")]
    let full_frame_resource_variant = parse_full_frame_resource_variant(
        std::env::var("MOTIONFORGE_OBJECT_MARKER_OOC_FULL_FRAME_RESOURCE_VARIANT").ok(),
    )?;
    let compare_resident_temporal =
        env_bool("MOTIONFORGE_OBJECT_MARKER_OOC_RESIDENT_TEMPORAL_AB", false)?;
    let compare_resident_group_ab =
        env_bool("MOTIONFORGE_OBJECT_MARKER_OOC_RESIDENT_GROUP_AB", false)?;
    let compare_resident_groups =
        env_bool("MOTIONFORGE_OBJECT_MARKER_OOC_RESIDENT_GROUP_SWEEP", false)?;
    let resident_repeat_group_chunks = env_u32(
        "MOTIONFORGE_OBJECT_MARKER_OOC_RESIDENT_REPEAT_GROUP_CHUNKS",
        4,
    )?;
    if ![1, 2, 4].contains(&resident_repeat_group_chunks) {
        return Err("resident repeat grouping must be one of 1, 2, or 4 chunks".into());
    }
    let resource_sample = env_bool("MOTIONFORGE_OBJECT_MARKER_OOC_RESOURCE_SAMPLE", false)?;
    let resource_source_page_width =
        env_optional_u32("MOTIONFORGE_OBJECT_MARKER_OOC_RESOURCE_SOURCE_PAGE_WIDTH")?;
    let resource_source_page_height =
        env_optional_u32("MOTIONFORGE_OBJECT_MARKER_OOC_RESOURCE_SOURCE_PAGE_HEIGHT")?;
    let resource_source_page_shape = configured_resource_source_page_shape(
        resource_sample,
        resource_source_page_width,
        resource_source_page_height,
    )?;
    let ordinary_source_page_width =
        env_optional_u32("MOTIONFORGE_OBJECT_MARKER_OOC_SOURCE_PAGE_WIDTH")?;
    let ordinary_source_page_height =
        env_optional_u32("MOTIONFORGE_OBJECT_MARKER_OOC_SOURCE_PAGE_HEIGHT")?;
    let ordinary_source_page_shape = configured_ordinary_source_page_shape(
        ordinary_source_page_width,
        ordinary_source_page_height,
    )?;
    let ordinary_ooc_source_page_shape =
        resolve_ordinary_source_page_shape(ordinary_source_page_shape);
    if resource_sample
        && compare_resident
        && (resource_source_page_width.is_some() || resource_source_page_height.is_some())
    {
        return Err("resource source-page overrides are unsupported in resident A/B mode".into());
    }
    #[cfg(not(feature = "full-frame-hybrid-candidate-bench"))]
    if compare_full_frame_hybrid {
        return Err(
            "full-frame hybrid A/B requires --features full-frame-hybrid-candidate-bench".into(),
        );
    }
    if resource_sample && ordinary_source_page_shape.is_some() {
        return Err("ordinary source-page overrides are unsupported in resource sampling".into());
    }
    if resource_sample
        && (compare_page_sizes
            || compare_source_page_sizes
            || compare_frontier
            || compare_resident_groups
            || compare_resident_temporal
            || compare_resident_group_ab
            || warmups != 0
            || samples != 1)
    {
        return Err(
            "resource sampling requires ordinary mode, zero warmups, and one sample".into(),
        );
    }
    if resource_sample && !scratch_io_counting {
        return Err("resource sampling requires scratch-I/O counters".into());
    }
    #[cfg(feature = "full-frame-hybrid-candidate-bench")]
    if full_frame_resource_variant.is_some()
        && (!resource_sample || !compare_full_frame_auto_route || !compare_full_frame_hybrid)
    {
        return Err(
            "full-frame resource variant requires resource sampling and auto-route A/B mode".into(),
        );
    }
    let watershed_page_shape = configured_watershed_page_shape(
        env_u32("MOTIONFORGE_OBJECT_MARKER_WATERSHED_PAGE_WIDTH", 0)?,
        env_u32("MOTIONFORGE_OBJECT_MARKER_WATERSHED_PAGE_HEIGHT", 0)?,
    )?;
    if (compare_page_sizes
        || compare_source_page_sizes
        || compare_frontier
        || compare_resident
        || compare_resident_groups
        || compare_resident_temporal
        || compare_resident_group_ab
        || compare_full_frame_hybrid)
        && watershed_page_shape.is_some()
    {
        return Err("A/B mode selects its watershed page shape itself".into());
    }
    if [
        compare_page_sizes,
        compare_source_page_sizes,
        compare_frontier,
        compare_resident,
        compare_resident_groups,
        compare_resident_temporal,
        compare_resident_group_ab,
        compare_full_frame_hybrid,
    ]
    .into_iter()
    .filter(|enabled| *enabled)
    .count()
        > 1
    {
        return Err("OOC A/B modes cannot run together".into());
    }
    if gpu_resident_hybrid
        && (compare_page_sizes
            || compare_source_page_sizes
            || compare_frontier
            || compare_resident
            || compare_resident_groups
            || compare_resident_temporal
            || compare_resident_group_ab
            || compare_full_frame_hybrid)
    {
        return Err("GPU hybrid comparison cannot run with another OOC A/B mode".into());
    }
    if ordinary_source_page_shape.is_some()
        && (compare_page_sizes
            || compare_source_page_sizes
            || compare_frontier
            || compare_resident
            || compare_resident_groups
            || compare_resident_temporal
            || compare_resident_group_ab)
    {
        return Err("ordinary source-page overrides require ordinary comparison mode".into());
    }
    #[cfg(not(feature = "frontier-candidate-bench"))]
    if compare_frontier {
        return Err("frontier A/B mode requires --features frontier-candidate-bench".into());
    }
    if (compare_page_sizes || compare_source_page_sizes) && (warmups < 5 || samples < 31) {
        eprintln!(
            "OOC page-size A/B is exploratory with fewer than five warmups or 31 measured pairs; do not treat its timings as release evidence"
        );
    }
    if compare_source_page_sizes && (scratch_io_counting || trace_stages) {
        return Err(
            "source-page-size A/B requires scratch counters and stage tracing to be disabled"
                .into(),
        );
    }
    if compare_frontier && (warmups < 5 || samples < 31) {
        eprintln!(
            "frontier A/B is exploratory with fewer than five warmups or 31 measured pairs; do not treat its timings as release evidence"
        );
    }
    #[cfg(not(feature = "resident-candidate-bench"))]
    if compare_resident {
        return Err("resident Jacobi A/B mode requires --features resident-candidate-bench".into());
    }
    if compare_resident && (warmups < 5 || samples < 31) {
        eprintln!(
            "resident Jacobi A/B is exploratory with fewer than five warmups or 31 measured pairs"
        );
    }
    #[cfg(not(feature = "resident-candidate-bench"))]
    if compare_resident_groups {
        return Err("resident group sweep requires --features resident-candidate-bench".into());
    }
    if compare_resident_groups && (warmups < 5 || samples < 31) {
        eprintln!("resident group sweep is exploratory with fewer than five warmups or 31 cycles");
    }
    #[cfg(not(feature = "resident-candidate-bench"))]
    if compare_resident_temporal {
        return Err(
            "resident temporal A/B mode requires --features resident-candidate-bench".into(),
        );
    }
    if compare_resident_temporal && (warmups < 5 || samples < 31) {
        eprintln!("resident temporal A/B is exploratory with fewer than five warmups or 31 pairs");
    }
    if compare_resident_temporal && (scratch_io_counting || trace_stages) {
        return Err(
            "resident temporal A/B requires scratch counters and stage tracing to be disabled"
                .into(),
        );
    }
    #[cfg(not(feature = "resident-candidate-bench"))]
    if compare_resident_group_ab {
        return Err("resident group A/B mode requires --features resident-candidate-bench".into());
    }
    if compare_resident_group_ab && (warmups < 5 || samples < 31) {
        eprintln!("resident group A/B is exploratory with fewer than five warmups or 31 pairs");
    }
    if compare_resident_group_ab && (scratch_io_counting || trace_stages) {
        return Err(
            "resident group A/B requires scratch counters and stage tracing to be disabled".into(),
        );
    }
    if compare_full_frame_hybrid && (warmups < 5 || samples < 31) {
        eprintln!(
            "full-frame hybrid A/B is exploratory with fewer than five warmups or 31 measured pairs"
        );
    }
    #[cfg(feature = "full-frame-hybrid-candidate-bench")]
    if compare_full_frame_auto_route && !compare_full_frame_hybrid {
        return Err(
            "full-frame auto-route A/B requires MOTIONFORGE_OBJECT_MARKER_OOC_FULL_FRAME_HYBRID_AB=1"
                .into(),
        );
    }
    if compare_resident_groups && (scratch_io_counting || trace_stages) {
        return Err(
            "resident group sweep requires scratch counters and stage tracing to be disabled"
                .into(),
        );
    }
    if width == 0 || height == 0 || samples == 0 {
        return Err("extent and sample count must be positive".into());
    }

    let root = temp_directory("motionforge-object-marker-ooc-bench")?;
    let input_path = root.join("rgba8-input.bin");
    let mut raw = File::create(&input_path)?;
    let cases = selected_cases()?;
    if resource_sample && cases.len() != 1 {
        return Err("resource sampling requires exactly one selected fixture".into());
    }
    let comparison = if compare_page_sizes {
        "Object Marker out-of-core watershed page-size AB/BA"
    } else if compare_source_page_sizes {
        "Object Marker out-of-core source page-size AB/BA"
    } else if compare_frontier {
        "Object Marker out-of-core Jacobi vs layered-frontier AB/BA"
    } else if compare_resident {
        "Object Marker out-of-core paged vs GPU-resident Jacobi AB/BA"
    } else if compare_resident_groups {
        "Object Marker out-of-core paged vs GPU-resident Jacobi repeat-group sweep"
    } else if compare_resident_temporal {
        "Object Marker GPU-resident Jacobi K=1 vs K=2 temporal blocking AB/BA"
    } else if compare_resident_group_ab {
        "Object Marker GPU-resident Jacobi repeat-group 1 vs 4 AB/BA"
    } else if compare_full_frame_hybrid {
        #[cfg(feature = "full-frame-hybrid-candidate-bench")]
        {
            if compare_full_frame_auto_route {
                "Object Marker pre-hybrid production auto baseline vs current production auto route AB/BA"
            } else {
                "Object Marker production auto vs forced full-frame hybrid AB/BA"
            }
        }
        #[cfg(not(feature = "full-frame-hybrid-candidate-bench"))]
        {
            "Object Marker OOC vs high-level full-frame hybrid AB/BA"
        }
    } else {
        "Object Marker whole-frame vs GraphSession out-of-core"
    };
    let source_page_description = if compare_source_page_sizes {
        format!(
            "128x128 vs {}x{}",
            source_candidate_width, source_candidate_height
        )
    } else if resource_sample {
        format!(
            "{}x{}",
            resource_source_page_shape.width, resource_source_page_shape.height
        )
    } else if let Some(shape) = ordinary_source_page_shape {
        format!("{}x{}", shape.width, shape.height)
    } else {
        format!("{PAGE_WIDTH}x{PAGE_HEIGHT}")
    };
    println!(
        "{comparison}: extent={width}x{height}, source_page={source_page_description}, ordinary_source_page={ordinary_source_page_shape:?}, watershed_page={watershed_page_shape:?}, warmups={warmups}, samples={samples}, contours={include_contours}, gpu_hybrid={gpu_resident_hybrid}, gpu_hybrid_contour_strategy={}, scratch_io_counting={scratch_io_counting}, parity=exact labels and canonicalized contour rings outside timed intervals",
        if gpu_hybrid_paged_contours {
            "paged"
        } else {
            "sparse_slots"
        }
    );

    for case in &cases {
        let pixels = fixture(case, width, height);
        raw.set_len(0)?;
        raw.seek(SeekFrom::Start(0))?;
        raw.write_all(&pixels)?;
        raw.sync_data()?;
        let scratch_root = root.join(format!("scratch-{case}"));
        fs::create_dir_all(&scratch_root)?;

        #[cfg(feature = "full-frame-hybrid-candidate-bench")]
        if let Some(variant) = full_frame_resource_variant {
            let output_path = PathBuf::from(std::env::var(
                "MOTIONFORGE_OBJECT_MARKER_OOC_RESOURCE_OUTPUT_PATH",
            )?);
            let solver = match variant {
                FullFrameResourceVariant::ProductionAutoBaseline => {
                    WatershedSolver::ProductionAutoBaseline
                }
                FullFrameResourceVariant::ProductionAuto => WatershedSolver::ProductionAuto,
            };
            let result = run_ooc(
                &input_path,
                &scratch_root,
                width,
                height,
                include_contours,
                trace_stages,
                OocRunMode {
                    page_shape: Some(ObjectMarkerWatershedPageShape::new(
                        width.clamp(16, 2048),
                        height.clamp(16, 2048),
                    )),
                    source_page_shape: resource_source_page_shape,
                    solver,
                },
            )?;
            if matches!(variant, FullFrameResourceVariant::ProductionAuto)
                && result.auto_route != Some("full_frame_hybrid")
            {
                return Err(format!(
                    "resource sample expected the full-frame route, selected {:?}",
                    result.auto_route
                )
                .into());
            }
            fs::write(
                output_path,
                encode_exact_output_artifact(&result.labels, &result.rings),
            )?;
            let rss = result
                .sampled_rss
                .ok_or("resource variant completed without an RSS sample")?;
            println!(
                "case={case} variant={variant:?} resource_observation=true exact_output_artifact=true extent={width}x{height} elapsed_ms={:.3} selected_auto_route={:?} sampled_rss_baseline_bytes={} sampled_rss_peak_bytes={} sampled_rss_growth_bytes={} process_max_rss_high_water_bytes={} process_read_blocks_delta={} process_write_blocks_delta={} scratch_io_read_bytes={} scratch_io_written_bytes={} scratch_io_scope=successful_scratch_handle_transfers estimate={:?}",
                result.elapsed.as_secs_f64() * 1000.0,
                result.auto_route,
                rss.baseline_bytes,
                rss.peak_bytes,
                rss.growth_bytes,
                result.resources.max_rss_bytes,
                result.resources.read_blocks,
                result.resources.write_blocks,
                result.scratch_io_read_bytes,
                result.scratch_io_written_bytes,
                result.estimate
            );
            fs::remove_dir_all(&scratch_root)?;
            continue;
        }

        #[cfg(feature = "full-frame-hybrid-candidate-bench")]
        if compare_full_frame_hybrid {
            let comparison_source_page_shape = if resource_sample {
                resource_source_page_shape
            } else {
                ordinary_ooc_source_page_shape
            };
            run_full_frame_hybrid_ab_case(FullFrameHybridAbSettings {
                case,
                input_path: &input_path,
                scratch_root: &scratch_root,
                width,
                height,
                include_contours,
                trace_stages,
                warmups,
                samples,
                source_page_shape: comparison_source_page_shape,
                page_shape: ObjectMarkerWatershedPageShape::new(
                    width.clamp(16, 2048),
                    height.clamp(16, 2048),
                ),
                compare_auto_route: compare_full_frame_auto_route,
            })?;
            fs::remove_dir_all(&scratch_root)?;
            continue;
        }

        #[cfg(feature = "resident-candidate-bench")]
        if resource_sample && compare_resident {
            run_resident_ab_case(
                case,
                &input_path,
                &scratch_root,
                ResidentAbSettings {
                    width,
                    height,
                    include_contours,
                    trace_stages,
                    warmups,
                    samples,
                    repeat_group_chunks: resident_repeat_group_chunks,
                    temporal_ab: false,
                    group_ab: false,
                    page_shape: ObjectMarkerWatershedPageShape::new(
                        width.clamp(16, 2048),
                        height.clamp(16, 2048),
                    ),
                },
            )?;
            fs::remove_dir_all(&scratch_root)?;
            continue;
        }

        if resource_sample {
            let (whole, ooc) = if gpu_resident_hybrid {
                let whole = run_whole_hybrid(
                    &pixels,
                    width,
                    height,
                    include_contours,
                    gpu_hybrid_paged_contours,
                    ordinary_ooc_source_page_shape,
                )?;
                let ooc = run_ooc(
                    &input_path,
                    &scratch_root,
                    width,
                    height,
                    include_contours,
                    trace_stages,
                    OocRunMode {
                        page_shape: watershed_page_shape,
                        source_page_shape: resource_source_page_shape,
                        solver: WatershedSolver::Jacobi,
                    },
                )?;
                (whole, ooc)
            } else {
                let ooc = run_ooc(
                    &input_path,
                    &scratch_root,
                    width,
                    height,
                    include_contours,
                    trace_stages,
                    OocRunMode {
                        page_shape: watershed_page_shape,
                        source_page_shape: resource_source_page_shape,
                        solver: WatershedSolver::Jacobi,
                    },
                )?;
                let whole = run_whole(&pixels, width, height, include_contours)?;
                (whole, ooc)
            };
            if whole.labels != ooc.labels {
                return Err(format!("{case} labels differ in the resource observation").into());
            }
            if whole.rings != ooc.rings {
                return Err(format!("{case} rings differ in the resource observation").into());
            }
            let sampled = ooc
                .sampled_rss
                .ok_or("resource sampling completed without a resident-set sample")?;
            let whole_sampled = whole.sampled_rss;
            println!(
                "case={case} resource_observation=true exact_labels=true exact_rings=true extent={width}x{height} ooc_elapsed_ms={:.3} ooc_sampled_rss_baseline_bytes={} ooc_sampled_rss_peak_bytes={} ooc_sampled_rss_growth_bytes={} gpu_route={} gpu_elapsed_ms={:.3} gpu_sampled_rss_baseline_bytes={} gpu_sampled_rss_peak_bytes={} gpu_sampled_rss_growth_bytes={} sampled_rss_interval_ms={} process_max_rss_high_water_bytes={} process_read_blocks_delta={} process_write_blocks_delta={} scratch_io_read_bytes={} scratch_io_written_bytes={} scratch_io_scope=successful_scratch_handle_transfers",
                ooc.elapsed.as_secs_f64() * 1000.0,
                sampled.baseline_bytes,
                sampled.peak_bytes,
                sampled.growth_bytes,
                if gpu_resident_hybrid {
                    "gpu_resident_hybrid"
                } else {
                    "whole_frame"
                },
                whole.elapsed.as_secs_f64() * 1000.0,
                whole_sampled.map_or(0, |sample| sample.baseline_bytes),
                whole_sampled.map_or(0, |sample| sample.peak_bytes),
                whole_sampled.map_or(0, |sample| sample.growth_bytes),
                RSS_SAMPLE_INTERVAL.as_millis(),
                ooc.resources.max_rss_bytes,
                ooc.resources.read_blocks,
                ooc.resources.write_blocks,
                ooc.scratch_io_read_bytes,
                ooc.scratch_io_written_bytes,
            );
            fs::remove_dir_all(&scratch_root)?;
            continue;
        }

        #[cfg(feature = "resident-candidate-bench")]
        if compare_resident_groups {
            run_resident_group_sweep_case(
                case,
                &input_path,
                &scratch_root,
                ResidentGroupSweepSettings {
                    width,
                    height,
                    include_contours,
                    warmups,
                    samples,
                    page_shape: ObjectMarkerWatershedPageShape::new(
                        width.clamp(16, 2048),
                        height.clamp(16, 2048),
                    ),
                },
            )?;
            fs::remove_dir_all(&scratch_root)?;
            continue;
        }

        if compare_page_sizes {
            run_page_size_ab_case(
                case,
                &input_path,
                &scratch_root,
                PageSizeAbSettings {
                    width,
                    height,
                    include_contours,
                    trace_stages,
                    warmups,
                    samples,
                },
            )?;
            fs::remove_dir_all(&scratch_root)?;
            continue;
        }

        if compare_source_page_sizes {
            run_source_page_size_ab_case(
                case,
                &input_path,
                &scratch_root,
                SourcePageSizeAbSettings {
                    width,
                    height,
                    include_contours,
                    trace_stages,
                    warmups,
                    samples,
                    candidate_width: source_candidate_width,
                    candidate_height: source_candidate_height,
                },
            )?;
            fs::remove_dir_all(&scratch_root)?;
            continue;
        }

        #[cfg(feature = "frontier-candidate-bench")]
        if compare_frontier {
            run_frontier_ab_case(
                case,
                &input_path,
                &scratch_root,
                FrontierAbSettings {
                    width,
                    height,
                    include_contours,
                    trace_stages,
                    warmups,
                    samples,
                    page_shape: ObjectMarkerWatershedPageShape::new(
                        width.clamp(16, 256),
                        height.clamp(16, 256),
                    ),
                },
            )?;
            fs::remove_dir_all(&scratch_root)?;
            continue;
        }

        #[cfg(feature = "resident-candidate-bench")]
        if compare_resident {
            run_resident_ab_case(
                case,
                &input_path,
                &scratch_root,
                ResidentAbSettings {
                    width,
                    height,
                    include_contours,
                    trace_stages,
                    warmups,
                    samples,
                    repeat_group_chunks: resident_repeat_group_chunks,
                    temporal_ab: false,
                    group_ab: false,
                    page_shape: ObjectMarkerWatershedPageShape::new(
                        width.clamp(16, 2048),
                        height.clamp(16, 2048),
                    ),
                },
            )?;
            fs::remove_dir_all(&scratch_root)?;
            continue;
        }

        #[cfg(feature = "resident-candidate-bench")]
        if compare_resident_temporal {
            run_resident_ab_case(
                case,
                &input_path,
                &scratch_root,
                ResidentAbSettings {
                    width,
                    height,
                    include_contours,
                    trace_stages,
                    warmups,
                    samples,
                    repeat_group_chunks: resident_repeat_group_chunks,
                    temporal_ab: true,
                    group_ab: false,
                    page_shape: ObjectMarkerWatershedPageShape::new(
                        width.clamp(16, 2048),
                        height.clamp(16, 2048),
                    ),
                },
            )?;
            fs::remove_dir_all(&scratch_root)?;
            continue;
        }

        #[cfg(feature = "resident-candidate-bench")]
        if compare_resident_group_ab {
            run_resident_ab_case(
                case,
                &input_path,
                &scratch_root,
                ResidentAbSettings {
                    width,
                    height,
                    include_contours,
                    trace_stages,
                    warmups,
                    samples,
                    repeat_group_chunks: resident_repeat_group_chunks,
                    temporal_ab: false,
                    group_ab: true,
                    page_shape: ObjectMarkerWatershedPageShape::new(
                        width.clamp(16, 2048),
                        height.clamp(16, 2048),
                    ),
                },
            )?;
            fs::remove_dir_all(&scratch_root)?;
            continue;
        }

        let mut whole_samples = Vec::with_capacity(samples);
        let mut ooc_samples = Vec::with_capacity(samples);
        let mut ratios = Vec::with_capacity(samples);
        let mut process_resources = Vec::with_capacity(samples);
        let mut scratch_io_samples = Vec::with_capacity(samples);
        let mut expected_ooc_estimate = None;
        let mut ring_metrics = None;

        for iteration in 0..warmups + samples {
            let (whole, ooc) = if iteration % 2 == 0 {
                let whole = if gpu_resident_hybrid {
                    run_whole_hybrid(
                        &pixels,
                        width,
                        height,
                        include_contours,
                        gpu_hybrid_paged_contours,
                        ordinary_ooc_source_page_shape,
                    )?
                } else {
                    run_whole(&pixels, width, height, include_contours)?
                };
                let ooc = run_ooc(
                    &input_path,
                    &scratch_root,
                    width,
                    height,
                    include_contours,
                    trace_stages,
                    OocRunMode {
                        page_shape: watershed_page_shape,
                        source_page_shape: ordinary_ooc_source_page_shape,
                        solver: WatershedSolver::Jacobi,
                    },
                )?;
                (whole, ooc)
            } else {
                let ooc = run_ooc(
                    &input_path,
                    &scratch_root,
                    width,
                    height,
                    include_contours,
                    trace_stages,
                    OocRunMode {
                        page_shape: watershed_page_shape,
                        source_page_shape: ordinary_ooc_source_page_shape,
                        solver: WatershedSolver::Jacobi,
                    },
                )?;
                let whole = if gpu_resident_hybrid {
                    run_whole_hybrid(
                        &pixels,
                        width,
                        height,
                        include_contours,
                        gpu_hybrid_paged_contours,
                        ordinary_ooc_source_page_shape,
                    )?
                } else {
                    run_whole(&pixels, width, height, include_contours)?
                };
                (whole, ooc)
            };
            if whole.labels != ooc.labels {
                let index = whole
                    .labels
                    .iter()
                    .zip(&ooc.labels)
                    .position(|(whole, ooc)| whole != ooc);
                let whole_counts = label_counts(&whole.labels);
                let ooc_counts = label_counts(&ooc.labels);
                return Err(format!(
                    "{case} labels differ on pair {iteration}: first_difference={index:?} whole_len={} ooc_len={} whole_value={:?} ooc_value={:?} whole_label_counts={whole_counts:?} ooc_label_counts={ooc_counts:?} whole_rings={} ooc_rings={}",
                    whole.labels.len(),
                    ooc.labels.len(),
                    index.and_then(|index| whole.labels.get(index)),
                    index.and_then(|index| ooc.labels.get(index)),
                    whole.rings.len(),
                    ooc.rings.len(),
                )
                .into());
            }
            if whole.rings != ooc.rings {
                return Err(format!("{case} contour rings differ on pair {iteration}").into());
            }
            expected_ooc_estimate = Some(expected_ooc_estimate.map_or(ooc.estimate, |estimate| {
                estimate_max(estimate, ooc.estimate)
            }));
            ring_metrics = Some((
                ooc.rings.len(),
                ooc.rings
                    .iter()
                    .map(|ring| ring.vertices.len())
                    .sum::<usize>(),
            ));
            if iteration >= warmups {
                whole_samples.push(whole.elapsed);
                ooc_samples.push(ooc.elapsed);
                process_resources.push(ooc.resources);
                scratch_io_samples.push((ooc.scratch_io_read_bytes, ooc.scratch_io_written_bytes));
                ratios.push(ooc.elapsed.as_secs_f64() / whole.elapsed.as_secs_f64());
            }
        }

        let estimate = expected_ooc_estimate.ok_or("missing OOC estimate")?;
        let (ring_count, vertex_count) = ring_metrics.ok_or("missing contour metrics")?;
        println!(
            "case={case} extent={width}x{height} exact_labels=true exact_rings=true rings={ring_count} vertices={vertex_count} input_bytes={} ooc_scratch_quota_bytes={} ooc_estimated_host_bytes={} ooc_estimated_gpu_bytes={} ooc_estimated_transfer_bytes={} ooc_contour_scratch_bytes={} ooc_contour_result_bytes={} estimate_scope=maximum_observed process_max_rss_high_water_bytes={} process_read_blocks_delta={} process_write_blocks_delta={} source_logical_bytes_per_run={} sink_logical_label_bytes_per_run={} stage_timings=unavailable",
            pixels.len(),
            estimate.scratch_bytes,
            estimate.host_bytes,
            estimate.gpu_bytes,
            estimate.transfer_staging_bytes,
            estimate.contour_scratch_bytes,
            estimate.contour_result_bytes,
            process_resources
                .iter()
                .map(|resources| resources.max_rss_bytes)
                .max()
                .unwrap_or(0),
            process_resources
                .iter()
                .map(|resources| resources.read_blocks)
                .sum::<u64>(),
            process_resources
                .iter()
                .map(|resources| resources.write_blocks)
                .sum::<u64>(),
            pixels.len(),
            u64::from(width) * u64::from(height) * 4
        );
        if scratch_io_counting {
            println!(
                "case={case} scratch_io_read_bytes={} scratch_io_written_bytes={} scope=successful_scratch_handle_transfers",
                scratch_io_samples.iter().map(|(read, _)| read).sum::<u64>(),
                scratch_io_samples
                    .iter()
                    .map(|(_, written)| written)
                    .sum::<u64>()
            );
        } else {
            println!("case={case} scratch_io_counters=disabled");
        }
        report(
            if gpu_resident_hybrid {
                "gpu_resident_hybrid"
            } else {
                "whole_frame"
            },
            &whole_samples,
        );
        report("out_of_core", &ooc_samples);
        report_ratio("paired_ooc_over_whole_ratio", &ratios);
        println!(
            "case={case} parity_pairs={} contours_committed={include_contours}",
            samples
        );
        fs::remove_dir_all(&scratch_root)?;
    }

    drop(raw);
    fs::remove_dir_all(root)?;
    Ok(())
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct RingKey {
    label: Option<u32>,
    area2: i128,
    vertices: Vec<(u32, u32)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Estimate {
    scratch_bytes: u64,
    host_bytes: u64,
    gpu_bytes: u64,
    transfer_staging_bytes: u64,
    contour_scratch_bytes: u64,
    contour_result_bytes: u64,
}

fn estimate_max(left: Estimate, right: Estimate) -> Estimate {
    Estimate {
        scratch_bytes: left.scratch_bytes.max(right.scratch_bytes),
        host_bytes: left.host_bytes.max(right.host_bytes),
        gpu_bytes: left.gpu_bytes.max(right.gpu_bytes),
        transfer_staging_bytes: left
            .transfer_staging_bytes
            .max(right.transfer_staging_bytes),
        contour_scratch_bytes: left.contour_scratch_bytes.max(right.contour_scratch_bytes),
        contour_result_bytes: left.contour_result_bytes.max(right.contour_result_bytes),
    }
}

#[derive(Clone)]
struct TimedResult {
    elapsed: Duration,
    labels: Vec<u32>,
    rings: Vec<RingKey>,
    estimate: Estimate,
    resources: ProcessResourceDelta,
    scratch_io_read_bytes: u64,
    scratch_io_written_bytes: u64,
    sampled_rss: Option<ResidentRssSample>,
    #[cfg(feature = "full-frame-hybrid-candidate-bench")]
    auto_route: Option<&'static str>,
}

#[derive(Clone, Copy, Debug)]
struct ResidentRssSample {
    baseline_bytes: u64,
    peak_bytes: u64,
    growth_bytes: u64,
}

struct ResidentRssSampler {
    baseline_bytes: u64,
    peak_bytes: Arc<AtomicU64>,
    stop: Arc<AtomicBool>,
    failed: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl ResidentRssSampler {
    fn start() -> Result<Self, Box<dyn Error>> {
        let baseline_bytes = current_resident_rss_bytes()?;
        let peak_bytes = Arc::new(AtomicU64::new(baseline_bytes));
        let stop = Arc::new(AtomicBool::new(false));
        let failed = Arc::new(AtomicBool::new(false));
        let worker_peak = peak_bytes.clone();
        let worker_stop = stop.clone();
        let worker_failed = failed.clone();
        let worker = thread::Builder::new()
            .name("ooc-rss-sampler".to_owned())
            .spawn(move || {
                while !worker_stop.load(Ordering::Acquire) {
                    match current_resident_rss_bytes() {
                        Ok(bytes) => update_rss_peak(&worker_peak, bytes),
                        Err(_) => worker_failed.store(true, Ordering::Release),
                    }
                    thread::sleep(RSS_SAMPLE_INTERVAL);
                }
            })?;
        Ok(Self {
            baseline_bytes,
            peak_bytes,
            stop,
            failed,
            worker: Some(worker),
        })
    }

    fn finish(mut self) -> Result<ResidentRssSample, Box<dyn Error>> {
        self.stop.store(true, Ordering::Release);
        if let Some(worker) = self.worker.take() {
            worker
                .join()
                .map_err(|_| "resident RSS sampler thread panicked")?;
        }
        update_rss_peak(&self.peak_bytes, current_resident_rss_bytes()?);
        if self.failed.load(Ordering::Acquire) {
            return Err("resident RSS sampling failed during the OOC run".into());
        }
        let peak_bytes = self.peak_bytes.load(Ordering::Relaxed);
        Ok(ResidentRssSample {
            baseline_bytes: self.baseline_bytes,
            peak_bytes,
            growth_bytes: peak_bytes.saturating_sub(self.baseline_bytes),
        })
    }
}

impl Drop for ResidentRssSampler {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

fn update_rss_peak(peak: &AtomicU64, sample: u64) {
    peak.fetch_max(sample, Ordering::Relaxed);
}

#[cfg(target_os = "macos")]
fn current_resident_rss_bytes() -> Result<u64, Box<dyn Error>> {
    let mut task_info = std::mem::MaybeUninit::<libc::proc_taskinfo>::zeroed();
    let expected_bytes = std::mem::size_of::<libc::proc_taskinfo>() as libc::c_int;
    // SAFETY: proc_pidinfo initializes the output buffer when it reports the full structure size.
    let result = unsafe {
        libc::proc_pidinfo(
            libc::getpid(),
            libc::PROC_PIDTASKINFO,
            0,
            task_info.as_mut_ptr().cast(),
            expected_bytes,
        )
    };
    if result != expected_bytes {
        return Err(std::io::Error::other(format!(
            "proc_pidinfo returned {result} bytes, expected {expected_bytes}"
        ))
        .into());
    }
    // SAFETY: proc_pidinfo returned the full proc_taskinfo structure.
    Ok(unsafe { task_info.assume_init() }.pti_resident_size)
}

#[cfg(target_os = "linux")]
fn current_resident_rss_bytes() -> Result<u64, Box<dyn Error>> {
    let statm = fs::read_to_string("/proc/self/statm")?;
    let resident_pages = statm
        .split_whitespace()
        .nth(1)
        .ok_or("/proc/self/statm has no resident-page field")?
        .parse::<u64>()?;
    let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    let page_size = u64::try_from(page_size).map_err(|_| "invalid system page size")?;
    resident_pages
        .checked_mul(page_size)
        .ok_or_else(|| "resident RSS byte count overflowed".into())
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn current_resident_rss_bytes() -> Result<u64, Box<dyn Error>> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "sampled resident RSS is supported on macOS and Linux",
    )
    .into())
}

#[derive(Clone, Copy, Debug)]
struct ProcessResourceDelta {
    max_rss_bytes: u64,
    read_blocks: u64,
    write_blocks: u64,
}

#[derive(Clone, Copy)]
struct ProcessResourceSnapshot {
    max_rss_bytes: u64,
    read_blocks: u64,
    write_blocks: u64,
}

impl ProcessResourceSnapshot {
    fn capture() -> Result<Self, Box<dyn Error>> {
        let mut usage = std::mem::MaybeUninit::<libc::rusage>::zeroed();
        // SAFETY: getrusage initializes the supplied rusage structure on success.
        if unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) } != 0 {
            return Err(std::io::Error::last_os_error().into());
        }
        // SAFETY: getrusage returned success and initialized the structure.
        let usage = unsafe { usage.assume_init() };
        #[cfg(target_os = "macos")]
        let max_rss_bytes = u64::try_from(usage.ru_maxrss).unwrap_or(0);
        #[cfg(not(target_os = "macos"))]
        let max_rss_bytes = u64::try_from(usage.ru_maxrss)
            .unwrap_or(0)
            .saturating_mul(1024);
        Ok(Self {
            max_rss_bytes,
            read_blocks: u64::try_from(usage.ru_inblock).unwrap_or(0),
            write_blocks: u64::try_from(usage.ru_oublock).unwrap_or(0),
        })
    }

    fn delta(self, before: Self) -> ProcessResourceDelta {
        ProcessResourceDelta {
            max_rss_bytes: self.max_rss_bytes,
            read_blocks: self.read_blocks.saturating_sub(before.read_blocks),
            write_blocks: self.write_blocks.saturating_sub(before.write_blocks),
        }
    }
}

#[derive(Clone, Copy)]
enum WatershedSolver {
    Jacobi,
    #[cfg(feature = "full-frame-hybrid-candidate-bench")]
    ProductionAutoBaseline,
    #[cfg(feature = "full-frame-hybrid-candidate-bench")]
    ProductionAuto,
    #[cfg(feature = "frontier-candidate-bench")]
    LayeredFrontier,
    #[cfg(feature = "resident-candidate-bench")]
    ResidentJacobi {
        repeat_group_chunks: u32,
        temporal_steps: u32,
    },
    #[cfg(feature = "full-frame-hybrid-candidate-bench")]
    FullFrameHybrid,
}

#[derive(Clone, Copy)]
struct OocRunMode {
    page_shape: Option<ObjectMarkerWatershedPageShape>,
    source_page_shape: SourcePageShape,
    solver: WatershedSolver,
}

fn run_whole(
    pixels: &[u8],
    width: u32,
    height: u32,
    include_contours: bool,
) -> Result<TimedResult, Box<dyn Error>> {
    let (mut graph, (input, output)) = graph(width, height, pixels, include_contours)?;
    graph.add_upload(input, pixels.to_vec())?;
    let mut bindings = vec![OutputBinding::new(
        "labels",
        OutputResource::Buffer(output.labels_and_status),
    )];
    if include_contours {
        bindings.push(OutputBinding::new(
            "contours",
            OutputResource::Buffer(output.contours.ok_or("missing contour output")?.buffer),
        ));
    }
    let outputs = GraphOutputs::try_new(bindings)?;
    let start = Instant::now();
    let mut session = GraphSession::new_outputs(graph, input, outputs, 1)?;
    let batch = {
        session.submit_outputs(descriptor(width, height), pixels.to_vec())?;
        loop {
            if let Some(batch) = session.poll_outputs_completed()? {
                break batch;
            }
            thread::sleep(Duration::from_micros(100));
        }
    };
    let (labels, rings) = decode_whole(batch.outputs, output, width, height, include_contours)?;
    let elapsed = start.elapsed();
    Ok(TimedResult {
        elapsed,
        labels,
        rings,
        estimate: Estimate {
            scratch_bytes: 0,
            host_bytes: 0,
            gpu_bytes: 0,
            transfer_staging_bytes: 0,
            contour_scratch_bytes: 0,
            contour_result_bytes: 0,
        },
        resources: ProcessResourceDelta {
            max_rss_bytes: 0,
            read_blocks: 0,
            write_blocks: 0,
        },
        scratch_io_read_bytes: 0,
        scratch_io_written_bytes: 0,
        sampled_rss: None,
        #[cfg(feature = "full-frame-hybrid-candidate-bench")]
        auto_route: None,
    })
}

fn run_whole_hybrid(
    pixels: &[u8],
    width: u32,
    height: u32,
    include_contours: bool,
    paged_contours: bool,
    contour_page_shape: SourcePageShape,
) -> Result<TimedResult, Box<dyn Error>> {
    let start = Instant::now();
    let rss_sampler = env_bool("MOTIONFORGE_OBJECT_MARKER_OOC_RESOURCE_SAMPLE", false)?
        .then(ResidentRssSampler::start)
        .transpose()?;
    let mut result = run_whole(pixels, width, height, false)?;
    if include_contours {
        result.rings = if paged_contours {
            run_paged_label_contours(width, height, &result.labels, contour_page_shape)?
        } else {
            run_sparse_label_contours(width, height, &result.labels)?
        };
    }
    result.elapsed = start.elapsed();
    result.sampled_rss = rss_sampler.map(ResidentRssSampler::finish).transpose()?;
    Ok(result)
}

fn run_sparse_label_contours(
    width: u32,
    height: u32,
    labels: &[u32],
) -> Result<Vec<RingKey>, Box<dyn Error>> {
    let active_slots = collect_sparse_label_edge_slots(width, height, labels)?;
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(TextureDesc::rgba8_2d(
        1,
        1,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
    ))?;
    graph.add_upload(input, vec![0, 0, 0, 255])?;
    let label_words = labels
        .iter()
        .copied()
        .chain(std::iter::once(0))
        .collect::<Vec<_>>();
    let label_bytes = label_words
        .iter()
        .flat_map(|label| label.to_ne_bytes())
        .collect::<Vec<_>>();
    let label_buffer = graph.create_buffer(BufferDesc::new(
        label_bytes.len() as u64,
        BufferUsage::STORAGE | BufferUsage::COPY_DST | BufferUsage::COPY_SRC,
    ))?;
    graph.add_buffer_upload(label_buffer, label_bytes)?;
    let contours = add_object_label_contour_edges_sparse_slots_to_graph(
        &mut graph,
        width,
        height,
        label_buffer,
        &active_slots,
    )?;
    let outputs = GraphOutputs::try_new(vec![
        OutputBinding::new("contours", OutputResource::Buffer(contours.buffer)),
        OutputBinding::new("anchor", OutputResource::Texture(input)),
    ])?;
    let mut session = GraphSession::new_outputs(graph, input, outputs, 1)?;
    let mut anchor_descriptor = descriptor(1, 1);
    anchor_descriptor.image.usage |= TextureUsage::COPY_SRC;
    session.submit_outputs(anchor_descriptor, vec![0, 0, 0, 255])?;
    let batch = loop {
        if let Some(batch) = session.poll_outputs_completed()? {
            break batch;
        }
        thread::sleep(Duration::from_micros(100));
    };
    let mut words = None;
    for output in batch.outputs {
        match (output.name.as_str(), output.value) {
            ("contours", GraphOutputValue::Buffer(buffer)) => {
                words = Some(buffer.into_u32s()?);
            }
            (
                "anchor",
                GraphOutputValue::Texture {
                    descriptor: _,
                    pixels: _,
                },
            ) => {}
            (name, _) => return Err(format!("unexpected sparse contour output {name}").into()),
        }
    }
    let words = words.ok_or("missing sparse contour output")?;
    let rings = contours.decode(&words, Some(&label_words))?;
    let mut rings = rings.into_iter().map(ring_key_gpu).collect::<Vec<_>>();
    rings.sort();
    Ok(rings)
}

fn run_paged_label_contours(
    width: u32,
    height: u32,
    labels: &[u32],
    page_shape: SourcePageShape,
) -> Result<Vec<RingKey>, Box<dyn Error>> {
    let page_width = width.min(page_shape.width);
    let page_height = height.min(page_shape.height);
    let mut pages =
        ObjectContourLabelPages::new(width, height, page_width, page_height, labels, u64::MAX)?;
    let texture = TextureDesc::rgba8_2d(
        page_width + 2,
        page_height + 2,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(texture)?;
    graph.add_upload(
        input,
        vec![0; texture.byte_size().ok_or("invalid contour page texture")?],
    )?;
    let gpu_page = add_object_contour_edge_page_to_graph(&mut graph, input, u64::MAX)?;
    let mut session = GraphSession::new_buffer_output(
        graph,
        input,
        gpu_page.buffer,
        BufferRange::new(0, gpu_page.byte_len),
        1,
    )?;
    let mut stitcher = ContourEdgeStitcher::new(
        width,
        height,
        page_width,
        page_height,
        ContourStitchBudget {
            scratch_bytes: u64::MAX,
            result_bytes: u64::MAX,
        },
    )?;
    for page in &mut pages {
        let page = page?;
        session.submit_buffer(
            descriptor(page.texture_extent[0], page.texture_extent[1]),
            page.pixels,
        )?;
        let words = loop {
            if let Some((_, readback)) = session.poll_buffer_completed()? {
                break readback.into_u32s()?;
            }
            thread::sleep(Duration::from_micros(100));
        };
        let records = gpu_page.decode(&words, [width, height], page.origin, page.valid_extent)?;
        stitcher.push_page(page.origin, page.valid_extent, &records)?;
    }
    let mut rings = stitcher
        .finish()?
        .into_iter()
        .map(ring_key_stitched)
        .collect::<Vec<_>>();
    rings.sort();
    Ok(rings)
}

fn collect_sparse_label_edge_slots(
    width: u32,
    height: u32,
    labels: &[u32],
) -> Result<Vec<u32>, Box<dyn Error>> {
    let pixel_count = usize::try_from(u64::from(width) * u64::from(height))?;
    if width == 0 || height == 0 || labels.len() != pixel_count {
        return Err("sparse contour labels do not match the image extent".into());
    }
    let width = width as usize;
    let height = height as usize;
    let mut slots = Vec::new();
    for (index, &label) in labels.iter().enumerate() {
        if label <= 1 || label == u32::MAX {
            continue;
        }
        let x = index % width;
        let y = index / width;
        let neighbors = [
            (y > 0).then(|| index - width),
            (x + 1 < width).then(|| index + 1),
            (y + 1 < height).then(|| index + width),
            (x > 0).then(|| index - 1),
        ];
        let first_slot = u32::try_from(index)?
            .checked_mul(4)
            .ok_or("contour slot overflow")?;
        for (direction, neighbor) in neighbors.into_iter().enumerate() {
            if neighbor.map_or(1, |neighbor| labels[neighbor]) != label {
                if slots.len() >= 1_000_000 {
                    return Err(
                        "sparse contour benchmark exceeded its one-million-slot pilot bound".into(),
                    );
                }
                slots.push(
                    first_slot
                        .checked_add(direction as u32)
                        .ok_or("contour slot overflow")?,
                );
            }
        }
    }
    Ok(slots)
}

fn decode_whole(
    outputs: Vec<GraphOutput>,
    output: motionforge::graph::ObjectMarkerOutput,
    width: u32,
    height: u32,
    include_contours: bool,
) -> Result<(Vec<u32>, Vec<RingKey>), Box<dyn Error>> {
    let mut labels = None;
    let mut contour_words = None;
    for item in outputs {
        match (item.name.as_str(), item.value) {
            ("labels", GraphOutputValue::Buffer(buffer)) => labels = Some(buffer.into_u32s()?),
            ("contours", GraphOutputValue::Buffer(buffer)) => {
                contour_words = Some(buffer.into_u32s()?)
            }
            (name, _) => return Err(format!("unexpected output {name}").into()),
        }
    }
    let mut labels = labels.ok_or("missing labels")?;
    let pixel_count = usize::try_from(u64::from(width) * u64::from(height))?;
    if labels.len() != pixel_count + 1 || labels[pixel_count] != 0 {
        return Err("whole-frame output has invalid label count or nonzero status".into());
    }
    let rings = if include_contours {
        let words = contour_words.ok_or("missing contours")?;
        output
            .contours
            .ok_or("missing contour descriptor")?
            .decode(&words, Some(&labels))?
    } else {
        Vec::new()
    };
    labels.truncate(pixel_count);
    let mut keys = rings.into_iter().map(ring_key_gpu).collect::<Vec<_>>();
    keys.sort();
    Ok((labels, keys))
}

fn ring_key_gpu(ring: GpuContourRing) -> RingKey {
    canonical_ring_key(
        ring.label,
        i128::from(ring.signed_area2),
        ring.vertices
            .into_iter()
            .map(|point| (point.x, point.y))
            .collect(),
    )
}

fn ring_key_stitched(ring: StitchedContourRing) -> RingKey {
    canonical_ring_key(
        ring.label,
        ring.signed_area2,
        ring.vertices
            .into_iter()
            .map(|point| (point.x, point.y))
            .collect(),
    )
}

fn canonical_ring_key(label: Option<u32>, area2: i128, mut vertices: Vec<(u32, u32)>) -> RingKey {
    if let Some((start, _)) = vertices.iter().enumerate().min_by_key(|(_, point)| *point) {
        vertices.rotate_left(start);
    }
    RingKey {
        label,
        area2,
        vertices,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SourcePageShape {
    width: u32,
    height: u32,
}

impl SourcePageShape {
    const fn new(width: u32, height: u32) -> Self {
        Self { width, height }
    }
}

fn source_page_size_variants(
    width: u32,
    height: u32,
    candidate_width: u32,
    candidate_height: u32,
) -> Option<[SourcePageShape; 2]> {
    if width == 0 || height == 0 || candidate_width == 0 || candidate_height == 0 {
        return None;
    }
    let default = SourcePageShape::new(width.min(PAGE_WIDTH), height.min(PAGE_HEIGHT));
    let candidate = SourcePageShape::new(width.min(candidate_width), height.min(candidate_height));
    (default != candidate).then_some([default, candidate])
}

fn configured_resource_source_page_shape(
    resource_sample: bool,
    page_width: Option<u32>,
    page_height: Option<u32>,
) -> Result<SourcePageShape, &'static str> {
    if !resource_sample && (page_width.is_some() || page_height.is_some()) {
        return Err("resource source-page overrides require resource sampling");
    }

    match (page_width, page_height) {
        (None, None) => Ok(SourcePageShape::new(PAGE_WIDTH, PAGE_HEIGHT)),
        (Some(width), Some(height)) if width > 0 && height > 0 => {
            Ok(SourcePageShape::new(width, height))
        }
        _ => Err("resource source-page width and height must be set together and be positive"),
    }
}

fn configured_ordinary_source_page_shape(
    page_width: Option<u32>,
    page_height: Option<u32>,
) -> Result<Option<SourcePageShape>, &'static str> {
    match (page_width, page_height) {
        (None, None) => Ok(None),
        (Some(width), Some(height)) if width > 0 && height > 0 => {
            Ok(Some(SourcePageShape::new(width, height)))
        }
        _ => Err("ordinary source-page width and height must be set together and be positive"),
    }
}

fn resolve_ordinary_source_page_shape(configured: Option<SourcePageShape>) -> SourcePageShape {
    configured.unwrap_or(SourcePageShape::new(PAGE_WIDTH, PAGE_HEIGHT))
}

fn run_ooc(
    path: &Path,
    scratch_directory: &Path,
    width: u32,
    height: u32,
    include_contours: bool,
    trace_stages: bool,
    mode: OocRunMode,
) -> Result<TimedResult, Box<dyn Error>> {
    let OocRunMode {
        page_shape: watershed_page_shape,
        source_page_shape,
        solver,
    } = mode;
    let (preflight_graph, (preflight_input, preflight_output)) =
        graph(width, height, &[], include_contours)?;
    let descriptor = descriptor(width, height);
    let scratch_io_counts = env_bool("MOTIONFORGE_OBJECT_MARKER_OOC_SCRATCH_IO_COUNTS", false)?
        .then(motionforge::algorithms::ScratchIoByteCounts::default);
    let mut options = ObjectMarkerOutOfCoreOptions {
        page_width: source_page_shape.width,
        page_height: source_page_shape.height,
        page_order: ObjectMarkerOutOfCorePageOrder::RowMajor,
        watershed_page_shape,
        scratch_directory: scratch_directory.to_path_buf(),
        maximum_scratch_payload_bytes: u64::MAX,
        maximum_host_payload_bytes: u64::MAX,
        maximum_gpu_payload_bytes: u64::MAX,
        maximum_transfer_staging_bytes: u64::MAX,
        maximum_contour_scratch_bytes: u64::MAX,
        maximum_contour_result_bytes: u64::MAX,
        maximum_total_known_payload_bytes: u64::MAX,
        shared_resource_budget: None,
        scratch_io_counts: scratch_io_counts.clone(),
    };
    let estimate = match solver {
        #[cfg(feature = "frontier-candidate-bench")]
        WatershedSolver::Jacobi => {
            GraphSession::preflight_object_marker_out_of_core_paged_baseline_for_bench(
                preflight_graph,
                preflight_input,
                preflight_output,
                descriptor,
                options.clone(),
            )?
        }
        #[cfg(not(feature = "frontier-candidate-bench"))]
        WatershedSolver::Jacobi => GraphSession::preflight_object_marker_out_of_core(
            preflight_graph,
            preflight_input,
            preflight_output,
            descriptor,
            options.clone(),
        )?,
        #[cfg(feature = "frontier-candidate-bench")]
        WatershedSolver::LayeredFrontier => {
            GraphSession::preflight_object_marker_frontier_candidate(
                preflight_graph,
                preflight_input,
                preflight_output,
                descriptor,
                options.clone(),
            )?
        }
        #[cfg(feature = "resident-candidate-bench")]
        WatershedSolver::ResidentJacobi {
            repeat_group_chunks,
            temporal_steps,
        } => GraphSession::preflight_object_marker_resident_candidate_with_temporal_block(
            preflight_graph,
            preflight_input,
            preflight_output,
            descriptor,
            options.clone(),
            repeat_group_chunks,
            temporal_steps,
        )?,
        #[cfg(feature = "full-frame-hybrid-candidate-bench")]
        WatershedSolver::ProductionAutoBaseline => {
            GraphSession::preflight_object_marker_out_of_core(
                preflight_graph,
                preflight_input,
                preflight_output,
                descriptor,
                options.clone(),
            )?
        }
        #[cfg(feature = "full-frame-hybrid-candidate-bench")]
        WatershedSolver::ProductionAuto => GraphSession::preflight_object_marker_out_of_core(
            preflight_graph,
            preflight_input,
            preflight_output,
            descriptor,
            options.clone(),
        )?,
        #[cfg(feature = "full-frame-hybrid-candidate-bench")]
        WatershedSolver::FullFrameHybrid => GraphSession::preflight_object_marker_out_of_core(
            preflight_graph,
            preflight_input,
            preflight_output,
            descriptor,
            options.clone(),
        )?,
    };
    #[cfg(feature = "full-frame-hybrid-candidate-bench")]
    let use_unbounded_route_budget = matches!(
        solver,
        WatershedSolver::ProductionAutoBaseline
            | WatershedSolver::ProductionAuto
            | WatershedSolver::FullFrameHybrid
    );
    #[cfg(feature = "full-frame-hybrid-candidate-bench")]
    if !use_unbounded_route_budget {
        options.maximum_scratch_payload_bytes = estimate.scratch_bytes;
        options.maximum_host_payload_bytes = estimate.host_bytes;
        options.maximum_gpu_payload_bytes = estimate.gpu_bytes;
        options.maximum_transfer_staging_bytes = estimate.transfer_staging_bytes;
        options.maximum_contour_scratch_bytes = estimate.contour_scratch_bytes;
        options.maximum_contour_result_bytes = estimate.contour_result_bytes;
        options.maximum_total_known_payload_bytes = estimate.total_known_payload_bytes;
    }
    #[cfg(not(feature = "full-frame-hybrid-candidate-bench"))]
    {
        options.maximum_scratch_payload_bytes = estimate.scratch_bytes;
        options.maximum_host_payload_bytes = estimate.host_bytes;
        options.maximum_gpu_payload_bytes = estimate.gpu_bytes;
        options.maximum_transfer_staging_bytes = estimate.transfer_staging_bytes;
        options.maximum_contour_scratch_bytes = estimate.contour_scratch_bytes;
        options.maximum_contour_result_bytes = estimate.contour_result_bytes;
        options.maximum_total_known_payload_bytes = estimate.total_known_payload_bytes;
    }
    let (graph, (input, output)) = graph(width, height, &[], include_contours)?;
    let source = FilePageSource::open(path, width)?;
    let sink_state = Arc::new(Mutex::new(SinkOutput::default()));
    let resources_before = ProcessResourceSnapshot::capture()?;
    let rss_sampler = if env_bool("MOTIONFORGE_OBJECT_MARKER_OOC_RESOURCE_SAMPLE", false)? {
        Some(ResidentRssSampler::start()?)
    } else {
        None
    };
    let start = Instant::now();
    let sink = MemorySink(sink_state.clone());
    #[cfg(feature = "frontier-candidate-bench")]
    let mut session = match solver {
        #[cfg(feature = "full-frame-hybrid-candidate-bench")]
        WatershedSolver::ProductionAutoBaseline => {
            GraphSession::new_object_marker_out_of_core_auto_baseline_for_bench(
                graph, input, output, descriptor, source, sink, options,
            )?
        }
        #[cfg(feature = "full-frame-hybrid-candidate-bench")]
        WatershedSolver::ProductionAuto => GraphSession::new_object_marker_out_of_core(
            graph, input, output, descriptor, source, sink, options,
        )?,
        WatershedSolver::Jacobi => {
            GraphSession::new_object_marker_out_of_core_paged_baseline_for_bench(
                graph, input, output, descriptor, source, sink, options,
            )?
        }
        WatershedSolver::LayeredFrontier => {
            GraphSession::new_object_marker_out_of_core_frontier_candidate(
                graph, input, output, descriptor, source, sink, options,
            )?
        }
        #[cfg(feature = "resident-candidate-bench")]
        WatershedSolver::ResidentJacobi {
            repeat_group_chunks,
            temporal_steps,
        } => GraphSession::new_object_marker_out_of_core_resident_candidate_with_temporal_block(
            graph,
            input,
            output,
            descriptor,
            source,
            sink,
            options,
            repeat_group_chunks,
            temporal_steps,
        )?,
        #[cfg(feature = "full-frame-hybrid-candidate-bench")]
        WatershedSolver::FullFrameHybrid => {
            GraphSession::new_object_marker_out_of_core_full_frame_hybrid_candidate_for_test(
                graph, input, output, descriptor, source, sink, options,
            )?
        }
    };
    #[cfg(not(feature = "frontier-candidate-bench"))]
    let mut session = GraphSession::new_object_marker_out_of_core(
        graph, input, output, descriptor, source, sink, options,
    )?;
    let mut active_phase = None;
    #[cfg(feature = "full-frame-hybrid-candidate-bench")]
    let mut full_frame_candidate_fell_back = false;
    #[cfg(feature = "full-frame-hybrid-candidate-bench")]
    let mut auto_route_saw_distance = false;
    #[cfg(feature = "full-frame-hybrid-candidate-bench")]
    let mut auto_route_saw_watershed = false;
    let mut phase_start = Instant::now();
    loop {
        match session.poll_object_marker_out_of_core()? {
            Some(ObjectMarkerOutOfCoreEvent::Progress { phase, .. }) => {
                #[cfg(feature = "full-frame-hybrid-candidate-bench")]
                if matches!(solver, WatershedSolver::FullFrameHybrid)
                    && phase == motionforge::graph::ObjectMarkerOutOfCorePhase::Distance
                {
                    full_frame_candidate_fell_back = true;
                }
                #[cfg(feature = "full-frame-hybrid-candidate-bench")]
                if matches!(solver, WatershedSolver::ProductionAuto) {
                    auto_route_saw_distance |=
                        phase == motionforge::graph::ObjectMarkerOutOfCorePhase::Distance;
                    auto_route_saw_watershed |=
                        phase == motionforge::graph::ObjectMarkerOutOfCorePhase::Watershed;
                }
                if active_phase != Some(phase) {
                    if let Some(previous_phase) = active_phase
                        && trace_stages
                    {
                        println!(
                            "ooc_stage phase={previous_phase:?} elapsed_ms={:.3}",
                            phase_start.elapsed().as_secs_f64() * 1000.0
                        );
                    }
                    active_phase = Some(phase);
                    phase_start = Instant::now();
                }
            }
            Some(ObjectMarkerOutOfCoreEvent::Complete { .. }) => {
                if trace_stages && let Some(phase) = active_phase {
                    println!(
                        "ooc_stage phase={phase:?} elapsed_ms={:.3}",
                        phase_start.elapsed().as_secs_f64() * 1000.0
                    );
                }
                break;
            }
            None => {}
        }
        thread::sleep(Duration::from_micros(100));
    }
    #[cfg(feature = "full-frame-hybrid-candidate-bench")]
    if matches!(solver, WatershedSolver::FullFrameHybrid) && full_frame_candidate_fell_back {
        return Err("full-frame hybrid candidate silently fell back to OOC".into());
    }
    #[cfg(feature = "full-frame-hybrid-candidate-bench")]
    #[cfg(feature = "full-frame-hybrid-candidate-bench")]
    let auto_route = if matches!(solver, WatershedSolver::ProductionAuto) {
        let route = if auto_route_saw_distance {
            "existing_ooc_fallback"
        } else if auto_route_saw_watershed {
            "full_frame_hybrid"
        } else {
            "unobserved"
        };
        println!("production_auto_route={route}");
        Some(route)
    } else {
        None
    };
    let elapsed = start.elapsed();
    let sampled_rss = rss_sampler.map(ResidentRssSampler::finish).transpose()?;
    let resources = ProcessResourceSnapshot::capture()?.delta(resources_before);
    let state = sink_state.lock().map_err(|_| "sink state poisoned")?;
    let labels = state
        .labels
        .clone()
        .ok_or("OOC transaction did not commit labels")?;
    let mut rings = state
        .rings
        .clone()
        .into_iter()
        .map(ring_key_stitched)
        .collect::<Vec<_>>();
    rings.sort();
    Ok(TimedResult {
        elapsed,
        labels,
        rings,
        estimate: Estimate {
            scratch_bytes: estimate.scratch_bytes,
            host_bytes: estimate.host_bytes,
            gpu_bytes: estimate.gpu_bytes,
            transfer_staging_bytes: estimate.transfer_staging_bytes,
            contour_scratch_bytes: estimate.contour_scratch_bytes,
            contour_result_bytes: estimate.contour_result_bytes,
        },
        resources,
        scratch_io_read_bytes: scratch_io_counts
            .as_ref()
            .map_or(0, |counts| counts.bytes_read()),
        scratch_io_written_bytes: scratch_io_counts
            .as_ref()
            .map_or(0, |counts| counts.bytes_written()),
        sampled_rss,
        #[cfg(feature = "full-frame-hybrid-candidate-bench")]
        auto_route,
    })
}

struct PageSizeAbSettings {
    width: u32,
    height: u32,
    include_contours: bool,
    trace_stages: bool,
    warmups: usize,
    samples: usize,
}

struct SourcePageSizeAbSettings {
    width: u32,
    height: u32,
    include_contours: bool,
    trace_stages: bool,
    warmups: usize,
    samples: usize,
    candidate_width: u32,
    candidate_height: u32,
}

fn run_source_page_size_ab_case(
    case: &str,
    input_path: &Path,
    scratch_root: &Path,
    settings: SourcePageSizeAbSettings,
) -> Result<(), Box<dyn Error>> {
    let SourcePageSizeAbSettings {
        width,
        height,
        include_contours,
        trace_stages,
        warmups,
        samples,
        candidate_width,
        candidate_height,
    } = settings;
    let shapes = source_page_size_variants(width, height, candidate_width, candidate_height)
        .ok_or("source-page-size A/B needs distinct effective page extents")?;
    let directories = [
        scratch_root.join("source-128"),
        scratch_root.join("source-candidate"),
    ];
    for directory in &directories {
        fs::create_dir_all(directory)?;
    }
    let mut timings = [Vec::with_capacity(samples), Vec::with_capacity(samples)];
    let mut ratios = Vec::with_capacity(samples);
    let mut estimates = [None, None];
    for iteration in 0..warmups + samples {
        let order = if iteration % 2 == 0 { [0, 1] } else { [1, 0] };
        let mut results: [Option<TimedResult>; 2] = [None, None];
        for variant in order {
            results[variant] = Some(run_ooc(
                input_path,
                &directories[variant],
                width,
                height,
                include_contours,
                trace_stages,
                OocRunMode {
                    page_shape: None,
                    source_page_shape: shapes[variant],
                    solver: WatershedSolver::Jacobi,
                },
            )?);
        }
        let results = results.map(|result| result.expect("both source-page variants ran"));
        if results[0].labels != results[1].labels {
            return Err(format!("{case} source-page labels differ on pair {iteration}").into());
        }
        if results[0].rings != results[1].rings {
            return Err(
                format!("{case} source-page contour rings differ on pair {iteration}").into(),
            );
        }
        for variant in 0..2 {
            if let Some(expected) = estimates[variant]
                && expected != results[variant].estimate
            {
                return Err(format!("{case} source-page {variant} estimate changed").into());
            }
            estimates[variant] = Some(results[variant].estimate);
        }
        if iteration >= warmups {
            timings[0].push(results[0].elapsed);
            timings[1].push(results[1].elapsed);
            ratios.push(results[1].elapsed.as_secs_f64() / results[0].elapsed.as_secs_f64());
        }
    }
    println!(
        "case={case} extent={width}x{height} source_page_size_ab=true exact_labels=true exact_rings=true contours={include_contours} pairs={samples} source_128={}x{} source_candidate={}x{} source_128_estimate={:?} source_candidate_estimate={:?}",
        shapes[0].width,
        shapes[0].height,
        shapes[1].width,
        shapes[1].height,
        estimates[0],
        estimates[1]
    );
    report("source_page_128", &timings[0]);
    report("source_page_candidate", &timings[1]);
    report_ratio("paired_source_candidate_over_128_ratio", &ratios);
    Ok(())
}

fn run_page_size_ab_case(
    case: &str,
    input_path: &Path,
    scratch_root: &Path,
    settings: PageSizeAbSettings,
) -> Result<(), Box<dyn Error>> {
    let PageSizeAbSettings {
        width,
        height,
        include_contours,
        trace_stages,
        warmups,
        samples,
    } = settings;
    let shapes = [
        ObjectMarkerWatershedPageShape::new(1024, 1024),
        ObjectMarkerWatershedPageShape::new(2048, 2048),
    ];
    let resolved_shapes = shapes.map(|shape| {
        ObjectMarkerWatershedPageShape::new(
            width.min(shape.width).max(16),
            height.min(shape.height).max(16),
        )
    });
    if resolved_shapes[0] == resolved_shapes[1] {
        return Err(format!(
            "{case} page-size A/B resolves both variants to {}x{}; increase the frame extent",
            resolved_shapes[0].width, resolved_shapes[0].height
        )
        .into());
    }
    let directories = [
        scratch_root.join("page-1024"),
        scratch_root.join("page-2048"),
    ];
    for directory in &directories {
        fs::create_dir_all(directory)?;
    }
    let mut timings = [Vec::with_capacity(samples), Vec::with_capacity(samples)];
    let mut ratios = Vec::with_capacity(samples);
    let mut estimates = [None, None];
    for iteration in 0..warmups + samples {
        let results = if iteration % 2 == 0 {
            [
                run_ooc(
                    input_path,
                    &directories[0],
                    width,
                    height,
                    include_contours,
                    trace_stages,
                    OocRunMode {
                        page_shape: Some(resolved_shapes[0]),
                        source_page_shape: SourcePageShape::new(PAGE_WIDTH, PAGE_HEIGHT),
                        solver: WatershedSolver::Jacobi,
                    },
                )?,
                run_ooc(
                    input_path,
                    &directories[1],
                    width,
                    height,
                    include_contours,
                    trace_stages,
                    OocRunMode {
                        page_shape: Some(resolved_shapes[1]),
                        source_page_shape: SourcePageShape::new(PAGE_WIDTH, PAGE_HEIGHT),
                        solver: WatershedSolver::Jacobi,
                    },
                )?,
            ]
        } else {
            let second = run_ooc(
                input_path,
                &directories[1],
                width,
                height,
                include_contours,
                trace_stages,
                OocRunMode {
                    page_shape: Some(resolved_shapes[1]),
                    source_page_shape: SourcePageShape::new(PAGE_WIDTH, PAGE_HEIGHT),
                    solver: WatershedSolver::Jacobi,
                },
            )?;
            let first = run_ooc(
                input_path,
                &directories[0],
                width,
                height,
                include_contours,
                trace_stages,
                OocRunMode {
                    page_shape: Some(resolved_shapes[0]),
                    source_page_shape: SourcePageShape::new(PAGE_WIDTH, PAGE_HEIGHT),
                    solver: WatershedSolver::Jacobi,
                },
            )?;
            [first, second]
        };
        if results[0].labels != results[1].labels {
            return Err(format!("{case} page-size labels differ on pair {iteration}").into());
        }
        if results[0].rings != results[1].rings {
            return Err(
                format!("{case} page-size contour rings differ on pair {iteration}").into(),
            );
        }
        for variant in 0..2 {
            if let Some(expected) = estimates[variant]
                && expected != results[variant].estimate
            {
                return Err(format!("{case} page-size {variant} estimate changed").into());
            }
            estimates[variant] = Some(results[variant].estimate);
        }
        if iteration >= warmups {
            timings[0].push(results[0].elapsed);
            timings[1].push(results[1].elapsed);
            ratios.push(results[1].elapsed.as_secs_f64() / results[0].elapsed.as_secs_f64());
        }
    }
    println!(
        "case={case} extent={width}x{height} page_size_ab=true exact_labels=true exact_rings=true contours={include_contours} pairs={samples} page_1024={}x{} page_2048={}x{} page_1024_estimate={:?} page_2048_estimate={:?}",
        resolved_shapes[0].width,
        resolved_shapes[0].height,
        resolved_shapes[1].width,
        resolved_shapes[1].height,
        estimates[0],
        estimates[1]
    );
    report("watershed_page_1024", &timings[0]);
    report("watershed_page_2048", &timings[1]);
    report_ratio("paired_page_2048_over_1024_ratio", &ratios);
    Ok(())
}

#[cfg(feature = "frontier-candidate-bench")]
struct FrontierAbSettings {
    width: u32,
    height: u32,
    include_contours: bool,
    trace_stages: bool,
    warmups: usize,
    samples: usize,
    page_shape: ObjectMarkerWatershedPageShape,
}

#[cfg(feature = "frontier-candidate-bench")]
fn run_frontier_ab_case(
    case: &str,
    input_path: &Path,
    scratch_root: &Path,
    settings: FrontierAbSettings,
) -> Result<(), Box<dyn Error>> {
    let FrontierAbSettings {
        width,
        height,
        include_contours,
        trace_stages,
        warmups,
        samples,
        page_shape,
    } = settings;
    let directories = [scratch_root.join("jacobi"), scratch_root.join("frontier")];
    for directory in &directories {
        fs::create_dir_all(directory)?;
    }
    let solvers = [WatershedSolver::Jacobi, WatershedSolver::LayeredFrontier];
    let mut timings = [Vec::with_capacity(samples), Vec::with_capacity(samples)];
    let mut ratios = Vec::with_capacity(samples);
    let mut estimates = [None, None];
    for iteration in 0..warmups + samples {
        let order = if iteration % 2 == 0 { [0, 1] } else { [1, 0] };
        let mut results: [Option<TimedResult>; 2] = [None, None];
        for variant in order {
            results[variant] = Some(run_ooc(
                input_path,
                &directories[variant],
                width,
                height,
                include_contours,
                trace_stages,
                OocRunMode {
                    page_shape: Some(page_shape),
                    source_page_shape: SourcePageShape::new(PAGE_WIDTH, PAGE_HEIGHT),
                    solver: solvers[variant],
                },
            )?);
        }
        let results = results.map(|result| result.expect("both solvers ran"));
        if results[0].labels != results[1].labels {
            return Err(format!("{case} Jacobi/frontier labels differ on pair {iteration}").into());
        }
        if results[0].rings != results[1].rings {
            return Err(
                format!("{case} Jacobi/frontier contour rings differ on pair {iteration}").into(),
            );
        }
        for variant in 0..2 {
            if let Some(expected) = estimates[variant]
                && expected != results[variant].estimate
            {
                return Err(format!("{case} solver {variant} estimate changed").into());
            }
            estimates[variant] = Some(results[variant].estimate);
        }
        if iteration >= warmups {
            timings[0].push(results[0].elapsed);
            timings[1].push(results[1].elapsed);
            ratios.push(results[1].elapsed.as_secs_f64() / results[0].elapsed.as_secs_f64());
        }
    }
    println!(
        "case={case} extent={width}x{height} frontier_ab=true exact_labels=true exact_rings=true contours={include_contours} pairs={samples} watershed_page={}x{} jacobi_estimate={:?} frontier_estimate={:?} timing_scope=end_to_end_ooc_session",
        page_shape.width, page_shape.height, estimates[0], estimates[1]
    );
    report("watershed_jacobi", &timings[0]);
    report("watershed_layered_frontier", &timings[1]);
    report_ratio("paired_frontier_over_jacobi_ratio", &ratios);
    Ok(())
}

#[cfg(feature = "full-frame-hybrid-candidate-bench")]
struct FullFrameHybridAbSettings<'a> {
    case: &'a str,
    input_path: &'a Path,
    scratch_root: &'a Path,
    width: u32,
    height: u32,
    include_contours: bool,
    trace_stages: bool,
    warmups: usize,
    samples: usize,
    source_page_shape: SourcePageShape,
    page_shape: ObjectMarkerWatershedPageShape,
    compare_auto_route: bool,
}

#[cfg(feature = "full-frame-hybrid-candidate-bench")]
fn expected_full_frame_auto_route(
    case: &str,
    width: u32,
    height: u32,
    source_page_shape: SourcePageShape,
    watershed_page_shape: ObjectMarkerWatershedPageShape,
) -> &'static str {
    let source_128 = source_page_shape == SourcePageShape::new(128, 128);
    let source_480 = source_page_shape == SourcePageShape::new(480, 64);
    let is_sparse_or_checkerboard = matches!(case, "sparse" | "checkerboard");
    let is_dense_or_fragmented = matches!(case, "dense" | "fragmented");
    let admitted = match (width, height) {
        (1920, 1080) => {
            watershed_page_shape == ObjectMarkerWatershedPageShape::new(1920, 1080)
                && source_480
                && (is_sparse_or_checkerboard || is_dense_or_fragmented)
        }
        (3840, 2160) => {
            watershed_page_shape == ObjectMarkerWatershedPageShape::new(2048, 2048)
                && ((is_sparse_or_checkerboard && (source_128 || source_480))
                    || (is_dense_or_fragmented && source_480))
        }
        _ => false,
    };
    if admitted {
        "full_frame_hybrid"
    } else {
        "existing_ooc_fallback"
    }
}

#[cfg(feature = "full-frame-hybrid-candidate-bench")]
fn run_full_frame_hybrid_ab_case(
    settings: FullFrameHybridAbSettings<'_>,
) -> Result<(), Box<dyn Error>> {
    let FullFrameHybridAbSettings {
        case,
        input_path,
        scratch_root,
        width,
        height,
        include_contours,
        trace_stages,
        warmups,
        samples,
        source_page_shape,
        page_shape,
        compare_auto_route,
    } = settings;
    let directories = [
        scratch_root.join("ooc-jacobi"),
        scratch_root.join("full-frame-hybrid"),
    ];
    for directory in &directories {
        fs::create_dir_all(directory)?;
    }
    let (solvers, names) = if compare_auto_route {
        (
            [
                WatershedSolver::ProductionAutoBaseline,
                WatershedSolver::ProductionAuto,
            ],
            ["production_auto_baseline", "production_auto"],
        )
    } else {
        (
            [
                WatershedSolver::ProductionAuto,
                WatershedSolver::FullFrameHybrid,
            ],
            ["production_auto", "forced_full_frame_hybrid"],
        )
    };
    let mut timings = [Vec::with_capacity(samples), Vec::with_capacity(samples)];
    let mut ratios = Vec::with_capacity(samples);
    let mut estimates = [None, None];
    let mut resource_observations: [Option<TimedResult>; 2] = [None, None];
    for iteration in 0..warmups + samples {
        let order = if iteration % 2 == 0 { [0, 1] } else { [1, 0] };
        let mut results: [Option<TimedResult>; 2] = [None, None];
        for variant in order {
            eprintln!(
                "full_frame_hybrid_ab_pair={iteration} variant={}",
                names[variant]
            );
            results[variant] = Some(
                run_ooc(
                    input_path,
                    &directories[variant],
                    width,
                    height,
                    include_contours,
                    trace_stages,
                    OocRunMode {
                        page_shape: Some(page_shape),
                        source_page_shape,
                        solver: solvers[variant],
                    },
                )
                .map_err(|error| {
                    std::io::Error::other(format!(
                        "{case} full-frame hybrid A/B pair {iteration} {} failed: {error}",
                        names[variant]
                    ))
                })?,
            );
        }
        let results = results.map(|result| result.expect("both routes ran"));
        if compare_auto_route {
            if results[0].auto_route.is_some() {
                return Err(format!(
                    "{case} historical production baseline unexpectedly reported an auto route"
                )
                .into());
            }
            let expected_route =
                expected_full_frame_auto_route(case, width, height, source_page_shape, page_shape);
            if results[1].auto_route != Some(expected_route) {
                return Err(format!(
                    "{case} expected production auto route {expected_route}, observed {:?}",
                    results[1].auto_route
                )
                .into());
            }
        }
        if results[0].labels != results[1].labels {
            return Err(
                format!("{case} high-level hybrid labels differ on pair {iteration}").into(),
            );
        }
        if results[0].rings != results[1].rings {
            return Err(format!(
                "{case} high-level hybrid contour rings differ on pair {iteration}"
            )
            .into());
        }
        for variant in 0..2 {
            if let Some(expected) = estimates[variant]
                && expected != results[variant].estimate
            {
                return Err(format!("{case} route {variant} estimate changed").into());
            }
            estimates[variant] = Some(results[variant].estimate);
            if results[variant].sampled_rss.is_some() {
                resource_observations[variant] = Some(results[variant].clone());
            }
        }
        if iteration >= warmups {
            timings[0].push(results[0].elapsed);
            timings[1].push(results[1].elapsed);
            ratios.push(results[1].elapsed.as_secs_f64() / results[0].elapsed.as_secs_f64());
        }
    }
    println!(
        "case={case} extent={width}x{height} full_frame_hybrid_ab=true auto_route_ab={compare_auto_route} contours={include_contours} pairs={samples} source_page={}x{} watershed_page={}x{} exact_labels=true exact_rings=true timing_scope=end_to_end_graph_session",
        source_page_shape.width, source_page_shape.height, page_shape.width, page_shape.height
    );
    report(names[0], &timings[0]);
    report(names[1], &timings[1]);
    report_ratio("paired_route_1_over_route_0_ratio", &ratios);
    for (variant, name) in names.into_iter().enumerate() {
        if let Some(result) = &resource_observations[variant] {
            let rss = result.sampled_rss.expect("resource sample checked");
            println!(
                "case={case} variant={name} resource_observation=true rss_baseline_bytes={} rss_peak_bytes={} rss_growth_bytes={} process_max_rss_bytes={} process_read_blocks={} process_write_blocks={} scratch_read_bytes={} scratch_written_bytes={} estimate={:?}",
                rss.baseline_bytes,
                rss.peak_bytes,
                rss.growth_bytes,
                result.resources.max_rss_bytes,
                result.resources.read_blocks,
                result.resources.write_blocks,
                result.scratch_io_read_bytes,
                result.scratch_io_written_bytes,
                result.estimate
            );
        }
    }
    Ok(())
}

#[cfg(feature = "resident-candidate-bench")]
struct ResidentAbSettings {
    width: u32,
    height: u32,
    include_contours: bool,
    trace_stages: bool,
    warmups: usize,
    samples: usize,
    repeat_group_chunks: u32,
    temporal_ab: bool,
    group_ab: bool,
    page_shape: ObjectMarkerWatershedPageShape,
}

#[cfg(feature = "resident-candidate-bench")]
fn run_resident_ab_case(
    case: &str,
    input_path: &Path,
    scratch_root: &Path,
    settings: ResidentAbSettings,
) -> Result<(), Box<dyn Error>> {
    let ResidentAbSettings {
        width,
        height,
        include_contours,
        trace_stages,
        warmups,
        samples,
        repeat_group_chunks,
        temporal_ab,
        group_ab,
        page_shape,
    } = settings;
    let directories = if group_ab {
        [
            scratch_root.join("resident-group-1"),
            scratch_root.join("resident-group-4"),
        ]
    } else if temporal_ab {
        [
            scratch_root.join("resident-k1"),
            scratch_root.join("resident-k2"),
        ]
    } else {
        [
            scratch_root.join("paged-jacobi"),
            scratch_root.join("resident-jacobi"),
        ]
    };
    let variant_names = if group_ab {
        ["resident_group_1", "resident_group_4"]
    } else if temporal_ab {
        ["resident_k1", "resident_k2"]
    } else {
        ["paged_jacobi", "resident_jacobi"]
    };
    for directory in &directories {
        fs::create_dir_all(directory)?;
    }
    let solvers = if group_ab {
        [
            WatershedSolver::ResidentJacobi {
                repeat_group_chunks: 1,
                temporal_steps: 1,
            },
            WatershedSolver::ResidentJacobi {
                repeat_group_chunks: 4,
                temporal_steps: 1,
            },
        ]
    } else if temporal_ab {
        [
            WatershedSolver::ResidentJacobi {
                repeat_group_chunks,
                temporal_steps: 1,
            },
            WatershedSolver::ResidentJacobi {
                repeat_group_chunks,
                temporal_steps: 2,
            },
        ]
    } else {
        [
            WatershedSolver::Jacobi,
            WatershedSolver::ResidentJacobi {
                repeat_group_chunks,
                temporal_steps: 1,
            },
        ]
    };
    let mut timings = [Vec::with_capacity(samples), Vec::with_capacity(samples)];
    let mut ratios = Vec::with_capacity(samples);
    let mut estimates = [None, None];
    let mut resource_observations: [Option<ResourceObservation>; 2] = [None, None];
    for iteration in 0..warmups + samples {
        let order = if iteration % 2 == 0 { [0, 1] } else { [1, 0] };
        let mut results: [Option<TimedResult>; 2] = [None, None];
        for variant in order {
            eprintln!(
                "resident_ab_pair={iteration} variant={}",
                variant_names[variant]
            );
            results[variant] = Some(
                run_ooc(
                    input_path,
                    &directories[variant],
                    width,
                    height,
                    include_contours,
                    trace_stages,
                    OocRunMode {
                        page_shape: Some(page_shape),
                        source_page_shape: ordinary_source_page_shape
                            .unwrap_or(SourcePageShape::new(PAGE_WIDTH, PAGE_HEIGHT)),
                        solver: solvers[variant],
                    },
                )
                .map_err(|error| {
                    std::io::Error::other(format!(
                        "{case} resident A/B pair {iteration} {} failed: {error}",
                        variant_names[variant]
                    ))
                })?,
            );
        }
        let results = results.map(|result| result.expect("both solvers ran"));
        for variant in 0..2 {
            if let Some(sample) = results[variant].sampled_rss {
                resource_observations[variant] = Some((
                    sample.baseline_bytes,
                    sample.peak_bytes,
                    sample.growth_bytes,
                    results[variant].resources.max_rss_bytes,
                    results[variant].resources.read_blocks,
                    results[variant].resources.write_blocks,
                    results[variant].scratch_io_read_bytes,
                    results[variant].scratch_io_written_bytes,
                ));
            }
        }
        if results[0].labels != results[1].labels {
            return Err(format!("{case} A/B labels differ on pair {iteration}").into());
        }
        if results[0].rings != results[1].rings {
            return Err(format!("{case} A/B contour rings differ on pair {iteration}").into());
        }
        for variant in 0..2 {
            if let Some(expected) = estimates[variant]
                && expected != results[variant].estimate
            {
                return Err(format!("{case} solver {variant} estimate changed").into());
            }
            estimates[variant] = Some(results[variant].estimate);
        }
        if iteration >= warmups {
            timings[0].push(results[0].elapsed);
            timings[1].push(results[1].elapsed);
            ratios.push(results[1].elapsed.as_secs_f64() / results[0].elapsed.as_secs_f64());
        }
    }
    println!(
        "case={case} extent={width}x{height} resident_jacobi_ab=true temporal_ab={temporal_ab} group_ab={group_ab} repeat_group_chunks={repeat_group_chunks} exact_labels=true rings_compared={include_contours} contours={include_contours} pairs={samples} watershed_page={}x{} baseline_estimate={:?} candidate_estimate={:?} timing_scope=end_to_end_ooc_session",
        page_shape.width, page_shape.height, estimates[0], estimates[1]
    );
    report(
        if group_ab {
            "watershed_resident_group_1"
        } else if temporal_ab {
            "watershed_resident_k1"
        } else {
            "watershed_paged_jacobi"
        },
        &timings[0],
    );
    report(
        if group_ab {
            "watershed_resident_group_4"
        } else if temporal_ab {
            "watershed_resident_k2"
        } else {
            "watershed_gpu_resident_jacobi"
        },
        &timings[1],
    );
    report_ratio(
        if group_ab {
            "paired_group_4_over_group_1_ratio"
        } else if temporal_ab {
            "paired_k2_over_k1_ratio"
        } else {
            "paired_resident_over_paged_ratio"
        },
        &ratios,
    );
    if env_bool("MOTIONFORGE_OBJECT_MARKER_OOC_RESOURCE_SAMPLE", false)? {
        for (name, observation) in [
            (
                if temporal_ab {
                    "resident_k1"
                } else {
                    "paged_jacobi"
                },
                resource_observations[0],
            ),
            (
                if temporal_ab {
                    "resident_k2"
                } else {
                    "resident_jacobi"
                },
                resource_observations[1],
            ),
        ] {
            let (
                baseline,
                peak,
                growth,
                max_rss,
                read_blocks,
                write_blocks,
                scratch_read,
                scratch_write,
            ) = observation.ok_or("resource sampling completed without an RSS sample")?;
            println!(
                "case={case} variant={name} resource_observation=true sampled_rss_baseline_bytes={baseline} sampled_rss_peak_bytes={peak} sampled_rss_growth_bytes={growth} process_max_rss_high_water_bytes={max_rss} process_read_blocks_delta={read_blocks} process_write_blocks_delta={write_blocks} scratch_io_read_bytes={scratch_read} scratch_io_written_bytes={scratch_write}"
            );
        }
    }
    Ok(())
}

#[cfg(feature = "resident-candidate-bench")]
struct ResidentGroupSweepSettings {
    width: u32,
    height: u32,
    include_contours: bool,
    warmups: usize,
    samples: usize,
    page_shape: ObjectMarkerWatershedPageShape,
}

#[cfg(feature = "resident-candidate-bench")]
fn run_resident_group_sweep_case(
    case: &str,
    input_path: &Path,
    scratch_root: &Path,
    settings: ResidentGroupSweepSettings,
) -> Result<(), Box<dyn Error>> {
    const ORDERS: [[usize; 4]; 4] = [[0, 1, 2, 3], [1, 3, 0, 2], [2, 0, 3, 1], [3, 2, 1, 0]];
    let ResidentGroupSweepSettings {
        width,
        height,
        include_contours,
        warmups,
        samples,
        page_shape,
    } = settings;
    let directories = [
        scratch_root.join("paged-jacobi"),
        scratch_root.join("resident-jacobi-group-1"),
        scratch_root.join("resident-jacobi-group-2"),
        scratch_root.join("resident-jacobi-group-4"),
    ];
    for directory in &directories {
        fs::create_dir_all(directory)?;
    }
    let solvers = [
        WatershedSolver::Jacobi,
        WatershedSolver::ResidentJacobi {
            repeat_group_chunks: 1,
            temporal_steps: 1,
        },
        WatershedSolver::ResidentJacobi {
            repeat_group_chunks: 2,
            temporal_steps: 1,
        },
        WatershedSolver::ResidentJacobi {
            repeat_group_chunks: 4,
            temporal_steps: 1,
        },
    ];
    let mut timings: [Vec<Duration>; 4] = std::array::from_fn(|_| Vec::with_capacity(samples));
    let mut ratios: [Vec<f64>; 3] = std::array::from_fn(|_| Vec::with_capacity(samples));
    let mut estimates: [Option<Estimate>; 4] = [None; 4];

    for iteration in 0..warmups + samples {
        let order = ORDERS[iteration % ORDERS.len()];
        let mut results: [Option<TimedResult>; 4] = std::array::from_fn(|_| None);
        for variant in order {
            results[variant] = Some(run_ooc(
                input_path,
                &directories[variant],
                width,
                height,
                include_contours,
                false,
                OocRunMode {
                    page_shape: Some(page_shape),
                    source_page_shape: SourcePageShape::new(PAGE_WIDTH, PAGE_HEIGHT),
                    solver: solvers[variant],
                },
            )?);
        }
        let results = results.map(|result| result.expect("all resident group variants ran"));
        for variant in 1..4 {
            if results[variant].labels != results[0].labels {
                return Err(format!(
                    "{case} repeat group {} labels differ from paged Jacobi on cycle {iteration}",
                    [1, 2, 4][variant - 1]
                )
                .into());
            }
            if results[variant].rings != results[0].rings {
                return Err(format!(
                    "{case} repeat group {} contour rings differ from paged Jacobi on cycle {iteration}",
                    [1, 2, 4][variant - 1]
                )
                .into());
            }
        }
        for variant in 0..4 {
            if let Some(expected) = estimates[variant]
                && expected != results[variant].estimate
            {
                return Err(format!("{case} solver {variant} estimate changed").into());
            }
            estimates[variant] = Some(results[variant].estimate);
        }
        if iteration >= warmups {
            for variant in 0..4 {
                timings[variant].push(results[variant].elapsed);
            }
            for group_index in 0..3 {
                ratios[group_index].push(
                    results[group_index + 1].elapsed.as_secs_f64()
                        / results[0].elapsed.as_secs_f64(),
                );
            }
        }
    }

    println!(
        "case={case} extent={width}x{height} resident_group_sweep=true exact_labels=true rings_compared={include_contours} contours={include_contours} cycles={samples} order=counterbalanced watershed_page={}x{} estimates={estimates:?} timing_scope=end_to_end_ooc_session",
        page_shape.width, page_shape.height
    );
    report("watershed_paged_jacobi", &timings[0]);
    for variant in 1..4 {
        report(
            &format!(
                "watershed_gpu_resident_jacobi_group_{}",
                [1, 2, 4][variant - 1]
            ),
            &timings[variant],
        );
        report_ratio(
            &format!("paired_group_{}_over_paged_ratio", [1, 2, 4][variant - 1]),
            &ratios[variant - 1],
        );
    }
    Ok(())
}

struct FilePageSource {
    file: File,
    width: u32,
}

impl FilePageSource {
    fn open(path: &Path, width: u32) -> Result<Self, Box<dyn Error>> {
        Ok(Self {
            file: File::open(path)?,
            width,
        })
    }
}

impl ObjectMarkerOutOfCorePageSource for FilePageSource {
    fn read_page(
        &mut self,
        _page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        destination: &mut [u8],
        _cancellation: &CancellationToken,
    ) -> std::io::Result<usize> {
        let row_bytes = extent[0] as usize * 4;
        if destination.len() != row_bytes * extent[1] as usize {
            return Err(std::io::Error::other("page buffer length mismatch"));
        }
        for row in 0..extent[1] {
            let pixel_offset =
                u64::from(origin[1] + row) * u64::from(self.width) + u64::from(origin[0]);
            self.file.seek(SeekFrom::Start(pixel_offset * 4))?;
            self.file.read_exact(
                &mut destination[row as usize * row_bytes..(row as usize + 1) * row_bytes],
            )?;
        }
        Ok(destination.len())
    }
}

#[derive(Default)]
struct SinkOutput {
    width: u32,
    labels: Option<Vec<u32>>,
    rings: Vec<StitchedContourRing>,
    staged: Option<Vec<u32>>,
    staged_rings: Vec<StitchedContourRing>,
}
struct MemorySink(Arc<Mutex<SinkOutput>>);

impl ObjectMarkerOutOfCoreResultSink for MemorySink {
    fn begin(&mut self, extent: Extent, _expected_label_pages: u64) -> std::io::Result<()> {
        let mut state = self
            .0
            .lock()
            .map_err(|_| std::io::Error::other("sink state poisoned"))?;
        state.width = extent.width;
        state.staged = Some(vec![
            u32::MAX;
            extent.width as usize * extent.height as usize
        ]);
        state.staged_rings.clear();
        Ok(())
    }
    fn write_label_page(
        &mut self,
        _page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        labels: &[u32],
        _cancellation: &CancellationToken,
    ) -> std::io::Result<()> {
        let mut state = self
            .0
            .lock()
            .map_err(|_| std::io::Error::other("sink state poisoned"))?;
        let width = state.width as usize;
        let target = state
            .staged
            .as_mut()
            .ok_or_else(|| std::io::Error::other("sink transaction not begun"))?;
        for y in 0..extent[1] as usize {
            for x in 0..extent[0] as usize {
                target[(origin[1] as usize + y) * width + origin[0] as usize + x] =
                    labels[y * extent[0] as usize + x];
            }
        }
        Ok(())
    }
    fn write_contour_ring(
        &mut self,
        ring: StitchedContourRing,
        _cancellation: &CancellationToken,
    ) -> std::io::Result<()> {
        self.0
            .lock()
            .map_err(|_| std::io::Error::other("sink state poisoned"))?
            .staged_rings
            .push(ring);
        Ok(())
    }
    fn commit(&mut self) -> std::io::Result<()> {
        let mut state = self
            .0
            .lock()
            .map_err(|_| std::io::Error::other("sink state poisoned"))?;
        state.labels = state.staged.take();
        state.rings = std::mem::take(&mut state.staged_rings);
        Ok(())
    }
    fn abort(&mut self) -> std::io::Result<()> {
        let mut state = self
            .0
            .lock()
            .map_err(|_| std::io::Error::other("sink state poisoned"))?;
        state.staged = None;
        state.staged_rings.clear();
        Ok(())
    }
}

fn graph(
    width: u32,
    height: u32,
    _pixels: &[u8],
    include_contours: bool,
) -> Result<
    (
        RenderGraph,
        (
            motionforge::TextureId,
            motionforge::graph::ObjectMarkerOutput,
        ),
    ),
    Box<dyn Error>,
> {
    let mut graph = RenderGraph::new();
    let input = graph.import_texture(TextureDesc::rgba8_2d(
        width,
        height,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    ))?;
    let output = graph.attach(ObjectMarkerNode::with_config(
        input,
        ObjectMarkerConfig {
            include_contours,
            ..ObjectMarkerConfig::default()
        },
    ))?;
    Ok((graph, (input, output)))
}

fn env_bool(name: &str, default: bool) -> Result<bool, Box<dyn Error>> {
    match std::env::var(name) {
        Ok(value) if value == "1" || value.eq_ignore_ascii_case("true") => Ok(true),
        Ok(value) if value == "0" || value.eq_ignore_ascii_case("false") => Ok(false),
        Ok(value) => Err(format!("{name} must be true, false, 1, or 0; got {value}").into()),
        Err(std::env::VarError::NotPresent) => Ok(default),
        Err(error) => Err(error.into()),
    }
}

fn descriptor(width: u32, height: u32) -> FrameDesc {
    FrameDesc {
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
    }
}

fn fixture(pattern: &str, width: u32, height: u32) -> Vec<u8> {
    let mut bytes = vec![0_u8; width as usize * height as usize * 4];
    for y in 0..height {
        for x in 0..width {
            let inside = match pattern {
                "sparse" => [0.32_f32, 0.68].iter().any(|cx| {
                    let dx = x as f32 / width as f32 - cx;
                    let dy = y as f32 / height as f32 - 0.5;
                    dx * dx + dy * dy < 0.055_f32.powi(2)
                }),
                "dense" => {
                    x > width / 32
                        && y > height / 32
                        && x + width / 32 < width
                        && y + height / 32 < height
                }
                "fragmented" => {
                    let cell_width = (width / 12).max(8).min(width.max(1));
                    let cell_height = (height / 8).max(8).min(height.max(1));
                    !((x / cell_width + 2 * (y / cell_height)).is_multiple_of(3))
                }
                "checkerboard" => ((x / 8) + (y / 8)) % 2 == 0,
                "long_path" => serpentine_path(x, y, width, height),
                _ => false,
            };
            let value = if inside { 255 } else { 0 };
            let offset = (y as usize * width as usize + x as usize) * 4;
            bytes[offset..offset + 4].copy_from_slice(&[value, value, value, 255]);
        }
    }
    bytes
}

fn serpentine_path(x: u32, y: u32, width: u32, height: u32) -> bool {
    let band = 8_u32.min(width).min(height).max(1);
    let pitch = (band * 3).max(3);
    let lane = y / pitch;
    let lane_y = y % pitch;
    if lane_y < band && lane < height / pitch {
        return true;
    }
    let next_lane_y = (lane + 1) * pitch;
    if y >= lane * pitch && y < next_lane_y && lane < height / pitch {
        if lane.is_multiple_of(2) {
            return x < band;
        }
        return x + band >= width;
    }
    false
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BinaryMaskGeometry {
    foreground_pixels: usize,
    boundary_sides: usize,
}

#[cfg(test)]
fn binary_mask_geometry(
    rgba: &[u8],
    width: u32,
    height: u32,
) -> Result<BinaryMaskGeometry, &'static str> {
    let pixel_count = usize::try_from(u64::from(width) * u64::from(height))
        .map_err(|_| "pixel count overflow")?;
    if width == 0 || height == 0 || rgba.len() != pixel_count.saturating_mul(4) {
        return Err("RGBA fixture extent mismatch");
    }
    let width = width as usize;
    let height = height as usize;
    let is_foreground = |index: usize| rgba[index * 4] >= 128;
    let mut foreground_pixels = 0;
    let mut boundary_sides = 0;
    for index in 0..pixel_count {
        if !is_foreground(index) {
            continue;
        }
        foreground_pixels += 1;
        let x = index % width;
        let y = index / width;
        boundary_sides += usize::from(y == 0 || !is_foreground(index - width));
        boundary_sides += usize::from(x + 1 == width || !is_foreground(index + 1));
        boundary_sides += usize::from(y + 1 == height || !is_foreground(index + width));
        boundary_sides += usize::from(x == 0 || !is_foreground(index - 1));
    }
    Ok(BinaryMaskGeometry {
        foreground_pixels,
        boundary_sides,
    })
}

fn report(name: &str, samples: &[Duration]) {
    let values = samples
        .iter()
        .map(|duration| duration.as_secs_f64() * 1000.0)
        .collect::<Vec<_>>();
    report_values(name, values, "ms");
}

fn label_counts(labels: &[u32]) -> std::collections::BTreeMap<u32, usize> {
    let mut counts = std::collections::BTreeMap::new();
    for label in labels {
        *counts.entry(*label).or_insert(0) += 1;
    }
    counts
}

fn report_ratio(name: &str, samples: &[f64]) {
    report_values(name, samples.to_vec(), "ratio");
}

fn report_values(name: &str, mut values: Vec<f64>, unit: &str) {
    values.sort_by(f64::total_cmp);
    println!(
        "{name}: unit={unit} median={:.3} p95={:.3} raw={values:?}",
        percentile(&values, 0.5),
        percentile(&values, 0.95)
    );
}

fn percentile(values: &[f64], quantile: f64) -> f64 {
    values[((values.len() - 1) as f64 * quantile).round() as usize]
}
#[cfg(feature = "full-frame-hybrid-candidate-bench")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FullFrameResourceVariant {
    ProductionAutoBaseline,
    ProductionAuto,
}

#[cfg(feature = "full-frame-hybrid-candidate-bench")]
fn parse_full_frame_resource_variant(
    value: Option<String>,
) -> Result<Option<FullFrameResourceVariant>, Box<dyn Error>> {
    match value.as_deref() {
        None => Ok(None),
        Some("production_auto_baseline") => {
            Ok(Some(FullFrameResourceVariant::ProductionAutoBaseline))
        }
        Some("production_auto") => Ok(Some(FullFrameResourceVariant::ProductionAuto)),
        Some(other) => Err(format!(
            "unknown full-frame resource variant {other}; expected production_auto_baseline or production_auto"
        )
        .into()),
    }
}

#[cfg(feature = "full-frame-hybrid-candidate-bench")]
fn encode_exact_output_artifact(labels: &[u32], rings: &[RingKey]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(24 + labels.len() * 4);
    bytes.extend_from_slice(b"MFOOMR01");
    bytes.extend_from_slice(&(labels.len() as u64).to_le_bytes());
    for label in labels {
        bytes.extend_from_slice(&label.to_le_bytes());
    }
    bytes.extend_from_slice(&(rings.len() as u64).to_le_bytes());
    for ring in rings {
        bytes.extend_from_slice(&ring.area2.to_le_bytes());
        match ring.label {
            Some(label) => {
                bytes.push(1);
                bytes.extend_from_slice(&label.to_le_bytes());
            }
            None => {
                bytes.push(0);
                bytes.extend_from_slice(&0_u32.to_le_bytes());
            }
        }
        bytes.extend_from_slice(&(ring.vertices.len() as u64).to_le_bytes());
        for &(x, y) in &ring.vertices {
            bytes.extend_from_slice(&x.to_le_bytes());
            bytes.extend_from_slice(&y.to_le_bytes());
        }
    }
    bytes
}

fn temp_directory(prefix: &str) -> Result<PathBuf, Box<dyn Error>> {
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let path = std::env::temp_dir().join(format!("{prefix}-{}-{nonce}", std::process::id()));
    fs::create_dir_all(&path)?;
    Ok(path)
}
fn env_u32(name: &str, default: u32) -> Result<u32, Box<dyn Error>> {
    match std::env::var(name) {
        Ok(value) => Ok(value.parse()?),
        Err(std::env::VarError::NotPresent) => Ok(default),
        Err(error) => Err(error.into()),
    }
}

fn env_optional_u32(name: &str) -> Result<Option<u32>, Box<dyn Error>> {
    match std::env::var(name) {
        Ok(value) => Ok(Some(value.parse()?)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(error) => Err(Box::new(error)),
    }
}

fn configured_watershed_page_shape(
    width: u32,
    height: u32,
) -> Result<Option<ObjectMarkerWatershedPageShape>, Box<dyn Error>> {
    match (width, height) {
        (0, 0) => Ok(None),
        (16..=2048, 16..=2048) => Ok(Some(ObjectMarkerWatershedPageShape::new(width, height))),
        _ => Err("watershed page dimensions must both be zero or both be in 16..=2048".into()),
    }
}

fn selected_cases() -> Result<Vec<String>, Box<dyn Error>> {
    let configured = std::env::var("MOTIONFORGE_OBJECT_MARKER_OOC_CASES")
        .unwrap_or_else(|_| "sparse,dense,fragmented,checkerboard".to_owned());
    let cases = configured
        .split(',')
        .map(str::trim)
        .filter(|case| !case.is_empty())
        .map(str::to_owned)
        .collect::<Vec<_>>();
    if cases.is_empty()
        || cases.iter().any(|case| {
            !["sparse", "dense", "fragmented", "checkerboard", "long_path"].contains(&case.as_str())
        })
    {
        return Err(
            "OOC cases must be a comma-separated subset of sparse,dense,fragmented,checkerboard,long_path"
                .into(),
        );
    }
    Ok(cases)
}

fn env_usize(name: &str, default: usize) -> Result<usize, Box<dyn Error>> {
    match std::env::var(name) {
        Ok(value) => Ok(value.parse()?),
        Err(std::env::VarError::NotPresent) => Ok(default),
        Err(error) => Err(error.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::{
        Estimate, PAGE_HEIGHT, PAGE_WIDTH, ProcessResourceSnapshot, ResidentRssSampler,
        SourcePageShape, binary_mask_geometry, collect_sparse_label_edge_slots,
        configured_ordinary_source_page_shape, configured_resource_source_page_shape, estimate_max,
        fixture, resolve_ordinary_source_page_shape, source_page_size_variants, update_rss_peak,
    };
    #[cfg(feature = "full-frame-hybrid-candidate-bench")]
    use super::{
        FullFrameResourceVariant, ObjectMarkerWatershedPageShape, RingKey,
        encode_exact_output_artifact, parse_full_frame_resource_variant,
    };
    use std::sync::atomic::AtomicU64;

    #[test]
    fn process_resource_probe_reports_physical_rss() {
        let snapshot = ProcessResourceSnapshot::capture().unwrap();
        assert!(snapshot.max_rss_bytes > 0);
    }

    #[test]
    fn sampled_resident_rss_is_nonzero_and_includes_the_final_sample() {
        let sampler = ResidentRssSampler::start().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(5));
        let sample = sampler.finish().unwrap();

        assert!(sample.baseline_bytes > 0);
        assert!(sample.peak_bytes >= sample.baseline_bytes);
        assert!(sample.growth_bytes <= sample.peak_bytes);
    }

    #[test]
    fn sampled_resident_rss_peak_keeps_the_largest_sample() {
        let peak = AtomicU64::new(0);
        update_rss_peak(&peak, 7);
        update_rss_peak(&peak, 11);
        update_rss_peak(&peak, 9);

        assert_eq!(peak.load(std::sync::atomic::Ordering::Relaxed), 11);
    }

    #[test]
    fn source_page_ab_uses_default_and_configured_shapes() {
        assert_eq!(
            source_page_size_variants(640, 360, 2048, 2048),
            Some([
                SourcePageShape::new(128, 128),
                SourcePageShape::new(640, 360),
            ])
        );
        assert_eq!(
            source_page_size_variants(640, 360, 256, 256),
            Some([
                SourcePageShape::new(128, 128),
                SourcePageShape::new(256, 256),
            ])
        );
        assert_eq!(source_page_size_variants(64, 64, 2048, 2048), None);
    }

    #[test]
    fn resource_sample_accepts_an_explicit_source_page_shape_only_as_a_pair() {
        assert_eq!(
            configured_resource_source_page_shape(true, None, None),
            Ok(SourcePageShape::new(PAGE_WIDTH, PAGE_HEIGHT))
        );
        assert_eq!(
            configured_resource_source_page_shape(true, Some(240), Some(128)),
            Ok(SourcePageShape::new(240, 128))
        );
        assert!(configured_resource_source_page_shape(true, Some(240), None).is_err());
        assert!(configured_resource_source_page_shape(true, Some(0), Some(128)).is_err());
        assert!(configured_resource_source_page_shape(false, Some(240), Some(128)).is_err());
    }

    #[test]
    fn ordinary_comparison_accepts_an_explicit_source_page_shape_pair() {
        assert_eq!(configured_ordinary_source_page_shape(None, None), Ok(None));
        assert_eq!(
            configured_ordinary_source_page_shape(Some(480), Some(64)),
            Ok(Some(SourcePageShape::new(480, 64)))
        );
        assert!(configured_ordinary_source_page_shape(Some(480), None).is_err());
        assert!(configured_ordinary_source_page_shape(Some(0), Some(64)).is_err());
        assert_eq!(
            resolve_ordinary_source_page_shape(Some(SourcePageShape::new(480, 64))),
            SourcePageShape::new(480, 64)
        );
        assert_eq!(
            resolve_ordinary_source_page_shape(None),
            SourcePageShape::new(PAGE_WIDTH, PAGE_HEIGHT)
        );
    }

    #[test]
    fn sparse_contour_slot_collection_emits_each_object_boundary_side_in_row_major_order() {
        let labels = [2, 2, 2, 1];
        assert_eq!(
            collect_sparse_label_edge_slots(2, 2, &labels).unwrap(),
            [0, 3, 4, 5, 6, 9, 10, 11]
        );
        assert!(collect_sparse_label_edge_slots(3, 2, &labels).is_err());
    }

    #[test]
    fn estimate_max_tracks_each_resource_category_independently() {
        let left = Estimate {
            scratch_bytes: 1,
            host_bytes: 8,
            gpu_bytes: 3,
            transfer_staging_bytes: 7,
            contour_scratch_bytes: 2,
            contour_result_bytes: 9,
        };
        let right = Estimate {
            scratch_bytes: 4,
            host_bytes: 5,
            gpu_bytes: 6,
            transfer_staging_bytes: 1,
            contour_scratch_bytes: 10,
            contour_result_bytes: 3,
        };
        assert_eq!(
            estimate_max(left, right),
            Estimate {
                scratch_bytes: 4,
                host_bytes: 8,
                gpu_bytes: 6,
                transfer_staging_bytes: 7,
                contour_scratch_bytes: 10,
                contour_result_bytes: 9,
            }
        );
    }

    #[cfg(feature = "full-frame-hybrid-candidate-bench")]
    #[test]
    fn automatic_route_expectation_fails_closed_outside_measured_envelopes() {
        let source_480x64 = SourcePageShape::new(480, 64);
        let source_128x128 = SourcePageShape::new(128, 128);
        let page_1080p = ObjectMarkerWatershedPageShape::new(1920, 1080);
        let page_4k = ObjectMarkerWatershedPageShape::new(2048, 2048);
        assert_eq!(
            super::expected_full_frame_auto_route("sparse", 1920, 1080, source_480x64, page_1080p,),
            "full_frame_hybrid"
        );
        assert_eq!(
            super::expected_full_frame_auto_route(
                "long_path",
                1920,
                1080,
                source_480x64,
                page_1080p,
            ),
            "existing_ooc_fallback"
        );
        assert_eq!(
            super::expected_full_frame_auto_route(
                "checkerboard",
                3840,
                2160,
                source_128x128,
                page_4k,
            ),
            "full_frame_hybrid"
        );
        assert_eq!(
            super::expected_full_frame_auto_route("dense", 3840, 2160, source_128x128, page_4k,),
            "existing_ooc_fallback"
        );
        assert_eq!(
            super::expected_full_frame_auto_route("fragmented", 1920, 1080, source_480x64, page_4k,),
            "existing_ooc_fallback"
        );
    }

    #[cfg(feature = "full-frame-hybrid-candidate-bench")]
    #[test]
    fn resource_variant_parser_and_exact_output_artifact_are_deterministic() {
        assert_eq!(
            parse_full_frame_resource_variant(Some("production_auto".into())).unwrap(),
            Some(FullFrameResourceVariant::ProductionAuto)
        );
        assert_eq!(
            parse_full_frame_resource_variant(Some("production_auto_baseline".into())).unwrap(),
            Some(FullFrameResourceVariant::ProductionAutoBaseline)
        );
        assert!(parse_full_frame_resource_variant(Some("unknown".into())).is_err());

        let rings = [RingKey {
            vertices: vec![(3, 5), (8, 5)],
            area2: -50,
            label: Some(7),
        }];
        let expected = encode_exact_output_artifact(&[0, 7, u32::MAX], &rings);
        assert_eq!(
            encode_exact_output_artifact(&[0, 7, u32::MAX], &rings),
            expected
        );
        assert_ne!(
            encode_exact_output_artifact(&[0, 8, u32::MAX], &rings),
            expected
        );
    }

    #[test]
    fn long_path_fixture_contains_full_width_lanes_and_edge_connectors() {
        let (width, height) = (257, 129);
        let pixels = fixture("long_path", width, height);
        let is_foreground = |x: u32, y: u32| pixels[((y * width + x) * 4) as usize] == 255;

        assert!(is_foreground(0, 0));
        assert!(is_foreground(width - 1, 0));
        assert!(is_foreground(0, 24));
        assert!(is_foreground(width - 1, 48));
        assert!(
            pixels
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|pixel| pixel[0] == 255)
                .count()
                > width as usize
        );
    }

    #[test]
    fn low_boundary_density_separates_measured_long_path_regression() {
        let (width, height) = (3840, 2160);
        let mut ratios = std::collections::BTreeMap::new();
        for name in ["sparse", "dense", "fragmented", "long_path", "checkerboard"] {
            let geometry = binary_mask_geometry(&fixture(name, width, height), width, height)
                .expect("known fixture has a valid extent");
            let ratio = geometry.boundary_sides as f64 / geometry.foreground_pixels as f64;
            println!("fixture={name} geometry={geometry:?} boundary_per_foreground={ratio:.5}");
            ratios.insert(name, ratio);
        }
        for name in ["sparse", "dense", "fragmented"] {
            assert!(
                ratios[name] < 0.1,
                "{name} should pass the low-boundary probe"
            );
        }
        assert!(ratios["long_path"] >= 0.1);
        assert!(ratios["checkerboard"] >= 0.1);
    }
}
