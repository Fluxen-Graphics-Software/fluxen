use crate::algorithm_nodes::{
    ObjectMarkerCleanupShape, ObjectMarkerConfig, ObjectMarkerMaskSource,
};
use motionforge_algorithms::{
    ObjectMarkerConnectivity, ObjectMarkerOutOfCoreCclOptions, ObjectMarkerOutOfCoreCclPlan,
    ObjectMarkerOutOfCoreCleanupShape, ObjectMarkerOutOfCoreDistanceOptions,
    ObjectMarkerOutOfCoreDistancePageSink, ObjectMarkerOutOfCoreDistancePageSource,
    ObjectMarkerOutOfCoreDistancePlan, ObjectMarkerOutOfCoreFallbackOptions,
    ObjectMarkerOutOfCoreFallbackPlan, ObjectMarkerOutOfCoreMaskConfig,
    ObjectMarkerOutOfCoreMaskOptions, ObjectMarkerOutOfCoreMaskPageSink,
    ObjectMarkerOutOfCoreMaskPageSource, ObjectMarkerOutOfCoreMaskPlan,
    ObjectMarkerOutOfCorePageOrder, ObjectMarkerOutOfCorePageSink, ObjectMarkerOutOfCorePageSource,
    ObjectMarkerOutOfCorePeaksOptions, ObjectMarkerOutOfCorePeaksPageSink,
    ObjectMarkerOutOfCorePeaksPageSource, ObjectMarkerOutOfCorePeaksPlan,
    ObjectMarkerOutOfCoreStatsPageSink, ObjectMarkerOutOfCoreStatsPageSource, ObjectMaskChannel,
    ScratchIoByteCounts,
};
use motionforge_core::PixelFormat;
use std::{
    error::Error,
    fmt,
    fs::{self, File, OpenOptions},
    io::{self, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PreparedMarkerPhase {
    ThresholdAndOpening,
    Distance,
    GaussianAndPeaks,
    Components,
    MarkerFallback,
    MarkerComponents,
    WatershedInitialization,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct PreparedMarkerOptions<'a> {
    pub page_width: u32,
    pub page_height: u32,
    pub page_order: ObjectMarkerOutOfCorePageOrder,
    pub scratch_directory: &'a Path,
    pub maximum_scratch_bytes: u64,
    pub maximum_page_working_bytes: u64,
    pub scratch_io_counts: Option<ScratchIoByteCounts>,
}

pub(super) struct PreparedMarkerInputContext<'a> {
    pub width: u32,
    pub height: u32,
    pub format: PixelFormat,
    pub config: ObjectMarkerConfig,
    pub options: PreparedMarkerOptions<'a>,
    pub opened_mask: Option<Vec<u8>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PreparedMarkerBudgetKind {
    ScratchPayload,
    PageWorkingSet,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PreparedMarkerEstimate {
    pub scratch_bytes: u64,
    pub page_working_bytes: u64,
}

#[derive(Debug)]
pub(super) enum PreparedMarkerError {
    InvalidScratchDirectory,
    BudgetExceeded {
        kind: PreparedMarkerBudgetKind,
        required_bytes: u64,
        maximum_bytes: u64,
    },
    ArithmeticOverflow,
    ScratchIo(io::Error),
    Mask(motionforge_algorithms::ObjectMarkerOutOfCoreMaskError),
    Distance(motionforge_algorithms::ObjectMarkerOutOfCoreDistanceError),
    Peaks(motionforge_algorithms::ObjectMarkerOutOfCorePeaksError),
    CclPlan(motionforge_algorithms::ObjectMarkerOutOfCoreError),
    FallbackPlan(motionforge_algorithms::ObjectMarkerOutOfCoreError),
    Components(motionforge_algorithms::ObjectMarkerOutOfCoreRunError),
    MarkerFallback(motionforge_algorithms::ObjectMarkerOutOfCoreFallbackError),
    WatershedInitialization(crate::watershed_page_session::ObjectWatershedPagedSessionError),
    InvalidPage,
    CleanupFailed {
        failure: Box<Self>,
        cleanup: io::Error,
    },
}

impl fmt::Display for PreparedMarkerError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidScratchDirectory => {
                formatter.write_str("Object Marker scratch path is not an existing directory")
            }
            Self::BudgetExceeded {
                kind,
                required_bytes,
                maximum_bytes,
            } => write!(
                formatter,
                "Object Marker preprocessing {kind:?} needs {required_bytes} bytes; quota is {maximum_bytes}"
            ),
            Self::ArithmeticOverflow => {
                formatter.write_str("Object Marker preprocessing payload arithmetic overflowed")
            }
            Self::ScratchIo(error) => {
                write!(formatter, "Object Marker pipeline scratch I/O: {error}")
            }
            Self::Mask(error) => write!(formatter, "Object Marker threshold/opening: {error}"),
            Self::Distance(error) => write!(formatter, "Object Marker distance transform: {error}"),
            Self::Peaks(error) => write!(formatter, "Object Marker Gaussian/peaks: {error}"),
            Self::CclPlan(error) => write!(formatter, "Object Marker CCL plan: {error}"),
            Self::FallbackPlan(error) => write!(formatter, "Object Marker fallback plan: {error}"),
            Self::Components(error) => write!(formatter, "Object Marker components: {error}"),
            Self::MarkerFallback(error) => {
                write!(formatter, "Object Marker marker fallback: {error}")
            }
            Self::WatershedInitialization(error) => {
                write!(formatter, "Object Marker watershed initialization: {error}")
            }
            Self::InvalidPage => formatter.write_str("Object Marker page lies outside the image"),
            Self::CleanupFailed { failure, cleanup } => {
                write!(
                    formatter,
                    "{failure}; scratch cleanup also failed: {cleanup}"
                )
            }
        }
    }
}

impl Error for PreparedMarkerError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::ScratchIo(error) => Some(error),
            Self::CleanupFailed { failure, .. } => Some(failure),
            Self::Mask(error) => Some(error),
            Self::Distance(error) => Some(error),
            Self::Peaks(error) => Some(error),
            Self::CclPlan(error) | Self::FallbackPlan(error) => Some(error),
            Self::Components(error) => Some(error),
            Self::MarkerFallback(error) => Some(error),
            Self::WatershedInitialization(error) => Some(error),
            Self::InvalidScratchDirectory
            | Self::BudgetExceeded { .. }
            | Self::ArithmeticOverflow
            | Self::InvalidPage => None,
        }
    }
}

pub(crate) struct PreparedMarkerInputs {
    workspace: ScratchWorkspace,
    mask: FilePlane,
    distance: FilePlane,
    smoothed_distance: FilePlane,
    foreground: FilePlane,
    peaks: FilePlane,
    labels: FilePlane,
    marker_labels: FilePlane,
    initial_labels: FilePlane,
    foreground_ccl_report: motionforge_algorithms::ObjectMarkerOutOfCoreCclReport,
    fallback_report: motionforge_algorithms::ObjectMarkerOutOfCoreFallbackReport,
    marker_ccl_report: motionforge_algorithms::ObjectMarkerOutOfCoreCclReport,
    has_foreground: bool,
    foreground_pixel_count: u64,
    has_marker: bool,
}

impl PreparedMarkerInputs {
    pub fn try_cleanup(self) -> Result<(), PreparedMarkerError> {
        let Self {
            workspace,
            mask,
            distance,
            smoothed_distance,
            foreground,
            peaks,
            labels,
            marker_labels,
            initial_labels,
            ..
        } = self;
        drop(mask);
        drop(distance);
        drop(smoothed_distance);
        drop(foreground);
        drop(peaks);
        drop(labels);
        drop(marker_labels);
        drop(initial_labels);
        workspace.cleanup().map_err(PreparedMarkerError::ScratchIo)
    }

    pub fn mask_page(
        &mut self,
        origin: [u32; 2],
        extent: [u32; 2],
    ) -> Result<Vec<u8>, PreparedMarkerError> {
        self.mask
            .read_u8_page(self.mask.width, self.mask.height, origin, extent)
    }

    pub fn distance_page(
        &mut self,
        origin: [u32; 2],
        extent: [u32; 2],
    ) -> Result<(Vec<f32>, Vec<u8>), PreparedMarkerError> {
        let distance = self.distance.read_f32_page(
            self.distance.width,
            self.distance.height,
            origin,
            extent,
        )?;
        let foreground = self.foreground.read_u8_page(
            self.foreground.width,
            self.foreground.height,
            origin,
            extent,
        )?;
        Ok((distance, foreground))
    }

    pub fn smoothed_distance_page(
        &mut self,
        origin: [u32; 2],
        extent: [u32; 2],
    ) -> Result<Vec<f32>, PreparedMarkerError> {
        self.smoothed_distance.read_f32_page(
            self.smoothed_distance.width,
            self.smoothed_distance.height,
            origin,
            extent,
        )
    }

    pub fn peaks_page(
        &mut self,
        origin: [u32; 2],
        extent: [u32; 2],
    ) -> Result<Vec<u8>, PreparedMarkerError> {
        self.peaks
            .read_u8_page(self.peaks.width, self.peaks.height, origin, extent)
    }

    pub fn labels_page(
        &mut self,
        origin: [u32; 2],
        extent: [u32; 2],
    ) -> Result<Vec<u32>, PreparedMarkerError> {
        self.labels
            .read_u32_page(self.labels.width, self.labels.height, origin, extent)
    }

    pub fn marker_labels_page(
        &mut self,
        origin: [u32; 2],
        extent: [u32; 2],
    ) -> Result<Vec<u32>, PreparedMarkerError> {
        self.marker_labels.read_u32_page(
            self.marker_labels.width,
            self.marker_labels.height,
            origin,
            extent,
        )
    }

    pub fn ccl_reports(
        &self,
    ) -> (
        motionforge_algorithms::ObjectMarkerOutOfCoreCclReport,
        motionforge_algorithms::ObjectMarkerOutOfCoreFallbackReport,
        motionforge_algorithms::ObjectMarkerOutOfCoreCclReport,
    ) {
        (
            self.foreground_ccl_report,
            self.fallback_report,
            self.marker_ccl_report,
        )
    }

    pub fn watershed_seed_state(&self) -> (bool, bool) {
        (self.has_foreground, self.has_marker)
    }

    pub fn resident_watershed_features(&self) -> (u64, u64) {
        (
            self.foreground_pixel_count,
            self.foreground_ccl_report.component_count,
        )
    }

    pub fn initial_labels_page(
        &mut self,
        origin: [u32; 2],
        extent: [u32; 2],
    ) -> Result<Vec<u32>, PreparedMarkerError> {
        self.initial_labels.read_u32_page(
            self.initial_labels.width,
            self.initial_labels.height,
            origin,
            extent,
        )
    }
}

pub(super) fn estimate_prepared_marker_inputs(
    width: u32,
    height: u32,
    page_width: u32,
    page_height: u32,
    format: PixelFormat,
    config: ObjectMarkerConfig,
) -> Result<PreparedMarkerEstimate, PreparedMarkerError> {
    let mask_config = ObjectMarkerOutOfCoreMaskConfig {
        threshold: config.threshold,
        channel: match config.mask_source {
            ObjectMarkerMaskSource::Luminance => ObjectMaskChannel::Luminance,
            ObjectMarkerMaskSource::RedChannel => ObjectMaskChannel::Red,
        },
        cleanup_shape: match config.cleanup_shape {
            ObjectMarkerCleanupShape::Ellipse => ObjectMarkerOutOfCoreCleanupShape::Ellipse,
            ObjectMarkerCleanupShape::Rectangle => ObjectMarkerOutOfCoreCleanupShape::Rectangle,
        },
        cleanup_radius: config.cleanup_radius,
    };
    let mask = ObjectMarkerOutOfCoreMaskPlan::new(
        width,
        height,
        page_width,
        page_height,
        format,
        mask_config,
    )
    .map_err(PreparedMarkerError::Mask)?;
    let distance = ObjectMarkerOutOfCoreDistancePlan::new(width, height, page_width, page_height)
        .map_err(PreparedMarkerError::Distance)?;
    let peaks = ObjectMarkerOutOfCorePeaksPlan::new(
        width,
        height,
        page_width,
        page_height,
        config.peak_radius,
    )
    .map_err(PreparedMarkerError::Peaks)?;
    let ccl = ObjectMarkerOutOfCoreCclPlan::new(width, height, page_width, page_height)
        .map_err(PreparedMarkerError::CclPlan)?;
    let fallback = ObjectMarkerOutOfCoreFallbackPlan::new(width, height, page_width, page_height)
        .map_err(PreparedMarkerError::FallbackPlan)?;
    let pixels = u64::from(width)
        .checked_mul(u64::from(height))
        .filter(|pixels| *pixels > 0)
        .ok_or(PreparedMarkerError::ArithmeticOverflow)?;
    let max_page_width = u64::from(width.min(page_width));
    let adapter_row_bytes = max_page_width
        .checked_mul(4)
        .ok_or(PreparedMarkerError::ArithmeticOverflow)?;

    // Private output planes remain live while each algorithm plan owns its temporary files.
    let mask_peak = mask
        .scratch_bytes()
        .checked_add(pixels)
        .ok_or(PreparedMarkerError::ArithmeticOverflow)?;
    let distance_planes = pixels
        .checked_mul(5)
        .ok_or(PreparedMarkerError::ArithmeticOverflow)?;
    let distance_peak = distance
        .scratch_bytes()
        .checked_add(pixels)
        .and_then(|bytes| bytes.checked_add(distance_planes))
        .ok_or(PreparedMarkerError::ArithmeticOverflow)?;
    let peak_planes = pixels
        .checked_mul(11)
        .ok_or(PreparedMarkerError::ArithmeticOverflow)?;
    let peaks_peak = peaks
        .scratch_bytes()
        .checked_add(peak_planes)
        .ok_or(PreparedMarkerError::ArithmeticOverflow)?;
    let ccl_peak = ccl
        .scratch_bytes()
        .checked_add(
            pixels
                .checked_mul(15)
                .ok_or(PreparedMarkerError::ArithmeticOverflow)?,
        )
        .ok_or(PreparedMarkerError::ArithmeticOverflow)?;
    let marker_ccl_peak = ccl
        .scratch_bytes()
        .checked_add(
            pixels
                .checked_mul(20)
                .ok_or(PreparedMarkerError::ArithmeticOverflow)?,
        )
        .ok_or(PreparedMarkerError::ArithmeticOverflow)?;
    let fallback_peak = fallback
        .scratch_bytes()
        .checked_add(
            pixels
                .checked_mul(16)
                .ok_or(PreparedMarkerError::ArithmeticOverflow)?,
        )
        .ok_or(PreparedMarkerError::ArithmeticOverflow)?;
    let watershed_initialization_peak = pixels
        .checked_mul(23)
        .ok_or(PreparedMarkerError::ArithmeticOverflow)?;
    let distance_page_working = distance
        .maximum_page_working_bytes()
        .checked_add(adapter_row_bytes)
        .ok_or(PreparedMarkerError::ArithmeticOverflow)?;
    let peaks_page_working = peaks
        .maximum_page_working_bytes()
        .checked_add(adapter_row_bytes)
        .ok_or(PreparedMarkerError::ArithmeticOverflow)?;
    let ccl_page_working = ccl
        .maximum_page_working_bytes()
        .checked_add(adapter_row_bytes)
        .ok_or(PreparedMarkerError::ArithmeticOverflow)?;
    let fallback_page_working = fallback
        .maximum_page_working_bytes()
        .checked_add(
            adapter_row_bytes
                .checked_mul(2)
                .ok_or(PreparedMarkerError::ArithmeticOverflow)?,
        )
        .ok_or(PreparedMarkerError::ArithmeticOverflow)?;
    let watershed_initialization_page_working = ccl
        .maximum_page_pixels()
        .checked_mul(9)
        .and_then(|bytes| bytes.checked_add(adapter_row_bytes.max((4096 * 4) as u64)))
        .ok_or(PreparedMarkerError::ArithmeticOverflow)?;
    let page_working_bytes = mask
        .maximum_page_working_bytes()
        .max(distance_page_working)
        .max(peaks_page_working)
        .max(ccl_page_working)
        .max(fallback_page_working)
        .max(watershed_initialization_page_working);
    Ok(PreparedMarkerEstimate {
        scratch_bytes: mask_peak
            .max(distance_peak)
            .max(peaks_peak)
            .max(ccl_peak)
            .max(marker_ccl_peak)
            .max(fallback_peak)
            .max(watershed_initialization_peak),
        page_working_bytes,
    })
}

pub(super) fn prepare_marker_inputs<S, C>(
    source: &mut S,
    width: u32,
    height: u32,
    format: PixelFormat,
    config: ObjectMarkerConfig,
    options: PreparedMarkerOptions<'_>,
    is_cancelled: C,
) -> Result<PreparedMarkerInputs, PreparedMarkerError>
where
    S: ObjectMarkerOutOfCoreMaskPageSource,
    C: FnMut(PreparedMarkerPhase) -> bool,
{
    prepare_marker_inputs_with_opened_mask(
        source,
        PreparedMarkerInputContext {
            width,
            height,
            format,
            config,
            options,
            opened_mask: None,
        },
        is_cancelled,
    )
}

pub(super) fn prepare_marker_inputs_with_opened_mask<S, C>(
    source: &mut S,
    context: PreparedMarkerInputContext<'_>,
    mut is_cancelled: C,
) -> Result<PreparedMarkerInputs, PreparedMarkerError>
where
    S: ObjectMarkerOutOfCoreMaskPageSource,
    C: FnMut(PreparedMarkerPhase) -> bool,
{
    let PreparedMarkerInputContext {
        width,
        height,
        format,
        config,
        options,
        opened_mask,
    } = context;
    let estimate = estimate_prepared_marker_inputs(
        width,
        height,
        options.page_width,
        options.page_height,
        format,
        config,
    )?;
    if estimate.scratch_bytes > options.maximum_scratch_bytes {
        return Err(PreparedMarkerError::BudgetExceeded {
            kind: PreparedMarkerBudgetKind::ScratchPayload,
            required_bytes: estimate.scratch_bytes,
            maximum_bytes: options.maximum_scratch_bytes,
        });
    }
    if estimate.page_working_bytes > options.maximum_page_working_bytes {
        return Err(PreparedMarkerError::BudgetExceeded {
            kind: PreparedMarkerBudgetKind::PageWorkingSet,
            required_bytes: estimate.page_working_bytes,
            maximum_bytes: options.maximum_page_working_bytes,
        });
    }
    if !options.scratch_directory.is_dir() {
        return Err(PreparedMarkerError::InvalidScratchDirectory);
    }

    let workspace = ScratchWorkspace::create(options.scratch_directory)
        .map_err(PreparedMarkerError::ScratchIo)?;
    let workspace_directory = workspace.path().to_path_buf();
    let mut workspace = Some(workspace);
    let operation = (|| {
        let mask_path = workspace_directory.join("foreground-mask.bin");
        let distance_path = workspace_directory.join("distance.bin");
        let smoothed_distance_path = workspace_directory.join("smoothed-distance.bin");
        let foreground_path = workspace_directory.join("distance-foreground.bin");
        let peaks_path = workspace_directory.join("peaks.bin");
        let labels_path = workspace_directory.join("labels.bin");
        let markers_path = workspace_directory.join("markers.bin");
        let marker_labels_path = workspace_directory.join("marker-labels.bin");
        let initial_labels_path = workspace_directory.join("watershed-initial-labels.bin");
        let page_order = options.page_order;

        if is_cancelled(PreparedMarkerPhase::ThresholdAndOpening) {
            return Err(PreparedMarkerError::Mask(
                motionforge_algorithms::ObjectMarkerOutOfCoreMaskError::Cancelled {
                    phase:
                        motionforge_algorithms::ObjectMarkerOutOfCoreMaskPhase::ReadThresholdPages,
                },
            ));
        }
        let mask_plan = ObjectMarkerOutOfCoreMaskPlan::new(
            width,
            height,
            options.page_width,
            options.page_height,
            format,
            ObjectMarkerOutOfCoreMaskConfig {
                threshold: config.threshold,
                channel: match config.mask_source {
                    ObjectMarkerMaskSource::Luminance => ObjectMaskChannel::Luminance,
                    ObjectMarkerMaskSource::RedChannel => ObjectMaskChannel::Red,
                },
                cleanup_shape: match config.cleanup_shape {
                    ObjectMarkerCleanupShape::Ellipse => ObjectMarkerOutOfCoreCleanupShape::Ellipse,
                    ObjectMarkerCleanupShape::Rectangle => {
                        ObjectMarkerOutOfCoreCleanupShape::Rectangle
                    }
                },
                cleanup_radius: config.cleanup_radius,
            },
        )
        .map_err(PreparedMarkerError::Mask)?;
        let mut mask_sink = BytePlaneSink::new_with_scratch_io_counts(
            &mask_path,
            width,
            height,
            options.scratch_io_counts.clone(),
        );
        let mask_options = ObjectMarkerOutOfCoreMaskOptions {
            scratch_directory: workspace_directory.clone(),
            maximum_scratch_bytes: mask_plan.scratch_bytes(),
            maximum_page_working_bytes: mask_plan.maximum_page_working_bytes(),
            page_order,
        };
        let mask_cancelled = |_| is_cancelled(PreparedMarkerPhase::ThresholdAndOpening);
        if let Some(opened_mask) = opened_mask {
            let expected_len = usize::try_from(
                u64::from(width)
                    .checked_mul(u64::from(height))
                    .ok_or(PreparedMarkerError::ArithmeticOverflow)?,
            )
            .map_err(|_| PreparedMarkerError::ArithmeticOverflow)?;
            if opened_mask.len() != expected_len || opened_mask.iter().any(|value| *value > 1) {
                return Err(PreparedMarkerError::InvalidPage);
            }
            let pages_x = width.div_ceil(options.page_width.min(width));
            let pages_y = height.div_ceil(options.page_height.min(height));
            let page_count = u64::from(pages_x)
                .checked_mul(u64::from(pages_y))
                .ok_or(PreparedMarkerError::ArithmeticOverflow)?;
            ObjectMarkerOutOfCoreMaskPageSink::begin(&mut mask_sink, [width, height], page_count)
                .map_err(PreparedMarkerError::ScratchIo)?;
            let page_width = options.page_width.min(width);
            let page_height = options.page_height.min(height);
            let page_capacity = usize::try_from(u64::from(page_width) * u64::from(page_height))
                .map_err(|_| PreparedMarkerError::ArithmeticOverflow)?;
            let mut page = Vec::new();
            page.try_reserve_exact(page_capacity)
                .map_err(|_| PreparedMarkerError::ArithmeticOverflow)?;
            for ordinal in 0..page_count {
                if is_cancelled(PreparedMarkerPhase::ThresholdAndOpening) {
                    let _ = ObjectMarkerOutOfCoreMaskPageSink::abort(&mut mask_sink);
                    return Err(PreparedMarkerError::Mask(
                        motionforge_algorithms::ObjectMarkerOutOfCoreMaskError::Cancelled {
                            phase:
                                motionforge_algorithms::ObjectMarkerOutOfCoreMaskPhase::EmitPages,
                        },
                    ));
                }
                let index = match options.page_order {
                    ObjectMarkerOutOfCorePageOrder::RowMajor => ordinal,
                    ObjectMarkerOutOfCorePageOrder::Reverse => page_count - 1 - ordinal,
                };
                let page_x = u32::try_from(index % u64::from(pages_x))
                    .map_err(|_| PreparedMarkerError::ArithmeticOverflow)?;
                let page_y = u32::try_from(index / u64::from(pages_x))
                    .map_err(|_| PreparedMarkerError::ArithmeticOverflow)?;
                let origin = [page_x * page_width, page_y * page_height];
                let extent = [
                    page_width.min(width - origin[0]),
                    page_height.min(height - origin[1]),
                ];
                page.clear();
                for row in origin[1]..origin[1] + extent[1] {
                    let start =
                        usize::try_from(u64::from(row) * u64::from(width) + u64::from(origin[0]))
                            .map_err(|_| PreparedMarkerError::ArithmeticOverflow)?;
                    page.extend_from_slice(&opened_mask[start..start + extent[0] as usize]);
                }
                ObjectMarkerOutOfCoreMaskPageSink::write_page(
                    &mut mask_sink,
                    ordinal,
                    origin,
                    extent,
                    &page,
                )
                .map_err(PreparedMarkerError::ScratchIo)?;
            }
            ObjectMarkerOutOfCoreMaskPageSink::commit(&mut mask_sink)
                .map_err(PreparedMarkerError::ScratchIo)?;
        } else {
            match options.scratch_io_counts.clone() {
                Some(counts) => mask_plan.execute_with_scratch_io_counts(
                    source,
                    &mut mask_sink,
                    &mask_options,
                    mask_cancelled,
                    counts,
                ),
                None => mask_plan.execute(source, &mut mask_sink, &mask_options, mask_cancelled),
            }
            .map_err(PreparedMarkerError::Mask)?;
        }
        mask_sink.finish().map_err(PreparedMarkerError::ScratchIo)?;

        if is_cancelled(PreparedMarkerPhase::Distance) {
            return Err(PreparedMarkerError::Distance(
                motionforge_algorithms::ObjectMarkerOutOfCoreDistanceError::Cancelled {
                    phase: motionforge_algorithms::ObjectMarkerOutOfCoreDistancePhase::ReadPages,
                },
            ));
        }
        let distance_plan = ObjectMarkerOutOfCoreDistancePlan::new(
            width,
            height,
            options.page_width,
            options.page_height,
        )
        .map_err(PreparedMarkerError::Distance)?;
        let mut mask_source = BytePlaneSource::new_with_scratch_io_counts(
            &mask_path,
            width,
            height,
            options.scratch_io_counts.clone(),
        )?;
        let mut distance_sink = DistancePlaneSink::new_with_scratch_io_counts(
            &distance_path,
            &foreground_path,
            width,
            height,
            options.scratch_io_counts.clone(),
        );
        let distance_options = ObjectMarkerOutOfCoreDistanceOptions {
            scratch_directory: workspace_directory.clone(),
            maximum_scratch_bytes: distance_plan.scratch_bytes(),
            maximum_page_working_bytes: distance_plan.maximum_page_working_bytes(),
            page_order,
        };
        let distance_cancelled = |_| is_cancelled(PreparedMarkerPhase::Distance);
        match options.scratch_io_counts.clone() {
            Some(counts) => distance_plan.execute_with_scratch_io_counts(
                &mut mask_source,
                &mut distance_sink,
                &distance_options,
                distance_cancelled,
                counts,
            ),
            None => distance_plan.execute(
                &mut mask_source,
                &mut distance_sink,
                &distance_options,
                distance_cancelled,
            ),
        }
        .map_err(PreparedMarkerError::Distance)?;
        distance_sink
            .finish()
            .map_err(PreparedMarkerError::ScratchIo)?;

        if is_cancelled(PreparedMarkerPhase::GaussianAndPeaks) {
            return Err(PreparedMarkerError::Peaks(
                motionforge_algorithms::ObjectMarkerOutOfCorePeaksError::Cancelled {
                    phase: motionforge_algorithms::ObjectMarkerOutOfCorePeaksPhase::ReadPages,
                },
            ));
        }
        let peaks_plan = ObjectMarkerOutOfCorePeaksPlan::new(
            width,
            height,
            options.page_width,
            options.page_height,
            config.peak_radius,
        )
        .map_err(PreparedMarkerError::Peaks)?;
        let mut distance_source = DistanceForegroundSource::new_with_scratch_io_counts(
            &distance_path,
            &foreground_path,
            width,
            height,
            options.scratch_io_counts.clone(),
        )?;
        let mut peaks_sink = PeaksAndDistanceSink::new_with_scratch_io_counts(
            &peaks_path,
            &smoothed_distance_path,
            width,
            height,
            options.scratch_io_counts.clone(),
        );
        let peaks_options = ObjectMarkerOutOfCorePeaksOptions {
            scratch_directory: workspace_directory.clone(),
            maximum_scratch_bytes: peaks_plan.scratch_bytes(),
            maximum_page_working_bytes: peaks_plan.maximum_page_working_bytes(),
            page_order,
        };
        let peaks_cancelled = |_| is_cancelled(PreparedMarkerPhase::GaussianAndPeaks);
        match options.scratch_io_counts.clone() {
            Some(counts) => peaks_plan.execute_with_scratch_io_counts(
                &mut distance_source,
                &mut peaks_sink,
                &peaks_options,
                peaks_cancelled,
                counts,
            ),
            None => peaks_plan.execute(
                &mut distance_source,
                &mut peaks_sink,
                &peaks_options,
                peaks_cancelled,
            ),
        }
        .map_err(PreparedMarkerError::Peaks)?;
        peaks_sink
            .finish()
            .map_err(PreparedMarkerError::ScratchIo)?;

        if is_cancelled(PreparedMarkerPhase::Components) {
            return Err(PreparedMarkerError::Components(
                motionforge_algorithms::ObjectMarkerOutOfCoreRunError::Failed(
                    motionforge_algorithms::ObjectMarkerOutOfCoreFailure::Cancelled {
                        phase: motionforge_algorithms::ObjectMarkerOutOfCorePhase::ReadPages,
                    },
                ),
            ));
        }
        let ccl_plan = ObjectMarkerOutOfCoreCclPlan::new(
            width,
            height,
            options.page_width,
            options.page_height,
        )
        .map_err(PreparedMarkerError::CclPlan)?;
        let mut mask_source = BytePlaneSource::new(&mask_path, width, height)?;
        let mut labels_sink = LabelPlaneSink::new_with_scratch_io_counts(
            &labels_path,
            width,
            height,
            options.scratch_io_counts.clone(),
        );
        let ccl_options = ObjectMarkerOutOfCoreCclOptions {
            scratch_directory: workspace_directory.clone(),
            maximum_scratch_bytes: ccl_plan.scratch_bytes(),
            maximum_page_working_bytes: ccl_plan.maximum_page_working_bytes(),
            connectivity: ObjectMarkerConnectivity::Eight,
            page_order,
        };
        let ccl_cancelled = |_| is_cancelled(PreparedMarkerPhase::Components);
        let foreground_ccl_report = match options.scratch_io_counts.clone() {
            Some(counts) => ccl_plan.execute_with_scratch_io_counts(
                &mut mask_source,
                &mut labels_sink,
                &ccl_options,
                ccl_cancelled,
                counts,
            ),
            None => ccl_plan.execute(
                &mut mask_source,
                &mut labels_sink,
                &ccl_options,
                ccl_cancelled,
            ),
        }
        .map_err(PreparedMarkerError::Components)?;
        labels_sink
            .finish()
            .map_err(PreparedMarkerError::ScratchIo)?;

        if is_cancelled(PreparedMarkerPhase::MarkerFallback) {
            return Err(PreparedMarkerError::MarkerFallback(
                motionforge_algorithms::ObjectMarkerOutOfCoreFallbackError::Failed(
                    motionforge_algorithms::ObjectMarkerOutOfCoreFailure::Cancelled {
                        phase:
                            motionforge_algorithms::ObjectMarkerOutOfCorePhase::CollectStatistics,
                    },
                ),
            ));
        }
        let fallback_plan = ObjectMarkerOutOfCoreFallbackPlan::new(
            width,
            height,
            options.page_width,
            options.page_height,
        )
        .map_err(PreparedMarkerError::FallbackPlan)?;
        let mut stats_source = StatsPlaneSource::new_with_scratch_io_counts(
            &labels_path,
            &smoothed_distance_path,
            &peaks_path,
            width,
            height,
            options.scratch_io_counts.clone(),
        )?;
        let mut markers_sink = BytePlaneSink::new_with_scratch_io_counts(
            &markers_path,
            width,
            height,
            options.scratch_io_counts.clone(),
        );
        // The blocking CCL plan returns only after canonical remap is complete; failures and
        // cancellation exit before fallback receives the converged status value.
        let upstream_ccl_status = 0;
        let fallback_options = ObjectMarkerOutOfCoreFallbackOptions {
            scratch_directory: workspace_directory.clone(),
            maximum_scratch_bytes: fallback_plan.scratch_bytes(),
            maximum_page_working_bytes: fallback_plan.maximum_page_working_bytes(),
            page_order,
            upstream_ccl_status,
        };
        let fallback_cancelled = |_| is_cancelled(PreparedMarkerPhase::MarkerFallback);
        let fallback_report = match options.scratch_io_counts.clone() {
            Some(counts) => fallback_plan.execute_with_scratch_io_counts(
                &mut stats_source,
                &mut markers_sink,
                &fallback_options,
                fallback_cancelled,
                counts,
            ),
            None => fallback_plan.execute(
                &mut stats_source,
                &mut markers_sink,
                &fallback_options,
                fallback_cancelled,
            ),
        }
        .map_err(PreparedMarkerError::MarkerFallback)?;
        markers_sink
            .finish()
            .map_err(PreparedMarkerError::ScratchIo)?;

        if is_cancelled(PreparedMarkerPhase::MarkerComponents) {
            return Err(PreparedMarkerError::Components(
                motionforge_algorithms::ObjectMarkerOutOfCoreRunError::Failed(
                    motionforge_algorithms::ObjectMarkerOutOfCoreFailure::Cancelled {
                        phase: motionforge_algorithms::ObjectMarkerOutOfCorePhase::ReadPages,
                    },
                ),
            ));
        }
        let mut markers_source = BytePlaneSource::new_with_scratch_io_counts(
            &markers_path,
            width,
            height,
            options.scratch_io_counts.clone(),
        )?;
        let mut marker_labels_sink = LabelPlaneSink::new_with_scratch_io_counts(
            &marker_labels_path,
            width,
            height,
            options.scratch_io_counts.clone(),
        );
        let marker_ccl_options = ObjectMarkerOutOfCoreCclOptions {
            scratch_directory: workspace_directory.clone(),
            maximum_scratch_bytes: ccl_plan.scratch_bytes(),
            maximum_page_working_bytes: ccl_plan.maximum_page_working_bytes(),
            connectivity: ObjectMarkerConnectivity::Eight,
            page_order,
        };
        let marker_ccl_cancelled = |_| is_cancelled(PreparedMarkerPhase::MarkerComponents);
        let marker_ccl_report = match options.scratch_io_counts.clone() {
            Some(counts) => ccl_plan.execute_with_scratch_io_counts(
                &mut markers_source,
                &mut marker_labels_sink,
                &marker_ccl_options,
                marker_ccl_cancelled,
                counts,
            ),
            None => ccl_plan.execute(
                &mut markers_source,
                &mut marker_labels_sink,
                &marker_ccl_options,
                marker_ccl_cancelled,
            ),
        }
        .map_err(PreparedMarkerError::Components)?;
        marker_labels_sink
            .finish()
            .map_err(PreparedMarkerError::ScratchIo)?;
        drop(markers_source);
        fs::remove_file(&markers_path).map_err(PreparedMarkerError::ScratchIo)?;

        if is_cancelled(PreparedMarkerPhase::WatershedInitialization) {
            return Err(PreparedMarkerError::WatershedInitialization(
                crate::watershed_page_session::ObjectWatershedPagedSessionError::Cancelled,
            ));
        }
        let mut mask_source = FilePlane::open_with_scratch_io_counts(
            &mask_path,
            width,
            height,
            1,
            options.scratch_io_counts.clone(),
        )?;
        let mut marker_label_source = FilePlane::open_with_scratch_io_counts(
            &marker_labels_path,
            width,
            height,
            4,
            options.scratch_io_counts.clone(),
        )?;
        let mut initial_writer = FilePlaneWriter::new_with_scratch_io_counts(
            initial_labels_path.clone(),
            width,
            height,
            4,
            options.scratch_io_counts.clone(),
        );
        initial_writer
            .begin([width, height])
            .map_err(PreparedMarkerError::ScratchIo)?;
        let mut has_foreground = false;
        let mut foreground_pixel_count = 0_u64;
        let mut has_marker = false;
        let mut page_y = 0;
        while page_y < height {
            let mut page_x = 0;
            while page_x < width {
                if is_cancelled(PreparedMarkerPhase::WatershedInitialization) {
                    return Err(PreparedMarkerError::WatershedInitialization(
                        crate::watershed_page_session::ObjectWatershedPagedSessionError::Cancelled,
                    ));
                }
                let extent = [
                    width.saturating_sub(page_x).min(options.page_width),
                    height.saturating_sub(page_y).min(options.page_height),
                ];
                let mask = mask_source.read_u8_page(width, height, [page_x, page_y], extent)?;
                let marker_labels =
                    marker_label_source.read_u32_page(width, height, [page_x, page_y], extent)?;
                let mut initial_labels = Vec::new();
                initial_labels
                    .try_reserve_exact(mask.len())
                    .map_err(|_| PreparedMarkerError::ArithmeticOverflow)?;
                for (foreground, marker) in mask.iter().copied().zip(marker_labels.iter().copied())
                {
                    has_foreground |= foreground != 0;
                    foreground_pixel_count += u64::from(foreground != 0);
                    has_marker |= marker != 0;
                    let foreground_red = if foreground == 0 { 0 } else { u8::MAX };
                    initial_labels.push(
                        crate::watershed_page_session::initial_watershed_label(
                            foreground_red,
                            marker,
                        )
                        .map_err(PreparedMarkerError::WatershedInitialization)?,
                    );
                }
                initial_writer
                    .write_u32_page([page_x, page_y], extent, &initial_labels)
                    .map_err(PreparedMarkerError::ScratchIo)?;
                page_x = page_x
                    .checked_add(extent[0])
                    .ok_or(PreparedMarkerError::ArithmeticOverflow)?;
            }
            page_y = page_y
                .checked_add(height.saturating_sub(page_y).min(options.page_height))
                .ok_or(PreparedMarkerError::ArithmeticOverflow)?;
        }
        initial_writer
            .commit()
            .map_err(PreparedMarkerError::ScratchIo)?;
        initial_writer
            .finish()
            .map_err(PreparedMarkerError::ScratchIo)?;
        drop(mask_source);
        drop(marker_label_source);

        let mask = FilePlane::open_with_scratch_io_counts(
            &mask_path,
            width,
            height,
            1,
            options.scratch_io_counts.clone(),
        )?;
        let distance = FilePlane::open_with_scratch_io_counts(
            &distance_path,
            width,
            height,
            4,
            options.scratch_io_counts.clone(),
        )?;
        let smoothed_distance = FilePlane::open_with_scratch_io_counts(
            &smoothed_distance_path,
            width,
            height,
            4,
            options.scratch_io_counts.clone(),
        )?;
        let foreground = FilePlane::open_with_scratch_io_counts(
            &foreground_path,
            width,
            height,
            1,
            options.scratch_io_counts.clone(),
        )?;
        let peaks = FilePlane::open_with_scratch_io_counts(
            &peaks_path,
            width,
            height,
            1,
            options.scratch_io_counts.clone(),
        )?;
        let labels = FilePlane::open_with_scratch_io_counts(
            &labels_path,
            width,
            height,
            4,
            options.scratch_io_counts.clone(),
        )?;
        let marker_labels = FilePlane::open_with_scratch_io_counts(
            &marker_labels_path,
            width,
            height,
            4,
            options.scratch_io_counts.clone(),
        )?;
        let initial_labels = FilePlane::open_with_scratch_io_counts(
            &initial_labels_path,
            width,
            height,
            4,
            options.scratch_io_counts.clone(),
        )?;
        Ok(PreparedMarkerInputs {
            workspace: workspace
                .take()
                .ok_or(PreparedMarkerError::ArithmeticOverflow)?,
            mask,
            distance,
            smoothed_distance,
            foreground,
            peaks,
            labels,
            marker_labels,
            initial_labels,
            foreground_ccl_report,
            fallback_report,
            marker_ccl_report,
            has_foreground,
            foreground_pixel_count,
            has_marker,
        })
    })();
    match operation {
        Err(failure) => match workspace {
            Some(workspace) => match workspace.cleanup() {
                Ok(()) => Err(failure),
                Err(cleanup) => Err(PreparedMarkerError::CleanupFailed {
                    failure: Box::new(failure),
                    cleanup,
                }),
            },
            None => Err(failure),
        },
        success => success,
    }
}

struct ScratchWorkspace {
    path: PathBuf,
}

impl ScratchWorkspace {
    fn create(parent: &Path) -> io::Result<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        for _ in 0..32 {
            let serial = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = parent.join(format!(
                "motionforge-object-marker-prepare-{}-{serial}",
                std::process::id()
            ));
            match fs::create_dir(&path) {
                Ok(()) => return Ok(Self { path }),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(error),
            }
        }
        Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "could not reserve a unique Object Marker scratch directory",
        ))
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn cleanup(&self) -> io::Result<()> {
        fs::remove_dir_all(&self.path)
    }
}

impl Drop for ScratchWorkspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

struct FilePlane {
    file: File,
    width: u32,
    height: u32,
    element_bytes: usize,
    scratch_io_counts: Option<ScratchIoByteCounts>,
}

impl FilePlane {
    fn open(
        path: &Path,
        width: u32,
        height: u32,
        element_bytes: usize,
    ) -> Result<Self, PreparedMarkerError> {
        Self::open_with_scratch_io_counts(path, width, height, element_bytes, None)
    }

    fn open_with_scratch_io_counts(
        path: &Path,
        width: u32,
        height: u32,
        element_bytes: usize,
        scratch_io_counts: Option<ScratchIoByteCounts>,
    ) -> Result<Self, PreparedMarkerError> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .map_err(PreparedMarkerError::ScratchIo)?;
        Ok(Self {
            file,
            width,
            height,
            element_bytes,
            scratch_io_counts,
        })
    }

    fn read_u8_page(
        &mut self,
        width: u32,
        height: u32,
        origin: [u32; 2],
        extent: [u32; 2],
    ) -> Result<Vec<u8>, PreparedMarkerError> {
        if self.element_bytes != 1 || width != self.width || height != self.height {
            return Err(PreparedMarkerError::InvalidPage);
        }
        let page_len = checked_page_len(extent)?;
        let mut output = vec![0_u8; page_len];
        self.read_rows(origin, extent, &mut output, 1)?;
        Ok(output)
    }

    fn read_f32_page(
        &mut self,
        width: u32,
        height: u32,
        origin: [u32; 2],
        extent: [u32; 2],
    ) -> Result<Vec<f32>, PreparedMarkerError> {
        if self.element_bytes != 4 || width != self.width || height != self.height {
            return Err(PreparedMarkerError::InvalidPage);
        }
        let page_len = checked_page_len(extent)?;
        let mut output = Vec::new();
        output
            .try_reserve_exact(page_len)
            .map_err(|_| PreparedMarkerError::ArithmeticOverflow)?;
        output.resize(page_len, 0.0);
        let row_bytes = usize::try_from(extent[0])
            .ok()
            .and_then(|w| w.checked_mul(4))
            .ok_or(PreparedMarkerError::ArithmeticOverflow)?;
        let mut row = Vec::new();
        row.try_reserve_exact(row_bytes)
            .map_err(|_| PreparedMarkerError::ArithmeticOverflow)?;
        row.resize(row_bytes, 0);
        validate_region(self.width, self.height, origin, extent)?;
        for local_y in 0..extent[1] {
            self.seek_row(origin[0], origin[1] + local_y, 4)?;
            self.file
                .read_exact(&mut row)
                .map_err(PreparedMarkerError::ScratchIo)?;
            if let Some(counts) = &self.scratch_io_counts {
                counts.record_read(row_bytes as u64);
            }
            for (local_x, bytes) in row.as_chunks::<4>().0.iter().enumerate() {
                output[local_y as usize * extent[0] as usize + local_x] =
                    f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            }
        }
        Ok(output)
    }

    fn read_u32_page(
        &mut self,
        width: u32,
        height: u32,
        origin: [u32; 2],
        extent: [u32; 2],
    ) -> Result<Vec<u32>, PreparedMarkerError> {
        if self.element_bytes != 4 || width != self.width || height != self.height {
            return Err(PreparedMarkerError::InvalidPage);
        }
        let page_len = checked_page_len(extent)?;
        let mut output = Vec::new();
        output
            .try_reserve_exact(page_len)
            .map_err(|_| PreparedMarkerError::ArithmeticOverflow)?;
        output.resize(page_len, 0);
        self.read_u32_into(origin, extent, &mut output)?;
        Ok(output)
    }

    fn read_rows(
        &mut self,
        origin: [u32; 2],
        extent: [u32; 2],
        output: &mut [u8],
        element_bytes: usize,
    ) -> Result<(), PreparedMarkerError> {
        validate_region(self.width, self.height, origin, extent)?;
        let row_bytes = usize::try_from(extent[0])
            .ok()
            .and_then(|width| width.checked_mul(element_bytes))
            .ok_or(PreparedMarkerError::ArithmeticOverflow)?;
        if output.len()
            != row_bytes
                .checked_mul(extent[1] as usize)
                .ok_or(PreparedMarkerError::ArithmeticOverflow)?
        {
            return Err(PreparedMarkerError::InvalidPage);
        }
        for local_y in 0..extent[1] {
            self.seek_row(origin[0], origin[1] + local_y, element_bytes)?;
            let start = local_y as usize * row_bytes;
            self.file
                .read_exact(&mut output[start..start + row_bytes])
                .map_err(PreparedMarkerError::ScratchIo)?;
            if let Some(counts) = &self.scratch_io_counts {
                counts.record_read(row_bytes as u64);
            }
        }
        Ok(())
    }

    fn seek_row(
        &mut self,
        x: u32,
        y: u32,
        element_bytes: usize,
    ) -> Result<(), PreparedMarkerError> {
        let pixel = u64::from(y)
            .checked_mul(u64::from(self.width))
            .and_then(|row| row.checked_add(u64::from(x)))
            .ok_or(PreparedMarkerError::ArithmeticOverflow)?;
        let offset = pixel
            .checked_mul(element_bytes as u64)
            .ok_or(PreparedMarkerError::ArithmeticOverflow)?;
        self.file
            .seek(SeekFrom::Start(offset))
            .map_err(PreparedMarkerError::ScratchIo)?;
        Ok(())
    }
}

pub(crate) fn should_collect_sparse_edge_slots(width: u32, height: u32, labels: &[u32]) -> bool {
    const SAMPLE_STEP: usize = 251;
    let Some(pixel_count) = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|pixels| usize::try_from(pixels).ok())
        .filter(|&pixels| pixels > 0 && labels.len() == pixels)
    else {
        return false;
    };
    let mut sampled_pixels = 0usize;
    let mut sampled_edges = 0usize;
    for index in (0..pixel_count).step_by(SAMPLE_STEP) {
        sampled_pixels += 1;
        let label = labels[index];
        if label <= 1 || label == u32::MAX {
            continue;
        }
        let x = index % width as usize;
        let y = index / width as usize;
        let neighbors = [
            (y > 0).then(|| index - width as usize),
            (x + 1 < width as usize).then(|| index + 1),
            (y + 1 < height as usize).then(|| index + width as usize),
            (x > 0).then(|| index - 1),
        ];
        sampled_edges += neighbors
            .into_iter()
            .filter(|neighbor| neighbor.map_or(1, |neighbor| labels[neighbor]) != label)
            .count();
    }
    sampled_edges.saturating_mul(667) <= sampled_pixels
}

pub(crate) fn serialize_object_labels_and_collect_edge_slots(
    width: u32,
    height: u32,
    labels: &[u32],
    maximum_active_edges: usize,
) -> Option<(Vec<u8>, Option<Vec<u32>>)> {
    let pixel_count = usize::try_from(u64::from(width).checked_mul(u64::from(height))?).ok()?;
    if pixel_count == 0 || labels.len() != pixel_count {
        return None;
    }
    let width = usize::try_from(width).ok()?;
    let height = usize::try_from(height).ok()?;
    let byte_capacity = pixel_count.checked_add(1)?.checked_mul(4)?;
    let mut label_bytes = Vec::with_capacity(byte_capacity);
    let mut active_slots = Vec::with_capacity(maximum_active_edges);
    let mut exceeds_edge_limit = false;
    for (index, &label) in labels.iter().enumerate() {
        label_bytes.extend_from_slice(&label.to_ne_bytes());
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
        let first_slot = u32::try_from(index).ok()?.checked_mul(4)?;
        for (direction, neighbor) in neighbors.into_iter().enumerate() {
            if neighbor.map_or(1, |neighbor| labels[neighbor]) != label {
                if active_slots.len() == maximum_active_edges {
                    exceeds_edge_limit = true;
                    active_slots.clear();
                } else if !exceeds_edge_limit {
                    active_slots.push(first_slot.checked_add(u32::try_from(direction).ok()?)?);
                }
            }
        }
    }
    label_bytes.extend_from_slice(&0_u32.to_ne_bytes());
    Some((label_bytes, (!exceeds_edge_limit).then_some(active_slots)))
}

pub(crate) fn serialize_object_labels_and_count_edges(
    width: u32,
    height: u32,
    labels: &[u32],
) -> Option<(Vec<u8>, u32)> {
    let pixel_count = usize::try_from(u64::from(width).checked_mul(u64::from(height))?).ok()?;
    if pixel_count == 0 || labels.len() != pixel_count {
        return None;
    }
    let width = usize::try_from(width).ok()?;
    let height = usize::try_from(height).ok()?;
    let byte_capacity = pixel_count.checked_add(1)?.checked_mul(4)?;
    let mut label_bytes = Vec::with_capacity(byte_capacity);
    let mut edge_count = 0_u32;
    for (index, &label) in labels.iter().enumerate() {
        label_bytes.extend_from_slice(&label.to_ne_bytes());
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
        for neighbor in neighbors {
            if neighbor.map_or(1, |neighbor| labels[neighbor]) != label {
                edge_count = edge_count.checked_add(1)?;
            }
        }
    }
    label_bytes.extend_from_slice(&0_u32.to_ne_bytes());
    Some((label_bytes, edge_count))
}

fn count_object_label_edge_slots(width: u32, height: u32, labels: &[u32]) -> Option<u32> {
    serialize_object_labels_and_count_edges(width, height, labels).map(|(_, edge_count)| edge_count)
}

fn checked_page_len(extent: [u32; 2]) -> Result<usize, PreparedMarkerError> {
    usize::try_from(extent[0])
        .ok()
        .and_then(|width| width.checked_mul(extent[1] as usize))
        .ok_or(PreparedMarkerError::ArithmeticOverflow)
}

fn validate_region(
    width: u32,
    height: u32,
    origin: [u32; 2],
    extent: [u32; 2],
) -> Result<(), PreparedMarkerError> {
    if extent[0] == 0
        || extent[1] == 0
        || origin[0]
            .checked_add(extent[0])
            .is_none_or(|right| right > width)
        || origin[1]
            .checked_add(extent[1])
            .is_none_or(|bottom| bottom > height)
    {
        return Err(PreparedMarkerError::InvalidPage);
    }
    Ok(())
}

struct BytePlaneSink {
    plane: FilePlaneWriter,
}

impl BytePlaneSink {
    fn new(path: &Path, width: u32, height: u32) -> Self {
        Self::new_with_scratch_io_counts(path, width, height, None)
    }

    fn new_with_scratch_io_counts(
        path: &Path,
        width: u32,
        height: u32,
        counts: Option<ScratchIoByteCounts>,
    ) -> Self {
        Self {
            plane: FilePlaneWriter::new_with_scratch_io_counts(
                path.to_path_buf(),
                width,
                height,
                1,
                counts,
            ),
        }
    }

    fn finish(self) -> io::Result<()> {
        self.plane.finish()
    }
}

impl ObjectMarkerOutOfCoreMaskPageSink for BytePlaneSink {
    fn begin(&mut self, extent: [u32; 2], _page_count: u64) -> io::Result<()> {
        self.plane.begin(extent)
    }

    fn write_page(
        &mut self,
        page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        values: &[u8],
    ) -> io::Result<()> {
        self.plane.write_u8_page(page_index, origin, extent, values)
    }

    fn commit(&mut self) -> io::Result<()> {
        self.plane.commit()
    }

    fn abort(&mut self) -> io::Result<()> {
        self.plane.abort()
    }
}

impl ObjectMarkerOutOfCorePeaksPageSink for BytePlaneSink {
    fn begin(&mut self, extent: [u32; 2], _page_count: u64) -> io::Result<()> {
        self.plane.begin(extent)
    }

    fn write_page(
        &mut self,
        page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        values: &[u8],
    ) -> io::Result<()> {
        self.plane.write_u8_page(page_index, origin, extent, values)
    }

    fn commit(&mut self) -> io::Result<()> {
        self.plane.commit()
    }

    fn abort(&mut self) -> io::Result<()> {
        self.plane.abort()
    }
}

struct PeaksAndDistanceSink {
    peaks: BytePlaneSink,
    smoothed_distance: FilePlaneWriter,
}

impl PeaksAndDistanceSink {
    fn new(peaks_path: &Path, distance_path: &Path, width: u32, height: u32) -> Self {
        Self::new_with_scratch_io_counts(peaks_path, distance_path, width, height, None)
    }

    fn new_with_scratch_io_counts(
        peaks_path: &Path,
        distance_path: &Path,
        width: u32,
        height: u32,
        counts: Option<ScratchIoByteCounts>,
    ) -> Self {
        Self {
            peaks: BytePlaneSink::new_with_scratch_io_counts(
                peaks_path,
                width,
                height,
                counts.clone(),
            ),
            smoothed_distance: FilePlaneWriter::new_with_scratch_io_counts(
                distance_path.to_path_buf(),
                width,
                height,
                4,
                counts,
            ),
        }
    }

    fn finish(self) -> io::Result<()> {
        self.peaks.finish()?;
        self.smoothed_distance.finish()
    }
}

impl ObjectMarkerOutOfCorePeaksPageSink for PeaksAndDistanceSink {
    fn begin(&mut self, extent: [u32; 2], page_count: u64) -> io::Result<()> {
        ObjectMarkerOutOfCorePeaksPageSink::begin(&mut self.peaks, extent, page_count)?;
        if let Err(error) = self.smoothed_distance.begin(extent) {
            let _ = ObjectMarkerOutOfCorePeaksPageSink::abort(&mut self.peaks);
            return Err(error);
        }
        Ok(())
    }

    fn write_page(
        &mut self,
        page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        peaks: &[u8],
    ) -> io::Result<()> {
        self.peaks
            .plane
            .write_u8_page(page_index, origin, extent, peaks)
    }

    fn wants_smoothed_distance(&self) -> bool {
        true
    }

    fn write_smoothed_distance_page(
        &mut self,
        _page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        distance: &[f32],
    ) -> io::Result<()> {
        self.smoothed_distance
            .write_f32_page(origin, extent, distance)
    }

    fn commit(&mut self) -> io::Result<()> {
        ObjectMarkerOutOfCorePeaksPageSink::commit(&mut self.peaks)?;
        self.smoothed_distance.commit()
    }

    fn abort(&mut self) -> io::Result<()> {
        let peaks = ObjectMarkerOutOfCorePeaksPageSink::abort(&mut self.peaks);
        let distance = self.smoothed_distance.abort();
        peaks.and(distance)
    }
}

impl ObjectMarkerOutOfCoreStatsPageSink for BytePlaneSink {
    fn begin(&mut self, extent: [u32; 2], _page_count: u64) -> io::Result<()> {
        self.plane.begin(extent)
    }

    fn write_page(
        &mut self,
        page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        markers: &[u8],
    ) -> io::Result<()> {
        self.plane
            .write_u8_page(page_index, origin, extent, markers)
    }

    fn commit(&mut self) -> io::Result<()> {
        self.plane.commit()
    }

    fn abort(&mut self) -> io::Result<()> {
        self.plane.abort()
    }
}

struct LabelPlaneSink {
    plane: FilePlaneWriter,
}

impl LabelPlaneSink {
    fn new(path: &Path, width: u32, height: u32) -> Self {
        Self::new_with_scratch_io_counts(path, width, height, None)
    }

    fn new_with_scratch_io_counts(
        path: &Path,
        width: u32,
        height: u32,
        counts: Option<ScratchIoByteCounts>,
    ) -> Self {
        Self {
            plane: FilePlaneWriter::new_with_scratch_io_counts(
                path.to_path_buf(),
                width,
                height,
                4,
                counts,
            ),
        }
    }

    fn finish(self) -> io::Result<()> {
        self.plane.finish()
    }
}

impl ObjectMarkerOutOfCorePageSink for LabelPlaneSink {
    fn begin(&mut self, extent: [u32; 2], _page_count: u64) -> io::Result<()> {
        self.plane.begin(extent)
    }

    fn write_page(
        &mut self,
        _page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        labels: &[u32],
    ) -> io::Result<()> {
        self.plane.write_u32_page(origin, extent, labels)
    }

    fn commit(&mut self) -> io::Result<()> {
        self.plane.commit()
    }

    fn abort(&mut self) -> io::Result<()> {
        self.plane.abort()
    }
}

struct FilePlaneWriter {
    path: PathBuf,
    width: u32,
    height: u32,
    element_bytes: usize,
    file: Option<File>,
    committed: bool,
    scratch_io_counts: Option<ScratchIoByteCounts>,
}

impl FilePlaneWriter {
    fn new(path: PathBuf, width: u32, height: u32, element_bytes: usize) -> Self {
        Self::new_with_scratch_io_counts(path, width, height, element_bytes, None)
    }

    fn new_with_scratch_io_counts(
        path: PathBuf,
        width: u32,
        height: u32,
        element_bytes: usize,
        scratch_io_counts: Option<ScratchIoByteCounts>,
    ) -> Self {
        Self {
            path,
            width,
            height,
            element_bytes,
            file: None,
            committed: false,
            scratch_io_counts,
        }
    }

    fn begin(&mut self, extent: [u32; 2]) -> io::Result<()> {
        if extent != [self.width, self.height] || self.file.is_some() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid plane extent",
            ));
        }
        let byte_len = u64::from(self.width)
            .checked_mul(u64::from(self.height))
            .and_then(|pixels| pixels.checked_mul(self.element_bytes as u64))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "plane size overflow"))?;
        let file = OpenOptions::new()
            .create_new(true)
            .read(true)
            .write(true)
            .open(&self.path)?;
        if let Err(error) = file.set_len(byte_len) {
            drop(file);
            let _ = fs::remove_file(&self.path);
            return Err(error);
        }
        self.file = Some(file);
        Ok(())
    }

    fn write_u8_page(
        &mut self,
        _page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        values: &[u8],
    ) -> io::Result<()> {
        if self.element_bytes != 1 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "not a byte plane",
            ));
        }
        validate_region(self.width, self.height, origin, extent)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid page region"))?;
        let row_bytes = extent[0] as usize;
        let expected_len = row_bytes
            .checked_mul(extent[1] as usize)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "page size overflow"))?;
        if values.len() != expected_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid page length",
            ));
        }
        let file = self.file.as_mut().ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "plane transaction not begun")
        })?;
        for row in 0..extent[1] as usize {
            let offset =
                u64::from(origin[1] + row as u32) * u64::from(self.width) + u64::from(origin[0]);
            file.seek(SeekFrom::Start(offset))?;
            let start = row * row_bytes;
            file.write_all(&values[start..start + row_bytes])?;
            if let Some(counts) = &self.scratch_io_counts {
                counts.record_written(row_bytes as u64);
            }
        }
        Ok(())
    }

    fn write_f32_page(
        &mut self,
        origin: [u32; 2],
        extent: [u32; 2],
        values: &[f32],
    ) -> io::Result<()> {
        let expected_len = (extent[0] as usize)
            .checked_mul(extent[1] as usize)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "page size overflow"))?;
        if self.element_bytes != 4 || values.len() != expected_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid scalar page",
            ));
        }
        validate_region(self.width, self.height, origin, extent)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid page region"))?;
        let row_bytes = (extent[0] as usize)
            .checked_mul(4)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "row size overflow"))?;
        let mut row = Vec::new();
        row.try_reserve_exact(row_bytes)
            .map_err(|_| io::Error::other("could not allocate scalar page row"))?;
        row.resize(row_bytes, 0);
        let file = self.file.as_mut().ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "plane transaction not begun")
        })?;
        for local_y in 0..extent[1] as usize {
            for (local_x, value) in values
                [local_y * extent[0] as usize..(local_y + 1) * extent[0] as usize]
                .iter()
                .enumerate()
            {
                let start = local_x * 4;
                row[start..start + 4].copy_from_slice(&value.to_le_bytes());
            }
            let pixel_offset = u64::from(origin[1] + local_y as u32)
                .checked_mul(u64::from(self.width))
                .and_then(|offset| offset.checked_add(u64::from(origin[0])))
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "offset overflow"))?;
            let byte_offset = pixel_offset
                .checked_mul(4)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "offset overflow"))?;
            file.seek(SeekFrom::Start(byte_offset))?;
            file.write_all(&row)?;
            if let Some(counts) = &self.scratch_io_counts {
                counts.record_written(row.len() as u64);
            }
        }
        Ok(())
    }

    fn write_u32_page(
        &mut self,
        origin: [u32; 2],
        extent: [u32; 2],
        values: &[u32],
    ) -> io::Result<()> {
        let expected_len = (extent[0] as usize)
            .checked_mul(extent[1] as usize)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "page size overflow"))?;
        if self.element_bytes != 4 || values.len() != expected_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid label page",
            ));
        }
        validate_region(self.width, self.height, origin, extent)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid page region"))?;
        let row_bytes = (extent[0] as usize)
            .checked_mul(4)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "row size overflow"))?;
        let mut row = Vec::new();
        row.try_reserve_exact(row_bytes)
            .map_err(|_| io::Error::other("could not allocate label page row"))?;
        row.resize(row_bytes, 0);
        let file = self.file.as_mut().ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "plane transaction not begun")
        })?;
        for local_y in 0..extent[1] as usize {
            for (local_x, value) in values
                [local_y * extent[0] as usize..(local_y + 1) * extent[0] as usize]
                .iter()
                .enumerate()
            {
                let start = local_x * 4;
                row[start..start + 4].copy_from_slice(&value.to_le_bytes());
            }
            let pixel_offset = u64::from(origin[1] + local_y as u32)
                .checked_mul(u64::from(self.width))
                .and_then(|offset| offset.checked_add(u64::from(origin[0])))
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "offset overflow"))?;
            let byte_offset = pixel_offset
                .checked_mul(4)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "offset overflow"))?;
            file.seek(SeekFrom::Start(byte_offset))?;
            file.write_all(&row)?;
            if let Some(counts) = &self.scratch_io_counts {
                counts.record_written(row.len() as u64);
            }
        }
        Ok(())
    }

    fn commit(&mut self) -> io::Result<()> {
        self.file
            .as_mut()
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "plane transaction not begun")
            })?
            .flush()?;
        self.committed = true;
        Ok(())
    }

    fn abort(&mut self) -> io::Result<()> {
        self.file = None;
        if self.path.exists() {
            fs::remove_file(&self.path)?;
        }
        self.committed = false;
        Ok(())
    }

    fn finish(mut self) -> io::Result<()> {
        if !self.committed {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "plane did not commit",
            ));
        }
        self.file
            .as_mut()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "plane file is closed"))?
            .flush()
    }
}

struct BytePlaneSource {
    plane: FilePlane,
}

impl BytePlaneSource {
    fn new(path: &Path, width: u32, height: u32) -> Result<Self, PreparedMarkerError> {
        Self::new_with_scratch_io_counts(path, width, height, None)
    }

    fn new_with_scratch_io_counts(
        path: &Path,
        width: u32,
        height: u32,
        counts: Option<ScratchIoByteCounts>,
    ) -> Result<Self, PreparedMarkerError> {
        Ok(Self {
            plane: FilePlane::open_with_scratch_io_counts(path, width, height, 1, counts)?,
        })
    }
}

impl ObjectMarkerOutOfCoreDistancePageSource for BytePlaneSource {
    fn read_page(
        &mut self,
        _page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        destination: &mut [u8],
    ) -> io::Result<()> {
        self.plane
            .read_rows(origin, extent, destination, 1)
            .map_err(to_io_error)
    }
}

impl ObjectMarkerOutOfCorePageSource for BytePlaneSource {
    fn read_page(
        &mut self,
        _page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        destination: &mut [u8],
    ) -> io::Result<()> {
        self.plane
            .read_rows(origin, extent, destination, 1)
            .map_err(to_io_error)
    }
}

struct DistancePlaneSink {
    distance: FilePlaneWriter,
    foreground: FilePlaneWriter,
}

impl DistancePlaneSink {
    fn new(distance_path: &Path, foreground_path: &Path, width: u32, height: u32) -> Self {
        Self::new_with_scratch_io_counts(distance_path, foreground_path, width, height, None)
    }

    fn new_with_scratch_io_counts(
        distance_path: &Path,
        foreground_path: &Path,
        width: u32,
        height: u32,
        counts: Option<ScratchIoByteCounts>,
    ) -> Self {
        Self {
            distance: FilePlaneWriter::new_with_scratch_io_counts(
                distance_path.to_path_buf(),
                width,
                height,
                4,
                counts.clone(),
            ),
            foreground: FilePlaneWriter::new_with_scratch_io_counts(
                foreground_path.to_path_buf(),
                width,
                height,
                1,
                counts,
            ),
        }
    }

    fn finish(self) -> io::Result<()> {
        self.distance.finish()?;
        self.foreground.finish()
    }
}

impl ObjectMarkerOutOfCoreDistancePageSink for DistancePlaneSink {
    fn begin(&mut self, extent: [u32; 2], page_count: u64) -> io::Result<()> {
        self.distance.begin(extent)?;
        if let Err(error) = self.foreground.begin(extent) {
            let _ = self.distance.abort();
            return Err(error);
        }
        let _ = page_count;
        Ok(())
    }

    fn write_page(
        &mut self,
        page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        distance: &[f32],
        foreground: &[u8],
    ) -> io::Result<()> {
        self.distance.write_f32_page(origin, extent, distance)?;
        self.foreground
            .write_u8_page(page_index, origin, extent, foreground)
    }

    fn commit(&mut self) -> io::Result<()> {
        self.distance.commit()?;
        self.foreground.commit()
    }

    fn abort(&mut self) -> io::Result<()> {
        let distance = self.distance.abort();
        let foreground = self.foreground.abort();
        distance.and(foreground)
    }
}

struct DistanceForegroundSource {
    distance: FilePlane,
    foreground: FilePlane,
}

impl DistanceForegroundSource {
    fn new(
        distance_path: &Path,
        foreground_path: &Path,
        width: u32,
        height: u32,
    ) -> Result<Self, PreparedMarkerError> {
        Self::new_with_scratch_io_counts(distance_path, foreground_path, width, height, None)
    }

    fn new_with_scratch_io_counts(
        distance_path: &Path,
        foreground_path: &Path,
        width: u32,
        height: u32,
        counts: Option<ScratchIoByteCounts>,
    ) -> Result<Self, PreparedMarkerError> {
        Ok(Self {
            distance: FilePlane::open_with_scratch_io_counts(
                distance_path,
                width,
                height,
                4,
                counts.clone(),
            )?,
            foreground: FilePlane::open_with_scratch_io_counts(
                foreground_path,
                width,
                height,
                1,
                counts,
            )?,
        })
    }
}

impl ObjectMarkerOutOfCorePeaksPageSource for DistanceForegroundSource {
    fn read_page(
        &mut self,
        _page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        distance: &mut [f32],
        foreground: &mut [u8],
    ) -> io::Result<usize> {
        self.distance
            .read_f32_into(origin, extent, distance)
            .map_err(to_io_error)?;
        self.foreground
            .read_rows(origin, extent, foreground, 1)
            .map_err(to_io_error)?;
        Ok(distance.len())
    }
}

impl FilePlane {
    fn read_f32_into(
        &mut self,
        origin: [u32; 2],
        extent: [u32; 2],
        output: &mut [f32],
    ) -> Result<(), PreparedMarkerError> {
        validate_region(self.width, self.height, origin, extent)?;
        if self.element_bytes != 4 || output.len() != checked_page_len(extent)? {
            return Err(PreparedMarkerError::InvalidPage);
        }
        let row_bytes = usize::try_from(extent[0])
            .ok()
            .and_then(|width| width.checked_mul(4))
            .ok_or(PreparedMarkerError::ArithmeticOverflow)?;
        let mut row = Vec::new();
        row.try_reserve_exact(row_bytes)
            .map_err(|_| PreparedMarkerError::ArithmeticOverflow)?;
        row.resize(row_bytes, 0);
        for local_y in 0..extent[1] {
            self.seek_row(origin[0], origin[1] + local_y, 4)?;
            self.file
                .read_exact(&mut row)
                .map_err(PreparedMarkerError::ScratchIo)?;
            if let Some(counts) = &self.scratch_io_counts {
                counts.record_read(row_bytes as u64);
            }
            for (local_x, bytes) in row.as_chunks::<4>().0.iter().enumerate() {
                output[local_y as usize * extent[0] as usize + local_x] =
                    f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            }
        }
        Ok(())
    }

    fn read_u32_into(
        &mut self,
        origin: [u32; 2],
        extent: [u32; 2],
        output: &mut [u32],
    ) -> Result<(), PreparedMarkerError> {
        validate_region(self.width, self.height, origin, extent)?;
        if self.element_bytes != 4 || output.len() != checked_page_len(extent)? {
            return Err(PreparedMarkerError::InvalidPage);
        }
        let row_bytes = usize::try_from(extent[0])
            .ok()
            .and_then(|width| width.checked_mul(4))
            .ok_or(PreparedMarkerError::ArithmeticOverflow)?;
        let mut row = Vec::new();
        row.try_reserve_exact(row_bytes)
            .map_err(|_| PreparedMarkerError::ArithmeticOverflow)?;
        row.resize(row_bytes, 0);
        for local_y in 0..extent[1] {
            self.seek_row(origin[0], origin[1] + local_y, 4)?;
            self.file
                .read_exact(&mut row)
                .map_err(PreparedMarkerError::ScratchIo)?;
            if let Some(counts) = &self.scratch_io_counts {
                counts.record_read(row_bytes as u64);
            }
            for (local_x, bytes) in row.as_chunks::<4>().0.iter().enumerate() {
                output[local_y as usize * extent[0] as usize + local_x] =
                    u32::from_le_bytes(*bytes);
            }
        }
        Ok(())
    }
}

impl ObjectMarkerOutOfCoreDistancePageSink for BytePlaneSink {
    fn begin(&mut self, extent: [u32; 2], _page_count: u64) -> io::Result<()> {
        self.plane.begin(extent)
    }

    fn write_page(
        &mut self,
        page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        _distance: &[f32],
        foreground: &[u8],
    ) -> io::Result<()> {
        self.plane
            .write_u8_page(page_index, origin, extent, foreground)
    }

    fn commit(&mut self) -> io::Result<()> {
        self.plane.commit()
    }

    fn abort(&mut self) -> io::Result<()> {
        self.plane.abort()
    }
}

struct StatsPlaneSource {
    labels: FilePlane,
    distances: FilePlane,
    peaks: FilePlane,
}

impl StatsPlaneSource {
    fn new(
        labels_path: &Path,
        distance_path: &Path,
        peaks_path: &Path,
        width: u32,
        height: u32,
    ) -> Result<Self, PreparedMarkerError> {
        Self::new_with_scratch_io_counts(
            labels_path,
            distance_path,
            peaks_path,
            width,
            height,
            None,
        )
    }

    fn new_with_scratch_io_counts(
        labels_path: &Path,
        distance_path: &Path,
        peaks_path: &Path,
        width: u32,
        height: u32,
        counts: Option<ScratchIoByteCounts>,
    ) -> Result<Self, PreparedMarkerError> {
        Ok(Self {
            labels: FilePlane::open_with_scratch_io_counts(
                labels_path,
                width,
                height,
                4,
                counts.clone(),
            )?,
            distances: FilePlane::open_with_scratch_io_counts(
                distance_path,
                width,
                height,
                4,
                counts.clone(),
            )?,
            peaks: FilePlane::open_with_scratch_io_counts(peaks_path, width, height, 1, counts)?,
        })
    }
}

impl ObjectMarkerOutOfCoreStatsPageSource for StatsPlaneSource {
    fn read_page(
        &mut self,
        _page_index: u64,
        origin: [u32; 2],
        extent: [u32; 2],
        labels: &mut [u32],
        distances: &mut [f32],
        explicit_peaks: &mut [u8],
    ) -> io::Result<()> {
        self.labels
            .read_u32_into(origin, extent, labels)
            .map_err(to_io_error)?;
        self.distances
            .read_f32_into(origin, extent, distances)
            .map_err(to_io_error)?;
        self.peaks
            .read_rows(origin, extent, explicit_peaks, 1)
            .map_err(to_io_error)
    }
}

fn to_io_error(error: PreparedMarkerError) -> io::Error {
    io::Error::other(error)
}

impl Drop for FilePlaneWriter {
    fn drop(&mut self) {
        if !self.committed {
            self.file = None;
            let _ = fs::remove_file(&self.path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn label_edge_capacity_counts_each_object_side_and_image_border_once() {
        let labels = [2, 2, 1, 2, 3, 1];
        let (serialized, active_slots) =
            serialize_object_labels_and_collect_edge_slots(3, 2, &labels, 12).unwrap();

        assert_eq!(count_object_label_edge_slots(3, 2, &labels), Some(12));
        assert_eq!(
            active_slots,
            Some(vec![0, 3, 4, 5, 6, 13, 14, 15, 16, 17, 18, 19])
        );
        assert_eq!(serialized.len(), 7 * 4);
        assert_eq!(
            serialized[serialized.len() - 4..],
            0_u32.to_ne_bytes(),
            "the fused serialization retains the zero status word"
        );
        assert_eq!(count_object_label_edge_slots(3, 2, &labels[..5]), None);
        assert_eq!(count_object_label_edge_slots(0, 2, &[]), None);

        let (bounded_serialized, bounded_slots) =
            serialize_object_labels_and_collect_edge_slots(3, 2, &labels, 11).unwrap();
        assert_eq!(bounded_serialized, serialized);
        assert_eq!(bounded_slots, None);
    }

    #[test]
    fn sparse_edge_probe_skips_high_perimeter_masks_and_keeps_sparse_masks() {
        let sparse = [1, 1, 1, 1, 2, 1, 1, 1, 1];
        let fragmented = (0..64)
            .map(|index| u32::from((index % 8 < 4) == (index / 8 < 4)) + 1)
            .collect::<Vec<_>>();

        assert!(should_collect_sparse_edge_slots(3, 3, &sparse));
        assert!(!should_collect_sparse_edge_slots(8, 8, &fragmented));
    }
    use motionforge_algorithms::{
        ObjectMarkerOutOfCoreMaskPageSource, ObjectMarkerOutOfCorePageOrder,
    };
    use motionforge_core::PixelFormat;
    use std::io;

    struct OnePixelSource {
        pixel: Vec<u8>,
        reads: usize,
    }

    struct ImagePageSource {
        width: u32,
        height: u32,
        bytes: Vec<u8>,
        requests: Vec<u64>,
        fail_at: Option<u64>,
    }

    impl ObjectMarkerOutOfCoreMaskPageSource for ImagePageSource {
        fn read_page(
            &mut self,
            page_index: u64,
            origin: [u32; 2],
            extent: [u32; 2],
            destination: &mut [u8],
        ) -> io::Result<usize> {
            self.requests.push(page_index);
            if self.fail_at == Some(page_index) {
                return Err(io::Error::other("injected raw page failure"));
            }
            let bytes_per_pixel = PixelFormat::Rgba8.bytes_per_texel();
            let row_bytes = extent[0] as usize * bytes_per_pixel;
            assert_eq!(destination.len(), row_bytes * extent[1] as usize);
            for row in 0..extent[1] {
                let source_start =
                    ((origin[1] + row) * self.width + origin[0]) as usize * bytes_per_pixel;
                let destination_start = row as usize * row_bytes;
                destination[destination_start..destination_start + row_bytes]
                    .copy_from_slice(&self.bytes[source_start..source_start + row_bytes]);
            }
            Ok(destination.len())
        }
    }

    fn test_scratch_directory() -> PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "motionforge-ooc-pipeline-test-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        path
    }

    fn two_component_source(fail_at: Option<u64>) -> ImagePageSource {
        let width = 20_u32;
        let height = 10_u32;
        let mut bytes = vec![0_u8; width as usize * height as usize * 4];
        for (x, y) in [(1, 1)]
            .into_iter()
            .chain((2..6).flat_map(|y| (10..14).map(move |x| (x, y))))
        {
            let start = ((y * width + x) * 4) as usize;
            bytes[start..start + 4].fill(u8::MAX);
        }
        ImagePageSource {
            width,
            height,
            bytes,
            requests: Vec::new(),
            fail_at,
        }
    }

    fn tiny_component_config() -> ObjectMarkerConfig {
        ObjectMarkerConfig {
            threshold: 128,
            mask_source: ObjectMarkerMaskSource::Luminance,
            cleanup_shape: ObjectMarkerCleanupShape::Rectangle,
            cleanup_radius: 0,
            peak_radius: 2,
            ..ObjectMarkerConfig::default()
        }
    }

    fn tiny_component_options(scratch_directory: &Path) -> PreparedMarkerOptions<'_> {
        PreparedMarkerOptions {
            page_width: 8,
            page_height: 8,
            page_order: ObjectMarkerOutOfCorePageOrder::Reverse,
            scratch_directory,
            maximum_scratch_bytes: 1 << 24,
            maximum_page_working_bytes: 1 << 20,
            scratch_io_counts: None,
        }
    }

    #[test]
    fn prepared_marker_records_foreground_density_and_existing_component_count() {
        let scratch = test_scratch_directory();
        let mut source = two_component_source(None);
        let (width, height) = (source.width, source.height);
        let prepared = prepare_marker_inputs(
            &mut source,
            width,
            height,
            PixelFormat::Rgba8,
            tiny_component_config(),
            tiny_component_options(&scratch),
            |_| false,
        )
        .unwrap();

        assert_eq!(prepared.foreground_pixel_count, 17);
        assert_eq!(prepared.foreground_ccl_report.component_count, 2);
        prepared.try_cleanup().unwrap();
        fs::remove_dir(scratch).unwrap();
    }

    #[test]
    fn reused_opened_mask_skips_source_reads_and_matches_ooc_preparation() {
        let baseline_scratch = test_scratch_directory();
        let reused_scratch = test_scratch_directory();
        let baseline_source = two_component_source(None);
        let (width, height) = (baseline_source.width, baseline_source.height);
        let mut baseline_source = baseline_source;
        let config = ObjectMarkerConfig::default();
        let mut baseline = prepare_marker_inputs(
            &mut baseline_source,
            width,
            height,
            PixelFormat::Rgba8,
            config,
            tiny_component_options(&baseline_scratch),
            |_| false,
        )
        .unwrap();

        let expected_mask = baseline.mask_page([0, 0], [width, height]).unwrap();
        let source_image = two_component_source(None);
        let mut reused_source = source_image;
        let mut reused = prepare_marker_inputs_with_opened_mask(
            &mut reused_source,
            PreparedMarkerInputContext {
                width,
                height,
                format: PixelFormat::Rgba8,
                config,
                options: tiny_component_options(&reused_scratch),
                opened_mask: Some(expected_mask.clone()),
            },
            |_| false,
        )
        .unwrap();

        assert!(reused_source.requests.is_empty());
        assert_eq!(
            reused.mask_page([0, 0], [width, height]).unwrap(),
            expected_mask
        );
        assert_eq!(
            reused.labels_page([0, 0], [width, height]).unwrap(),
            baseline.labels_page([0, 0], [width, height]).unwrap()
        );
        assert_eq!(
            reused.foreground_pixel_count,
            baseline.foreground_pixel_count
        );

        let cancelled_scratch = test_scratch_directory();
        let mut cancelled_source = two_component_source(None);
        let cancelled = prepare_marker_inputs_with_opened_mask(
            &mut cancelled_source,
            PreparedMarkerInputContext {
                width,
                height,
                format: PixelFormat::Rgba8,
                config,
                options: tiny_component_options(&cancelled_scratch),
                opened_mask: Some(reused.mask_page([0, 0], [width, height]).unwrap()),
            },
            |phase| phase == PreparedMarkerPhase::ThresholdAndOpening,
        );
        assert!(matches!(
            cancelled,
            Err(PreparedMarkerError::Mask(
                motionforge_algorithms::ObjectMarkerOutOfCoreMaskError::Cancelled { .. }
            ))
        ));
        assert!(cancelled_source.requests.is_empty());
        assert_eq!(fs::read_dir(&cancelled_scratch).unwrap().count(), 0);

        baseline.try_cleanup().unwrap();
        reused.try_cleanup().unwrap();
        fs::remove_dir(cancelled_scratch).unwrap();
        fs::remove_dir(baseline_scratch).unwrap();
        fs::remove_dir(reused_scratch).unwrap();
    }

    #[cfg(feature = "wgpu")]
    #[test]
    fn fragmented_fixture_prepared_planes_match_resident_gpu_upstream() {
        use crate::algorithm_nodes::ObjectMarkerNode;
        use motionforge_algorithms::{
            GaussianBlur, add_object_distance_to_graph,
            add_object_peaks_from_blurred_distance_to_graph,
        };
        use motionforge_core::{AlphaMode, ColorMetadata, ColorSpace, FrameDesc, Timestamp};
        use motionforge_gpu::{GraphOutputs, OutputBinding, OutputResource, RenderGraph};

        let (width, height) = (32_u32, 24_u32);
        let mut pixels = [0_u8, 0, 0, 255].repeat((width * height) as usize);
        for y in 0..height {
            for x in 0..width {
                let cell_width = (width / 12).max(8).min(width);
                let cell_height = (height / 8).max(8).min(height);
                if !((x / cell_width + 2 * (y / cell_height)).is_multiple_of(3)) {
                    let offset = ((y * width + x) * 4) as usize;
                    pixels[offset..offset + 4].copy_from_slice(&[255, 255, 255, 255]);
                }
            }
        }

        let scratch = test_scratch_directory();
        let mut source = ImagePageSource {
            width,
            height,
            bytes: pixels.clone(),
            requests: Vec::new(),
            fail_at: None,
        };
        let mut prepared = prepare_marker_inputs(
            &mut source,
            width,
            height,
            PixelFormat::Rgba8,
            ObjectMarkerConfig {
                threshold: 128,
                cleanup_shape: ObjectMarkerCleanupShape::Rectangle,
                cleanup_radius: 1,
                ..ObjectMarkerConfig::default()
            },
            PreparedMarkerOptions {
                page_width: 16,
                page_height: 16,
                page_order: ObjectMarkerOutOfCorePageOrder::Reverse,
                scratch_directory: &scratch,
                maximum_scratch_bytes: 1 << 24,
                maximum_page_working_bytes: 1 << 20,
                scratch_io_counts: None,
            },
            |_| false,
        )
        .expect("fragmented fixture preparation should complete");

        let descriptor = motionforge_core::TextureDesc::rgba8_2d(
            width,
            height,
            motionforge_core::TextureUsage::SAMPLED | motionforge_core::TextureUsage::COPY_DST,
        );
        let mut graph = RenderGraph::new();
        let input = graph.import_texture(descriptor).unwrap();
        graph.add_upload(input, pixels.clone()).unwrap();
        let output = graph
            .attach(ObjectMarkerNode::with_config(
                input,
                ObjectMarkerConfig {
                    threshold: 128,
                    cleanup_shape: ObjectMarkerCleanupShape::Rectangle,
                    cleanup_radius: 1,
                    ..ObjectMarkerConfig::default()
                },
            ))
            .unwrap();
        let watershed_inputs = output.watershed_inputs;
        let outputs = GraphOutputs::try_new(vec![
            OutputBinding::new(
                "foreground",
                OutputResource::Texture(watershed_inputs.foreground),
            ),
            OutputBinding::new(
                "components",
                OutputResource::Buffer(watershed_inputs.components_and_status),
            ),
            OutputBinding::new(
                "markers",
                OutputResource::Buffer(watershed_inputs.markers_and_status),
            ),
        ])
        .unwrap();
        let mut session = match crate::GraphSession::new_outputs(graph, input, outputs, 1) {
            Ok(session) => session,
            Err(error) if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") => {
                panic!("required GPU must construct upstream graph: {error}");
            }
            Err(error) => {
                eprintln!("skipping prepared-plane diagnostic without GPU: {error}");
                drop(prepared);
                let _ = fs::remove_dir_all(scratch);
                return;
            }
        };
        session
            .submit_outputs(
                FrameDesc {
                    image: descriptor,
                    color: ColorMetadata {
                        color_space: ColorSpace::Srgb,
                        alpha_mode: AlphaMode::Opaque,
                    },
                    timestamp: Timestamp(0.0),
                    index: 0,
                },
                pixels,
            )
            .unwrap();
        let batch = loop {
            if let Some(batch) = session.poll_outputs_completed().unwrap() {
                break batch;
            }
            std::thread::yield_now();
        };
        let mut outputs = batch.outputs.into_iter();
        let crate::GraphOutputValue::Texture { pixels, .. } = outputs.next().unwrap().value else {
            panic!("foreground output must be a texture");
        };
        let resident_foreground = pixels
            .as_chunks::<4>()
            .0
            .iter()
            .map(|pixel| u8::from(pixel[0] != 0))
            .collect::<Vec<_>>();
        let crate::GraphOutputValue::Buffer(components) = outputs.next().unwrap().value else {
            panic!("component output must be a buffer");
        };
        let resident_components = components.into_u32s().unwrap();
        let crate::GraphOutputValue::Buffer(markers) = outputs.next().unwrap().value else {
            panic!("marker output must be a buffer");
        };
        let resident_markers = markers.into_u32s().unwrap();
        drop(session);

        let foreground_pixels = resident_foreground
            .iter()
            .flat_map(|&foreground| {
                let value = if foreground == 0 { 0 } else { u8::MAX };
                [value, value, value, u8::MAX]
            })
            .collect::<Vec<_>>();
        let mut peak_graph = RenderGraph::new();
        let peak_input = peak_graph.import_texture(descriptor).unwrap();
        peak_graph
            .add_upload(peak_input, foreground_pixels.clone())
            .unwrap();
        let distance = add_object_distance_to_graph(&mut peak_graph, peak_input).unwrap();
        let smoothed = GaussianBlur::new(4, 1.0)
            .unwrap()
            .add_to_graph(&mut peak_graph, distance)
            .unwrap();
        let peaks =
            add_object_peaks_from_blurred_distance_to_graph(&mut peak_graph, distance, smoothed, 2)
                .unwrap();
        let peak_outputs = GraphOutputs::try_new(vec![
            OutputBinding::new("distance", OutputResource::Texture(distance)),
            OutputBinding::new("smoothed", OutputResource::Texture(smoothed)),
            OutputBinding::new("peaks", OutputResource::Texture(peaks)),
        ])
        .unwrap();
        let mut peak_session =
            match crate::GraphSession::new_outputs(peak_graph, peak_input, peak_outputs, 1) {
                Ok(session) => session,
                Err(error) if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() == Ok("1") => {
                    panic!("required GPU must construct peak oracle: {error}");
                }
                Err(error) => {
                    eprintln!("skipping peak-plane diagnostic without GPU: {error}");
                    drop(prepared);
                    let _ = fs::remove_dir_all(scratch);
                    return;
                }
            };
        peak_session
            .submit_outputs(
                FrameDesc {
                    image: descriptor,
                    color: ColorMetadata {
                        color_space: ColorSpace::Srgb,
                        alpha_mode: AlphaMode::Opaque,
                    },
                    timestamp: Timestamp(0.0),
                    index: 0,
                },
                foreground_pixels,
            )
            .unwrap();
        let peak_batch = loop {
            if let Some(batch) = peak_session.poll_outputs_completed().unwrap() {
                break batch;
            }
            std::thread::yield_now();
        };
        let mut diagnostic_outputs = peak_batch.outputs.into_iter();
        let decode_f32 = |value: crate::GraphOutputValue| {
            let crate::GraphOutputValue::Texture { pixels, .. } = value else {
                panic!("distance output must be a texture");
            };
            pixels
                .as_chunks::<16>()
                .0
                .iter()
                .map(|texel| f32::from_ne_bytes(texel[..4].try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let resident_distance = decode_f32(diagnostic_outputs.next().unwrap().value);
        let resident_smoothed = decode_f32(diagnostic_outputs.next().unwrap().value);
        let crate::GraphOutputValue::Texture { pixels, .. } =
            diagnostic_outputs.next().unwrap().value
        else {
            panic!("peak output must be a texture");
        };
        let resident_peaks = pixels
            .as_chunks::<4>()
            .0
            .iter()
            .map(|pixel| u8::from(pixel[0] != 0))
            .collect::<Vec<_>>();

        let extent = [width, height];
        let raw_distance = prepared.distance_page([0, 0], extent).unwrap().0;
        let distance_differences = raw_distance
            .iter()
            .zip(&resident_distance)
            .enumerate()
            .filter(|(_, (actual, expected))| {
                actual != expected && (*actual - *expected).abs() > 1.0e-6
            })
            .take(8)
            .map(|(index, (actual, expected))| {
                (
                    index as u32 % width,
                    index as u32 / width,
                    *actual,
                    *expected,
                )
            })
            .collect::<Vec<_>>();
        assert!(
            distance_differences.is_empty(),
            "distance transform exceeds f32 tolerance: {distance_differences:?}"
        );
        let smoothed_distance = prepared.smoothed_distance_page([0, 0], extent).unwrap();
        let smoothed_differences = smoothed_distance
            .iter()
            .zip(&resident_smoothed)
            .enumerate()
            .filter(|(_, (actual, expected))| {
                actual != expected && (*actual - *expected).abs() > 1.0e-6
            })
            .take(8)
            .map(|(index, (actual, expected))| {
                (
                    index as u32 % width,
                    index as u32 / width,
                    *actual,
                    *expected,
                )
            })
            .collect::<Vec<_>>();
        assert!(
            smoothed_differences.is_empty(),
            "smoothed distance exceeds f32 tolerance: {smoothed_differences:?}"
        );
        let mask = prepared.mask_page([0, 0], extent).unwrap();
        assert_eq!(mask, resident_foreground, "threshold/opening mask differs");
        let (_, foreground) = prepared.distance_page([0, 0], extent).unwrap();
        assert_eq!(
            foreground, resident_foreground,
            "distance foreground differs"
        );
        let component_labels = prepared.labels_page([0, 0], extent).unwrap();
        assert_eq!(
            component_labels,
            resident_components[..(width * height) as usize],
            "foreground CCL labels differ"
        );
        let peaks = prepared.peaks_page([0, 0], extent).unwrap();
        let peak_differences = peaks
            .iter()
            .zip(&resident_peaks)
            .enumerate()
            .filter(|(_, (actual, expected))| actual != expected)
            .take(8)
            .map(|(index, (actual, expected))| {
                (
                    index as u32 % width,
                    index as u32 / width,
                    *actual,
                    *expected,
                    smoothed_distance[index],
                    resident_smoothed[index],
                )
            })
            .collect::<Vec<_>>();
        assert!(
            peak_differences.is_empty(),
            "distance peak masks differ: {peak_differences:?}"
        );
        let marker_labels = prepared.marker_labels_page([0, 0], extent).unwrap();
        assert_eq!(
            marker_labels,
            resident_markers[..(width * height) as usize],
            "marker CCL labels differ"
        );
        let initial = prepared.initial_labels_page([0, 0], extent).unwrap();
        let expected_initial = resident_foreground
            .iter()
            .zip(&resident_markers)
            .take((width * height) as usize)
            .map(|(&foreground, &marker)| {
                if foreground == 0 {
                    1
                } else if marker == 0 {
                    0
                } else {
                    marker + 1
                }
            })
            .collect::<Vec<_>>();
        assert_eq!(initial, expected_initial, "initial watershed labels differ");

        prepared.try_cleanup().unwrap();
        fs::remove_dir_all(scratch).unwrap();
    }

    impl ObjectMarkerOutOfCoreMaskPageSource for OnePixelSource {
        fn read_page(
            &mut self,
            _page_index: u64,
            _origin: [u32; 2],
            extent: [u32; 2],
            destination: &mut [u8],
        ) -> io::Result<usize> {
            assert_eq!(extent, [1, 1]);
            destination.copy_from_slice(&self.pixel);
            self.reads += 1;
            Ok(destination.len())
        }
    }

    #[test]
    fn private_pipeline_spools_threshold_distance_peaks_and_canonical_labels() {
        let scratch = std::env::temp_dir();
        let mut source = OnePixelSource {
            pixel: vec![255, 255, 255, 255],
            reads: 0,
        };
        let mut prepared = prepare_marker_inputs(
            &mut source,
            1,
            1,
            PixelFormat::Rgba8,
            ObjectMarkerConfig {
                threshold: 128,
                mask_source: ObjectMarkerMaskSource::Luminance,
                cleanup_shape: ObjectMarkerCleanupShape::Rectangle,
                cleanup_radius: 1,
                peak_radius: 1,
                ..ObjectMarkerConfig::default()
            },
            PreparedMarkerOptions {
                page_width: 1,
                page_height: 1,
                page_order: ObjectMarkerOutOfCorePageOrder::RowMajor,
                scratch_directory: &scratch,
                maximum_scratch_bytes: 1 << 20,
                maximum_page_working_bytes: 1 << 20,
                scratch_io_counts: None,
            },
            |_| false,
        )
        .expect("one-pixel source should complete all three private stages");

        assert_eq!(prepared.mask_page([0, 0], [1, 1]).unwrap(), [1]);
        let (distance, foreground) = prepared.distance_page([0, 0], [1, 1]).unwrap();
        assert!(distance[0].is_infinite());
        assert_eq!(foreground, [1]);
        assert_eq!(prepared.peaks_page([0, 0], [1, 1]).unwrap(), [1]);
        assert_eq!(prepared.labels_page([0, 0], [1, 1]).unwrap(), [1]);
        assert_eq!(prepared.marker_labels_page([0, 0], [1, 1]).unwrap(), [1]);
        assert_eq!(prepared.initial_labels_page([0, 0], [1, 1]).unwrap(), [2]);
        assert_eq!(prepared.watershed_seed_state(), (true, true));
        let (components, fallback, markers) = prepared.ccl_reports();
        assert_eq!(components.component_count, 1);
        assert_eq!(fallback.seeded_component_count, 1);
        assert_eq!(markers.component_count, 1);
        prepared.try_cleanup().unwrap();
    }

    #[test]
    fn aggregate_scratch_quota_is_checked_before_source_or_workspace_side_effects() {
        static NEXT_TEST_DIR: AtomicU64 = AtomicU64::new(0);
        let scratch = std::env::temp_dir().join(format!(
            "motionforge-ooc-preflight-{}-{}",
            std::process::id(),
            NEXT_TEST_DIR.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&scratch).unwrap();
        let config = ObjectMarkerConfig {
            threshold: 128,
            mask_source: ObjectMarkerMaskSource::Luminance,
            cleanup_shape: ObjectMarkerCleanupShape::Rectangle,
            cleanup_radius: 1,
            peak_radius: 1,
            ..ObjectMarkerConfig::default()
        };
        let estimate =
            estimate_prepared_marker_inputs(1, 1, 1, 1, PixelFormat::Rgba8, config).unwrap();
        let mut source = OnePixelSource {
            pixel: vec![255, 255, 255, 255],
            reads: 0,
        };
        let rejected = prepare_marker_inputs(
            &mut source,
            1,
            1,
            PixelFormat::Rgba8,
            config,
            PreparedMarkerOptions {
                page_width: 1,
                page_height: 1,
                page_order: ObjectMarkerOutOfCorePageOrder::RowMajor,
                scratch_directory: &scratch,
                maximum_scratch_bytes: estimate.scratch_bytes - 1,
                maximum_page_working_bytes: estimate.page_working_bytes,
                scratch_io_counts: None,
            },
            |_| false,
        );
        assert!(matches!(
            rejected,
            Err(PreparedMarkerError::BudgetExceeded { .. })
        ));
        assert_eq!(source.reads, 0);
        assert_eq!(fs::read_dir(&scratch).unwrap().count(), 0);

        let prepared = prepare_marker_inputs(
            &mut source,
            1,
            1,
            PixelFormat::Rgba8,
            config,
            PreparedMarkerOptions {
                page_width: 1,
                page_height: 1,
                page_order: ObjectMarkerOutOfCorePageOrder::RowMajor,
                scratch_directory: &scratch,
                maximum_scratch_bytes: estimate.scratch_bytes,
                maximum_page_working_bytes: estimate.page_working_bytes,
                scratch_io_counts: None,
            },
            |_| false,
        )
        .unwrap();
        assert!(source.reads > 0);
        prepared.try_cleanup().unwrap();
        fs::remove_dir(scratch).unwrap();
    }

    #[test]
    fn raw_format_and_mask_channel_match_the_graph_config_oracle() {
        let scratch_root = std::env::temp_dir();
        let inputs = [
            (PixelFormat::Rgba8, vec![255, 0, 0, 255]),
            (PixelFormat::Rgba16, vec![255, 255, 0, 0, 0, 0, 255, 255]),
            (PixelFormat::Rgba16Float, vec![0, 60, 0, 0, 0, 0, 0, 60]),
            (
                PixelFormat::Rgba32Float,
                [
                    1.0_f32.to_le_bytes(),
                    0.0_f32.to_le_bytes(),
                    0.0_f32.to_le_bytes(),
                    1.0_f32.to_le_bytes(),
                ]
                .concat(),
            ),
        ];
        for (format, pixel) in inputs {
            for (mask_source, expected) in [
                (ObjectMarkerMaskSource::RedChannel, 1),
                (ObjectMarkerMaskSource::Luminance, 0),
            ] {
                let mut source = OnePixelSource {
                    pixel: pixel.clone(),
                    reads: 0,
                };
                let config = ObjectMarkerConfig {
                    threshold: 200,
                    mask_source,
                    cleanup_shape: ObjectMarkerCleanupShape::Rectangle,
                    cleanup_radius: 1,
                    peak_radius: 1,
                    ..ObjectMarkerConfig::default()
                };
                let mut prepared = prepare_marker_inputs(
                    &mut source,
                    1,
                    1,
                    format,
                    config,
                    PreparedMarkerOptions {
                        page_width: 1,
                        page_height: 1,
                        page_order: ObjectMarkerOutOfCorePageOrder::RowMajor,
                        scratch_directory: &scratch_root,
                        maximum_scratch_bytes: 1 << 20,
                        maximum_page_working_bytes: 1 << 20,
                        scratch_io_counts: None,
                    },
                    |_| false,
                )
                .unwrap();
                assert_eq!(
                    prepared.mask_page([0, 0], [1, 1]).unwrap(),
                    [expected],
                    "{format:?} {mask_source:?}"
                );
                assert_eq!(
                    prepared.labels_page([0, 0], [1, 1]).unwrap(),
                    [u32::from(expected)],
                    "{format:?} {mask_source:?} component labels"
                );
                assert_eq!(
                    prepared.marker_labels_page([0, 0], [1, 1]).unwrap(),
                    [u32::from(expected)],
                    "{format:?} {mask_source:?} marker labels"
                );
                prepared.try_cleanup().unwrap();
            }
        }
    }

    #[test]
    fn multi_page_pipeline_preserves_reverse_reads_and_canonical_stage_outputs() {
        let width = 33;
        let height = 17;
        let mut bytes = vec![0_u8; width as usize * height as usize * 4];
        let rectangle = [6_u32, 5, 26, 15];
        for y in rectangle[1]..rectangle[3] {
            for x in rectangle[0]..rectangle[2] {
                let start = ((y * width + x) * 4) as usize;
                bytes[start..start + 4].fill(u8::MAX);
            }
        }
        let mut source = ImagePageSource {
            width,
            height,
            bytes,
            requests: Vec::new(),
            fail_at: None,
        };
        let scratch = std::env::temp_dir();
        let mut prepared = prepare_marker_inputs(
            &mut source,
            width,
            height,
            PixelFormat::Rgba8,
            ObjectMarkerConfig {
                threshold: 128,
                mask_source: ObjectMarkerMaskSource::Luminance,
                cleanup_shape: ObjectMarkerCleanupShape::Rectangle,
                cleanup_radius: 1,
                peak_radius: 2,
                ..ObjectMarkerConfig::default()
            },
            PreparedMarkerOptions {
                page_width: 16,
                page_height: 16,
                page_order: ObjectMarkerOutOfCorePageOrder::Reverse,
                scratch_directory: &scratch,
                maximum_scratch_bytes: 1 << 24,
                maximum_page_working_bytes: 1 << 20,
                scratch_io_counts: None,
            },
            |_| false,
        )
        .unwrap();
        assert_eq!(source.requests, [5, 4, 3, 2, 1, 0]);

        let mut actual_mask = vec![0_u8; (width * height) as usize];
        let mut actual_labels = vec![0_u32; (width * height) as usize];
        let mut actual_marker_labels = vec![0_u32; (width * height) as usize];
        let mut actual_initial_labels = vec![0_u32; (width * height) as usize];
        for page_y in [0, 16] {
            for page_x in [0, 16, 32] {
                let extent = [(width - page_x).min(16), (height - page_y).min(16)];
                let mask = prepared.mask_page([page_x, page_y], extent).unwrap();
                let labels = prepared.labels_page([page_x, page_y], extent).unwrap();
                let marker_labels = prepared
                    .marker_labels_page([page_x, page_y], extent)
                    .unwrap();
                let initial_labels = prepared
                    .initial_labels_page([page_x, page_y], extent)
                    .unwrap();
                for local_y in 0..extent[1] {
                    for local_x in 0..extent[0] {
                        let local = (local_y * extent[0] + local_x) as usize;
                        let global = ((page_y + local_y) * width + page_x + local_x) as usize;
                        actual_mask[global] = mask[local];
                        actual_labels[global] = labels[local];
                        actual_marker_labels[global] = marker_labels[local];
                        actual_initial_labels[global] = initial_labels[local];
                    }
                }
            }
        }
        for y in 0..height {
            for x in 0..width {
                let index = (y * width + x) as usize;
                let expected = u8::from(
                    (rectangle[0]..rectangle[2]).contains(&x)
                        && (rectangle[1]..rectangle[3]).contains(&y),
                );
                assert_eq!(actual_mask[index], expected, "mask at ({x}, {y})");
                assert_eq!(
                    actual_labels[index],
                    if expected == 0 {
                        0
                    } else {
                        rectangle[1] * width + rectangle[0] + 1
                    },
                    "component label at ({x}, {y})"
                );
                if actual_marker_labels[index] != 0 {
                    assert_eq!(expected, 1, "marker label outside foreground at ({x}, {y})");
                }
                assert_eq!(
                    actual_initial_labels[index],
                    if expected == 0 {
                        1
                    } else if actual_marker_labels[index] == 0 {
                        0
                    } else {
                        actual_marker_labels[index] + 1
                    },
                    "watershed initializer label at ({x}, {y})"
                );
            }
        }
        let marker_ids = actual_marker_labels
            .iter()
            .copied()
            .filter(|label| *label != 0)
            .collect::<std::collections::BTreeSet<_>>();
        assert!(!marker_ids.is_empty());
        for marker_id in marker_ids {
            let first_marker = actual_marker_labels
                .iter()
                .position(|label| *label == marker_id)
                .unwrap();
            assert_eq!(marker_id as usize, first_marker + 1);
        }
        assert_eq!(prepared.watershed_seed_state(), (true, true));
        prepared.try_cleanup().unwrap();
    }

    #[test]
    fn fallback_marks_a_component_without_an_explicit_peak() {
        let width = 20_u32;
        let height = 10_u32;
        let mut bytes = vec![0_u8; width as usize * height as usize * 4];
        let mut set_foreground = |x: u32, y: u32| {
            let start = ((y * width + x) * 4) as usize;
            bytes[start..start + 4].fill(u8::MAX);
        };
        set_foreground(1, 1);
        for y in 2..6 {
            for x in 10..14 {
                set_foreground(x, y);
            }
        }
        let mut source = ImagePageSource {
            width,
            height,
            bytes,
            requests: Vec::new(),
            fail_at: None,
        };
        let scratch = std::env::temp_dir();
        let mut prepared = prepare_marker_inputs(
            &mut source,
            width,
            height,
            PixelFormat::Rgba8,
            ObjectMarkerConfig {
                threshold: 128,
                mask_source: ObjectMarkerMaskSource::Luminance,
                cleanup_shape: ObjectMarkerCleanupShape::Rectangle,
                cleanup_radius: 0,
                peak_radius: 2,
                ..ObjectMarkerConfig::default()
            },
            PreparedMarkerOptions {
                page_width: 8,
                page_height: 8,
                page_order: ObjectMarkerOutOfCorePageOrder::Reverse,
                scratch_directory: &scratch,
                maximum_scratch_bytes: 1 << 24,
                maximum_page_working_bytes: 1 << 20,
                scratch_io_counts: None,
            },
            |_| false,
        )
        .unwrap();
        let (_, fallback_report, _) = prepared.ccl_reports();
        assert_eq!(fallback_report.component_count, 2);
        assert_eq!(fallback_report.fallback_component_count, 1);
        let tiny_peak = prepared.peaks_page([0, 0], [8, 8]).unwrap();
        assert_eq!(tiny_peak[9], 0);
        let tiny_marker_label = prepared.marker_labels_page([0, 0], [8, 8]).unwrap();
        assert_eq!(tiny_marker_label[9], 22);
        let large_marker_labels = prepared.marker_labels_page([8, 0], [8, 8]).unwrap();
        assert!(
            large_marker_labels
                .iter()
                .enumerate()
                .any(|(index, label)| {
                    *label != 0
                        && (2..6).contains(&(index as u32 / 8))
                        && (2..6).contains(&(index as u32 % 8))
                })
        );
        prepared.try_cleanup().unwrap();
    }

    #[test]
    fn fallback_argmax_uses_gaussian_distance_for_canonical_marker_seed() {
        let width = 28_u32;
        let height = 20_u32;
        let gaussian_argmax_component = [
            (6, 6),
            (6, 7),
            (6, 8),
            (7, 6),
            (7, 8),
            (7, 9),
            (8, 5),
            (8, 6),
            (8, 7),
            (8, 8),
            (8, 9),
            (9, 7),
        ];
        let raw_distance_argmax = (8_u32, 5_u32);
        let smoothed_distance_argmax = (7_u32, 8_u32);
        let mut bytes = vec![0_u8; width as usize * height as usize * 4];
        for (x, y) in gaussian_argmax_component
            .into_iter()
            .chain((5..15).flat_map(|y| (15..24).map(move |x| (x, y))))
        {
            let offset = ((y * width + x) * 4) as usize;
            bytes[offset..offset + 4].fill(u8::MAX);
        }
        let mut source = ImagePageSource {
            width,
            height,
            bytes,
            requests: Vec::new(),
            fail_at: None,
        };
        let scratch = test_scratch_directory();
        let mut prepared = prepare_marker_inputs(
            &mut source,
            width,
            height,
            PixelFormat::Rgba8,
            ObjectMarkerConfig {
                threshold: 128,
                mask_source: ObjectMarkerMaskSource::Luminance,
                cleanup_shape: ObjectMarkerCleanupShape::Rectangle,
                cleanup_radius: 0,
                peak_radius: 2,
                ..ObjectMarkerConfig::default()
            },
            PreparedMarkerOptions {
                page_width: 8,
                page_height: 8,
                page_order: ObjectMarkerOutOfCorePageOrder::Reverse,
                scratch_directory: &scratch,
                maximum_scratch_bytes: 1 << 24,
                maximum_page_working_bytes: 1 << 20,
                scratch_io_counts: None,
            },
            |_| false,
        )
        .expect("separated components should complete marker preparation");

        let raw_index = (raw_distance_argmax.1 * width + raw_distance_argmax.0) as usize;
        let gaussian_index =
            (smoothed_distance_argmax.1 * width + smoothed_distance_argmax.0) as usize;
        let component_label = gaussian_argmax_component
            .iter()
            .map(|(x, y)| y * width + x + 1)
            .min()
            .unwrap();
        let expected_marker_label = gaussian_index as u32 + 1;
        let mut marker_labels = vec![0_u32; (width * height) as usize];
        for page_y in (0..height).step_by(8) {
            for page_x in (0..width).step_by(8) {
                let extent = [(width - page_x).min(8), (height - page_y).min(8)];
                let page_peaks = prepared.peaks_page([page_x, page_y], extent).unwrap();
                let page_labels = prepared.labels_page([page_x, page_y], extent).unwrap();
                let page_markers = prepared
                    .marker_labels_page([page_x, page_y], extent)
                    .unwrap();
                for local_y in 0..extent[1] {
                    for local_x in 0..extent[0] {
                        let local = (local_y * extent[0] + local_x) as usize;
                        let global = ((page_y + local_y) * width + page_x + local_x) as usize;
                        if gaussian_argmax_component.contains(&(page_x + local_x, page_y + local_y))
                        {
                            assert_eq!(page_labels[local], component_label);
                            assert_eq!(
                                page_peaks[local], 0,
                                "fallback fixture must have no explicit peak"
                            );
                        }
                        marker_labels[global] = page_markers[local];
                    }
                }
            }
        }
        let (_, fallback, _) = prepared.ccl_reports();
        assert_eq!(fallback.fallback_component_count, 1);
        assert_ne!(
            raw_index, gaussian_index,
            "fixture must distinguish raw and smoothed argmax"
        );
        assert_eq!(
            marker_labels[gaussian_index], expected_marker_label,
            "fallback seed must use the Gaussian-smoothed distance argmax"
        );
        assert_eq!(
            marker_labels[raw_index], 0,
            "raw EDT argmax must not receive the fallback marker"
        );
        prepared.try_cleanup().unwrap();
        fs::remove_dir(scratch).unwrap();
    }

    #[test]
    fn later_raw_page_failure_cleans_scratch_and_preserves_the_page_error() {
        let scratch = test_scratch_directory();
        let mut source = two_component_source(Some(4));
        let (width, height) = (source.width, source.height);
        let result = prepare_marker_inputs(
            &mut source,
            width,
            height,
            PixelFormat::Rgba8,
            tiny_component_config(),
            tiny_component_options(&scratch),
            |_| false,
        );
        assert!(matches!(
            result,
            Err(PreparedMarkerError::Mask(
                motionforge_algorithms::ObjectMarkerOutOfCoreMaskError::SourceIo {
                    page_index: 4,
                    ..
                }
            ))
        ));
        assert_eq!(source.requests, [5, 4]);
        assert_eq!(fs::read_dir(&scratch).unwrap().count(), 0);
        fs::remove_dir(scratch).unwrap();
    }

    #[test]
    fn cancellation_in_each_pipeline_stage_cleans_scratch_and_keeps_typed_errors() {
        let phases = [
            PreparedMarkerPhase::ThresholdAndOpening,
            PreparedMarkerPhase::Distance,
            PreparedMarkerPhase::GaussianAndPeaks,
            PreparedMarkerPhase::Components,
            PreparedMarkerPhase::MarkerFallback,
            PreparedMarkerPhase::MarkerComponents,
            PreparedMarkerPhase::WatershedInitialization,
        ];
        for cancellation_phase in phases {
            let scratch = test_scratch_directory();
            let mut source = two_component_source(None);
            let (width, height) = (source.width, source.height);
            let mut callbacks_for_phase = 0;
            let result = prepare_marker_inputs(
                &mut source,
                width,
                height,
                PixelFormat::Rgba8,
                tiny_component_config(),
                tiny_component_options(&scratch),
                |phase| {
                    if phase == cancellation_phase {
                        callbacks_for_phase += 1;
                        callbacks_for_phase >= 3
                    } else {
                        false
                    }
                },
            );
            let typed_primary_error = match cancellation_phase {
                PreparedMarkerPhase::ThresholdAndOpening => matches!(
                    &result,
                    Err(PreparedMarkerError::Mask(
                        motionforge_algorithms::ObjectMarkerOutOfCoreMaskError::Cancelled { .. }
                    ))
                ),
                PreparedMarkerPhase::Distance => matches!(
                    &result,
                    Err(PreparedMarkerError::Distance(
                        motionforge_algorithms::ObjectMarkerOutOfCoreDistanceError::Cancelled { .. }
                    ))
                ),
                PreparedMarkerPhase::GaussianAndPeaks => matches!(
                    &result,
                    Err(PreparedMarkerError::Peaks(
                        motionforge_algorithms::ObjectMarkerOutOfCorePeaksError::Cancelled { .. }
                    ))
                ),
                PreparedMarkerPhase::Components | PreparedMarkerPhase::MarkerComponents => {
                    matches!(
                        &result,
                        Err(PreparedMarkerError::Components(
                            motionforge_algorithms::ObjectMarkerOutOfCoreRunError::Failed(
                                motionforge_algorithms::ObjectMarkerOutOfCoreFailure::Cancelled { .. }
                            )
                        ))
                    )
                }
                PreparedMarkerPhase::MarkerFallback => matches!(
                    &result,
                    Err(PreparedMarkerError::MarkerFallback(
                        motionforge_algorithms::ObjectMarkerOutOfCoreFallbackError::Failed(
                            motionforge_algorithms::ObjectMarkerOutOfCoreFailure::Cancelled { .. }
                        )
                    ))
                ),
                PreparedMarkerPhase::WatershedInitialization => matches!(
                    &result,
                    Err(PreparedMarkerError::WatershedInitialization(
                        crate::watershed_page_session::ObjectWatershedPagedSessionError::Cancelled
                    ))
                ),
            };
            assert!(
                typed_primary_error,
                "{cancellation_phase:?}: {:?}",
                result.as_ref().err()
            );
            assert!(
                callbacks_for_phase >= 2,
                "cancellation callback was not observed in {cancellation_phase:?}"
            );
            if cancellation_phase != PreparedMarkerPhase::ThresholdAndOpening {
                assert!(!source.requests.is_empty(), "{cancellation_phase:?}");
            }
            assert_eq!(
                fs::read_dir(&scratch).unwrap().count(),
                0,
                "{cancellation_phase:?}"
            );
            fs::remove_dir(scratch).unwrap();
        }
    }

    #[test]
    fn file_plane_begin_failure_preserves_existing_destination() {
        let scratch = test_scratch_directory();
        let path = scratch.join("existing-plane.bin");
        fs::write(&path, b"keep").unwrap();
        let mut writer = FilePlaneWriter::new(path.clone(), 1, 1, 1);

        assert!(writer.begin([1, 1]).is_err());
        assert_eq!(fs::read(&path).unwrap(), b"keep");
        assert_eq!(fs::read_dir(&scratch).unwrap().count(), 1);

        fs::remove_file(path).unwrap();
        fs::remove_dir(scratch).unwrap();
    }

    #[test]
    fn file_plane_write_and_commit_failures_abort_the_open_transaction() {
        for fail_commit in [false, true] {
            let scratch = test_scratch_directory();
            let path = scratch.join("plane.bin");
            let mut writer = FilePlaneWriter::new(path.clone(), 1, 1, 1);
            writer.begin([1, 1]).unwrap();

            writer.file = None;
            let failure = if fail_commit {
                writer.commit().unwrap_err()
            } else {
                writer.write_u8_page(0, [0, 0], [1, 1], &[7]).unwrap_err()
            };
            assert_eq!(failure.kind(), io::ErrorKind::InvalidInput);
            writer.abort().unwrap();
            assert!(!path.exists());
            assert_eq!(fs::read_dir(&scratch).unwrap().count(), 0);
            fs::remove_dir(scratch).unwrap();
        }
    }

    #[test]
    fn file_plane_scratch_counters_count_exact_successful_transfer_bytes() {
        let scratch = test_scratch_directory();
        let path = scratch.join("plane.bin");
        let counts = ScratchIoByteCounts::default();
        let mut writer = FilePlaneWriter::new_with_scratch_io_counts(
            path.clone(),
            1,
            1,
            4,
            Some(counts.clone()),
        );
        writer.begin([1, 1]).unwrap();
        writer
            .write_u32_page([0, 0], [1, 1], &[0x1234_5678])
            .unwrap();
        writer.commit().unwrap();
        writer.finish().unwrap();

        let mut reader =
            FilePlane::open_with_scratch_io_counts(&path, 1, 1, 4, Some(counts.clone())).unwrap();
        assert_eq!(
            reader.read_u32_page(1, 1, [0, 0], [1, 1]).unwrap(),
            [0x1234_5678]
        );
        assert_eq!(counts.bytes_read(), 4);
        assert_eq!(counts.bytes_written(), 4);

        drop(reader);
        fs::remove_file(path).unwrap();
        fs::remove_dir(scratch).unwrap();
    }
}
