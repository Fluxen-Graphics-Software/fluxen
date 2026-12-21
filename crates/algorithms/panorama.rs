use super::*;

const PEAK_REDUCE_SHADER: &str = "motionforge.panorama.peak_reduce";
const PEAK_FILTER_SHADER: &str = "motionforge.panorama.peak_filter";
const PEAK_PACK_SHADER: &str = "motionforge.panorama.peak_pack";
const STITCH_SHADER: &str = "motionforge.panorama.stitch";
const GRID_PLACE_SHADER: &str = "motionforge.panorama.grid_place";
const GRID_STITCH_DYNAMIC_SHADER: &str = "motionforge.panorama.grid_stitch_dynamic";
const ACCUMULATE_SHADER: &str = "motionforge.panorama.accumulate";
const RESOLVE_SHADER: &str = "motionforge.panorama.resolve";
const UNORDERED_INIT_SHADER: &str = "motionforge.panorama.unordered-init";
const PAIR_VALIDATE_SHADER: &str = "motionforge.panorama.unordered-pair-validate";
const BATCHED_PAIR_VALIDATE_SHADER: &str = "motionforge.panorama.batched-pair-validate";
const SOURCE_FEATURES_SHADER: &str = "motionforge.panorama.unordered-source-features";
const DOWNSAMPLE_SHADER: &str = "motionforge.panorama.unordered-downsample";
const COARSE_NCC_SHADER: &str = "motionforge.panorama.unordered-coarse-ncc";
const COARSE_REDUCE_SHADER: &str = "motionforge.panorama.unordered-coarse-reduce";
const BATCHED_LUMA_SHADER: &str = "motionforge.panorama.batched-luma";
const BATCHED_COARSE_NCC_SHADER: &str = "motionforge.panorama.batched-coarse-ncc";
const BATCHED_COARSE_REDUCE_SHADER: &str = "motionforge.panorama.batched-coarse-reduce";
const POSE_SELECT_SHADER: &str = "motionforge.panorama.unordered-pose-select";
const POSE_RELAX_SHADER: &str = "motionforge.panorama.unordered-pose-relax";
const GRAPH_VALIDATE_SHADER: &str = "motionforge.panorama.unordered-graph-validate";
const LAYOUT_FINALIZE_SHADER: &str = "motionforge.panorama.unordered-layout-finalize";
const MAX_STORAGE_BUFFER_BINDING_SIZE: u64 = 128 * 1024 * 1024;
const PEAK_NEIGHBORHOOD_RADIUS: u32 = 2;
const MINIMUM_PEAK: f32 = 1e-4;
const MINIMUM_CONFIDENCE: f32 = 0.05;
const MINIMUM_OVERLAP_PERCENT: u64 = 30;
const MAXIMUM_LOOP_RESIDUAL: i32 = 2;
const COARSE_SCALE: u32 = 8;
const MAX_BATCHED_COARSE_PAIRS: u32 = 1024;
const MAX_BATCHED_COARSE_BUFFER_BYTES: u64 = 16 * 1024 * 1024;

/// Adds GPU phase correlation and compact GPU peak reduction to a render graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PanoramaRegistration {
    width: u32,
    height: u32,
}

impl PanoramaRegistration {
    /// Creates a translation-registration plan for power-of-two RGBA8 inputs.
    pub fn new(width: u32, height: u32) -> Result<Self, PanoramaError> {
        if width < 8 || height < 8 {
            return Err(PanoramaError::InsufficientRegistrationExtent {
                width,
                height,
                minimum: 8,
            });
        }
        PhaseCorrelation::new(width, height).map_err(PanoramaError::RegistrationExtent)?;
        Ok(Self { width, height })
    }

    /// Adds phase correlation, best-peak reduction, ambiguity filtering, runner-up reduction,
    /// and record packing to the existing render graph.
    ///
    /// The returned 1x1 RGBA32Float texel contains `[dx, dy, peak, runner_up]`. Reading this
    /// texel is an explicit host boundary; the full correlation surface remains on the GPU.
    pub fn add_to_graph(
        self,
        graph: &mut RenderGraph,
        reference: TextureId,
        current: TextureId,
    ) -> Result<TextureId, PanoramaError> {
        let correlation = PhaseCorrelation::new(self.width, self.height)
            .map_err(PanoramaError::RegistrationExtent)?
            .add_to_graph(graph, reference, current)?;

        let peak = add_peak_reduction(graph, correlation, self.width, self.height, true)?;
        let filtered = graph.create_texture(TextureDesc::rgba32_float_2d(
            self.width,
            self.height,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))?;
        graph.register_wgsl(
            ShaderId::new(PEAK_FILTER_SHADER),
            include_str!("shaders/panorama_peak_filter_wgsl.wgsl"),
        )?;
        graph.add_compute_pass(ComputePass {
            label: "panorama suppress peak neighborhood".into(),
            shader: ShaderId::new(PEAK_FILTER_SHADER),
            reads: vec![correlation, peak],
            writes: vec![filtered],
            workgroups: workgroups(self.width, self.height),
            parameters: dimensions(self.width, self.height, PEAK_NEIGHBORHOOD_RADIUS, 0),
        })?;
        let runner_up = add_peak_reduction(graph, filtered, self.width, self.height, true)?;

        let output = graph.create_texture(TextureDesc::rgba32_float_2d(
            1,
            1,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))?;
        graph.register_wgsl(
            ShaderId::new(PEAK_PACK_SHADER),
            include_str!("shaders/panorama_peak_pack_wgsl.wgsl"),
        )?;
        graph.add_compute_pass(ComputePass {
            label: "panorama pack registration control record".into(),
            shader: ShaderId::new(PEAK_PACK_SHADER),
            reads: vec![peak, runner_up],
            writes: vec![output],
            workgroups: [1, 1, 1],
            parameters: dimensions(self.width, self.height, 0, 0),
        })?;
        Ok(output)
    }

    /// Declares an order-independent, arbitrary-length panorama in one graph. Every unordered
    /// pair is registered and content-checked on the GPU, source poses are solved and validated
    /// on the GPU, then each source contributes weighted RGBA before one final resolve.
    pub fn add_registered_sources_to_graph(
        self,
        graph: &mut RenderGraph,
        sources: &[TextureId],
        canvas: PanoramaCanvas,
        feather_width: u32,
    ) -> Result<RegisteredPanoramaSequenceOutput, PanoramaError> {
        canvas.validate()?;
        if sources.is_empty() {
            return Err(PanoramaError::EmptyInputs);
        }
        if feather_width == 0 {
            return Err(PanoramaError::InvalidFeatherWidth);
        }
        let source_count =
            u32::try_from(sources.len()).map_err(|_| PanoramaError::CanvasOverflow)?;
        let pair_count = sources
            .len()
            .checked_mul(sources.len().saturating_sub(1))
            .and_then(|pairs| pairs.checked_div(2))
            .ok_or(PanoramaError::CanvasOverflow)?;
        let source_count_u64 =
            u64::try_from(sources.len()).map_err(|_| PanoramaError::CanvasOverflow)?;
        let pair_matrix_entries = source_count_u64
            .checked_mul(source_count_u64)
            .ok_or(PanoramaError::CanvasOverflow)?;
        let pair_matrix_bytes = pair_matrix_entries
            .checked_mul(16)
            .ok_or(PanoramaError::CanvasOverflow)?;
        let source_feature_bytes = u64::from(self.width)
            .checked_mul(u64::from(self.height))
            .and_then(|pixels| pixels.checked_mul(8))
            .ok_or(PanoramaError::CanvasOverflow)?;
        let maximum_path_translation = source_count_u64
            .checked_mul(u64::from(self.width.max(self.height) / 2))
            .ok_or(PanoramaError::CanvasOverflow)?;
        if maximum_path_translation > i32::MAX as u64 {
            return Err(PanoramaError::CanvasOverflow);
        }
        let expected = TextureDesc::rgba8_2d(self.width, self.height, TextureUsage::SAMPLED);
        for (index, &source) in sources.iter().enumerate() {
            let desc = graph
                .texture_desc(source)
                .ok_or(GraphError::UnknownTexture { texture: source })?;
            if desc.dimension != ResourceDimension::D2 || desc.format != PixelFormat::Rgba8 {
                return Err(PanoramaError::UnsupportedInput);
            }
            if !desc.usage.contains(TextureUsage::SAMPLED) {
                return Err(PanoramaError::UnsupportedInput);
            }
            if desc.extent != expected.extent {
                return Err(PanoramaError::MismatchedInputs);
            }
            if sources[..index].contains(&source) {
                return Err(PanoramaError::DuplicateSource { source: index });
            }
        }
        if canvas.origin.0 > 0
            || canvas.origin.1 > 0
            || -i64::from(canvas.origin.0) + i64::from(self.width) > i64::from(canvas.extent.width)
            || -i64::from(canvas.origin.1) + i64::from(self.height)
                > i64::from(canvas.extent.height)
        {
            return Err(PanoramaError::SourceOutsideCanvas { source: 0 });
        }

        let pixels = u64::from(canvas.extent.width)
            .checked_mul(u64::from(canvas.extent.height))
            .ok_or(PanoramaError::CanvasOverflow)?;
        let sum_bytes = pixels
            .checked_mul(16)
            .ok_or(PanoramaError::CanvasOverflow)?;
        let weight_bytes = pixels.checked_mul(4).ok_or(PanoramaError::CanvasOverflow)?;
        let layout_bytes = u64::try_from(sources.len())
            .ok()
            .and_then(|n| n.checked_mul(8))
            .and_then(|n| n.checked_add(16))
            .ok_or(PanoramaError::CanvasOverflow)?;
        let pose_state_bytes = source_count_u64
            .checked_mul(16)
            .ok_or(PanoramaError::CanvasOverflow)?;
        for buffer_size in [
            sum_bytes,
            weight_bytes,
            layout_bytes,
            pair_matrix_bytes,
            pose_state_bytes,
            source_feature_bytes,
        ] {
            if buffer_size > MAX_STORAGE_BUFFER_BINDING_SIZE {
                return Err(PanoramaError::StorageBufferTooLarge {
                    buffer_size,
                    maximum: MAX_STORAGE_BUFFER_BINDING_SIZE,
                });
            }
        }
        let pair_count_u32 =
            u32::try_from(pair_count).map_err(|_| PanoramaError::CanvasOverflow)?;
        let pair_index_max = source_count
            .checked_mul(source_count)
            .ok_or(PanoramaError::CanvasOverflow)?;
        if pair_index_max >= (1 << 28) {
            return Err(PanoramaError::CanvasOverflow);
        }
        let layout_words =
            u32::try_from(layout_bytes / 4).map_err(|_| PanoramaError::CanvasOverflow)?;
        let total_invocations = u32::try_from(pixels)
            .map_err(|_| PanoramaError::CanvasOverflow)?
            .max(layout_words)
            .max(pair_index_max)
            .max(source_count.saturating_mul(4));
        let minimum_width = total_invocations.div_ceil(524_280).max(1);
        let dispatch_width = canvas
            .extent
            .width
            .max(minimum_width)
            .clamp(1, 524_280)
            .div_ceil(8)
            * 8;
        let dispatch_height = total_invocations
            .div_ceil(dispatch_width)
            .max(1)
            .div_ceil(8);
        if dispatch_height > 65_535 {
            return Err(PanoramaError::CanvasOverflow);
        }
        let dispatch_2d = [dispatch_width / 8, dispatch_height, 1];
        let layout = graph.create_buffer(BufferDesc::new(
            layout_bytes,
            BufferUsage::STORAGE | BufferUsage::COPY_SRC,
        ))?;
        let sum = graph.create_buffer(BufferDesc::storage(sum_bytes))?;
        let weight = graph.create_buffer(BufferDesc::storage(weight_bytes))?;
        let pair_matrix = graph.create_buffer(BufferDesc::storage(pair_matrix_bytes.max(16)))?;
        let poses = graph.create_buffer(BufferDesc::storage(pose_state_bytes.max(16)))?;
        let selected = graph.create_buffer(BufferDesc::storage(4))?;
        let status = graph.create_buffer(BufferDesc::storage(4))?;
        graph.register_wgsl(
            ShaderId::new(UNORDERED_INIT_SHADER),
            include_str!("shaders/panorama_unordered_init_wgsl.wgsl"),
        )?;
        graph.add_mixed_compute_pass(MixedComputePass {
            label: "panorama initialize unordered graph state".into(),
            shader: ShaderId::new(UNORDERED_INIT_SHADER),
            reads: vec![],
            writes: vec![],
            buffer_bindings: vec![
                BufferBinding::storage(0, sum, Access::ReadWrite),
                BufferBinding::storage(1, weight, Access::ReadWrite),
                BufferBinding::storage(2, layout, Access::ReadWrite),
                BufferBinding::storage(3, pair_matrix, Access::ReadWrite),
                BufferBinding::storage(4, poses, Access::ReadWrite),
                BufferBinding::storage(5, selected, Access::ReadWrite),
                BufferBinding::storage(6, status, Access::ReadWrite),
            ],
            buffer_reads: vec![sum, weight, layout, pair_matrix, poses, selected, status],
            buffer_writes: vec![sum, weight, layout, pair_matrix, poses, selected, status],
            workgroups: [dispatch_2d[0].max(1), dispatch_2d[1].max(1), 1],
            parameters: [
                u32::try_from(pixels).map_err(|_| PanoramaError::CanvasOverflow)?,
                source_count,
                canvas.origin.0 as u32,
                canvas.origin.1 as u32,
                self.width,
                self.height,
                canvas.extent.width,
                canvas.extent.height,
                dispatch_width,
                pair_count_u32,
            ]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect(),
        })?;
        // Large inputs use one bounded GPU thumbnail per source for pair registration. Keeping
        // the established 64px phase-correlation path unchanged preserves its known behavior.
        let use_coarse_registration = self.width >= 256
            && self.height >= 256
            && self.width.is_multiple_of(COARSE_SCALE)
            && self.height.is_multiple_of(COARSE_SCALE);
        let registration = if use_coarse_registration {
            let coarse_width = self.width / COARSE_SCALE;
            let coarse_height = self.height / COARSE_SCALE;
            let score_width = coarse_width
                .checked_mul(2)
                .ok_or(PanoramaError::CanvasOverflow)?;
            let score_height = coarse_height
                .checked_mul(2)
                .ok_or(PanoramaError::CanvasOverflow)?;
            graph.register_wgsl(
                ShaderId::new(DOWNSAMPLE_SHADER),
                include_str!("shaders/panorama_unordered_downsample_wgsl.wgsl"),
            )?;
            let mut thumbnails = Vec::with_capacity(sources.len());
            for (index, source) in sources.iter().copied().enumerate() {
                let thumbnail = graph.create_texture(TextureDesc::rgba8_2d(
                    coarse_width,
                    coarse_height,
                    TextureUsage::SAMPLED | TextureUsage::STORAGE,
                ))?;
                graph.add_compute_pass(ComputePass {
                    label: format!("panorama downsample source {index} for registration"),
                    shader: ShaderId::new(DOWNSAMPLE_SHADER),
                    reads: vec![source],
                    writes: vec![thumbnail],
                    workgroups: [coarse_width.div_ceil(8), coarse_height.div_ceil(8), 1],
                    parameters: [self.width, self.height, coarse_width, coarse_height]
                        .into_iter()
                        .flat_map(u32::to_le_bytes)
                        .collect(),
                })?;
                thumbnails.push(thumbnail);
            }
            let batched = add_batched_coarse_controls(
                graph,
                &thumbnails,
                source_count,
                pair_count_u32,
                [coarse_width, coarse_height, score_width, score_height],
            )?;
            if batched.is_none() {
                graph.register_wgsl(
                    ShaderId::new(COARSE_NCC_SHADER),
                    include_str!("shaders/panorama_unordered_coarse_ncc_wgsl.wgsl"),
                )?;
                graph.register_wgsl(
                    ShaderId::new(COARSE_REDUCE_SHADER),
                    include_str!("shaders/panorama_unordered_coarse_reduce_wgsl.wgsl"),
                )?;
            }
            Some((
                coarse_width,
                coarse_height,
                score_width,
                score_height,
                thumbnails,
                batched,
            ))
        } else {
            None
        };
        let feature_atlas_size = source_feature_bytes
            .checked_mul(source_count_u64)
            .filter(|bytes| *bytes <= MAX_STORAGE_BUFFER_BINDING_SIZE);
        let batched_refine = if sources.len() >= 4
            && let Some(bytes) = feature_atlas_size
            && let Some((_, _, width, height, _, Some((controls, pairs)))) = registration.as_ref()
        {
            let features = graph.create_buffer(BufferDesc::storage(bytes))?;
            graph.register_wgsl(
                ShaderId::new(BATCHED_PAIR_VALIDATE_SHADER),
                concat!(
                    include_str!("shaders/panorama_batched_pair_validate_wgsl.wgsl"),
                    include_str!("shaders/panorama_pair_validation_common_wgsl.wgsl")
                ),
            )?;
            Some((*controls, *pairs, *width, *height, features))
        } else {
            graph.register_wgsl(
                ShaderId::new(PAIR_VALIDATE_SHADER),
                concat!(
                    include_str!("shaders/panorama_unordered_pair_validate_wgsl.wgsl"),
                    include_str!("shaders/panorama_pair_validation_common_wgsl.wgsl")
                ),
            )?;
            None
        };
        graph.register_wgsl(
            ShaderId::new(SOURCE_FEATURES_SHADER),
            include_str!("shaders/panorama_unordered_source_features_wgsl.wgsl"),
        )?;
        let mut source_features = Vec::with_capacity(sources.len());
        for (index, source) in sources.iter().copied().enumerate() {
            let (features, offset, access, reads) = if let Some((_, _, _, _, atlas)) =
                batched_refine
            {
                let offset = u32::try_from(source_feature_bytes / 4 * index as u64)
                    .map_err(|_| PanoramaError::CanvasOverflow)?;
                (atlas, offset, Access::ReadWrite, vec![atlas])
            } else {
                let features = graph.create_buffer(BufferDesc::storage(source_feature_bytes))?;
                source_features.push(features);
                (features, 0, Access::Write, vec![])
            };
            graph.add_mixed_compute_pass(MixedComputePass {
                label: format!("panorama compute source {index} luminance and high-pass features"),
                shader: ShaderId::new(SOURCE_FEATURES_SHADER),
                reads: vec![source],
                writes: vec![],
                buffer_bindings: vec![BufferBinding::storage(1, features, access)],
                buffer_reads: reads,
                buffer_writes: vec![features],
                workgroups: workgroups(self.width, self.height),
                parameters: dimensions(self.width, self.height, offset, 0),
            })?;
        }
        if let Some((controls, pairs, control_width, control_height, features)) = batched_refine {
            graph.add_mixed_compute_pass(MixedComputePass {
                label: "panorama validate all unordered image pairs".into(),
                shader: ShaderId::new(BATCHED_PAIR_VALIDATE_SHADER),
                reads: vec![controls],
                writes: vec![],
                buffer_bindings: vec![
                    BufferBinding::storage(1, pair_matrix, Access::ReadWrite),
                    BufferBinding::storage(2, features, Access::Read),
                    BufferBinding::storage(3, pairs, Access::Read),
                ],
                buffer_reads: vec![pair_matrix, features, pairs],
                buffer_writes: vec![pair_matrix],
                workgroups: [pair_count_u32, 1, 1],
                parameters: [
                    self.width,
                    self.height,
                    control_width,
                    control_height,
                    source_count,
                    0,
                    0,
                    COARSE_SCALE,
                    COARSE_SCALE,
                    0,
                ]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect(),
            })?;
        } else {
            let mut pair_index = 0_u32;
            for left in 0..sources.len() {
                for right in (left + 1)..sources.len() {
                    let (control, control_width, control_height, control_index) = if let Some((
                        coarse_width,
                        coarse_height,
                        score_width,
                        score_height,
                        thumbnails,
                        batched,
                    )) =
                        registration.as_ref()
                    {
                        if let Some((control, _)) = batched {
                            (*control, *score_width, *score_height, pair_index)
                        } else {
                            let score_surface =
                                graph.create_texture(TextureDesc::rgba32_float_2d(
                                    *score_width,
                                    *score_height,
                                    TextureUsage::SAMPLED | TextureUsage::STORAGE,
                                ))?;
                            graph.add_compute_pass(ComputePass {
                                label: "panorama score coarse translation candidates".into(),
                                shader: ShaderId::new(COARSE_NCC_SHADER),
                                reads: vec![thumbnails[left], thumbnails[right]],
                                writes: vec![score_surface],
                                workgroups: [score_width.div_ceil(8), score_height.div_ceil(8), 1],
                                parameters: [
                                    *coarse_width,
                                    *coarse_height,
                                    *score_width,
                                    *score_height,
                                ]
                                .into_iter()
                                .flat_map(u32::to_le_bytes)
                                .collect(),
                            })?;
                            let control = graph.create_texture(TextureDesc::rgba32_float_2d(
                                1,
                                1,
                                TextureUsage::SAMPLED | TextureUsage::STORAGE,
                            ))?;
                            graph.add_compute_pass(ComputePass {
                                label: "panorama select strongest coarse translation".into(),
                                shader: ShaderId::new(COARSE_REDUCE_SHADER),
                                reads: vec![score_surface],
                                writes: vec![control],
                                workgroups: [1, 1, 1],
                                parameters: [*score_width, *score_height, 2, 0]
                                    .into_iter()
                                    .flat_map(u32::to_le_bytes)
                                    .collect(),
                            })?;
                            (control, *score_width, *score_height, 0)
                        }
                    } else {
                        let control = self.add_to_graph(graph, sources[left], sources[right])?;
                        (control, self.width, self.height, 0)
                    };
                    let (scale, radius) = if use_coarse_registration {
                        (COARSE_SCALE, COARSE_SCALE)
                    } else {
                        (1, 0)
                    };
                    graph.add_mixed_compute_pass(MixedComputePass {
                        label: "panorama validate unordered image pair content".into(),
                        shader: ShaderId::new(PAIR_VALIDATE_SHADER),
                        reads: vec![control],
                        writes: vec![],
                        buffer_bindings: vec![
                            BufferBinding::storage(1, pair_matrix, Access::ReadWrite),
                            BufferBinding::storage(2, source_features[left], Access::Read),
                            BufferBinding::storage(3, source_features[right], Access::Read),
                        ],
                        buffer_reads: vec![
                            pair_matrix,
                            source_features[left],
                            source_features[right],
                        ],
                        buffer_writes: vec![pair_matrix],
                        workgroups: [1, 1, 1],
                        parameters: [
                            self.width,
                            self.height,
                            control_width,
                            control_height,
                            source_count,
                            u32::try_from(left).map_err(|_| PanoramaError::CanvasOverflow)?,
                            u32::try_from(right).map_err(|_| PanoramaError::CanvasOverflow)?,
                            scale,
                            radius,
                            control_index,
                        ]
                        .into_iter()
                        .flat_map(u32::to_le_bytes)
                        .collect(),
                    })?;
                    pair_index = pair_index
                        .checked_add(1)
                        .ok_or(PanoramaError::CanvasOverflow)?;
                }
            }
            if pair_index != pair_count_u32 {
                return Err(PanoramaError::CanvasOverflow);
            }
        }
        graph.register_wgsl(
            ShaderId::new(POSE_SELECT_SHADER),
            include_str!("shaders/panorama_unordered_pose_select_wgsl.wgsl"),
        )?;
        graph.register_wgsl(
            ShaderId::new(POSE_RELAX_SHADER),
            include_str!("shaders/panorama_unordered_pose_relax_wgsl.wgsl"),
        )?;
        for _ in 0..sources.len() {
            graph.add_mixed_compute_pass(MixedComputePass {
                label: "panorama select strongest reachable pose".into(),
                shader: ShaderId::new(POSE_SELECT_SHADER),
                reads: vec![],
                writes: vec![],
                buffer_bindings: vec![
                    BufferBinding::storage(0, poses, Access::ReadWrite),
                    BufferBinding::storage(1, selected, Access::ReadWrite),
                ],
                buffer_reads: vec![poses, selected],
                buffer_writes: vec![poses, selected],
                workgroups: [1, 1, 1],
                parameters: [source_count, 0, 0, 0]
                    .into_iter()
                    .flat_map(u32::to_le_bytes)
                    .collect(),
            })?;
            graph.add_mixed_compute_pass(MixedComputePass {
                label: "panorama relax pose graph edges".into(),
                shader: ShaderId::new(POSE_RELAX_SHADER),
                reads: vec![],
                writes: vec![],
                buffer_bindings: vec![
                    BufferBinding::storage(0, pair_matrix, Access::Read),
                    BufferBinding::storage(1, poses, Access::ReadWrite),
                    BufferBinding::storage(2, selected, Access::Read),
                ],
                buffer_reads: vec![pair_matrix, poses, selected],
                buffer_writes: vec![poses],
                workgroups: [source_count.div_ceil(64).max(1), 1, 1],
                parameters: [source_count, 0, 0, 0]
                    .into_iter()
                    .flat_map(u32::to_le_bytes)
                    .collect(),
            })?;
        }
        graph.register_wgsl(
            ShaderId::new(GRAPH_VALIDATE_SHADER),
            include_str!("shaders/panorama_unordered_graph_validate_wgsl.wgsl"),
        )?;
        let validation_invocations = pair_index_max.max(source_count);
        let validation_workgroups = validation_invocations.div_ceil(64).max(1);
        let validation_dispatch_x = validation_workgroups.min(65_535);
        let validation_dispatch_y = validation_workgroups.div_ceil(validation_dispatch_x);
        graph.add_mixed_compute_pass(MixedComputePass {
            label: "panorama validate connectivity, loops, and canvas".into(),
            shader: ShaderId::new(GRAPH_VALIDATE_SHADER),
            reads: vec![],
            writes: vec![],
            buffer_bindings: vec![
                BufferBinding::storage(0, pair_matrix, Access::Read),
                BufferBinding::storage(1, poses, Access::Read),
                BufferBinding::storage(2, status, Access::ReadWrite),
            ],
            buffer_reads: vec![pair_matrix, poses, status],
            buffer_writes: vec![status],
            workgroups: [validation_dispatch_x, validation_dispatch_y, 1],
            parameters: [
                source_count,
                self.width,
                self.height,
                canvas.extent.width,
                canvas.extent.height,
                canvas.origin.0 as u32,
                canvas.origin.1 as u32,
                u32::try_from(MAXIMUM_LOOP_RESIDUAL).map_err(|_| PanoramaError::CanvasOverflow)?,
            ]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect(),
        })?;
        graph.register_wgsl(
            ShaderId::new(LAYOUT_FINALIZE_SHADER),
            include_str!("shaders/panorama_unordered_layout_finalize_wgsl.wgsl"),
        )?;
        graph.add_mixed_compute_pass(MixedComputePass {
            label: "panorama publish solved poses and status".into(),
            shader: ShaderId::new(LAYOUT_FINALIZE_SHADER),
            reads: vec![],
            writes: vec![],
            buffer_bindings: vec![
                BufferBinding::storage(0, poses, Access::Read),
                BufferBinding::storage(1, status, Access::Read),
                BufferBinding::storage(2, layout, Access::ReadWrite),
                BufferBinding::storage(3, pair_matrix, Access::Read),
            ],
            buffer_reads: vec![poses, status, pair_matrix, layout],
            buffer_writes: vec![layout],
            workgroups: [source_count.div_ceil(64).max(1), 1, 1],
            parameters: [
                source_count,
                canvas.origin.0 as u32,
                canvas.origin.1 as u32,
                canvas.extent.width,
                canvas.extent.height,
            ]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect(),
        })?;
        graph.register_wgsl(
            ShaderId::new(ACCUMULATE_SHADER),
            include_str!("shaders/panorama_accumulate_wgsl.wgsl"),
        )?;
        for (index, source) in sources.iter().copied().enumerate() {
            graph.add_mixed_compute_pass(MixedComputePass {
                label: "panorama accumulate weighted source".into(),
                shader: ShaderId::new(ACCUMULATE_SHADER),
                reads: vec![source],
                writes: vec![],
                buffer_bindings: vec![
                    BufferBinding::storage(1, sum, Access::ReadWrite),
                    BufferBinding::storage(2, weight, Access::ReadWrite),
                    BufferBinding::storage(3, layout, Access::Read),
                ],
                buffer_reads: vec![sum, weight, layout],
                buffer_writes: vec![sum, weight],
                workgroups: dispatch_2d,
                parameters: [
                    canvas.extent.width,
                    canvas.extent.height,
                    self.width,
                    self.height,
                    feather_width,
                    u32::try_from(index).map_err(|_| PanoramaError::CanvasOverflow)?,
                    dispatch_width,
                ]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect(),
            })?;
        }
        let output = graph.create_texture(TextureDesc::rgba8_2d(
            canvas.extent.width,
            canvas.extent.height,
            TextureUsage::STORAGE | TextureUsage::SAMPLED,
        ))?;
        graph.register_wgsl(
            ShaderId::new(RESOLVE_SHADER),
            include_str!("shaders/panorama_resolve_wgsl.wgsl"),
        )?;
        graph.add_mixed_compute_pass(MixedComputePass {
            label: "panorama normalize weighted sequence".into(),
            shader: ShaderId::new(RESOLVE_SHADER),
            reads: vec![],
            writes: vec![output],
            buffer_bindings: vec![
                BufferBinding::storage(1, sum, Access::Read),
                BufferBinding::storage(2, weight, Access::Read),
                BufferBinding::storage(3, layout, Access::Read),
            ],
            buffer_reads: vec![sum, weight, layout],
            buffer_writes: vec![],
            workgroups: dispatch_2d,
            parameters: [canvas.extent.width, canvas.extent.height, dispatch_width]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect(),
        })?;
        Ok(RegisteredPanoramaSequenceOutput {
            texture: output,
            layout,
            extent: canvas.extent,
            origin: canvas.origin,
            source_count: sources.len(),
        })
    }

    /// Declares four pair registrations, GPU grid validation, placement packing, and fixed-canvas
    /// stitching in one render graph. Registration controls remain on the GPU; the returned
    /// RGBA8 layout texture carries four unsigned 32-bit canvas-relative origins and a status
    /// record for explicit readback. No host synchronization or second source upload is added.
    pub fn add_registered_grid_to_graph(
        self,
        graph: &mut RenderGraph,
        sources: [TextureId; 4],
        canvas: PanoramaCanvas,
        feather_width: u32,
    ) -> Result<RegisteredPanoramaGraphOutput, PanoramaError> {
        canvas.validate()?;
        if feather_width == 0 {
            return Err(PanoramaError::InvalidFeatherWidth);
        }

        let expected = TextureDesc::rgba8_2d(
            self.width,
            self.height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST,
        );
        for source in sources {
            let desc = graph
                .texture_desc(source)
                .ok_or(GraphError::UnknownTexture { texture: source })?;
            if desc.dimension != ResourceDimension::D2 || desc.format != PixelFormat::Rgba8 {
                return Err(PanoramaError::UnsupportedInput);
            }
            if desc.extent != expected.extent {
                return Err(PanoramaError::MismatchedInputs);
            }
        }

        let controls = [
            self.add_to_graph(graph, sources[0], sources[1])?,
            self.add_to_graph(graph, sources[0], sources[2])?,
            self.add_to_graph(graph, sources[1], sources[3])?,
            self.add_to_graph(graph, sources[2], sources[3])?,
        ];
        let placements = self.add_grid_placement_to_graph(graph, controls, canvas)?;

        let output = graph.create_texture(TextureDesc::rgba8_2d(
            canvas.extent.width,
            canvas.extent.height,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))?;
        graph.register_wgsl(
            ShaderId::new(GRID_STITCH_DYNAMIC_SHADER),
            include_str!("shaders/panorama_grid_stitch_dynamic_wgsl.wgsl"),
        )?;
        graph.add_compute_pass(ComputePass {
            label: "panorama fixed-canvas registered grid stitch".into(),
            shader: ShaderId::new(GRID_STITCH_DYNAMIC_SHADER),
            reads: vec![sources[0], sources[1], sources[2], sources[3], placements],
            writes: vec![output],
            workgroups: workgroups(canvas.extent.width, canvas.extent.height),
            parameters: [
                self.width,
                self.height,
                canvas.extent.width,
                canvas.extent.height,
                canvas.origin.0 as u32,
                canvas.origin.1 as u32,
                feather_width,
                0,
            ]
            .into_iter()
            .flat_map(u32::to_ne_bytes)
            .collect(),
        })?;

        Ok(RegisteredPanoramaGraphOutput {
            texture: output,
            placements,
            extent: canvas.extent,
            origin: canvas.origin,
        })
    }

    /// Validates four previously generated registration controls and declares a GPU placement
    /// pass. This lower-level operation supports callers that manage registration controls
    /// explicitly; facade applications should prefer the semantic graph node.
    pub fn add_grid_placement_to_graph(
        self,
        graph: &mut RenderGraph,
        controls: [TextureId; 4],
        canvas: PanoramaCanvas,
    ) -> Result<TextureId, PanoramaError> {
        canvas.validate()?;
        for control in controls {
            let desc = graph
                .texture_desc(control)
                .ok_or(GraphError::UnknownTexture { texture: control })?;
            if desc.dimension != ResourceDimension::D2
                || desc.format != PixelFormat::Rgba32Float
                || desc.extent != Extent::new_2d(1, 1)
            {
                return Err(PanoramaError::InvalidControlTexture);
            }
        }
        let placements = graph.create_texture(TextureDesc::rgba8_2d(
            11,
            1,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))?;
        graph.register_wgsl(
            ShaderId::new(GRID_PLACE_SHADER),
            include_str!("shaders/panorama_grid_place_wgsl.wgsl"),
        )?;
        graph.add_compute_pass(ComputePass {
            label: "panorama validate grid and pack placements".into(),
            shader: ShaderId::new(GRID_PLACE_SHADER),
            reads: controls.to_vec(),
            writes: vec![placements],
            workgroups: [1, 1, 1],
            parameters: [
                self.width,
                self.height,
                canvas.extent.width,
                canvas.extent.height,
                canvas.origin.0 as u32,
                canvas.origin.1 as u32,
            ]
            .into_iter()
            .flat_map(u32::to_ne_bytes)
            .collect(),
        })?;
        Ok(placements)
    }

    /// Validates and decodes a 1x1 RGBA32Float registration control record.
    pub fn decode(self, record: &[u8]) -> Result<PanoramaAlignment, PanoramaError> {
        if record.len() != 16 {
            return Err(PanoramaError::InvalidPeakRecord {
                actual_bytes: record.len(),
            });
        }
        let mut values = [0.0_f32; 4];
        for (index, value) in values.iter_mut().enumerate() {
            let start = index * 4;
            *value = f32::from_ne_bytes(
                record[start..start + 4]
                    .try_into()
                    .expect("control texel channel has four bytes"),
            );
        }
        if values.iter().any(|value| !value.is_finite())
            || values[0].fract() != 0.0
            || values[1].fract() != 0.0
            || values[0].abs() > (self.width / 2) as f32
            || values[1].abs() > (self.height / 2) as f32
        {
            return Err(PanoramaError::InvalidPeakRecord {
                actual_bytes: record.len(),
            });
        }
        let peak = values[2];
        let runner_up = values[3];
        let confidence = ((peak - runner_up) / peak.abs().max(f32::EPSILON)).clamp(0.0, 1.0);
        if peak <= MINIMUM_PEAK || runner_up >= peak || confidence < MINIMUM_CONFIDENCE {
            return Err(PanoramaError::AmbiguousPeak {
                peak,
                runner_up,
                confidence,
            });
        }
        let translation = MotionVector {
            dx: values[0] as i32,
            dy: values[1] as i32,
        };
        validate_overlap(self.width, self.height, translation)?;
        Ok(PanoramaAlignment {
            translation,
            confidence,
            width: self.width,
            height: self.height,
        })
    }
}

/// Fixed output bounds for a graph-declared registered panorama.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PanoramaCanvas {
    /// Output extent in pixels.
    extent: Extent,
    /// World-space coordinate represented by the output's upper-left pixel.
    origin: (i32, i32),
}

impl PanoramaCanvas {
    /// Creates a non-empty 2D canvas whose world-space endpoint is representable.
    pub fn new(extent: Extent, origin: (i32, i32)) -> Result<Self, PanoramaError> {
        let canvas = Self { extent, origin };
        canvas.validate()?;
        Ok(canvas)
    }

    fn validate(self) -> Result<(), PanoramaError> {
        let extent = self.extent;
        let origin = self.origin;
        if extent.width == 0
            || extent.height == 0
            || extent.depth != 1
            || i32::try_from(extent.width).is_err()
            || i32::try_from(extent.height).is_err()
            || origin.0.checked_add(extent.width as i32).is_none()
            || origin.1.checked_add(extent.height as i32).is_none()
        {
            return Err(PanoramaError::InvalidCanvas);
        }
        Ok(())
    }

    /// Returns the fixed output extent.
    pub const fn extent(self) -> Extent {
        self.extent
    }

    /// Returns the world-space origin.
    pub const fn origin(self) -> (i32, i32) {
        self.origin
    }
}

#[cfg(test)]
mod canvas_validation_tests {
    use super::*;

    #[test]
    fn invalid_canvas_literal_fails_before_graph_mutation() {
        let descriptor =
            TextureDesc::rgba8_2d(8, 8, TextureUsage::SAMPLED | TextureUsage::COPY_DST);
        let invalid_canvases = [
            PanoramaCanvas {
                extent: Extent::new_3d(8, 8, 0),
                origin: (0, 0),
            },
            PanoramaCanvas {
                extent: Extent::new_2d(8, 8),
                origin: (i32::MAX - 4, i32::MIN),
            },
        ];

        for invalid_canvas in invalid_canvases {
            let mut graph = RenderGraph::new();
            let sources = std::array::from_fn(|_| graph.import_texture(descriptor).unwrap());
            let error = PanoramaRegistration::new(8, 8)
                .unwrap()
                .add_registered_grid_to_graph(&mut graph, sources, invalid_canvas, 2)
                .unwrap_err();

            assert_eq!(error, PanoramaError::InvalidCanvas);
            let plan = graph.finish().unwrap();
            assert!(plan.passes().is_empty());
            assert_eq!(plan.textures().len(), sources.len());
        }
    }
}

/// Runtime validation reported by the one-plan registered panorama graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PanoramaDiagnostics {
    /// All source pairs, solved poses, loop checks, and canvas bounds are valid.
    Ready,
    /// A candidate image pair had an ambiguous registration peak.
    AmbiguousRegistration {
        /// Index of the registration edge associated with the status.
        edge: u32,
    },
    /// A candidate image pair leaves less than the supported 30% common image area.
    InsufficientOverlap {
        /// Index of the registration edge associated with the status.
        edge: u32,
    },
    /// The redundant 2x2 paths disagree by more than one pixel.
    InconsistentGridCycle {
        /// Disagreement between registration paths, in pixels.
        residual: (i32, i32),
    },
    /// The validated source layout does not fit completely inside the caller's canvas.
    CanvasOutOfBounds {
        /// Caller-order index of the affected source.
        source: u32,
    },
    /// The registration record contains invalid numeric values.
    InvalidRegistration {
        /// Index of the registration edge associated with the status.
        edge: u32,
    },
    /// No valid overlap path connects this caller-order input to the anchor image at index 0.
    DisconnectedSource {
        /// Caller-order index of the affected source.
        source: u32,
    },
    /// A redundant pair registration disagrees with the solved placement difference.
    InconsistentPair {
        /// Caller-order indices of the inconsistent source pair.
        pair: (u32, u32),
        /// Difference between the pair registration and the solved pose difference.
        residual: (i32, i32),
    },
}

impl PanoramaDiagnostics {
    /// Decodes the 11-pixel RGBA8 placement/status sidecar returned by an explicit readback.
    pub fn decode_rgba8(bytes: &[u8]) -> Result<Self, PanoramaError> {
        if bytes.len() != 11 * 4 {
            return Err(PanoramaError::InvalidDiagnosticsRecord {
                actual_bytes: bytes.len(),
            });
        }
        let status = &bytes[8 * 4..9 * 4];
        match status[0] {
            0 => Ok(Self::Ready),
            1..=4 => Ok(Self::AmbiguousRegistration {
                edge: u32::from(status[0] - 1),
            }),
            5..=8 => Ok(Self::InsufficientOverlap {
                edge: u32::from(status[0] - 5),
            }),
            9 => Ok(Self::InconsistentGridCycle {
                residual: (decode_i32_word(bytes, 9), decode_i32_word(bytes, 10)),
            }),
            10 => Ok(Self::CanvasOutOfBounds {
                source: status[1] as u32,
            }),
            11 => Ok(Self::InvalidRegistration {
                edge: status[1] as u32,
            }),
            _ => Err(PanoramaError::InvalidDiagnosticsRecord {
                actual_bytes: bytes.len(),
            }),
        }
    }
}

/// Typed result of reading a registered panorama's placement/status texture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PanoramaReadback {
    /// Pair-registration, connectivity, loop-closure, and canvas validation result.
    pub status: PanoramaDiagnostics,
    /// Canvas-relative signed source origins in caller input order. Failed graph solves may retain
    /// partial placements; callers must check `status` before using them.
    pub placements: Option<Vec<(i32, i32)>>,
}

impl PanoramaReadback {
    /// Decodes a little-endian status header followed by `count` signed x/y placements.
    pub fn decode_buffer(bytes: &[u8], count: usize) -> Result<Self, PanoramaError> {
        let expected = count
            .checked_mul(8)
            .and_then(|size| size.checked_add(16))
            .ok_or(PanoramaError::InvalidDiagnosticsRecord {
                actual_bytes: bytes.len(),
            })?;
        if count == 0 || bytes.len() != expected {
            return Err(PanoramaError::InvalidDiagnosticsRecord {
                actual_bytes: bytes.len(),
            });
        }
        let count_u32 =
            u32::try_from(count).map_err(|_| PanoramaError::InvalidDiagnosticsRecord {
                actual_bytes: bytes.len(),
            })?;
        let word = |offset: usize| {
            u32::from_le_bytes(
                bytes[offset..offset + 4]
                    .try_into()
                    .expect("validated buffer size"),
            )
        };
        let signed = |offset: usize| {
            i32::from_le_bytes(
                bytes[offset..offset + 4]
                    .try_into()
                    .expect("validated buffer size"),
            )
        };
        let code = word(0);
        let index = word(4);
        let status = match code {
            0 => PanoramaDiagnostics::Ready,
            1 => PanoramaDiagnostics::AmbiguousRegistration { edge: index },
            2 => PanoramaDiagnostics::InsufficientOverlap { edge: index },
            3 => PanoramaDiagnostics::InvalidRegistration { edge: index },
            4 => PanoramaDiagnostics::CanvasOutOfBounds { source: index },
            5 => PanoramaDiagnostics::DisconnectedSource { source: index },
            6 => PanoramaDiagnostics::InconsistentPair {
                pair: (index / count_u32, index % count_u32),
                residual: (signed(8), signed(12)),
            },
            _ => {
                return Err(PanoramaError::InvalidDiagnosticsRecord {
                    actual_bytes: bytes.len(),
                });
            }
        };
        let placements =
            (!matches!(status, PanoramaDiagnostics::CanvasOutOfBounds { .. })).then(|| {
                (0..count)
                    .map(|source| {
                        let offset = 16 + source * 8;
                        (signed(offset), signed(offset + 4))
                    })
                    .collect()
            });
        Ok(Self { status, placements })
    }

    /// Decodes the 11-pixel RGBA8 placement/status sidecar returned by an explicit readback.
    pub fn decode_rgba8(bytes: &[u8]) -> Result<Self, PanoramaError> {
        let status = PanoramaDiagnostics::decode_rgba8(bytes)?;
        let placements = if status == PanoramaDiagnostics::Ready {
            Some(
                (0..4)
                    .map(|index| {
                        let x_start = index * 4;
                        let y_start = (index + 4) * 4;
                        (
                            i32::from_le_bytes(
                                bytes[x_start..x_start + 4]
                                    .try_into()
                                    .expect("validated sidecar size"),
                            ),
                            i32::from_le_bytes(
                                bytes[y_start..y_start + 4]
                                    .try_into()
                                    .expect("validated sidecar size"),
                            ),
                        )
                    })
                    .collect(),
            )
        } else {
            None
        };
        Ok(Self { status, placements })
    }
}

fn decode_i32_word(bytes: &[u8], pixel: usize) -> i32 {
    let start = pixel * 4;
    i32::from_le_bytes(
        bytes[start..start + 4]
            .try_into()
            .expect("validated sidecar size"),
    )
}

/// Fixed-canvas output and GPU layout/status resource from a single-plan panorama graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegisteredPanoramaGraphOutput {
    /// Graph-local stitched RGBA8 texture.
    pub texture: TextureId,
    /// RGBA8 11x1 sidecar: four 32-bit x origins, four 32-bit y origins, one status record, and
    /// two signed 32-bit cycle residuals.
    /// The integer origins are relative to `origin`; read this texture only when placement or
    /// diagnostics are needed by the host.
    pub placements: TextureId,
    /// Caller-selected fixed extent.
    pub extent: Extent,
    /// World-space origin selected by the caller.
    pub origin: (i32, i32),
}

/// Fixed-canvas output and signed placement/status buffer for an ordered source sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegisteredPanoramaSequenceOutput {
    /// Graph-local stitched RGBA8 texture.
    pub texture: TextureId,
    /// Little-endian status and source placement storage buffer.
    pub layout: BufferId,
    /// Caller-selected fixed extent.
    pub extent: Extent,
    /// World-space origin selected by the caller.
    pub origin: (i32, i32),
    /// Number of source images in traversal order.
    pub source_count: usize,
}

fn add_peak_reduction(
    graph: &mut RenderGraph,
    score_surface: TextureId,
    width: u32,
    height: u32,
    input_is_score_surface: bool,
) -> Result<TextureId, PanoramaError> {
    let shader = ShaderId::new(PEAK_REDUCE_SHADER);
    graph.register_wgsl(
        shader.clone(),
        include_str!("shaders/panorama_peak_reduce_wgsl.wgsl"),
    )?;
    let mut input = score_surface;
    let (mut source_width, mut source_height) = (width, height);
    let mut is_score_surface = input_is_score_surface;
    while source_width > 1 || source_height > 1 {
        let destination_width = source_width.div_ceil(2);
        let destination_height = source_height.div_ceil(2);
        let output = graph.create_texture(TextureDesc::rgba32_float_2d(
            destination_width,
            destination_height,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))?;
        graph.add_compute_pass(ComputePass {
            label: "panorama GPU peak reduction level".into(),
            shader: shader.clone(),
            reads: vec![input],
            writes: vec![output],
            workgroups: workgroups(destination_width, destination_height),
            parameters: [
                source_width,
                source_height,
                destination_width,
                destination_height,
                u32::from(is_score_surface),
            ]
            .into_iter()
            .flat_map(u32::to_ne_bytes)
            .collect(),
        })?;
        input = output;
        source_width = destination_width;
        source_height = destination_height;
        is_score_surface = false;
    }
    Ok(input)
}

/// A validated translation from the reference image to the current capture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PanoramaAlignment {
    translation: MotionVector,
    confidence: f32,
    width: u32,
    height: u32,
}

impl PanoramaAlignment {
    /// Returns how far scene content moved from the reference into the current capture.
    pub const fn translation(self) -> MotionVector {
        self.translation
    }

    /// Returns the normalized peak separation used to accept this alignment.
    pub const fn confidence(self) -> f32 {
        self.confidence
    }
}

/// A validated four-image translation layout for a two-by-two panorama grid.
///
/// Origins are ordered top-left, top-right, bottom-left, bottom-right. The constructor accepts
/// GPU registration results for edges `(top-left, top-right)`, `(top-left, bottom-left)`,
/// `(top-right, bottom-right)`, and `(bottom-left, bottom-right)` and rejects a cycle residual
/// greater than one pixel on either axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PanoramaGridAlignment {
    width: u32,
    height: u32,
    origins: [(i32, i32); 4],
}

impl PanoramaGridAlignment {
    /// Solves and validates a 2×2 layout from four adjacent pairwise registration results.
    pub fn from_2x2_edges(edges: [PanoramaAlignment; 4]) -> Result<Self, PanoramaError> {
        let width = edges[0].width;
        let height = edges[0].height;
        if edges
            .iter()
            .any(|edge| edge.width != width || edge.height != height)
        {
            return Err(PanoramaError::AlignmentExtentMismatch);
        }

        let top_right = relative_origin(edges[0].translation)?;
        let bottom_left = relative_origin(edges[1].translation)?;
        let bottom_right_from_top = add_origins(top_right, relative_origin(edges[2].translation)?)?;
        let bottom_right_from_left =
            add_origins(bottom_left, relative_origin(edges[3].translation)?)?;
        let residual = (
            i64::from(bottom_right_from_top.0) - i64::from(bottom_right_from_left.0),
            i64::from(bottom_right_from_top.1) - i64::from(bottom_right_from_left.1),
        );
        if residual.0.abs() > 1 || residual.1.abs() > 1 {
            return Err(PanoramaError::InconsistentGridCycle { residual });
        }

        let bottom_right = (
            (i64::from(bottom_right_from_top.0) + i64::from(bottom_right_from_left.0)) / 2,
            (i64::from(bottom_right_from_top.1) + i64::from(bottom_right_from_left.1)) / 2,
        );
        let bottom_right = (
            i32::try_from(bottom_right.0).map_err(|_| PanoramaError::CanvasOverflow)?,
            i32::try_from(bottom_right.1).map_err(|_| PanoramaError::CanvasOverflow)?,
        );
        Ok(Self {
            width,
            height,
            origins: [(0, 0), top_right, bottom_left, bottom_right],
        })
    }

    /// Returns the four image origins in top-left, top-right, bottom-left, bottom-right order.
    pub const fn origins(self) -> [(i32, i32); 4] {
        self.origins
    }
}

fn relative_origin(translation: MotionVector) -> Result<(i32, i32), PanoramaError> {
    Ok((
        translation
            .dx
            .checked_neg()
            .ok_or(PanoramaError::CanvasOverflow)?,
        translation
            .dy
            .checked_neg()
            .ok_or(PanoramaError::CanvasOverflow)?,
    ))
}

fn add_origins(left: (i32, i32), right: (i32, i32)) -> Result<(i32, i32), PanoramaError> {
    Ok((
        left.0
            .checked_add(right.0)
            .ok_or(PanoramaError::CanvasOverflow)?,
        left.1
            .checked_add(right.1)
            .ok_or(PanoramaError::CanvasOverflow)?,
    ))
}

/// Creates a translated union canvas and GPU-feathers two overlapping inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PanoramaStitch {
    feather_width: u32,
}

impl PanoramaStitch {
    /// Creates a stitch operation with a positive feather width in pixels.
    pub fn new(feather_width: u32) -> Result<Self, PanoramaError> {
        if feather_width == 0 {
            return Err(PanoramaError::InvalidFeatherWidth);
        }
        Ok(Self { feather_width })
    }

    /// Adds a translation stitch pass to the graph.
    pub fn add_to_graph(
        self,
        graph: &mut RenderGraph,
        reference: TextureId,
        current: TextureId,
        alignment: PanoramaAlignment,
    ) -> Result<PanoramaGraphOutput, PanoramaError> {
        let reference_desc = graph
            .texture_desc(reference)
            .ok_or(GraphError::UnknownTexture { texture: reference })?;
        let current_desc = graph
            .texture_desc(current)
            .ok_or(GraphError::UnknownTexture { texture: current })?;
        if reference_desc.dimension != ResourceDimension::D2
            || current_desc.dimension != ResourceDimension::D2
            || reference_desc.format != PixelFormat::Rgba8
            || current_desc.format != PixelFormat::Rgba8
        {
            return Err(PanoramaError::UnsupportedInput);
        }
        if reference_desc.extent != current_desc.extent {
            return Err(PanoramaError::MismatchedInputs);
        }
        let width = reference_desc.extent.width;
        let height = reference_desc.extent.height;
        if alignment.width != width || alignment.height != height {
            return Err(PanoramaError::AlignmentExtentMismatch);
        }
        validate_overlap(width, height, alignment.translation)?;
        let (extent, origin) = panorama_canvas(width, height, alignment.translation)?;
        let output = graph.create_texture(TextureDesc::rgba8_2d(
            extent.width,
            extent.height,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))?;
        graph.register_wgsl(
            ShaderId::new(STITCH_SHADER),
            include_str!("shaders/panorama_stitch_wgsl.wgsl"),
        )?;
        graph.add_compute_pass(ComputePass {
            label: "panorama translated feather stitch".into(),
            shader: ShaderId::new(STITCH_SHADER),
            reads: vec![reference, current],
            writes: vec![output],
            workgroups: workgroups(extent.width, extent.height),
            parameters: [
                width,
                height,
                extent.width,
                extent.height,
                origin.0 as u32,
                origin.1 as u32,
                (-alignment.translation.dx) as u32,
                (-alignment.translation.dy) as u32,
                self.feather_width,
                0,
                0,
                0,
            ]
            .into_iter()
            .flat_map(u32::to_ne_bytes)
            .collect(),
        })?;
        Ok(PanoramaGraphOutput {
            texture: output,
            extent,
            origin,
        })
    }

    /// Adds one GPU pass that feathers four placed RGBA8 images into a 2×2 panorama canvas.
    pub fn add_grid_to_graph(
        self,
        graph: &mut RenderGraph,
        sources: [TextureId; 4],
        alignment: PanoramaGridAlignment,
    ) -> Result<PanoramaGraphOutput, PanoramaError> {
        let first = graph
            .texture_desc(sources[0])
            .ok_or(GraphError::UnknownTexture {
                texture: sources[0],
            })?;
        if first.dimension != ResourceDimension::D2 || first.format != PixelFormat::Rgba8 {
            return Err(PanoramaError::UnsupportedInput);
        }
        for source in sources.iter().copied().skip(1) {
            let desc = graph
                .texture_desc(source)
                .ok_or(GraphError::UnknownTexture { texture: source })?;
            if desc.dimension != ResourceDimension::D2 || desc.format != PixelFormat::Rgba8 {
                return Err(PanoramaError::UnsupportedInput);
            }
            if desc.extent != first.extent {
                return Err(PanoramaError::MismatchedInputs);
            }
        }
        let width = first.extent.width;
        let height = first.extent.height;
        if alignment.width != width || alignment.height != height {
            return Err(PanoramaError::AlignmentExtentMismatch);
        }
        let (extent, origin) = panorama_grid_canvas(width, height, alignment.origins)?;
        let output = graph.create_texture(TextureDesc::rgba8_2d(
            extent.width,
            extent.height,
            TextureUsage::SAMPLED | TextureUsage::STORAGE,
        ))?;
        graph.register_wgsl(
            ShaderId::new(GRID_STITCH_SHADER),
            include_str!("shaders/panorama_grid_stitch_wgsl.wgsl"),
        )?;
        let mut parameters = vec![
            width,
            height,
            extent.width,
            extent.height,
            origin.0 as u32,
            origin.1 as u32,
            self.feather_width,
            0,
        ]
        .into_iter()
        .flat_map(u32::to_ne_bytes)
        .collect::<Vec<_>>();
        for (source_x, source_y) in alignment.origins {
            parameters.extend_from_slice(&source_x.to_ne_bytes());
            parameters.extend_from_slice(&source_y.to_ne_bytes());
        }
        graph.add_compute_pass(ComputePass {
            label: "panorama 2x2 grid feather stitch".into(),
            shader: ShaderId::new(GRID_STITCH_SHADER),
            reads: sources.to_vec(),
            writes: vec![output],
            workgroups: workgroups(extent.width, extent.height),
            parameters,
        })?;
        Ok(PanoramaGraphOutput {
            texture: output,
            extent,
            origin,
        })
    }
}

const GRID_STITCH_SHADER: &str = "motionforge.panorama.grid_stitch";

/// Describes the stitched texture and its reference-world origin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PanoramaGraphOutput {
    /// Graph-local output texture.
    pub texture: TextureId,
    /// Minimal union-canvas extent in pixels.
    pub extent: Extent,
    /// Reference-world coordinate of the output's upper-left pixel.
    pub origin: (i32, i32),
}

/// An owned RGBA8 panorama image and its reference-world origin.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PanoramaImage {
    /// Row-major RGBA8 output pixels.
    pub pixels: Vec<u8>,
    /// Minimal union-canvas extent in pixels.
    pub extent: Extent,
    /// Reference-world coordinate of the output's upper-left pixel.
    pub origin: (i32, i32),
}

/// Computes a CPU reference for translation and feather stitching.
pub fn stitch_panorama_rgba8(
    reference: &[u8],
    current: &[u8],
    width: u32,
    height: u32,
    translation: MotionVector,
    feather_width: u32,
) -> Result<PanoramaImage, PanoramaError> {
    if width == 0 || height == 0 {
        return Err(PanoramaError::InvalidExtent);
    }
    if feather_width == 0 {
        return Err(PanoramaError::InvalidFeatherWidth);
    }
    let input_bytes = image_byte_count(width, height)?;
    for input in [reference, current] {
        if input.len() != input_bytes {
            return Err(PanoramaError::InputLength {
                expected: input_bytes,
                actual: input.len(),
            });
        }
    }
    validate_overlap(width, height, translation)?;
    let (extent, origin) = panorama_canvas(width, height, translation)?;
    let output_bytes = image_byte_count(extent.width, extent.height)?;
    let mut pixels = Vec::new();
    pixels
        .try_reserve_exact(output_bytes)
        .map_err(|_| PanoramaError::CanvasOverflow)?;
    pixels.resize(output_bytes, 0);
    let current_origin_x = -i64::from(translation.dx);
    let current_origin_y = -i64::from(translation.dy);
    for out_y in 0..extent.height {
        for out_x in 0..extent.width {
            let world_x = i64::from(origin.0) + i64::from(out_x);
            let world_y = i64::from(origin.1) + i64::from(out_y);
            let reference_x = world_x;
            let reference_y = world_y;
            let current_x = world_x - current_origin_x;
            let current_y = world_y - current_origin_y;
            let reference_valid = in_bounds(reference_x, reference_y, width, height);
            let current_valid = in_bounds(current_x, current_y, width, height);
            let output_offset = (out_y as usize * extent.width as usize + out_x as usize) * 4;
            match (reference_valid, current_valid) {
                (false, false) => {}
                (true, false) => {
                    copy_pixel(
                        reference,
                        width,
                        reference_x,
                        reference_y,
                        &mut pixels[output_offset..],
                    );
                }
                (false, true) => {
                    copy_pixel(
                        current,
                        width,
                        current_x,
                        current_y,
                        &mut pixels[output_offset..],
                    );
                }
                (true, true) => {
                    let reference_weight = edge_weight(
                        reference_x as u32,
                        reference_y as u32,
                        width,
                        height,
                        feather_width,
                    );
                    let current_weight = edge_weight(
                        current_x as u32,
                        current_y as u32,
                        width,
                        height,
                        feather_width,
                    );
                    let total = reference_weight + current_weight;
                    let reference_weight = if total > 0.0 {
                        reference_weight / total
                    } else {
                        0.5
                    };
                    let current_weight = 1.0 - reference_weight;
                    let reference_offset =
                        (reference_y as usize * width as usize + reference_x as usize) * 4;
                    let current_offset =
                        (current_y as usize * width as usize + current_x as usize) * 4;
                    for channel in 0..4 {
                        let value = f32::from(reference[reference_offset + channel])
                            * reference_weight
                            + f32::from(current[current_offset + channel]) * current_weight;
                        pixels[output_offset + channel] = value.round().clamp(0.0, 255.0) as u8;
                    }
                }
            }
        }
    }
    Ok(PanoramaImage {
        pixels,
        extent,
        origin,
    })
}

/// Computes a CPU reference for order-independent feather stitching of a 2×2 image grid.
pub fn stitch_panorama_grid_rgba8(
    sources: &[&[u8]; 4],
    width: u32,
    height: u32,
    alignment: PanoramaGridAlignment,
    feather_width: u32,
) -> Result<PanoramaImage, PanoramaError> {
    if width == 0 || height == 0 {
        return Err(PanoramaError::InvalidExtent);
    }
    if feather_width == 0 {
        return Err(PanoramaError::InvalidFeatherWidth);
    }
    if alignment.width != width || alignment.height != height {
        return Err(PanoramaError::AlignmentExtentMismatch);
    }
    let input_bytes = image_byte_count(width, height)?;
    for source in sources {
        if source.len() != input_bytes {
            return Err(PanoramaError::InputLength {
                expected: input_bytes,
                actual: source.len(),
            });
        }
    }

    let (extent, origin) = panorama_grid_canvas(width, height, alignment.origins)?;
    let output_bytes = image_byte_count(extent.width, extent.height)?;
    let mut pixels = Vec::new();
    pixels
        .try_reserve_exact(output_bytes)
        .map_err(|_| PanoramaError::CanvasOverflow)?;
    pixels.resize(output_bytes, 0);
    let source_origins = alignment.origins;

    for output_y in 0..extent.height {
        for output_x in 0..extent.width {
            let world_x = i64::from(origin.0) + i64::from(output_x);
            let world_y = i64::from(origin.1) + i64::from(output_y);
            let mut total_weight = 0.0_f32;
            let mut weighted = [0.0_f32; 4];
            for (source, &(source_x, source_y)) in sources.iter().zip(&source_origins) {
                let x = world_x - i64::from(source_x);
                let y = world_y - i64::from(source_y);
                if !in_bounds(x, y, width, height) {
                    continue;
                }
                let weight = edge_weight(x as u32, y as u32, width, height, feather_width);
                let source_offset = (y as usize * width as usize + x as usize) * 4;
                for channel in 0..4 {
                    weighted[channel] += f32::from(source[source_offset + channel]) * weight;
                }
                total_weight += weight;
            }
            if total_weight > 0.0 {
                let output_offset =
                    (output_y as usize * extent.width as usize + output_x as usize) * 4;
                for channel in 0..4 {
                    pixels[output_offset + channel] =
                        (weighted[channel] / total_weight).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
    }
    Ok(PanoramaImage {
        pixels,
        extent,
        origin,
    })
}

/// Errors returned by panorama registration and stitching.
#[derive(Debug, PartialEq)]
pub enum PanoramaError {
    /// At least one source image is required.
    EmptyInputs,
    /// A graph-local source texture is listed at more than one input position.
    DuplicateSource {
        /// Caller-order index of the affected source.
        source: usize,
    },
    /// The registration dimensions are not valid radix-2 FFT dimensions.
    RegistrationExtent(FftError),
    /// Source texture dimensions must be non-zero.
    InvalidExtent,
    /// The caller-selected fixed canvas is not a representable non-empty 2D region.
    InvalidCanvas,
    /// A source's fixed or registered position cannot fit inside the chosen canvas.
    SourceOutsideCanvas {
        /// Caller-order index of the affected source.
        source: usize,
    },
    /// A storage resource exceeds WebGPU's guaranteed storage-buffer binding size.
    StorageBufferTooLarge {
        /// Requested storage buffer size in bytes.
        buffer_size: u64,
        /// Maximum supported storage buffer size in bytes.
        maximum: u64,
    },
    /// The registered panorama node was attached without caller-selected output bounds.
    MissingCanvas,
    /// The registration readback must contain exactly one RGBA32Float texel.
    InvalidPeakRecord {
        /// Number of bytes received in the readback record.
        actual_bytes: usize,
    },
    /// Each registration dimension must be at least eight pixels for a distinct runner-up peak.
    InsufficientRegistrationExtent {
        /// Image width in pixels.
        width: u32,
        /// Image height in pixels.
        height: u32,
        /// Minimum supported dimension in pixels.
        minimum: u32,
    },
    /// The primary correlation peak is too weak or not sufficiently isolated.
    AmbiguousPeak {
        /// Primary registration correlation peak.
        peak: f32,
        /// Second registration correlation peak.
        runner_up: f32,
        /// Confidence computed for the selected peak.
        confidence: f32,
    },
    /// A registration control must be a graph-local 1x1 RGBA32Float texture.
    InvalidControlTexture,
    /// The accepted translation leaves too little image area in common.
    InsufficientOverlap {
        /// Number of overlapping pixels observed.
        actual_pixels: u64,
        /// Minimum number of overlapping pixels required.
        required_pixels: u64,
    },
    /// The feather width must be positive.
    InvalidFeatherWidth,
    /// Input textures must be 2D RGBA8.
    UnsupportedInput,
    /// Stitch inputs must have identical extents and formats.
    MismatchedInputs,
    /// The validated registration must match the stitch input extent.
    AlignmentExtentMismatch,
    /// The four pairwise translations do not close a 2×2 grid cycle within one pixel.
    InconsistentGridCycle {
        /// Disagreement between registration paths, in pixels.
        residual: (i64, i64),
    },
    /// An input byte slice does not match its declared RGBA8 dimensions.
    InputLength {
        /// Required input length in bytes.
        expected: usize,
        /// Actual input length in bytes.
        actual: usize,
    },
    /// The placement/status sidecar has an invalid byte length or unknown status code.
    InvalidDiagnosticsRecord {
        /// Number of bytes received in the readback record.
        actual_bytes: usize,
    },
    /// The union canvas or its owned pixel allocation exceeds representable limits.
    CanvasOverflow,
    /// Render graph resource validation failed.
    Graph(GraphError),
}

impl From<GraphError> for PanoramaError {
    fn from(error: GraphError) -> Self {
        Self::Graph(error)
    }
}

impl std::fmt::Display for PanoramaError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyInputs => formatter.write_str("panorama requires at least one source image"),
            Self::DuplicateSource { source } => write!(
                formatter,
                "panorama input at index {source} repeats an earlier source texture"
            ),
            Self::RegistrationExtent(error) => {
                write!(formatter, "invalid registration extent: {error}")
            }
            Self::InvalidExtent => formatter.write_str("panorama dimensions must be non-zero"),
            Self::InvalidCanvas => formatter.write_str(
                "panorama canvas must be a non-empty 2D extent with representable world bounds",
            ),
            Self::SourceOutsideCanvas { source } => write!(
                formatter,
                "panorama source {source} cannot fit inside the fixed canvas"
            ),
            Self::StorageBufferTooLarge {
                buffer_size,
                maximum,
            } => write!(
                formatter,
                "panorama storage buffer requires {buffer_size} bytes; guaranteed maximum is {maximum} bytes"
            ),
            Self::MissingCanvas => formatter.write_str(
                "registered panorama graph node requires an explicit fixed output canvas",
            ),
            Self::InvalidPeakRecord { actual_bytes } => write!(
                formatter,
                "expected a 16-byte panorama peak record, received {actual_bytes} bytes"
            ),
            Self::InsufficientRegistrationExtent {
                width,
                height,
                minimum,
            } => write!(
                formatter,
                "panorama registration extent {width}x{height} must be at least {minimum}x{minimum}"
            ),
            Self::AmbiguousPeak {
                peak,
                runner_up,
                confidence,
            } => write!(
                formatter,
                "ambiguous panorama registration (peak {peak}, runner-up {runner_up}, confidence {confidence})"
            ),
            Self::InvalidControlTexture => {
                formatter.write_str("panorama placement controls must be 1x1 RGBA32Float textures")
            }
            Self::InsufficientOverlap {
                actual_pixels,
                required_pixels,
            } => write!(
                formatter,
                "panorama overlap is {actual_pixels} pixels; at least {required_pixels} are required"
            ),
            Self::InvalidFeatherWidth => {
                formatter.write_str("panorama feather width must be positive")
            }
            Self::UnsupportedInput => {
                formatter.write_str("panorama inputs must be 2D RGBA8 textures")
            }
            Self::MismatchedInputs => {
                formatter.write_str("panorama inputs must have identical extents")
            }
            Self::AlignmentExtentMismatch => {
                formatter.write_str("panorama alignment extent does not match the stitch inputs")
            }
            Self::InconsistentGridCycle { residual } => write!(
                formatter,
                "panorama grid registration cycle residual is ({}, {}) pixels",
                residual.0, residual.1
            ),
            Self::InputLength { expected, actual } => write!(
                formatter,
                "expected {expected} RGBA8 bytes, received {actual}"
            ),
            Self::InvalidDiagnosticsRecord { actual_bytes } => write!(
                formatter,
                "expected a 44-byte panorama placement/status record, received {actual_bytes} bytes"
            ),
            Self::CanvasOverflow => {
                formatter.write_str("panorama canvas exceeds representable allocation limits")
            }
            Self::Graph(error) => write!(formatter, "panorama graph error: {error}"),
        }
    }
}

impl std::error::Error for PanoramaError {}

fn validate_overlap(
    width: u32,
    height: u32,
    translation: MotionVector,
) -> Result<(), PanoramaError> {
    if width == 0 || height == 0 {
        return Err(PanoramaError::InvalidExtent);
    }
    let overlap_width = (i64::from(width) - i64::from(translation.dx).abs()).max(0) as u64;
    let overlap_height = (i64::from(height) - i64::from(translation.dy).abs()).max(0) as u64;
    let actual_pixels = overlap_width
        .checked_mul(overlap_height)
        .ok_or(PanoramaError::CanvasOverflow)?;
    let total_pixels = u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or(PanoramaError::CanvasOverflow)?;
    let required_pixels = total_pixels
        .checked_mul(MINIMUM_OVERLAP_PERCENT)
        .and_then(|value| value.checked_add(99))
        .ok_or(PanoramaError::CanvasOverflow)?
        / 100;
    if actual_pixels < required_pixels {
        return Err(PanoramaError::InsufficientOverlap {
            actual_pixels,
            required_pixels,
        });
    }
    Ok(())
}

fn panorama_canvas(
    width: u32,
    height: u32,
    translation: MotionVector,
) -> Result<(Extent, (i32, i32)), PanoramaError> {
    if width == 0 || height == 0 {
        return Err(PanoramaError::InvalidExtent);
    }
    let current_x = -i64::from(translation.dx);
    let current_y = -i64::from(translation.dy);
    let origin_x = 0_i64.min(current_x);
    let origin_y = 0_i64.min(current_y);
    let right = i64::from(width).max(i64::from(width) + current_x);
    let bottom = i64::from(height).max(i64::from(height) + current_y);
    let canvas_width =
        u32::try_from(right - origin_x).map_err(|_| PanoramaError::CanvasOverflow)?;
    let canvas_height =
        u32::try_from(bottom - origin_y).map_err(|_| PanoramaError::CanvasOverflow)?;
    let origin = (
        i32::try_from(origin_x).map_err(|_| PanoramaError::CanvasOverflow)?,
        i32::try_from(origin_y).map_err(|_| PanoramaError::CanvasOverflow)?,
    );
    Ok((Extent::new_2d(canvas_width, canvas_height), origin))
}

fn panorama_grid_canvas(
    width: u32,
    height: u32,
    origins: [(i32, i32); 4],
) -> Result<(Extent, (i32, i32)), PanoramaError> {
    if width == 0 || height == 0 {
        return Err(PanoramaError::InvalidExtent);
    }
    let mut left = i64::MAX;
    let mut top = i64::MAX;
    let mut right = i64::MIN;
    let mut bottom = i64::MIN;
    for (x, y) in origins {
        let x = i64::from(x);
        let y = i64::from(y);
        left = left.min(x);
        top = top.min(y);
        right = right.max(x + i64::from(width));
        bottom = bottom.max(y + i64::from(height));
    }
    let canvas_width = u32::try_from(right - left).map_err(|_| PanoramaError::CanvasOverflow)?;
    let canvas_height = u32::try_from(bottom - top).map_err(|_| PanoramaError::CanvasOverflow)?;
    let origin = (
        i32::try_from(left).map_err(|_| PanoramaError::CanvasOverflow)?,
        i32::try_from(top).map_err(|_| PanoramaError::CanvasOverflow)?,
    );
    Ok((Extent::new_2d(canvas_width, canvas_height), origin))
}

fn image_byte_count(width: u32, height: u32) -> Result<usize, PanoramaError> {
    (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or(PanoramaError::CanvasOverflow)
}

fn in_bounds(x: i64, y: i64, width: u32, height: u32) -> bool {
    x >= 0 && y >= 0 && x < i64::from(width) && y < i64::from(height)
}

fn copy_pixel(source: &[u8], width: u32, x: i64, y: i64, output: &mut [u8]) {
    let source_offset = (y as usize * width as usize + x as usize) * 4;
    output[..4].copy_from_slice(&source[source_offset..source_offset + 4]);
}

fn edge_weight(x: u32, y: u32, width: u32, height: u32, feather_width: u32) -> f32 {
    let distance = (x + 1).min(y + 1).min(width - x).min(height - y);
    (distance as f32 / feather_width as f32).clamp(0.0, 1.0)
}

fn add_batched_coarse_controls(
    graph: &mut RenderGraph,
    thumbnails: &[TextureId],
    source_count: u32,
    pair_count: u32,
    [width, height, score_width, score_height]: [u32; 4],
) -> Result<Option<(TextureId, BufferId)>, PanoramaError> {
    if !(1..=MAX_BATCHED_COARSE_PAIRS).contains(&pair_count) {
        return Ok(None);
    }
    let image_planes = |width: u32, height: u32, count: u32| {
        u64::from(width)
            .checked_mul(u64::from(height))?
            .checked_mul(u64::from(count))?
            .checked_mul(4)
            .filter(|bytes| *bytes <= MAX_BATCHED_COARSE_BUFFER_BYTES)
    };
    let Some((luma_bytes, score_bytes)) = image_planes(width, height, source_count)
        .zip(image_planes(score_width, score_height, pair_count))
    else {
        return Ok(None);
    };
    graph.register_wgsl(
        ShaderId::new(BATCHED_LUMA_SHADER),
        include_str!("shaders/panorama_batched_luma_wgsl.wgsl"),
    )?;
    graph.register_wgsl(
        ShaderId::new(BATCHED_COARSE_NCC_SHADER),
        include_str!("shaders/panorama_batched_coarse_ncc_wgsl.wgsl"),
    )?;
    graph.register_wgsl(
        ShaderId::new(BATCHED_COARSE_REDUCE_SHADER),
        include_str!("shaders/panorama_batched_coarse_reduce_wgsl.wgsl"),
    )?;
    let luma = graph.create_buffer(BufferDesc::storage(luma_bytes))?;
    let scores = graph.create_buffer(BufferDesc::storage(score_bytes))?;
    let pairs = graph.create_buffer(BufferDesc::new(
        u64::from(pair_count) * 8,
        BufferUsage::STORAGE | BufferUsage::COPY_DST,
    ))?;
    let order = (0..source_count).flat_map(|left| {
        (left + 1..source_count)
            .flat_map(move |right| [left, right].into_iter().flat_map(u32::to_le_bytes))
    });
    graph.add_buffer_upload(pairs, order.collect())?;

    for (index, thumbnail) in thumbnails.iter().copied().enumerate() {
        graph.add_mixed_compute_pass(MixedComputePass {
            label: format!("panorama cache rounded thumbnail {index} luminance"),
            shader: ShaderId::new(BATCHED_LUMA_SHADER),
            reads: vec![thumbnail],
            writes: vec![],
            buffer_bindings: vec![BufferBinding::storage(1, luma, Access::ReadWrite)],
            buffer_reads: vec![luma],
            buffer_writes: vec![luma],
            workgroups: [width.div_ceil(8), height.div_ceil(8), 1],
            parameters: dimensions(width, height, index as u32, 0),
        })?;
    }
    graph.add_mixed_compute_pass(MixedComputePass {
        label: "panorama score all coarse translation candidates".into(),
        shader: ShaderId::new(BATCHED_COARSE_NCC_SHADER),
        reads: vec![],
        writes: vec![],
        buffer_bindings: vec![
            BufferBinding::storage(0, luma, Access::Read),
            BufferBinding::storage(1, pairs, Access::Read),
            BufferBinding::storage(2, scores, Access::Write),
        ],
        buffer_reads: vec![luma, pairs],
        buffer_writes: vec![scores],
        workgroups: [
            score_width.div_ceil(8),
            score_height.div_ceil(8),
            pair_count,
        ],
        parameters: [width, height, score_width, score_height, pair_count, 0]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect(),
    })?;
    let controls = graph.create_texture(TextureDesc::rgba32_float_2d(
        pair_count,
        1,
        TextureUsage::SAMPLED | TextureUsage::STORAGE,
    ))?;
    graph.add_mixed_compute_pass(MixedComputePass {
        label: "panorama select each strongest coarse translation".into(),
        shader: ShaderId::new(BATCHED_COARSE_REDUCE_SHADER),
        reads: vec![],
        writes: vec![controls],
        buffer_bindings: vec![BufferBinding::storage(1, scores, Access::Read)],
        buffer_reads: vec![scores],
        buffer_writes: vec![],
        workgroups: [pair_count, 1, 1],
        parameters: dimensions(
            score_width,
            score_height,
            PEAK_NEIGHBORHOOD_RADIUS,
            pair_count,
        ),
    })?;
    Ok(Some((controls, pairs)))
}

fn dimensions(width: u32, height: u32, other_width: u32, other_height: u32) -> Vec<u8> {
    [width, height, other_width, other_height]
        .into_iter()
        .flat_map(u32::to_ne_bytes)
        .collect()
}

fn workgroups(width: u32, height: u32) -> [u32; 3] {
    [width.div_ceil(16), height.div_ceil(16), 1]
}
