//! Public MotionForge API.
//!
//! This is the only crate application code should depend on. The workspace crates that power
//! this facade are implementation details and may be reorganized without changing the public
//! import path.

pub use motionforge_algorithms::{
    BlurError, GAUSSIAN_HORIZONTAL_WGSL, GAUSSIAN_VERTICAL_WGSL, GaussianBlur, SOBEL_WGSL, Sobel,
    SobelError, blur_rgba8, sobel_rgba8,
};
pub use motionforge_core::*;
pub use motionforge_fx::{EffectChain, EffectNode, GaussianBlurEffect, SobelEffect};
pub use motionforge_gpu::{
    Access, Backend, ComputePass, Executor, GraphError, Pass, PassId, RenderGraph, RenderPlan,
    ShaderId, SubmissionStatus, TextureId, TextureResource,
};
pub use motionforge_io::{
    CachePaths, CacheReader, CachingFrameStream, Error, Frame, FrameDecoder, FrameRate,
    FrameSequence, FrameSink, FrameStream, FrameWriter, Input, Output,
    PixelFormat as IoPixelFormat, Result, SequenceFormat, VideoCodec,
};
pub use motionforge_wgpu::{
    EntryPointId, GaussianBlurRunner, GpuBlurError, GraphicsContext, GraphicsContextError,
    Pipeline, PipelineKey, PipelineLayoutId, PipelineRegistry, ReadbackTicket, ShaderConstant,
    ShaderConstants, ShaderId as WgpuShaderId, ShaderLibrary, WgpuBackend, WgpuBackendError,
    WgpuSubmission,
};

/// Advanced graph types that remain available without exposing implementation crate names.
pub mod graph {
    pub use motionforge_gpu::{
        Access, Backend, ComputePass, Executor, GraphError, Pass, PassId, RenderGraph, RenderPlan,
        ShaderId, SubmissionStatus, TextureId, TextureResource,
    };
}

/// The stock wgpu execution backend exposed through the public facade.
pub mod wgpu {
    pub use motionforge_wgpu::{
        EntryPointId, GaussianBlurRunner, GpuBlurError, GraphicsContext, GraphicsContextError,
        Pipeline, PipelineKey, PipelineLayoutId, PipelineRegistry, ReadbackTicket, ShaderConstant,
        ShaderConstants, ShaderId, ShaderLibrary, WgpuBackend, WgpuBackendError, WgpuSubmission,
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn facade_exposes_the_library_vertical_slice() {
        let config = GaussianBlur::new(2, 1.0).unwrap();
        let mut effects = EffectChain::new();
        effects.push(GaussianBlurEffect::new(config));
        effects.push(SobelEffect);
        assert_eq!(effects.len(), 2);
        assert_eq!(
            TextureDesc::rgba8_2d(16, 8, TextureUsage::SAMPLED)
                .extent
                .width,
            16
        );
    }
}
