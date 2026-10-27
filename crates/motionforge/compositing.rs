//! Canonical graph-level compositing helpers.

use motionforge_algorithms::Blend;
use motionforge_fx::{BlendEffect, EffectContext, EffectError, EffectNode};
use motionforge_gpu::{GraphNode, RenderGraph, TextureId};

/// A two-input layer-compositing operation for [`crate::graph::RenderGraph`].
///
/// Unary image effects belong in [`crate::Pipeline`]. A blend node remains graph-level because it
/// consumes independent background and foreground resources and may also consume a mask.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlendNode {
    background: TextureId,
    foreground: TextureId,
    mask: Option<TextureId>,
    config: Blend,
}

/// A graph adapter for a standard unary effect.
///
/// This keeps ordinary effects composable in [`RenderGraph`] without requiring callers to create
/// an [`EffectChain`](crate::advanced::EffectChain). Applications that only need sequential image
/// processing should still prefer [`crate::Pipeline`].
pub struct UnaryNode<E> {
    input: TextureId,
    effect: E,
}

impl<E> UnaryNode<E> {
    /// Creates a graph node that applies `effect` to `input`.
    pub const fn new(input: TextureId, effect: E) -> Self {
        Self { input, effect }
    }
}

impl<E: EffectNode> GraphNode for UnaryNode<E> {
    type Output = TextureId;
    type Error = EffectError;

    fn attach(mut self, graph: &mut RenderGraph) -> Result<TextureId, EffectError> {
        let mut context = EffectContext::new(graph);
        self.effect.build(&mut context, self.input)
    }
}

impl BlendNode {
    /// Creates a blend node from two graph textures and a validated blend configuration.
    pub const fn new(background: TextureId, foreground: TextureId, config: Blend) -> Self {
        Self {
            background,
            foreground,
            mask: None,
            config,
        }
    }

    /// Adds an RGBA8 mask that controls the foreground contribution.
    pub const fn with_mask(mut self, mask: TextureId) -> Self {
        self.mask = Some(mask);
        self
    }
}

impl GraphNode for BlendNode {
    type Output = TextureId;
    type Error = EffectError;

    fn attach(self, graph: &mut RenderGraph) -> Result<Self::Output, Self::Error> {
        let mut effect = BlendEffect::new(self.config);
        let mut context = EffectContext::new(graph);
        match self.mask {
            Some(mask) => {
                effect.build_layers_with_mask(&mut context, self.background, self.foreground, mask)
            }
            None => effect.build_layers(&mut context, self.background, self.foreground),
        }
    }
}
