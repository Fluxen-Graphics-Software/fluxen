//! Backend-neutral temporal effects and heterogeneous effect-chain composition.
//!
//! Effects build graph operations. They do not own a GPU device and never submit commands.

use motionforge_algorithms::{GaussianBlur, Sobel};
use motionforge_gpu::{GraphError, RenderGraph, TextureId};

/// An object-safe effect that transforms one logical texture into another graph resource.
pub trait EffectNode {
    /// Resets temporal state before a new independent stream is processed.
    fn reset(&mut self);

    /// Adds this effect's operations to a graph.
    fn build(&mut self, graph: &mut RenderGraph, input: TextureId)
    -> Result<TextureId, GraphError>;
}

/// A sequential heterogeneous chain of effect nodes.
#[derive(Default)]
pub struct EffectChain {
    effects: Vec<Box<dyn EffectNode>>,
}

impl EffectChain {
    /// Creates an empty effect chain.
    pub const fn new() -> Self {
        Self {
            effects: Vec::new(),
        }
    }

    /// Appends an effect and returns the updated chain.
    pub fn push<E: EffectNode + 'static>(&mut self, effect: E) -> &mut Self {
        self.effects.push(Box::new(effect));
        self
    }

    /// Returns the number of effects in the chain.
    pub fn len(&self) -> usize {
        self.effects.len()
    }

    /// Returns whether the chain contains no effects.
    pub fn is_empty(&self) -> bool {
        self.effects.is_empty()
    }

    /// Resets every effect's temporal state.
    pub fn reset(&mut self) {
        for effect in &mut self.effects {
            effect.reset();
        }
    }

    /// Builds all effect passes in order and returns the final output resource.
    pub fn build(
        &mut self,
        graph: &mut RenderGraph,
        input: TextureId,
    ) -> Result<TextureId, GraphError> {
        let mut current = input;
        for effect in &mut self.effects {
            current = effect.build(graph, current)?;
        }
        Ok(current)
    }
}

/// A Gaussian blur effect backed by the reusable algorithm implementation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussianBlurEffect {
    /// Blur kernel configuration.
    pub config: GaussianBlur,
}

impl GaussianBlurEffect {
    /// Creates a Gaussian blur effect.
    pub const fn new(config: GaussianBlur) -> Self {
        Self { config }
    }
}

impl EffectNode for GaussianBlurEffect {
    fn reset(&mut self) {}

    fn build(
        &mut self,
        graph: &mut RenderGraph,
        input: TextureId,
    ) -> Result<TextureId, GraphError> {
        self.config.add_to_graph(graph, input)
    }
}

/// A single-pass Sobel edge-gradient effect.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SobelEffect;

impl EffectNode for SobelEffect {
    fn reset(&mut self) {}

    fn build(
        &mut self,
        graph: &mut RenderGraph,
        input: TextureId,
    ) -> Result<TextureId, GraphError> {
        Sobel.add_to_graph(graph, input)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use motionforge_core::{TextureDesc, TextureUsage};

    #[test]
    fn chain_builds_heterogeneous_effect_storage() {
        let mut chain = EffectChain::new();
        chain.push(GaussianBlurEffect::new(GaussianBlur::new(1, 1.0).unwrap()));
        chain.push(SobelEffect);
        assert_eq!(chain.len(), 2);

        let mut graph = RenderGraph::new();
        let input = graph
            .import_texture(TextureDesc::rgba8_2d(
                16,
                16,
                TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ))
            .unwrap();
        let output = chain.build(&mut graph, input).unwrap();
        let plan = graph.finish().unwrap();

        assert_eq!(plan.passes().len(), 3);
        assert_eq!(plan.textures().last().unwrap().id, output);
    }
}
