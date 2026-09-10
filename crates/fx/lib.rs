//! Effect graph and the effects that can be attached to a MotionForge layer.

use motionforge_core::Timecode;

/// A transformation applied to a layer while a composition is evaluated.
pub trait Effect {
    /// Name shown in the user interface and used in project files.
    fn name(&self) -> &str;

    /// Evaluates the effect parameters for the frame at `at`.
    fn evaluate(&mut self, at: Timecode);
}

/// An ordered chain of effects applied to one layer.
#[derive(Default)]
pub struct EffectChain {
    effects: Vec<Box<dyn Effect>>,
}

impl EffectChain {
    /// Creates a chain with no effects.
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends an effect to the end of the chain.
    pub fn push(&mut self, effect: Box<dyn Effect>) {
        self.effects.push(effect);
    }

    /// Evaluates every effect in the chain for the frame at `at`.
    pub fn evaluate(&mut self, at: Timecode) {
        for effect in &mut self.effects {
            effect.evaluate(at);
        }
    }
}
