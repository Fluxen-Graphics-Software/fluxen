//! Core data model shared by every MotionForge crate: compositions, layers and
//! the timeline they are evaluated against.

/// A position on the timeline, expressed in seconds from the start of a composition.
#[derive(Debug, Default, Clone, Copy, PartialEq, PartialOrd)]
pub struct Timecode(pub f64);

/// A single element of a composition, evaluated independently for every frame.
#[derive(Debug, Clone)]
pub struct Layer {
    /// Human readable name, unique within a composition.
    pub name: String,
}

/// A scene together with the timeline over which it is rendered.
#[derive(Debug, Default)]
pub struct Composition {
    /// Layers in draw order, back to front.
    pub layers: Vec<Layer>,
    /// Total length of the composition.
    pub duration: Timecode,
}

impl Composition {
    /// Creates an empty composition of zero length.
    pub fn new() -> Self {
        Self::default()
    }
}
