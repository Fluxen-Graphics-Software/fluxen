use crate::{Frame, Result};

/// Produces decoded frames sequentially without retaining the whole source in memory.
pub trait FrameStream {
    /// Returns the next frame, or `None` after the stream has been exhausted.
    fn next_frame(&mut self) -> Result<Option<Frame>>;
}
