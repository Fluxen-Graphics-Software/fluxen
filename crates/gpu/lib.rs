//! Backend-agnostic GPU abstraction.
//!
//! Algorithms are written once against [`GpuEngine`] and monomorphized for the
//! backend chosen at compile time, so nothing here is dispatched through a vtable.

pub trait Backend: Sized + 'static {
    type Device: Device<Backend = Self>;
    type Queue: Queue<Backend = Self>;

    type Buffer;
    type Texture;
    type CommandBuffer;

    type Encoder: CommandEncoder<Backend = Self>;
}

pub trait Device {
    type Backend: Backend;
}

pub trait Queue {
    type Backend: Backend;

    fn submit(&self, commands: <Self::Backend as Backend>::CommandBuffer);
}

pub trait CommandEncoder {
    type Backend: Backend;

    fn finish(self) -> <Self::Backend as Backend>::CommandBuffer;
}
