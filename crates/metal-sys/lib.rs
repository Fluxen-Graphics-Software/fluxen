//! Low-level C ABI declarations for the optional native Metal backend.
//!
//! This crate intentionally exposes opaque handles only. Safe ownership and graph execution
//! belong to `fluxen-metal`.

#[cfg(target_os = "macos")]
mod native {
    use std::ffi::{c_char, c_void};

    /// Opaque pointer to a Metal Objective-C object held across the C ABI.
    ///
    /// A successful creation call returns a retained handle that the owner must release with
    /// [`mf_handle_release`]. Null indicates that creation failed or no object was returned.
    pub type Handle = *mut c_void;

    unsafe extern "C" {
        /// Returns a retained handle to the system default Metal device, or null if unavailable.
        ///
        /// # Safety
        /// Release each non-null returned handle once when no longer needed.
        pub fn mf_device_create() -> Handle;
        /// Releases one ownership reference to a handle; null is a no-op.
        ///
        /// # Safety
        /// A non-null handle must be a valid live Metal bridge object with an owned reference.
        pub fn mf_handle_release(handle: Handle);
        /// Adds one ownership reference to a handle; null is a no-op.
        ///
        /// # Safety
        /// A non-null handle must be a valid live Metal bridge object. Balance each retain with a release.
        pub fn mf_handle_retain(handle: Handle);
        /// Creates a retained command queue for the device, or returns null.
        ///
        /// # Safety
        /// The device must be a live device handle; release the returned handle when finished.
        pub fn mf_queue_create(device: Handle) -> Handle;
        /// Creates a retained command buffer on the queue, or returns null.
        ///
        /// # Safety
        /// The queue must be a live command queue handle; release the returned handle when finished.
        pub fn mf_command_buffer_create(queue: Handle) -> Handle;
        /// Commits encoded work on a command buffer to its queue.
        ///
        /// # Safety
        /// The handle must be a live, uncommitted command buffer with all encoders ended.
        pub fn mf_command_buffer_commit(command_buffer: Handle);
        /// Blocks until the command buffer has completed.
        ///
        /// # Safety
        /// The handle must be a live command buffer committed according to Metal requirements.
        pub fn mf_command_buffer_wait(command_buffer: Handle);
        /// Returns the command buffer status as the native Metal integer value.
        ///
        /// # Safety
        /// The handle must be a live command buffer.
        pub fn mf_command_buffer_status(command_buffer: Handle) -> i32;
        /// Creates a retained private-storage texture, or returns null for unsupported format or creation failure.
        ///
        /// # Safety
        /// The device must be live; dimensions, format, and usage must satisfy Metal resource limits. Release a non-null result.
        pub fn mf_texture_create(
            device: Handle,
            width: u32,
            height: u32,
            depth: u32,
            dimension: u32,
            format: u32,
            usage: u32,
        ) -> Handle;
        /// Creates a retained shared-storage buffer, optionally copying `size` bytes from `data`.
        ///
        /// # Safety
        /// The device must be live. If `data` is non-null it must point to `size` readable bytes. Release a non-null result.
        pub fn mf_buffer_create(device: Handle, size: usize, data: *const u8) -> Handle;
        /// Returns the shared buffer contents, borrowed from the buffer.
        ///
        /// # Safety
        /// The handle must be a live shared buffer. Keep it alive and synchronize GPU access before reading the returned bytes.
        pub fn mf_buffer_contents(buffer: Handle) -> *const u8;
        /// Compiles UTF-8 Metal source into a retained compute pipeline, returning null on failure.
        ///
        /// # Safety
        /// The device must be live. `source` must point to `source_length` readable bytes; a non-null `error` must provide `error_length` writable bytes. Release a non-null result.
        pub fn mf_pipeline_create(
            device: Handle,
            source: *const c_char,
            source_length: usize,
            error: *mut c_char,
            error_length: usize,
        ) -> Handle;
        /// Encodes a tightly packed buffer-to-texture copy into the command buffer.
        ///
        /// Returns `true` unconditionally; this does not verify encoder creation or GPU success.
        /// The copy is submitted when the command buffer is committed. Wait for completion
        /// and inspect its status to detect asynchronous execution failures.
        ///
        /// # Safety
        /// Handles must be live and of the declared types; texture extent and buffer capacity must cover the requested dimensions and pixel size.
        pub fn mf_blit_upload(
            command_buffer: Handle,
            buffer: Handle,
            texture: Handle,
            width: u32,
            height: u32,
            depth: u32,
            bytes_per_pixel: usize,
        ) -> bool;
        /// Encodes a texture-to-buffer copy into the command buffer.
        ///
        /// Returns `true` unconditionally; this does not verify encoder creation or GPU success.
        /// The copy is submitted when the command buffer is committed. Wait for completion
        /// and inspect its status to detect asynchronous execution failures.
        ///
        /// # Safety
        /// Handles must be live and of the declared types; texture extent and buffer capacity must cover the requested dimensions and pixel size. Wait for GPU completion before reading.
        pub fn mf_blit_readback(
            command_buffer: Handle,
            texture: Handle,
            buffer: Handle,
            width: u32,
            height: u32,
            depth: u32,
            bytes_per_pixel: usize,
        ) -> bool;
        /// Encodes a texture-to-texture copy into the command buffer.
        ///
        /// Returns `true` unconditionally; this does not verify encoder creation or GPU success.
        /// The copy is submitted when the command buffer is committed. Wait for completion
        /// and inspect its status to detect asynchronous execution failures.
        ///
        /// # Safety
        /// Handles must be live and of the declared types; the textures must support the requested extent and compatible copies.
        pub fn mf_blit_copy(
            command_buffer: Handle,
            source: Handle,
            destination: Handle,
            width: u32,
            height: u32,
            depth: u32,
        ) -> bool;
        /// Creates a retained concurrent compute encoder and binds the pipeline.
        ///
        /// # Safety
        /// The command buffer and pipeline must be live and compatible. End the encoder and release its handle when finished.
        pub fn mf_compute_create(command_buffer: Handle, pipeline: Handle) -> Handle;
        /// Binds a texture to a compute encoder at the specified argument index.
        ///
        /// # Safety
        /// The encoder and texture handles must be live and compatible with the selected pipeline.
        pub fn mf_compute_set_texture(encoder: Handle, index: usize, texture: Handle);
        /// Copies inline argument bytes into a compute encoder binding.
        ///
        /// # Safety
        /// The encoder must be live and `data` must point to `size` readable bytes compatible with the pipeline argument.
        pub fn mf_compute_set_bytes(encoder: Handle, index: usize, data: *const u8, size: usize);
        /// Encodes a threadgroup dispatch on the compute encoder.
        ///
        /// # Safety
        /// The encoder must be live and its pipeline and resources bound; group and thread dimensions must satisfy Metal limits.
        pub fn mf_compute_dispatch(
            encoder: Handle,
            groups_x: u32,
            groups_y: u32,
            groups_z: u32,
            threads_x: u32,
            threads_y: u32,
            threads_z: u32,
        );
        /// Ends encoding on a compute command encoder.
        ///
        /// # Safety
        /// The encoder must be live and still encoding; do not encode further work through it afterwards.
        pub fn mf_compute_end(encoder: Handle);
    }
}

#[cfg(target_os = "macos")]
pub use native::*;
