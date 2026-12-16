//! Low-level C ABI declarations for the optional native Metal backend.
//!
//! This crate intentionally exposes opaque handles only. Safe ownership and graph execution
//! belong to `motionforge-metal`.

#[cfg(target_os = "macos")]
mod native {
    use std::ffi::{c_char, c_void};

    pub type Handle = *mut c_void;

    unsafe extern "C" {
        pub fn mf_device_create() -> Handle;
        pub fn mf_handle_release(handle: Handle);
        pub fn mf_handle_retain(handle: Handle);
        pub fn mf_queue_create(device: Handle) -> Handle;
        pub fn mf_command_buffer_create(queue: Handle) -> Handle;
        pub fn mf_command_buffer_commit(command_buffer: Handle);
        pub fn mf_command_buffer_wait(command_buffer: Handle);
        pub fn mf_command_buffer_status(command_buffer: Handle) -> i32;
        pub fn mf_texture_create(
            device: Handle,
            width: u32,
            height: u32,
            depth: u32,
            dimension: u32,
            format: u32,
            usage: u32,
        ) -> Handle;
        pub fn mf_buffer_create(device: Handle, size: usize, data: *const u8) -> Handle;
        pub fn mf_buffer_contents(buffer: Handle) -> *const u8;
        pub fn mf_pipeline_create(
            device: Handle,
            source: *const c_char,
            source_length: usize,
            error: *mut c_char,
            error_length: usize,
        ) -> Handle;
        pub fn mf_blit_upload(
            command_buffer: Handle,
            buffer: Handle,
            texture: Handle,
            width: u32,
            height: u32,
            depth: u32,
            bytes_per_pixel: usize,
        ) -> bool;
        pub fn mf_blit_readback(
            command_buffer: Handle,
            texture: Handle,
            buffer: Handle,
            width: u32,
            height: u32,
            depth: u32,
            bytes_per_pixel: usize,
        ) -> bool;
        pub fn mf_blit_copy(
            command_buffer: Handle,
            source: Handle,
            destination: Handle,
            width: u32,
            height: u32,
            depth: u32,
        ) -> bool;
        pub fn mf_compute_create(command_buffer: Handle, pipeline: Handle) -> Handle;
        pub fn mf_compute_set_texture(encoder: Handle, index: usize, texture: Handle);
        pub fn mf_compute_set_bytes(encoder: Handle, index: usize, data: *const u8, size: usize);
        pub fn mf_compute_dispatch(
            encoder: Handle,
            groups_x: u32,
            groups_y: u32,
            groups_z: u32,
            threads_x: u32,
            threads_y: u32,
            threads_z: u32,
        );
        pub fn mf_compute_end(encoder: Handle);
    }
}

#[cfg(target_os = "macos")]
pub use native::*;
