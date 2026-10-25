//! Internal owned-buffer ABI for the OpenEXR 3 transport.

use std::ffi::{CStr, CString, c_char, c_void};
use std::path::Path;

#[repr(C)]
pub struct ChannelInput {
    pub name: *const c_char,
    pub sample_type: u32,
    pub samples: *const f32,
    pub sample_count: usize,
    pub offsets: *const u32,
    pub offsets_count: usize,
}

#[repr(C)]
pub struct PartInput {
    pub name: *const c_char,
    pub width: u32,
    pub height: u32,
    pub deep: u32,
    pub channels: *const ChannelInput,
    pub channel_count: usize,
    pub block_kind: u32,
    pub tile_width: u32,
    pub tile_height: u32,
    pub owner: *const c_char,
    pub comments: *const c_char,
    pub pixel_aspect: f32,
}

unsafe extern "C" {
    fn mf_exr_write(path: *const c_char, parts: *const PartInput, part_count: usize)
    -> *mut c_char;
    fn mf_exr_read(path: *const c_char, data: *mut *mut u8, length: *mut usize) -> *mut c_char;
    fn mf_exr_free(value: *mut c_void);
}

pub fn write(path: &Path, parts: &[PartInput]) -> Result<(), String> {
    let path = CString::new(path.to_string_lossy().as_bytes()).map_err(|_| "invalid EXR path")?;
    // SAFETY: all pointers remain borrowed and valid for the duration of the synchronous call.
    let error = unsafe { mf_exr_write(path.as_ptr(), parts.as_ptr(), parts.len()) };
    take_error(error)
}

pub fn read(path: &Path) -> Result<Vec<u8>, String> {
    let path = CString::new(path.to_string_lossy().as_bytes()).map_err(|_| "invalid EXR path")?;
    let mut data = std::ptr::null_mut();
    let mut length = 0;
    // SAFETY: the bridge initializes the out-pointers and transfers ownership of the byte buffer.
    let error = unsafe { mf_exr_read(path.as_ptr(), &mut data, &mut length) };
    take_error(error)?;
    if data.is_null() {
        return Err("OpenEXR bridge returned no data".into());
    }
    // SAFETY: the bridge owns the allocation. Copy it before releasing it with the matching C
    // allocator rather than allowing Rust's allocator to free foreign memory.
    let bytes = unsafe { std::slice::from_raw_parts(data, length).to_vec() };
    // SAFETY: the pointer came from the bridge allocator.
    unsafe { mf_exr_free(data.cast()) };
    Ok(bytes)
}

fn take_error(error: *mut c_char) -> Result<(), String> {
    if error.is_null() {
        return Ok(());
    }
    // SAFETY: error strings are allocated by the bridge and remain valid until freed.
    let message = unsafe { CStr::from_ptr(error).to_string_lossy().into_owned() };
    // SAFETY: the pointer came from the bridge allocator.
    unsafe { mf_exr_free(error.cast()) };
    Err(message)
}
