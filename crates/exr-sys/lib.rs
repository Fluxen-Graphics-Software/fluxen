//! Internal owned-buffer ABI for the OpenEXR 3 transport.

use std::ffi::{CStr, CString, c_char, c_void};
use std::path::Path;

/// Borrowed channel data passed to the synchronous native OpenEXR writer.
///
/// Pointer validity and buffer lengths are not checked by the Rust wrapper. Referenced arrays
/// must be aligned, initialized, and valid for the stated lengths within their allocations;
/// all referenced memory must remain valid and unchanged until [`write()`] returns. Application
/// code should use the validated `fluxen::io` document API instead of constructing this ABI.
#[repr(C)]
pub struct ChannelInput {
    /// Pointer to a non-null, NUL-terminated channel name.
    pub name: *const c_char,
    /// Output precision: `1` selects half precision; other values select float precision.
    pub sample_type: u32,
    /// Pointer to `sample_count` contiguous `f32` samples; flat samples are row-major.
    pub samples: *const f32,
    /// Number of `f32` samples available through `samples`.
    pub sample_count: usize,
    /// For deep parts, pointer to row-major per-pixel sample offsets and a final sentinel.
    /// Ignored for flat parts.
    pub offsets: *const u32,
    /// Number of offsets; deep parts require `width * height + 1` entries.
    pub offsets_count: usize,
}

/// Borrowed metadata and channel array for one part of a multipart OpenEXR file.
///
/// The caller retains ownership of all pointers. The channel array must be aligned, initialized,
/// and valid for `channel_count` elements within its allocation; it and all nested input memory
/// must remain valid and unchanged until [`write()`] returns. The raw bridge is an implementation
/// interface; prefer `fluxen::io` for validated image and document inputs.
#[repr(C)]
pub struct PartInput {
    /// Non-null pointer to a NUL-terminated part name; an empty string omits the name.
    pub name: *const c_char,
    /// Width in pixels; must be nonzero.
    pub width: u32,
    /// Height in pixels; must be nonzero.
    pub height: u32,
    /// Zero selects flat samples; a nonzero value selects deep samples.
    pub deep: u32,
    /// Pointer to an array of `channel_count` channel descriptors.
    pub channels: *const ChannelInput,
    /// Number of channel descriptors; must be nonzero.
    pub channel_count: usize,
    /// Zero selects scanlines; a nonzero value selects tiled storage.
    pub block_kind: u32,
    /// Tile width in pixels; must be nonzero for tiled parts and is ignored for scanlines.
    pub tile_width: u32,
    /// Tile height in pixels; must be nonzero for tiled parts and is ignored for scanlines.
    pub tile_height: u32,
    /// Optional NUL-terminated owner attribute; null omits the attribute.
    pub owner: *const c_char,
    /// Optional NUL-terminated comments attribute; null omits the attribute.
    pub comments: *const c_char,
    /// Pixel aspect ratio written into the OpenEXR header.
    pub pixel_aspect: f32,
}

unsafe extern "C" {
    fn mf_exr_write(path: *const c_char, parts: *const PartInput, part_count: usize)
    -> *mut c_char;
    fn mf_exr_read(path: *const c_char, data: *mut *mut u8, length: *mut usize) -> *mut c_char;
    fn mf_exr_free(value: *mut c_void);
}

/// Writes borrowed part data synchronously to an OpenEXR file.
///
/// The path is converted using [`Path::to_string_lossy`]; non-UTF-8 components may therefore
/// refer to a different destination. Returns an error string for a path containing a NUL byte or
/// a failure reported by OpenEXR. The bridge may create or replace the destination before
/// returning an error.
///
/// # Pointer validity
///
/// This function does not validate the raw pointers in `parts`. Channel arrays, sample arrays,
/// required NUL-terminated strings, and non-null optional strings must have valid provenance
/// and refer to initialized, readable memory in live allocations for the entire call. Offset
/// arrays have the same requirements for deep parts; flat parts ignore them and may use null.
/// Array pointers used by the bridge must be aligned for
/// their element types, and their advertised lengths must fit within their allocations without
/// overflowing size arithmetic.
/// The input memory must not be mutated while the native writer reads it. For flat channels, the
/// sample buffer must contain at least `width * height` values. For deep channels, offsets must be
/// monotonic and within the sample buffer, and every channel in a part must have the same
/// per-pixel sample counts: the native writer uses the final channel's counts for every channel.
/// Numeric lengths alone cannot establish pointer validity. Invalid pointers or insufficient
/// buffers can cause undefined behavior even though this function currently has a safe Rust
/// signature. Prefer the higher-level `fluxen::io` document API, which validates and owns inputs.
pub fn write(path: &Path, parts: &[PartInput]) -> Result<(), String> {
    let path = CString::new(path.to_string_lossy().as_bytes()).map_err(|_| "invalid EXR path")?;
    // SAFETY: all pointers remain borrowed and valid for the duration of the synchronous call.
    let error = unsafe { mf_exr_write(path.as_ptr(), parts.as_ptr(), parts.len()) };
    take_error(error)
}

/// Reads an OpenEXR file into the bridge's internal `MFEXR` versioned byte representation.
///
/// The returned bytes are an owned Rust copy; native bridge storage is released before return.
/// This representation is an internal transport rather than the original EXR file bytes.
/// The path is converted using [`Path::to_string_lossy`], so non-UTF-8 components may refer to a
/// different source. Returns an error string if the path contains a NUL byte or the native reader
/// fails.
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
