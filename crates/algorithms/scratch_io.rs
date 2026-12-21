use std::{
    fmt,
    fs::OpenOptions,
    io::{self, Read, Seek, SeekFrom, Write},
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};

/// Counts bytes successfully transferred through an out-of-core algorithm's scratch handles.
#[derive(Clone, Default)]
pub struct ScratchIoByteCounts {
    inner: Arc<ScratchIoByteCountsInner>,
}

impl fmt::Debug for ScratchIoByteCounts {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ScratchIoByteCounts")
            .field("bytes_read", &self.bytes_read())
            .field("bytes_written", &self.bytes_written())
            .field("overflowed", &self.overflowed())
            .finish()
    }
}

impl PartialEq for ScratchIoByteCounts {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }
}

impl Eq for ScratchIoByteCounts {}

#[derive(Default)]
struct ScratchIoByteCountsInner {
    bytes_read: AtomicU64,
    bytes_written: AtomicU64,
    overflowed: AtomicBool,
}

impl ScratchIoByteCounts {
    /// Returns the number of bytes successfully read from instrumented scratch handles.
    pub fn bytes_read(&self) -> u64 {
        self.inner.bytes_read.load(Ordering::Relaxed)
    }

    /// Returns the number of bytes successfully written to instrumented scratch handles.
    pub fn bytes_written(&self) -> u64 {
        self.inner.bytes_written.load(Ordering::Relaxed)
    }

    /// Returns whether either byte total exceeded `u64::MAX` and was saturated.
    ///
    /// Once set, the flag remains set because the reported totals are no longer exact.
    pub fn overflowed(&self) -> bool {
        self.inner.overflowed.load(Ordering::Relaxed)
    }

    /// Records bytes read by a scratch handle not wrapped by the standard counter adapter.
    pub fn record_read(&self, bytes: u64) {
        saturating_add(&self.inner.bytes_read, bytes, &self.inner.overflowed);
    }

    /// Records bytes written by a scratch handle not wrapped by the standard counter adapter.
    pub fn record_written(&self, bytes: u64) {
        saturating_add(&self.inner.bytes_written, bytes, &self.inner.overflowed);
    }
}

fn saturating_add(counter: &AtomicU64, value: u64, overflowed: &AtomicBool) {
    if let Ok(previous) = counter.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
        Some(current.saturating_add(value))
    }) && previous.checked_add(value).is_none()
    {
        overflowed.store(true, Ordering::Relaxed);
    }
}

/// Wraps a scratch stream and counts bytes successfully read and written through it.
///
/// Counters are shared with the supplied [`ScratchIoByteCounts`]; a failed transfer does not
/// increment the corresponding total. Counter overflow saturates and is reported separately.
pub struct CountedScratchIo<T> {
    inner: T,
    counts: ScratchIoByteCounts,
}

impl<T> CountedScratchIo<T> {
    /// Wraps a scratch handle and increments shared counters for successful transfers.
    pub fn new(inner: T, counts: ScratchIoByteCounts) -> Self {
        Self { inner, counts }
    }
}

pub(crate) fn create_counted_scratch_file(
    path: PathBuf,
    length: u64,
    counts: ScratchIoByteCounts,
) -> io::Result<CountedScratchIo<std::fs::File>> {
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(path)?;
    file.set_len(length)?;
    Ok(CountedScratchIo::new(file, counts))
}

impl<T: Read> Read for CountedScratchIo<T> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let bytes = self.inner.read(buffer)?;
        self.counts.record_read(bytes as u64);
        Ok(bytes)
    }
}

impl<T: Write> Write for CountedScratchIo<T> {
    fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
        let bytes = self.inner.write(buffer)?;
        self.counts.record_written(bytes as u64);
        Ok(bytes)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

impl<T: Seek> Seek for CountedScratchIo<T> {
    fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
        self.inner.seek(position)
    }
}

#[cfg(test)]
mod tests {
    use super::{CountedScratchIo, ScratchIoByteCounts};
    use std::io::{Cursor, Read, Seek, SeekFrom, Write};

    #[test]
    fn counts_successfully_read_and_written_scratch_bytes() {
        let counts = ScratchIoByteCounts::default();
        let mut scratch = CountedScratchIo::new(Cursor::new(Vec::new()), counts.clone());
        scratch.write_all(b"scratch-bytes").unwrap();
        scratch.seek(SeekFrom::Start(0)).unwrap();
        let mut readback = [0; 7];
        scratch.read_exact(&mut readback).unwrap();

        assert_eq!(&readback, b"scratch");
        assert_eq!(counts.bytes_read(), 7);
        assert_eq!(counts.bytes_written(), 13);
    }

    #[test]
    fn reports_saturated_scratch_byte_counter_overflow() {
        let counts = ScratchIoByteCounts::default();
        counts.record_written(u64::MAX);
        counts.record_written(1);

        assert_eq!(counts.bytes_written(), u64::MAX);
        assert!(counts.overflowed());
    }
}
