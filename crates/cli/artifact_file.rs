//! Staged publication of generated CLI files and directories.

use std::{
    ffi::OsStr,
    fs::{self, OpenOptions},
    io,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

static TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Preflights a destination entry, including symlinks whose target is missing.
pub(crate) fn validate_artifact_destination(destination: &Path) -> io::Result<()> {
    match fs::symlink_metadata(destination) {
        Ok(_) => Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            format!("destination {} already exists", destination.display()),
        )),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error),
    }
}

/// Uses a private sibling stage to publish a generated file without replacing a destination.
pub(crate) fn write_atomic_artifact<E: From<io::Error>>(
    destination: &Path,
    write_staging: impl FnOnce(&Path) -> Result<(), E>,
) -> Result<(), E> {
    let (staging, file) = create_staging_file(destination)?;
    drop(file);
    write_staging(&staging.path)?;
    OpenOptions::new()
        .write(true)
        .open(&staging.path)?
        .sync_all()?;
    staging.publish(destination)?;
    Ok(())
}

/// Owns a synchronized private file that can only be published at its intended destination.
#[cfg(any(feature = "native-png", test))]
#[allow(dead_code, reason = "Used by the native PNG entry point")]
pub(crate) struct PreparedArtifact<'a> {
    staging: StagingFile,
    destination: &'a Path,
}

#[cfg(any(feature = "native-png", test))]
impl PreparedArtifact<'_> {
    /// Publishes the artifact without replacing a destination created in the meantime.
    #[allow(dead_code, reason = "Used by the native PNG entry point")]
    pub(crate) fn publish(self) -> io::Result<()> {
        self.staging.publish(self.destination)
    }
}

/// Writes and synchronizes an unpublished sibling file through its reserved descriptor.
#[cfg(any(feature = "native-png", test))]
#[allow(dead_code, reason = "Used by the native PNG entry point")]
pub(crate) fn stage_artifact_bytes<'a>(
    destination: &'a Path,
    bytes: &[u8],
) -> io::Result<PreparedArtifact<'a>> {
    use std::io::Write;

    let (staging, mut file) = create_staging_file(destination)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(PreparedArtifact {
        staging,
        destination,
    })
}

/// Writes a private sibling stage and publishes the complete directory without replacement.
#[allow(
    dead_code,
    reason = "The native still worker publishes a completed directory in one call"
)]
pub(crate) fn write_atomic_directory<E: From<io::Error>>(
    destination: &Path,
    write_staging: impl FnOnce(&Path) -> Result<(), E>,
) -> Result<(), E> {
    let name = destination.file_name().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "sequence output path has no directory name",
        )
    })?;
    validate_artifact_destination(destination)?;
    let parent = destination
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    let mut staging = StagingDirectory {
        path: create_temporary_directory(parent, name)?,
        published: false,
    };
    write_staging(&staging.path)?;
    rename_directory_exclusive(&staging.path, destination)?;
    staging.published = true;
    Ok(())
}

struct StagingDirectory {
    path: PathBuf,
    published: bool,
}

impl Drop for StagingDirectory {
    fn drop(&mut self) {
        if !self.published {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}

/// Reserves a hidden sibling directory for a sequence writer.
pub(crate) fn create_temporary_directory(parent: &Path, name: &OsStr) -> io::Result<PathBuf> {
    create_temporary_directory_with(parent, name, &fs::DirBuilder::new())
}

/// Reserves a hidden sibling directory with the caller's creation permissions.
pub(crate) fn create_temporary_directory_with(
    parent: &Path,
    name: &OsStr,
    builder: &fs::DirBuilder,
) -> io::Result<PathBuf> {
    for _ in 0..100 {
        let candidate = staging_candidate(parent, name);
        match builder.create(&candidate) {
            Ok(()) => return Ok(candidate),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "could not allocate a unique sequence staging directory",
    ))
}

/// Publishes a staged directory atomically and fails if the destination exists.
#[cfg(any(target_os = "linux", target_vendor = "apple"))]
pub(crate) fn rename_directory_exclusive(source: &Path, destination: &Path) -> io::Result<()> {
    use rustix::fs::{CWD, RenameFlags, renameat_with};

    renameat_with(CWD, source, CWD, destination, RenameFlags::NOREPLACE).map_err(io::Error::from)
}

#[cfg(not(any(target_os = "linux", target_vendor = "apple")))]
pub(crate) fn rename_directory_exclusive(_source: &Path, _destination: &Path) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "this platform does not support exclusive publication of a sequence directory",
    ))
}

struct StagingFile {
    path: PathBuf,
}

impl StagingFile {
    fn publish(self, destination: &Path) -> io::Result<()> {
        fs::hard_link(&self.path, destination)?;
        fs::remove_file(&self.path)
    }
}

impl Drop for StagingFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

fn create_staging_file(destination: &Path) -> io::Result<(StagingFile, fs::File)> {
    let parent = destination
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    let file_name = destination.file_name().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "report destination must include a file name",
        )
    })?;

    for _ in 0..100 {
        let path = staging_candidate(parent, file_name);
        match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(file) => return Ok((StagingFile { path }, file)),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error),
        }
    }

    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "could not allocate a unique report staging file",
    ))
}

fn staging_candidate(parent: &Path, name: &OsStr) -> PathBuf {
    let id = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut temporary_name = std::ffi::OsString::from(".");
    temporary_name.push(name);
    temporary_name.push(format!(".mforge-{}-{id}.tmp", std::process::id()));
    parent.join(temporary_name)
}

#[cfg(all(test, any(target_os = "linux", target_vendor = "apple")))]
mod tests {
    use super::*;

    #[test]
    fn prepared_artifact_stays_private_until_commit_and_cleans_up_on_collision() {
        let sandbox = StagingDirectory {
            path: create_temporary_directory(
                &std::env::temp_dir(),
                OsStr::new("mforge-prepared-artifact-test"),
            )
            .unwrap(),
            published: false,
        };
        let destination = sandbox.path.join("frame.png");

        let abandoned = stage_artifact_bytes(&destination, b"abandoned frame").unwrap();
        assert!(!destination.exists());
        assert_eq!(fs::read_dir(&sandbox.path).unwrap().count(), 1);
        drop(abandoned);
        assert_eq!(fs::read_dir(&sandbox.path).unwrap().count(), 0);

        let staged = stage_artifact_bytes(&destination, b"first frame").unwrap();
        assert!(!destination.exists());
        staged.publish().unwrap();
        assert_eq!(fs::read(&destination).unwrap(), b"first frame");
        assert_eq!(fs::read_dir(&sandbox.path).unwrap().count(), 1);
        fs::remove_file(&destination).unwrap();

        let contested = stage_artifact_bytes(&destination, b"rendered frame").unwrap();
        fs::write(&destination, b"competing publisher").unwrap();
        assert_eq!(
            contested.publish().unwrap_err().kind(),
            io::ErrorKind::AlreadyExists
        );
        assert_eq!(fs::read(&destination).unwrap(), b"competing publisher");
        assert_eq!(fs::read_dir(&sandbox.path).unwrap().count(), 1);
    }

    #[test]
    fn atomic_directory_publish_keeps_a_competing_destination_and_removes_the_stage() {
        let sandbox = StagingDirectory {
            path: create_temporary_directory(
                &std::env::temp_dir(),
                OsStr::new("mforge-atomic-directory-test"),
            )
            .unwrap(),
            published: false,
        };
        let destination = sandbox.path.join("sequence");
        let mut temporary = None;
        let error = write_atomic_directory(&destination, |staging| -> io::Result<()> {
            temporary = Some(staging.to_path_buf());
            fs::write(staging.join("plate-001.png"), b"staged frame")?;
            fs::create_dir(&destination)?;
            fs::write(destination.join("keep.txt"), b"concurrent publisher")?;
            Ok(())
        })
        .unwrap_err();

        assert_eq!(error.kind(), io::ErrorKind::AlreadyExists);
        assert!(!temporary.unwrap().exists());
        assert!(!destination.join("plate-001.png").exists());
        assert_eq!(
            fs::read(destination.join("keep.txt")).unwrap(),
            b"concurrent publisher"
        );
    }
}
