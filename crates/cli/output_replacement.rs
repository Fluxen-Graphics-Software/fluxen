//! Opt-in replacement of a finalized CLI media artifact.

use std::{
    cell::Cell,
    collections::{HashMap, HashSet},
    ffi::OsStr,
    fs, io,
    path::{Path, PathBuf},
    rc::Rc,
};

use crate::artifact_file::create_temporary_directory_with;
use crate::filtergraph::SceneDependency;
use crate::numbered_sequence_pattern;
use crate::run_output::normalize_path;

/// Owns a private sibling directory until an existing destination is exchanged or preserved.
pub(crate) struct FileReplacement {
    destination: PathBuf,
    original: Option<OriginalFile>,
    stage: Rc<ReplacementStage>,
    staged_file: PathBuf,
    preserve_stage: bool,
}

enum OriginalFile {
    Descriptor(fs::File),
    Snapshot(PathBuf),
}

impl OriginalFile {
    fn metadata(&self) -> io::Result<fs::Metadata> {
        match self {
            Self::Descriptor(file) => file.metadata(),
            Self::Snapshot(path) => fs::symlink_metadata(path),
        }
    }
}

struct ReplacementStage {
    directory: PathBuf,
    retain: Cell<bool>,
}

impl ReplacementStage {
    fn reserve(parent: &Path, name: &OsStr) -> io::Result<Rc<Self>> {
        #[cfg(unix)]
        let builder = {
            use std::os::unix::fs::DirBuilderExt;
            let mut builder = fs::DirBuilder::new();
            builder.mode(0o700);
            builder
        };
        #[cfg(not(unix))]
        let builder = fs::DirBuilder::new();
        let directory = create_temporary_directory_with(parent, name, &builder)?;
        Ok(Rc::new(Self {
            directory,
            retain: Cell::new(false),
        }))
    }
}

impl Drop for ReplacementStage {
    fn drop(&mut self) {
        if !self.retain.get() {
            let _ = fs::remove_dir_all(&self.directory);
        }
    }
}

impl FileReplacement {
    /// Captures a regular destination and optionally stages missing files for a group.
    pub(crate) fn prepare(destination: &Path, stage_missing: bool) -> io::Result<Option<Self>> {
        let expected = match fs::symlink_metadata(destination) {
            Ok(metadata) if metadata.is_file() => Some(metadata),
            Ok(_) => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "overwrite requires an existing regular file",
                ));
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                if !stage_missing {
                    return Ok(None);
                }
                None
            }
            Err(error) => return Err(error),
        };
        let destination = if expected.is_none() {
            normalize_path(destination).map_err(io::Error::other)?
        } else {
            let name = output_name(destination)?;
            output_parent(destination).canonicalize()?.join(name)
        };
        let name = output_name(&destination)?;
        let parent = existing_output_ancestor(output_parent(&destination))?;
        let original = expected
            .map(|expected| {
                let original = open_original(&destination)?;
                if same_file(&original.metadata()?, &expected) {
                    Ok(OriginalFile::Descriptor(original))
                } else {
                    Err(io::Error::other(
                        "overwrite destination changed during preflight",
                    ))
                }
            })
            .transpose()?;
        let stage = ReplacementStage::reserve(&parent, name)?;
        let staged_file = stage.directory.join(name);
        Ok(Some(Self {
            destination,
            original,
            stage,
            staged_file,
            preserve_stage: false,
        }))
    }

    /// Refuses replacement of the actual file descriptor identity read by the scene parser.
    pub(crate) fn protect_scene(&self, scene: &SceneDependency) -> io::Result<()> {
        if self
            .original
            .as_ref()
            .map(OriginalFile::metadata)
            .transpose()?
            .is_some_and(|metadata| scene.matches(&metadata))
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "overwrite destination aliases input scene {}",
                    scene.path().display()
                ),
            ));
        }
        Ok(())
    }

    /// Reports whether the output had an existing entry when staged.
    pub(crate) fn replaces_existing(&self) -> bool {
        self.original.is_some()
    }

    /// The render destination, inside the private staging directory.
    pub(crate) fn staged_file(&self) -> &Path {
        &self.staged_file
    }

    /// Returns the original entry for preflight alias validation, if present.
    pub(crate) fn original_identity(&self) -> io::Result<Option<FileIdentity>> {
        self.original
            .as_ref()
            .map(OriginalFile::metadata)
            .transpose()
            .map(|metadata| metadata.as_ref().and_then(FileIdentity::from_metadata))
    }

    /// Returns the final path for diagnostics and overlap checks.
    pub(crate) fn destination(&self) -> &Path {
        &self.destination
    }

    fn publish(
        &mut self,
        directories: &mut Vec<(PathBuf, fs::Metadata)>,
    ) -> io::Result<OriginalFile> {
        let rendered_file = open_staged_file(&self.staged_file)?;
        let rendered = rendered_file.metadata()?;
        if !rendered.is_file() {
            return Err(io::Error::other("overwrite stage is not a regular file"));
        }
        let Some(original) = &self.original else {
            create_output_parents(&self.destination, directories)?;
            fs::hard_link(&self.staged_file, &self.destination)?;
            return Ok(OriginalFile::Snapshot(self.staged_file.clone()));
        };
        let rendered_identity = match original {
            OriginalFile::Descriptor(_) => OriginalFile::Descriptor(rendered_file.try_clone()?),
            OriginalFile::Snapshot(_) => {
                let name = output_name(&self.staged_file)?;
                let pin = self.stage.directory.join("published").join(name);
                fs::hard_link(&self.staged_file, &pin)?;
                OriginalFile::Snapshot(pin)
            }
        };
        let original = original.metadata()?;
        if !has_identity(&self.destination, &original) {
            return Err(io::Error::other(
                "overwrite destination changed before publication",
            ));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = original.permissions().mode() & rendered.permissions().mode() & 0o777;
            rendered_file.set_permissions(fs::Permissions::from_mode(mode))?;
        }
        exchange(&self.staged_file, &self.destination)?;
        if has_identity(&self.staged_file, &original) {
            return Ok(rendered_identity);
        }

        if self.restore_exchange(&rendered).is_ok() {
            return Err(io::Error::other(
                "overwrite destination changed during publication",
            ));
        }
        self.preserve_stage = true;
        Err(io::Error::other(format!(
            "overwrite destination changed during publication; recovery entry retained at {}",
            self.staged_file.display()
        )))
    }

    fn restore_exchange(&self, rendered: &fs::Metadata) -> io::Result<()> {
        if !has_identity(&self.destination, rendered) {
            return Err(io::Error::other("published path changed ownership"));
        }
        exchange(&self.staged_file, &self.destination)?;
        if !has_identity(&self.staged_file, rendered) {
            return Err(io::Error::other("restored path changed during rollback"));
        }
        Ok(())
    }

    fn rollback(&mut self, rendered: &OriginalFile) -> io::Result<()> {
        self.preserve_stage = true;
        let rendered = rendered.metadata()?;
        if self.original.is_some() {
            self.restore_exchange(&rendered)?;
        } else {
            match self.destination.symlink_metadata() {
                Ok(actual) if same_file(&actual, &rendered) => fs::remove_file(&self.destination)?,
                Ok(_) => return Err(io::Error::other("published path changed ownership")),
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => return Err(error),
            }
        }
        self.preserve_stage = false;
        Ok(())
    }
}

/// Publishes finalized files, restoring earlier entries if a later publication fails.
pub(crate) fn publish_all(mut replacements: Vec<FileReplacement>) -> io::Result<()> {
    let mut published = Vec::with_capacity(replacements.len());
    let mut directories = Vec::new();
    let result = replacements.iter_mut().try_for_each(|replacement| {
        published.push(replacement.publish(&mut directories)?);
        Ok::<(), io::Error>(())
    });
    if let Err(error) = result {
        let mut recovery = Vec::new();
        for (replacement, rendered) in replacements.iter_mut().zip(published).rev() {
            if let Err(rollback) = replacement.rollback(&rendered) {
                recovery.push(format!(
                    "{} ({rollback}), stage {}",
                    replacement.destination.display(),
                    replacement.staged_file.display()
                ));
            }
        }
        for (path, identity) in directories.into_iter().rev() {
            if has_identity(&path, &identity) {
                match fs::remove_dir(&path) {
                    Ok(()) => {}
                    Err(error)
                        if matches!(
                            error.kind(),
                            io::ErrorKind::NotFound | io::ErrorKind::DirectoryNotEmpty
                        ) => {}
                    Err(error) => recovery.push(format!("{} ({error})", path.display())),
                }
            }
        }
        if recovery.is_empty() {
            return Err(error);
        }
        return Err(io::Error::other(format!(
            "publication failed ({error}); rollback failed for {}",
            recovery.join(", ")
        )));
    }
    Ok(())
}

fn output_name(path: &Path) -> io::Result<&std::ffi::OsStr> {
    path.file_name()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "output path has no file name"))
}

fn output_parent(path: &Path) -> &Path {
    path.parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

fn existing_output_ancestor(parent: &Path) -> io::Result<PathBuf> {
    for path in parent.ancestors() {
        match path.symlink_metadata() {
            Ok(metadata) if metadata.is_dir() => return Ok(path.to_path_buf()),
            Ok(_) => {
                return Err(io::Error::new(
                    io::ErrorKind::NotADirectory,
                    format!("output parent {} is not a directory", path.display()),
                ));
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::NotFound,
        "output has no existing parent directory",
    ))
}

fn create_output_parents(
    destination: &Path,
    created: &mut Vec<(PathBuf, fs::Metadata)>,
) -> io::Result<()> {
    let parent = output_parent(destination);
    let ancestor = existing_output_ancestor(parent)?;
    let missing = parent
        .ancestors()
        .take_while(|directory| *directory != ancestor)
        .collect::<Vec<_>>();
    for path in missing.into_iter().rev() {
        fs::create_dir(path)?;
        created.push((path.to_path_buf(), path.symlink_metadata()?));
    }
    Ok(())
}

impl Drop for FileReplacement {
    fn drop(&mut self) {
        if self.preserve_stage {
            self.stage.retain.set(true);
        }
    }
}

/// Files staged through one public output mapping.
pub(crate) enum OutputReplacement {
    File(FileReplacement),
    Sequence(SequenceReplacement),
}

impl OutputReplacement {
    /// Lists the candidate files that existed when the mapping was staged.
    pub(crate) fn existing_files(&self) -> impl Iterator<Item = &FileReplacement> {
        let (file, sequence) = match self {
            Self::File(file) => (Some(file), None),
            Self::Sequence(sequence) => (None, Some(sequence.existing.values())),
        };
        file.into_iter()
            .filter(|file| file.replaces_existing())
            .chain(sequence.into_iter().flatten())
    }
}

/// Owns the numbered mapping's private render directory and its pre-render file snapshots.
pub(crate) struct SequenceReplacement {
    destination: PathBuf,
    stage: Rc<ReplacementStage>,
    staged_pattern: PathBuf,
    first_frame: u32,
    existing: HashMap<String, FileReplacement>,
}

impl SequenceReplacement {
    /// Preserves existing numbered destination identities before the encoder can start.
    pub(crate) fn prepare(
        pattern: &Path,
        first_frame: u32,
        expected_frames: Option<u64>,
    ) -> io::Result<Self> {
        if !cfg!(any(target_os = "linux", target_vendor = "apple")) {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "numbered overwrite requires atomic file exchange",
            ));
        }
        let parsed = checked_sequence_pattern(pattern)?;
        let destination = normalize_path(parsed.directory).map_err(io::Error::other)?;
        let name = output_name(pattern)?;
        let stage = ReplacementStage::reserve(
            &existing_output_ancestor(&destination)?,
            OsStr::new("frames"),
        )?;
        let rendered = stage.directory.join("rendered");
        fs::create_dir(stage.directory.join("published"))?;
        let staged_pattern = rendered.join(name);
        let first = u64::from(first_frame);
        let end = expected_frames.and_then(|count| first.checked_add(count));
        let existing = match fs::read_dir(&destination) {
            Ok(entries) => {
                let snapshots = stage.directory.join("snapshots");
                fs::create_dir(&snapshots)?;
                let mut existing = HashMap::new();
                let mut seen = HashSet::new();
                for entry in entries {
                    let name = entry?.file_name();
                    let Some(name) = name.to_str() else {
                        continue;
                    };
                    for index in parsed
                        .candidate_indices(name)
                        .filter(|index| *index >= first && end.is_none_or(|end| *index < end))
                    {
                        if !seen.insert(index) {
                            continue;
                        }
                        let name = parsed.frame_name(index);
                        let final_frame = destination.join(&name);
                        let metadata = match final_frame.symlink_metadata() {
                            Ok(metadata) if metadata.is_file() => metadata,
                            Ok(_) if end.is_some() => {
                                return Err(io::Error::new(
                                    io::ErrorKind::InvalidInput,
                                    format!(
                                        "overwrite requires a regular frame at {}",
                                        final_frame.display()
                                    ),
                                ));
                            }
                            Ok(_) => continue,
                            Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
                            Err(error) => return Err(error),
                        };
                        let snapshot = snapshots.join(&name);
                        fs::hard_link(&final_frame, &snapshot)?;
                        if !has_identity(&snapshot, &metadata) {
                            return Err(io::Error::other(format!(
                                "overwrite frame {} changed during preflight",
                                final_frame.display()
                            )));
                        }
                        existing.insert(
                            name.clone(),
                            FileReplacement {
                                destination: final_frame,
                                original: Some(OriginalFile::Snapshot(snapshot)),
                                stage: Rc::clone(&stage),
                                staged_file: rendered.join(name),
                                preserve_stage: false,
                            },
                        );
                    }
                }
                existing
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => HashMap::new(),
            Err(error) => return Err(error),
        };
        Ok(Self {
            destination,
            stage,
            staged_pattern,
            first_frame,
            existing,
        })
    }

    /// Returns the private pattern consumed by the existing encoder route.
    pub(crate) fn staged_pattern(&self) -> &Path {
        &self.staged_pattern
    }

    fn finalize(mut self, files: &mut Vec<FileReplacement>) -> io::Result<()> {
        let pattern = checked_sequence_pattern(&self.staged_pattern)?;
        let mut frames = Vec::new();
        for entry in fs::read_dir(pattern.directory)? {
            let entry = entry?;
            let name = entry.file_name();
            let name = name
                .into_string()
                .map_err(|_| io::Error::other("numbered stage produced a non-UTF-8 file name"))?;
            let index = pattern
                .index_text(&name)
                .and_then(|digits| digits.parse::<u64>().ok())
                .filter(|index| {
                    *index >= u64::from(self.first_frame) && pattern.frame_name(*index) == name
                })
                .ok_or_else(|| {
                    io::Error::other(format!("numbered stage produced unexpected file {name}"))
                })?;
            if !entry.file_type()?.is_file() {
                return Err(io::Error::other(format!(
                    "numbered stage produced a non-file entry {name}"
                )));
            }
            frames.push((index, name));
        }
        if frames.is_empty() {
            return Err(io::Error::other(
                "numbered overwrite stage contains no frames",
            ));
        }
        frames.sort_unstable();
        for (_, name) in frames {
            let file = self
                .existing
                .remove(&name)
                .unwrap_or_else(|| FileReplacement {
                    destination: self.destination.join(&name),
                    original: None,
                    stage: Rc::clone(&self.stage),
                    staged_file: pattern.directory.join(name),
                    preserve_stage: false,
                });
            files.push(file);
        }
        Ok(())
    }
}

fn checked_sequence_pattern(pattern: &Path) -> io::Result<crate::NumberedSequencePattern<'_>> {
    let text = pattern
        .to_str()
        .ok_or_else(|| io::Error::other("numbered overwrite requires a UTF-8 path"))?;
    let parsed = numbered_sequence_pattern(text).map_err(io::Error::other)?;
    if parsed.directory.to_string_lossy().contains('%') || parsed.width > 20 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "numbered overwrite requires a bounded frame placeholder in the file name",
        ));
    }
    Ok(parsed)
}

/// Publishes regular files and rendered numbered leaves in mapping order.
pub(crate) fn publish_outputs(outputs: Vec<OutputReplacement>) -> io::Result<()> {
    let mut files = Vec::new();
    for output in outputs {
        match output {
            OutputReplacement::File(file) => files.push(file),
            OutputReplacement::Sequence(sequence) => sequence.finalize(&mut files)?,
        }
    }
    publish_all(files)
}

fn has_identity(path: &Path, metadata: &fs::Metadata) -> bool {
    fs::symlink_metadata(path).is_ok_and(|actual| same_file(&actual, metadata))
}

/// Unix entry identity used to compare prepared output names before rendering.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct FileIdentity(u64, u64);

impl FileIdentity {
    /// Captures identity where the platform supports exclusive publication rollback.
    #[cfg(unix)]
    pub(crate) fn from_metadata(metadata: &fs::Metadata) -> Option<Self> {
        use std::os::unix::fs::MetadataExt;
        Some(Self(metadata.dev(), metadata.ino()))
    }

    #[cfg(not(unix))]
    pub(crate) fn from_metadata(_metadata: &fs::Metadata) -> Option<Self> {
        None
    }
}

fn open_staged_file(path: &Path) -> io::Result<fs::File> {
    #[cfg(any(target_os = "linux", target_vendor = "apple"))]
    {
        open_original(path)
    }
    #[cfg(not(any(target_os = "linux", target_vendor = "apple")))]
    {
        fs::File::open(path)
    }
}

#[cfg(any(target_os = "linux", target_vendor = "apple"))]
fn open_original(path: &Path) -> io::Result<fs::File> {
    use rustix::fs::{Mode, OFlags, open};
    let flags = OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC;
    open(path, flags, Mode::empty())
        .map(fs::File::from)
        .map_err(io::Error::from)
}

#[cfg(not(any(target_os = "linux", target_vendor = "apple")))]
fn open_original(_path: &Path) -> io::Result<fs::File> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "this platform does not support atomic media replacement",
    ))
}

#[cfg(unix)]
fn same_file(actual: &fs::Metadata, expected: &fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;
    actual.dev() == expected.dev() && actual.ino() == expected.ino()
}

#[cfg(not(unix))]
fn same_file(_actual: &fs::Metadata, _expected: &fs::Metadata) -> bool {
    false
}

#[cfg(any(target_os = "linux", target_vendor = "apple"))]
fn exchange(left: &Path, right: &Path) -> io::Result<()> {
    use rustix::fs::{CWD, RenameFlags, renameat_with};
    renameat_with(CWD, left, CWD, right, RenameFlags::EXCHANGE).map_err(io::Error::from)
}

#[cfg(not(any(target_os = "linux", target_vendor = "apple")))]
fn exchange(_left: &Path, _right: &Path) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "this platform does not support atomic media replacement",
    ))
}

#[cfg(all(test, any(target_os = "linux", target_vendor = "apple")))]
mod tests {
    use super::{
        FileReplacement, OutputReplacement, SequenceReplacement, publish_all, publish_outputs,
    };
    use crate::artifact_file::create_temporary_directory;
    use std::{ffi::OsStr, fs, io};

    #[test]
    fn overwrite_group_restores_old_and_absent_outputs_after_a_late_collision() {
        let directory = create_temporary_directory(
            &std::env::temp_dir(),
            OsStr::new("motionforge-overwrite-rollback"),
        )
        .unwrap();
        let previous = directory.join("previous.png");
        let new = directory.join("new-parent/new.png");
        let competitor = directory.join("competitor.png");
        fs::write(&previous, b"previous output").unwrap();
        let mut replacements = Vec::new();
        for path in [&previous, &new, &competitor] {
            let replacement = FileReplacement::prepare(path, true).unwrap().unwrap();
            fs::write(replacement.staged_file(), b"rendered output").unwrap();
            replacements.push(replacement);
        }
        assert!(
            !new.parent().unwrap().exists(),
            "staging must leave output parents untouched"
        );
        fs::write(&competitor, b"competing output").unwrap();

        let result = publish_all(replacements);
        let old_contents = fs::read(&previous).unwrap();
        let competing_contents = fs::read(&competitor).unwrap();
        let new_exists = new.exists();
        let new_parent_exists = new.parent().unwrap().exists();
        let remaining = fs::read_dir(&directory).unwrap().count();
        fs::remove_dir_all(&directory).unwrap();

        assert_eq!(result.unwrap_err().kind(), io::ErrorKind::AlreadyExists);
        assert_eq!(old_contents, b"previous output");
        assert_eq!(competing_contents, b"competing output");
        assert!(!new_exists);
        assert!(!new_parent_exists);
        assert_eq!(remaining, 2, "rollback must remove private stages");
    }

    #[test]
    fn overwrite_numbered_late_leaf_rolls_back_sequence_and_regular_destinations() {
        let directory = create_temporary_directory(
            &std::env::temp_dir(),
            OsStr::new("motionforge-numbered-overwrite-rollback"),
        )
        .unwrap();
        let regular_path = directory.join("preview.png");
        let first = directory.join("frame-001.png");
        let second = directory.join("frame-002.png");
        let late = directory.join("frame-003.png");
        let pattern = directory.join("frame-%03d.png");
        fs::write(&regular_path, b"original preview").unwrap();
        fs::write(&first, b"original frame").unwrap();

        let regular = FileReplacement::prepare(&regular_path, true)
            .unwrap()
            .unwrap();
        fs::write(regular.staged_file(), b"new preview").unwrap();
        let sequence = SequenceReplacement::prepare(&pattern, 1, None).unwrap();
        let rendered = sequence.staged_pattern().parent().unwrap();
        fs::create_dir(rendered).unwrap();
        for index in 1..=3 {
            fs::write(rendered.join(format!("frame-{index:03}.png")), b"new frame").unwrap();
        }
        fs::write(&late, b"competing frame").unwrap();
        let outputs = vec![
            OutputReplacement::File(regular),
            OutputReplacement::Sequence(sequence),
        ];

        let result = publish_outputs(outputs);
        let regular_bytes = fs::read(regular_path).unwrap();
        let first_bytes = fs::read(first).unwrap();
        let late_bytes = fs::read(late).unwrap();
        let second_exists = second.exists();
        let remaining = fs::read_dir(&directory).unwrap().count();
        fs::remove_dir_all(&directory).unwrap();

        assert_eq!(result.unwrap_err().kind(), io::ErrorKind::AlreadyExists);
        assert_eq!(regular_bytes, b"original preview");
        assert_eq!(first_bytes, b"original frame");
        assert_eq!(late_bytes, b"competing frame");
        assert!(!second_exists);
        assert_eq!(remaining, 3);
    }
}
