use std::{
    collections::HashSet,
    fs,
    path::{Path, PathBuf},
};

use image::{ExtendedColorType, ImageEncoder, codecs::png::PngEncoder};
use motionforge::algorithms::{GpuContourRing, GpuObjectContourEdges};

use crate::run_output::PublishedTarget;

pub(crate) fn encode_png(width: u32, height: u32, pixels: &[u8]) -> Result<Vec<u8>, String> {
    let byte_len = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|count| count.checked_mul(4));
    if width == 0 || height == 0 || byte_len != Some(pixels.len() as u64) {
        return Err("PNG artifact requires tightly packed 2D RGBA8 pixels".into());
    }
    let mut bytes = Vec::new();
    PngEncoder::new(&mut bytes)
        .write_image(pixels, width, height, ExtendedColorType::Rgba8)
        .map_err(|error| format!("failed to encode PNG artifact: {error}"))?;
    Ok(bytes)
}

pub(crate) fn encode_labels(width: u32, height: u32, words: &[u32]) -> Result<Vec<u8>, String> {
    let labels = validate_label_words(width, height, words)?;
    let mut output = Vec::with_capacity(24 + labels.len() * 4);
    output.extend_from_slice(b"MFLABEL\0");
    for value in [1_u32, width, height, 0] {
        output.extend_from_slice(&value.to_le_bytes());
    }
    for label in labels {
        output.extend_from_slice(&label.to_le_bytes());
    }
    Ok(output)
}

pub(crate) fn validate_label_words(
    width: u32,
    height: u32,
    words: &[u32],
) -> Result<&[u32], String> {
    let pixels = usize::try_from(width)
        .ok()
        .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
        .ok_or_else(|| "label dimensions overflow address space".to_owned())?;
    let expected = pixels
        .checked_add(1)
        .ok_or("label dimensions overflow address space")?;
    if words.len() != expected {
        return Err(format!(
            "label readback has {} words; expected {expected}",
            words.len()
        ));
    }
    let status = words[pixels];
    if status != 0 {
        return Err(format!("watershed label status is {status}"));
    }
    Ok(&words[..pixels])
}

pub(crate) fn words_from_little_endian_bytes(bytes: &[u8]) -> Result<Vec<u32>, String> {
    let (words, remainder) = bytes.as_chunks::<4>();
    if !remainder.is_empty() {
        return Err("Object Marker buffer byte length is not divisible by four".into());
    }
    Ok(words.iter().map(|word| u32::from_le_bytes(*word)).collect())
}

pub(crate) fn decode_contours(
    descriptor: &GpuObjectContourEdges,
    contour_bytes: &[u8],
    label_words: &[u32],
) -> Result<Vec<GpuContourRing>, String> {
    let words = words_from_little_endian_bytes(contour_bytes)?;
    descriptor
        .decode(&words, Some(label_words))
        .map_err(|error| error.to_string())
}

pub(crate) fn encode_contours(
    width: u32,
    height: u32,
    rings: &[GpuContourRing],
) -> Result<Vec<u8>, String> {
    #[derive(serde::Serialize)]
    struct Point {
        x: u32,
        y: u32,
    }
    #[derive(serde::Serialize)]
    struct Ring {
        cycle_id: u32,
        vertices: Vec<Point>,
        signed_area2: i32,
        label: Option<u32>,
    }
    #[derive(serde::Serialize)]
    struct Document {
        schema_version: u32,
        width: u32,
        height: u32,
        rings: Vec<Ring>,
    }
    let rings = rings
        .iter()
        .map(|ring| Ring {
            cycle_id: ring.cycle_id,
            vertices: ring
                .vertices
                .iter()
                .map(|point| Point {
                    x: point.x,
                    y: point.y,
                })
                .collect(),
            signed_area2: ring.signed_area2,
            label: ring.label,
        })
        .collect();
    serde_json::to_vec(&Document {
        schema_version: 1,
        width,
        height,
        rings,
    })
    .map_err(|error| format!("failed to encode contour JSON: {error}"))
}

pub(crate) fn publish_artifacts(artifacts: &[(PathBuf, Vec<u8>)]) -> Result<(), String> {
    publish_artifacts_with(artifacts, |file, bytes| {
        use std::io::Write;
        file.write_all(bytes)?;
        file.sync_all()
    })
}

pub(crate) fn preflight_destinations(destinations: &[PathBuf]) -> Result<(), String> {
    let mut normalized = HashSet::with_capacity(destinations.len());
    for destination in destinations {
        let name = destination
            .file_name()
            .ok_or_else(|| format!("invalid artifact destination {}", destination.display()))?;
        let parent = destination
            .parent()
            .filter(|path| !path.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let canonical_parent = fs::canonicalize(parent).map_err(|error| {
            format!(
                "artifact destination parent {} is unavailable: {error}",
                parent.display()
            )
        })?;
        if !canonical_parent.is_dir() {
            return Err(format!(
                "artifact destination parent {} is not a directory",
                parent.display()
            ));
        }
        let normalized_destination = canonical_parent.join(name);
        if !normalized.insert(normalized_destination) {
            return Err("Object Marker labels and contours destinations must be distinct".into());
        }
        match fs::symlink_metadata(destination) {
            Ok(_) => {
                return Err(format!(
                    "Object Marker destination {} already exists",
                    destination.display()
                ));
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => {
                return Err(format!(
                    "failed to inspect Object Marker destination {}: {error}",
                    destination.display()
                ));
            }
        }
    }
    Ok(())
}

fn publish_artifacts_with(
    artifacts: &[(PathBuf, Vec<u8>)],
    mut stage: impl FnMut(&mut std::fs::File, &[u8]) -> std::io::Result<()>,
) -> Result<(), String> {
    let mut staged: Vec<(PathBuf, fs::File)> = Vec::with_capacity(artifacts.len());
    for (index, (destination, bytes)) in artifacts.iter().enumerate() {
        let parent = destination
            .parent()
            .filter(|path| !path.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let name = destination
            .file_name()
            .ok_or_else(|| format!("invalid artifact destination {}", destination.display()))?;
        let temporary = parent.join(format!(
            ".{}.mforge-{}-{index}.tmp",
            name.to_string_lossy(),
            std::process::id()
        ));
        let mut file = match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)
        {
            Ok(file) => file,
            Err(error) => {
                let cleanup = cleanup_files(staged.iter().map(|(path, _)| path.as_path()));
                let cleanup_details = if cleanup.is_empty() {
                    String::new()
                } else {
                    format!("; cleanup failed: {}", cleanup.join(", "))
                };
                return Err(format!(
                    "failed to stage {}: {error}{cleanup_details}",
                    destination.display()
                ));
            }
        };
        if let Err(error) = stage(&mut file, bytes) {
            let cleanup = cleanup_files(
                staged
                    .iter()
                    .map(|(path, _)| path.as_path())
                    .chain(std::iter::once(temporary.as_path())),
            );
            let cleanup_details = if cleanup.is_empty() {
                String::new()
            } else {
                format!("; cleanup failed: {}", cleanup.join(", "))
            };
            return Err(format!(
                "failed to stage {}: {error}{cleanup_details}",
                destination.display()
            ));
        }
        staged.push((temporary, file));
    }
    publish_staged_artifacts(artifacts, &staged, |temporary, destination| {
        fs::hard_link(temporary, destination)
    })
}

fn publish_staged_artifacts(
    artifacts: &[(PathBuf, Vec<u8>)],
    staged: &[(PathBuf, fs::File)],
    mut link: impl FnMut(&Path, &Path) -> std::io::Result<()>,
) -> Result<(), String> {
    let mut published = Vec::new();
    for ((destination, _), (temporary, file)) in artifacts.iter().zip(staged) {
        let result = file.try_clone().and_then(|original| {
            link(temporary, destination)?;
            Ok(PublishedTarget::new(destination.clone(), original))
        });
        match result {
            Ok(target) => published.push((destination, target)),
            Err(error) => {
                let mut failures = Vec::new();
                for (path, target) in &published {
                    if let Err(rollback) = target.rollback() {
                        failures.push(format!("{} ({rollback})", path.display()));
                    }
                }
                failures.extend(cleanup_files(staged.iter().map(|(path, _)| path.as_path())));
                let details = if failures.is_empty() {
                    String::new()
                } else {
                    format!("; cleanup failed: {}", failures.join(", "))
                };
                return Err(format!(
                    "failed to publish {}: {error}{details}",
                    destination.display()
                ));
            }
        }
    }
    for (path, _) in staged {
        let _ = std::fs::remove_file(path);
    }
    Ok(())
}

fn cleanup_files<'a>(paths: impl IntoIterator<Item = &'a Path>) -> Vec<String> {
    paths
        .into_iter()
        .filter_map(|path| {
            std::fs::remove_file(path)
                .err()
                .map(|error| format!("{} ({error})", path.display()))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!("mforge-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        path
    }

    #[test]
    fn rejects_nonzero_label_status_and_wrong_label_size() {
        assert!(encode_labels(1, 1, &[7, 1]).is_err());
        assert!(encode_labels(1, 1, &[7]).is_err());
    }

    #[test]
    fn encodes_non_empty_labels_as_exact_little_endian_artifact() {
        let words = [1, 7, u32::MAX, 2, 0];
        let expected = [
            b'M', b'F', b'L', b'A', b'B', b'E', b'L', 0, // magic
            1, 0, 0, 0, // schema version
            2, 0, 0, 0, // width
            2, 0, 0, 0, // height
            0, 0, 0, 0, // validated status
            1, 0, 0, 0, // background ID
            7, 0, 0, 0, // object ID
            255, 255, 255, 255, // watershed boundary
            2, 0, 0, 0, // second object ID
        ];

        assert_eq!(encode_labels(2, 2, &words).unwrap(), expected);
    }

    #[test]
    fn encodes_known_square_contour_with_stable_json_field_and_vertex_order() {
        let rings = [GpuContourRing {
            cycle_id: 19,
            vertices: vec![
                motionforge::algorithms::GpuContourPoint { x: 1, y: 1 },
                motionforge::algorithms::GpuContourPoint { x: 3, y: 1 },
                motionforge::algorithms::GpuContourPoint { x: 3, y: 3 },
                motionforge::algorithms::GpuContourPoint { x: 1, y: 3 },
            ],
            signed_area2: 8,
            label: Some(7),
        }];

        assert_eq!(
            encode_contours(4, 4, &rings).unwrap(),
            br#"{"schema_version":1,"width":4,"height":4,"rings":[{"cycle_id":19,"vertices":[{"x":1,"y":1},{"x":3,"y":1},{"x":3,"y":3},{"x":1,"y":3}],"signed_area2":8,"label":7}]}"#
        );
    }

    #[test]
    fn preserves_existing_destination() {
        let dir = scratch("object-marker-existing");
        let path = dir.join("labels.bin");
        std::fs::write(&path, b"existing").unwrap();
        assert!(publish_artifacts(&[(path.clone(), b"new".to_vec())]).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), b"existing");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn preserves_unowned_staging_file_when_create_new_collides() {
        let dir = scratch("object-marker-preexisting-staging");
        let destination = dir.join("labels.mflabel");
        let staging = dir.join(format!(
            ".labels.mflabel.mforge-{}-0.tmp",
            std::process::id()
        ));
        std::fs::write(&staging, b"owned by another operation").unwrap();

        let result = publish_artifacts(&[(destination.clone(), b"new artifact".to_vec())]);

        assert!(result.is_err());
        assert!(!destination.exists());
        assert_eq!(
            std::fs::read(&staging).unwrap(),
            b"owned by another operation"
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn removes_current_and_prior_staging_files_after_write_failure() {
        let dir = scratch("object-marker-stage-failure");
        let first = dir.join("first.bin");
        let second = dir.join("second.bin");
        let mut stage_index = 0;
        let result = publish_artifacts_with(
            &[
                (first.clone(), b"complete".to_vec()),
                (second.clone(), b"partial".to_vec()),
            ],
            |file, bytes| {
                use std::io::Write;
                stage_index += 1;
                if stage_index == 2 {
                    file.write_all(&bytes[..2])?;
                    return Err(std::io::Error::other("injected write failure"));
                }
                file.write_all(bytes)
            },
        );

        let error = result.expect_err("injected stage failure must abort publication");
        assert!(error.contains("injected write failure"), "{error}");
        assert!(!first.exists());
        assert!(!second.exists());
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn rejects_malformed_contour_readback() {
        let mut graph = motionforge::graph::RenderGraph::new();
        let buffer = graph
            .create_buffer(motionforge::prelude::BufferDesc::storage(32))
            .unwrap();
        let descriptor = GpuObjectContourEdges {
            buffer,
            byte_len: 32,
            width: 1,
            height: 1,
            label_buffer: None,
        };
        assert!(decode_contours(&descriptor, &[], &[]).is_err());
    }

    #[test]
    fn rolls_back_prior_publication_when_later_destination_exists() {
        let dir = scratch("object-marker-rollback");
        let first = dir.join("first.bin");
        let second = dir.join("second.bin");
        std::fs::write(&second, b"existing").unwrap();
        assert!(
            publish_artifacts(&[
                (first.clone(), b"new".to_vec()),
                (second.clone(), b"overwrite".to_vec())
            ])
            .is_err()
        );
        assert!(!first.exists());
        assert_eq!(std::fs::read(&second).unwrap(), b"existing");
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn mixed_publication_rolls_back_owned_paths_and_preserves_displaced_replacement() {
        let dir = scratch("mixed-still-publish-race");
        let contours = dir.join("contours.json");
        let image = dir.join("image.png");
        let labels = dir.join("labels.mflabel");
        let displaced = dir.join("displaced.png");
        fs::write(&labels, b"occupied").unwrap();
        let artifacts = vec![
            (contours.clone(), b"contours".to_vec()),
            (image.clone(), b"original image".to_vec()),
            (labels.clone(), b"labels".to_vec()),
        ];
        let staged = artifacts
            .iter()
            .enumerate()
            .map(|(index, (_, bytes))| {
                let temporary = dir.join(format!("temporary-{index}"));
                fs::write(&temporary, bytes).unwrap();
                let file = fs::File::open(&temporary).unwrap();
                (temporary, file)
            })
            .collect::<Vec<_>>();
        let result = publish_staged_artifacts(&artifacts, &staged, |temporary, destination| {
            if destination == labels {
                fs::rename(&image, &displaced)?;
                fs::write(&image, b"replacement")?;
            }
            fs::hard_link(temporary, destination)
        });
        let error = result.unwrap_err();
        assert!(error.contains("changed ownership"), "{error}");
        assert!(!contours.exists());
        assert!(staged.iter().all(|(path, _)| !path.exists()));
        assert_eq!(fs::read(&image).unwrap(), b"replacement");
        assert_eq!(fs::read(&displaced).unwrap(), b"original image");
        assert_eq!(fs::read(&labels).unwrap(), b"occupied");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn reads_u32_words_as_little_endian() {
        assert_eq!(
            words_from_little_endian_bytes(&[1, 0, 0, 0, 0x78, 0x56, 0x34, 0x12]).unwrap(),
            [1, 0x1234_5678]
        );
    }
}
