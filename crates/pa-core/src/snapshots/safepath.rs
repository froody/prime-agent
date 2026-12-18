//! Fail-closed filesystem helpers for snapshot restore.
//!
//! Every target path is validated component-by-component from the canonical
//! working directory without following symlinks, refusing symlink parent
//! directories, escaping symlink targets, and nested `.git` repositories.

use std::fs;
use std::io::Write;
use std::path::{Component, Path, PathBuf};

use super::SnapshotError;

/// Normalize a path lexically (resolving `.` and `..` without touching the filesystem).
fn normalize_lexical(path: &Path) -> Option<PathBuf> {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::Prefix(prefix) => out.push(prefix.as_os_str()),
            Component::RootDir => out.push(component.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    return None;
                }
            }
            Component::Normal(part) => out.push(part),
        }
    }
    Some(out)
}

/// Verify that a symlink at `link_path` pointing to `link_target` resolves
/// strictly inside `real_root`.
pub(crate) fn validate_symlink_target(
    real_root: &Path,
    link_path: &Path,
    link_target: &Path,
    display_path: &str,
) -> Result<(), SnapshotError> {
    let combined = if link_target.is_absolute() {
        link_target.to_path_buf()
    } else {
        let Some(parent) = link_path.parent() else {
            return Err(SnapshotError::UnsafePath {
                path: display_path.to_string(),
                reason: "symlink has no parent directory".to_string(),
            });
        };
        parent.join(link_target)
    };
    let Some(lexical) = normalize_lexical(&combined) else {
        return Err(SnapshotError::UnsafePath {
            path: display_path.to_string(),
            reason: format!("symlink target escapes {}", real_root.display()),
        });
    };
    if !lexical.starts_with(real_root) {
        return Err(SnapshotError::UnsafePath {
            path: display_path.to_string(),
            reason: format!("symlink target escapes {}", real_root.display()),
        });
    }
    // Also follow the deepest existing ancestor on disk so chained symlinks
    // cannot bounce outside `real_root`.
    let mut probe = lexical.as_path();
    loop {
        if let Ok(canonical) = fs::canonicalize(probe) {
            if !canonical.starts_with(real_root) {
                return Err(SnapshotError::UnsafePath {
                    path: display_path.to_string(),
                    reason: format!("symlink target resolves outside {}", real_root.display()),
                });
            }
            break;
        }
        let Some(parent) = probe.parent() else {
            break;
        };
        if parent == probe {
            break;
        }
        probe = parent;
    }
    Ok(())
}

/// Parse a relative repository path into clean `Normal` segments, rejecting
/// absolute paths, `..`, NUL bytes, and empty paths.
fn split_relative_parts(rel: &str) -> Result<Vec<&str>, SnapshotError> {
    if rel.is_empty() || rel.contains('\0') {
        return Err(SnapshotError::UnsafePath {
            path: rel.to_string(),
            reason: "empty or invalid path".to_string(),
        });
    }
    let path = Path::new(rel);
    if path.is_absolute() {
        return Err(SnapshotError::UnsafePath {
            path: rel.to_string(),
            reason: "absolute path is not allowed".to_string(),
        });
    }
    let mut parts = Vec::new();
    for component in path.components() {
        match component {
            Component::Normal(part) => {
                let Some(s) = part.to_str() else {
                    return Err(SnapshotError::UnsafePath {
                        path: rel.to_string(),
                        reason: "non-UTF-8 path component".to_string(),
                    });
                };
                parts.push(s);
            }
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(SnapshotError::UnsafePath {
                    path: rel.to_string(),
                    reason: "path escapes working directory".to_string(),
                });
            }
        }
    }
    if parts.is_empty() {
        return Err(SnapshotError::UnsafePath {
            path: rel.to_string(),
            reason: "path refers to working directory root".to_string(),
        });
    }
    Ok(parts)
}

/// Verify that `rel` stays inside `root` through real directories only (no
/// symlink intermediate components) and, if the final entry is already a
/// symlink on disk, that its target does not escape `root`.
pub(crate) fn check_within(root: &Path, rel: &str) -> Result<(PathBuf, PathBuf), SnapshotError> {
    let parts = split_relative_parts(rel)?;
    let real_root = fs::canonicalize(root).map_err(|error| SnapshotError::UnsafePath {
        path: rel.to_string(),
        reason: format!(
            "cannot resolve working directory {}: {error}",
            root.display()
        ),
    })?;
    if !real_root.is_dir() {
        return Err(SnapshotError::UnsafePath {
            path: rel.to_string(),
            reason: format!("{} is not a directory", real_root.display()),
        });
    }

    let mut current = real_root.clone();
    for part in &parts[..parts.len() - 1] {
        current.push(part);
        match fs::symlink_metadata(&current) {
            Ok(meta) => {
                if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
                    return Err(SnapshotError::UnsafePath {
                        path: rel.to_string(),
                        reason: format!("{} is a symlink or not a directory", current.display()),
                    });
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => break,
            Err(error) => {
                return Err(SnapshotError::UnsafePath {
                    path: rel.to_string(),
                    reason: format!("cannot stat {}: {error}", current.display()),
                });
            }
        }
    }

    let mut target = real_root.clone();
    for part in &parts {
        target.push(part);
    }

    // If the final entry already exists as a symlink on disk, fail closed if
    // its target escapes `real_root`.
    match fs::symlink_metadata(&target) {
        Ok(meta) if meta.file_type().is_symlink() => {
            let link_target =
                fs::read_link(&target).map_err(|error| SnapshotError::UnsafePath {
                    path: rel.to_string(),
                    reason: format!("cannot read symlink {}: {error}", target.display()),
                })?;
            validate_symlink_target(&real_root, &target, &link_target, rel)?;
        }
        Ok(_) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => {
            return Err(SnapshotError::UnsafePath {
                path: rel.to_string(),
                reason: format!("cannot stat {}: {error}", target.display()),
            });
        }
    }

    Ok((real_root, target))
}

/// Refuse restoring any path whose ancestor directory or subtree contains a
/// nested `.git` entry (gitlinks save only commit IDs, not repository history).
pub(crate) fn check_no_nested_git(real_root: &Path, target: &Path) -> Result<(), SnapshotError> {
    let check_dir = |dir: &Path| -> Result<(), SnapshotError> {
        let dot_git = dir.join(".git");
        match fs::symlink_metadata(&dot_git) {
            Ok(_) => {
                let rel = dir
                    .strip_prefix(real_root)
                    .unwrap_or(dir)
                    .to_string_lossy()
                    .replace('\\', "/");
                Err(SnapshotError::NestedGitRepo { path: rel })
            }
            Err(error)
                if matches!(
                    error.kind(),
                    std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
                ) =>
            {
                Ok(())
            }
            Err(error) => Err(SnapshotError::Io(format!(
                "cannot check {}: {error}",
                dot_git.display()
            ))),
        }
    };

    // Check every ancestor between `target` and `real_root`.
    let mut ancestor = target.parent();
    while let Some(dir) = ancestor {
        if dir == real_root || !dir.starts_with(real_root) {
            break;
        }
        check_dir(dir)?;
        ancestor = dir.parent();
    }

    // If `target` is a real directory (not a symlink), walk it without
    // following symlinks to make sure no nested `.git` lives underneath it.
    if let Ok(meta) = fs::symlink_metadata(target) {
        if meta.file_type().is_dir() && !meta.file_type().is_symlink() {
            let mut stack = vec![target.to_path_buf()];
            while let Some(dir) = stack.pop() {
                check_dir(&dir)?;
                let entries = fs::read_dir(&dir).map_err(|error| {
                    SnapshotError::Io(format!("cannot read {}: {error}", dir.display()))
                })?;
                for entry in entries {
                    let entry = entry.map_err(|error| {
                        SnapshotError::Io(format!("cannot read dir entry: {error}"))
                    })?;
                    let path = entry.path();
                    let entry_meta = fs::symlink_metadata(&path).map_err(|error| {
                        SnapshotError::Io(format!("cannot stat {}: {error}", path.display()))
                    })?;
                    if entry_meta.file_type().is_dir() && !entry_meta.file_type().is_symlink() {
                        stack.push(path);
                    }
                }
            }
        }
    }

    Ok(())
}

/// Create missing parent directories under `real_root` without traversing any symlink.
fn make_parents(root: &Path, rel: &str) -> Result<(PathBuf, PathBuf), SnapshotError> {
    let (real_root, target) = check_within(root, rel)?;
    let rel_path = target
        .strip_prefix(&real_root)
        .map_err(|_| SnapshotError::UnsafePath {
            path: rel.to_string(),
            reason: "path outside working directory".to_string(),
        })?;
    let components: Vec<_> = rel_path.components().collect();
    let mut current = real_root.clone();
    for component in &components[..components.len().saturating_sub(1)] {
        current.push(component);
        match fs::create_dir(&current) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                let meta = fs::symlink_metadata(&current).map_err(|stat_err| {
                    SnapshotError::UnsafePath {
                        path: rel.to_string(),
                        reason: format!("cannot stat {}: {stat_err}", current.display()),
                    }
                })?;
                if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
                    return Err(SnapshotError::UnsafePath {
                        path: rel.to_string(),
                        reason: format!("{} is a symlink or not a directory", current.display()),
                    });
                }
            }
            Err(error) => {
                return Err(SnapshotError::Io(format!(
                    "cannot create directory {}: {error}",
                    current.display()
                )));
            }
        }
    }
    Ok((real_root, target))
}

/// Remove a directory tree without following any symlinks.
fn remove_dir_tree_nofollow(dir: &Path) -> Result<(), SnapshotError> {
    let entries = fs::read_dir(dir).map_err(|error| {
        SnapshotError::Io(format!("cannot read directory {}: {error}", dir.display()))
    })?;
    for entry in entries {
        let entry =
            entry.map_err(|error| SnapshotError::Io(format!("cannot read dir entry: {error}")))?;
        let path = entry.path();
        let meta = fs::symlink_metadata(&path).map_err(|error| {
            SnapshotError::Io(format!("cannot stat {}: {error}", path.display()))
        })?;
        if meta.file_type().is_dir() && !meta.file_type().is_symlink() {
            remove_dir_tree_nofollow(&path)?;
        } else {
            fs::remove_file(&path).map_err(|error| {
                SnapshotError::Io(format!("cannot remove {}: {error}", path.display()))
            })?;
        }
    }
    fs::remove_dir(dir).map_err(|error| {
        SnapshotError::Io(format!(
            "cannot remove directory {}: {error}",
            dir.display()
        ))
    })
}

/// Remove `rel` under `root` (file, symlink, or directory tree) without
/// following symlinks, then prune empty parent directories up to `root`.
pub(crate) fn remove_entry(root: &Path, rel: &str) -> Result<(), SnapshotError> {
    let (real_root, target) = check_within(root, rel)?;
    match fs::symlink_metadata(&target) {
        Ok(meta) => {
            if meta.file_type().is_dir() && !meta.file_type().is_symlink() {
                remove_dir_tree_nofollow(&target)?;
            } else {
                fs::remove_file(&target).map_err(|error| {
                    SnapshotError::Io(format!("cannot remove {}: {error}", target.display()))
                })?;
            }
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => {
            return Err(SnapshotError::Io(format!(
                "cannot stat {}: {error}",
                target.display()
            )));
        }
    }

    let mut parent = target.parent();
    while let Some(dir) = parent {
        if dir == real_root || !dir.starts_with(&real_root) {
            break;
        }
        let Ok(meta) = fs::symlink_metadata(dir) else {
            break;
        };
        if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
            break;
        }
        let Ok(mut iter) = fs::read_dir(dir) else {
            break;
        };
        if iter.next().is_some() {
            break;
        }
        if fs::remove_dir(dir).is_err() {
            break;
        }
        parent = dir.parent();
    }
    Ok(())
}

/// Remove `rel` only if it is currently a real directory on disk (used before
/// restoring a regular file over what became a directory).
pub(crate) fn clear_dir_if_present(root: &Path, rel: &str) -> Result<(), SnapshotError> {
    let (_real_root, target) = check_within(root, rel)?;
    if let Ok(meta) = fs::symlink_metadata(&target) {
        if meta.file_type().is_dir() && !meta.file_type().is_symlink() {
            remove_dir_tree_nofollow(&target)?;
        }
    }
    Ok(())
}

/// Write `data` to `rel` under `root` as a regular file without following any
/// symlink (replacing a non-regular entry at `rel`, and opening with `O_NOFOLLOW`
/// on Unix).
pub(crate) fn write_bytes(
    root: &Path,
    rel: &str,
    data: &[u8],
    executable: bool,
) -> Result<(), SnapshotError> {
    let (_real_root, target) = make_parents(root, rel)?;
    if let Ok(meta) = fs::symlink_metadata(&target) {
        if meta.file_type().is_symlink() || !meta.file_type().is_file() {
            remove_entry(root, rel)?;
        }
    }
    let mut options = fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW);
        if executable {
            options.mode(0o755);
        }
    }
    let mut file = options.open(&target).map_err(|error| {
        SnapshotError::Io(format!(
            "cannot open {} for write: {error}",
            target.display()
        ))
    })?;
    file.write_all(data).map_err(|error| {
        SnapshotError::Io(format!("cannot write {}: {error}", target.display()))
    })?;
    #[cfg(unix)]
    if executable {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&target, fs::Permissions::from_mode(0o755));
    }
    Ok(())
}
