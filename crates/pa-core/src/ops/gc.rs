//! Safe storage garbage collector (`prime-agent gc`): reclaims aged trash,
//! orphaned wire-trace directories, rotated logs, and stale temp files under
//! `<agent_dir>` while refusing to follow symlinks outside the real root.

use std::collections::HashSet;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use serde::Serialize;

use super::doctor::{dir_bytes, format_bytes};

/// Configuration for [`run_gc`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GcOptions {
    pub days: f64,
    pub dry_run: bool,
}

impl Default for GcOptions {
    fn default() -> Self {
        Self {
            days: 30.0,
            dry_run: false,
        }
    }
}

/// One reclaimed (or dry-run candidate) path.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct GcAction {
    pub label: String,
    pub path: PathBuf,
    pub bytes: u64,
}

/// Result of a [`run_gc`] pass.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GcReport {
    pub dry_run: bool,
    pub days: f64,
    pub actions: Vec<GcAction>,
    pub freed_bytes: u64,
}

impl GcReport {
    /// Human-readable summary matching CLI output conventions.
    #[must_use]
    pub fn format_text(&self) -> String {
        let mut lines = Vec::with_capacity(self.actions.len() + 1);
        let prefix = if self.dry_run {
            "would remove"
        } else {
            "removed"
        };
        for action in &self.actions {
            lines.push(format!(
                "  {prefix} {:<44} {}",
                action.label,
                format_bytes(action.bytes)
            ));
        }
        if self.actions.is_empty() {
            lines.push("Nothing to clean.".to_string());
        } else if self.dry_run {
            lines.push(format!(
                "Would free {} ({} items). Re-run without --dry-run to delete.",
                format_bytes(self.freed_bytes),
                self.actions.len()
            ));
        } else {
            lines.push(format!(
                "Freed {} ({} items).",
                format_bytes(self.freed_bytes),
                self.actions.len()
            ));
        }
        lines.join("\n")
    }
}

/// Verify that `target` lives strictly under `root` through real (non-symlink)
/// intermediate directories. The final leaf may itself be a symlink (which will
/// be unlinked rather than followed), but no ancestor between `root` and
/// `target` may be a symlink.
fn check_within_real_root(root: &Path, target: &Path) -> io::Result<()> {
    let rel = target.strip_prefix(root).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{} is outside {}", target.display(), root.display()),
        )
    })?;
    let mut components = rel.components().peekable();
    if components.peek().is_none() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "refusing to delete root directory itself",
        ));
    }
    let mut current = root.to_path_buf();
    while let Some(comp) = components.next() {
        match comp {
            std::path::Component::Normal(part) => {
                current.push(part);
                let is_leaf = components.peek().is_none();
                if !is_leaf {
                    let meta = std::fs::symlink_metadata(&current)?;
                    if meta.file_type().is_symlink() || !meta.is_dir() {
                        return Err(io::Error::new(
                            io::ErrorKind::PermissionDenied,
                            format!("refusing to traverse non-real dir {}", current.display()),
                        ));
                    }
                }
            }
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("non-normal component in {}", target.display()),
                ));
            }
        }
    }
    Ok(())
}

fn is_older_than(path: &Path, cutoff: SystemTime) -> bool {
    std::fs::symlink_metadata(path)
        .and_then(|meta| meta.modified())
        .is_ok_and(|mtime| mtime < cutoff)
}

fn known_session_ids(agent_dir: &Path) -> HashSet<String> {
    let mut ids = HashSet::new();
    let sessions_dir = agent_dir.join("sessions");
    if !sessions_dir.is_dir() {
        return ids;
    }
    let mut stack = vec![sessions_dir];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(meta) = std::fs::symlink_metadata(&path) else {
                continue;
            };
            if meta.file_type().is_symlink() {
                continue;
            }
            if meta.is_dir() {
                stack.push(path);
            } else if path.extension().and_then(|e| e.to_str()) == Some("jsonl") {
                if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                    ids.insert(stem.to_string());
                    // Session filenames often carry `<timestamp>_<uuid>.jsonl`; also index the suffix after `_`.
                    if let Some((_, suffix)) = stem.rsplit_once('_') {
                        ids.insert(suffix.to_string());
                    }
                }
                if let Ok(first_line) = read_first_line(&path) {
                    if let Ok(header) = serde_json::from_str::<serde_json::Value>(&first_line) {
                        if let Some(id) = header.get("id").and_then(serde_json::Value::as_str) {
                            ids.insert(id.to_string());
                        }
                    }
                }
            }
        }
    }
    ids
}

fn read_first_line(path: &Path) -> io::Result<String> {
    use std::io::BufRead;
    let file = std::fs::File::open(path)?;
    let mut reader = std::io::BufReader::new(file);
    let mut line = String::new();
    reader.read_line(&mut line)?;
    Ok(line)
}

fn remove_safely(
    root: &Path,
    target: &Path,
    label: String,
    dry_run: bool,
    actions: &mut Vec<GcAction>,
    freed: &mut u64,
) {
    if check_within_real_root(root, target).is_err() {
        return;
    }
    let Ok(meta) = std::fs::symlink_metadata(target) else {
        return;
    };
    let bytes = if meta.file_type().is_symlink() {
        0
    } else {
        dir_bytes(target)
    };
    if !dry_run {
        let res = if meta.is_dir() && !meta.file_type().is_symlink() {
            std::fs::remove_dir_all(target)
        } else {
            std::fs::remove_file(target)
        };
        if res.is_err() {
            return;
        }
    }
    *freed = freed.saturating_add(bytes);
    actions.push(GcAction {
        label,
        path: target.to_path_buf(),
        bytes,
    });
}

fn sorted_dir_entries(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    paths.sort();
    paths
}

/// Reclaim old trash, orphaned wire traces, rotated logs, and stale temp files
/// under `agent_dir`. Never touches live sessions or follows symlinks outside `agent_dir`.
#[must_use]
pub fn run_gc(agent_dir: &Path, options: GcOptions) -> GcReport {
    let days = options.days.max(0.0);
    let age = Duration::from_secs_f64(days * 86_400.0);
    let cutoff = SystemTime::now()
        .checked_sub(age)
        .unwrap_or(SystemTime::UNIX_EPOCH);
    let mut actions = Vec::new();
    let mut freed_bytes = 0u64;

    // 1. Aged entries in <agent_dir>/trash/
    let trash_dir = agent_dir.join("trash");
    if trash_dir.is_dir() && !is_symlink(&trash_dir) {
        for entry in sorted_dir_entries(&trash_dir) {
            if is_older_than(&entry, cutoff) {
                let name = entry
                    .file_name()
                    .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
                remove_safely(
                    agent_dir,
                    &entry,
                    format!("trash/{name}"),
                    options.dry_run,
                    &mut actions,
                    &mut freed_bytes,
                );
            }
        }
    }

    // 2. Orphaned wire-trace directories in <agent_dir>/traces/<session_id>
    let traces_dir = agent_dir.join("traces");
    if traces_dir.is_dir() && !is_symlink(&traces_dir) {
        let known = known_session_ids(agent_dir);
        for entry in sorted_dir_entries(&traces_dir) {
            let Some(name) = entry.file_name().map(|n| n.to_string_lossy().into_owned()) else {
                continue;
            };
            if entry.is_dir() && !is_symlink(&entry) && !known.contains(&name) {
                remove_safely(
                    agent_dir,
                    &entry,
                    format!("traces/{name} (orphaned)"),
                    options.dry_run,
                    &mut actions,
                    &mut freed_bytes,
                );
            }
        }
    }

    // 3. Rotated logs (*.old, *.log.*) and stale .tmp files in <agent_dir>/logs/
    let logs_dir = agent_dir.join("logs");
    if logs_dir.is_dir() && !is_symlink(&logs_dir) {
        for entry in sorted_dir_entries(&logs_dir) {
            let Some(name) = entry.file_name().map(|n| n.to_string_lossy().into_owned()) else {
                continue;
            };
            let is_rotated = entry.extension().is_some_and(|ext| {
                ext.eq_ignore_ascii_case("old") || ext.eq_ignore_ascii_case("tmp")
            }) || name.contains(".log.");
            if is_rotated && is_older_than(&entry, cutoff) {
                remove_safely(
                    agent_dir,
                    &entry,
                    format!("logs/{name}"),
                    options.dry_run,
                    &mut actions,
                    &mut freed_bytes,
                );
            }
        }

        let payloads_dir = logs_dir.join("request-payloads");
        if payloads_dir.is_dir() && !is_symlink(&payloads_dir) {
            for entry in sorted_dir_entries(&payloads_dir) {
                let Some(name) = entry.file_name().map(|n| n.to_string_lossy().into_owned()) else {
                    continue;
                };
                if entry
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("tmp"))
                    && is_older_than(&entry, cutoff)
                {
                    remove_safely(
                        agent_dir,
                        &entry,
                        format!("logs/request-payloads/{name}"),
                        options.dry_run,
                        &mut actions,
                        &mut freed_bytes,
                    );
                }
            }
        }
    }

    GcReport {
        dry_run: options.dry_run,
        days,
        actions,
        freed_bytes,
    }
}

fn is_symlink(path: &Path) -> bool {
    std::fs::symlink_metadata(path).is_ok_and(|meta| meta.file_type().is_symlink())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn gc_reclaims_orphan_traces_old_trash_and_rotated_logs_while_respecting_dry_run_and_symlinks()
    {
        let dir = tempdir().expect("tempdir");
        let root = dir.path();

        // Live session with matching wire trace (must survive).
        let sess_dir = root.join("sessions").join("proj");
        std::fs::create_dir_all(&sess_dir).expect("mkdir sessions");
        std::fs::write(
            sess_dir.join("2026_live-sess.jsonl"),
            "{\"type\":\"session\",\"id\":\"live-sess\"}\n",
        )
        .expect("write live session");

        let live_trace = root.join("traces").join("live-sess");
        std::fs::create_dir_all(&live_trace).expect("mkdir live trace");
        std::fs::write(live_trace.join("blobs.jsonl"), "{}\n").expect("write live blob");

        // Orphaned wire trace (must be removed).
        let orphan_trace = root.join("traces").join("orphan-sess");
        std::fs::create_dir_all(&orphan_trace).expect("mkdir orphan trace");
        std::fs::write(orphan_trace.join("blobs.jsonl"), vec![b'x'; 512]).expect("write orphan");

        // Trash + rotated log (days=0 makes them immediately eligible).
        let trash = root.join("trash");
        std::fs::create_dir_all(&trash).expect("mkdir trash");
        let old_trash = trash.join("deleted.json");
        std::fs::write(&old_trash, vec![b'y'; 256]).expect("write trash");

        let logs = root.join("logs");
        std::fs::create_dir_all(&logs).expect("mkdir logs");
        let rotated = logs.join("agent.jsonl.old");
        std::fs::write(&rotated, vec![b'z'; 128]).expect("write rotated");
        let active_log = logs.join("agent.jsonl");
        std::fs::write(&active_log, "keep\n").expect("write active log");

        // Dry run reports everything without deleting anything.
        let dry = run_gc(
            root,
            GcOptions {
                days: 0.0,
                dry_run: true,
            },
        );
        assert_eq!(dry.actions.len(), 3);
        assert_eq!(dry.freed_bytes, 512 + 256 + 128);
        assert!(orphan_trace.exists());
        assert!(old_trash.exists());
        assert!(rotated.exists());

        // Real run removes only the 3 eligible items and preserves live session, live trace, active log.
        let real = run_gc(
            root,
            GcOptions {
                days: 0.0,
                dry_run: false,
            },
        );
        assert_eq!(real.actions.len(), 3);
        assert_eq!(real.freed_bytes, 512 + 256 + 128);
        assert!(!orphan_trace.exists());
        assert!(!old_trash.exists());
        assert!(!rotated.exists());
        assert!(live_trace.exists());
        assert!(active_log.exists());
    }

    #[cfg(unix)]
    #[test]
    fn check_within_real_root_refuses_symlinked_intermediate_dir() {
        let root = tempdir().expect("root");
        let outside = tempdir().expect("outside");
        let victim = outside.path().join("secret.txt");
        std::fs::write(&victim, "do-not-delete").expect("write victim");

        let link = root.path().join("trash");
        std::os::unix::fs::symlink(outside.path(), &link).expect("symlink");

        // run_gc refuses to traverse symlinked trash/ and preserves victim.
        let report = run_gc(
            root.path(),
            GcOptions {
                days: 0.0,
                dry_run: false,
            },
        );
        assert!(report.actions.is_empty());
        assert!(victim.exists());
        assert!(check_within_real_root(root.path(), &link.join("secret.txt")).is_err());
    }
}
