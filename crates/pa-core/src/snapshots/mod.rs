//! Per-turn working-directory snapshots and 3-way-merge `/undo` + `/diff`.
//!
//! Each working directory gets one private bare-style git repository under
//! `<agent_dir>/snapshots/<name>-<hash>` that borrows the workspace's
//! `.git/objects` via `objects/info/alternates` without ever mutating the
//! workspace repository's `.git`, index, or branches. Each session keeps its
//! own checkpoint list (`snapshots.json`), takes turn-start snapshots
//! concurrently with the first LLM call (gating only the first tool call),
//! records turn-end boundaries, and reverts only agent-authored lines via
//! `git merge-file` while preserving concurrent human edits.

mod git;
mod safepath;

#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ffi::OsString;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::sync::watch;

pub use self::git::store_dir_for;
use self::git::{
    borrow_objects, escape_gitignore_literal, merge_file_bytes, nested_repo_has_commit,
    run_git_raw, run_repo_git, SnapshotLockGuard, ALWAYS_LEFT_OUT, MAX_FILE_BYTES, TIMEOUT,
};

/// Default maximum unified-diff bytes returned by `/diff`.
pub const DEFAULT_DIFF_MAX_BYTES: usize = 64 * 1024;

/// Maximum unified-diff display lines rendered before truncating with a hint.
pub const DEFAULT_DIFF_MAX_LINES: usize = 400;

/// Errors produced by snapshot creation, diffing, or restore.
#[derive(Debug, Error)]
pub enum SnapshotError {
    #[error("git is not installed")]
    GitNotInstalled,
    #[error("{0}")]
    Disabled(String),
    #[error("{0}")]
    Timeout(String),
    #[error("{}", format_conflict_message(.paths))]
    Conflict { paths: Vec<String> },
    #[error("{0}")]
    Overlap(String),
    #[error(
        "Cannot restore files: nested Git repository at {path}. \
         The checkpoint does not contain its files or history. \
         No files were changed; checkpoints were kept."
    )]
    NestedGitRepo { path: String },
    #[error(
        "Cannot restore files: {path} is unsafe ({reason}). \
         No files were changed; checkpoints were kept."
    )]
    UnsafePath { path: String, reason: String },
    #[error("{0}")]
    Git(String),
    #[error("{0}")]
    Io(String),
}

fn format_conflict_message(paths: &[String]) -> String {
    let shown = if paths.len() > 10 {
        format!("{} and {} more", paths[..10].join(", "), paths.len() - 10)
    } else {
        paths.join(", ")
    };
    let pronoun = if paths.len() == 1 { "it" } else { "them" };
    format!(
        "{shown} changed after the agent edited {pronoun}, in the same places. \
         Nothing was restored, so your changes were kept. \
         Run `/undo --force` to overwrite those files."
    )
}

/// One recorded turn checkpoint in a session's `snapshots.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SnapshotEntry {
    pub commit: String,
    pub label: String,
    pub time: f64,
    pub owner: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_time: Option<f64>,
}

/// On-disk format for `<session_artifact_dir>/snapshots.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct SnapshotIndexFile {
    workdir: PathBuf,
    entries: Vec<SnapshotEntry>,
}

/// Change kind for one file in a diff or restore result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileChangeStatus {
    Added,
    Modified,
    Deleted,
}

impl FileChangeStatus {
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::Added => "A",
            Self::Modified => "M",
            Self::Deleted => "D",
        }
    }

    fn from_git_code(code: &str) -> Self {
        match code.chars().next() {
            Some('A') => Self::Added,
            Some('D') => Self::Deleted,
            Some(_) | None => Self::Modified,
        }
    }
}

/// One file affected by an undo operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileChange {
    pub status: FileChangeStatus,
    pub path: String,
}

/// Whether `/undo` fails closed on overlapping human edits or overwrites them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UndoMode {
    Safe,
    Force,
}

/// Result of executing `/undo`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UndoOutcome {
    NothingToUndo,
    NoChanges {
        label: String,
    },
    Restored {
        label: String,
        changes: Vec<FileChange>,
        kept_human_edits: Vec<String>,
        forced: bool,
    },
}

/// Which checkpoint range `/diff` compares against the current working tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiffScope {
    LastTurn,
    All,
}

/// Per-file summary row returned by [`SnapshotStore::diff`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiffFileStat {
    pub path: String,
    pub status: FileChangeStatus,
    pub binary: bool,
    pub added: usize,
    pub deleted: usize,
}

/// Complete `/diff` result between a checkpoint and the current working tree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiffSummary {
    pub commit: String,
    pub to: String,
    pub label: String,
    pub scope: DiffScope,
    pub total_entries: usize,
    pub path_filter: Option<String>,
    pub files: Vec<DiffFileStat>,
    pub patch: String,
    pub truncated: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct TreeEntry {
    mode: String,
    oid: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum PlannedContent {
    Absent,
    Tree(TreeEntry),
    Merged { bytes: Vec<u8>, executable: bool },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StepKind {
    Restore,
    Kept,
    Conflict,
}

struct PlannedStep {
    path: String,
    kind: StepKind,
    content: PlannedContent,
    source_commit: String,
}

#[derive(Default)]
struct StoreRuntimeState {
    disabled: Option<String>,
    permanent_disabled: bool,
    consecutive_timeouts: u32,
    overwritten: Option<(String, Vec<String>)>,
    in_memory_entries: Vec<SnapshotEntry>,
}

/// Per-workdir private git snapshot store and per-session checkpoint log.
pub struct SnapshotStore {
    git_dir: PathBuf,
    index_path: Option<PathBuf>,
    owner: String,
    workdir: PathBuf,
    thread_lock: Mutex<()>,
    ignore_case: OnceLock<bool>,
    runtime: Mutex<StoreRuntimeState>,
}

fn now_unix_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |duration| duration.as_secs_f64())
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    text.chars().take(max_chars).collect()
}

fn disabled_workdir_reason(workdir: &Path) -> Option<String> {
    let canonical = fs::canonicalize(workdir).unwrap_or_else(|_| workdir.to_path_buf());
    if canonical == Path::new("/") {
        return Some(format!(
            "undo is off when working directly in {}",
            workdir.display()
        ));
    }
    if let Some(home) = std::env::var_os("HOME").map(PathBuf::from) {
        let canonical_home = fs::canonicalize(&home).unwrap_or(home);
        if canonical == canonical_home {
            return Some(format!(
                "undo is off when working directly in {}",
                workdir.display()
            ));
        }
    }
    let tmp = std::env::temp_dir();
    let canonical_tmp = fs::canonicalize(&tmp).unwrap_or(tmp);
    if canonical == canonical_tmp
        || canonical == Path::new("/tmp")
        || canonical == Path::new("/private/tmp")
    {
        return Some(format!(
            "undo is off when working directly in {}",
            workdir.display()
        ));
    }
    None
}

impl SnapshotStore {
    /// Construct a snapshot store for `workdir`. Does not run git until the
    /// first checkpoint, diff, or undo (zero startup / first-paint cost).
    #[must_use]
    pub fn new(agent_dir: &Path, session_artifact_dir: Option<&Path>, workdir: &Path) -> Self {
        let git_dir = store_dir_for(agent_dir, workdir);
        let index_path = session_artifact_dir.map(|dir| dir.join("snapshots.json"));
        let owner = session_artifact_dir
            .and_then(Path::file_name)
            .and_then(|name| name.to_str())
            .unwrap_or("ephemeral")
            .to_string();
        let mut runtime = StoreRuntimeState::default();
        if let Some(reason) = disabled_workdir_reason(workdir) {
            runtime.disabled = Some(reason);
            runtime.permanent_disabled = true;
        }
        Self {
            git_dir,
            index_path,
            owner,
            workdir: workdir.to_path_buf(),
            thread_lock: Mutex::new(()),
            ignore_case: OnceLock::new(),
            runtime: Mutex::new(runtime),
        }
    }

    /// Path to the private bare-style snapshot git directory.
    #[must_use]
    pub fn git_dir(&self) -> &Path {
        &self.git_dir
    }

    /// Working directory tracked by this store.
    #[must_use]
    pub fn workdir(&self) -> &Path {
        &self.workdir
    }

    /// Current disabled reason, if snapshotting is unavailable.
    #[must_use]
    pub fn disabled_reason(&self) -> Option<String> {
        self.runtime
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .disabled
            .clone()
    }

    /// Last forced overwrite record `(pre_force_commit, overwritten_paths)`, if any.
    #[must_use]
    pub fn last_overwritten(&self) -> Option<(String, Vec<String>)> {
        self.runtime
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .overwritten
            .clone()
    }

    /// Load the session's recorded checkpoints (oldest first).
    #[must_use]
    pub fn entries(&self) -> Vec<SnapshotEntry> {
        let Some(path) = &self.index_path else {
            return self
                .runtime
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .in_memory_entries
                .clone();
        };
        let Ok(raw) = fs::read_to_string(path) else {
            return Vec::new();
        };
        if let Ok(file) = serde_json::from_str::<SnapshotIndexFile>(&raw) {
            return file.entries;
        }
        serde_json::from_str::<Vec<SnapshotEntry>>(&raw).unwrap_or_default()
    }

    fn save_entries(&self, entries: &[SnapshotEntry]) -> Result<(), SnapshotError> {
        let Some(path) = &self.index_path else {
            self.runtime
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .in_memory_entries = entries.to_vec();
            return Ok(());
        };
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|error| {
                SnapshotError::Io(format!(
                    "cannot create snapshot index dir {}: {error}",
                    parent.display()
                ))
            })?;
        }
        let canonical_workdir =
            fs::canonicalize(&self.workdir).unwrap_or_else(|_| self.workdir.clone());
        let payload = SnapshotIndexFile {
            workdir: canonical_workdir,
            entries: entries.to_vec(),
        };
        let json = serde_json::to_string_pretty(&payload).map_err(|error| {
            SnapshotError::Io(format!("cannot serialize snapshots.json: {error}"))
        })?;
        crate::settings::storage::atomic_write_with(
            path,
            &format!("{json}\n"),
            crate::settings::storage::AtomicWriteOptions::default(),
        )
        .map_err(|error| SnapshotError::Io(format!("cannot write snapshots.json: {error}")))
    }

    fn repo_git(
        &self,
        guard: &SnapshotLockGuard<'_>,
        args: &[OsString],
    ) -> Result<Vec<u8>, SnapshotError> {
        run_repo_git(
            guard,
            &self.git_dir,
            &self.workdir,
            &self.ignore_case,
            args,
            TIMEOUT,
        )
    }

    fn repo_git_str(
        &self,
        guard: &SnapshotLockGuard<'_>,
        args: &[&str],
    ) -> Result<String, SnapshotError> {
        let os_args: Vec<OsString> = args.iter().map(OsString::from).collect();
        let bytes = self.repo_git(guard, &os_args)?;
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    fn ensure_initialized(&self, guard: &SnapshotLockGuard<'_>) -> Result<(), SnapshotError> {
        if self.git_dir.join("HEAD").exists() {
            return Ok(());
        }
        self.repo_git_str(guard, &["init", "-q"])?;
        let info_dir = self.git_dir.join("info");
        fs::create_dir_all(&info_dir).map_err(|error| {
            SnapshotError::Io(format!("cannot create {}: {error}", info_dir.display()))
        })?;
        let exclude_path = info_dir.join("exclude");
        let mut exclude = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&exclude_path)
            .map_err(|error| {
                SnapshotError::Io(format!("cannot open {}: {error}", exclude_path.display()))
            })?;
        writeln!(exclude, "{}", ALWAYS_LEFT_OUT.join("\n")).map_err(|error| {
            SnapshotError::Io(format!("cannot write {}: {error}", exclude_path.display()))
        })?;
        let canonical = fs::canonicalize(&self.workdir).unwrap_or_else(|_| self.workdir.clone());
        let _ = fs::write(
            self.git_dir.join("workdir"),
            format!("{}\n", canonical.to_string_lossy()),
        );
        borrow_objects(&self.git_dir, &self.workdir);
        Ok(())
    }

    /// Permanently exclude untracked files larger than `MAX_FILE_BYTES`, and
    /// return any untracked nested git repositories (reported as `"dir/"`).
    fn leave_out_large(&self, guard: &SnapshotLockGuard<'_>) -> Result<Vec<String>, SnapshotError> {
        let raw =
            self.repo_git_str(guard, &["ls-files", "--others", "--exclude-standard", "-z"])?;
        let mut big = Vec::new();
        let mut nested = Vec::new();
        for entry in raw.split('\0') {
            if entry.is_empty() {
                continue;
            }
            if entry.ends_with('/') {
                nested.push(entry.to_string());
                continue;
            }
            let full = self.workdir.join(entry);
            let Ok(meta) = fs::symlink_metadata(&full) else {
                continue;
            };
            if meta.file_type().is_file() && meta.len() > MAX_FILE_BYTES {
                big.push(entry.to_string());
            }
        }
        if !big.is_empty() {
            let exclude_path = self.git_dir.join("info").join("exclude");
            let mut exclude = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&exclude_path)
                .map_err(|error| {
                    SnapshotError::Io(format!("cannot open {}: {error}", exclude_path.display()))
                })?;
            for path in &big {
                writeln!(exclude, "/{}", escape_gitignore_literal(path)).map_err(|error| {
                    SnapshotError::Io(format!("cannot write {}: {error}", exclude_path.display()))
                })?;
            }
        }
        Ok(nested)
    }

    fn commit_locked(
        &self,
        guard: &SnapshotLockGuard<'_>,
        message: &str,
    ) -> Result<String, SnapshotError> {
        self.ensure_initialized(guard)?;
        let nested = self.leave_out_large(guard)?;
        let unborn: Vec<String> = nested
            .into_iter()
            .filter(|dir| !nested_repo_has_commit(&self.workdir, dir))
            .collect();

        let mut add_args: Vec<OsString> = vec![
            OsString::from("add"),
            OsString::from("-A"),
            OsString::from("--"),
            OsString::from("."),
        ];
        for dir in &unborn {
            add_args.push(OsString::from(format!(
                ":(exclude,literal){}",
                dir.trim_end_matches('/')
            )));
        }
        self.repo_git(guard, &add_args)?;
        self.repo_git_str(
            guard,
            &[
                "commit",
                "-q",
                "--allow-empty",
                "--no-verify",
                "-m",
                message,
            ],
        )?;
        let sha = self.repo_git_str(guard, &["rev-parse", "HEAD"])?;
        Ok(sha.trim().to_string())
    }

    /// Record the working directory state at the start of a turn.
    ///
    /// Returns `Ok(Some(commit_sha))` when recorded, or `Ok(None)` when
    /// snapshots are disabled or the checkpoint failed gracefully (recording
    /// the disabled reason instead of breaking the turn).
    pub fn checkpoint(&self, label: &str) -> Option<String> {
        {
            let state = self
                .runtime
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if state.permanent_disabled {
                return None;
            }
        }
        let short_label = truncate_chars(label, 200);
        let commit_result = (|| -> Result<String, SnapshotError> {
            let guard = SnapshotLockGuard::acquire(&self.thread_lock, &self.git_dir)?;
            let commit = self.commit_locked(&guard, &format!("before: {short_label}"))?;
            let mut entries = self.entries();
            entries.push(SnapshotEntry {
                commit: commit.clone(),
                label: short_label,
                time: now_unix_secs(),
                owner: self.owner.clone(),
                end: None,
                end_time: None,
            });
            self.save_entries(&entries)?;
            Ok(commit)
        })();

        let mut state = self
            .runtime
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match commit_result {
            Ok(commit) => {
                state.consecutive_timeouts = 0;
                state.disabled = None;
                Some(commit)
            }
            Err(SnapshotError::GitNotInstalled) => {
                state.permanent_disabled = true;
                state.disabled =
                    Some("undo is off for this session: git is not installed".to_string());
                None
            }
            Err(SnapshotError::Timeout(message)) => {
                state.consecutive_timeouts += 1;
                if state.consecutive_timeouts >= 2 {
                    state.permanent_disabled = true;
                    state.disabled = Some(format!("undo is off for this session: {message}"));
                } else {
                    state.disabled = Some(format!(
                        "undo is off until the next checkpoint succeeds: {message}"
                    ));
                }
                None
            }
            Err(error) => {
                state.consecutive_timeouts = 0;
                let scope = if state.permanent_disabled {
                    "for this session"
                } else {
                    "until the next checkpoint succeeds"
                };
                state.disabled = Some(format!("undo is off {scope}: {error}"));
                None
            }
        }
    }

    /// Record the turn-end snapshot commit for the checkpoint started at `start_commit`.
    ///
    /// # Errors
    ///
    /// Returns [`SnapshotError`] if committing the turn-end state or updating
    /// `snapshots.json` fails.
    pub fn finish(&self, start_commit: &str) -> Result<Option<String>, SnapshotError> {
        {
            let state = self
                .runtime
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if state.permanent_disabled || state.disabled.is_some() {
                return Ok(None);
            }
        }
        let guard = SnapshotLockGuard::acquire(&self.thread_lock, &self.git_dir)?;
        let end_commit = self.commit_locked(&guard, "after: turn")?;
        let mut entries = self.entries();
        let mut updated = false;
        let now = now_unix_secs();
        for entry in &mut entries {
            if entry.commit == start_commit {
                entry.end = Some(end_commit.clone());
                entry.end_time = Some(now);
                updated = true;
            }
        }
        if updated {
            self.save_entries(&entries)?;
            Ok(Some(end_commit))
        } else {
            Ok(None)
        }
    }

    fn parse_name_status_z(raw: &str) -> Vec<(FileChangeStatus, String)> {
        let parts: Vec<&str> = raw.split('\0').filter(|part| !part.is_empty()).collect();
        let mut out = Vec::with_capacity(parts.len() / 2);
        let mut idx = 0;
        while idx + 1 < parts.len() {
            out.push((
                FileChangeStatus::from_git_code(parts[idx]),
                parts[idx + 1].to_string(),
            ));
            idx += 2;
        }
        out
    }

    fn tree_entries(
        &self,
        guard: &SnapshotLockGuard<'_>,
        commit: &str,
        paths: &[String],
    ) -> Result<HashMap<String, TreeEntry>, SnapshotError> {
        let wanted: BTreeSet<&str> = paths.iter().map(String::as_str).collect();
        let mut found = HashMap::new();
        for chunk in paths.chunks(200) {
            let mut args: Vec<OsString> = vec![
                OsString::from("ls-tree"),
                OsString::from("-r"),
                OsString::from("-z"),
                OsString::from("--full-tree"),
                OsString::from(commit),
                OsString::from("--"),
            ];
            for path in chunk {
                args.push(OsString::from(path));
            }
            let raw = String::from_utf8_lossy(&self.repo_git(guard, &args)?).into_owned();
            for row in raw.split('\0') {
                if row.is_empty() {
                    continue;
                }
                let Some((meta, path)) = row.split_once('\t') else {
                    continue;
                };
                if !wanted.contains(path) {
                    continue;
                }
                let mut cols = meta.split(' ');
                let (Some(mode), Some(_kind), Some(oid)) = (cols.next(), cols.next(), cols.next())
                else {
                    continue;
                };
                found.insert(
                    path.to_string(),
                    TreeEntry {
                        mode: mode.to_string(),
                        oid: oid.to_string(),
                    },
                );
            }
        }
        Ok(found)
    }

    fn read_blob(&self, oid: &str) -> Result<Vec<u8>, SnapshotError> {
        let mut git_dir_arg = OsString::from("--git-dir=");
        git_dir_arg.push(self.git_dir.as_os_str());
        let args = [
            git_dir_arg,
            OsString::from("cat-file"),
            OsString::from("blob"),
            OsString::from(oid),
        ];
        let output = run_git_raw(&self.workdir, &args, TIMEOUT)?;
        if !output.success {
            let err = String::from_utf8_lossy(&output.stderr);
            return Err(SnapshotError::Git(truncate_chars(err.trim(), 500)));
        }
        Ok(output.stdout)
    }

    fn text_bytes(&self, content: &PlannedContent) -> Result<Option<Vec<u8>>, SnapshotError> {
        match content {
            PlannedContent::Absent => Ok(None),
            PlannedContent::Merged { bytes, .. } => {
                Ok((!bytes.contains(&0)).then(|| bytes.clone()))
            }
            PlannedContent::Tree(entry) => {
                if !matches!(entry.mode.as_str(), "100644" | "100755") {
                    return Ok(None);
                }
                let bytes = self.read_blob(&entry.oid)?;
                Ok((!bytes.contains(&0)).then_some(bytes))
            }
        }
    }

    fn content_is_executable(content: &PlannedContent) -> bool {
        match content {
            PlannedContent::Absent => false,
            PlannedContent::Tree(entry) => entry.mode == "100755",
            PlannedContent::Merged { executable, .. } => *executable,
        }
    }

    fn check_cross_session_overlap(&self, entries: &[SnapshotEntry]) -> Result<(), SnapshotError> {
        let Some(index_path) = &self.index_path else {
            return Ok(());
        };
        let Some(session_dir) = index_path.parent() else {
            return Ok(());
        };
        let Some(artifacts_root) = session_dir.parent() else {
            return Ok(());
        };
        let Ok(canonical_workdir) = fs::canonicalize(&self.workdir) else {
            return Ok(());
        };
        let (Some(first), Some(last)) = (entries.first(), entries.last()) else {
            return Ok(());
        };
        let Some(last_end_time) = last.end_time else {
            return Ok(());
        };
        let own_commits: BTreeSet<&str> = entries.iter().map(|e| e.commit.as_str()).collect();
        let Ok(dirs) = fs::read_dir(artifacts_root) else {
            return Ok(());
        };
        for dir_entry in dirs.flatten() {
            let sibling_index = dir_entry.path().join("snapshots.json");
            if sibling_index == *index_path || !sibling_index.is_file() {
                continue;
            }
            let Ok(raw) = fs::read_to_string(&sibling_index) else {
                continue;
            };
            let Ok(parsed) = serde_json::from_str::<SnapshotIndexFile>(&raw) else {
                continue;
            };
            let other_workdir =
                fs::canonicalize(&parsed.workdir).unwrap_or_else(|_| parsed.workdir.clone());
            if other_workdir != canonical_workdir {
                continue;
            }
            let sibling_owner = dir_entry.file_name().to_string_lossy().into_owned();
            for other in &parsed.entries {
                if other.owner != sibling_owner || own_commits.contains(other.commit.as_str()) {
                    continue;
                }
                let other_end = other.end_time.unwrap_or(f64::INFINITY);
                if other.time < last_end_time && other_end > first.time {
                    return Err(SnapshotError::Overlap(
                        "Another session overlapped this turn in the same folder. \
                         Authorship is ambiguous; review the diff and restore individual changes \
                         in Git, or use separate worktrees for parallel work."
                            .to_string(),
                    ));
                }
            }
        }
        Ok(())
    }

    fn plan_undo(
        &self,
        guard: &SnapshotLockGuard<'_>,
        entries: &[SnapshotEntry],
    ) -> Result<(String, Vec<PlannedStep>), SnapshotError> {
        self.check_cross_session_overlap(entries)?;
        let now = self.commit_locked(guard, "before safe restore")?;

        let mut owned_set = BTreeSet::new();
        for entry in entries {
            let Some(end) = entry.end.as_deref() else {
                return Err(SnapshotError::Git(
                    "Checkpoint has no recorded turn end".to_string(),
                ));
            };
            let diff_raw = self.repo_git_str(
                guard,
                &[
                    "diff",
                    "--name-status",
                    "--no-renames",
                    "--no-ext-diff",
                    "--no-textconv",
                    "-z",
                    &entry.commit,
                    end,
                ],
            )?;
            for (_, path) in Self::parse_name_status_z(&diff_raw) {
                owned_set.insert(path);
            }
        }
        let owned: Vec<String> = owned_set.into_iter().collect();
        if owned.is_empty() {
            return Ok((now, Vec::new()));
        }

        let mut commits = BTreeSet::new();
        commits.insert(now.clone());
        for entry in entries {
            commits.insert(entry.commit.clone());
            if let Some(end) = &entry.end {
                commits.insert(end.clone());
            }
        }
        let mut trees: BTreeMap<String, HashMap<String, TreeEntry>> = BTreeMap::new();
        for commit in &commits {
            trees.insert(commit.clone(), self.tree_entries(guard, commit, &owned)?);
        }

        let first_commit = &entries[0].commit;
        let mut steps = Vec::new();
        for path in &owned {
            let current = trees[&now]
                .get(path)
                .cloned()
                .map_or(PlannedContent::Absent, PlannedContent::Tree);
            let mut result = current.clone();
            let mut kind = StepKind::Restore;
            let mut source_commit = now.clone();

            for entry in entries.iter().rev() {
                let end_sha = entry.end.as_deref().expect("checked above");
                let before = trees[&entry.commit]
                    .get(path)
                    .cloned()
                    .map_or(PlannedContent::Absent, PlannedContent::Tree);
                let after = trees[end_sha]
                    .get(path)
                    .cloned()
                    .map_or(PlannedContent::Absent, PlannedContent::Tree);
                if before == after {
                    continue;
                }
                if result == after {
                    result = before;
                    source_commit.clone_from(&entry.commit);
                    continue;
                }
                let merged = match (
                    self.text_bytes(&result)?,
                    self.text_bytes(&after)?,
                    self.text_bytes(&before)?,
                ) {
                    (Some(ours), Some(base), Some(theirs)) => {
                        merge_file_bytes(&ours, &base, &theirs)
                    }
                    _ => None,
                };
                if let Some(bytes) = merged {
                    let executable = Self::content_is_executable(&result);
                    result = PlannedContent::Merged { bytes, executable };
                    kind = StepKind::Kept;
                } else {
                    kind = StepKind::Conflict;
                    source_commit.clone_from(first_commit);
                    result = trees[first_commit]
                        .get(path)
                        .cloned()
                        .map_or(PlannedContent::Absent, PlannedContent::Tree);
                    break;
                }
            }

            let unchanged = match (&result, &current) {
                (a, b) if a == b => true,
                (PlannedContent::Merged { bytes, .. }, _) => {
                    self.text_bytes(&current)?.as_deref() == Some(bytes.as_slice())
                }
                _ => false,
            };
            if !unchanged {
                steps.push(PlannedStep {
                    path: path.clone(),
                    kind,
                    content: result,
                    source_commit,
                });
            }
        }
        Ok((now, steps))
    }

    fn check_restore_steps(&self, steps: &[PlannedStep]) -> Result<(), SnapshotError> {
        for step in steps {
            let (real_root, target) = safepath::check_within(&self.workdir, &step.path)?;
            safepath::check_no_nested_git(&real_root, &target)?;
            if let PlannedContent::Tree(entry) = &step.content {
                if entry.mode == "160000" {
                    return Err(SnapshotError::NestedGitRepo {
                        path: step.path.clone(),
                    });
                }
                if entry.mode == "120000" {
                    let blob = self.read_blob(&entry.oid)?;
                    let link_str =
                        String::from_utf8(blob).map_err(|_| SnapshotError::UnsafePath {
                            path: step.path.clone(),
                            reason: "symlink target is not valid UTF-8".to_string(),
                        })?;
                    safepath::validate_symlink_target(
                        &real_root,
                        &target,
                        Path::new(&link_str),
                        &step.path,
                    )?;
                }
            }
        }
        Ok(())
    }

    fn apply_steps(
        &self,
        guard: &SnapshotLockGuard<'_>,
        now: &str,
        steps: &[PlannedStep],
        mode: UndoMode,
    ) -> Result<(Vec<FileChange>, Vec<String>), SnapshotError> {
        let conflicts: Vec<String> = steps
            .iter()
            .filter(|step| step.kind == StepKind::Conflict)
            .map(|step| step.path.clone())
            .collect();
        if !conflicts.is_empty() && mode == UndoMode::Safe {
            return Err(SnapshotError::Conflict { paths: conflicts });
        }

        // Validate every single path BEFORE mutating anything on disk.
        self.check_restore_steps(steps)?;

        let paths: Vec<String> = steps.iter().map(|step| step.path.clone()).collect();
        let current_tree = self.tree_entries(guard, now, &paths)?;

        let mut changes = Vec::with_capacity(steps.len());
        let mut kept_human_edits = Vec::new();
        let mut by_source: BTreeMap<&str, Vec<&str>> = BTreeMap::new();

        for step in steps {
            let status = match (current_tree.contains_key(&step.path), &step.content) {
                (false, _) => FileChangeStatus::Deleted,
                (true, PlannedContent::Absent) => FileChangeStatus::Added,
                (true, PlannedContent::Tree(_) | PlannedContent::Merged { .. }) => {
                    FileChangeStatus::Modified
                }
            };
            changes.push(FileChange {
                status,
                path: step.path.clone(),
            });
            if step.kind == StepKind::Kept {
                kept_human_edits.push(step.path.clone());
            }

            match &step.content {
                PlannedContent::Absent => {
                    safepath::remove_entry(&self.workdir, &step.path)?;
                }
                PlannedContent::Merged { bytes, executable } => {
                    safepath::clear_dir_if_present(&self.workdir, &step.path)?;
                    safepath::write_bytes(&self.workdir, &step.path, bytes, *executable)?;
                }
                PlannedContent::Tree(_) => {
                    safepath::clear_dir_if_present(&self.workdir, &step.path)?;
                    by_source
                        .entry(&step.source_commit)
                        .or_default()
                        .push(&step.path);
                }
            }
        }

        for (source, source_paths) in by_source {
            for chunk in source_paths.chunks(200) {
                let mut args: Vec<OsString> = vec![
                    OsString::from("checkout"),
                    OsString::from(source),
                    OsString::from("--"),
                ];
                for path in chunk {
                    args.push(OsString::from(format!(":(literal){path}")));
                }
                self.repo_git(guard, &args)?;
            }
        }

        let mut state = self
            .runtime
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.overwritten = if conflicts.is_empty() {
            None
        } else {
            Some((now.to_string(), conflicts))
        };

        Ok((changes, kept_human_edits))
    }

    /// Undo the last turn's edits using a 3-way merge (`ours=current`,
    /// `base=turn-end`, `theirs=turn-start`), preserving concurrent human edits
    /// on non-overlapping lines and failing closed on conflicts (unless
    /// [`UndoMode::Force`]), nested `.git` repos, or escaping symlinks.
    ///
    /// # Errors
    ///
    /// Returns [`SnapshotError`] when snapshots are disabled, a merge conflict
    /// occurs in [`UndoMode::Safe`], a cross-session overlap is detected, or a
    /// path fails safety checks (nested `.git` / escaping symlink).
    pub fn undo(&self, mode: UndoMode) -> Result<UndoOutcome, SnapshotError> {
        if let Some(reason) = self.disabled_reason() {
            return Err(SnapshotError::Disabled(reason));
        }
        let guard = SnapshotLockGuard::acquire(&self.thread_lock, &self.git_dir)?;
        let entries = self.entries();
        let Some(last) = entries.last().cloned() else {
            return Ok(UndoOutcome::NothingToUndo);
        };

        if last.end.is_none() {
            if mode == UndoMode::Safe {
                return Err(SnapshotError::Git(
                    "The latest checkpoint has no recorded turn end, so authorship cannot be \
                     verified safely. Review `/diff` or run `/undo --force` to restore directly."
                        .to_string(),
                ));
            }
            // Force-restore directly to `last.commit` after running all safety checks.
            let now = self.commit_locked(&guard, "before force restore")?;
            let raw = self.repo_git_str(
                &guard,
                &[
                    "diff",
                    "--name-status",
                    "--no-renames",
                    "--no-ext-diff",
                    "--no-textconv",
                    "-z",
                    &last.commit,
                    &now,
                ],
            )?;
            let pairs = Self::parse_name_status_z(&raw);
            if pairs.is_empty() {
                self.save_entries(&entries[..entries.len() - 1])?;
                return Ok(UndoOutcome::NoChanges { label: last.label });
            }
            let paths: Vec<String> = pairs.iter().map(|(_, p)| p.clone()).collect();
            let before_tree = self.tree_entries(&guard, &last.commit, &paths)?;
            let steps: Vec<PlannedStep> = paths
                .into_iter()
                .map(|path| {
                    let content = before_tree
                        .get(&path)
                        .cloned()
                        .map_or(PlannedContent::Absent, PlannedContent::Tree);
                    PlannedStep {
                        path,
                        kind: StepKind::Restore,
                        content,
                        source_commit: last.commit.clone(),
                    }
                })
                .collect();
            let (changes, kept_human_edits) =
                self.apply_steps(&guard, &now, &steps, UndoMode::Force)?;
            self.save_entries(&entries[..entries.len() - 1])?;
            return Ok(UndoOutcome::Restored {
                label: last.label,
                changes,
                kept_human_edits,
                forced: true,
            });
        }

        let (now, steps) = self.plan_undo(&guard, std::slice::from_ref(&last))?;
        if steps.is_empty() {
            self.save_entries(&entries[..entries.len() - 1])?;
            return Ok(UndoOutcome::NoChanges { label: last.label });
        }
        let forced =
            mode == UndoMode::Force && steps.iter().any(|step| step.kind == StepKind::Conflict);
        let (changes, kept_human_edits) = self.apply_steps(&guard, &now, &steps, mode)?;
        self.save_entries(&entries[..entries.len() - 1])?;
        Ok(UndoOutcome::Restored {
            label: last.label,
            changes,
            kept_human_edits,
            forced,
        })
    }

    /// Compute the file summary and unified diff between the selected
    /// checkpoint (`LastTurn` or `All`) and the current working directory.
    /// Does not modify `snapshots.json` or the workspace `.git` repository.
    ///
    /// # Errors
    ///
    /// Returns [`SnapshotError`] if snapshots are disabled or git fails.
    pub fn diff(
        &self,
        scope: DiffScope,
        path_filter: Option<&str>,
        max_patch_bytes: usize,
    ) -> Result<Option<DiffSummary>, SnapshotError> {
        if let Some(reason) = self.disabled_reason() {
            return Err(SnapshotError::Disabled(reason));
        }
        let guard = SnapshotLockGuard::acquire(&self.thread_lock, &self.git_dir)?;
        let entries = self.entries();
        let base = match scope {
            DiffScope::LastTurn => entries.last(),
            DiffScope::All => entries.first(),
        };
        let Some(base) = base else {
            return Ok(None);
        };

        let to = self.commit_locked(&guard, "now")?;
        let trimmed_filter = path_filter
            .map(str::trim)
            .filter(|filter| !filter.is_empty());

        let build_args = |extra: &[&str]| -> Vec<OsString> {
            let mut args: Vec<OsString> = vec![OsString::from("diff")];
            args.extend(extra.iter().map(OsString::from));
            args.push(OsString::from("--no-renames"));
            args.push(OsString::from("--no-ext-diff"));
            args.push(OsString::from("--no-textconv"));
            args.push(OsString::from(&base.commit));
            args.push(OsString::from(&to));
            if let Some(filter) = trimmed_filter {
                args.push(OsString::from("--"));
                args.push(OsString::from(filter));
            }
            args
        };

        let status_raw =
            String::from_utf8_lossy(&self.repo_git(&guard, &build_args(&["--name-status", "-z"]))?)
                .into_owned();
        let status_map: HashMap<String, FileChangeStatus> = Self::parse_name_status_z(&status_raw)
            .into_iter()
            .map(|(status, path)| (path, status))
            .collect();

        let numstat_raw =
            String::from_utf8_lossy(&self.repo_git(&guard, &build_args(&["--numstat", "-z"]))?)
                .into_owned();
        let mut files = Vec::new();
        for row in numstat_raw.split('\0') {
            if row.is_empty() {
                continue;
            }
            let Some((added_str, rest)) = row.split_once('\t') else {
                continue;
            };
            let Some((deleted_str, path)) = rest.split_once('\t') else {
                continue;
            };
            if path.is_empty() {
                continue;
            }
            let binary = added_str == "-";
            let added = added_str.parse::<usize>().unwrap_or(0);
            let deleted = deleted_str.parse::<usize>().unwrap_or(0);
            let status = status_map
                .get(path)
                .copied()
                .unwrap_or(FileChangeStatus::Modified);
            files.push(DiffFileStat {
                path: path.to_string(),
                status,
                binary,
                added,
                deleted,
            });
        }

        let patch_full = if max_patch_bytes > 0 && !files.is_empty() {
            String::from_utf8_lossy(
                &self.repo_git(&guard, &build_args(&["--no-color", "--unified=3"]))?,
            )
            .into_owned()
        } else {
            String::new()
        };
        let truncated = patch_full.len() > max_patch_bytes;
        let patch = if truncated {
            let mut end = max_patch_bytes;
            while end > 0 && !patch_full.is_char_boundary(end) {
                end -= 1;
            }
            patch_full[..end].to_string()
        } else {
            patch_full
        };

        Ok(Some(DiffSummary {
            commit: base.commit.clone(),
            to,
            label: base.label.clone(),
            scope,
            total_entries: entries.len(),
            path_filter: trimmed_filter.map(str::to_string),
            files,
            patch,
            truncated,
        }))
    }
}

/// Ensures the `tools_gate` channel always releases even if a background task
/// panics or errors.
struct GateReleaseGuard(Option<watch::Sender<bool>>);

impl Drop for GateReleaseGuard {
    fn drop(&mut self) {
        if let Some(tx) = self.0.take() {
            let _ = tx.send(true);
        }
    }
}

#[derive(Default)]
struct ControllerState {
    pending_label: Option<String>,
    active_start_commit: Option<String>,
    gate: Option<watch::Receiver<bool>>,
    last_task: Option<tokio::task::JoinHandle<()>>,
}

/// Async turn-lifecycle coordinator around [`SnapshotStore`].
///
/// `start_turn_background` returns immediately so the first LLM call is never
/// delayed; `wait_for_tools_gate` gates only the first tool call of the turn;
/// `finish_turn_background` records the turn-end boundary off the UI path.
pub struct SnapshotTurnController {
    store: Arc<SnapshotStore>,
    state: Arc<Mutex<ControllerState>>,
}

impl SnapshotTurnController {
    #[must_use]
    pub fn new(store: Arc<SnapshotStore>) -> Self {
        Self {
            store,
            state: Arc::new(Mutex::new(ControllerState::default())),
        }
    }

    #[must_use]
    pub fn store(&self) -> &Arc<SnapshotStore> {
        &self.store
    }

    /// Record the human-readable label for the upcoming turn's snapshot.
    pub fn set_pending_label(&self, prompt: &str) {
        let first_line = prompt.trim().lines().next().unwrap_or_default().trim();
        let label = truncate_chars(first_line, 80);
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .pending_label = Some(label);
    }

    /// Start the turn-start snapshot concurrently on the blocking pool and arm
    /// the `tools_gate`. Returns immediately (never blocks TTFT).
    pub fn start_turn_background(&self) {
        let Ok(handle) = tokio::runtime::Handle::try_current() else {
            return;
        };
        let (tx, rx) = watch::channel(false);
        let (label, prev_task) = {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let label = state
                .pending_label
                .take()
                .unwrap_or_else(|| "turn".to_string());
            state.gate = Some(rx);
            (label, state.last_task.take())
        };
        let store = Arc::clone(&self.store);
        let state = Arc::clone(&self.state);
        let task = handle.spawn(async move {
            let _release = GateReleaseGuard(Some(tx));
            if let Some(prev) = prev_task {
                let _ = prev.await;
            }
            let commit = tokio::task::spawn_blocking(move || store.checkpoint(&label))
                .await
                .ok()
                .flatten();
            state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .active_start_commit = commit;
        });
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .last_task = Some(task);
    }

    /// Wait until the current turn's start snapshot has finished (or failed).
    /// Returns immediately when no turn-start snapshot is in flight.
    pub async fn wait_for_tools_gate(&self) {
        let rx = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .gate
            .clone();
        let Some(mut rx) = rx else {
            return;
        };
        while !*rx.borrow_and_update() {
            if rx.changed().await.is_err() {
                break;
            }
        }
    }

    /// Record the turn-end snapshot on the blocking pool without blocking the
    /// `AgentEnd` event delivery path.
    pub fn finish_turn_background(&self) {
        let Ok(handle) = tokio::runtime::Handle::try_current() else {
            return;
        };
        let prev_task = {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.gate = None;
            state.last_task.take()
        };
        let store = Arc::clone(&self.store);
        let state = Arc::clone(&self.state);
        let task = handle.spawn(async move {
            if let Some(prev) = prev_task {
                let _ = prev.await;
            }
            let start_commit = state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .active_start_commit
                .take();
            if let Some(start_commit) = start_commit {
                let _ = tokio::task::spawn_blocking(move || store.finish(&start_commit)).await;
            }
        });
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .last_task = Some(task);
    }

    /// Wait for any in-flight start or end snapshot task to settle.
    pub async fn wait_idle(&self) {
        loop {
            let task = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .last_task
                .take();
            let Some(task) = task else {
                break;
            };
            let _ = task.await;
        }
    }

    /// Run `/undo` after waiting for any in-flight snapshot task to settle.
    ///
    /// # Errors
    ///
    /// Propagates [`SnapshotError`] from [`SnapshotStore::undo`].
    pub async fn undo(&self, mode: UndoMode) -> Result<UndoOutcome, SnapshotError> {
        self.wait_idle().await;
        let store = Arc::clone(&self.store);
        tokio::task::spawn_blocking(move || store.undo(mode))
            .await
            .map_err(|error| SnapshotError::Io(format!("snapshot undo task failed: {error}")))?
    }

    /// Run `/diff` after waiting for any in-flight snapshot task to settle.
    ///
    /// # Errors
    ///
    /// Propagates [`SnapshotError`] from [`SnapshotStore::diff`].
    pub async fn diff(
        &self,
        scope: DiffScope,
        path_filter: Option<String>,
    ) -> Result<Option<DiffSummary>, SnapshotError> {
        self.wait_idle().await;
        let store = Arc::clone(&self.store);
        tokio::task::spawn_blocking(move || {
            store.diff(scope, path_filter.as_deref(), DEFAULT_DIFF_MAX_BYTES)
        })
        .await
        .map_err(|error| SnapshotError::Io(format!("snapshot diff task failed: {error}")))?
    }

    /// Return the session's recorded checkpoints after waiting for in-flight tasks.
    pub async fn list_entries(&self) -> Vec<SnapshotEntry> {
        self.wait_idle().await;
        self.store.entries()
    }
}

/// Parsed `/undo` slash-command arguments.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UndoCommand {
    Undo(UndoMode),
    List,
}

/// Parse `/undo [list|--force|-f]` arguments.
///
/// # Errors
///
/// Returns a usage message on unrecognized arguments.
pub fn parse_undo_args(args: &str) -> Result<UndoCommand, String> {
    let trimmed = args.trim();
    match trimmed {
        "" => Ok(UndoCommand::Undo(UndoMode::Safe)),
        "--force" | "-f" | "force" => Ok(UndoCommand::Undo(UndoMode::Force)),
        "list" | "status" => Ok(UndoCommand::List),
        other => Err(format!(
            "Unknown /undo option `{other}`. Usage: /undo [--force|list]"
        )),
    }
}

/// Parse `/diff [all] [path]` arguments.
#[must_use]
pub fn parse_diff_args(args: &str) -> (DiffScope, Option<String>) {
    let trimmed = args.trim();
    if trimmed.is_empty() {
        return (DiffScope::LastTurn, None);
    }
    let mut parts = trimmed.splitn(2, char::is_whitespace);
    let first = parts.next().unwrap_or_default();
    let rest = parts
        .next()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string);
    if matches!(first, "all" | "--all" | "session") {
        (DiffScope::All, rest)
    } else {
        (DiffScope::LastTurn, Some(trimmed.to_string()))
    }
}

/// Render an [`UndoOutcome`] as clean user-facing text.
#[must_use]
pub fn format_undo_outcome(outcome: &UndoOutcome) -> String {
    match outcome {
        UndoOutcome::NothingToUndo => "Nothing to undo in this session.".to_string(),
        UndoOutcome::NoChanges { label } => {
            format!("No file changes since before \"{label}\". Run /undo again to go further back.")
        }
        UndoOutcome::Restored {
            label,
            changes,
            kept_human_edits,
            forced,
        } => {
            let mut lines = Vec::new();
            let count = changes.len();
            let noun = if count == 1 { "file" } else { "files" };
            let qualifier = if *forced { " (forced)" } else { "" };
            lines.push(format!(
                "Restored {count} {noun} to before \"{label}\"{qualifier}:"
            ));
            for change in changes.iter().take(30) {
                let verb = match change.status {
                    FileChangeStatus::Added => "removed",
                    FileChangeStatus::Modified => "restored",
                    FileChangeStatus::Deleted => "recreated",
                };
                lines.push(format!("  {verb:<10} {}", change.path));
            }
            if changes.len() > 30 {
                lines.push(format!("  … {} more", changes.len() - 30));
            }
            if !kept_human_edits.is_empty() {
                let kept_list = kept_human_edits.join(", ");
                lines.push(format!(
                    "Preserved your non-overlapping edits in: {kept_list}"
                ));
            }
            lines.join("\n")
        }
    }
}

/// Render a list of recorded checkpoints for `/undo list`.
#[must_use]
pub fn format_checkpoint_list(entries: &[SnapshotEntry]) -> String {
    if entries.is_empty() {
        return "No checkpoints recorded in this session yet.".to_string();
    }
    let mut lines = Vec::with_capacity(entries.len() + 1);
    lines.push(format!(
        "{} checkpoint{} recorded (newest last):",
        entries.len(),
        if entries.len() == 1 { "" } else { "s" }
    ));
    for (idx, entry) in entries.iter().enumerate() {
        let short_sha: String = entry.commit.chars().take(7).collect();
        let state = if entry.end.is_some() {
            ""
        } else {
            " [in-progress]"
        };
        lines.push(format!(
            "  {}. {short_sha}  \"{}\"{state}",
            idx + 1,
            entry.label
        ));
    }
    lines.join("\n")
}

/// Render a [`DiffSummary`] as clean user-facing text (header, per-file stat
/// rows, and unified diff capped at [`DEFAULT_DIFF_MAX_LINES`]).
#[must_use]
pub fn format_diff_summary(summary: &DiffSummary) -> String {
    let which = match summary.scope {
        DiffScope::All if summary.total_entries > 1 => "session start",
        DiffScope::All | DiffScope::LastTurn => "last turn",
    };
    let mut since = format!("since {which}, \"{}\"", truncate_chars(&summary.label, 50));
    if summary.scope == DiffScope::LastTurn && summary.total_entries > 1 {
        since.push_str(" (/diff all: whole session)");
    }

    if summary.files.is_empty() {
        return match &summary.path_filter {
            Some(path) => format!("No file changes {since} in {path}."),
            None => format!("No file changes {since}."),
        };
    }

    let total_added: usize = summary.files.iter().map(|f| f.added).sum();
    let total_deleted: usize = summary.files.iter().map(|f| f.deleted).sum();
    let noun = if summary.files.len() == 1 {
        "file"
    } else {
        "files"
    };

    let mut out = Vec::new();
    out.push(format!(
        "{} {noun} changed {since} · +{total_added} -{total_deleted}",
        summary.files.len()
    ));
    for file in &summary.files {
        let stats = if file.binary {
            "binary".to_string()
        } else {
            format!("+{} -{}", file.added, file.deleted)
        };
        out.push(format!("  {}  {}  {stats}", file.status.code(), file.path));
    }

    if !summary.patch.is_empty() {
        out.push(String::new());
        let mut shown = 0usize;
        let mut remaining = 0usize;
        for line in summary.patch.lines() {
            if line.starts_with("index ")
                || line.starts_with("--- ")
                || line.starts_with("+++ ")
                || line.starts_with("new file mode")
                || line.starts_with("deleted file mode")
                || line.starts_with("old mode")
                || line.starts_with("new mode")
                || line.starts_with("similarity index")
            {
                continue;
            }
            if shown >= DEFAULT_DIFF_MAX_LINES {
                remaining += 1;
                continue;
            }
            if let Some(rest) = line.strip_prefix("diff --git ") {
                let display = rest.split_once(" b/").map_or(rest, |(_, rhs)| rhs);
                out.push(format!("─── {display} ───"));
                continue;
            }
            out.push(line.to_string());
            shown += 1;
        }
        if remaining > 0 || summary.truncated {
            let extra = if remaining > 0 {
                format!("{remaining} more lines")
            } else {
                "output truncated".to_string()
            };
            out.push(format!(
                "… {extra} · use `/diff <path>` to inspect one file or folder"
            ));
        }
    }

    out.join("\n")
}
