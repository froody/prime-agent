//! Private bare-style git operations for per-turn snapshots.
//!
//! Every git invocation strips ambient `GIT_*` environment variables, passes
//! `-c core.fsmonitor=false`, `-c core.quotePath=false`, and disables external
//! diff/textconv drivers so opening or snapshotting an untrusted repository
//! can never execute repository-configured commands.

use std::ffi::{OsStr, OsString};
use std::fs::{self, File, OpenOptions};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{MutexGuard, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};

use super::SnapshotError;

/// Maximum wall time for one snapshot git invocation.
pub const TIMEOUT: Duration = Duration::from_secs(30);

/// Files larger than 1 MiB are permanently excluded from the private snapshot store.
pub const MAX_FILE_BYTES: u64 = 1024 * 1024;

/// Heavy dependency/build/cache paths excluded on private snapshot repo initialization.
pub const ALWAYS_LEFT_OUT: &[&str] = &[
    "node_modules/",
    ".venv/",
    "venv/",
    "target/",
    "__pycache__/",
    "*.pyc",
    ".mypy_cache/",
    ".pytest_cache/",
    ".ruff_cache/",
    ".tox/",
    ".DS_Store",
];

/// Safe git flags passed to every git subprocess.
const SAFE_GIT_FLAGS: &[&str] = &[
    "-c",
    "core.fsmonitor=false",
    "-c",
    "core.quotePath=false",
    "-c",
    "diff.external=",
    "-c",
    "diff.mnemonicPrefix=false",
];

/// Ephemeral commit identity for the private snapshot repo (never the workspace repo).
const SNAPSHOT_IDENTITY: &[&str] = &[
    "-c",
    "user.name=prime-agent",
    "-c",
    "user.email=prime-agent@localhost",
    "-c",
    "commit.gpgsign=false",
];

/// Captured stdout, stderr, and exit code from a bounded git subprocess.
pub(crate) struct GitOutput {
    pub(crate) status_code: Option<i32>,
    pub(crate) success: bool,
    pub(crate) stdout: Vec<u8>,
    pub(crate) stderr: Vec<u8>,
}

/// Exclusive thread + cross-process lock guard over one private snapshot repo.
pub(crate) struct SnapshotLockGuard<'a> {
    _thread_guard: MutexGuard<'a, ()>,
    _lock_file: File,
    git_dir: PathBuf,
}

impl<'a> SnapshotLockGuard<'a> {
    pub(crate) fn acquire(
        thread_lock: &'a std::sync::Mutex<()>,
        git_dir: &Path,
    ) -> Result<Self, SnapshotError> {
        let thread_guard = thread_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        fs::create_dir_all(git_dir).map_err(|error| {
            SnapshotError::Io(format!(
                "cannot create snapshot store {}: {error}",
                git_dir.display()
            ))
        })?;
        let lock_path = git_dir.join("snapshots.lock");
        let mut open = OpenOptions::new();
        open.create(true).read(true).write(true).truncate(false);
        crate::platform::perms::set_private_mode(&mut open);
        let lock_file = open.open(&lock_path).map_err(|error| {
            SnapshotError::Io(format!(
                "cannot open snapshot lock {}: {error}",
                lock_path.display()
            ))
        })?;
        crate::platform::lock_exclusive(&lock_file).map_err(|error| {
            SnapshotError::Io(format!(
                "cannot lock snapshot store {}: {error}",
                lock_path.display()
            ))
        })?;
        let guard = Self {
            _thread_guard: thread_guard,
            _lock_file: lock_file,
            git_dir: git_dir.to_path_buf(),
        };
        guard.clear_stale_index_lock();
        Ok(guard)
    }

    pub(crate) fn clear_stale_index_lock(&self) {
        let _ = fs::remove_file(self.git_dir.join("index.lock"));
    }
}

/// Compute the private bare-style snapshot git directory for `workdir` under `agent_dir/snapshots/`.
#[must_use]
pub fn store_dir_for(agent_dir: &Path, workdir: &Path) -> PathBuf {
    let canonical = fs::canonicalize(workdir).unwrap_or_else(|_| workdir.to_path_buf());
    let canonical_str = canonical.to_string_lossy();
    let hash_full = hex::encode(Sha256::digest(canonical_str.as_bytes()));
    let hash = &hash_full[..16];
    let raw_name = canonical
        .file_name()
        .and_then(OsStr::to_str)
        .filter(|name| !name.is_empty())
        .unwrap_or("root");
    let sanitized: String = raw_name
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.') {
                ch
            } else {
                '_'
            }
        })
        .collect();
    let name = if sanitized.is_empty() || sanitized == "." || sanitized == ".." {
        "root"
    } else {
        sanitized.as_str()
    };
    agent_dir.join("snapshots").join(format!("{name}-{hash}"))
}

/// Detect whether `folder` lives on a case-insensitive filesystem (e.g. macOS APFS/HFS+ or WSL).
#[must_use]
pub(crate) fn ignores_case(folder: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;

        let mut candidates: Vec<PathBuf> = fs::read_dir(folder)
            .into_iter()
            .flatten()
            .filter_map(Result::ok)
            .take(200)
            .map(|entry| entry.path())
            .collect();
        candidates.push(folder.to_path_buf());

        for path in candidates {
            let Some(name) = path.file_name().and_then(OsStr::to_str) else {
                continue;
            };
            let swapped: String = name
                .chars()
                .map(|ch| {
                    if ch.is_ascii_lowercase() {
                        ch.to_ascii_uppercase()
                    } else if ch.is_ascii_uppercase() {
                        ch.to_ascii_lowercase()
                    } else {
                        ch
                    }
                })
                .collect();
            if swapped == name {
                continue;
            }
            let Ok(own) = fs::symlink_metadata(&path) else {
                continue;
            };
            let Ok(other) = fs::symlink_metadata(path.with_file_name(swapped)) else {
                return false;
            };
            return own.dev() == other.dev() && own.ino() == other.ino();
        }
        false
    }
    #[cfg(not(unix))]
    {
        let _ = folder;
        true
    }
}

/// Escape a relative path into a gitignore literal pattern matching only that path.
#[must_use]
pub(crate) fn escape_gitignore_literal(path: &str) -> String {
    let mut out = String::with_capacity(path.len() + 4);
    for ch in path.chars() {
        if matches!(ch, '*' | '?' | '[' | ']' | '\\' | '!' | '#') {
            out.push('\\');
        }
        out.push(ch);
    }
    if out.ends_with(' ') {
        out.pop();
        out.push_str("\\ ");
    }
    out
}

/// Run a git command with safe flags, stripped `GIT_*` env vars, and a hard timeout.
pub(crate) fn run_git_raw<I, S>(
    cwd: &Path,
    args: I,
    timeout: Duration,
) -> Result<GitOutput, SnapshotError>
where
    I: IntoIterator<Item = S>,
    S: AsRef<OsStr>,
{
    let mut cmd = Command::new(crate::session::manager::git_binary());
    cmd.current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for (key, _) in std::env::vars_os() {
        if key.to_string_lossy().starts_with("GIT_") {
            cmd.env_remove(key);
        }
    }
    cmd.args(SAFE_GIT_FLAGS);
    cmd.args(args);

    let mut child = cmd.spawn().map_err(|error| {
        if error.kind() == std::io::ErrorKind::NotFound {
            SnapshotError::GitNotInstalled
        } else {
            SnapshotError::Io(format!("failed to spawn git: {error}"))
        }
    })?;

    let mut stdout_pipe = child.stdout.take();
    let mut stderr_pipe = child.stderr.take();

    let stdout_thread = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut pipe) = stdout_pipe {
            let _ = pipe.read_to_end(&mut buf);
        }
        buf
    });
    let stderr_thread = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut pipe) = stderr_pipe {
            let _ = pipe.read_to_end(&mut buf);
        }
        buf
    });

    let deadline = Instant::now() + timeout;
    let mut poll_ms = 5u64;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                let now = Instant::now();
                if now >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = stdout_thread.join();
                    let _ = stderr_thread.join();
                    return Err(SnapshotError::Timeout(format!(
                        "snapshot took longer than {}s (too many files?)",
                        timeout.as_secs()
                    )));
                }
                let remaining = deadline.saturating_duration_since(now);
                thread::sleep(Duration::from_millis(poll_ms).min(remaining));
                poll_ms = (poll_ms * 2).min(25);
            }
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(SnapshotError::Io(format!("failed waiting on git: {error}")));
            }
        }
    };

    let stdout = stdout_thread.join().unwrap_or_default();
    let stderr = stderr_thread.join().unwrap_or_default();

    Ok(GitOutput {
        status_code: status.code(),
        success: status.success(),
        stdout,
        stderr,
    })
}

/// Run a git command targeting the private snapshot repo (`--git-dir` + `--work-tree`).
pub(crate) fn run_repo_git(
    guard: &SnapshotLockGuard<'_>,
    git_dir: &Path,
    workdir: &Path,
    ignore_case: &OnceLock<bool>,
    args: &[OsString],
    timeout: Duration,
) -> Result<Vec<u8>, SnapshotError> {
    let mut full_args: Vec<OsString> = Vec::with_capacity(args.len() + 10);
    if *ignore_case.get_or_init(|| ignores_case(workdir)) {
        full_args.push(OsString::from("-c"));
        full_args.push(OsString::from("core.ignorecase=true"));
    }
    let mut git_dir_arg = OsString::from("--git-dir=");
    git_dir_arg.push(git_dir.as_os_str());
    let mut work_tree_arg = OsString::from("--work-tree=");
    work_tree_arg.push(workdir.as_os_str());
    full_args.push(git_dir_arg);
    full_args.push(work_tree_arg);
    full_args.extend(SNAPSHOT_IDENTITY.iter().map(OsString::from));
    full_args.extend(args.iter().cloned());

    let output = match run_git_raw(workdir, &full_args, timeout) {
        Ok(output) => output,
        Err(SnapshotError::Timeout(message)) => {
            guard.clear_stale_index_lock();
            return Err(SnapshotError::Timeout(message));
        }
        Err(other) => return Err(other),
    };
    if !output.success {
        let raw = if output.stderr.is_empty() {
            String::from_utf8_lossy(&output.stdout)
        } else {
            String::from_utf8_lossy(&output.stderr)
        };
        let snippet: String = raw.trim().chars().take(500).collect();
        return Err(SnapshotError::Git(snippet));
    }
    Ok(output.stdout)
}

/// Borrow the workspace git repository's object store via `objects/info/alternates`
/// (read-only: never mutates the workspace `.git`, index, or branches).
pub(crate) fn borrow_objects(git_dir: &Path, workdir: &Path) {
    let Ok(output) = run_git_raw(workdir, ["rev-parse", "--git-common-dir"], TIMEOUT) else {
        return;
    };
    if !output.success {
        return;
    }
    let common = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if common.is_empty() {
        return;
    }
    let candidate = workdir.join(&common).join("objects");
    let Ok(objects) = fs::canonicalize(&candidate) else {
        return;
    };
    if !objects.is_dir() {
        return;
    }
    let own_objects =
        fs::canonicalize(git_dir.join("objects")).unwrap_or_else(|_| git_dir.join("objects"));
    if objects == own_objects {
        return;
    }
    let info_dir = git_dir.join("objects").join("info");
    if fs::create_dir_all(&info_dir).is_ok() {
        let _ = fs::write(
            info_dir.join("alternates"),
            format!("{}\n", objects.to_string_lossy()),
        );
    }
}

/// Return true if a nested repository directory at `workdir/rel` has at least one commit.
pub(crate) fn nested_repo_has_commit(workdir: &Path, rel: &str) -> bool {
    let nested_dir = workdir.join(rel);
    run_git_raw(
        &nested_dir,
        ["rev-parse", "--verify", "-q", "HEAD"],
        TIMEOUT,
    )
    .is_ok_and(|output| output.success)
}

/// RAII temp directory cleaned up on drop.
struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Run a 3-way merge via `git merge-file -p <ours> <base> <theirs>`.
/// Returns `Some(merged_bytes)` on clean merge (exit code 0), `None` on conflict or error.
pub(crate) fn merge_file_bytes(ours: &[u8], base: &[u8], theirs: &[u8]) -> Option<Vec<u8>> {
    let tmp_dir = std::env::temp_dir().join(format!("pa-snapshot-merge-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(&tmp_dir).ok()?;
    let _cleanup = TempDirGuard(tmp_dir.clone());

    let current_path = tmp_dir.join("current");
    let turn_end_path = tmp_dir.join("turn-end");
    let turn_start_path = tmp_dir.join("turn-start");

    fs::write(&current_path, ours).ok()?;
    fs::write(&turn_end_path, base).ok()?;
    fs::write(&turn_start_path, theirs).ok()?;

    let args: Vec<OsString> = vec![
        OsString::from("merge-file"),
        OsString::from("-p"),
        current_path.into_os_string(),
        turn_end_path.into_os_string(),
        turn_start_path.into_os_string(),
    ];
    let output = run_git_raw(&tmp_dir, &args, TIMEOUT).ok()?;
    (output.status_code == Some(0)).then_some(output.stdout)
}
