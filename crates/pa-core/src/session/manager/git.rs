//! The git-context concern: the quiet git probes and the header's git-context capture (TS
//! `captureGitContext`).

use std::ffi::{OsStr, OsString};
use std::process::{Child, Command, Stdio};
use std::sync::OnceLock;

use super::{GitContext, Path};

/// Resolve the real `git` binary once per process.
///
/// On macOS, `/usr/bin/git` is an `xcrun` trampoline that adds tens of milliseconds to every spawn.
/// When `PATH` resolves to `/usr/bin/git`, probe the direct Xcode / Command Line Tools binaries
/// before falling back to `"git"`.
pub(crate) fn git_binary() -> &'static OsStr {
    static GIT_BIN: OnceLock<OsString> = OnceLock::new();
    GIT_BIN.get_or_init(resolve_git_binary).as_os_str()
}

fn resolve_git_binary() -> OsString {
    #[cfg(target_os = "macos")]
    {
        use std::os::unix::fs::PermissionsExt;
        use std::path::PathBuf;

        let is_executable = |path: &Path| {
            std::fs::metadata(path)
                .is_ok_and(|meta| meta.is_file() && (meta.permissions().mode() & 0o111 != 0))
        };

        if let Some(found) = std::env::var_os("PATH").and_then(|path_var| {
            std::env::split_paths(&path_var)
                .map(|dir| dir.join("git"))
                .find(|candidate| is_executable(candidate))
        }) {
            if found != Path::new("/usr/bin/git") {
                return found.into_os_string();
            }
            let dev_dir_git = std::env::var_os("DEVELOPER_DIR")
                .filter(|dir| !dir.is_empty())
                .map(|dir| PathBuf::from(dir).join("usr/bin/git"));
            let candidates = [
                dev_dir_git,
                Some(PathBuf::from(
                    "/Applications/Xcode.app/Contents/Developer/usr/bin/git",
                )),
                Some(PathBuf::from(
                    "/Library/Developer/CommandLineTools/usr/bin/git",
                )),
            ];
            if let Some(direct) = candidates
                .into_iter()
                .flatten()
                .find(|candidate| is_executable(candidate))
            {
                return direct.into_os_string();
            }
            return found.into_os_string();
        }
    }
    OsString::from("git")
}

/// Fast-path non-git directories in pure Rust so tempdir sessions skip spawning `git` entirely.
fn may_be_in_git_repo(cwd: &Path) -> bool {
    if std::env::var_os("GIT_DIR").is_some_and(|value| !value.is_empty())
        || std::env::var_os("GIT_WORK_TREE").is_some_and(|value| !value.is_empty())
    {
        return true;
    }
    let Ok(resolved) = std::fs::canonicalize(cwd) else {
        return cwd.exists();
    };
    resolved.ancestors().any(|dir| {
        dir.join(".git").exists() || (dir.join("HEAD").is_file() && dir.join("objects").is_dir())
    })
}

fn spawn_git_probe(cwd: &Path, args: &[&str]) -> Option<Child> {
    Command::new(git_binary())
        .arg("--no-optional-locks")
        .args(args)
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()
}

fn collect_probe_stdout(child: Option<Child>) -> Option<String> {
    child?
        .wait_with_output()
        .ok()
        .filter(|output| output.status.success())
        .and_then(|output| String::from_utf8(output.stdout).ok())
}

/// Capture git context for the header (best effort; None outside a repo).
///
/// Contract (TS `captureGitContext`): every field is independently optional;
/// the context exists when at least one probe succeeds. `branch` is
/// `--show-current` semantics, so a detached HEAD yields no branch. The remote
/// URL is normalized through the git-source parser when it parses, else kept
/// verbatim.
///
/// Runs two concurrent probes in the common case: one `rev-parse` capturing
/// commit + symbolic HEAD (structured so future `--git-common-dir` /
/// `--show-toplevel` flags join the same spawn) and one `remote get-url origin`.
/// Unborn branches (where `rev-parse HEAD` fails) fall back to
/// `branch --show-current`.
#[must_use]
pub fn capture_git_context(cwd: &Path) -> Option<GitContext> {
    if !may_be_in_git_repo(cwd) {
        return None;
    }

    // Spawn both probes before waiting on either. Future repo-identity flags
    // (e.g. `--path-format=absolute --git-common-dir --show-toplevel`) prepend
    // before `HEAD` in the same `rev-parse` invocation at zero extra spawns.
    let head_child = spawn_git_probe(cwd, &["rev-parse", "HEAD", "--symbolic-full-name", "HEAD"]);
    let remote_child = spawn_git_probe(cwd, &["remote", "get-url", "origin"]);

    let head_stdout = collect_probe_stdout(head_child);
    let remote = collect_probe_stdout(remote_child)
        .map(|stdout| stdout.trim().to_string())
        .filter(|value| !value.is_empty());

    let (commit, branch) = if let Some(stdout) = head_stdout {
        let mut lines = stdout.lines();
        let commit = lines
            .next()
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_string);
        let branch = lines
            .next()
            .map(str::trim)
            .and_then(|value| value.strip_prefix("refs/heads/"))
            .filter(|value| !value.is_empty())
            .map(str::to_string);
        (commit, branch)
    } else {
        // Fresh repos with an unborn branch fail `rev-parse HEAD`; probe the
        // branch name directly while preserving detached-HEAD semantics.
        let branch = collect_probe_stdout(spawn_git_probe(cwd, &["branch", "--show-current"]))
            .map(|stdout| stdout.trim().to_string())
            .filter(|value| !value.is_empty());
        (None, branch)
    };

    if commit.is_none() && branch.is_none() && remote.is_none() {
        return None;
    }
    Some(GitContext {
        repo_url: remote.map(|url| {
            crate::packages::parse_git_url(&url)
                .map(|source| source.repo)
                .unwrap_or(url)
        }),
        commit,
        branch,
    })
}
