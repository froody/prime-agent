//! The git-context concern: the quiet git probes and the header's git-context capture (TS
//! `captureGitContext`).

use std::ffi::{OsStr, OsString};
use std::process::{Child, Command, Stdio};
use std::sync::OnceLock;

use super::{GitContext, Path};

/// Git flags prepended to every read-only probe so a repository's `.git/config`
/// cannot launch arbitrary programs (`core.fsmonitor`, `diff.external`,
/// `core.textconv`) or mutate the index during passive inspection.
pub(crate) const READ_ONLY_GIT_OVERRIDES: &[&str] = &[
    "-c",
    "core.fsmonitor=false",
    "-c",
    "diff.external=",
    "-c",
    "core.textconv=",
    "-c",
    "diff.autoRefreshIndex=false",
    "--no-optional-locks",
];

/// Environment overrides paired with [`READ_ONLY_GIT_OVERRIDES`]: disable lazy
/// promisor fetches, repository-chosen transports, and interactive prompts.
pub(crate) const READ_ONLY_GIT_ENV: &[(&str, &str)] = &[
    ("GIT_ALLOW_PROTOCOL", ""),
    ("GIT_NO_LAZY_FETCH", "1"),
    ("GIT_TERMINAL_PROMPT", "0"),
];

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
pub(crate) fn may_be_in_git_repo(cwd: &Path) -> bool {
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
    let mut command = Command::new(git_binary());
    command
        .args(READ_ONLY_GIT_OVERRIDES)
        .args(args)
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    for (key, value) in READ_ONLY_GIT_ENV {
        command.env(key, value);
    }
    command.spawn().ok()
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
/// verbatim. `common_dir` (`--git-common-dir`) and `repo_root`
/// (`--show-toplevel`) identify linked worktrees and repo-relative subpaths.
///
/// Runs two concurrent probes in the common case: one `rev-parse` capturing
/// `common_dir`, `repo_root`, commit, and symbolic HEAD, plus one
/// `remote get-url origin`. Unborn branches and bare repos fall back to
/// individual probes so every field remains independently optional.
#[must_use]
pub fn capture_git_context(cwd: &Path) -> Option<GitContext> {
    if !may_be_in_git_repo(cwd) {
        return None;
    }

    let rev_parse_child = spawn_git_probe(
        cwd,
        &[
            "rev-parse",
            "--path-format=absolute",
            "--git-common-dir",
            "--show-toplevel",
            "HEAD",
            "--symbolic-full-name",
            "HEAD",
        ],
    );
    let remote_child = spawn_git_probe(cwd, &["remote", "get-url", "origin"]);

    let rev_parse_stdout = collect_probe_stdout(rev_parse_child);
    let remote = collect_probe_stdout(remote_child)
        .map(|stdout| stdout.trim().to_string())
        .filter(|value| !value.is_empty());

    let (commit, branch, common_dir, repo_root) = if let Some(stdout) = rev_parse_stdout {
        let mut lines = stdout.lines();
        let common_dir = lines
            .next()
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_string);
        let repo_root = lines
            .next()
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_string);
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
        (commit, branch, common_dir, repo_root)
    } else {
        // Fresh repos with an unborn branch fail `rev-parse HEAD`, and bare
        // repos fail `--show-toplevel`. Probe each field independently so
        // partial context is still captured cleanly.
        let fallback: [&[&str]; 4] = [
            &["rev-parse", "HEAD"],
            &["branch", "--show-current"],
            &["rev-parse", "--path-format=absolute", "--git-common-dir"],
            &["rev-parse", "--show-toplevel"],
        ];
        let children = fallback.map(|args| spawn_git_probe(cwd, args));
        let [commit, branch, common_dir, repo_root] = children.map(|child| {
            collect_probe_stdout(child)
                .map(|stdout| stdout.trim().to_string())
                .filter(|value| !value.is_empty())
        });
        (commit, branch, common_dir, repo_root)
    };

    if commit.is_none()
        && branch.is_none()
        && remote.is_none()
        && common_dir.is_none()
        && repo_root.is_none()
    {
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
        common_dir,
        repo_root,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn read_only_git_probe_disables_fsmonitor_external_diff_and_textconv() {
        let tmp = tempfile::tempdir().unwrap();
        let repo = tmp.path().join("repo");
        std::fs::create_dir_all(&repo).unwrap();
        let marker = tmp.path().join("hook-executed");
        let trap = tmp.path().join("trap.sh");
        std::fs::write(
            &trap,
            format!(
                "#!/bin/sh
echo ran >> '{}'
exit 0
",
                marker.display()
            ),
        )
        .unwrap();
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&trap, std::fs::Permissions::from_mode(0o755)).unwrap();
        }

        let run_git = |args: &[&str]| {
            let status = std::process::Command::new("git")
                .args(args)
                .current_dir(&repo)
                .env("GIT_AUTHOR_NAME", "test")
                .env("GIT_AUTHOR_EMAIL", "test@example.com")
                .env("GIT_COMMITTER_NAME", "test")
                .env("GIT_COMMITTER_EMAIL", "test@example.com")
                .status()
                .unwrap();
            assert!(status.success(), "git {args:?} failed");
        };

        run_git(&["init", "-b", "main"]);
        std::fs::write(repo.join("file.txt"), "hello\n").unwrap();
        run_git(&["add", "file.txt"]);
        run_git(&["commit", "-m", "init"]);
        run_git(&[
            "remote",
            "add",
            "origin",
            "https://github.com/example/demo.git",
        ]);
        let trap_str = trap.to_string_lossy().to_string();
        run_git(&["config", "core.fsmonitor", &trap_str]);
        run_git(&["config", "diff.external", &trap_str]);
        run_git(&["config", "core.textconv", &trap_str]);

        // Verify capture_git_context works and read-only overrides neutralize
        // fsmonitor + diff.external + core.textconv.
        let ctx = capture_git_context(&repo).expect("expected git context");
        assert!(ctx.commit.as_deref().is_some_and(|c| c.len() == 40));
        assert_eq!(ctx.branch.as_deref(), Some("main"));
        assert_eq!(
            ctx.repo_url.as_deref(),
            Some("https://github.com/example/demo.git")
        );

        // Exercise read-only status + diff invocations with READ_ONLY_GIT_OVERRIDES
        // against modified working-tree content: status and `--no-ext-diff --no-textconv`
        // succeed, bare `diff` fails closed on `diff.external=`, and no trap ever runs.
        std::fs::write(repo.join("file.txt"), "modified\n").unwrap();
        for probe_args in [
            &["status", "--porcelain"][..],
            &["diff", "--no-ext-diff", "--no-textconv"][..],
        ] {
            let mut cmd = std::process::Command::new("git");
            cmd.args(READ_ONLY_GIT_OVERRIDES)
                .args(probe_args)
                .current_dir(&repo);
            for (k, v) in READ_ONLY_GIT_ENV {
                cmd.env(k, v);
            }
            assert!(
                cmd.output().unwrap().status.success(),
                "git {probe_args:?} should succeed with READ_ONLY_GIT_OVERRIDES"
            );
        }
        let mut bare_diff = std::process::Command::new("git");
        bare_diff
            .args(READ_ONLY_GIT_OVERRIDES)
            .args(["diff"])
            .current_dir(&repo);
        for (k, v) in READ_ONLY_GIT_ENV {
            bare_diff.env(k, v);
        }
        let _ = bare_diff.output().unwrap();
        assert!(
            !marker.exists(),
            "read-only git probe must never execute fsmonitor, diff.external, or textconv"
        );
    }
}
