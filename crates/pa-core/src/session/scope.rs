//! Optional directory-scoped session history: directory git identity probing,
//! global `sessionScope` setting parsing and precedence resolution, cycle
//! ladder construction, and [`SessionScopeMatcher`].

use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::str::FromStr;

use pa_types::session::GitContext;
use pa_types::session_scope::{
    normalize_path_str, normalize_repo_url, path_is_within, paths_equal, relpath_under,
    repo_spec_matches, SessionScopeFilter, SessionScopeGroupMember, SessionScopeLadder,
};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::manager::{git_binary, may_be_in_git_repo, READ_ONLY_GIT_ENV, READ_ONLY_GIT_OVERRIDES};

/// Resolved git repository identity for a single working directory.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DirGitIdentity {
    /// Normalized `<host>/<path>` derived from `remote.origin.url`, when set.
    pub repo_id: Option<String>,
    /// Absolute `--git-common-dir`, shared across all linked worktrees of one clone.
    pub common_dir: Option<String>,
    /// Absolute `--show-toplevel` worktree root.
    pub repo_root: Option<String>,
    /// Normalized forward-slash path of `cwd` relative to `repo_root` (`""` at root).
    pub relpath: Option<String>,
}

impl DirGitIdentity {
    /// True when the probed directory belongs to a git repository.
    #[must_use]
    pub fn is_git(&self) -> bool {
        self.repo_id.is_some() || self.common_dir.is_some() || self.repo_root.is_some()
    }

    /// Merge this directory identity into an existing (possibly legacy) header
    /// [`GitContext`], filling only missing fields so recorded `repo_url`
    /// survives even if a worktree's remote changed or disappeared.
    #[must_use]
    pub fn enrich_git_context(&self, existing: Option<&GitContext>) -> Option<GitContext> {
        let mut ctx = existing.cloned().unwrap_or_default();
        if ctx.repo_url.is_none() {
            ctx.repo_url.clone_from(&self.repo_id);
        }
        if ctx.common_dir.is_none() {
            ctx.common_dir.clone_from(&self.common_dir);
        }
        if ctx.repo_root.is_none() {
            ctx.repo_root.clone_from(&self.repo_root);
        }
        let has_any = ctx.repo_url.is_some()
            || ctx.commit.is_some()
            || ctx.branch.is_some()
            || ctx.common_dir.is_some()
            || ctx.repo_root.is_some();
        has_any.then_some(ctx)
    }
}

/// Probe `cwd` concurrently for its git identity (`origin` URL, `--git-common-dir`,
/// and `--show-toplevel`). Returns an empty [`DirGitIdentity`] outside git or
/// when `cwd` does not exist.
#[must_use]
pub fn resolve_dir_identity(cwd: &Path) -> DirGitIdentity {
    if !cwd.is_dir() || !may_be_in_git_repo(cwd) {
        return DirGitIdentity::default();
    }
    let probes: [&[&str]; 3] = [
        &["remote", "get-url", "origin"],
        &["rev-parse", "--path-format=absolute", "--git-common-dir"],
        &["rev-parse", "--show-toplevel"],
    ];
    let children = probes.map(|args| {
        let mut command = std::process::Command::new(git_binary());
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
    });
    let [remote, common_dir, repo_root] = children.map(|child| {
        child?
            .wait_with_output()
            .ok()
            .filter(|output| output.status.success())
            .and_then(|output| String::from_utf8(output.stdout).ok())
            .map(|stdout| stdout.trim().to_string())
            .filter(|value| !value.is_empty())
    });
    let repo_id = remote.as_deref().and_then(normalize_repo_url);
    let canonical_cwd = std::fs::canonicalize(cwd)
        .unwrap_or_else(|_| std::path::absolute(cwd).unwrap_or_else(|_| cwd.to_path_buf()));
    let cwd_str = canonical_cwd.to_string_lossy();
    let relpath = repo_root
        .as_deref()
        .and_then(|root| relpath_under(&cwd_str, root));
    DirGitIdentity {
        repo_id,
        common_dir: common_dir.map(|d| normalize_path_str(&d)),
        repo_root: repo_root.map(|r| normalize_path_str(&r)),
        relpath,
    }
}

/// Configured session-scope mode (`"all"`, `"dir"`, `"subpath"`, `"repo"`, or
/// `"group:<name>"`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum SessionScopeMode {
    #[default]
    All,
    Group(String),
    Repo,
    Subpath,
    Dir,
}

impl SessionScopeMode {
    /// Wire/settings string form (`"all"`, `"dir"`, `"subpath"`, `"repo"`, or
    /// `"group:<name>"`).
    #[must_use]
    pub fn as_setting_str(&self) -> String {
        match self {
            Self::All => "all".to_string(),
            Self::Dir => "dir".to_string(),
            Self::Subpath => "subpath".to_string(),
            Self::Repo => "repo".to_string(),
            Self::Group(name) => format!("group:{name}"),
        }
    }
}

impl fmt::Display for SessionScopeMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.as_setting_str())
    }
}

impl FromStr for SessionScopeMode {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim() {
            "all" => Ok(Self::All),
            "dir" => Ok(Self::Dir),
            "subpath" => Ok(Self::Subpath),
            "repo" => Ok(Self::Repo),
            other => {
                if let Some(name) = other.strip_prefix("group:") {
                    let name = name.trim();
                    if !name.is_empty() {
                        return Ok(Self::Group(name.to_string()));
                    }
                }
                Err(format!(
                    "Unknown session scope '{value}': expected all, dir, subpath, repo, or group:<name>"
                ))
            }
        }
    }
}

impl Serialize for SessionScopeMode {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.as_setting_str())
    }
}

impl<'de> Deserialize<'de> for SessionScopeMode {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = String::deserialize(deserializer)?;
        raw.parse().map_err(serde::de::Error::custom)
    }
}

/// Power-user `sessionScope` configuration object with per-path/repo overrides
/// and named multi-repo workspace groups.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionScopeConfig {
    #[serde(default)]
    pub default: SessionScopeMode,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub overrides: BTreeMap<String, SessionScopeMode>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub groups: BTreeMap<String, Vec<String>>,
}

/// Global `sessionScope` setting: either a string shorthand (`"all"`, `"repo"`,
/// `"subpath"`, `"dir"`) or a structured [`SessionScopeConfig`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum SessionScopeSetting {
    Mode(SessionScopeMode),
    Config(SessionScopeConfig),
}

impl Default for SessionScopeSetting {
    fn default() -> Self {
        Self::Mode(SessionScopeMode::All)
    }
}

impl SessionScopeSetting {
    /// The top-level default mode (independent of any path/repo overrides).
    #[must_use]
    pub fn default_mode(&self) -> &SessionScopeMode {
        match self {
            Self::Mode(mode) => mode,
            Self::Config(config) => &config.default,
        }
    }

    /// Resolve which [`SessionScopeMode`] applies for `(cwd, identity)`.
    ///
    /// Override precedence:
    /// 1. Exact path match
    /// 2. Longest path prefix match
    /// 3. `repo:<id>/<subpath>` (longest subpath match)
    /// 4. `repo:<id>`
    /// 5. `default`
    #[must_use]
    pub fn resolve_mode(&self, cwd: &Path, identity: &DirGitIdentity) -> SessionScopeMode {
        match self {
            Self::Mode(mode) => mode.clone(),
            Self::Config(config) => {
                let cwd_str = normalized_abs_str(cwd);
                let mut exact_path: Option<SessionScopeMode> = None;
                let mut best_prefix: Option<(usize, SessionScopeMode)> = None;
                let mut best_repo_subpath: Option<(usize, SessionScopeMode)> = None;
                let mut repo_match: Option<SessionScopeMode> = None;

                for (key, mode) in &config.overrides {
                    if let Some(spec) = key.strip_prefix("repo:") {
                        if let Some(repo_id) = identity.repo_id.as_deref() {
                            if let Some(subpath_len) =
                                repo_spec_matches(repo_id, identity.relpath.as_deref(), spec)
                            {
                                if subpath_len > 0 {
                                    if best_repo_subpath
                                        .as_ref()
                                        .is_none_or(|(len, _)| subpath_len > *len)
                                    {
                                        best_repo_subpath = Some((subpath_len, mode.clone()));
                                    }
                                } else if repo_match.is_none() {
                                    repo_match = Some(mode.clone());
                                }
                            }
                        }
                    } else {
                        let expanded = expand_path_key(key);
                        if paths_equal(&cwd_str, &expanded) {
                            exact_path = Some(mode.clone());
                        } else if path_is_within(&cwd_str, &expanded) {
                            let prefix_len = expanded.len();
                            if best_prefix
                                .as_ref()
                                .is_none_or(|(len, _)| prefix_len > *len)
                            {
                                best_prefix = Some((prefix_len, mode.clone()));
                            }
                        }
                    }
                }

                exact_path
                    .or_else(|| best_prefix.map(|(_, mode)| mode))
                    .or_else(|| best_repo_subpath.map(|(_, mode)| mode))
                    .or(repo_match)
                    .unwrap_or_else(|| config.default.clone())
            }
        }
    }

    fn group_members(&self, name: &str) -> Option<Vec<SessionScopeGroupMember>> {
        let Self::Config(config) = self else {
            return None;
        };
        let raw_members = config.groups.get(name)?;
        Some(
            raw_members
                .iter()
                .map(|entry| parse_group_member(entry))
                .collect(),
        )
    }

    fn matching_groups(
        &self,
        cwd: &Path,
        identity: &DirGitIdentity,
    ) -> Vec<(String, Vec<SessionScopeGroupMember>)> {
        let Self::Config(config) = self else {
            return Vec::new();
        };
        let cwd_str = normalized_abs_str(cwd);
        let git_ctx = identity.enrich_git_context(None);
        let mut matched = Vec::new();
        for (name, raw_members) in &config.groups {
            let members: Vec<SessionScopeGroupMember> = raw_members
                .iter()
                .map(|entry| parse_group_member(entry))
                .collect();
            let filter = SessionScopeFilter::Group {
                name: name.clone(),
                members: members.clone(),
            };
            if filter.matches(&cwd_str, git_ctx.as_ref()) {
                matched.push((name.clone(), members));
            }
        }
        matched
    }
}

fn parse_group_member(entry: &str) -> SessionScopeGroupMember {
    if let Some(spec) = entry.trim().strip_prefix("repo:") {
        SessionScopeGroupMember::Repo {
            spec: spec.trim().to_string(),
        }
    } else {
        SessionScopeGroupMember::Path {
            path: expand_path_key(entry),
        }
    }
}

fn expand_path_key(raw: &str) -> String {
    let trimmed = raw.trim();
    let expanded = if trimmed == "~" {
        pa_types::platform::home_dir().unwrap_or_else(|| PathBuf::from("/"))
    } else if let Some(rest) = trimmed.strip_prefix("~/") {
        pa_types::platform::home_dir()
            .unwrap_or_else(|| PathBuf::from("/"))
            .join(rest)
    } else {
        PathBuf::from(trimmed)
    };
    normalize_path_str(&expanded.to_string_lossy())
}

fn normalized_abs_str(cwd: &Path) -> String {
    let abs = std::path::absolute(cwd).unwrap_or_else(|_| cwd.to_path_buf());
    normalize_path_str(&abs.to_string_lossy())
}

fn build_filter_for_mode(
    mode: &SessionScopeMode,
    cwd: &Path,
    identity: &DirGitIdentity,
    setting: Option<&SessionScopeSetting>,
) -> SessionScopeFilter {
    let cwd_str = normalized_abs_str(cwd);
    match mode {
        SessionScopeMode::All => SessionScopeFilter::All,
        SessionScopeMode::Dir => SessionScopeFilter::Dir { cwd: cwd_str },
        SessionScopeMode::Subpath => SessionScopeFilter::Subpath {
            cwd: cwd_str,
            repo_id: identity.repo_id.clone(),
            common_dir: identity.common_dir.clone(),
            relpath: identity.relpath.clone().unwrap_or_default(),
        },
        SessionScopeMode::Repo => SessionScopeFilter::Repo {
            cwd: cwd_str,
            repo_id: identity.repo_id.clone(),
            common_dir: identity.common_dir.clone(),
        },
        SessionScopeMode::Group(name) => {
            if let Some(members) = setting.and_then(|s| s.group_members(name)) {
                SessionScopeFilter::Group {
                    name: name.clone(),
                    members,
                }
            } else {
                // Unknown group name degrades gracefully to repo (or dir outside git).
                SessionScopeFilter::Repo {
                    cwd: cwd_str,
                    repo_id: identity.repo_id.clone(),
                    common_dir: identity.common_dir.clone(),
                }
            }
        }
    }
}

/// Evaluates whether candidate sessions match a resolved [`SessionScopeFilter`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionScopeMatcher {
    filter: SessionScopeFilter,
}

impl SessionScopeMatcher {
    /// Wrap an already-resolved [`SessionScopeFilter`].
    #[must_use]
    pub fn from_filter(filter: SessionScopeFilter) -> Self {
        Self { filter }
    }

    /// Resolve a matcher for `cwd` against the global `sessionScope` setting,
    /// probing `cwd`'s git identity.
    #[must_use]
    pub fn resolve(cwd: &Path, setting: Option<&SessionScopeSetting>) -> Self {
        let identity = resolve_dir_identity(cwd);
        Self::resolve_with_identity(cwd, &identity, setting)
    }

    /// Resolve a matcher using a pre-probed [`DirGitIdentity`].
    #[must_use]
    pub fn resolve_with_identity(
        cwd: &Path,
        identity: &DirGitIdentity,
        setting: Option<&SessionScopeSetting>,
    ) -> Self {
        let mode = setting.map_or(SessionScopeMode::All, |s| s.resolve_mode(cwd, identity));
        Self {
            filter: build_filter_for_mode(&mode, cwd, identity, setting),
        }
    }

    /// The underlying wire filter.
    #[must_use]
    pub fn filter(&self) -> &SessionScopeFilter {
        &self.filter
    }

    /// True when the matcher admits every session.
    #[must_use]
    pub fn is_all(&self) -> bool {
        self.filter.is_all()
    }

    /// Evaluate whether a session at `(cwd, git)` belongs to this scope.
    #[must_use]
    pub fn matches(&self, cwd: &str, git: Option<&GitContext>) -> bool {
        self.filter.matches(cwd, git)
    }
}

/// Resolve the full agents-view scope cycle ladder for `cwd` against the global
/// `sessionScope` setting: `dir -> subpath -> repo -> [group...] -> all`,
/// omitting git-only rungs (`subpath`, `repo`) outside a git repository.
#[must_use]
pub fn resolve_scope_ladder(
    cwd: &Path,
    setting: Option<&SessionScopeSetting>,
) -> SessionScopeLadder {
    let identity = resolve_dir_identity(cwd);
    resolve_scope_ladder_with_identity(cwd, &identity, setting)
}

/// Pure variant of [`resolve_scope_ladder`] using a pre-probed [`DirGitIdentity`].
#[must_use]
pub fn resolve_scope_ladder_with_identity(
    cwd: &Path,
    identity: &DirGitIdentity,
    setting: Option<&SessionScopeSetting>,
) -> SessionScopeLadder {
    let cwd_str = normalized_abs_str(cwd);
    let initial_mode = setting.map_or(SessionScopeMode::All, |s| s.resolve_mode(cwd, identity));
    let mut rungs: Vec<SessionScopeFilter> = Vec::new();

    rungs.push(SessionScopeFilter::Dir {
        cwd: cwd_str.clone(),
    });
    if identity.is_git() {
        rungs.push(SessionScopeFilter::Subpath {
            cwd: cwd_str.clone(),
            repo_id: identity.repo_id.clone(),
            common_dir: identity.common_dir.clone(),
            relpath: identity.relpath.clone().unwrap_or_default(),
        });
        rungs.push(SessionScopeFilter::Repo {
            cwd: cwd_str,
            repo_id: identity.repo_id.clone(),
            common_dir: identity.common_dir.clone(),
        });
    }

    // Include any configured group that contains launch `cwd`, plus the
    // explicitly targeted group when an override points to one.
    let mut groups: Vec<(String, Vec<SessionScopeGroupMember>)> = setting
        .map(|s| s.matching_groups(cwd, identity))
        .unwrap_or_default();
    if let SessionScopeMode::Group(ref target_name) = initial_mode {
        if !groups.iter().any(|(name, _)| name == target_name) {
            if let Some(members) = setting.and_then(|s| s.group_members(target_name)) {
                groups.push((target_name.clone(), members));
            }
        }
    }
    for (name, members) in groups {
        rungs.push(SessionScopeFilter::Group { name, members });
    }
    rungs.push(SessionScopeFilter::All);

    let active_index = match &initial_mode {
        SessionScopeMode::Dir => 0,
        SessionScopeMode::Subpath => usize::from(identity.is_git()),
        SessionScopeMode::Repo => {
            if identity.is_git() {
                2
            } else {
                0
            }
        }
        SessionScopeMode::Group(target) => rungs
            .iter()
            .position(|r| matches!(r, SessionScopeFilter::Group { name, .. } if name == target))
            .unwrap_or(rungs.len() - 1),
        SessionScopeMode::All => rungs.len() - 1,
    };

    SessionScopeLadder {
        rungs,
        active_index,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    fn run_git(cwd: &Path, args: &[&str]) {
        let output = Command::new("git")
            .args(args)
            .current_dir(cwd)
            .output()
            .expect("git available");
        assert!(
            output.status.success(),
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&output.stderr)
        );
    }

    fn init_repo(dir: &Path, origin: Option<&str>) {
        run_git(dir, &["init", "-q", "-b", "main"]);
        run_git(dir, &["config", "user.email", "t@t.co"]);
        run_git(dir, &["config", "user.name", "t"]);
        if let Some(url) = origin {
            run_git(dir, &["remote", "add", "origin", url]);
        }
        std::fs::write(
            dir.join("README.md"),
            "hello
",
        )
        .unwrap();
        run_git(dir, &["add", "-A"]);
        run_git(dir, &["commit", "-q", "-m", "init"]);
    }

    #[test]
    fn exact_dir_matches_only_normalized_same_cwd() {
        let matcher = SessionScopeMatcher::from_filter(SessionScopeFilter::Dir {
            cwd: "/Users/me/src/prime-agent".to_string(),
        });
        assert!(matcher.matches("/Users/me/src/prime-agent", None));
        assert!(matcher.matches("/Users/me/src/prime-agent/", None));
        assert!(!matcher.matches("/Users/me/src/prime-agent/crates", None));
        assert!(!matcher.matches("/Users/me/src/other", None));
    }

    #[test]
    fn worktrees_sharing_origin_remote_match_in_repo_scope() {
        let root = tempfile::tempdir().unwrap();
        let main_wt = root.path().join("polez");
        let linked_wt = root.path().join("polez-wt");
        let other_repo = root.path().join("other");
        std::fs::create_dir_all(&main_wt).unwrap();
        std::fs::create_dir_all(&other_repo).unwrap();

        init_repo(&main_wt, Some("git@github.com:neara/polez.git"));
        run_git(
            &main_wt,
            &[
                "worktree",
                "add",
                "-q",
                "-b",
                "feat",
                linked_wt.to_str().unwrap(),
            ],
        );
        init_repo(&other_repo, Some("https://github.com/neara/other.git"));

        let setting = SessionScopeSetting::Mode(SessionScopeMode::Repo);
        let matcher = SessionScopeMatcher::resolve(&linked_wt, Some(&setting));

        let main_git = crate::session::manager::capture_git_context(&main_wt);
        let other_git = crate::session::manager::capture_git_context(&other_repo);

        assert!(matcher.matches(&main_wt.to_string_lossy(), main_git.as_ref()));
        assert!(!matcher.matches(&other_repo.to_string_lossy(), other_git.as_ref()));
    }

    #[test]
    fn local_only_worktrees_without_origin_match_via_common_dir() {
        let root = tempfile::tempdir().unwrap();
        let main_wt = root.path().join("local-repo");
        let linked_wt = root.path().join("local-repo-wt");
        let unrelated = root.path().join("unrelated");
        std::fs::create_dir_all(&main_wt).unwrap();
        std::fs::create_dir_all(&unrelated).unwrap();

        init_repo(&main_wt, None);
        run_git(
            &main_wt,
            &[
                "worktree",
                "add",
                "-q",
                "-b",
                "wt",
                linked_wt.to_str().unwrap(),
            ],
        );
        init_repo(&unrelated, None);

        let setting = SessionScopeSetting::Mode(SessionScopeMode::Repo);
        let matcher = SessionScopeMatcher::resolve(&linked_wt, Some(&setting));

        let main_git = crate::session::manager::capture_git_context(&main_wt);
        let unrelated_git = crate::session::manager::capture_git_context(&unrelated);
        assert!(main_git.as_ref().unwrap().repo_url.is_none());
        assert!(main_git.as_ref().unwrap().common_dir.is_some());

        assert!(matcher.matches(&main_wt.to_string_lossy(), main_git.as_ref()));
        assert!(!matcher.matches(&unrelated.to_string_lossy(), unrelated_git.as_ref()));
    }

    #[test]
    fn deleted_worktree_still_matches_via_legacy_repo_url() {
        let identity = DirGitIdentity {
            repo_id: Some("github.com/neara/polez".to_string()),
            common_dir: Some("/Users/me/src/polez/.git".to_string()),
            repo_root: Some("/Users/me/src/polez".to_string()),
            relpath: Some(String::new()),
        };
        let setting = SessionScopeSetting::Mode(SessionScopeMode::Repo);
        let matcher = SessionScopeMatcher::resolve_with_identity(
            Path::new("/Users/me/src/polez"),
            &identity,
            Some(&setting),
        );

        // Legacy JSONL header from a deleted worktree: only `repo_url` is present, no `common_dir`/`repo_root`.
        let legacy_git = GitContext {
            repo_url: Some("https://github.com/neara/polez.git".to_string()),
            commit: Some("deadbeef".to_string()),
            branch: Some("old-wt".to_string()),
            common_dir: None,
            repo_root: None,
        };
        assert!(matcher.matches("/deleted/worktree/polez-old", Some(&legacy_git)));
    }

    #[test]
    fn subpath_matches_equal_and_descendants_across_worktrees() {
        let identity = DirGitIdentity {
            repo_id: Some("github.com/neara/polez".to_string()),
            common_dir: Some("/src/polez/.git".to_string()),
            repo_root: Some("/src/polez-wt1".to_string()),
            relpath: Some("tools/python/apps/harness".to_string()),
        };
        let setting = SessionScopeSetting::Mode(SessionScopeMode::Subpath);
        let matcher = SessionScopeMatcher::resolve_with_identity(
            Path::new("/src/polez-wt1/tools/python/apps/harness"),
            &identity,
            Some(&setting),
        );

        let wt2_git = GitContext {
            repo_url: Some("git@github.com:neara/polez.git".to_string()),
            commit: None,
            branch: None,
            common_dir: Some("/src/polez/.git".to_string()),
            repo_root: Some("/src/polez-wt2".to_string()),
        };

        // Exact subpath in another worktree matches.
        assert!(matcher.matches("/src/polez-wt2/tools/python/apps/harness", Some(&wt2_git)));
        // Descendant of subpath in another worktree matches.
        assert!(matcher.matches(
            "/src/polez-wt2/tools/python/apps/harness/tests",
            Some(&wt2_git)
        ));
        // Sibling subpath does NOT match.
        assert!(!matcher.matches(
            "/src/polez-wt2/tools/python/apps/harness-v2",
            Some(&wt2_git)
        ));
        // Repo root does NOT match a deeper subpath.
        assert!(!matcher.matches("/src/polez-wt2", Some(&wt2_git)));
    }

    #[test]
    fn multi_repo_groups_unify_member_repos_and_paths() {
        let setting: SessionScopeSetting = serde_json::from_value(serde_json::json!({
            "default": "repo",
            "overrides": {
                "repo:neara/polez": "group:polez-infra",
                "repo:neara/infra": "group:polez-infra"
            },
            "groups": {
                "polez-infra": ["repo:neara/polez", "repo:neara/infra", "/shared/ops"]
            }
        }))
        .unwrap();

        let polez_identity = DirGitIdentity {
            repo_id: Some("github.com/neara/polez".to_string()),
            common_dir: Some("/src/polez/.git".to_string()),
            repo_root: Some("/src/polez".to_string()),
            relpath: Some(String::new()),
        };
        let matcher = SessionScopeMatcher::resolve_with_identity(
            Path::new("/src/polez"),
            &polez_identity,
            Some(&setting),
        );

        let polez_git = GitContext {
            repo_url: Some("https://github.com/neara/polez.git".to_string()),
            ..GitContext::default()
        };
        let infra_git = GitContext {
            repo_url: Some("git@github.com:neara/infra.git".to_string()),
            ..GitContext::default()
        };
        let other_git = GitContext {
            repo_url: Some("https://github.com/neara/website.git".to_string()),
            ..GitContext::default()
        };

        assert!(matcher.matches("/src/polez-wt2", Some(&polez_git)));
        assert!(matcher.matches("/src/infra-wt1", Some(&infra_git)));
        assert!(matcher.matches("/shared/ops/runbooks", None));
        assert!(!matcher.matches("/src/website", Some(&other_git)));

        // Ladder includes the group rung and starts on it.
        let ladder = resolve_scope_ladder_with_identity(
            Path::new("/src/polez"),
            &polez_identity,
            Some(&setting),
        );
        assert!(matches!(
            ladder.active(),
            SessionScopeFilter::Group { name, .. } if name == "polez-infra"
        ));
    }

    #[test]
    fn override_precedence_prefers_exact_then_longest_prefix_then_repo_subpath_then_repo_then_default(
    ) {
        let setting: SessionScopeSetting = serde_json::from_value(serde_json::json!({
            "default": "all",
            "overrides": {
                "/work": "repo",
                "/work/polez": "subpath",
                "/work/polez/exact": "dir",
                "repo:neara/polez": "group:polez-infra",
                "repo:neara/polez/tools/python": "repo",
                "repo:neara/polez/tools/python/apps/harness": "subpath"
            },
            "groups": {
                "polez-infra": ["repo:neara/polez", "repo:neara/infra"]
            }
        }))
        .unwrap();

        let polez_at = |rel: &str| DirGitIdentity {
            repo_id: Some("github.com/neara/polez".to_string()),
            common_dir: Some("/other/polez/.git".to_string()),
            repo_root: Some("/other/polez".to_string()),
            relpath: Some(rel.to_string()),
        };

        // 1. Exact path beats longest path prefix and repo overrides.
        assert_eq!(
            setting.resolve_mode(
                Path::new("/work/polez/exact"),
                &polez_at("tools/python/apps/harness")
            ),
            SessionScopeMode::Dir
        );
        // 2. Longest path prefix (`/work/polez` over `/work`) beats repo overrides.
        assert_eq!(
            setting.resolve_mode(Path::new("/work/polez/nested"), &polez_at("tools/python")),
            SessionScopeMode::Subpath
        );
        // 3. Longest `repo:<id>/<subpath>` beats shorter subpath and bare `repo:<id>`.
        assert_eq!(
            setting.resolve_mode(
                Path::new("/other/polez/tools/python/apps/harness/sub"),
                &polez_at("tools/python/apps/harness/sub")
            ),
            SessionScopeMode::Subpath
        );
        assert_eq!(
            setting.resolve_mode(
                Path::new("/other/polez/tools/python/lib"),
                &polez_at("tools/python/lib")
            ),
            SessionScopeMode::Repo
        );
        // 4. Bare `repo:<id>` beats `default`.
        assert_eq!(
            setting.resolve_mode(Path::new("/other/polez/docs"), &polez_at("docs")),
            SessionScopeMode::Group("polez-infra".to_string())
        );
        // 5. Fallback to `default`.
        assert_eq!(
            setting.resolve_mode(Path::new("/unmatched/dir"), &DirGitIdentity::default()),
            SessionScopeMode::All
        );
    }

    #[test]
    fn scope_ladder_omits_git_only_rungs_outside_git() {
        let ladder = resolve_scope_ladder_with_identity(
            Path::new("/tmp/plain-dir"),
            &DirGitIdentity::default(),
            None,
        );
        assert_eq!(ladder.rungs.len(), 2);
        assert!(matches!(ladder.rungs[0], SessionScopeFilter::Dir { .. }));
        assert_eq!(ladder.rungs[1], SessionScopeFilter::All);
        assert_eq!(ladder.active(), &SessionScopeFilter::All);
    }
}
