//! Wire types and pure matchers for optional directory-scoped session history.
//!
//! `pa-types` owns the serialized filter shape ([`SessionScopeFilter`]), the
//! cycle ladder ([`SessionScopeLadder`]), and dependency-free matching helpers
//! so `pa-core`, `pa-daemon`, and `pa-tui` share one matching contract without
//! violating crate layering (`pa-tui` never links `pa-core`).

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::session::GitContext;

/// One member of a configured workspace scope group (`repo:<spec>` or path).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum SessionScopeGroupMember {
    /// Matches a git repository (and optionally a subpath inside it) using the
    /// same `repo:<id>` / `repo:<id>/<subpath>` semantics as scope overrides.
    Repo { spec: String },
    /// Matches an absolute directory path or any descendant directory under it.
    Path { path: String },
}

/// Wire filter for scoping saved-session listings, content search, and live
/// agents-view rosters.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "camelCase")]
pub enum SessionScopeFilter {
    /// Every session regardless of directory or repository.
    #[default]
    All,
    /// Exact normalized `cwd` match only.
    Dir { cwd: String },
    /// Same repository and `relpath` equal to or descending from the launch
    /// subpath across all worktrees; falls back to `cwd` subtree outside git.
    Subpath {
        cwd: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        repo_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        common_dir: Option<String>,
        relpath: String,
    },
    /// Same repository (`repo_id` or `common_dir`) across all worktrees,
    /// clones, and subdirectories; falls back to exact `cwd` outside git.
    Repo {
        cwd: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        repo_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        common_dir: Option<String>,
    },
    /// Union of configured repositories and/or directory paths.
    Group {
        name: String,
        members: Vec<SessionScopeGroupMember>,
    },
}

/// The ordered cycle rungs resolved for one launch directory (`dir -> subpath ->
/// repo -> [group] -> all`, omitting git-only rungs outside git) and the index
/// of the currently active rung.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionScopeLadder {
    pub rungs: Vec<SessionScopeFilter>,
    pub active_index: usize,
}

impl Default for SessionScopeLadder {
    fn default() -> Self {
        Self::all_only()
    }
}

impl SessionScopeLadder {
    /// A single-rung ladder showing every session (`all`).
    #[must_use]
    pub fn all_only() -> Self {
        Self {
            rungs: vec![SessionScopeFilter::All],
            active_index: 0,
        }
    }

    /// The currently active filter rung.
    #[must_use]
    pub fn active(&self) -> &SessionScopeFilter {
        self.rungs
            .get(self.active_index)
            .unwrap_or(&SessionScopeFilter::All)
    }

    /// Advance to the next rung, wrapping around. Returns `true` when the active
    /// filter changed.
    pub fn cycle(&mut self) -> bool {
        if self.rungs.len() <= 1 {
            return false;
        }
        self.active_index = (self.active_index + 1) % self.rungs.len();
        true
    }
}

impl SessionScopeFilter {
    /// True when this filter admits every session.
    #[must_use]
    pub fn is_all(&self) -> bool {
        matches!(self, Self::All)
    }

    /// Parse the `scope` wire field of `list_saved_sessions`, keeping backward
    /// compatibility with `null`, `"all"`, and legacy `"current"` string values.
    #[must_use]
    pub fn from_wire_value(value: &Value, fallback_cwd: &str) -> Self {
        match value {
            Value::String(s) if s == "current" => Self::Dir {
                cwd: normalize_path_str(fallback_cwd),
            },
            Value::Object(_) => serde_json::from_value(value.clone()).unwrap_or(Self::All),
            Value::Null
            | Value::String(_)
            | Value::Bool(_)
            | Value::Number(_)
            | Value::Array(_) => Self::All,
        }
    }

    /// Serialize to the `scope` wire field (`Value::Null` for `All` so legacy
    /// daemons continue receiving `null` when unscoped).
    #[must_use]
    pub fn to_wire_value(&self) -> Value {
        match self {
            Self::All => Value::Null,
            Self::Dir { .. } | Self::Subpath { .. } | Self::Repo { .. } | Self::Group { .. } => {
                serde_json::to_value(self).unwrap_or(Value::Null)
            }
        }
    }

    /// Short human-readable badge rendered in the agents-view header.
    #[must_use]
    pub fn badge_label(&self) -> String {
        match self {
            Self::All => "all".to_string(),
            Self::Dir { cwd } => {
                let tail = path_basename(cwd);
                if tail.is_empty() {
                    "dir".to_string()
                } else {
                    format!("dir ({tail})")
                }
            }
            Self::Subpath { relpath, cwd, .. } => {
                let label = if relpath.is_empty() {
                    path_basename(cwd)
                } else {
                    path_basename(relpath)
                };
                if label.is_empty() {
                    "subpath".to_string()
                } else {
                    format!("subpath ({label})")
                }
            }
            Self::Repo {
                repo_id,
                common_dir,
                cwd,
            } => {
                let label = repo_id
                    .as_deref()
                    .map(path_basename)
                    .filter(|s| !s.is_empty())
                    .or_else(|| {
                        common_dir.as_deref().and_then(|cd| {
                            let stripped = cd.strip_suffix("/.git").unwrap_or(cd);
                            let name = path_basename(stripped);
                            (!name.is_empty()).then_some(name)
                        })
                    })
                    .unwrap_or_else(|| path_basename(cwd));
                if label.is_empty() {
                    "repo".to_string()
                } else {
                    format!("repo ({label})")
                }
            }
            Self::Group { name, .. } => format!("group:{name}"),
        }
    }

    /// Evaluate whether a session at `(cwd, git)` belongs to this scope.
    #[must_use]
    pub fn matches(&self, cwd: &str, git: Option<&GitContext>) -> bool {
        match self {
            Self::All => true,
            Self::Dir { cwd: target } => paths_equal(cwd, target),
            Self::Repo {
                cwd: target,
                repo_id,
                common_dir,
            } => {
                if repo_id.is_none() && common_dir.is_none() {
                    return paths_equal(cwd, target);
                }
                repo_identity_matches(repo_id.as_deref(), common_dir.as_deref(), git)
            }
            Self::Subpath {
                cwd: target,
                repo_id,
                common_dir,
                relpath,
            } => {
                if repo_id.is_none() && common_dir.is_none() {
                    return path_is_within(cwd, target);
                }
                if !repo_identity_matches(repo_id.as_deref(), common_dir.as_deref(), git) {
                    return false;
                }
                if relpath.is_empty() {
                    return true;
                }
                let Some(cand_rel) = git
                    .and_then(|g| g.repo_root.as_deref())
                    .and_then(|root| relpath_under(cwd, root))
                else {
                    return false;
                };
                relpath_is_within(&cand_rel, relpath)
            }
            Self::Group { members, .. } => {
                let cand_repo_id = git
                    .and_then(|g| g.repo_url.as_deref())
                    .and_then(normalize_repo_url);
                let cand_rel = git
                    .and_then(|g| g.repo_root.as_deref())
                    .and_then(|root| relpath_under(cwd, root));
                members.iter().any(|member| match member {
                    SessionScopeGroupMember::Repo { spec } => {
                        cand_repo_id.as_deref().is_some_and(|repo_id| {
                            repo_spec_matches(repo_id, cand_rel.as_deref(), spec).is_some()
                        })
                    }
                    SessionScopeGroupMember::Path { path } => path_is_within(cwd, path),
                })
            }
        }
    }
}

fn repo_identity_matches(
    target_repo_id: Option<&str>,
    target_common_dir: Option<&str>,
    git: Option<&GitContext>,
) -> bool {
    let Some(git) = git else {
        return false;
    };
    if let (Some(target_repo), Some(cand_url)) = (target_repo_id, git.repo_url.as_deref()) {
        if let Some(cand_repo) = normalize_repo_url(cand_url) {
            if cand_repo == target_repo {
                return true;
            }
        }
    }
    if let (Some(target_common), Some(cand_common)) = (target_common_dir, git.common_dir.as_deref())
    {
        if paths_equal(cand_common, target_common) {
            return true;
        }
    }
    false
}

/// Normalize a git remote URL into canonical `<host>/<path>` form (lowercased
/// host, stripped scheme, credentials, port, trailing slash, and `.git`
/// suffix). Accepts HTTPS, HTTP, SSH, git://, SCP-style `git@host:org/repo`,
/// and already-normalized `host/org/repo` strings.
#[must_use]
pub fn normalize_repo_url(url: &str) -> Option<String> {
    let trimmed = url.trim();
    if trimmed.is_empty() {
        return None;
    }
    let without_git_prefix = if trimmed.to_ascii_lowercase().starts_with("git://") {
        trimmed
    } else {
        trimmed.strip_prefix("git:").unwrap_or(trimmed).trim()
    };

    let (host, raw_path) = if let Some(rest) = strip_url_scheme(without_git_prefix) {
        if without_git_prefix
            .to_ascii_lowercase()
            .starts_with("file://")
        {
            let cleaned = normalize_path_str(rest);
            let cleaned = cleaned.strip_suffix(".git").unwrap_or(&cleaned);
            return (!cleaned.is_empty()).then(|| cleaned.to_string());
        }
        let (authority, path) = rest.split_once('/')?;
        let host_port = authority
            .rsplit_once('@')
            .map_or(authority, |(_, after)| after);
        let host = host_port.split_once(':').map_or(host_port, |(h, _)| h);
        (host, path)
    } else if let Some((left, path)) = without_git_prefix.split_once(':') {
        // SCP-style: `git@github.com:org/repo.git` (avoid Windows drive letters like `C:\...`).
        if left.len() == 1 && left.chars().all(|c| c.is_ascii_alphabetic()) {
            return None;
        }
        if left.contains('/') {
            return None;
        }
        let host = left.rsplit_once('@').map_or(left, |(_, after)| after);
        (host, path)
    } else if let Some((host, path)) = without_git_prefix.split_once('/') {
        (host, path)
    } else {
        return None;
    };

    let host = host.trim().to_ascii_lowercase();
    let path = raw_path
        .trim()
        .trim_start_matches('/')
        .trim_end_matches('/');
    let path = path.strip_suffix(".git").unwrap_or(path);
    let path = path.trim_end_matches('/');
    if host.is_empty() || path.is_empty() {
        return None;
    }
    Some(format!("{host}/{path}"))
}

fn strip_url_scheme(input: &str) -> Option<&str> {
    let idx = input.find("://")?;
    let scheme = &input[..idx];
    if !scheme.is_empty()
        && scheme
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
    {
        Some(&input[idx + 3..])
    } else {
        None
    }
}

/// Normalize a path string lexically: forward slashes, collapsed duplicate
/// slashes, stripped trailing slash (preserving root `/`).
#[must_use]
pub fn normalize_path_str(path: &str) -> String {
    let replaced = path.replace('\\', "/");
    let trimmed = replaced.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let leading_slash = trimmed.starts_with('/');
    let mut parts: Vec<&str> = Vec::new();
    for segment in trimmed.split('/') {
        match segment {
            "" | "." => {}
            ".." => {
                if parts.last().is_some_and(|p| *p != "..") {
                    parts.pop();
                } else if !leading_slash {
                    parts.push("..");
                }
            }
            other => parts.push(other),
        }
    }
    if leading_slash {
        if parts.is_empty() {
            "/".to_string()
        } else {
            format!("/{}", parts.join("/"))
        }
    } else {
        parts.join("/")
    }
}

/// Strip macOS `/private` symlink prefix for `/private/var`, `/private/tmp`,
/// and `/private/etc` so `tempdir()` (`/var/...`) and `git rev-parse
/// --show-toplevel` (`/private/var/...`) compare equal even for deleted dirs.
fn canonical_alias_key(path: &str) -> String {
    let norm = normalize_path_str(path);
    for prefix in ["/private/var", "/private/tmp", "/private/etc"] {
        if norm == prefix || norm.starts_with(&format!("{prefix}/")) {
            return norm.strip_prefix("/private").unwrap_or(&norm).to_string();
        }
    }
    norm
}

/// Compare two paths after lexical normalization and macOS `/private` alias
/// normalization.
#[must_use]
pub fn paths_equal(a: &str, b: &str) -> bool {
    let ka = canonical_alias_key(a);
    let kb = canonical_alias_key(b);
    !ka.is_empty() && ka == kb
}

/// True when `candidate` equals `base` or is a strict descendant directory of
/// `base`.
#[must_use]
pub fn path_is_within(candidate: &str, base: &str) -> bool {
    let kc = canonical_alias_key(candidate);
    let kb = canonical_alias_key(base);
    if kc.is_empty() || kb.is_empty() {
        return false;
    }
    if kb == "/" {
        return kc.starts_with('/');
    }
    kc == kb || kc.starts_with(&format!("{kb}/"))
}

/// Compute the normalized forward-slash relative path of `cwd` inside
/// `repo_root` (`""` when equal, `None` when outside `repo_root`).
#[must_use]
pub fn relpath_under(cwd: &str, repo_root: &str) -> Option<String> {
    let kc = canonical_alias_key(cwd);
    let kr = canonical_alias_key(repo_root);
    if kc.is_empty() || kr.is_empty() {
        return None;
    }
    if kc == kr {
        return Some(String::new());
    }
    let prefix = if kr == "/" {
        "/".to_string()
    } else {
        format!("{kr}/")
    };
    kc.strip_prefix(&prefix).map(str::to_string)
}

/// True when `candidate_relpath` equals or descends from `target_relpath`.
#[must_use]
pub fn relpath_is_within(candidate_relpath: &str, target_relpath: &str) -> bool {
    let cand = normalize_relpath(candidate_relpath);
    let target = normalize_relpath(target_relpath);
    if target.is_empty() {
        return true;
    }
    cand == target || cand.starts_with(&format!("{target}/"))
}

fn normalize_relpath(rel: &str) -> String {
    normalize_path_str(rel).trim_matches('/').to_string()
}

fn path_basename(path: &str) -> &str {
    let trimmed = path.trim_end_matches('/');
    trimmed.rsplit('/').next().unwrap_or(trimmed)
}

/// Match a `repo:<spec>` pattern (without the leading `"repo:"` prefix) against
/// a normalized `repo_id` (e.g. `"github.com/neara/polez"`) and optional
/// repo-relative `relpath`.
///
/// Returns `Some(subpath_len)` on match (`Some(0)` when matching the repo as a
/// whole, `Some(len)` when matching a subpath of length `len`), or `None` when
/// it does not match.
#[must_use]
pub fn repo_spec_matches(repo_id: &str, relpath: Option<&str>, spec: &str) -> Option<usize> {
    let spec = spec.trim().trim_matches('/');
    if spec.is_empty() || repo_id.is_empty() {
        return None;
    }
    // Check `/` aligned suffixes of `repo_id` from longest to shortest:
    // e.g. for "github.com/neara/polez" -> "github.com/neara/polez", "neara/polez", "polez".
    let mut start = 0usize;
    loop {
        let suffix = &repo_id[start..];
        if spec == suffix {
            return Some(0);
        }
        if let Some(target_subpath) = spec.strip_prefix(&format!("{suffix}/")) {
            let target_subpath = normalize_relpath(target_subpath);
            if target_subpath.is_empty() {
                return Some(0);
            }
            if let Some(cand_rel) = relpath {
                if relpath_is_within(cand_rel, &target_subpath) {
                    return Some(target_subpath.len());
                }
            }
        }
        match repo_id[start..].find('/') {
            Some(offset) => start += offset + 1,
            None => break,
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn normalizes_common_git_remote_urls() {
        for url in [
            "https://github.com/neara/polez.git",
            "https://github.com/neara/polez/",
            "http://GitHub.com/neara/polez.git",
            "ssh://git@github.com:22/neara/polez.git",
            "git@github.com:neara/polez.git",
            "git://github.com/neara/polez",
            "github.com/neara/polez",
        ] {
            assert_eq!(
                normalize_repo_url(url).as_deref(),
                Some("github.com/neara/polez"),
                "failed for {url}"
            );
        }
    }

    #[test]
    fn wire_value_preserves_legacy_current_and_round_trips_structured_filters() {
        assert_eq!(
            SessionScopeFilter::from_wire_value(&Value::Null, "/repo"),
            SessionScopeFilter::All
        );
        assert_eq!(
            SessionScopeFilter::from_wire_value(&json!("current"), "/repo/"),
            SessionScopeFilter::Dir {
                cwd: "/repo".to_string()
            }
        );
        let filter = SessionScopeFilter::Subpath {
            cwd: "/wt/tools/harness".to_string(),
            repo_id: Some("github.com/neara/polez".to_string()),
            common_dir: Some("/src/polez/.git".to_string()),
            relpath: "tools/harness".to_string(),
        };
        let wire = filter.to_wire_value();
        assert_eq!(
            SessionScopeFilter::from_wire_value(&wire, "/ignored"),
            filter
        );
    }

    #[test]
    fn repo_spec_matches_repo_and_subpath_suffixes() {
        assert_eq!(
            repo_spec_matches("github.com/neara/polez", Some(""), "neara/polez"),
            Some(0)
        );
        assert_eq!(
            repo_spec_matches(
                "github.com/neara/polez",
                Some("tools/python/apps/harness/sub"),
                "neara/polez/tools/python/apps/harness"
            ),
            Some("tools/python/apps/harness".len())
        );
        assert_eq!(
            repo_spec_matches(
                "github.com/neara/polez",
                Some("tools/other"),
                "neara/polez/tools/python/apps/harness"
            ),
            None
        );
        assert_eq!(
            repo_spec_matches("github.com/neara/polez", None, "neara/polez"),
            Some(0)
        );
    }
}
