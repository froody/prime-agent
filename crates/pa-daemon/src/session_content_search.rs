//! Full-text search over saved sessions: the ids of the session files whose user or assistant
//! message text contains a query, case-insensitively.

use std::collections::HashMap;
use std::io::BufRead;
use std::path::Path;

use pa_core::session::scope::{resolve_dir_identity, DirGitIdentity};
use pa_types::session::GitContext;
use pa_types::session_scope::SessionScopeFilter;
use serde_json::Value;

use crate::session_store::parse_session_header_line;

/// Max unique `cwd` entries cached during a single scoped scan for legacy
/// session headers that lack `common_dir`/`repo_root`.
pub(crate) const LEGACY_DIR_IDENTITY_CACHE_CAP: usize = 512;

/// Evaluate `filter` against `(cwd, git)`, falling back to a bounded
/// `cwd -> DirGitIdentity` probe when a legacy header lacks `common_dir`/`repo_root`.
pub(crate) fn matches_scope_with_legacy_cache(
    filter: &SessionScopeFilter,
    cwd: &str,
    git: Option<&GitContext>,
    dir_cache: &mut HashMap<String, DirGitIdentity>,
) -> bool {
    if filter.is_all() || filter.matches(cwd, git) {
        return true;
    }
    let needs_probe = git.is_none_or(|g| g.common_dir.is_none() || g.repo_root.is_none());
    if !needs_probe || cwd.is_empty() {
        return false;
    }
    let identity = if let Some(cached) = dir_cache.get(cwd) {
        cached
    } else {
        if dir_cache.len() >= LEGACY_DIR_IDENTITY_CACHE_CAP {
            dir_cache.clear();
        }
        dir_cache
            .entry(cwd.to_string())
            .or_insert_with(|| resolve_dir_identity(Path::new(cwd)))
    };
    let enriched = identity.enrich_git_context(git);
    filter.matches(cwd, enriched.as_ref())
}

/// The durable ids of the sessions in `session_dir` whose user or assistant message text
/// contains `query` (case-insensitive) and whose header matches `scope` (when given).
/// An empty query matches nothing.
#[must_use]
pub(crate) fn search_session_content(
    session_dir: &Path,
    query: &str,
    scope: Option<&SessionScopeFilter>,
) -> Vec<String> {
    let needle = query.trim().to_lowercase();
    if needle.is_empty() {
        return Vec::new();
    }
    let Ok(entries) = std::fs::read_dir(session_dir) else {
        return Vec::new();
    };
    let active_scope = scope.filter(|f| !f.is_all());
    let mut dir_cache = HashMap::new();
    entries
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.extension().and_then(|e| e.to_str()) == Some("jsonl"))
        .filter_map(|path| matching_session_id(&path, &needle, active_scope, &mut dir_cache))
        .collect()
}

/// The session's header id when its header matches `scope` (if any) and one of
/// its messages matches the lowercased `needle`.
fn matching_session_id(
    path: &Path,
    needle: &str,
    scope: Option<&SessionScopeFilter>,
    dir_cache: &mut HashMap<String, DirGitIdentity>,
) -> Option<String> {
    // Streamed line by line: one line is resident at a time, so a session grown to gigabytes
    // never holds its raw text in the supervisor.
    let file = std::fs::File::open(path).ok()?;
    let mut lines = std::io::BufReader::new(file)
        .lines()
        .map_while(Result::ok)
        .filter(|line| !line.trim().is_empty());
    let header = parse_session_header_line(&lines.next()?)?;
    if let Some(filter) = scope {
        if !matches_scope_with_legacy_cache(filter, &header.cwd, header.git.as_ref(), dir_cache) {
            return None;
        }
    }
    let id = header.id;
    // JSON writes such a needle verbatim, so a raw-line check skips most lines without a parse;
    // a needle with a space could span two text blocks, which the joined text separates by one.
    let prefilter = needle.is_ascii()
        && !needle.contains(['"', '\\', ' '])
        && !needle.contains(char::is_control);
    lines
        .filter(|line| line.contains(r#""type":"message""#))
        .filter(|line| !prefilter || line.to_ascii_lowercase().contains(needle))
        .any(|line| message_matches(&line, needle))
        .then_some(id)
}

fn message_matches(line: &str, needle: &str) -> bool {
    let Ok(entry) = serde_json::from_str::<Value>(line) else {
        return false;
    };
    let Some(message) = entry.get("message") else {
        return false;
    };
    matches!(
        crate::types::message_role(message),
        Some("user" | "assistant")
    ) && crate::types::message_text(message)
        .to_lowercase()
        .contains(needle)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fmt::Write as _;

    fn write_session(dir: &Path, id: &str, messages: &[(&str, Value)]) {
        let mut content = format!(
            "{{\"type\":\"session\",\"version\":3,\"id\":\"{id}\",\"timestamp\":\"2024-01-01T00:00:00.000Z\",\"cwd\":\"/tmp\"}}\n"
        );
        for (index, (role, body)) in messages.iter().enumerate() {
            let entry = serde_json::json!({
                "type": "message",
                "id": format!("{id}-{index}"),
                "parentId": null,
                "timestamp": "2024-01-01T00:00:00.000Z",
                "message": { "role": role, "content": body, "timestamp": 0 },
            });
            let _ = writeln!(content, "{entry}");
        }
        std::fs::write(dir.join(format!("{id}.jsonl")), content).unwrap();
    }

    #[test]
    fn matches_user_and_assistant_text_case_insensitively_and_skips_tool_output() {
        let dir = tempfile::tempdir().unwrap();
        write_session(
            dir.path(),
            "user-hit",
            &[("user", serde_json::json!("Bump the Backoff ceiling"))],
        );
        write_session(
            dir.path(),
            "assistant-hit",
            &[(
                "assistant",
                serde_json::json!([{ "type": "text", "text": "the BACKOFF is 30s" }]),
            )],
        );
        write_session(
            dir.path(),
            "tool-only",
            &[
                ("user", serde_json::json!("run the tests")),
                ("toolResult", serde_json::json!("backoff ceiling hit")),
            ],
        );
        write_session(
            dir.path(),
            "unicode-hit",
            &[("user", serde_json::json!("Réessayer après ÉCHEC"))],
        );
        let mut hits = search_session_content(dir.path(), "backoff", None);
        hits.sort();
        assert_eq!(hits, ["assistant-hit", "user-hit"]);
        assert_eq!(
            search_session_content(dir.path(), "échec", None),
            ["unicode-hit"]
        );
    }

    #[test]
    fn scope_filters_content_search_before_scanning_messages() {
        let dir = tempfile::tempdir().unwrap();
        let write_scoped = |id: &str, cwd: &str, repo: &str| {
            let header = serde_json::json!({
                "type": "session",
                "version": 3,
                "id": id,
                "timestamp": "2024-01-01T00:00:00.000Z",
                "cwd": cwd,
                "git": { "repoUrl": repo },
            });
            let message = serde_json::json!({
                "type": "message",
                "id": "m1",
                "parentId": null,
                "timestamp": "2024-01-01T00:00:00.000Z",
                "message": { "role": "user", "content": "needle phrase", "timestamp": 0 },
            });
            std::fs::write(
                dir.path().join(format!("{id}.jsonl")),
                format!(
                    "{header}
{message}
"
                ),
            )
            .unwrap();
        };
        write_scoped("repo-a", "/wt/a", "https://github.com/neara/polez.git");
        write_scoped("repo-b", "/wt/b", "https://github.com/neara/other.git");

        let scope = SessionScopeFilter::Repo {
            cwd: "/wt/a2".to_string(),
            repo_id: Some("github.com/neara/polez".to_string()),
            common_dir: None,
        };
        assert_eq!(
            search_session_content(dir.path(), "needle", Some(&scope)),
            ["repo-a"]
        );
    }
}
