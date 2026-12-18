use std::path::Path;

use pa_agent::types::{AgentMessage, CustomAgentMessage, Message, TextContent, ToolResultContent};
use pa_types::session::{CustomEntry, EntryBase, FileEntry};

use super::*;
use crate::chisle::config::ChisleConfig;

fn config() -> ChisleConfig {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("chisle.json"), "{}").unwrap();
    ChisleConfig::load(dir.path()).unwrap()
}

fn session(artifacts: Option<&Path>) -> ChisleSession {
    ChisleSession::new(config(), &[], artifacts)
}

fn text(text: &str) -> ToolResultContent {
    ToolResultContent::Text(TextContent {
        text: text.to_string(),
        text_signature: None,
    })
}

fn texts(blocks: &[ToolResultContent]) -> Vec<&str> {
    blocks
        .iter()
        .map(|block| match block {
            ToolResultContent::Text(text) => text.text.as_str(),
            ToolResultContent::Image(_) => "<image>",
            ToolResultContent::Video(_) => "<video>",
        })
        .collect()
}

fn tool_result(id: &str) -> AgentMessage {
    AgentMessage::Standard(Message::ToolResult(
        serde_json::from_value(serde_json::json!({
            "toolCallId": id, "toolName": "bash", "content": [], "isError": false,
        }))
        .unwrap(),
    ))
}

fn custom_row(custom_type: &str) -> AgentMessage {
    AgentMessage::Custom(CustomAgentMessage {
        role: "custom".to_string(),
        payload: serde_json::json!({ "customType": custom_type }),
    })
}

fn mode_entry(mode: &str) -> FileEntry {
    FileEntry::Custom {
        payload: CustomEntry {
            custom_type: MODE_ENTRY_TYPE.to_string(),
            data: Some(serde_json::json!({ "mode": mode })),
        },
        base: EntryBase {
            id: Some("e1".to_string()),
            parent_id: None,
            timestamp: None,
            rest: serde_json::Map::default(),
        },
    }
}

fn build_log(lines: usize) -> String {
    (0..lines)
        .map(|i| format!("compiling crate_{i} v0.1.0 {}", "x".repeat(60)))
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn the_newest_mode_entry_wins_over_the_default() {
    assert!(session(None).is_active());
    let off = mode_entry("off");
    assert!(!ChisleSession::new(config(), &[&off], None).is_active());
    let on = mode_entry("on");
    assert!(ChisleSession::new(config(), &[&off, &on], None).is_active());
}

#[test]
fn rules_are_owed_once_per_context_and_withdrawn_when_off() {
    let chisle = session(None);
    let owed = |messages: &[AgentMessage]| {
        chisle
            .owed_row(messages)
            .map(|row| (row.custom_type, row.display))
    };
    assert_eq!(owed(&[]), Some((RULES_CUSTOM_TYPE.to_string(), false)));
    assert_eq!(owed(&[custom_row(RULES_CUSTOM_TYPE)]), None);
    chisle.set_mode(Mode::Off);
    assert_eq!(owed(&[]), None);
    assert_eq!(
        owed(&[custom_row(RULES_CUSTOM_TYPE)]),
        Some((DISABLED_CUSTOM_TYPE.to_string(), false))
    );
    chisle.set_mode(Mode::On);
    assert_eq!(
        owed(&[
            custom_row(RULES_CUSTOM_TYPE),
            custom_row(DISABLED_CUSTOM_TYPE)
        ]),
        Some((RULES_CUSTOM_TYPE.to_string(), false))
    );
}

#[test]
fn large_output_is_elided_with_a_recovery_copy() {
    let artifacts = tempfile::tempdir().unwrap();
    let chisle = session(Some(artifacts.path()));
    let log = build_log(500);
    let compressed = chisle
        .compress("bash", "call-1", None, &[text(&log), text("ok")], &[])
        .unwrap();
    let spill = artifacts.path().join(SPILL_DIR);
    let spilled: Vec<_> = std::fs::read_dir(&spill).unwrap().collect();
    assert_eq!(spilled.len(), 1);
    let spill_file = spilled[0].as_ref().unwrap().path();
    assert_eq!(std::fs::read_to_string(&spill_file).unwrap(), log);
    let kept: Vec<&str> = log.split('\n').collect();
    let expected = format!(
        "{}\n... [chisle: elided 400 lines, kept first 60, last 40. Full output: {} (grep it, do not re-run)] ...\n{}",
        kept[..60].join("\n"),
        spill_file.display(),
        kept[460..].join("\n"),
    );
    assert_eq!(texts(&compressed), vec![expected.as_str(), "ok"]);
    assert_eq!(
        chisle.saved_chars(),
        log.chars().count() - expected.chars().count()
    );
}

#[test]
fn command_filter_applies_to_short_bash_output_and_records_saved_chars() {
    let chisle = session(None);
    let raw = [
        "On branch main",
        "Changes not staged for commit:",
        "  (use \"git add <file>...\" to update what will be committed)",
        "\tmodified:   src/a.js",
    ]
    .join("\n");
    let compressed = chisle
        .compress("bash", "call-1", Some("git status"), &[text(&raw)], &[])
        .unwrap();
    let expected = "* main\n M src/a.js";
    assert_eq!(texts(&compressed), vec![expected]);
    assert_eq!(
        chisle.saved_chars(),
        raw.chars().count() - expected.chars().count()
    );
    assert!(chisle
        .compress(
            "bash",
            "call-2",
            Some("git status | cat"),
            &[text(&raw)],
            &[]
        )
        .is_none());
}

#[test]
fn a_repeat_dedups_only_while_the_first_copy_is_in_context() {
    let chisle = session(None);
    let output = "y".repeat(3000);
    assert_eq!(chisle.duplicate("bash", "call-1", 0, &output, &[]), None);
    assert_eq!(chisle.duplicate("bash", "call-2", 0, &output, &[]), None);
    let marker = chisle.duplicate("bash", "call-3", 0, &output, &[tool_result("call-2")]);
    assert_eq!(marker, Some(duplicate_marker("bash", &output, None)));
}

#[cfg(unix)]
#[test]
fn spill_accepts_symlinked_artifact_root_but_rejects_symlinks_inside_spill_dir() {
    let root = tempfile::tempdir().unwrap();
    let real_artifacts = root.path().join("real-artifacts");
    std::fs::create_dir_all(&real_artifacts).unwrap();
    let linked_artifacts = root.path().join("linked-artifacts");
    std::os::unix::fs::symlink(&real_artifacts, &linked_artifacts).unwrap();

    // Symlinked artifact root is accepted, and repeated same-hash spill reuses the file.
    let chisle = session(Some(&linked_artifacts));
    let first = chisle
        .spill("bash", "raw output")
        .expect("writes through symlinked root");
    assert_eq!(std::fs::read_to_string(&first).unwrap(), "raw output");
    let second = chisle
        .spill("bash", "raw output")
        .expect("reuses regular spill file");
    assert_eq!(first, second);

    // Planted symlink at target spill path is refused and never overwritten.
    let victim = root.path().join("victim.txt");
    std::fs::write(&victim, "keep").unwrap();
    let hash = crate::sol::sha256_hex(b"attacker payload");
    let planted = linked_artifacts
        .join(SPILL_DIR)
        .join(format!("bash-{}.txt", &hash[..12]));
    std::os::unix::fs::symlink(&victim, &planted).unwrap();
    assert_eq!(chisle.spill("bash", "attacker payload"), None);
    assert_eq!(std::fs::read_to_string(&victim).unwrap(), "keep");

    // Symlinked chisle-spill directory itself is refused.
    let bad_artifacts = root.path().join("bad-artifacts");
    std::fs::create_dir_all(&bad_artifacts).unwrap();
    let outside = root.path().join("outside");
    std::fs::create_dir_all(&outside).unwrap();
    std::os::unix::fs::symlink(&outside, bad_artifacts.join(SPILL_DIR)).unwrap();
    let bad_chisle = session(Some(&bad_artifacts));
    assert_eq!(bad_chisle.spill("bash", "blocked"), None);
    assert_eq!(std::fs::read_dir(&outside).unwrap().count(), 0);
}

fn assistant_turn(model: &str, timestamp: u64, context_tokens: u64) -> AgentMessage {
    let input = 5.min(context_tokens);
    let cache_write = 1_000.min(context_tokens.saturating_sub(input));
    let cache_read = context_tokens.saturating_sub(input + cache_write);
    AgentMessage::Standard(Message::Assistant(
        serde_json::from_value(serde_json::json!({
            "role": "assistant",
            "content": [],
            "api": "anthropic-messages",
            "provider": "anthropic",
            "model": model,
            "usage": {
                "input": input,
                "output": 50,
                "cacheRead": cache_read,
                "cacheWrite": cache_write,
                "totalTokens": context_tokens + 50,
                "cost": { "input": 0.0, "output": 0.0, "cacheRead": 0.0, "cacheWrite": 0.0, "total": 0.0 }
            },
            "stopReason": "stop",
            "timestamp": timestamp,
        }))
        .unwrap(),
    ))
}

#[test]
fn resume_nudge_warns_after_idle_break_with_large_context_and_never_reaches_model() {
    let chisle = session(None);
    let now_ms = 1_800_000_000_000u64;
    let three_hours_ago = now_ms - 180 * 60_000;
    let messages = vec![assistant_turn("claude-opus-4-6", three_hours_ago, 480_000)];

    let nudge = chisle
        .resume_nudge_row(&messages, now_ms)
        .expect("big context after expired cache warns");
    assert_eq!(nudge.custom_type, RESUME_NUDGE_CUSTOM_TYPE);
    assert!(nudge.display);
    let pa_types::ai::UserContent::Text(ref text) = nudge.content else {
        panic!("expected text nudge");
    };
    assert!(text.contains("3 h idle"));
    assert!(text.contains("~480k-token context"));
    assert!(text.contains("/compact"));
    assert!(text.contains("/clear"));

    // Display-only bookkeeping: `convert_to_llm` drops the row so nothing reaches the model.
    assert!(crate::session_engine::messages::convert_to_llm(&[
        pa_types::session::AgentMessage::Custom(nudge)
    ])
    .is_empty());

    // Minute and day gap formatting.
    let mins_msg = vec![assistant_turn(
        "claude-opus-4-6",
        now_ms - 75 * 60_000,
        200_000,
    )];
    let pa_types::ai::UserContent::Text(mins_text) =
        chisle.resume_nudge_row(&mins_msg, now_ms).unwrap().content
    else {
        panic!("expected text");
    };
    assert!(mins_text.contains("75 min idle"));

    let days_msg = vec![assistant_turn(
        "claude-opus-4-6",
        now_ms - 3 * 24 * 3_600_000,
        200_000,
    )];
    let pa_types::ai::UserContent::Text(days_text) =
        chisle.resume_nudge_row(&days_msg, now_ms).unwrap().content
    else {
        panic!("expected text");
    };
    assert!(days_text.contains("3 days idle"));

    // Silent when warm, small, synthetic, already nudged, or Chisle off.
    let warm = vec![assistant_turn(
        "claude-opus-4-6",
        now_ms - 20 * 60_000,
        480_000,
    )];
    assert!(chisle.resume_nudge_row(&warm, now_ms).is_none());

    let small = vec![assistant_turn("claude-opus-4-6", three_hours_ago, 60_000)];
    assert!(chisle.resume_nudge_row(&small, now_ms).is_none());

    let synthetic = vec![assistant_turn("<synthetic>", three_hours_ago, 480_000)];
    assert!(chisle.resume_nudge_row(&synthetic, now_ms).is_none());

    let already_nudged = vec![
        assistant_turn("claude-opus-4-6", three_hours_ago, 480_000),
        custom_row(RESUME_NUDGE_CUSTOM_TYPE),
    ];
    assert!(chisle.resume_nudge_row(&already_nudged, now_ms).is_none());

    chisle.set_mode(Mode::Off);
    assert!(chisle.resume_nudge_row(&messages, now_ms).is_none());
}
