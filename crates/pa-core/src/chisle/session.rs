//! One session's Chisle runtime: the on/off mode, the hidden rule rows the
//! next admitted turn carries, and tool-output compression at the loop's
//! `after_tool_call` seam.
//!
//! The rules ride as hidden custom rows appended at admission (upstream
//! Pi's `chisle-rules` message) instead of a system-prompt edit, so a
//! toggle never invalidates the cached prompt prefix. Whether a row is
//! owed is read off the live context, so a compaction that summarized the
//! rules away gets them re-sent on the next turn.

use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use pa_agent::agent_loop::AfterToolCallFn;
use pa_agent::types::{AfterToolCallResult, AgentMessage, Message, ToolResultContent};
use pa_types::session::{CustomMessage, FileEntry};

use super::compress::{duplicate_marker, transform, TransformOptions, DEDUP_MIN};
use super::config::ChisleConfig;
use super::mode::{rules_text, Mode};

/// Hidden context row carrying the ruleset.
pub const RULES_CUSTOM_TYPE: &str = "chisle_rules";
/// Hidden context row withdrawing the ruleset.
pub const DISABLED_CUSTOM_TYPE: &str = "chisle_disabled";
/// Non-context session entry recording the mode, so a resumed session keeps it.
pub const MODE_ENTRY_TYPE: &str = "chisle_mode";
/// Display-only warning shown once after a long idle break with large context;
/// dropped by `convert_to_llm` so nothing reaches the model.
pub const RESUME_NUDGE_CUSTOM_TYPE: &str = "chisle_resume_nudge";
const DISABLED_TEXT: &str =
    "CHISLE DISABLED. Ignore only Chisle style and efficiency-ladder instructions.";
const RESUME_IDLE_MS: u64 = 60 * 60 * 1_000;
const RESUME_MIN_CONTEXT: u64 = 150_000;
const SPILL_DIR: &str = "chisle-spill";
const SPILL_KEEP: usize = 40;

/// The last full copy of one tool's output block.
struct Seen {
    hash: String,
    tool_call_id: String,
}

pub struct ChisleSession {
    config: ChisleConfig,
    active: AtomicBool,
    spill_dir: Option<PathBuf>,
    saved_chars: AtomicUsize,
    seen: Mutex<HashMap<String, Seen>>,
}

impl ChisleSession {
    /// `entries` is the session branch: its newest mode entry wins over the
    /// configured default. `artifact_dir` hosts the spill copies; without
    /// one (in-memory sessions) elision keeps no recovery copy.
    #[must_use]
    pub fn new(config: ChisleConfig, entries: &[&FileEntry], artifact_dir: Option<&Path>) -> Self {
        let restored = entries.iter().rev().find_map(|entry| match entry {
            FileEntry::Custom { payload, .. } if payload.custom_type == MODE_ENTRY_TYPE => payload
                .data
                .as_ref()
                .and_then(|data| data.get("mode"))
                .and_then(serde_json::Value::as_str)
                .map(|mode| mode == Mode::On.as_str()),
            _ => None,
        });
        ChisleSession {
            active: AtomicBool::new(restored.unwrap_or(config.default_mode_on)),
            config,
            spill_dir: artifact_dir.map(|dir| dir.join(SPILL_DIR)),
            saved_chars: AtomicUsize::new(0),
            seen: Mutex::new(HashMap::new()),
        }
    }

    #[must_use]
    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::Relaxed)
    }

    /// Tool-output chars compression removed this session.
    #[must_use]
    pub fn saved_chars(&self) -> usize {
        self.saved_chars.load(Ordering::Relaxed)
    }

    /// Set the mode and return the session entry recording it.
    pub(crate) fn set_mode(&self, mode: Mode) -> (&'static str, serde_json::Value) {
        self.active.store(mode == Mode::On, Ordering::Relaxed);
        (
            MODE_ENTRY_TYPE,
            serde_json::json!({ "mode": mode.as_str() }),
        )
    }

    /// The hidden row the next turn owes: the rules when on and the context
    /// does not hold them, the withdrawal when off and it does.
    pub(crate) fn owed_row(&self, messages: &[AgentMessage]) -> Option<CustomMessage> {
        let in_context = messages
            .iter()
            .rev()
            .find_map(|message| match message {
                AgentMessage::Custom(custom) => match custom.payload.get("customType")?.as_str()? {
                    RULES_CUSTOM_TYPE => Some(true),
                    DISABLED_CUSTOM_TYPE => Some(false),
                    _ => None,
                },
                AgentMessage::Standard(_) => None,
            })
            .unwrap_or(false);
        let (custom_type, text) = match (self.is_active(), in_context) {
            (true, false) => (RULES_CUSTOM_TYPE, rules_text(self.config.sections)),
            (false, true) => (DISABLED_CUSTOM_TYPE, DISABLED_TEXT.to_string()),
            (true, true) | (false, false) => return None,
        };
        Some(CustomMessage {
            custom_type: custom_type.to_string(),
            content: pa_types::ai::UserContent::Text(text),
            display: false,
            details: None,
            timestamp: now_millis(),
            rest: serde_json::Map::default(),
        })
    }

    /// Display-only nudge when resuming a large session (`>= 150k` context)
    /// after the prompt cache has expired (`> 60 min` idle). Returns `None`
    /// while Chisle is off, the cache is warm, context is small, or a nudge
    /// was already emitted after the newest assistant turn.
    pub(crate) fn resume_nudge_row(
        &self,
        messages: &[AgentMessage],
        now_ms: u64,
    ) -> Option<CustomMessage> {
        if !self.is_active() {
            return None;
        }
        let assistant = messages.iter().rev().find_map(|message| match message {
            AgentMessage::Custom(custom)
                if custom
                    .payload
                    .get("customType")
                    .and_then(serde_json::Value::as_str)
                    == Some(RESUME_NUDGE_CUSTOM_TYPE) =>
            {
                Some(None)
            }
            AgentMessage::Standard(Message::Assistant(assistant)) => {
                if assistant.model == "<synthetic>"
                    || matches!(
                        assistant.stop_reason,
                        pa_agent::types::StopReason::Aborted | pa_agent::types::StopReason::Error
                    )
                {
                    return None;
                }
                let context = assistant
                    .usage
                    .input
                    .saturating_add(assistant.usage.cache_write)
                    .saturating_add(assistant.usage.cache_read);
                (context > 0).then_some(Some((assistant.timestamp, context)))
            }
            AgentMessage::Standard(_) | AgentMessage::Custom(_) => None,
        })??;
        let (last_timestamp, context) = assistant;
        let last_timestamp = u64::try_from(last_timestamp).ok()?;
        let idle_ms = now_ms.checked_sub(last_timestamp)?;
        if idle_ms <= RESUME_IDLE_MS || context < RESUME_MIN_CONTEXT {
            return None;
        }
        let mins = (idle_ms + 30_000) / 60_000;
        let gap = if mins < 120 {
            format!("{mins} min")
        } else if mins < 2_880 {
            format!("{} h", (mins + 30) / 60)
        } else {
            format!("{} days", (mins + 720) / 1_440)
        };
        let approx_k = (context + 500) / 1_000;
        let text = format!(
            "chisle: {gap} idle, so the prompt cache has expired. This turn re-sends the whole              ~{approx_k}k-token context and every later turn re-reads it.              Run /compact to continue from a summary, or /clear if this is a new task."
        );
        Some(CustomMessage {
            custom_type: RESUME_NUDGE_CUSTOM_TYPE.to_string(),
            content: pa_types::ai::UserContent::Text(text),
            display: true,
            details: None,
            timestamp: now_ms,
            rest: serde_json::Map::default(),
        })
    }

    /// Wrap the loop's `after_tool_call` hook: `inner` runs first, and a
    /// result it already rewrote is left alone. `inner` returns unchanged
    /// when compression is disabled.
    #[must_use]
    pub fn wrap_after_tool_call(
        self: &Arc<Self>,
        inner: Option<AfterToolCallFn>,
    ) -> Option<AfterToolCallFn> {
        if !self.config.compress.enabled {
            return inner;
        }
        let session = Arc::clone(self);
        Some(Arc::new(move |context, signal| {
            let session = Arc::clone(&session);
            let inner = inner.clone();
            Box::pin(async move {
                let overrides = match &inner {
                    Some(inner) => inner(context.clone(), signal).await?,
                    None => None,
                };
                if overrides
                    .as_ref()
                    .is_some_and(|result| result.content.is_some())
                    || !session.is_active()
                    || !session
                        .config
                        .compress
                        .tool_allowed(&context.tool_call.name)
                {
                    return Ok(overrides);
                }
                let command = match &context.args {
                    serde_json::Value::Object(map) => map
                        .get("command")
                        .and_then(serde_json::Value::as_str)
                        .map(str::to_string),
                    serde_json::Value::String(raw) => {
                        serde_json::from_str::<serde_json::Value>(raw)
                            .ok()
                            .and_then(|val| {
                                val.get("command")
                                    .and_then(serde_json::Value::as_str)
                                    .map(str::to_string)
                            })
                    }
                    serde_json::Value::Null
                    | serde_json::Value::Bool(_)
                    | serde_json::Value::Number(_)
                    | serde_json::Value::Array(_) => None,
                };
                let Some(content) = session.compress(
                    &context.tool_call.name,
                    &context.tool_call.id,
                    command.as_deref(),
                    &context.result.content,
                    &context.context.messages,
                ) else {
                    return Ok(overrides);
                };
                let mut result = overrides.unwrap_or_else(AfterToolCallResult::default);
                result.content = Some(content);
                Ok(Some(result))
            })
        }))
    }

    /// Compressed content blocks, or `None` when no block got smaller.
    fn compress(
        &self,
        tool_name: &str,
        tool_call_id: &str,
        command: Option<&str>,
        content: &[ToolResultContent],
        messages: &[AgentMessage],
    ) -> Option<Vec<ToolResultContent>> {
        let compress = &self.config.compress;
        let mut changed = false;
        let blocks = content
            .iter()
            .enumerate()
            .map(|(index, block)| {
                let ToolResultContent::Text(text_block) = block else {
                    return block.clone();
                };
                let text = &text_block.text;
                let text_chars = text.chars().count();
                let updated = self
                    .duplicate(tool_name, tool_call_id, index, text, messages)
                    .or_else(|| {
                        transform(
                            text,
                            TransformOptions {
                                limits: compress.limits,
                                scrub: compress.scrub,
                                filters: compress.filters,
                                command,
                            },
                            |kept| self.spill(tool_name, kept),
                        )
                    });
                match updated {
                    Some(updated) if updated.chars().count() < text_chars => {
                        changed = true;
                        self.saved_chars
                            .fetch_add(text_chars - updated.chars().count(), Ordering::Relaxed);
                        let mut text_block = text_block.clone();
                        text_block.text = updated;
                        ToolResultContent::Text(text_block)
                    }
                    Some(_) | None => block.clone(),
                }
            })
            .collect();
        changed.then_some(blocks)
    }

    /// The duplicate marker when this block is byte-identical to the tool's
    /// last full output and that output is still in the context (a
    /// compaction drops it, so the marker would point at nothing).
    fn duplicate(
        &self,
        tool_name: &str,
        tool_call_id: &str,
        index: usize,
        text: &str,
        messages: &[AgentMessage],
    ) -> Option<String> {
        if !self.config.compress.dedup || text.chars().count() < DEDUP_MIN {
            return None;
        }
        let hash = crate::sol::sha256_hex(text.as_bytes());
        let mut seen = self
            .seen
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let key = format!("{tool_name}:{index}");
        let still_in_context = |id: &str| {
            messages.iter().any(|message| {
                matches!(message, AgentMessage::Standard(Message::ToolResult(result)) if result.tool_call_id == id)
            })
        };
        if let Some(previous) = seen.get(&key) {
            if previous.hash == hash && still_in_context(&previous.tool_call_id) {
                return Some(duplicate_marker(
                    tool_name,
                    text,
                    self.spill(tool_name, text).as_deref(),
                ));
            }
        }
        seen.insert(
            key,
            Seen {
                hash,
                tool_call_id: tool_call_id.to_string(),
            },
        );
        None
    }

    /// Write the recovery copy atomically, refusing symlinks beneath the
    /// artifact root; keeps the newest `SPILL_KEEP` regular `.txt` files.
    fn spill(&self, tool_name: &str, text: &str) -> Option<PathBuf> {
        static SPILL_NONCE: AtomicUsize = AtomicUsize::new(0);
        if !self.config.compress.spill {
            return None;
        }
        let dir = self.spill_dir.as_ref()?;
        let write = || -> std::io::Result<Option<PathBuf>> {
            std::fs::create_dir_all(dir)?;
            // `artifact_dir` (parent) may itself be a symlink (e.g. stowed dotfiles);
            // `chisle-spill` beneath it must be a real directory, never a symlink.
            let dir_meta = std::fs::symlink_metadata(dir)?;
            if !dir_meta.is_dir() || dir_meta.file_type().is_symlink() {
                return Ok(None);
            }
            let hash = crate::sol::sha256_hex(text.as_bytes());
            let tool: String = tool_name
                .chars()
                .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
                .collect();
            let tool = if tool.is_empty() {
                "tool".to_string()
            } else {
                tool
            };
            let file = dir.join(format!("{tool}-{}.txt", &hash[..12]));
            let existing = match std::fs::symlink_metadata(&file) {
                Ok(meta) if meta.is_file() && !meta.file_type().is_symlink() => true,
                Ok(_) => return Ok(None),
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
                Err(error) => return Err(error),
            };
            if !existing {
                let nonce = SPILL_NONCE.fetch_add(1, Ordering::Relaxed);
                let temp = dir.join(format!(
                    ".{tool}-{}.{}.{nonce}.tmp",
                    &hash[..12],
                    std::process::id()
                ));
                let write_temp = (|| -> std::io::Result<()> {
                    let mut open = std::fs::OpenOptions::new();
                    open.write(true).create_new(true);
                    crate::platform::perms::set_private_mode(&mut open);
                    let mut handle = open.open(&temp)?;
                    handle.write_all(text.as_bytes())?;
                    Ok(())
                })();
                if let Err(error) = write_temp {
                    let _ = std::fs::remove_file(&temp);
                    return Err(error);
                }
                match std::fs::symlink_metadata(&file) {
                    Ok(meta) if !meta.is_file() || meta.file_type().is_symlink() => {
                        let _ = std::fs::remove_file(&temp);
                        return Ok(None);
                    }
                    Ok(_) => {}
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                    Err(error) => {
                        let _ = std::fs::remove_file(&temp);
                        return Err(error);
                    }
                }
                if let Err(error) = crate::platform::rename_onto(&temp, &file) {
                    let _ = std::fs::remove_file(&temp);
                    return Err(error);
                }
            }
            let mut files: Vec<(std::time::SystemTime, PathBuf)> = std::fs::read_dir(dir)?
                .filter_map(Result::ok)
                .filter_map(|entry| {
                    let path = entry.path();
                    if path.extension().is_none_or(|ext| ext != "txt") {
                        return None;
                    }
                    let meta = std::fs::symlink_metadata(&path).ok()?;
                    if !meta.is_file() || meta.file_type().is_symlink() {
                        return None;
                    }
                    Some((meta.modified().ok()?, path))
                })
                .collect();
            files.sort_by_key(|file| std::cmp::Reverse(file.0));
            for (_, stale) in files.into_iter().skip(SPILL_KEEP) {
                let _ = std::fs::remove_file(stale);
            }
            Ok(Some(file))
        };
        match write() {
            Ok(file) => file,
            Err(error) => {
                tracing::debug!(%error, "chisle spill failed; eliding without a recovery copy");
                None
            }
        }
    }
}

fn now_millis() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |duration| {
            u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
        })
}

#[cfg(test)]
mod tests;
