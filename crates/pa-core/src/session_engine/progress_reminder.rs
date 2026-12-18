//! Zero-extra-call silent-progress reminder for root interactive turns.
//!
//! Tracks how long a root interactive session's current turn has executed
//! tool-calling assistant responses without emitting user-facing text. Once
//! either [`SILENT_TOOL_RESPONSES`] silent tool responses or [`SILENT_SECONDS`]
//! of silence elapse, the next LLM request in the same turn receives a concise
//! ephemeral `[progress-reminder]` note via `transform_context` — zero extra
//! model calls, never persisted to the transcript, and skipped for subagents
//! (`depth > 0`), factory/refine children, and daemonless print runs.

use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use pa_agent::agent_loop::TransformContextFn;
use pa_agent::types::{
    AgentEvent, AgentMessage, AssistantContent, AssistantMessage, Message, StopReason,
};

/// Prefix marking the ephemeral silent-progress reminder line.
pub const PROGRESS_REMINDER_PREFIX: &str = "[progress-reminder]";

/// Ephemeral reminder injected when a root interactive turn goes silent.
pub const PROGRESS_REMINDER_NOTE: &str = "[progress-reminder] The user hasn't heard from you in a while. As you continue, keep them updated when there's something to tell: a finding, a change of plan, or a blocker. One short sentence is enough; don't narrate internal deliberation or invent progress. If work remains, include the update with your next tool call in the same response.";

/// Consecutive silent tool-calling responses before a reminder rides the next request.
pub const SILENT_TOOL_RESPONSES: usize = 5;

/// Wall-clock silence duration (with at least one silent tool response) before reminding.
pub const SILENT_SECONDS: Duration = Duration::from_secs(60);

/// Maximum reminders injected within a single user turn without an intervening update.
pub const MAX_REMINDERS_PER_TURN: usize = 3;

/// Whether a session is a root interactive session eligible for silent-progress reminders.
#[must_use]
pub fn is_root_interactive_session(
    rlm_depth: Option<u32>,
    daemonless: bool,
    factory_child: bool,
    refine_child: bool,
) -> bool {
    rlm_depth.unwrap_or(0) == 0 && !daemonless && !factory_child && !refine_child
}

/// Per-turn silence budget; tool calls and reasoning blocks are not user-facing updates.
#[derive(Debug)]
pub struct ProgressReminderState {
    since: Instant,
    silent_responses: usize,
    reminders_sent: usize,
}

impl ProgressReminderState {
    #[must_use]
    pub fn new(now: Instant) -> Self {
        Self {
            since: now,
            silent_responses: 0,
            reminders_sent: 0,
        }
    }

    /// Reset the silence budget at the start of a new user turn.
    pub fn reset(&mut self, now: Instant) {
        self.since = now;
        self.silent_responses = 0;
        self.reminders_sent = 0;
    }

    /// Observe a completed assistant message in the active turn.
    pub fn observe_assistant_message(&mut self, message: &AssistantMessage, now: Instant) {
        if matches!(message.stop_reason, StopReason::Error | StopReason::Aborted) {
            return;
        }
        let has_user_text = message.content.iter().any(
            |block| matches!(block, AssistantContent::Text(text) if !text.text.trim().is_empty()),
        );
        if has_user_text {
            self.since = now;
            self.silent_responses = 0;
            self.reminders_sent = 0;
            return;
        }
        let has_tool_call = message
            .content
            .iter()
            .any(|block| matches!(block, AssistantContent::ToolCall(_)));
        if has_tool_call {
            self.silent_responses += 1;
        }
    }

    /// Observe a loop event, updating the silence budget on completed assistant messages.
    pub fn observe_event(&mut self, event: &AgentEvent, now: Instant) {
        if let AgentEvent::MessageEnd {
            message: AgentMessage::Standard(Message::Assistant(assistant)),
        } = event
        {
            self.observe_assistant_message(assistant, now);
        }
    }

    /// Return a reminder note if the silence budget is exceeded, re-arming from `now`.
    pub fn take_reminder(&mut self, now: Instant) -> Option<&'static str> {
        if self.silent_responses == 0 || self.reminders_sent >= MAX_REMINDERS_PER_TURN {
            return None;
        }
        let elapsed = now.saturating_duration_since(self.since);
        if self.silent_responses < SILENT_TOOL_RESPONSES && elapsed < SILENT_SECONDS {
            return None;
        }
        self.reminders_sent += 1;
        // Re-arm from this reminder so time-based reminders cannot pile up on back-to-back tool calls.
        self.silent_responses = 0;
        self.since = now;
        Some(PROGRESS_REMINDER_NOTE)
    }
}

/// Wrap `inner` so root interactive turns receive an ephemeral `[progress-reminder]`
/// at the tail of `messages` when `state` is `Some` and the silence budget fires.
pub fn wrap_transform_context(
    state: Option<Arc<Mutex<ProgressReminderState>>>,
    inner: TransformContextFn,
) -> TransformContextFn {
    let Some(state) = state else {
        return inner;
    };
    Arc::new(move |messages, model, signal| {
        let state = Arc::clone(&state);
        let transformed = inner(messages, model, signal);
        Box::pin(async move {
            let mut out = transformed.await?;
            let note = state
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take_reminder(Instant::now());
            if let Some(note) = note {
                out.push(AgentMessage::user(note));
            }
            Ok(out)
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use pa_agent::types::{Model, TextContent, ThinkingContent, ToolCall, Usage, UserContent};

    fn assistant_msg(content: Vec<AssistantContent>, stop_reason: StopReason) -> AssistantMessage {
        AssistantMessage {
            content,
            api: "anthropic-messages".into(),
            provider: "anthropic".into(),
            model: "claude-sonnet".into(),
            response_model: None,
            response_id: None,
            diagnostics: None,
            usage: Usage::zero(),
            stop_reason,
            stop_reason_raw: None,
            error_message: None,
            timestamp: 1,
        }
    }

    fn silent_tool_turn() -> AssistantMessage {
        assistant_msg(
            vec![
                AssistantContent::Thinking(ThinkingContent {
                    thinking: "internal deliberation".into(),
                    thinking_signature: None,
                    redacted: None,
                }),
                AssistantContent::Text(TextContent {
                    text: "   
 "
                    .into(),
                    text_signature: None,
                }),
                AssistantContent::ToolCall(ToolCall {
                    id: "call_1".into(),
                    name: "python_repl".into(),
                    arguments: serde_json::json!({"code": "1 + 1"}),
                    thought_signature: None,
                }),
            ],
            StopReason::ToolUse,
        )
    }

    fn visible_update_turn() -> AssistantMessage {
        assistant_msg(
            vec![
                AssistantContent::Text(TextContent {
                    text: "Found the failing test; patching the parser now.".into(),
                    text_signature: None,
                }),
                AssistantContent::ToolCall(ToolCall {
                    id: "call_2".into(),
                    name: "python_repl".into(),
                    arguments: serde_json::json!({"code": "2 + 2"}),
                    thought_signature: None,
                }),
            ],
            StopReason::ToolUse,
        )
    }

    #[test]
    fn eligibility_restricts_reminders_to_root_interactive_sessions() {
        assert!(is_root_interactive_session(None, false, false, false));
        assert!(is_root_interactive_session(Some(0), false, false, false));
        assert!(!is_root_interactive_session(Some(1), false, false, false));
        assert!(!is_root_interactive_session(Some(0), true, false, false));
        assert!(!is_root_interactive_session(Some(0), false, true, false));
        assert!(!is_root_interactive_session(Some(0), false, false, true));
    }

    #[test]
    fn fires_after_silent_tool_threshold_and_respects_max_reminders_cap() {
        let t0 = Instant::now();
        let mut state = ProgressReminderState::new(t0);

        // First 4 silent tool turns stay quiet.
        for i in 0..(SILENT_TOOL_RESPONSES - 1) {
            state
                .observe_assistant_message(&silent_tool_turn(), t0 + Duration::from_secs(i as u64));
            assert_eq!(
                state.take_reminder(t0 + Duration::from_secs(i as u64)),
                None
            );
        }

        // 5th silent tool turn triggers reminder #1 and re-arms.
        let t1 = t0 + Duration::from_secs(10);
        state.observe_assistant_message(&silent_tool_turn(), t1);
        assert_eq!(state.take_reminder(t1), Some(PROGRESS_REMINDER_NOTE));
        assert_eq!(state.take_reminder(t1), None);

        // Trigger reminders #2 and #3 via time threshold, then hit the cap.
        let mut cursor = t1;
        for _ in 1..MAX_REMINDERS_PER_TURN {
            cursor += SILENT_SECONDS;
            state.observe_assistant_message(&silent_tool_turn(), cursor);
            assert_eq!(state.take_reminder(cursor), Some(PROGRESS_REMINDER_NOTE));
        }

        // Further silence is capped until visible user-facing text or turn reset.
        cursor += SILENT_SECONDS;
        for _ in 0..SILENT_TOOL_RESPONSES {
            state.observe_assistant_message(&silent_tool_turn(), cursor);
        }
        assert_eq!(state.take_reminder(cursor), None);

        // Visible text resets the budget so a later silence stretch can remind again.
        cursor += Duration::from_secs(5);
        state.observe_assistant_message(&visible_update_turn(), cursor);
        cursor += SILENT_SECONDS;
        state.observe_assistant_message(&silent_tool_turn(), cursor);
        assert_eq!(state.take_reminder(cursor), Some(PROGRESS_REMINDER_NOTE));
    }

    #[test]
    fn elapsed_time_requires_at_least_one_silent_turn_and_rearms_cleanly() {
        let t0 = Instant::now();
        let mut state = ProgressReminderState::new(t0);

        // Time alone with zero silent tool responses never fires.
        assert_eq!(
            state.take_reminder(t0 + SILENT_SECONDS + Duration::from_secs(5)),
            None
        );

        // One silent tool turn after 60s fires once, then immediate next silent turn does not pile up.
        let t1 = t0 + SILENT_SECONDS;
        state.observe_assistant_message(&silent_tool_turn(), t1);
        assert_eq!(state.take_reminder(t1), Some(PROGRESS_REMINDER_NOTE));

        let t2 = t1 + Duration::from_secs(2);
        state.observe_assistant_message(&silent_tool_turn(), t2);
        assert_eq!(state.take_reminder(t2), None);
    }

    #[tokio::test]
    async fn transform_appends_ephemeral_reminder_without_mutating_prefix_and_skips_when_disabled()
    {
        let state = Arc::new(Mutex::new(ProgressReminderState::new(Instant::now())));
        for _ in 0..SILENT_TOOL_RESPONSES {
            state
                .lock()
                .unwrap()
                .observe_assistant_message(&silent_tool_turn(), Instant::now());
        }

        let initial = vec![AgentMessage::user("investigate the failure")];
        let model = Model::unknown();
        let signal = pa_agent::abort::AbortController::new().signal();

        // Disabled (e.g. subagent): pass-through.
        let disabled = wrap_transform_context(
            None,
            crate::session_engine::request_timing::pass_through_transform(),
        );
        let untouched = disabled(initial.clone(), &model, signal.clone())
            .await
            .expect("ok");
        assert_eq!(untouched, initial);

        // Enabled (root interactive): appends reminder once at tail without touching prefix.
        let enabled = wrap_transform_context(
            Some(Arc::clone(&state)),
            crate::session_engine::request_timing::pass_through_transform(),
        );
        let projected = enabled(initial.clone(), &model, signal.clone())
            .await
            .expect("ok");
        assert_eq!(projected.len(), initial.len() + 1);
        assert_eq!(&projected[..initial.len()], &initial[..]);
        let AgentMessage::Standard(Message::User(tail)) = projected.last().unwrap() else {
            panic!("expected user reminder tail");
        };
        let UserContent::Text(text) = &tail.content else {
            panic!("expected text reminder");
        };
        assert_eq!(text, PROGRESS_REMINDER_NOTE);

        // Next call without further silence emits nothing.
        let second = enabled(initial.clone(), &model, signal).await.expect("ok");
        assert_eq!(second, initial);
    }
}
