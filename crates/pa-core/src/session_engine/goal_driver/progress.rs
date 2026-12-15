//! The goal mint's progress gate: the just-settled turn's examination —
//! the terminal kill, the quota-park refusal window, the durable
//! no-progress streak with its doubling backoff, and the order-safety
//! rules.

use super::{now_millis, GoalDriver};
use crate::goals::{GoalState, GoalStatus};
use crate::session::manager::SessionManager;
use crate::session_engine::provider_retry::provider_stream_failure_kind;

/// How many consecutive no-output turns the mint tolerates before the
/// goal finishes.
pub(crate) const CONTINUATION_NO_PROGRESS_CAP: u32 = 3;

/// The backoff base for consecutive no-output turns (10s, 20s, 40s ...):
/// each retry of a no-progress continuation waits twice as long.
pub(crate) const CONTINUATION_NO_PROGRESS_BACKOFF_BASE_MS: u64 = 10_000;

/// The goal's terminal reason when the no-progress streak reaches the cap.
pub const CONTINUATION_NO_PROGRESS_CAP_REASON: &str =
    "Goal continuation cap reached: consecutive turns made no progress";

/// Consecutive tool-less `[goal: continuation]` turns before the goal
/// auto-pauses (catches "Nothing has changed, still waiting..." tight loops).
pub const IDLE_CONTINUATION_PAUSE_CAP: u32 = 3;

/// The durable reason recorded when repeated tool-less continuations pause a goal.
pub const IDLE_CONTINUATION_PAUSE_REASON: &str =
    "Paused after 3 consecutive goal continuation turns without tool calls";

/// The durable one-shot wake's cron label: the daemon's boundary sites arm a
/// one-shot cron at [`GoalDriver::backoff_wake_at`], so the backoff retry actually runs.
pub const GOAL_BACKOFF_WAKE_CRON_LABEL: &str = "goal-backoff-wake";

/// The wake marker prompt: the scheduler fires it into the follow-up lane;
/// its turn re-probes the provider and re-consults the mint.
pub const GOAL_BACKOFF_WAKE_MARKER_TEXT: &str = "<goal_backoff_wake>\nThe goal continuation backoff window (the consecutive-no-progress cap) has elapsed; this wake is automatic. Continue the goal work from where it stopped.\n</goal_backoff_wake>";

/// The fallback wake's cron label: when the quiescence gate defers a goal
/// continuation behind live background work (a `bash()` handle or a
/// detached cell), the daemon arms a one-shot cron one
/// [`GOAL_BACKGROUND_SKIP_WINDOW_MS`] out, so work that never completes
/// cannot stall the goal without the model hearing of it.
pub const GOAL_BACKGROUND_SKIP_WAKE_CRON_LABEL: &str = "goal-background-skip-wake";

/// The fallback wake's window: the wake fires one marker turn this long
/// after a deferral starts, once per deferral (the marker turn's own
/// boundary does not re-arm it). Five minutes is generous to legitimate
/// long builds; the work's own completion notice (`[bash-done]` or the
/// cell's) is still the normal, immediate wake.
pub const GOAL_BACKGROUND_SKIP_WINDOW_MS: u64 = 5 * 60 * 1000;

/// The fallback wake's marker prompt: honest about why it fired, and that
/// the work's completion notice still arrives separately.
pub const GOAL_BACKGROUND_SKIP_WAKE_MARKER_TEXT: &str = "<goal_background_skip_wake>\nThe background-work skip window has elapsed; this wake is automatic. Live background work (a bash() shell or a backgrounded cell) still holds the goal continuation. Continue the goal work from where it stopped; its completion notification still arrives when it ends.\n</goal_background_skip_wake>";

/// Whether the turn produced any output: an EMPTY content block list OR one
/// whose every block is empty (the abort corpse's single empty text part).
#[must_use]
pub fn turn_produced_no_output(message: &pa_agent::types::AssistantMessage) -> bool {
    message.content.iter().all(|part| match part {
        pa_agent::types::AssistantContent::Text(text) => text.text.is_empty(),
        pa_agent::types::AssistantContent::Thinking(thinking) => thinking.thinking.is_empty(),
        pa_agent::types::AssistantContent::ToolCall(_) => false,
    })
}

fn is_minted_goal_continuation_details(details: Option<&serde_json::Value>) -> bool {
    let Some(details) = details else {
        return false;
    };
    let is_continuation =
        details.get("kind").and_then(serde_json::Value::as_str) == Some("continuation");
    // Initial `/goal` start prompts carry `continuationsUsed: 0`; only minted
    // continuations (`continuationsUsed >= 1`) count toward the idle streak.
    let minted = details
        .get("continuationsUsed")
        .and_then(serde_json::Value::as_u64)
        .is_some_and(|count| count > 0);
    is_continuation && minted
}

/// Whether `turn` was driven directly by a minted `[goal: continuation]` prompt
/// (`continuationsUsed > 0`) and finished without executing any tool calls
/// (text/thinking only). Normal turns that run tools before emitting a final
/// text summary, and initial `/goal` start turns, return `false`.
#[must_use]
pub fn turn_was_toolless_continuation(
    session: &SessionManager,
    turn: &pa_agent::types::AssistantMessage,
) -> bool {
    if turn.stop_reason == pa_agent::types::StopReason::Error || turn_produced_no_output(turn) {
        return false;
    }
    if turn
        .content
        .iter()
        .any(|part| matches!(part, pa_agent::types::AssistantContent::ToolCall(_)))
    {
        return false;
    }
    for entry in session.get_branch(None).into_iter().rev() {
        match entry {
            pa_types::session::FileEntry::Message { message, .. } => match &message {
                pa_types::session::AgentMessage::ToolResult(_)
                | pa_types::session::AgentMessage::BashExecution(_)
                | pa_types::session::AgentMessage::User(_) => return false,
                pa_types::session::AgentMessage::Assistant(assistant) => {
                    if assistant.content.iter().any(|part| {
                        matches!(part, pa_types::ai::AssistantContentBlock::ToolCall(_))
                    }) {
                        return false;
                    }
                }
                pa_types::session::AgentMessage::Custom(custom) => {
                    if custom.custom_type == crate::goals::GOAL_CONTEXT_CUSTOM_TYPE {
                        return is_minted_goal_continuation_details(custom.details.as_ref());
                    }
                    if matches!(
                        custom.custom_type.as_str(),
                        "agent_message"
                            | "heartbeat_prompt"
                            | "async_bash_completion"
                            | "agent_inbox_notice"
                    ) {
                        return false;
                    }
                }
                pa_types::session::AgentMessage::BranchSummary(_)
                | pa_types::session::AgentMessage::CompactionSummary(_) => {}
            },
            pa_types::session::FileEntry::CustomMessage { payload, .. } => {
                if payload.custom_type == crate::goals::GOAL_CONTEXT_CUSTOM_TYPE {
                    return is_minted_goal_continuation_details(payload.details.as_ref());
                }
                if matches!(
                    payload.custom_type.as_str(),
                    "agent_message"
                        | "heartbeat_prompt"
                        | "async_bash_completion"
                        | "agent_inbox_notice"
                ) {
                    return false;
                }
            }
            pa_types::session::FileEntry::Header { .. }
            | pa_types::session::FileEntry::ToolStarted { .. }
            | pa_types::session::FileEntry::ToolProgress { .. }
            | pa_types::session::FileEntry::ThinkingLevelChange { .. }
            | pa_types::session::FileEntry::ModelChange { .. }
            | pa_types::session::FileEntry::ServiceTierChange { .. }
            | pa_types::session::FileEntry::Compaction { .. }
            | pa_types::session::FileEntry::BranchSummary { .. }
            | pa_types::session::FileEntry::Custom { .. }
            | pa_types::session::FileEntry::Label { .. }
            | pa_types::session::FileEntry::SessionInfo { .. }
            | pa_types::session::FileEntry::SessionState { .. }
            | pa_types::session::FileEntry::ChildUsageAttributed { .. }
            | pa_types::session::FileEntry::GitState { .. }
            | pa_types::session::FileEntry::Unknown { .. } => {}
        }
    }
    false
}

/// The just-settled turn's provider-failure text on a terminal failure (stop
/// reason `error`, a stream failure outside the quota-park class).
#[must_use]
pub fn terminal_provider_failure(message: &pa_agent::types::AssistantMessage) -> Option<String> {
    if message.stop_reason != pa_agent::types::StopReason::Error {
        return None;
    }
    // The diagnostic is consulted ONLY to exclude the quota-park
    // class.
    if provider_stream_failure_kind(message).as_deref() == Some("rate_limit") {
        return None;
    }
    Some(
        message
            .error_message
            .clone()
            .filter(|error| !error.is_empty())
            .unwrap_or_else(|| "Assistant response failed".to_string()),
    )
}

impl GoalDriver {
    /// The mint's progress gate: examine the just-settled turn and report
    /// whether the mint may proceed. Every refusal arm persists its own
    /// state change before returning `false`.
    ///
    /// # Errors
    ///
    /// Returns the error when a state transition fails to persist.
    pub(super) fn progress_gate(
        &mut self,
        session: &mut SessionManager,
        turn: &pa_agent::types::AssistantMessage,
    ) -> anyhow::Result<bool> {
        // Only a turn THIS goal's lifetime produced can judge it: a leftover
        // corpse from BEFORE the goal began must not finish the fresh goal.
        let turn_is_this_goals = self
            .state
            .created_at
            .is_none_or(|created_at| turn.timestamp > created_at as i64);
        // The examined-turn gate: a row the driver has already judged never
        // re-enters the progress machinery — without it the failed pair's
        // removal would expose the earlier progress row and reset the streak.
        let turn_is_new = self
            .counted_no_progress_turn_ms
            .is_none_or(|examined| turn.timestamp > examined);
        // The TERMINAL kill is UNCONDITIONAL — outside the examined gate: a
        // timestamp dedup is not a total order across settle paths — a terminal
        // error sharing (or preceding) the examined turn must still refuse.
        if turn_is_this_goals {
            if let Some(error) = terminal_provider_failure(turn) {
                self.finish_for_terminal_message(
                    session,
                    pa_types::ai::StopReason::Error,
                    Some(&error),
                )?;
                return Ok(false);
            }
        }
        if turn_is_this_goals && turn_is_new {
            // A parked corpse never consumes the no-progress budget. The refusal
            // STICKS through the PARKED-REFUSAL window, NOT the backoff window — a
            // probe wake must never be scheduled into the parked session.
            if provider_stream_failure_kind(turn).as_deref() == Some("rate_limit") {
                self.counted_no_progress_turn_ms = Some(turn.timestamp);
                // An earlier strike's backoff window CLEARS here: the parked session
                // owns the retry cadence; the durable streak carries the strike.
                self.no_progress_backoff_until_ms = 0;
                self.parked_refusal_until_ms =
                    now_millis() + CONTINUATION_NO_PROGRESS_BACKOFF_BASE_MS;
                return Ok(false);
            }
            if turn_produced_no_output(turn) {
                // The turn produced no output: count it and arm the doubling
                // backoff window; at the cap the goal finishes.
                self.counted_no_progress_turn_ms = Some(turn.timestamp);
                self.no_progress_streak += 1;
                self.no_progress_backoff_until_ms = now_millis()
                    + CONTINUATION_NO_PROGRESS_BACKOFF_BASE_MS
                        * 2u64.saturating_pow(self.no_progress_streak.saturating_sub(1));
                // The streak AND the examined-turn key persist with the goal
                // state: the same corpse never strikes twice.
                self.set_state(
                    session,
                    GoalState {
                        no_progress_streak: Some(self.no_progress_streak),
                        no_progress_turn_ms: Some(turn.timestamp),
                        ..self.state.clone()
                    },
                )?;
                if self.no_progress_streak >= CONTINUATION_NO_PROGRESS_CAP {
                    let reason = CONTINUATION_NO_PROGRESS_CAP_REASON.to_string();
                    self.set_state(
                        session,
                        GoalState {
                            active: false,
                            status: GoalStatus::Error,
                            no_progress_streak: Some(self.no_progress_streak),
                            last_reason: Some(reason.clone()),
                            last_error: Some(reason),
                            ..self.state.clone()
                        },
                    )?;
                    return Ok(false);
                }
                return Ok(false);
            }
            // The turn produced output: the error/empty streak resets and any
            // armed backoff window clears — and the reset persists.
            if self.no_progress_streak != 0 {
                self.no_progress_streak = 0;
                self.no_progress_backoff_until_ms = 0;
                self.parked_refusal_until_ms = 0;
                self.counted_no_progress_turn_ms = Some(turn.timestamp);
                self.set_state(
                    session,
                    GoalState {
                        no_progress_streak: Some(0),
                        no_progress_turn_ms: Some(turn.timestamp),
                        ..self.state.clone()
                    },
                )?;
            }
            if turn_was_toolless_continuation(session, turn) {
                self.counted_no_progress_turn_ms = Some(turn.timestamp);
                self.idle_continuation_streak += 1;
                if self.idle_continuation_streak >= IDLE_CONTINUATION_PAUSE_CAP {
                    self.pause(session, IDLE_CONTINUATION_PAUSE_REASON)?;
                    return Ok(false);
                }
                return Ok(true);
            }
            self.idle_continuation_streak = 0;
        }
        Ok(true)
    }
}
