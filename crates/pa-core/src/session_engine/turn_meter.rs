//! Compact 1-line model-visible per-turn token/cost/time meter.
//!
//! Appends a single ephemeral `[turn-meter]` line at the tail of the LLM
//! context before each turn after at least one completed assistant response
//! with recorded token usage. Because injection happens inside
//! `transform_context`, earlier messages stay byte-identical (preserving prompt
//! caches) and persisted session transcripts never accumulate stale meter rows.

use std::sync::Arc;
use std::time::{Duration, Instant};

use pa_agent::agent_loop::TransformContextFn;
use pa_agent::types::{AgentMessage, Message, StopReason};

/// Prefix marking the model-visible per-turn resource meter line.
pub const TURN_METER_PREFIX: &str = "[turn-meter]";

/// Aggregated session usage metrics shown in the 1-line turn meter.
#[derive(Debug, Clone, PartialEq)]
pub struct TurnMeterStats {
    /// Count of completed non-error assistant turns in context.
    pub turns: usize,
    /// Context tokens occupied by the most recent completed assistant turn.
    pub context_tokens: u64,
    /// Active model context window, when known and non-zero.
    pub context_window: Option<u64>,
    /// Cumulative input tokens across completed turns (including cache read/write).
    pub total_input_tokens: u64,
    /// Cumulative cache-read tokens across completed turns.
    pub total_cached_tokens: u64,
    /// Cumulative output tokens across completed turns.
    pub total_output_tokens: u64,
    /// Cumulative USD cost across completed turns.
    pub total_cost_usd: f64,
    /// Wall-clock duration elapsed since the session engine started.
    pub elapsed: Duration,
}

/// Compute [`TurnMeterStats`] from the active loop messages.
///
/// Returns `None` before any completed non-error assistant turn has recorded
/// non-zero token usage (keeping turn 1 and zero-usage mock sessions quiet).
#[must_use]
pub fn compute_turn_meter_stats(
    messages: &[AgentMessage],
    context_window: Option<u64>,
    elapsed: Duration,
) -> Option<TurnMeterStats> {
    let mut turns = 0usize;
    let mut last_context_tokens = 0u64;
    let mut total_input_tokens = 0u64;
    let mut total_cached_tokens = 0u64;
    let mut total_output_tokens = 0u64;
    let mut total_cost_usd = 0.0f64;

    for message in messages {
        let AgentMessage::Standard(Message::Assistant(assistant)) = message else {
            continue;
        };
        if matches!(
            assistant.stop_reason,
            StopReason::Error | StopReason::Aborted
        ) {
            continue;
        }
        turns += 1;
        let usage = &assistant.usage;
        let turn_context = if usage.total_tokens > 0 {
            usage.total_tokens
        } else {
            usage
                .input
                .saturating_add(usage.output)
                .saturating_add(usage.cache_read)
                .saturating_add(usage.cache_write)
        };
        if turn_context > 0 {
            last_context_tokens = turn_context;
        }
        total_input_tokens = total_input_tokens.saturating_add(
            usage
                .input
                .saturating_add(usage.cache_read)
                .saturating_add(usage.cache_write),
        );
        total_cached_tokens = total_cached_tokens.saturating_add(usage.cache_read);
        total_output_tokens = total_output_tokens.saturating_add(usage.output);
        if usage.cost.total.is_finite() && usage.cost.total > 0.0 {
            total_cost_usd += usage.cost.total;
        }
    }

    if turns == 0
        || (last_context_tokens == 0 && total_input_tokens == 0 && total_output_tokens == 0)
    {
        return None;
    }

    Some(TurnMeterStats {
        turns,
        context_tokens: last_context_tokens,
        context_window: context_window.filter(|&w| w > 0),
        total_input_tokens,
        total_cached_tokens,
        total_output_tokens,
        total_cost_usd,
        elapsed,
    })
}

fn format_commas(value: u64) -> String {
    let digits = value.to_string();
    let len = digits.len();
    let mut out = String::with_capacity(len + len / 3);
    for (idx, ch) in digits.chars().enumerate() {
        if idx > 0 && (len - idx).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

/// Format [`TurnMeterStats`] as a single compact model-visible line.
#[must_use]
pub fn format_turn_meter(stats: &TurnMeterStats) -> String {
    let used = format_commas(stats.context_tokens);
    let window = stats
        .context_window
        .filter(|&w| w > 0)
        .map(|w| format!(" / {}", format_commas(w)))
        .unwrap_or_default();
    let total_in = format_commas(stats.total_input_tokens);
    let cached = format_commas(stats.total_cached_tokens);
    let total_out = format_commas(stats.total_output_tokens);
    let cost = if stats.total_cost_usd > 0.0 {
        format!(" | ${:.2}", stats.total_cost_usd)
    } else {
        String::new()
    };
    let minutes = stats.elapsed.as_secs_f64() / 60.0;
    format!(
        "{TURN_METER_PREFIX} turn {} | context {used}{window} tokens | total in {total_in} (cached {cached}) out {total_out}{cost} | {minutes:.1} min elapsed",
        stats.turns,
    )
}

/// Wrap `inner` so every LLM turn after a completed turn with recorded usage
/// carries a trailing 1-line `[turn-meter]` note when `enabled()` is true.
pub fn wrap_transform_context(
    enabled: Arc<dyn Fn() -> bool + Send + Sync>,
    session_started_at: Instant,
    inner: TransformContextFn,
) -> TransformContextFn {
    Arc::new(move |messages, model, signal| {
        let enabled = Arc::clone(&enabled);
        let context_window = (model.context_window > 0).then_some(model.context_window);
        let transformed = inner(messages, model, signal);
        Box::pin(async move {
            let mut out = transformed.await?;
            if !enabled() {
                return Ok(out);
            }
            let Some(stats) =
                compute_turn_meter_stats(&out, context_window, session_started_at.elapsed())
            else {
                return Ok(out);
            };
            out.push(AgentMessage::user(format_turn_meter(&stats)));
            Ok(out)
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use pa_agent::types::{
        AssistantContent, AssistantMessage, Model, TextContent, Usage, UsageCost, UserContent,
    };

    fn assistant_with_usage(
        stop_reason: StopReason,
        input: u64,
        cache_read: u64,
        output: u64,
        cost_total: f64,
    ) -> AgentMessage {
        let total_tokens = input + cache_read + output;
        AgentMessage::Standard(Message::Assistant(AssistantMessage {
            content: vec![AssistantContent::Text(TextContent {
                text: "ok".into(),
                text_signature: None,
            })],
            api: "anthropic-messages".into(),
            provider: "anthropic".into(),
            model: "claude-sonnet".into(),
            response_model: None,
            response_id: None,
            diagnostics: None,
            usage: Usage {
                input,
                output,
                cache_read,
                cache_write: 0,
                total_tokens,
                cost: UsageCost {
                    input: 0.0,
                    output: 0.0,
                    cache_read: 0.0,
                    cache_write: 0.0,
                    total: cost_total,
                },
            },
            stop_reason,
            stop_reason_raw: None,
            error_message: None,
            timestamp: 1,
        }))
    }

    fn test_model(context_window: u64) -> Model {
        let mut model = Model::unknown();
        model.context_window = context_window;
        model
    }

    #[test]
    fn omits_meter_before_first_completed_turn_or_on_zero_usage() {
        let turn_one = vec![AgentMessage::user("hello")];
        assert_eq!(
            compute_turn_meter_stats(&turn_one, Some(200_000), Duration::from_secs(30)),
            None
        );

        let zero_usage = vec![
            AgentMessage::user("hello"),
            assistant_with_usage(StopReason::Stop, 0, 0, 0, 0.0),
            AgentMessage::user("next"),
        ];
        assert_eq!(
            compute_turn_meter_stats(&zero_usage, Some(200_000), Duration::from_secs(30)),
            None
        );
    }

    #[test]
    fn accumulates_valid_turns_skips_errors_and_formats_compact_line() {
        let messages = vec![
            AgentMessage::user("step 1"),
            assistant_with_usage(StopReason::Stop, 1_000, 4_000, 250, 0.03),
            assistant_with_usage(StopReason::Error, 9_999, 9_999, 999, 9.99),
            assistant_with_usage(StopReason::Aborted, 8_888, 0, 0, 8.88),
            AgentMessage::user("step 2"),
            assistant_with_usage(StopReason::ToolUse, 2_000, 10_000, 400, 0.05),
        ];

        let stats = compute_turn_meter_stats(&messages, Some(200_000), Duration::from_secs(144))
            .expect("stats present");
        assert_eq!(
            stats,
            TurnMeterStats {
                turns: 2,
                context_tokens: 12_400,
                context_window: Some(200_000),
                total_input_tokens: 17_000,
                total_cached_tokens: 14_000,
                total_output_tokens: 650,
                total_cost_usd: 0.08,
                elapsed: Duration::from_secs(144),
            }
        );
        assert_eq!(
            format_turn_meter(&stats),
            "[turn-meter] turn 2 | context 12,400 / 200,000 tokens | total in 17,000 (cached 14,000) out 650 | $0.08 | 2.4 min elapsed"
        );
    }

    #[test]
    fn omits_window_and_cost_when_unknown() {
        let stats = TurnMeterStats {
            turns: 1,
            context_tokens: 800,
            context_window: None,
            total_input_tokens: 700,
            total_cached_tokens: 0,
            total_output_tokens: 100,
            total_cost_usd: 0.0,
            elapsed: Duration::from_secs(18),
        };
        assert_eq!(
            format_turn_meter(&stats),
            "[turn-meter] turn 1 | context 800 tokens | total in 700 (cached 0) out 100 | 0.3 min elapsed"
        );
    }

    #[tokio::test]
    async fn transform_appends_at_tail_without_mutating_prefix_and_respects_toggle() {
        let initial = vec![
            AgentMessage::user("first"),
            assistant_with_usage(StopReason::Stop, 1_500, 500, 200, 0.02),
            AgentMessage::user("second"),
        ];
        let signal = pa_agent::abort::AbortController::new().signal();

        let enabled = wrap_transform_context(
            Arc::new(|| true),
            Instant::now(),
            crate::session_engine::request_timing::pass_through_transform(),
        );
        let model = test_model(128_000);
        let projected = enabled(initial.clone(), &model, signal.clone())
            .await
            .expect("transform ok");
        assert_eq!(projected.len(), initial.len() + 1);
        assert_eq!(&projected[..initial.len()], &initial[..]);
        let AgentMessage::Standard(Message::User(tail)) = projected.last().unwrap() else {
            panic!("expected user message tail");
        };
        let UserContent::Text(text) = &tail.content else {
            panic!("expected text user content");
        };
        assert!(
            text.starts_with("[turn-meter] turn 1 | context 2,200 / 128,000 tokens"),
            "unexpected meter: {text}"
        );

        let disabled = wrap_transform_context(
            Arc::new(|| false),
            Instant::now(),
            crate::session_engine::request_timing::pass_through_transform(),
        );
        let untouched = disabled(initial.clone(), &model, signal)
            .await
            .expect("transform ok");
        assert_eq!(untouched, initial);
    }
}
