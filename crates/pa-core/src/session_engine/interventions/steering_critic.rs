//! `after_model_call` bounded steering critic backed by the Decision API.

use std::collections::BTreeMap;
use std::sync::Arc;

use pa_agent::abort::aborted_error;
use pa_agent::agent_loop::AfterModelCallFn;
use pa_agent::types::{AfterModelCallAction, AgentMessage, AssistantContent, CustomAgentMessage};
use serde_json::json;

use crate::session_engine::decision_api::types::{
    DecisionAnswer, DecisionQuestion, TypedDecisionRequest,
};

use super::{
    cancellation_for_abort_signal, last_user_text, trim_non_empty, truncate_text,
    DecisionInterventionRunner, DECISION_STEERING_CUSTOM_TYPE,
};

const DEFAULT_MAX_INTERVENTIONS_PER_RUN: u32 = 2;
const MAX_ASSISTANT_TEXT_CHARS: usize = 4_000;
const MAX_TOOL_ARGS_CHARS: usize = 1_000;
const MAX_USER_INTENT_CHARS: usize = 1_000;

/// Build the `after_model_call` steering-critic hook backed by `runner`.
#[must_use]
pub fn hook(runner: Arc<DecisionInterventionRunner>) -> AfterModelCallFn {
    Arc::new(move |context, signal| {
        let interventions = runner.interventions();
        if interventions.enabled != Some(true) {
            return Box::pin(std::future::ready(Ok(AfterModelCallAction::Continue)));
        }
        let Some(cfg) = interventions
            .steering_critic
            .filter(|critic| critic.enabled == Some(true))
        else {
            return Box::pin(std::future::ready(Ok(AfterModelCallAction::Continue)));
        };

        let max_interventions = usize::try_from(
            cfg.max_interventions_per_run
                .unwrap_or(DEFAULT_MAX_INTERVENTIONS_PER_RUN),
        )
        .unwrap_or(usize::MAX);
        if context.intervention_count >= max_interventions {
            return Box::pin(std::future::ready(Ok(AfterModelCallAction::Continue)));
        }

        if context.has_tool_calls && !cfg.check_tool_call_turns.unwrap_or(true) {
            return Box::pin(std::future::ready(Ok(AfterModelCallAction::Continue)));
        }
        if !context.has_tool_calls && !cfg.check_final_turns.unwrap_or(true) {
            return Box::pin(std::future::ready(Ok(AfterModelCallAction::Continue)));
        }

        let runner = Arc::clone(&runner);
        Box::pin(async move {
            let (cancel, _abort_guard) = cancellation_for_abort_signal(&signal);

            let mut assistant_text_parts = Vec::new();
            let mut proposed_tools = Vec::new();
            for block in &context.message.content {
                match block {
                    AssistantContent::Text(text) => {
                        assistant_text_parts.push(text.text.as_str());
                    }
                    AssistantContent::ToolCall(tc) => proposed_tools.push(json!({
                        "name": tc.name,
                        "args": truncate_text(&tc.arguments.to_string(), MAX_TOOL_ARGS_CHARS),
                    })),
                    AssistantContent::Thinking(_) => {}
                }
            }

            let instructions = match trim_non_empty(cfg.instructions.as_deref()) {
                Some(custom) => format!(
                    "Evaluate the assistant's proposed response according to these instructions:\n{custom}"
                ),
                None => "Evaluate whether the assistant's response and proposed tool calls are on-track and appropriate, or need steering guidance."
                    .to_string(),
            };

            let mut questions = BTreeMap::new();
            questions.insert(
                "verdict".to_string(),
                DecisionQuestion::Choice {
                    instructions: Some(instructions),
                    criteria: vec![
                        (
                            "proceed".to_string(),
                            "The response is on-track and proposed tool calls (if any) are appropriate; continue normally."
                                .to_string(),
                        ),
                        (
                            "steer_retry".to_string(),
                            "Inject corrective guidance for the next turn without skipping already-safe tool calls."
                                .to_string(),
                        ),
                        (
                            "steer_skip_tools".to_string(),
                            "The proposed tool calls are off-track, redundant, or erroneous and must be skipped before retrying."
                                .to_string(),
                        ),
                    ],
                },
            );

            let request = TypedDecisionRequest {
                state: json!({
                    "turn_index": context.turn_index,
                    "intervention_count": context.intervention_count,
                    "has_tool_calls": context.has_tool_calls,
                    "assistant_text": truncate_text(&assistant_text_parts.join("\n"), MAX_ASSISTANT_TEXT_CHARS),
                    "proposed_tool_calls": proposed_tools,
                    "recent_user_intent": last_user_text(&context.context.messages, MAX_USER_INTENT_CHARS),
                }),
                questions,
                images: Vec::new(),
                min_confidence: cfg.min_confidence,
                timeout_ms: cfg.timeout_ms,
            };

            let Ok(response) = runner
                .decide("steering_critic", &request, Some(&cancel))
                .await
            else {
                if signal.is_aborted() {
                    return Err(aborted_error());
                }
                // Steering critic always fails open on decision error/timeout.
                return Ok(AfterModelCallAction::Continue);
            };

            let (verdict, confidence, uncertain) = match response.answers.get("verdict") {
                Some(DecisionAnswer::Choice {
                    choice,
                    confidence,
                    uncertain,
                    ..
                }) => (choice.as_deref(), confidence.unwrap_or(0.0), *uncertain),
                Some(DecisionAnswer::Noul { .. } | DecisionAnswer::Score { .. }) | None => {
                    (None, 0.0, true)
                }
            };

            if uncertain {
                return Ok(AfterModelCallAction::Continue);
            }

            let skip_tool_calls = match verdict {
                Some("steer_retry") => false,
                Some("steer_skip_tools") => true,
                Some(_) | None => return Ok(AfterModelCallAction::Continue),
            };

            let verdict_label = verdict.unwrap_or("steer_retry");
            let guidance = if skip_tool_calls {
                "[steering-critic] Proposed tool calls were skipped because the current step appears off-track or erroneous. Re-evaluate the user's goal and choose a corrected next step."
            } else {
                "[steering-critic] Your last response appears partially off-track or incomplete. Review the user's request carefully and adjust your approach on the next turn."
            };

            let timestamp = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |duration| {
                    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
                });

            let custom = pa_types::session::CustomMessage {
                custom_type: DECISION_STEERING_CUSTOM_TYPE.to_string(),
                content: pa_types::ai::UserContent::Text(guidance.to_string()),
                display: true,
                details: Some(json!({
                    "verdict": verdict_label,
                    "confidence": confidence,
                    "skipToolCalls": skip_tool_calls,
                    "turnIndex": context.turn_index,
                })),
                timestamp,
                rest: serde_json::Map::default(),
            };

            let steering_message = AgentMessage::Custom(CustomAgentMessage {
                role: "custom".to_string(),
                payload: serde_json::to_value(&custom)?,
            });

            Ok(AfterModelCallAction::Steer {
                messages: vec![steering_message],
                skip_tool_calls,
                skip_reason: skip_tool_calls.then(|| {
                    format!(
                        "Skipped by steering critic (verdict: {verdict_label}, confidence: {confidence:.2})"
                    )
                }),
            })
        })
    })
}
