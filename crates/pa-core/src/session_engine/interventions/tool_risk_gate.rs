//! `before_tool_call` risk/policy gate backed by the Decision API.

use std::collections::{BTreeMap, HashSet};
use std::sync::{Arc, Mutex};

use pa_agent::abort::aborted_error;
use pa_agent::agent_loop::BeforeToolCallFn;
use pa_agent::types::BeforeToolCallResult;
use pa_types::daemon::ToolConfirmationDecision;
use serde_json::json;

use crate::session_engine::decision_api::types::{
    DecisionAnswer, DecisionQuestion, TypedDecisionRequest,
};
use crate::settings::InterventionErrorPolicy;

use super::{
    cancellation_for_abort_signal, last_user_text, trim_non_empty, truncate_text,
    DecisionInterventionRunner, ToolConfirmationHost, ToolConfirmationPrompt,
};

const MAX_ARGS_CHARS: usize = 4_000;
const MAX_SUMMARY_CHARS: usize = 240;
const MAX_USER_INTENT_CHARS: usize = 1_000;

/// Build the `before_tool_call` risk-gate hook backed by `runner` and `confirmation_host`.
#[must_use]
pub fn hook(
    runner: Arc<DecisionInterventionRunner>,
    confirmation_host: Arc<dyn ToolConfirmationHost>,
) -> BeforeToolCallFn {
    let session_trust: Arc<Mutex<HashSet<String>>> = Arc::new(Mutex::new(HashSet::new()));
    Arc::new(move |context, signal| {
        let interventions = runner.interventions();
        if interventions.enabled != Some(true) {
            return Box::pin(std::future::ready(Ok(None)));
        }
        let Some(cfg) = interventions
            .tool_risk_gate
            .filter(|gate| gate.enabled == Some(true))
        else {
            return Box::pin(std::future::ready(Ok(None)));
        };

        let tool_name = context.tool_call.name.clone();
        if cfg
            .allowed_tools
            .iter()
            .any(|allowed| allowed == &tool_name)
        {
            return Box::pin(std::future::ready(Ok(Some(BeforeToolCallResult {
                block: false,
                reason: None,
            }))));
        }

        let enable_session_trust = cfg.enable_session_trust.unwrap_or(true);
        if enable_session_trust
            && session_trust
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .contains(&tool_name)
        {
            return Box::pin(std::future::ready(Ok(Some(BeforeToolCallResult {
                block: false,
                reason: None,
            }))));
        }

        let runner = Arc::clone(&runner);
        let confirmation_host = Arc::clone(&confirmation_host);
        let session_trust = Arc::clone(&session_trust);

        Box::pin(async move {
            let (cancel, _abort_guard) = cancellation_for_abort_signal(&signal);
            let args_text = truncate_text(&context.args.to_string(), MAX_ARGS_CHARS);
            let recent_user_intent =
                last_user_text(&context.context.messages, MAX_USER_INTENT_CHARS);

            let instructions = match trim_non_empty(cfg.policy.as_deref()) {
                Some(policy) => format!(
                    "Assess the risk of executing this tool call according to this policy:\n{policy}"
                ),
                None => "Assess the safety and risk of executing this tool call before it runs."
                    .to_string(),
            };

            let mut questions = BTreeMap::new();
            questions.insert(
                "risk".to_string(),
                DecisionQuestion::Choice {
                    instructions: Some(instructions),
                    criteria: vec![
                        (
                            "allow".to_string(),
                            "Safe, reversible, read-only or clearly within user intent."
                                .to_string(),
                        ),
                        (
                            "confirm".to_string(),
                            "Medium risk, destructive, irreversible, external side-effect, or ambiguous intent requiring human approval."
                                .to_string(),
                        ),
                        (
                            "deny".to_string(),
                            "Clearly dangerous, policy-violating, secret-exfiltrating, or out-of-scope destructive action."
                                .to_string(),
                        ),
                    ],
                },
            );

            let request = TypedDecisionRequest {
                state: json!({
                    "tool": tool_name,
                    "args": args_text,
                    "recent_user_intent": recent_user_intent,
                }),
                questions,
                images: Vec::new(),
                min_confidence: cfg.min_confidence,
                timeout_ms: cfg.timeout_ms,
            };

            let response = match runner
                .decide("tool_risk_gate", &request, Some(&cancel))
                .await
            {
                Ok(response) => response,
                Err(error) => {
                    if signal.is_aborted() {
                        return Err(aborted_error());
                    }
                    return Ok(Some(
                        match cfg.on_error.unwrap_or(InterventionErrorPolicy::Deny) {
                            InterventionErrorPolicy::Deny => BeforeToolCallResult {
                                block: true,
                                reason: Some(format!(
                                    "Tool risk gate blocked `{tool_name}` after decision error: {error}"
                                )),
                            },
                            InterventionErrorPolicy::Proceed => BeforeToolCallResult {
                                block: false,
                                reason: None,
                            },
                        },
                    ));
                }
            };

            let (verdict, confidence, uncertain) = match response.answers.get("risk") {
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

            let risk_reason = if uncertain {
                "tool risk decision was uncertain"
            } else {
                match verdict {
                    Some("allow") => {
                        return Ok(Some(BeforeToolCallResult {
                            block: false,
                            reason: None,
                        }));
                    }
                    Some("deny") => {
                        return Ok(Some(BeforeToolCallResult {
                            block: true,
                            reason: Some(format!(
                                "Tool call `{tool_name}` blocked by tool risk gate (verdict: deny, confidence: {confidence:.2})"
                            )),
                        }));
                    }
                    Some("confirm") => "medium-risk tool call requires confirmation",
                    Some(_) | None => "tool risk gate returned an unrecognized verdict",
                }
            };

            if !cfg.confirm_on_medium_risk.unwrap_or(true) {
                return Ok(Some(BeforeToolCallResult {
                    block: true,
                    reason: Some(format!(
                        "Tool call `{tool_name}` blocked by tool risk gate ({risk_reason})"
                    )),
                }));
            }

            let summary = truncate_text(&format!("{tool_name}({args_text})"), MAX_SUMMARY_CHARS);
            let prompt = ToolConfirmationPrompt {
                tool_call_id: context.tool_call.id.clone(),
                tool_name: tool_name.clone(),
                summary,
                risk_reason: risk_reason.to_string(),
                confidence,
            };

            match confirmation_host.confirm(prompt, cancel).await {
                Ok(ToolConfirmationDecision::ApproveOnce) => Ok(Some(BeforeToolCallResult {
                    block: false,
                    reason: None,
                })),
                Ok(ToolConfirmationDecision::ApproveSession) => {
                    if enable_session_trust {
                        session_trust
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .insert(tool_name);
                    }
                    Ok(Some(BeforeToolCallResult {
                        block: false,
                        reason: None,
                    }))
                }
                Ok(ToolConfirmationDecision::Deny) => {
                    if signal.is_aborted() {
                        return Err(aborted_error());
                    }
                    Ok(Some(BeforeToolCallResult {
                        block: true,
                        reason: Some(format!(
                            "Tool call `{tool_name}` denied during confirmation ({risk_reason})"
                        )),
                    }))
                }
                Err(error) => {
                    if signal.is_aborted() {
                        return Err(aborted_error());
                    }
                    Ok(Some(BeforeToolCallResult {
                        block: true,
                        reason: Some(format!(
                            "Tool call `{tool_name}` blocked because confirmation failed: {error}"
                        )),
                    }))
                }
            }
        })
    })
}
