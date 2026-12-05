//! Standard chat-model decision backend via `pa_ai::complete_simple`.
//! Builds a forced `submit_decision` tool whose JSON Schema covers every
//! requested question, passes `SimpleToolChoice::Tool { name: "submit_decision" }`
//! and `reasoning: None`, extracts the `ToolCall` arguments first, and falls
//! back to `parse_reply_json` on text output if no tool call block was returned.

use std::collections::BTreeMap;

use anyhow::{anyhow, bail};
use pa_types::ai::{
    AssistantContentBlock, ImageContent, Message, StopReason, TextContent, Tool, UserContent,
    UserContentBlock, UserMessage,
};
use serde_json::{json, Value};
use tokio_util::sync::CancellationToken;

use super::types::{
    parse_reply_json, parse_typed_answers, CancelOnDrop, DecisionQuestion, RefusedDecisionReply,
    ResolvedDecisionModel, TypedDecisionRequest, TypedDecisionResponse, DECISION_MAX_TOKENS,
    DEFAULT_INSTRUCTIONS,
};

const SUBMIT_DECISION_TOOL: &str = "submit_decision";

/// Serve a [`TypedDecisionRequest`] through a standard chat model using
/// `pa_ai::complete_simple`.
pub(crate) async fn serve_llm(
    resolved: &ResolvedDecisionModel,
    auth: &crate::models::ResolvedRequestAuth,
    deadline: tokio::time::Instant,
    request: &TypedDecisionRequest,
    cancel: Option<&CancellationToken>,
) -> anyhow::Result<TypedDecisionResponse> {
    if cancel.is_some_and(CancellationToken::is_cancelled) {
        bail!("the decision model call was aborted");
    }

    let context = build_decision_context(request);
    let signal = match cancel {
        Some(parent) => parent.child_token(),
        None => CancellationToken::new(),
    };
    let _cancel_on_drop = CancelOnDrop(signal.clone());
    let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
    let remaining_ms = u64::try_from(remaining.as_millis()).unwrap_or(u64::MAX);

    let options = pa_ai::types::SimpleStreamOptions {
        base: pa_ai::types::StreamOptions {
            max_tokens: Some(DECISION_MAX_TOKENS),
            timeout_ms: Some(remaining_ms),
            signal: Some(signal),
            api_key: auth.api_key.clone(),
            headers: auth
                .headers
                .as_ref()
                .map(|headers| headers.clone().into_iter().collect()),
            tool_choice: Some(pa_ai::types::SimpleToolChoice::Tool {
                name: SUBMIT_DECISION_TOOL.to_string(),
            }),
            ..Default::default()
        },
        reasoning: None,
        thinking_budgets: None,
    };

    let request_model = auth
        .request_model
        .clone()
        .unwrap_or_else(|| resolved.model.clone());

    let response = if let Ok(result) = tokio::time::timeout(
        deadline.saturating_duration_since(tokio::time::Instant::now()),
        pa_ai::complete_simple(&request_model, &context, Some(options)),
    )
    .await
    {
        result.map_err(|error| anyhow!("the decision model request failed: {error:?}"))?
    } else {
        bail!("the decision model request timed out");
    };

    match response.stop_reason {
        StopReason::Error => bail!(
            "the decision model call failed: {}",
            response
                .error_message
                .unwrap_or_else(|| "unknown provider error".to_string())
        ),
        StopReason::Aborted => bail!("the decision model call was aborted"),
        _ => {}
    }

    let tool_payload = response.content.iter().find_map(|block| match block {
        AssistantContentBlock::ToolCall(tc) if tc.name == SUBMIT_DECISION_TOOL => {
            Some(Value::Object(tc.arguments.clone()))
        }
        _ => None,
    });

    let (raw_reply, parsed) = if let Some(value) = tool_payload {
        let rendered = value.to_string();
        (rendered, Ok(value))
    } else {
        let reply = response
            .content
            .iter()
            .filter_map(|block| match block {
                AssistantContentBlock::Text(text) => Some(text.text.clone()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n");
        let parsed = if reply.trim().is_empty() {
            Err(anyhow!("the decision model returned an empty reply"))
        } else {
            parse_reply_json(reply.trim())
        };
        (reply, parsed)
    };

    let parsed_value = parsed.map_err(|refusal| RefusedDecisionReply {
        reply: raw_reply.clone(),
        usage: response.usage,
        refusal,
    })?;

    let answers = parse_typed_answers(&parsed_value, &request.questions, request.min_confidence)
        .map_err(|refusal| RefusedDecisionReply {
            reply: raw_reply,
            usage: response.usage,
            refusal,
        })?;

    Ok(TypedDecisionResponse {
        answers,
        usage: response.usage,
        model: resolved.model.id.clone(),
        provider: resolved.model.provider.clone(),
    })
}

fn build_decision_context(request: &TypedDecisionRequest) -> pa_ai::types::Context {
    let text = format_decision_prompt(request);
    let content = if request.images.is_empty() {
        UserContent::Text(text)
    } else {
        let mut blocks = Vec::with_capacity(1 + request.images.len());
        blocks.push(UserContentBlock::Text(TextContent {
            text,
            text_signature: None,
            rest: serde_json::Map::default(),
        }));
        for (mime_type, data) in &request.images {
            blocks.push(UserContentBlock::Image(ImageContent {
                data: data.clone(),
                mime_type: mime_type.clone(),
                rest: serde_json::Map::default(),
            }));
        }
        UserContent::Blocks(blocks)
    };
    let timestamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |duration| {
            u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
        });
    pa_ai::types::Context {
        system_prompt: Some(
            "You are a fast, calibrated decision model. Evaluate the provided state and submit \
             structured answers for every requested question by calling the `submit_decision` \
             tool (or replying with a single JSON object matching its schema if tool calls are \
             unavailable). Always choose strictly from the allowed options and provide calibrated \
             confidence scores in [0.0, 1.0]."
                .to_string(),
        ),
        messages: vec![Message::User(UserMessage {
            content,
            timestamp,
            rest: serde_json::Map::default(),
        })],
        tools: Some(vec![build_submit_decision_tool(&request.questions)]),
    }
}

fn format_decision_prompt(request: &TypedDecisionRequest) -> String {
    let mut lines = Vec::new();
    if request.questions.len() == 1 {
        if let Some((name, question)) = request.questions.iter().next() {
            append_question_lines(&mut lines, name, question, true);
        }
    } else {
        lines.push("Questions:".to_string());
        for (name, question) in &request.questions {
            lines.push(format!("### {name} ({})", question.kind()));
            append_question_lines(&mut lines, name, question, false);
        }
    }
    let state_json =
        serde_json::to_string_pretty(&request.state).unwrap_or_else(|_| request.state.to_string());
    lines.push(format!("State:\n{state_json}"));
    lines.join("\n")
}

fn append_question_lines(
    lines: &mut Vec<String>,
    _name: &str,
    question: &DecisionQuestion,
    single: bool,
) {
    match question {
        DecisionQuestion::Choice {
            instructions,
            criteria,
        } => {
            let prompt = instructions.as_deref().unwrap_or(DEFAULT_INSTRUCTIONS);
            lines.push(format!("Instructions: {prompt}"));
            if single {
                lines.push("Actions:".to_string());
            } else {
                lines.push("Options:".to_string());
            }
            for (action, applies) in criteria {
                if applies.trim().is_empty() {
                    lines.push(format!("- {action}"));
                } else {
                    lines.push(format!("- {action}: {applies}"));
                }
            }
        }
        DecisionQuestion::Noul {
            instructions,
            true_criteria,
            false_criteria,
        } => {
            if let Some(instructions) = instructions {
                lines.push(format!("Instructions: {instructions}"));
            }
            if let Some(true_criteria) = true_criteria {
                lines.push(format!("- true: {true_criteria}"));
            }
            if let Some(false_criteria) = false_criteria {
                lines.push(format!("- false: {false_criteria}"));
            }
        }
        DecisionQuestion::Score {
            instructions,
            criteria,
        } => {
            if let Some(instructions) = instructions {
                lines.push(format!("Instructions: {instructions}"));
            }
            if let Some(criteria) = criteria {
                lines.push(format!("Scoring criteria (0.0 to 1.0): {criteria}"));
            }
        }
    }
}

fn build_submit_decision_tool(questions: &BTreeMap<String, DecisionQuestion>) -> Tool {
    let mut properties = serde_json::Map::new();
    let mut required = Vec::with_capacity(questions.len());
    for (name, question) in questions {
        required.push(json!(name));
        let schema = match question {
            DecisionQuestion::Choice { criteria, .. } => {
                let enum_vals: Vec<Value> = criteria.iter().map(|(opt, _)| json!(opt)).collect();
                let mut prob_props = serde_json::Map::new();
                for (opt, _) in criteria {
                    prob_props.insert(
                        opt.clone(),
                        json!({ "type": "number", "minimum": 0.0, "maximum": 1.0 }),
                    );
                }
                json!({
                    "type": "object",
                    "properties": {
                        "choice": { "type": "string", "enum": enum_vals },
                        "confidence": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                        "probabilities": {
                            "type": "object",
                            "properties": Value::Object(prob_props)
                        }
                    },
                    "required": ["choice"]
                })
            }
            DecisionQuestion::Noul { .. } => {
                json!({
                    "type": "object",
                    "properties": {
                        "value": { "type": "boolean" },
                        "confidence": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                        "probabilities": {
                            "type": "object",
                            "properties": {
                                "true": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                                "false": { "type": "number", "minimum": 0.0, "maximum": 1.0 }
                            }
                        }
                    },
                    "required": ["value"]
                })
            }
            DecisionQuestion::Score { .. } => {
                json!({
                    "type": "object",
                    "properties": {
                        "score": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                        "confidence": { "type": "number", "minimum": 0.0, "maximum": 1.0 }
                    },
                    "required": ["score"]
                })
            }
        };
        properties.insert(name.clone(), schema);
    }

    Tool {
        name: SUBMIT_DECISION_TOOL.to_string(),
        description: "Submit structured answers for every requested decision question.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": Value::Object(properties),
            "required": required,
        }),
    }
}
