//! Strands / Decisions API backend (`api == "decisions-api"`,
//! `POST {base_url}/v1/decide`). Maps `choice` questions to `"categorical"` and
//! `noul` questions to `"boolean"`; rejects `"score"` questions clearly before
//! making an HTTP call.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;

use anyhow::{anyhow, bail};
use serde_json::{json, Value};
use tokio_util::sync::CancellationToken;

use super::types::{
    build_http_headers, parse_bool_value, parse_choice_probabilities, parse_generic_probabilities,
    parse_optional_confidence, parse_reply_json, usage_from_endpoint, DecisionAnswer,
    DecisionQuestion, RefusedDecisionReply, ResolvedDecisionModel, TypedDecisionRequest,
    TypedDecisionResponse, DEFAULT_INSTRUCTIONS, ERROR_BODY_CHARS,
};

/// Serve a [`TypedDecisionRequest`] against `{base_url}/v1/decide`.
pub(crate) async fn serve_decisions_api(
    resolved: &ResolvedDecisionModel,
    auth: &crate::models::ResolvedRequestAuth,
    deadline: tokio::time::Instant,
    request: &TypedDecisionRequest,
    cancel: Option<&CancellationToken>,
) -> anyhow::Result<TypedDecisionResponse> {
    if cancel.is_some_and(CancellationToken::is_cancelled) {
        bail!("the decision model call was aborted");
    }

    let mut wire_questions = Vec::with_capacity(request.questions.len());
    for (name, question) in &request.questions {
        match question {
            DecisionQuestion::Choice {
                instructions,
                criteria,
            } => {
                let choices: Vec<Value> = criteria.iter().map(|(opt, _)| json!(opt)).collect();
                let mut prompt = instructions
                    .clone()
                    .unwrap_or_else(|| DEFAULT_INSTRUCTIONS.to_string());
                let descriptions: Vec<String> = criteria
                    .iter()
                    .filter(|(_, desc)| !desc.trim().is_empty())
                    .map(|(opt, desc)| format!("- {opt}: {desc}"))
                    .collect();
                if !descriptions.is_empty() {
                    prompt.push_str("\nChoices:\n");
                    prompt.push_str(&descriptions.join("\n"));
                }
                wire_questions.push(json!({
                    "question_id": name,
                    "question": prompt,
                    "question_type": "categorical",
                    "choices": choices,
                }));
            }
            DecisionQuestion::Noul {
                instructions,
                true_criteria,
                false_criteria,
            } => {
                let mut prompt = instructions
                    .clone()
                    .unwrap_or_else(|| "Answer true or false.".to_string());
                if let Some(t) = true_criteria {
                    let _ = write!(prompt, "\nTrue when: {t}");
                }
                if let Some(f) = false_criteria {
                    let _ = write!(prompt, "\nFalse when: {f}");
                }
                wire_questions.push(json!({
                    "question_id": name,
                    "question": prompt,
                    "question_type": "boolean",
                }));
            }
            DecisionQuestion::Score { .. } => {
                bail!(
                    "decisions-api (/v1/decide) does not support \"score\" questions \
                     (question \"{name}\"); use a systemone or chat model instead"
                );
            }
        }
    }

    let mut body = json!({
        "model": resolved.model.id,
        "state": request.state,
        "questions": wire_questions,
    });
    if !request.images.is_empty() {
        body["images"] = Value::Array(
            request
                .images
                .iter()
                .map(|(mime, data)| json!(format!("data:{mime};base64,{data}")))
                .collect(),
        );
    }

    let headers = build_http_headers(auth);
    let url = format!(
        "{}/v1/decide",
        resolved.model.base_url.trim_end_matches('/')
    );
    let timeout = deadline.saturating_duration_since(tokio::time::Instant::now());
    let send_fut = async {
        let response = pa_ai::utils::shared_http_client()
            .post(&url)
            .timeout(timeout)
            .headers(headers)
            .json(&body)
            .send()
            .await
            .map_err(|error| anyhow!("the decision model request failed: {error}"))?;
        let status = response.status();
        let reply = response.text().await.unwrap_or_default();
        Ok::<_, anyhow::Error>((status, reply))
    };

    let (status, reply) = match cancel {
        Some(token) => tokio::select! {
            () = token.cancelled() => bail!("the decision model call was aborted"),
            res = send_fut => res?,
        },
        None => send_fut.await?,
    };

    if !status.is_success() {
        let detail: String = reply.chars().take(ERROR_BODY_CHARS).collect();
        bail!("the decision model call failed: decisions-api returned HTTP {status}: {detail}");
    }
    if reply.trim().is_empty() {
        bail!("the decision model returned an empty reply");
    }

    let raw = reply.trim();
    let parsed = parse_reply_json(raw)?;
    let usage = usage_from_endpoint(&parsed, &resolved.model);
    let answers = parse_decisions_api_answers(&parsed, &request.questions, request.min_confidence)
        .map_err(|refusal| RefusedDecisionReply {
            reply: raw.to_string(),
            usage,
            refusal,
        })?;

    Ok(TypedDecisionResponse {
        answers,
        usage,
        model: resolved.model.id.clone(),
        provider: resolved.model.provider.clone(),
    })
}

fn parse_decisions_api_answers(
    parsed: &Value,
    questions: &BTreeMap<String, DecisionQuestion>,
    min_confidence: Option<f64>,
) -> anyhow::Result<BTreeMap<String, DecisionAnswer>> {
    let Some(items) = parsed.get("answers").and_then(Value::as_array) else {
        bail!("decisions-api reply is missing an \"answers\" array");
    };
    let mut by_id: HashMap<&str, &serde_json::Map<String, Value>> = HashMap::new();
    for item in items {
        let Some(obj) = item.as_object() else {
            bail!("each entry in decisions-api \"answers\" must be a JSON object");
        };
        let Some(qid) = obj.get("question_id").and_then(Value::as_str) else {
            bail!("decisions-api answer entry is missing \"question_id\"");
        };
        by_id.insert(qid, obj);
    }

    let mut out = BTreeMap::new();
    for (name, question) in questions {
        let Some(entry) = by_id.get(name.as_str()) else {
            bail!("decisions-api reply is missing an answer for \"{name}\"");
        };
        let mut answer = match question {
            DecisionQuestion::Choice { criteria, .. } => {
                let valid_choices: Vec<&str> =
                    criteria.iter().map(|(opt, _)| opt.as_str()).collect();
                let choice = entry.get("answer").and_then(Value::as_str).ok_or_else(|| {
                    anyhow!("decisions-api answer for \"{name}\" is missing string \"answer\"")
                })?;
                if !valid_choices.contains(&choice) {
                    bail!(
                        "the decision model chose \"{choice}\", which is not one of the requested actions: {}",
                        valid_choices.join(", ")
                    );
                }
                let probabilities =
                    parse_choice_probabilities(entry.get("probabilities"), &valid_choices)?;
                let confidence = parse_optional_confidence(entry.get("confidence"))?
                    .or_else(|| top_probability(probabilities.as_ref()));
                DecisionAnswer::Choice {
                    choice: Some(choice.to_string()),
                    confidence,
                    probabilities,
                    uncertain: false,
                }
            }
            DecisionQuestion::Noul { .. } => {
                let raw_answer = entry.get("answer").ok_or_else(|| {
                    anyhow!("decisions-api answer for \"{name}\" is missing \"answer\"")
                })?;
                let value = parse_bool_value(raw_answer).ok_or_else(|| {
                    anyhow!(
                        "decisions-api boolean answer for \"{name}\" must be true or false, got {raw_answer}"
                    )
                })?;
                let probabilities = parse_generic_probabilities(entry.get("probabilities"))?;
                let confidence = parse_optional_confidence(entry.get("confidence"))?
                    .or_else(|| top_probability(probabilities.as_ref()));
                DecisionAnswer::Noul {
                    value: Some(value),
                    confidence,
                    probabilities,
                    uncertain: false,
                }
            }
            DecisionQuestion::Score { .. } => {
                bail!("decisions-api does not support \"score\" questions");
            }
        };
        answer.apply_min_confidence(min_confidence);
        out.insert(name.clone(), answer);
    }
    Ok(out)
}

fn top_probability(probs: Option<&BTreeMap<String, f64>>) -> Option<f64> {
    probs.and_then(|map| map.values().copied().reduce(f64::max))
}
