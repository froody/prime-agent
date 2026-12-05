//! System One structured-decision backend (`api == "systemone"`,
//! `POST {base_url}/systemone`). Serves batched `choice`, `noul`, and `score`
//! questions in a single HTTP request.

use anyhow::{anyhow, bail};
use serde_json::{json, Value};
use tokio_util::sync::CancellationToken;

use super::types::{
    build_http_headers, parse_reply_json, parse_typed_answers, usage_from_endpoint,
    DecisionQuestion, RefusedDecisionReply, ResolvedDecisionModel, TypedDecisionRequest,
    TypedDecisionResponse, ERROR_BODY_CHARS,
};

/// Serve a [`TypedDecisionRequest`] against `{base_url}/systemone`.
pub(crate) async fn serve_systemone(
    resolved: &ResolvedDecisionModel,
    auth: &crate::models::ResolvedRequestAuth,
    deadline: tokio::time::Instant,
    request: &TypedDecisionRequest,
    cancel: Option<&CancellationToken>,
) -> anyhow::Result<TypedDecisionResponse> {
    if cancel.is_some_and(CancellationToken::is_cancelled) {
        bail!("the decision model call was aborted");
    }

    let mut questions_map = serde_json::Map::new();
    for (name, question) in &request.questions {
        questions_map.insert(name.clone(), serialize_question(question));
    }

    let mut body = json!({
        "state": request.state,
        "questions": Value::Object(questions_map),
        "model": resolved.model.id,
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
        "{}/systemone",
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
        bail!("the decision model call failed: systemone returned HTTP {status}: {detail}");
    }
    if reply.trim().is_empty() {
        bail!("the decision model returned an empty reply");
    }

    let raw = reply.trim();
    let parsed = parse_reply_json(raw)?;
    let usage = usage_from_endpoint(&parsed, &resolved.model);
    let answers = parse_typed_answers(&parsed, &request.questions, request.min_confidence)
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

fn serialize_question(question: &DecisionQuestion) -> Value {
    let mut obj = serde_json::Map::new();
    match question {
        DecisionQuestion::Choice {
            instructions,
            criteria,
        } => {
            obj.insert("type".to_string(), json!("choice"));
            if let Some(instructions) = instructions {
                obj.insert("instructions".to_string(), json!(instructions));
            }
            let mut criteria_map = serde_json::Map::new();
            for (action, applies) in criteria {
                criteria_map.insert(action.clone(), json!(applies));
            }
            obj.insert("criteria".to_string(), Value::Object(criteria_map));
        }
        DecisionQuestion::Noul {
            instructions,
            true_criteria,
            false_criteria,
        } => {
            obj.insert("type".to_string(), json!("noul"));
            if let Some(instructions) = instructions {
                obj.insert("instructions".to_string(), json!(instructions));
            }
            if let Some(true_criteria) = true_criteria {
                obj.insert("true_criteria".to_string(), json!(true_criteria));
            }
            if let Some(false_criteria) = false_criteria {
                obj.insert("false_criteria".to_string(), json!(false_criteria));
            }
        }
        DecisionQuestion::Score {
            instructions,
            criteria,
        } => {
            obj.insert("type".to_string(), json!("score"));
            if let Some(instructions) = instructions {
                obj.insert("instructions".to_string(), json!(instructions));
            }
            if let Some(criteria) = criteria {
                obj.insert("criteria".to_string(), json!(criteria));
            }
        }
    }
    Value::Object(obj)
}
