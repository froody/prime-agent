use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use pa_types::ai::{AssistantContentBlock, ModelInput, ToolCall};
use serde_json::{json, Value};

use crate::session::billed_row::{billed_line, DECISION_CUSTOM_TYPE};
use crate::session_engine::telemetry::SessionCounters;
use crate::session_engine::usage_store::{UsageStore, UsageStoreFuture};
use crate::settings::{
    InjectionGuardSettings, InterventionErrorPolicy, InterventionsSettings, ModelRouteCandidate,
    ModelRouterSettings, SettingsManager, SteeringCriticSettings, ToolRiskGateSettings,
};

use super::host::{handle_decide_request, DecideHostContext};
use super::types::{choice_answer_to_legacy_action, parse_reply_json, parse_typed_answers};
use super::*;

fn parse_decision_answer(raw: &str, criteria: &[(String, String)]) -> anyhow::Result<Value> {
    let parsed = parse_reply_json(raw.trim())?;
    let mut questions = BTreeMap::new();
    questions.insert(
        "action".to_string(),
        DecisionQuestion::Choice {
            instructions: None,
            criteria: criteria.to_vec(),
        },
    );
    let answers = parse_typed_answers(&parsed, &questions, None)?;
    choice_answer_to_legacy_action(answers.get("action").expect("action answer"))
}

/// Serve one decision synchronously over the fixture dirs.
async fn decide(request: Value, dir: &Path) -> anyhow::Result<ServedDecision> {
    let resolved = resolve_decision_model(dir, dir).map_err(anyhow::Error::msg)?;
    serve_decision_request(request, &resolved).await
}

/// A fixture agent dir: settings.json naming the decision model and a
/// custom registry provider carrying it.
fn fixture_agent_dir(
    dir: &Path,
    decision_model: Option<&str>,
    model_input: &str,
) -> anyhow::Result<()> {
    let settings = match decision_model {
        Some(model) => json!({ "decisionModel": model }),
        None => json!({}),
    };
    std::fs::write(dir.join("settings.json"), settings.to_string())?;
    std::fs::write(
        dir.join("models.json"),
        format!(
            r#"{{ "providers": {{ "fixture-decisions": {{
                    "baseUrl": "https://fixture.example", "apiKey": "fixture-key",
                    "api": "faux-decision", "models": [
                        {{ "id": "decision-model", "input": {model_input} }}
                    ]
                }} }} }}"#
        ),
    )?;
    Ok(())
}

#[tokio::test]
async fn decisions_refuse_while_the_setting_is_missing_or_unusable() {
    let dir = tempfile::tempdir().unwrap();
    fixture_agent_dir(
        dir.path(),
        Some("fixture-decisions/decision-model"),
        r#"["text"]"#,
    )
    .unwrap();
    let request = json!({ "state": {}, "questions": { "action": {
            "type": "choice",
            "criteria": { "left": "go left" }
        } } });
    let error =
        |request: Value| async { decide(request, dir.path()).await.unwrap_err().to_string() };
    // An unset reference and an unresolvable one name the setting.
    fixture_agent_dir(dir.path(), None, r#"["text"]"#).unwrap();
    assert_eq!(
        error(request.clone()).await,
        "decisionModel is not set in settings.json. Set it to the decision model \
             reference (\"provider/model-id\" or a bare id), e.g. \"prime-inference/clef\"."
    );
    fixture_agent_dir(dir.path(), Some("no-such/model"), r#"["text"]"#).unwrap();
    let refusal = error(request.clone()).await;
    assert!(
        refusal.starts_with(
            "decisionModel \"no-such/model\" could not be resolved to an \
                 available, authenticated model."
        ),
        "{refusal}"
    );
    assert!(
        refusal.contains("or authenticate the provider"),
        "the refusal names the recovery: {refusal}"
    );
    // A configured but unauthenticated reference is unusable too: the
    // provider has no key, so the model never becomes available.
    std::fs::write(
        dir.path().join("models.json"),
        r#"{ "providers": { "fixture-decisions": {
                "baseUrl": "https://fixture.example", "api": "faux-decision",
                "models": [ { "id": "decision-model", "input": ["text"] } ]
            } } }"#,
    )
    .unwrap();
    std::fs::write(
        dir.path().join("settings.json"),
        json!({ "decisionModel": "decision-model" }).to_string(),
    )
    .unwrap();
    assert!(
        error(request).await.contains("could not be resolved"),
        "an unauthenticated reference must refuse, not call a provider"
    );
}

#[tokio::test]
async fn decision_requests_validate_before_any_resolution() {
    let dir = tempfile::tempdir().unwrap();
    fixture_agent_dir(
        dir.path(),
        Some("fixture-decisions/decision-model"),
        r#"["text"]"#,
    )
    .unwrap();
    let error =
        |request: Value| async { decide(request, dir.path()).await.unwrap_err().to_string() };
    assert_eq!(
        error(json!("plain text")).await,
        "a decision request needs a request object"
    );
    let good_question = json!({ "type": "choice", "criteria": { "left": "go left" } });
    let with_question =
        |question: Value| json!({ "state": {}, "questions": { "action": question } });
    assert_eq!(
        error(json!({ "state": {}, "questions": { "move": good_question } })).await,
        "a decision request needs a \"questions\" object with an \"action\" question"
    );
    assert_eq!(
        error(with_question(json!({ "type": "rank", "criteria": {} }))).await,
        "the \"action\" question must have type \"choice\", not \"rank\". The Decision API \
             serves one action choice per request."
    );
    assert_eq!(
        error(with_question(json!({ "type": "choice", "criteria": {} }))).await,
        "the \"action\" question's \"criteria\" object is empty; a decision needs actions to \
             choose from"
    );
    assert_eq!(
        error(with_question(
            json!({ "type": "choice", "criteria": { "left": 7 } })
        ))
        .await,
        "the \"criteria\" entry \"left\" must be a string describing when the action applies, \
             not 7"
    );
    assert_eq!(
        error(json!({ "state": {}, "model": "jev-latest" })).await,
        "The decision model comes from the decisionModel setting; the request \
             carries no model (got \"jev-latest\")."
    );
    assert_eq!(
        error(json!({ "state": {}, "hint": true })).await,
        "decision requests carry unsupported fields: \"hint\". Only \"state\", \"questions\", \
             and \"images\" are allowed."
    );
    assert_eq!(
        error(json!({ "questions": { "action": good_question } })).await,
        "a decision request needs a \"state\" value"
    );
    let images = |list: Value| json!({ "state": {}, "questions": { "action": good_question }, "images": list });
    assert_eq!(
        error(images(json!([
            "data:image/png;base64,AA==",
            "not-a-data-url"
        ])))
        .await,
        "decision images must be data URL strings like \"data:image/png;base64,...\""
    );
    let five: Vec<&str> = (0..5).map(|_| "data:image/png;base64,AA==").collect();
    assert_eq!(
        error(images(json!(five))).await,
        "a decision carries at most 4 images, got 5"
    );
}

#[tokio::test]
async fn decisions_refuse_images_on_a_text_only_model() {
    let dir = tempfile::tempdir().unwrap();
    fixture_agent_dir(
        dir.path(),
        Some("fixture-decisions/decision-model"),
        r#"["text"]"#,
    )
    .unwrap();
    let request = json!({ "state": {}, "questions": { "action": {
            "type": "choice", "criteria": { "left": "go left", "right": "go right" }
        } }, "images": [ "data:image/png;base64,AA==" ] });
    let error = decide(request, dir.path()).await.unwrap_err().to_string();
    assert_eq!(
        error,
        "fixture-decisions/decision-model does not accept image input, so decisions cannot \
             carry images. Drop the images, or set decisionModel to a \
             vision-capable model."
    );
}

/// Each decision resolves its request credential at serve time: a
/// credential another process writes to auth.json after the engine
/// resolved the model (a rotated key, the visible half of the refresh
/// the auth-store tests pin) serves the new value instead of replaying
/// the engine-start key.
#[tokio::test]
async fn each_decision_serves_the_credential_resolved_at_request_time() {
    let registration =
        pa_ai::faux::register_faux_provider(pa_ai::faux::RegisterFauxProviderOptions {
            api: Some("faux-decision-auth".to_string()),
            provider: Some("fixture-decisions".to_string()),
            models: Some(vec![pa_ai::faux::FauxModelDefinition {
                id: "decision-model".to_string(),
                input: Some(vec![ModelInput::Text]),
                ..Default::default()
            }]),
            ..Default::default()
        });
    let dir = tempfile::tempdir().unwrap();
    let models_json = |api_key: &str| {
        format!(
            r#"{{ "providers": {{ "fixture-decisions": {{
                    "baseUrl": "https://fixture.example", "apiKey": "{api_key}",
                    "api": "faux-decision-auth", "models": [
                        {{ "id": "decision-model", "input": ["text"] }}
                    ]
                }} }} }}"#
        )
    };
    std::fs::write(
        dir.path().join("settings.json"),
        json!({ "decisionModel": "decision-model" }).to_string(),
    )
    .unwrap();
    std::fs::write(dir.path().join("models.json"), models_json("fixture-key")).unwrap();
    registration.set_responses(vec![pa_ai::faux::FauxResponseStep::Message(
        pa_ai::faux::faux_assistant_text_message(
            r#"{"action": {"choice": "left"}}"#,
            pa_ai::faux::FauxAssistantMessageOptions::default(),
        ),
    )]);
    registration.set_repeat_last_response(true);
    let request = json!({ "state": {}, "questions": { "action": {
            "type": "choice", "criteria": { "left": "go left" }
        } } });
    // The engine resolves the model ONCE; both decisions serve
    // through the same resolved model, the engine-lifetime shape.
    let resolved = resolve_decision_model(dir.path(), dir.path()).unwrap();
    serve_decision_request(request.clone(), &resolved)
        .await
        .unwrap();
    // Another process stores a key for the provider between the two
    // decisions; the stored credential outranks the models.json key.
    std::fs::write(
        dir.path().join("auth.json"),
        json!({ "fixture-decisions": { "type": "api_key", "key": "fixture-key-rotated" } })
            .to_string(),
    )
    .unwrap();
    serve_decision_request(request, &resolved).await.unwrap();
    // The faux provider records the api key each decision sent.
    assert_eq!(
        registration.received_api_keys(),
        vec![
            Some("fixture-key".to_string()),
            Some("fixture-key-rotated".to_string()),
        ],
        "each decision must send the credential resolved at request time"
    );
}

/// The timeout cancels the in-flight provider request, not just this
/// reader: the request carries a cancellation token (the factory step
/// captures it), and the timeout that drops the completion future
/// cancels it, so the detached provider task stops instead of holding
/// the response and its connection.
#[tokio::test(start_paused = true)]
async fn decision_timeouts_cancel_the_in_flight_provider_request() {
    // A private api name: the faux provider registry is global, so a
    // shared name would race the other decision tests' response queues.
    let registration =
        pa_ai::faux::register_faux_provider(pa_ai::faux::RegisterFauxProviderOptions {
            api: Some("faux-decision-cancel".to_string()),
            provider: Some("fixture-decisions".to_string()),
            models: Some(vec![pa_ai::faux::FauxModelDefinition {
                id: "decision-model".to_string(),
                input: Some(vec![ModelInput::Text]),
                ..Default::default()
            }]),
            // The paced answer streams for far longer than the decision
            // bound, the way a slow body stream does.
            tokens_per_second: Some(0.1),
            ..Default::default()
        });
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("settings.json"),
        json!({ "decisionModel": "decision-model" }).to_string(),
    )
    .unwrap();
    std::fs::write(
        dir.path().join("models.json"),
        r#"{ "providers": { "fixture-decisions": {
                "baseUrl": "https://fixture.example", "apiKey": "fixture-key",
                "api": "faux-decision-cancel", "models": [
                    { "id": "decision-model", "input": ["text"] }
                ]
            } } }"#,
    )
    .unwrap();
    // The factory captures the request's cancellation token and returns
    // an answer whose pacing holds the stream past the bound.
    let captured = std::sync::Arc::new(std::sync::Mutex::new(
        Option::<tokio_util::sync::CancellationToken>::None,
    ));
    let capture_writer = std::sync::Arc::clone(&captured);
    registration.set_responses(vec![pa_ai::faux::FauxResponseStep::Factory(
        std::sync::Arc::new(
            move |_context: &pa_ai::types::Context,
                  options: Option<&pa_ai::types::StreamOptions>,
                  _call: u64,
                  _model: &pa_types::ai::Model| {
                *capture_writer.lock().unwrap() =
                    options.and_then(|options| options.signal.clone());
                Ok(pa_ai::faux::faux_assistant_text_message(
                    r#"{"action": {"choice": "left"}}"#,
                    pa_ai::faux::FauxAssistantMessageOptions::default(),
                ))
            },
        ),
    )]);
    let request = json!({ "state": {}, "questions": { "action": {
            "type": "choice", "criteria": { "left": "go left" }
        } } });
    let error = decide(request, dir.path()).await.unwrap_err().to_string();
    assert_eq!(error, "the decision model request timed out");
    // The completion future is dropped; the token is the only cancellation
    // the detached provider task ever sees, so the timeout must have
    // cancelled it.
    let signal = captured
        .lock()
        .unwrap()
        .clone()
        .expect("the decision request carries a cancellation token");
    assert!(
        signal.is_cancelled(),
        "the decision timeout must cancel the in-flight provider request"
    );
}

/// One decision round trip through the registry resolution and the
/// ordinary chat transports, with the faux provider standing in for
/// the wire: the answer's contract (choice, confidence, probabilities)
/// and the request's reach (actions, state, images, key) are pinned.
#[tokio::test]
async fn decisions_serve_one_round_trip_through_the_registry_and_provider() {
    static FAUX_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let registration = {
        let _guard = FAUX_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        pa_ai::faux::register_faux_provider(pa_ai::faux::RegisterFauxProviderOptions {
            api: Some("faux-decision".to_string()),
            provider: Some("fixture-decisions".to_string()),
            models: Some(vec![pa_ai::faux::FauxModelDefinition {
                id: "decision-model".to_string(),
                input: Some(vec![ModelInput::Text, ModelInput::Image]),
                ..Default::default()
            }]),
            ..Default::default()
        })
    };
    let dir = tempfile::tempdir().unwrap();
    fixture_agent_dir(dir.path(), Some("decision-model"), r#"["text", "image"]"#).unwrap();

    // The served reply names an unrequested action: the refusal proves
    // the criteria reached the parse and the choice check is enforced.
    registration.set_responses(vec![pa_ai::faux::FauxResponseStep::Message(
        pa_ai::faux::faux_assistant_text_message(
            r#"{"action": {"choice": "jump", "confidence": 0.9}}"#,
            pa_ai::faux::FauxAssistantMessageOptions::default(),
        ),
    )]);
    let request = json!({ "state": { "x": 1 }, "questions": { "action": {
            "type": "choice", "instructions": "Track the target",
            "criteria": { "left": "go left", "right": "go right" }
        } } });
    let error = decide(request, dir.path()).await.unwrap_err().to_string();
    assert_eq!(
        error,
        "the decision model chose \"jump\", which is not one of the requested actions: left, \
             right"
    );

    // The good path: a fenced reply with an out-of-range confidence,
    // normalized by the decision path.
    let seen = std::sync::Arc::new(std::sync::Mutex::new(String::new()));
    let seen_writer = std::sync::Arc::clone(&seen);
    registration.set_responses(vec![pa_ai::faux::FauxResponseStep::Factory(
        std::sync::Arc::new(
            move |context: &pa_ai::types::Context,
                  options: Option<&pa_ai::types::StreamOptions>,
                  _call: u64,
                  model: &pa_types::ai::Model| {
                let mut text = String::new();
                for message in &context.messages {
                    if let pa_types::ai::Message::User(user) = message {
                        match &user.content {
                            pa_types::ai::UserContent::Text(content) => text.push_str(content),
                            pa_types::ai::UserContent::Blocks(blocks) => {
                                for block in blocks {
                                    match block {
                                        pa_types::ai::UserContentBlock::Text(block) => {
                                            text.push_str(&block.text);
                                        }
                                        pa_types::ai::UserContentBlock::Image(_) => {
                                            text.push_str("<image>");
                                        }
                                        pa_types::ai::UserContentBlock::Raw(_)
                                        | pa_types::ai::UserContentBlock::Video(_) => {}
                                    }
                                }
                            }
                        }
                    }
                }
                *seen_writer.lock().unwrap() = text;
                let _ = (options.and_then(|options| options.api_key.clone()), model);
                Ok(pa_ai::faux::faux_assistant_text_message(
                    "```json\n{\"action\": {\"choice\": \"left\", \"confidence\": 1.4, \
                         \"probabilities\": {\"left\": 0.75, \"right\": 0.25}}}\n```",
                    pa_ai::faux::FauxAssistantMessageOptions::default(),
                ))
            },
        ),
    )]);
    let request = json!({ "state": { "x": 1 }, "questions": { "action": {
            "type": "choice", "instructions": "Track the target",
            "criteria": { "left": "go left", "right": "go right" }
        } }, "images": [ "data:image/png;base64,AA==" ] });
    let answer = decide(request, dir.path()).await.unwrap();
    assert_eq!(
        answer.action,
        json!({
            "choice": "left",
            "confidence": 1.0,
            "probabilities": { "left": 0.75, "right": 0.25 }
        })
    );
    let seen = seen.lock().unwrap().clone();
    assert!(seen.contains("Instructions: Track the target"), "{seen}");
    assert!(seen.contains("- left: go left"), "{seen}");
    assert!(seen.contains("- right: go right"), "{seen}");
    assert!(seen.contains("\"x\""), "{seen}");
    assert!(seen.contains("<image>"), "{seen}");
    let received = registration.received_api_keys();
    // The failure message carries nothing derived from the keys
    // (CodeQL: no key material, not even a count of it, in a log).
    let keys_reached_the_provider = received.len() >= 2
        && received
            .iter()
            .all(|key| key.as_deref() == Some("fixture-key"));
    assert!(
        keys_reached_the_provider,
        "the registry-resolved key reaches the provider on every call"
    );
}

/// The fixture registry recipe with the System One decision api pointing
/// at one loopback endpoint, plus the settings reference.
fn write_systemone_registry(dir: &Path, base: &str) -> anyhow::Result<()> {
    std::fs::write(
        dir.join("settings.json"),
        json!({ "decisionModel": "fixture-decisions/systemone-model" }).to_string(),
    )?;
    std::fs::write(
        dir.join("models.json"),
        format!(
            r#"{{ "providers": {{ "fixture-decisions": {{
                    "baseUrl": "{base}", "apiKey": "fixture-key", "api": "systemone",
                    "models": [ {{ "id": "systemone-model", "input": ["text", "image"],
                                  "cost": {{ "input": 300, "output": 600, "cacheRead": 0, "cacheWrite": 0 }} }} ]
                }} }} }}"#
        ),
    )?;
    Ok(())
}

/// The one-request-per-connection loopback fixture: every connection
/// closes after one served request.
async fn systemone_fixture(
    dir: &Path,
    reply: Value,
    seen: std::sync::Arc<std::sync::Mutex<Vec<(String, String, Value)>>>,
) -> anyhow::Result<String> {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let base = format!("http://{}", listener.local_addr()?);
    tokio::spawn(async move {
        while let Ok((mut socket, _)) = listener.accept().await {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            let mut raw = Vec::new();
            let mut chunk = [0u8; 4096];
            let (head, body) = loop {
                let read = socket.read(&mut chunk).await.unwrap();
                assert_ne!(read, 0, "the client closed mid-request");
                raw.extend_from_slice(&chunk[..read]);
                let text = String::from_utf8_lossy(&raw).to_string();
                let Some((head, body)) = text.split_once("\r\n\r\n") else {
                    continue;
                };
                let length = head
                    .lines()
                    .find_map(|line| {
                        let line = line.to_ascii_lowercase();
                        line.strip_prefix("content-length:")?.trim().parse().ok()
                    })
                    .unwrap_or(0);
                if body.len() >= length {
                    break (head.to_string(), body.to_string());
                }
            };
            let authorization = head
                .lines()
                .find_map(|line| {
                    let line = line.to_ascii_lowercase();
                    line.strip_prefix("authorization:")
                        .map(|v| v.trim().to_string())
                })
                .unwrap_or_default();
            let request_line = head.lines().next().unwrap_or_default().split(' ');
            let path = request_line
                .into_iter()
                .nth(1)
                .unwrap_or_default()
                .to_string();
            seen.lock().unwrap().push((
                path,
                authorization,
                serde_json::from_str(&body).unwrap_or(Value::Null),
            ));
            let reply = reply.to_string();
            let response = format!(
                "HTTP/1.1 200 Status\r\ncontent-type: application/json\r\n\
                     content-length: {}\r\nconnection: close\r\n\r\n{reply}",
                reply.len()
            );
            socket.write_all(response.as_bytes()).await.unwrap();
        }
    });
    write_systemone_registry(dir, &base)?;
    Ok(base)
}

#[test]
fn decision_answers_parse_leniently_and_validate_the_choice() {
    let criteria = vec![
        ("left".to_string(), "go left".to_string()),
        ("right".to_string(), "go right".to_string()),
    ];
    let plain = parse_decision_answer(
        r#"{"action": {"choice": "right", "confidence": 0.5, "probabilities": {"right": 1}}}"#,
        &criteria,
    )
    .unwrap();
    assert_eq!(plain["choice"], "right");
    assert_eq!(plain["confidence"], 0.5);
    let fenced = parse_decision_answer(
        "prose\n```json\n{\"action\": {\"choice\": \"left\"}}\n```",
        &criteria,
    )
    .unwrap();
    assert_eq!(fenced["choice"], "left");
    assert!(fenced["confidence"].is_null());
    assert!(fenced["probabilities"].is_null());
    for bad in [
        "not json",
        "{}",
        "{\"action\": \"left\"}",
        "{\"action\": {\"choice\": \"up\"}}",
        "{\"action\": {\"choice\": 3}}",
    ] {
        assert!(parse_decision_answer(bad, &criteria).is_err(), "{bad}");
    }
    // Probabilities validate like the choice: a share for an
    // unrequested action, a non-number, and a number outside `0..=1`
    // all refuse instead of passing a degenerate answer through.
    for bad in [
        r#"{"action": {"choice": "right", "probabilities": {"jump": 0.5}}}"#,
        r#"{"action": {"choice": "right", "probabilities": {"right": "half"}}}"#,
        r#"{"action": {"choice": "right", "probabilities": {"right": 1.5}}}"#,
        r#"{"action": {"choice": "right", "probabilities": {"right": -0.1}}}"#,
    ] {
        assert!(parse_decision_answer(bad, &criteria).is_err(), "{bad}");
    }
}

/// One decision over the System One protocol, hermetic: the decision
/// path builds the protocol request, POSTs it to the model's
/// `/systemone` endpoint with the merged auth, and the reply envelope
/// parses through the same answer validation.
#[tokio::test]
async fn decisions_serve_the_systemone_protocol_end_to_end() {
    let dir = tempfile::tempdir().unwrap();
    let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let envelope = json!({
        "model": "fixture-decisions/systemone-model",
        // The real endpoint shape (clef's live reply): two token
        // counts, no cost, no Usage fields.
        "usage": {"input_tokens": 11, "output_tokens": 0},
        "answers": {"action": {"choice": "left", "confidence": 0.9, "probabilities": {"left": 0.9, "right": 0.1}}}
    });
    systemone_fixture(dir.path(), envelope.clone(), std::sync::Arc::clone(&seen))
        .await
        .unwrap();
    let request = json!({ "state": {"observation": 1}, "questions": { "action": {
            "type": "choice", "criteria": {"left": "go left", "right": "go right"}
        } }, "images": ["data:image/png;base64,AA=="] });
    let answer = decide(request, dir.path()).await.unwrap();
    assert_eq!(answer.action["choice"], "left", "{answer:?}");
    // The endpoint's two token counts map into the typed Usage the
    // cost ledger bills (the raw shape parses as no usage, so every
    // clef decision would read as a free call), priced through the
    // resolved model.
    assert_eq!((answer.usage.input, answer.usage.output), (11, 0));
    assert!(
        (0.003..0.004).contains(&answer.usage.cost.total.as_f64()),
        "the mapped usage must carry the resolved model's cost: {answer:?}"
    );
    assert_eq!(
        answer.action["probabilities"]["left"], 0.9,
        "the per-option probabilities ride the answer: {answer:?}"
    );
    let requests = seen.lock().unwrap();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].0, "/systemone");
    assert_eq!(requests[0].1, "bearer fixture-key");
    let body = &requests[0].2;
    assert_eq!(body["model"], "systemone-model");
    assert_eq!(
        body["questions"]["action"]["criteria"],
        json!({"left": "go left", "right": "go right"})
    );
    assert_eq!(
        body["images"],
        json!(["data:image/png;base64,AA=="]),
        "the images ride the protocol request"
    );
}

/// The envelope's `answers` run the same validation as a chat-path
/// reply: a choice outside the requested criteria is refused, so the
/// systemone transport cannot pass an answer through unvalidated. The
/// refused call still spent the endpoint's tokens, so the refusal
/// carries the mapped usage the decision child bills.
#[tokio::test]
async fn systemone_answers_run_the_shared_decision_validation() {
    let dir = tempfile::tempdir().unwrap();
    let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let envelope = json!({
        "model": "fixture-decisions/systemone-model",
        "usage": {"input_tokens": 11, "output_tokens": 3},
        "answers": {"action": {"choice": "up"}}
    });
    systemone_fixture(dir.path(), envelope, std::sync::Arc::clone(&seen))
        .await
        .unwrap();
    let request = json!({ "state": {}, "questions": { "action": {
            "type": "choice", "criteria": {"left": "go left", "right": "go right"}
        } } });
    let error = decide(request, dir.path()).await.unwrap_err();
    assert!(
        error.to_string().contains("chose"),
        "the envelope's choice must be validated against the criteria: {error}"
    );
    let refused = error
        .downcast_ref::<RefusedDecisionReply>()
        .expect("a refused answer carries the call's usage");
    assert_eq!((refused.usage.input, refused.usage.output), (11, 3));
}

// ---------------------------------------------------------------------------
// Phase 1 tests: multi-question SystemOne, Decisions API (/v1/decide),
// LLM forced tool call + text fallback, min_confidence abstention,
// allowedModels enforcement, rlm.decide host handler + UsageStore persistence,
// and SettingsManager decisionModel / interventions accessors.
// ---------------------------------------------------------------------------

async fn read_http_request(stream: &mut tokio::net::TcpStream) -> (String, String, Value) {
    use tokio::io::AsyncReadExt as _;

    let mut raw = Vec::new();
    let mut chunk = [0u8; 4096];
    let header_end = loop {
        let n = stream.read(&mut chunk).await.unwrap();
        assert!(n > 0, "unexpected EOF reading HTTP headers");
        raw.extend_from_slice(&chunk[..n]);
        if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos + 4;
        }
    };
    let head = String::from_utf8_lossy(&raw[..header_end]).to_string();
    let path = head
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .unwrap_or_default()
        .to_string();
    let mut auth = String::new();
    let mut content_len = 0usize;
    for line in head.lines().skip(1) {
        if let Some((k, v)) = line.split_once(':') {
            if k.eq_ignore_ascii_case("authorization") {
                auth = v.trim().to_string();
            } else if k.eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().unwrap_or(0);
            }
        }
    }
    while raw.len() < header_end + content_len {
        let n = stream.read(&mut chunk).await.unwrap();
        assert!(n > 0, "unexpected EOF reading HTTP body");
        raw.extend_from_slice(&chunk[..n]);
    }
    let body: Value = serde_json::from_slice(&raw[header_end..header_end + content_len]).unwrap();
    (path, auth, body)
}

async fn write_json_response(stream: &mut tokio::net::TcpStream, body: &Value) {
    use tokio::io::AsyncWriteExt as _;

    let payload = body.to_string();
    let resp = format!(
        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{payload}",
        payload.len()
    );
    stream.write_all(resp.as_bytes()).await.unwrap();
    let _ = stream.shutdown().await;
}

async fn mock_http_server(
    expected_path: &'static str,
    response_body: Value,
) -> (
    String,
    Arc<Mutex<Vec<(String, Value)>>>,
    tokio::task::JoinHandle<()>,
) {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let seen_writer = Arc::clone(&seen);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let (path, auth, body) = read_http_request(&mut stream).await;
            assert_eq!(path, expected_path);
            seen_writer.lock().unwrap().push((auth, body));
            write_json_response(&mut stream, &response_body).await;
        }
    });
    (format!("http://{addr}"), seen, server)
}

fn write_custom_api_registry(
    dir: &Path,
    provider: &str,
    api: &str,
    model_id: &str,
    base_url: &str,
    settings_extra: &Value,
) {
    let mut settings = json!({
        "decisionModel": format!("{provider}/{model_id}"),
    });
    if let (Some(dst), Some(src)) = (settings.as_object_mut(), settings_extra.as_object()) {
        for (k, v) in src {
            dst.insert(k.clone(), v.clone());
        }
    }
    std::fs::write(dir.join("settings.json"), settings.to_string()).unwrap();
    std::fs::write(
        dir.join("models.json"),
        json!({
            "providers": {
                provider: {
                    "baseUrl": base_url,
                    "apiKey": "test-key",
                    "api": api,
                    "models": [{
                        "id": model_id,
                        "input": ["text", "image"],
                        "cost": { "input": 1.0, "output": 2.0, "cacheRead": 0.0, "cacheWrite": 0.0 }
                    }]
                }
            }
        })
        .to_string(),
    )
    .unwrap();
}

#[tokio::test]
async fn systemone_multi_question_choice_noul_score_and_calibration() {
    let dir = tempfile::tempdir().unwrap();
    let reply = json!({
        "model": "sysone-multi",
        "usage": { "input_tokens": 50, "output_tokens": 12 },
        "answers": {
            "action": {
                "choice": "proceed",
                "confidence": 0.91,
                "probabilities": { "proceed": 0.91, "halt": 0.09 }
            },
            "is_safe": {
                "value": true,
                "confidence": 0.40,
                "probabilities": { "true": 0.40, "false": 0.60 }
            },
            "risk": {
                "score": 0.25,
                "confidence": 0.85
            }
        }
    });
    let (base_url, seen, server) = mock_http_server("/systemone", reply).await;
    write_custom_api_registry(
        dir.path(),
        "sys-provider",
        "systemone",
        "sysone-multi",
        &base_url,
        &json!({}),
    );

    let resolved = resolve_decision_model(dir.path(), dir.path()).unwrap();
    let mut questions = BTreeMap::new();
    questions.insert(
        "action".to_string(),
        DecisionQuestion::Choice {
            instructions: Some("Pick next step".to_string()),
            criteria: vec![
                ("proceed".to_string(), "continue".to_string()),
                ("halt".to_string(), "stop".to_string()),
            ],
        },
    );
    questions.insert(
        "is_safe".to_string(),
        DecisionQuestion::Noul {
            instructions: Some("Is the action safe?".to_string()),
            true_criteria: Some("No side effects".to_string()),
            false_criteria: Some("Destructive".to_string()),
        },
    );
    questions.insert(
        "risk".to_string(),
        DecisionQuestion::Score {
            instructions: Some("Score risk".to_string()),
            criteria: Some("0 is safe, 1 is catastrophic".to_string()),
        },
    );

    let req = TypedDecisionRequest {
        state: json!({ "cmd": "ls" }),
        questions,
        images: Vec::new(),
        min_confidence: Some(0.70),
        timeout_ms: None,
    };

    let resp = serve_typed_decision(&resolved, &req, None).await.unwrap();
    server.abort();

    // Verify wire request omitted empty `images` and batched all three questions.
    let recorded = seen.lock().unwrap().clone();
    assert_eq!(recorded.len(), 1);
    assert_eq!(recorded[0].0, "Bearer test-key");
    let wire = &recorded[0].1;
    assert!(wire.get("images").is_none(), "empty images must be omitted");
    assert_eq!(wire["questions"]["action"]["type"], "choice");
    assert_eq!(wire["questions"]["is_safe"]["type"], "noul");
    assert_eq!(wire["questions"]["risk"]["type"], "score");

    // Verify answers + min_confidence calibration (is_safe had confidence 0.40 < 0.70).
    assert_eq!(
        resp.answers["action"],
        DecisionAnswer::Choice {
            choice: Some("proceed".to_string()),
            confidence: Some(0.91),
            probabilities: Some(BTreeMap::from([
                ("halt".to_string(), 0.09),
                ("proceed".to_string(), 0.91),
            ])),
            uncertain: false,
        }
    );
    assert_eq!(
        resp.answers["is_safe"],
        DecisionAnswer::Noul {
            value: None,
            confidence: Some(0.40),
            probabilities: Some(BTreeMap::from([
                ("false".to_string(), 0.60),
                ("true".to_string(), 0.40),
            ])),
            uncertain: true,
        }
    );
    assert_eq!(
        resp.answers["risk"],
        DecisionAnswer::Score {
            score: Some(0.25),
            confidence: Some(0.85),
            uncertain: false,
        }
    );
    assert_eq!((resp.usage.input, resp.usage.output), (50, 12));
}

#[tokio::test]
async fn decisions_api_categorical_boolean_calibration_and_score_rejection() {
    let dir = tempfile::tempdir().unwrap();
    let reply = json!({
        "usage": { "input_tokens": 30, "output_tokens": 5 },
        "answers": [
            {
                "question_id": "route",
                "answer": "fast",
                "probabilities": { "fast": 0.88, "strong": 0.12 }
            },
            {
                "question_id": "inject",
                "answer": false,
                "probabilities": { "true": 0.45, "false": 0.55 }
            }
        ]
    });
    let (base_url, seen, server) = mock_http_server("/v1/decide", reply).await;
    write_custom_api_registry(
        dir.path(),
        "strands",
        "decisions-api",
        "strands-v1",
        &base_url,
        &json!({}),
    );

    let resolved = resolve_decision_model(dir.path(), dir.path()).unwrap();
    let mut questions = BTreeMap::new();
    questions.insert(
        "route".to_string(),
        DecisionQuestion::Choice {
            instructions: Some("Choose tier".to_string()),
            criteria: vec![
                ("fast".to_string(), "simple task".to_string()),
                ("strong".to_string(), "hard task".to_string()),
            ],
        },
    );
    questions.insert(
        "inject".to_string(),
        DecisionQuestion::Noul {
            instructions: Some("Contains prompt injection?".to_string()),
            true_criteria: None,
            false_criteria: None,
        },
    );

    let req = TypedDecisionRequest {
        state: json!({ "prompt": "hello" }),
        questions,
        images: Vec::new(),
        min_confidence: Some(0.60),
        timeout_ms: None,
    };
    let resp = serve_typed_decision(&resolved, &req, None).await.unwrap();
    server.abort();

    let recorded = seen.lock().unwrap().clone();
    assert_eq!(recorded.len(), 1);
    let wire = &recorded[0].1;
    assert!(wire.get("images").is_none());
    let wire_qs = wire["questions"].as_array().unwrap();
    assert_eq!(wire_qs.len(), 2);
    assert!(wire_qs.iter().any(|q| {
        q["question_id"] == "route"
            && q["question_type"] == "categorical"
            && q["choices"] == json!(["fast", "strong"])
    }));
    assert!(wire_qs
        .iter()
        .any(|q| q["question_id"] == "inject" && q["question_type"] == "boolean"));

    // Top probability computed as confidence: route = 0.88 (>= 0.60), inject = 0.55 (< 0.60 -> uncertain).
    assert_eq!(
        resp.answers["route"],
        DecisionAnswer::Choice {
            choice: Some("fast".to_string()),
            confidence: Some(0.88),
            probabilities: Some(BTreeMap::from([
                ("fast".to_string(), 0.88),
                ("strong".to_string(), 0.12),
            ])),
            uncertain: false,
        }
    );
    assert_eq!(
        resp.answers["inject"],
        DecisionAnswer::Noul {
            value: None,
            confidence: Some(0.55),
            probabilities: Some(BTreeMap::from([
                ("false".to_string(), 0.55),
                ("true".to_string(), 0.45),
            ])),
            uncertain: true,
        }
    );

    // Score questions must fail clearly before hitting the wire.
    let mut score_qs = BTreeMap::new();
    score_qs.insert(
        "severity".to_string(),
        DecisionQuestion::Score {
            instructions: Some("Rate severity".to_string()),
            criteria: None,
        },
    );
    let score_err = serve_typed_decision(
        &resolved,
        &TypedDecisionRequest {
            state: json!({}),
            questions: score_qs,
            images: Vec::new(),
            min_confidence: None,
            timeout_ms: None,
        },
        None,
    )
    .await
    .unwrap_err()
    .to_string();
    assert!(
        score_err.contains("decisions-api") && score_err.contains("score"),
        "expected clear score rejection: {score_err}"
    );
}

#[tokio::test]
async fn llm_route_uses_forced_submit_decision_tool_call_and_falls_back_to_text() {
    let registration =
        pa_ai::faux::register_faux_provider(pa_ai::faux::RegisterFauxProviderOptions {
            api: Some("faux-decision-toolcall".to_string()),
            provider: Some("faux-tc-provider".to_string()),
            models: Some(vec![pa_ai::faux::FauxModelDefinition {
                id: "chat-decider".to_string(),
                input: Some(vec![ModelInput::Text]),
                ..Default::default()
            }]),
            ..Default::default()
        });

    let dir = tempfile::tempdir().unwrap();
    write_custom_api_registry(
        dir.path(),
        "faux-tc-provider",
        "faux-decision-toolcall",
        "chat-decider",
        "https://fixture.example",
        &json!({}),
    );

    let observed_tool_choice = Arc::new(Mutex::new(None));
    let observed_writer = Arc::clone(&observed_tool_choice);
    registration.set_responses(vec![
        // Call 1: returns a `submit_decision` ToolCall block and captures tool_choice.
        pa_ai::faux::FauxResponseStep::Factory(Arc::new(
            move |context: &pa_ai::types::Context,
                  options: Option<&pa_ai::types::StreamOptions>,
                  _call: u64,
                  _model: &pa_types::ai::Model| {
                *observed_writer.lock().unwrap() = options.and_then(|o| o.tool_choice.clone());
                assert!(
                    context
                        .tools
                        .as_ref()
                        .is_some_and(|t| t.iter().any(|tool| tool.name == "submit_decision")),
                    "submit_decision tool schema must be attached to Context"
                );
                let mut msg = pa_ai::faux::faux_assistant_text_message(
                    "",
                    pa_ai::faux::FauxAssistantMessageOptions::default(),
                );
                let args: serde_json::Map<String, Value> = serde_json::from_value(json!({
                    "action": { "choice": "allow", "confidence": 0.92 },
                    "safe": { "value": true, "confidence": 0.95 }
                }))
                .unwrap();
                msg.content = vec![AssistantContentBlock::ToolCall(ToolCall {
                    id: "tc_1".to_string(),
                    name: "submit_decision".to_string(),
                    arguments: args,
                    thought_signature: None,
                    rest: serde_json::Map::default(),
                })];
                msg.stop_reason = pa_types::ai::StopReason::ToolUse;
                Ok(msg)
            },
        )),
        // Call 2: falls back to text JSON when no tool call block is emitted.
        pa_ai::faux::FauxResponseStep::Message(pa_ai::faux::faux_assistant_text_message(
            r#"```json
{"action": {"choice": "deny", "confidence": 0.50}, "safe": {"value": false, "confidence": 0.80}}
```"#,
            pa_ai::faux::FauxAssistantMessageOptions::default(),
        )),
    ]);

    let resolved = resolve_decision_model(dir.path(), dir.path()).unwrap();
    let mut questions = BTreeMap::new();
    questions.insert(
        "action".to_string(),
        DecisionQuestion::Choice {
            instructions: Some("Gate tool".to_string()),
            criteria: vec![
                ("allow".to_string(), "safe".to_string()),
                ("deny".to_string(), "risky".to_string()),
            ],
        },
    );
    questions.insert(
        "safe".to_string(),
        DecisionQuestion::Noul {
            instructions: Some("Is safe?".to_string()),
            true_criteria: None,
            false_criteria: None,
        },
    );

    let req = TypedDecisionRequest {
        state: json!({ "tool": "bash" }),
        questions,
        images: Vec::new(),
        min_confidence: Some(0.75),
        timeout_ms: None,
    };

    // Call 1: forced tool-call extraction
    let resp1 = serve_typed_decision(&resolved, &req, None).await.unwrap();
    assert_eq!(
        *observed_tool_choice.lock().unwrap(),
        Some(pa_ai::types::SimpleToolChoice::Tool {
            name: "submit_decision".to_string()
        })
    );
    assert_eq!(
        resp1.answers["action"],
        DecisionAnswer::Choice {
            choice: Some("allow".to_string()),
            confidence: Some(0.92),
            probabilities: None,
            uncertain: false,
        }
    );
    assert_eq!(
        resp1.answers["safe"],
        DecisionAnswer::Noul {
            value: Some(true),
            confidence: Some(0.95),
            probabilities: None,
            uncertain: false,
        }
    );

    // Call 2: text-JSON fallback + min_confidence abstention on `action` (0.50 < 0.75)
    let resp2 = serve_typed_decision(&resolved, &req, None).await.unwrap();
    assert_eq!(
        resp2.answers["action"],
        DecisionAnswer::Choice {
            choice: None,
            confidence: Some(0.50),
            probabilities: None,
            uncertain: true,
        }
    );
    assert_eq!(
        resp2.answers["safe"],
        DecisionAnswer::Noul {
            value: Some(false),
            confidence: Some(0.80),
            probabilities: None,
            uncertain: false,
        }
    );
}

#[test]
fn resolve_decision_model_enforces_allowed_models_and_override() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("models.json"),
        json!({
            "providers": {
                "p": {
                    "baseUrl": "https://example.invalid",
                    "apiKey": "k",
                    "api": "systemone",
                    "models": [
                        { "id": "allowed-m", "input": ["text"] },
                        { "id": "blocked-m", "input": ["text"] }
                    ]
                }
            }
        })
        .to_string(),
    )
    .unwrap();
    std::fs::write(
        dir.path().join("settings.json"),
        json!({
            "decisionModel": "p/blocked-m",
            "allowedModels": ["p/allowed-m"]
        })
        .to_string(),
    )
    .unwrap();

    let err = match resolve_decision_model(dir.path(), dir.path()) {
        Ok(model) => panic!("expected allowedModels refusal, got {}", model.label()),
        Err(err) => err,
    };
    assert!(
        err.contains("allowedModels"),
        "expected allowedModels refusal: {err}"
    );

    // Explicit override pointing to an allowed model succeeds.
    let ok = resolve_decision_model_with_override(dir.path(), dir.path(), Some("p/allowed-m"))
        .expect("override to allowed model should succeed");
    assert_eq!(ok.label(), "p/allowed-m");
}

struct RecordingUsageStore {
    entries: Mutex<Vec<(String, String, Value)>>,
}

impl RecordingUsageStore {
    fn new() -> Self {
        Self {
            entries: Mutex::new(Vec::new()),
        }
    }
}

impl UsageStore for RecordingUsageStore {
    fn append_model_usage(
        &self,
        _session_id: String,
        _usage: crate::session_engine::model_usage::ModelUsage,
    ) -> UsageStoreFuture<'_, std::io::Result<()>> {
        Box::pin(async { Ok(()) })
    }

    fn append_custom_entry(
        &self,
        session_id: String,
        custom_type: String,
        data: Value,
    ) -> UsageStoreFuture<'_, std::io::Result<()>> {
        self.entries
            .lock()
            .unwrap()
            .push((session_id, custom_type, data));
        Box::pin(async { Ok(()) })
    }

    fn observe_billed_rows(
        &self,
        _sink: crate::session::billed_row::BilledRowSink,
    ) -> UsageStoreFuture<'_, ()> {
        Box::pin(async {})
    }
}

#[tokio::test]
async fn rlm_decide_host_handler_supports_both_modes_and_persists_answered_and_refused_usage() {
    let dir = tempfile::tempdir().unwrap();
    let responses = Arc::new(Mutex::new(std::collections::VecDeque::from([
        // 1. Simple actions mode reply
        json!({
            "model": "host-sys",
            "usage": { "input_tokens": 20, "output_tokens": 4 },
            "answers": {
                "action": {
                    "choice": "left",
                    "confidence": 0.90,
                    "probabilities": { "left": 0.90, "right": 0.10 }
                }
            }
        }),
        // 2. Batched questions mode reply (options + noul)
        json!({
            "model": "host-sys",
            "usage": { "input_tokens": 35, "output_tokens": 8 },
            "answers": {
                "step": { "choice": "retry", "confidence": 0.80 },
                "done": { "value": false, "confidence": 0.95 }
            }
        }),
        // 3. Refused reply (invalid choice) still carries usage for billing
        json!({
            "model": "host-sys",
            "usage": { "input_tokens": 15, "output_tokens": 3 },
            "answers": {
                "action": { "choice": "bogus", "confidence": 0.99 }
            }
        }),
    ])));

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let responses_route = Arc::clone(&responses);
    let server = tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let (path, _auth, _body) = read_http_request(&mut stream).await;
            assert_eq!(path, "/systemone");
            let next = responses_route.lock().unwrap().pop_front().unwrap();
            write_json_response(&mut stream, &next).await;
        }
    });

    write_custom_api_registry(
        dir.path(),
        "sys-host",
        "systemone",
        "host-sys",
        &format!("http://{addr}"),
        &json!({}),
    );

    let store = Arc::new(RecordingUsageStore::new());
    let counters = Arc::new(SessionCounters::default());
    let ctx = DecideHostContext::new(
        dir.path().to_path_buf(),
        dir.path().to_path_buf(),
        None,
        "sess-1".to_string(),
        Arc::clone(&store) as Arc<dyn UsageStore>,
        Arc::clone(&counters),
    );

    // 1. Simple `actions` mode
    let simple = handle_decide_request(
        &ctx,
        &json!({
            "state": { "pos": 0 },
            "actions": { "left": "go left", "right": "go right" },
            "instructions": "Pick direction",
            "min_confidence": 0.5
        }),
    )
    .await
    .unwrap();
    assert_eq!(simple["choice"], "left");
    assert_eq!(simple["confidence"], 0.90);
    assert_eq!(simple["uncertain"], false);
    assert_eq!(simple["probabilities"]["left"], 0.90);

    // 2. Batched `questions` mode with `"options"` array + `"noul"`
    let batched = handle_decide_request(
        &ctx,
        &json!({
            "state": { "attempt": 1 },
            "questions": {
                "step": { "type": "choice", "options": ["retry", "abort"] },
                "done": { "type": "noul", "instructions": "Finished?" }
            }
        }),
    )
    .await
    .unwrap();
    assert_eq!(batched["answers"]["step"]["choice"], "retry");
    assert_eq!(batched["answers"]["done"]["value"], false);

    // 3. Refused reply still persists a billed `"decision"` custom entry
    let err = handle_decide_request(
        &ctx,
        &json!({
            "state": { "pos": 2 },
            "actions": { "left": "go left", "right": "go right" }
        }),
    )
    .await
    .unwrap_err();
    assert!(err.to_string().contains("bogus"));

    server.abort();

    let recorded = store.entries.lock().unwrap();
    assert_eq!(
        recorded.len(),
        3,
        "both answered and refused calls must persist"
    );
    for (sid, custom_type, data) in recorded.iter() {
        assert_eq!(sid, "sess-1");
        assert_eq!(custom_type, DECISION_CUSTOM_TYPE);
        let row_json = json!({
            "type": "custom",
            "customType": custom_type,
            "data": data,
        });
        let billed = billed_line("custom", &row_json.to_string())
            .expect("every persisted decision custom entry must classify as a BilledRow");
        assert_eq!(
            billed.model,
            Some(("sys-host".to_string(), "host-sys".to_string()))
        );
        assert!(billed.usage.input > 0);
    }
    assert_eq!(recorded[0].2["refused"], false);
    assert_eq!(recorded[1].2["refused"], false);
    assert_eq!(recorded[2].2["refused"], true);
    assert_eq!(recorded[2].2["usage"]["input"], 15);
}

#[test]
fn settings_manager_decision_model_and_interventions_round_trip() {
    let dir = tempfile::tempdir().unwrap();
    let mut mgr = SettingsManager::create(dir.path(), dir.path());
    assert_eq!(mgr.get_decision_model(), None);
    assert_eq!(mgr.get_interventions(), InterventionsSettings::default());

    mgr.set_decision_model(Some("  prime-inference/clef  "))
        .unwrap();
    assert_eq!(
        mgr.get_decision_model().as_deref(),
        Some("prime-inference/clef")
    );

    // Reload from disk to verify persistence.
    let mut reloaded = SettingsManager::create(dir.path(), dir.path());
    assert_eq!(
        reloaded.get_decision_model().as_deref(),
        Some("prime-inference/clef")
    );
    reloaded.set_decision_model(None).unwrap();
    assert_eq!(reloaded.get_decision_model(), None);

    // Interventions settings serialize/deserialize with camelCase and merge across scopes.
    let interventions = InterventionsSettings {
        enabled: Some(true),
        model: None,
        tool_risk_gate: Some(ToolRiskGateSettings {
            enabled: Some(true),
            min_confidence: Some(0.8),
            on_error: Some(InterventionErrorPolicy::Deny),
            headless_block_on_confirm: Some(true),
            confirm_on_medium_risk: None,
            enable_session_trust: None,
            allowed_tools: Vec::new(),
            policy: None,
            timeout_ms: Some(5_000),
        }),
        injection_guard: Some(InjectionGuardSettings {
            enabled: Some(true),
            min_confidence: Some(0.75),
            mode: Some("annotate".to_string()),
            quarantine_on_detect: None,
            on_error: Some(InterventionErrorPolicy::Proceed),
            timeout_ms: None,
        }),
        steering_critic: Some(SteeringCriticSettings {
            enabled: Some(false),
            min_confidence: Some(0.7),
            max_interventions_per_run: Some(2),
            check_tool_call_turns: Some(true),
            check_final_turns: Some(true),
            instructions: None,
            on_error: Some(InterventionErrorPolicy::Proceed),
            timeout_ms: None,
        }),
        model_router: Some(ModelRouterSettings {
            enabled: Some(true),
            candidates: vec![ModelRouteCandidate {
                model: "p/fast".to_string(),
                description: "quick tasks".to_string(),
            }],
            min_confidence: Some(0.6),
            sticky: Some(true),
            timeout_ms: None,
        }),
    };
    std::fs::write(
        dir.path().join("settings.json"),
        json!({ "interventions": interventions }).to_string(),
    )
    .unwrap();
    let loaded = SettingsManager::create(dir.path(), dir.path());
    assert_eq!(loaded.get_interventions(), interventions);
}
