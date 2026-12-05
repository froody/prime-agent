//! Kernel host handler for `"rlm.decide"`: resolves `decisionModel` (honoring
//! live `settings.json` changes, session overrides, and `allowedModels`), serves
//! both simple `actions` mode and batched `questions` mode, persists `"decision"`
//! custom entries to [`UsageStore`] on answered and refused replies, and notes
//! `"decide"` feature telemetry outcomes.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{anyhow, bail};
use serde_json::{json, Value};

use crate::kernel::shared::{host_handler, HostRequestHandlers};
use crate::session::billed_row::DECISION_CUSTOM_TYPE;
use crate::session_engine::telemetry::SessionCounters;
use crate::session_engine::usage_store::UsageStore;
use crate::settings::SettingsManager;

use super::types::{
    parse_criteria_object, parse_images, parse_min_confidence, parse_typed_question,
    DecisionAnswer, DecisionQuestion, RefusedDecisionReply, ResolvedDecisionModel,
    TypedDecisionRequest, DEFAULT_INSTRUCTIONS,
};
use super::{resolve_decision_model_from_settings, serve_typed_decision};

#[derive(Clone)]
struct CachedDecisionModel {
    selector: String,
    allowed_models: Option<Vec<String>>,
    resolved: Arc<ResolvedDecisionModel>,
}

/// Shared state behind the `"rlm.decide"` host handler.
pub(crate) struct DecideHostContext {
    pub(crate) cwd: PathBuf,
    pub(crate) agent_dir: PathBuf,
    pub(crate) decision_model_override: Option<String>,
    pub(crate) session_id: String,
    pub(crate) usage_store: Arc<dyn UsageStore>,
    pub(crate) counters: Arc<SessionCounters>,
    cache: Arc<Mutex<Option<CachedDecisionModel>>>,
}

impl DecideHostContext {
    pub(crate) fn new(
        cwd: PathBuf,
        agent_dir: PathBuf,
        decision_model_override: Option<String>,
        session_id: String,
        usage_store: Arc<dyn UsageStore>,
        counters: Arc<SessionCounters>,
    ) -> Self {
        Self {
            cwd,
            agent_dir,
            decision_model_override,
            session_id,
            usage_store,
            counters,
            cache: Arc::new(Mutex::new(None)),
        }
    }

    async fn resolve_cached_model(&self) -> anyhow::Result<Arc<ResolvedDecisionModel>> {
        let cwd = self.cwd.clone();
        let agent_dir = self.agent_dir.clone();
        let override_ref = self.decision_model_override.clone();
        let cache = Arc::clone(&self.cache);
        tokio::task::spawn_blocking(move || {
            let settings = SettingsManager::create(&cwd, &agent_dir);
            let effective_selector = override_ref
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .or_else(|| settings.get_decision_model());
            let allowed_models = settings.get_allowed_models();

            if let Some(selector) = effective_selector.as_deref() {
                let guard = cache
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(cached) = guard.as_ref() {
                    if cached.selector == selector && cached.allowed_models == allowed_models {
                        return Ok(Arc::clone(&cached.resolved));
                    }
                }
            }

            let resolved = resolve_decision_model_from_settings(
                &settings,
                &agent_dir,
                override_ref.as_deref(),
            )
            .map_err(anyhow::Error::msg)?;
            let resolved = Arc::new(resolved);
            let mut guard = cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(selector) = effective_selector {
                *guard = Some(CachedDecisionModel {
                    selector,
                    allowed_models,
                    resolved: Arc::clone(&resolved),
                });
            } else {
                *guard = None;
            }
            Ok(resolved)
        })
        .await
        .map_err(|error| anyhow!("decision model resolution task failed: {error}"))?
    }
}

/// Register the `"rlm.decide"` kernel host handler on `handlers`.
pub(crate) fn register_decide_host_handler(
    handlers: &mut HostRequestHandlers,
    cwd: PathBuf,
    agent_dir: PathBuf,
    decision_model_override: Option<String>,
    session_id: String,
    usage_store: Arc<dyn UsageStore>,
    counters: Arc<SessionCounters>,
) {
    let ctx = Arc::new(DecideHostContext::new(
        cwd,
        agent_dir,
        decision_model_override,
        session_id,
        usage_store,
        counters,
    ));
    handlers.register(
        "rlm.decide",
        host_handler(move |payload| {
            let ctx = Arc::clone(&ctx);
            async move { handle_decide_request(&ctx, &payload.data).await }
        }),
    );
}

enum DecidePayloadMode {
    SimpleAction,
    BatchedQuestions,
}

fn parse_decide_host_payload(
    payload: &Value,
) -> anyhow::Result<(DecidePayloadMode, TypedDecisionRequest)> {
    let Some(obj) = payload.as_object() else {
        bail!("rlm.decide payload must be a JSON object");
    };
    let state = obj
        .get("state")
        .filter(|value| !value.is_null())
        .cloned()
        .ok_or_else(|| anyhow!("rlm.decide requires a non-null \"state\""))?;

    let has_actions = obj.get("actions").is_some_and(|v| !v.is_null());
    let has_questions = obj.get("questions").is_some_and(|v| !v.is_null());
    if has_actions == has_questions {
        bail!("rlm.decide requires exactly one of \"actions\" or \"questions\"");
    }

    let top_instructions = match obj.get("instructions") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_string())
        }
        Some(other) => bail!("rlm.decide \"instructions\" must be a string, not {other}"),
    };
    let images = parse_images(obj.get("images"))?;
    let min_confidence = parse_min_confidence(obj.get("min_confidence"))?;

    let mut questions = BTreeMap::new();
    let mode = if has_actions {
        let criteria = parse_criteria_object(obj.get("actions"))?;
        questions.insert(
            "action".to_string(),
            DecisionQuestion::Choice {
                instructions: Some(
                    top_instructions.unwrap_or_else(|| DEFAULT_INSTRUCTIONS.to_string()),
                ),
                criteria,
            },
        );
        DecidePayloadMode::SimpleAction
    } else {
        let Some(questions_obj) = obj.get("questions").and_then(Value::as_object) else {
            bail!("rlm.decide \"questions\" must be a JSON object");
        };
        if questions_obj.is_empty() {
            bail!("rlm.decide \"questions\" must contain at least one question");
        }
        for (name, spec) in questions_obj {
            if name.trim().is_empty() {
                bail!("rlm.decide question names must be non-empty strings");
            }
            let question = parse_typed_question(name, spec, top_instructions.as_deref())?;
            questions.insert(name.clone(), question);
        }
        DecidePayloadMode::BatchedQuestions
    };

    Ok((
        mode,
        TypedDecisionRequest {
            state,
            questions,
            images,
            min_confidence,
            timeout_ms: None,
        },
    ))
}

/// Handle one `"rlm.decide"` host request.
pub(crate) async fn handle_decide_request(
    ctx: &DecideHostContext,
    payload: &Value,
) -> anyhow::Result<Value> {
    let (mode, request) = match parse_decide_host_payload(payload) {
        Ok(parsed) => parsed,
        Err(error) => {
            ctx.counters.note_feature_outcome("decide", "failed");
            return Err(error);
        }
    };

    let resolved = match ctx.resolve_cached_model().await {
        Ok(model) => model,
        Err(error) => {
            ctx.counters.note_feature_outcome("decide", "failed");
            return Err(error);
        }
    };

    let mode_label = match mode {
        DecidePayloadMode::SimpleAction => "actions",
        DecidePayloadMode::BatchedQuestions => "questions",
    };
    let started = Instant::now();
    let result = serve_typed_decision(&resolved, &request, None).await;
    let latency_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    let (provider, model_id) = resolved.provider_and_id();

    match result {
        Ok(response) => {
            let entry = json!({
                "provider": provider,
                "modelId": model_id,
                "api": resolved.api(),
                "mode": mode_label,
                "latencyMs": latency_ms,
                "usage": response.usage,
                "answers": response.answers,
                "refused": false,
            });
            if let Err(error) = ctx
                .usage_store
                .append_custom_entry(
                    ctx.session_id.clone(),
                    DECISION_CUSTOM_TYPE.to_string(),
                    entry,
                )
                .await
            {
                eprintln!("pa-core: decision custom entry not persisted: {error}");
            }
            ctx.counters.note_feature_outcome("decide", "completed");

            match mode {
                DecidePayloadMode::SimpleAction => {
                    let answer = response.answers.get("action").ok_or_else(|| {
                        anyhow!("decision response missing expected \"action\" answer")
                    })?;
                    let DecisionAnswer::Choice {
                        choice,
                        confidence,
                        probabilities,
                        uncertain,
                    } = answer
                    else {
                        bail!("decision response returned non-choice answer for simple mode");
                    };
                    Ok(json!({
                        "choice": choice,
                        "confidence": confidence,
                        "probabilities": probabilities,
                        "uncertain": uncertain,
                    }))
                }
                DecidePayloadMode::BatchedQuestions => Ok(json!({
                    "answers": response.answers,
                })),
            }
        }
        Err(error) => {
            if let Some(refused) = error.downcast_ref::<RefusedDecisionReply>() {
                let entry = json!({
                    "provider": provider,
                    "modelId": model_id,
                    "api": resolved.api(),
                    "mode": mode_label,
                    "latencyMs": latency_ms,
                    "usage": refused.usage,
                    "refused": true,
                    "error": refused.to_string(),
                });
                if let Err(store_error) = ctx
                    .usage_store
                    .append_custom_entry(
                        ctx.session_id.clone(),
                        DECISION_CUSTOM_TYPE.to_string(),
                        entry,
                    )
                    .await
                {
                    eprintln!(
                        "pa-core: refused decision custom entry not persisted: {store_error}"
                    );
                }
            }
            ctx.counters.note_feature_outcome("decide", "failed");
            Err(error)
        }
    }
}
