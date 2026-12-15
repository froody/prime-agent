//! Shared Decision API path: resolves `decisionModel` through the model
//! registry (with optional override and `allowedModels` enforcement), serves
//! single-question (`serve_decision_request`) and typed multi-question
//! (`serve_typed_decision`) requests across three backends (`systemone`,
//! `decisions-api`, and standard chat LLMs), and registers the `"rlm.decide"`
//! kernel host handler.

mod decisions_api;
pub(crate) mod host;
mod llm;
mod systemone;
pub mod types;

#[cfg(test)]
mod tests;

use std::path::Path;
use std::sync::{Arc, Mutex};

use anyhow::bail;
use pa_types::ai::ModelInput;
use serde_json::Value;
use tokio_util::sync::CancellationToken;

use crate::models::{find_exact_model_reference_match, ModelRegistry};
use crate::settings::SettingsManager;

pub use types::{
    DecisionAnswer, DecisionQuestion, RefusedDecisionReply, ResolvedDecisionModel, ServedDecision,
    TypedDecisionRequest, TypedDecisionResponse,
};

use types::{
    choice_answer_to_legacy_action, parse_legacy_decision_request, unconfigured_message,
    unusable_message, DECISIONS_API, DECISION_TIMEOUT_MS, SYSTEMONE_API,
};

/// Resolve the configured `decisionModel` through the model registry (the
/// same path `imageModel` uses). Enforces `allowedModels` when configured.
///
/// # Errors
///
/// Returns a user-facing configuration message when `decisionModel` is unset,
/// unresolvable, unauthenticated, or disallowed by `allowedModels`.
pub fn resolve_decision_model(
    cwd: &Path,
    agent_dir: &Path,
) -> Result<ResolvedDecisionModel, String> {
    resolve_decision_model_with_override(cwd, agent_dir, None)
}

/// Resolve the decision model with an optional session-level override (e.g.
/// `--decision-model`), falling back to `settings.json` `decisionModel`.
///
/// # Errors
///
/// Returns a user-facing configuration message when unset, unresolvable,
/// unauthenticated, or disallowed by `allowedModels`.
pub fn resolve_decision_model_with_override(
    cwd: &Path,
    agent_dir: &Path,
    override_ref: Option<&str>,
) -> Result<ResolvedDecisionModel, String> {
    let settings = SettingsManager::create(cwd, agent_dir);
    resolve_decision_model_from_settings(&settings, agent_dir, override_ref)
}

/// Resolve the decision model against an already-loaded [`SettingsManager`].
///
/// # Errors
///
/// Returns a user-facing configuration message when unset, unresolvable,
/// unauthenticated, or disallowed by `allowedModels`.
pub fn resolve_decision_model_from_settings(
    settings: &SettingsManager,
    agent_dir: &Path,
    override_ref: Option<&str>,
) -> Result<ResolvedDecisionModel, String> {
    let reference = override_ref
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
        .or_else(|| settings.get_decision_model())
        .ok_or_else(unconfigured_message)?;

    let auth = crate::auth::AuthStorage::create(agent_dir);
    let mut registry = ModelRegistry::create(auth, agent_dir.join("models.json"));
    let available: Vec<pa_types::ai::Model> =
        registry.get_available().into_iter().cloned().collect();
    let model = find_exact_model_reference_match(&reference, &available)
        .ok_or_else(|| unusable_message(&reference))?
        .clone();

    if let Some(allowed) = settings.get_allowed_models() {
        let selector = format!("{}/{}", model.provider, model.id);
        if !crate::models::allowlist::model_allowed(&selector, &allowed) {
            return Err(format!(
                "decisionModel \"{selector}\" is not permitted by allowedModels"
            ));
        }
    }

    let resolved = registry.get_api_key_and_headers(&model, None);
    if !resolved.ok {
        return Err(unusable_message(&reference));
    }

    Ok(ResolvedDecisionModel {
        model,
        registry: Arc::new(Mutex::new(registry)),
        settings: settings.reopen(),
    })
}

/// The resolved `"provider/model-id"` selector for `decisionModel` — used by
/// callers that display or advertise the configured decision model (such as
/// `rlm.spawn(kind="decision")`).
///
/// # Errors
///
/// Returns the same configuration refusal as [`resolve_decision_model`].
pub fn decision_model_selector(cwd: &Path, agent_dir: &Path) -> Result<String, String> {
    decision_model_selector_with_override(cwd, agent_dir, None)
}

/// The resolved `"provider/model-id"` selector for `decisionModel` with an
/// optional session override.
///
/// # Errors
///
/// Returns the same configuration refusal as [`resolve_decision_model_with_override`].
pub fn decision_model_selector_with_override(
    cwd: &Path,
    agent_dir: &Path,
    override_ref: Option<&str>,
) -> Result<String, String> {
    resolve_decision_model_with_override(cwd, agent_dir, override_ref)
        .map(|resolved| resolved.label())
}

/// Serve a typed multi-question [`TypedDecisionRequest`] through the resolved
/// decision model (`systemone`, `decisions-api`, or standard chat LLM).
///
/// # Errors
///
/// Returns an error if the request has no questions, carries images for a
/// text-only model, is cancelled, times out, fails at the transport layer, or
/// receives a reply that fails validation (downcastable to
/// [`RefusedDecisionReply`] to recover the call's usage).
pub async fn serve_typed_decision(
    resolved: &ResolvedDecisionModel,
    request: &TypedDecisionRequest,
    cancel: Option<&CancellationToken>,
) -> anyhow::Result<TypedDecisionResponse> {
    if request.questions.is_empty() {
        bail!("decision request requires at least one question");
    }
    if !request.images.is_empty() && resolved.settings.reopen().get_block_images() {
        bail!("{}", super::image_gate::IMAGES_BLOCKED_MESSAGE);
    }
    if !request.images.is_empty() && !resolved.model.input.contains(&ModelInput::Image) {
        bail!(
            "{} does not accept image input, so decisions cannot carry images. Drop the images, \
             or set decisionModel to a vision-capable model.",
            resolved.label()
        );
    }
    let timeout_ms = request.timeout_ms.unwrap_or(DECISION_TIMEOUT_MS);
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_millis(timeout_ms);
    let auth = resolved.resolve_request_auth(deadline).await?;

    match resolved.model.api.as_str() {
        SYSTEMONE_API => {
            systemone::serve_systemone(resolved, &auth, deadline, request, cancel).await
        }
        DECISIONS_API => {
            decisions_api::serve_decisions_api(resolved, &auth, deadline, request, cancel).await
        }
        _ => llm::serve_llm(resolved, &auth, deadline, request, cancel).await,
    }
}

/// Serve one legacy single-choice JSON decision request (used by the Decision
/// API child in `pa-daemon::decision_engine`). Preserves strict single-question
/// validation and the `ServedDecision { action, usage }` return shape.
///
/// # Errors
///
/// Returns an error on malformed requests, image-capability mismatch, provider
/// failures, or refused replies (downcastable to [`RefusedDecisionReply`]).
pub async fn serve_decision_request(
    request: Value,
    resolved: &ResolvedDecisionModel,
) -> anyhow::Result<ServedDecision> {
    let typed = parse_legacy_decision_request(request)?;
    let response = serve_typed_decision(resolved, &typed, None).await?;
    let action_answer = response
        .answers
        .get("action")
        .ok_or_else(|| anyhow::anyhow!("decision response is missing \"action\""))?;
    let action = choice_answer_to_legacy_action(action_answer)?;
    Ok(ServedDecision {
        action,
        usage: response.usage,
    })
}
