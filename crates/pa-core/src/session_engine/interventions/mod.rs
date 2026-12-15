//! Opt-in runtime interventions powered by the Decision API:
//! - [`tool_risk_gate`]: `before_tool_call` risk/policy gate with interactive confirmation
//! - [`injection_guard`]: innermost `after_tool_call` prompt-injection detector
//! - [`steering_critic`]: `after_model_call` bounded steering critic
//! - [`model_router`]: `before_invocation` sticky model router

pub mod injection_guard;
pub mod model_router;
pub mod steering_critic;
pub mod tool_risk_gate;

#[cfg(test)]
mod tests;

use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::anyhow;
use pa_agent::abort::AbortSignal;
use pa_agent::agent_loop::AfterToolCallFn;
use pa_agent::types::{AfterToolCallResult, AgentMessage, Message, UserContent, UserPart};
use pa_types::daemon::ToolConfirmationDecision;
use serde_json::json;
use tokio_util::sync::CancellationToken;

use crate::session::billed_row::DECISION_CUSTOM_TYPE;
use crate::session_engine::decision_api::types::{
    RefusedDecisionReply, ResolvedDecisionModel, TypedDecisionRequest, TypedDecisionResponse,
};
use crate::session_engine::decision_api::{
    resolve_decision_model_from_settings, serve_typed_decision,
};
use crate::session_engine::telemetry::SessionCounters;
use crate::session_engine::usage_store::UsageStore;
use crate::settings::{InterventionsSettings, SettingsManager};

/// Custom message type emitted by [`steering_critic`] when injecting corrective
/// guidance into the conversation.
pub const DECISION_STEERING_CUSTOM_TYPE: &str = "decision_steering";

/// Telemetry feature name recorded on every intervention decision attempt.
pub const DECISION_INTERVENTION_FEATURE: &str = "decision_intervention";

/// Boxed future returned by [`ToolConfirmationHost::confirm`].
pub type ToolConfirmationFuture<'a> =
    Pin<Box<dyn Future<Output = anyhow::Result<ToolConfirmationDecision>> + Send + 'a>>;

/// Prompt details presented to a [`ToolConfirmationHost`] when `tool_risk_gate`
/// requires human confirmation before running a tool call.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolConfirmationPrompt {
    pub tool_call_id: String,
    pub tool_name: String,
    pub summary: String,
    pub risk_reason: String,
    pub confidence: f64,
}

/// Host-provided confirmation seam invoked by [`tool_risk_gate`] when a tool
/// call is classified as medium-risk or uncertain and interactive confirmation
/// is enabled.
///
/// Implementations present [`ToolConfirmationPrompt`] to an operator (or apply
/// a host-specific policy), honor `cancel` promptly without leaving pending
/// tasks behind, and fail closed by returning [`ToolConfirmationDecision::Deny`]
/// or an error when approval cannot be obtained.
pub trait ToolConfirmationHost: Send + Sync {
    /// Ask the host to approve once, approve for the session, or deny a gated tool call.
    fn confirm(
        &self,
        prompt: ToolConfirmationPrompt,
        cancel: CancellationToken,
    ) -> ToolConfirmationFuture<'_>;
}

/// Fail-closed confirmation host for headless, print, and subagent execution.
#[derive(Debug, Default, Clone, Copy)]
pub struct HeadlessToolConfirmationHost;

impl ToolConfirmationHost for HeadlessToolConfirmationHost {
    fn confirm(
        &self,
        _prompt: ToolConfirmationPrompt,
        _cancel: CancellationToken,
    ) -> ToolConfirmationFuture<'_> {
        Box::pin(std::future::ready(Ok(ToolConfirmationDecision::Deny)))
    }
}

#[derive(Clone)]
struct CachedDecisionModel {
    selector: String,
    allowed_models: Option<Vec<String>>,
    resolved: Arc<ResolvedDecisionModel>,
}

/// Shared execution runner for all Decision-API-backed harness interventions.
///
/// Resolves the effective decision model with precedence
/// `interventions.model` > `decision_model_override` > `settings.decisionModel`,
/// caches the resolved model by selector and `allowedModels`, persists billed
/// `"decision"` rows to [`UsageStore`], and records `"decision_intervention"`
/// feature outcomes on [`SessionCounters`].
pub struct DecisionInterventionRunner {
    settings: Arc<Mutex<SettingsManager>>,
    agent_dir: PathBuf,
    decision_model_override: Option<String>,
    session_id: String,
    usage_store: Arc<dyn UsageStore>,
    counters: Arc<SessionCounters>,
    cache: Arc<Mutex<Option<CachedDecisionModel>>>,
}

impl DecisionInterventionRunner {
    /// Construct a runner bound to the session's settings, usage store, and telemetry counters.
    #[must_use]
    pub fn new(
        settings: Arc<Mutex<SettingsManager>>,
        agent_dir: PathBuf,
        decision_model_override: Option<String>,
        session_id: String,
        usage_store: Arc<dyn UsageStore>,
        counters: Arc<SessionCounters>,
    ) -> Self {
        Self {
            settings,
            agent_dir,
            decision_model_override,
            session_id,
            usage_store,
            counters,
            cache: Arc::new(Mutex::new(None)),
        }
    }

    /// Fast in-memory snapshot of the current [`InterventionsSettings`].
    #[must_use]
    pub fn interventions(&self) -> InterventionsSettings {
        self.settings
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get_interventions()
    }

    /// Execute one typed decision call for `intervention_name`, persisting its
    /// `"decision"` usage row and noting `"decision_intervention"` telemetry.
    ///
    /// # Errors
    ///
    /// Returns an error if cancelled, if no usable decision model can be
    /// resolved, or if the underlying decision provider call fails or is refused.
    pub async fn decide(
        &self,
        intervention_name: &'static str,
        request: &TypedDecisionRequest,
        cancel: Option<&CancellationToken>,
    ) -> anyhow::Result<TypedDecisionResponse> {
        if cancel.is_some_and(CancellationToken::is_cancelled) {
            self.counters
                .note_feature_outcome(DECISION_INTERVENTION_FEATURE, "canceled");
            return Err(anyhow!("intervention decision cancelled"));
        }

        self.counters
            .note_feature_outcome(DECISION_INTERVENTION_FEATURE, "initiated");

        let resolved = match self.resolve_cached_model().await {
            Ok(model) => model,
            Err(error) => {
                self.counters
                    .note_feature_outcome(DECISION_INTERVENTION_FEATURE, "unavailable");
                return Err(error);
            }
        };

        let started = Instant::now();
        let result = serve_typed_decision(&resolved, request, cancel).await;
        let latency_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        let (provider, model_id) = resolved.provider_and_id();

        match result {
            Ok(response) => {
                let entry = json!({
                    "provider": provider,
                    "modelId": model_id,
                    "api": resolved.api(),
                    "mode": "intervention",
                    "intervention": intervention_name,
                    "latencyMs": latency_ms,
                    "usage": response.usage,
                    "answers": response.answers,
                    "refused": false,
                });
                if let Err(error) = self
                    .usage_store
                    .append_custom_entry(
                        self.session_id.clone(),
                        DECISION_CUSTOM_TYPE.to_string(),
                        entry,
                    )
                    .await
                {
                    eprintln!("pa-core: intervention decision entry not persisted: {error}");
                }
                self.counters
                    .note_feature_outcome(DECISION_INTERVENTION_FEATURE, "completed");
                Ok(response)
            }
            Err(error) => {
                if let Some(refused) = error.downcast_ref::<RefusedDecisionReply>() {
                    let entry = json!({
                        "provider": provider,
                        "modelId": model_id,
                        "api": resolved.api(),
                        "mode": "intervention",
                        "intervention": intervention_name,
                        "latencyMs": latency_ms,
                        "usage": refused.usage,
                        "refused": true,
                        "error": refused.to_string(),
                    });
                    if let Err(store_error) = self
                        .usage_store
                        .append_custom_entry(
                            self.session_id.clone(),
                            DECISION_CUSTOM_TYPE.to_string(),
                            entry,
                        )
                        .await
                    {
                        eprintln!(
                            "pa-core: refused intervention decision entry not persisted: {store_error}"
                        );
                    }
                }
                let outcome = if cancel.is_some_and(CancellationToken::is_cancelled) {
                    "canceled"
                } else {
                    "failed"
                };
                self.counters
                    .note_feature_outcome(DECISION_INTERVENTION_FEATURE, outcome);
                Err(error)
            }
        }
    }

    async fn resolve_cached_model(&self) -> anyhow::Result<Arc<ResolvedDecisionModel>> {
        let (settings_snapshot, effective_override, effective_selector, allowed_models) = {
            let guard = self
                .settings
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let interventions = guard.get_interventions();
            let effective_override = trim_non_empty(interventions.model.as_deref())
                .or_else(|| trim_non_empty(self.decision_model_override.as_deref()));
            let effective_selector = effective_override
                .clone()
                .or_else(|| guard.get_decision_model());
            let allowed_models = guard.get_allowed_models();

            if let Some(selector) = effective_selector.as_deref() {
                let cache_guard = self
                    .cache
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(cached) = cache_guard.as_ref() {
                    if cached.selector == selector && cached.allowed_models == allowed_models {
                        return Ok(Arc::clone(&cached.resolved));
                    }
                }
            }

            (
                guard.reopen(),
                effective_override,
                effective_selector,
                allowed_models,
            )
        };

        let agent_dir = self.agent_dir.clone();
        let cache = Arc::clone(&self.cache);
        tokio::task::spawn_blocking(move || {
            let resolved = resolve_decision_model_from_settings(
                &settings_snapshot,
                &agent_dir,
                effective_override.as_deref(),
            )
            .map_err(anyhow::Error::msg)?;
            let resolved = Arc::new(resolved);
            let mut cache_guard = cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *cache_guard = effective_selector.map(|selector| CachedDecisionModel {
                selector,
                allowed_models,
                resolved: Arc::clone(&resolved),
            });
            Ok(resolved)
        })
        .await
        .map_err(|error| anyhow!("intervention decision model resolution task failed: {error}"))?
    }
}

/// Compose two optional `after_tool_call` hooks so `first` runs on the raw tool
/// result and `second` observes any overrides returned by `first`.
#[must_use]
pub fn chain_after_tool_call(
    first: Option<AfterToolCallFn>,
    second: Option<AfterToolCallFn>,
) -> Option<AfterToolCallFn> {
    match (first, second) {
        (None, None) => None,
        (Some(hook), None) | (None, Some(hook)) => Some(hook),
        (Some(first), Some(second)) => Some(Arc::new(move |context, signal| {
            let first = Arc::clone(&first);
            let second = Arc::clone(&second);
            Box::pin(async move {
                let first_override = first(context.clone(), signal.clone()).await?;
                let mut next_context = context;
                if let Some(ref ov) = first_override {
                    if let Some(content) = &ov.content {
                        next_context.result.content.clone_from(content);
                    }
                    if let Some(details) = &ov.details {
                        next_context.result.details.clone_from(details);
                    }
                    if let Some(is_error) = ov.is_error {
                        next_context.is_error = is_error;
                    }
                }
                let second_override = second(next_context, signal).await?;
                Ok(match (first_override, second_override) {
                    (None, None) => None,
                    (Some(a), None) => Some(a),
                    (None, Some(b)) => Some(b),
                    (Some(a), Some(b)) => Some(AfterToolCallResult {
                        content: b.content.or(a.content),
                        details: b.details.or(a.details),
                        is_error: b.is_error.or(a.is_error),
                        terminate: match (a.terminate, b.terminate) {
                            (Some(true), _) | (_, Some(true)) => Some(true),
                            (_, Some(v)) | (Some(v), None) => Some(v),
                            (None, None) => None,
                        },
                    }),
                })
            })
        })),
    }
}

pub(crate) struct AbortBridgeGuard {
    watcher: Option<tokio::task::JoinHandle<()>>,
}

impl Drop for AbortBridgeGuard {
    fn drop(&mut self) {
        if let Some(handle) = self.watcher.take() {
            handle.abort();
        }
    }
}

/// Bridge an [`AbortSignal`] onto a [`CancellationToken`]; dropping the guard
/// stops the background watcher immediately.
pub(crate) fn cancellation_for_abort_signal(
    signal: &AbortSignal,
) -> (CancellationToken, AbortBridgeGuard) {
    let token = CancellationToken::new();
    if signal.is_aborted() {
        token.cancel();
        return (token, AbortBridgeGuard { watcher: None });
    }
    let watched_signal = signal.clone();
    let watched_token = token.clone();
    let watcher = tokio::spawn(async move {
        watched_signal.aborted().await;
        watched_token.cancel();
    });
    (
        token,
        AbortBridgeGuard {
            watcher: Some(watcher),
        },
    )
}

pub(crate) fn trim_non_empty(value: Option<&str>) -> Option<String> {
    value
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

/// Truncate UTF-8 text to at most `max_chars` Unicode scalar values.
pub(crate) fn truncate_text(text: &str, max_chars: usize) -> String {
    let mut chars = text.chars();
    let truncated: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{truncated}…")
    } else {
        truncated
    }
}

/// Extract the most recent user message text from `messages`, truncated to `max_chars`.
pub(crate) fn last_user_text(messages: &[AgentMessage], max_chars: usize) -> Option<String> {
    for message in messages.iter().rev() {
        let AgentMessage::Standard(Message::User(user)) = message else {
            continue;
        };
        let text = match &user.content {
            UserContent::Text(s) => s.clone(),
            UserContent::Parts(parts) => parts
                .iter()
                .filter_map(|part| match part {
                    UserPart::Text(t) => Some(t.text.as_str()),
                    UserPart::Image(_) | UserPart::Video(_) => None,
                })
                .collect::<Vec<_>>()
                .join("\n"),
        };
        let trimmed = text.trim();
        if !trimmed.is_empty() {
            return Some(truncate_text(trimmed, max_chars));
        }
    }
    None
}
