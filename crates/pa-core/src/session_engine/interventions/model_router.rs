//! `before_invocation` sticky model router backed by the Decision API.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use serde_json::json;
use tokio_util::sync::CancellationToken;

use crate::session_engine::decision_api::types::{
    DecisionAnswer, DecisionQuestion, TypedDecisionRequest,
};

use super::{truncate_text, DecisionInterventionRunner};

const MAX_PROMPT_CHARS: usize = 4_000;

/// Sticky per-session model router powered by the Decision API.
///
/// When enabled with at least two candidates, selects a candidate model before
/// a prompt executes and pins it for subsequent turns (when `sticky` is true)
/// so provider prompt caches stay warm. Manual model overrides call
/// [`StickyModelRouter::clear`] to reset the pin.
pub struct StickyModelRouter {
    runner: Arc<DecisionInterventionRunner>,
    pinned: Mutex<Option<String>>,
}

impl StickyModelRouter {
    /// Construct a new router backed by `runner` with no pinned model.
    #[must_use]
    pub fn new(runner: Arc<DecisionInterventionRunner>) -> Self {
        Self {
            runner,
            pinned: Mutex::new(None),
        }
    }

    /// Currently pinned model selector, if any.
    #[must_use]
    pub fn pinned_model(&self) -> Option<String> {
        self.pinned
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Clear any pinned model selection (for `/model` manual override resets).
    pub fn clear(&self) {
        *self
            .pinned
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    /// Select a candidate model selector for `prompt`, or `None` when disabled,
    /// under-configured, uncertain, timed out, or errored (never blocks a turn).
    pub async fn select_for_prompt(
        &self,
        prompt: &str,
        cancel: &CancellationToken,
    ) -> Option<String> {
        let interventions = self.runner.interventions();
        if interventions.enabled != Some(true) {
            return None;
        }
        let cfg = interventions
            .model_router
            .filter(|router| router.enabled == Some(true))?;
        if cfg.candidates.len() < 2 {
            return None;
        }

        if cfg.sticky.unwrap_or(true) {
            if let Some(pinned) = self.pinned_model() {
                return Some(pinned);
            }
        }

        let criteria = cfg
            .candidates
            .iter()
            .map(|candidate| {
                let description = if candidate.description.trim().is_empty() {
                    candidate.model.clone()
                } else {
                    candidate.description.clone()
                };
                (candidate.model.clone(), description)
            })
            .collect::<Vec<_>>();

        let mut questions = BTreeMap::new();
        questions.insert(
            "route".to_string(),
            DecisionQuestion::Choice {
                instructions: Some(
                    "Choose the best candidate model for handling this user prompt.".to_string(),
                ),
                criteria,
            },
        );

        let request = TypedDecisionRequest {
            state: json!({
                "prompt": truncate_text(prompt, MAX_PROMPT_CHARS),
            }),
            questions,
            images: Vec::new(),
            min_confidence: cfg.min_confidence,
            timeout_ms: cfg.timeout_ms,
        };

        let response = self
            .runner
            .decide("model_router", &request, Some(cancel))
            .await
            .ok()?;

        let DecisionAnswer::Choice {
            choice: Some(selected),
            uncertain: false,
            ..
        } = response.answers.get("route")?
        else {
            return None;
        };

        if !cfg
            .candidates
            .iter()
            .any(|candidate| candidate.model == *selected)
        {
            return None;
        }

        *self
            .pinned
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(selected.clone());
        Some(selected.clone())
    }
}
