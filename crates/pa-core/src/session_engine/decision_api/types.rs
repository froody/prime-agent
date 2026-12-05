//! Shared types, request parsing, answer validation, and calibration for the
//! Decision API (`serve_typed_decision`, `serve_decision_request`, `rlm.decide`).

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, PoisonError};

use anyhow::{anyhow, bail};
use pa_types::ai::Usage;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::models::ModelRegistry;

/// One decision call's default wall-clock bound.
pub(crate) const DECISION_TIMEOUT_MS: u64 = 30_000;

/// Output budget for one JSON decision reply.
pub(crate) const DECISION_MAX_TOKENS: u64 = 1024;

/// Maximum number of images accepted on one decision request.
pub(crate) const MAX_IMAGES_PER_REQUEST: usize = 4;

/// Default instructions when a choice question omits `"instructions"`.
pub(crate) const DEFAULT_INSTRUCTIONS: &str =
    "Choose the next action that best advances the goal given the observation.";

/// Model API tag for the native System One structured-decision endpoint (`POST {base_url}/systemone`).
pub(crate) const SYSTEMONE_API: &str = "systemone";

/// Model API tag for the Strands / Decisions API endpoint (`POST {base_url}/v1/decide`).
pub(crate) const DECISIONS_API: &str = "decisions-api";

/// Maximum error-body characters included in HTTP failure messages.
pub(crate) const ERROR_BODY_CHARS: usize = 500;

/// The actionable refusal when `decisionModel` is unset.
pub(crate) fn unconfigured_message() -> String {
    "decisionModel is not set in settings.json. Set it to the decision model \
     reference (\"provider/model-id\" or a bare id), e.g. \"prime-inference/clef\"."
        .to_string()
}

/// The actionable refusal when the configured reference does not resolve to
/// an available, authenticated model.
pub(crate) fn unusable_message(reference: &str) -> String {
    format!(
        "decisionModel \"{reference}\" could not be resolved to an available, \
         authenticated model.\n\nFix the decisionModel setting (settings.json) or \
         authenticate the provider, then retry the decision."
    )
}

/// A resolved `decisionModel` entry plus the registry handle used to refresh
/// its credential per request. The model selection is resolved once; auth is
/// re-resolved on every call so rotated tokens and refreshed OAuth
/// credentials take effect without recreating the model handle.
pub struct ResolvedDecisionModel {
    pub(crate) model: pa_types::ai::Model,
    pub(crate) registry: Arc<Mutex<ModelRegistry>>,
    pub(crate) settings: crate::settings::SettingsManager,
}

impl ResolvedDecisionModel {
    /// Human-readable `"provider/model-id"` selector.
    #[must_use]
    pub fn label(&self) -> String {
        format!("{}/{}", self.model.provider, self.model.id)
    }

    /// The resolved `(provider, model_id)` pair.
    #[must_use]
    pub fn provider_and_id(&self) -> (&str, &str) {
        (&self.model.provider, &self.model.id)
    }

    /// The resolved model's API identifier (e.g. `"systemone"`, `"decisions-api"`,
    /// `"openai-completions"`).
    #[must_use]
    pub fn api(&self) -> &str {
        &self.model.api
    }

    /// The underlying resolved [`pa_types::ai::Model`].
    #[must_use]
    pub fn model(&self) -> &pa_types::ai::Model {
        &self.model
    }

    /// Resolve this call's request auth (API key + custom headers + any
    /// per-credential model shape) directly from the registry, bounded by
    /// `deadline`.
    pub(crate) async fn resolve_request_auth(
        &self,
        deadline: tokio::time::Instant,
    ) -> anyhow::Result<crate::models::ResolvedRequestAuth> {
        let registry = Arc::clone(&self.registry);
        let model = self.model.clone();
        let resolution = tokio::task::spawn_blocking(move || {
            let mut registry = registry.lock().unwrap_or_else(PoisonError::into_inner);
            registry.auth.reload();
            registry.get_api_key_and_headers(&model, None)
        });
        let auth = tokio::time::timeout(
            deadline.saturating_duration_since(tokio::time::Instant::now()),
            resolution,
        )
        .await
        .map_err(|_| anyhow!("the decision model request auth timed out"))?
        .map_err(|error| anyhow!("the decision auth resolution failed: {error}"))?;
        if !auth.ok {
            bail!(
                "{}",
                auth.error
                    .unwrap_or_else(|| unusable_message(&self.label()))
            );
        }
        Ok(auth)
    }
}

/// The model replied, spent tokens, and its reply did not validate as a
/// decision. Downcast from `serve_decision_request` or `serve_typed_decision`'s
/// error so callers can still bill the call's usage on the ledger.
#[derive(Debug)]
pub struct RefusedDecisionReply {
    pub reply: String,
    pub usage: Usage,
    pub(crate) refusal: anyhow::Error,
}

impl std::fmt::Display for RefusedDecisionReply {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.refusal)
    }
}

impl std::error::Error for RefusedDecisionReply {}

/// One legacy single-choice decision served by [`super::serve_decision_request`]:
/// the validated `action` payload alongside the call's usage so the session
/// ledger bills the call.
#[derive(Debug)]
pub struct ServedDecision {
    pub action: Value,
    pub usage: Usage,
}

/// One typed question in a [`TypedDecisionRequest`].
#[derive(Debug, Clone, PartialEq)]
pub enum DecisionQuestion {
    /// Categorical selection among named options with optional descriptions.
    Choice {
        instructions: Option<String>,
        criteria: Vec<(String, String)>,
    },
    /// Boolean ("noul") primitive judgment.
    Noul {
        instructions: Option<String>,
        true_criteria: Option<String>,
        false_criteria: Option<String>,
    },
    /// Continuous calibrated score in `[0.0, 1.0]`.
    Score {
        instructions: Option<String>,
        criteria: Option<String>,
    },
}

impl DecisionQuestion {
    /// Canonical question kind tag (`"choice"`, `"noul"`, or `"score"`).
    #[must_use]
    pub const fn kind(&self) -> &'static str {
        match self {
            Self::Choice { .. } => "choice",
            Self::Noul { .. } => "noul",
            Self::Score { .. } => "score",
        }
    }
}

/// One typed answer in a [`TypedDecisionResponse`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DecisionAnswer {
    Choice {
        choice: Option<String>,
        confidence: Option<f64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        probabilities: Option<BTreeMap<String, f64>>,
        uncertain: bool,
    },
    Noul {
        value: Option<bool>,
        confidence: Option<f64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        probabilities: Option<BTreeMap<String, f64>>,
        uncertain: bool,
    },
    Score {
        score: Option<f64>,
        confidence: Option<f64>,
        uncertain: bool,
    },
}

impl DecisionAnswer {
    /// Reported confidence score in `[0.0, 1.0]`, if present.
    #[must_use]
    pub fn confidence(&self) -> Option<f64> {
        match self {
            Self::Choice { confidence, .. }
            | Self::Noul { confidence, .. }
            | Self::Score { confidence, .. } => *confidence,
        }
    }

    /// Whether calibration marked this answer as uncertain.
    #[must_use]
    pub fn is_uncertain(&self) -> bool {
        match self {
            Self::Choice { uncertain, .. }
            | Self::Noul { uncertain, .. }
            | Self::Score { uncertain, .. } => *uncertain,
        }
    }

    /// Apply confidence calibration: when `min_confidence` is `Some(threshold)`
    /// and `confidence.is_none_or(|c| c < threshold)`, mark `uncertain = true`
    /// and clear the primary answer (`choice` / `value` / `score` = `None`).
    pub fn apply_min_confidence(&mut self, min_confidence: Option<f64>) {
        let Some(threshold) = min_confidence else {
            return;
        };
        match self {
            Self::Choice {
                choice,
                confidence,
                uncertain,
                ..
            } => {
                if confidence.is_none_or(|c| c < threshold) {
                    *uncertain = true;
                    *choice = None;
                }
            }
            Self::Noul {
                value,
                confidence,
                uncertain,
                ..
            } => {
                if confidence.is_none_or(|c| c < threshold) {
                    *uncertain = true;
                    *value = None;
                }
            }
            Self::Score {
                score,
                confidence,
                uncertain,
            } => {
                if confidence.is_none_or(|c| c < threshold) {
                    *uncertain = true;
                    *score = None;
                }
            }
        }
    }
}

/// Typed multi-question decision request served by [`super::serve_typed_decision`].
#[derive(Debug, Clone, PartialEq)]
pub struct TypedDecisionRequest {
    pub state: Value,
    pub questions: BTreeMap<String, DecisionQuestion>,
    pub images: Vec<(String, String)>,
    pub min_confidence: Option<f64>,
    pub timeout_ms: Option<u64>,
}

/// Typed multi-question decision response returned by [`super::serve_typed_decision`].
#[derive(Debug, Clone, PartialEq)]
pub struct TypedDecisionResponse {
    pub answers: BTreeMap<String, DecisionAnswer>,
    pub usage: Usage,
    pub model: String,
    pub provider: String,
}

/// Cancels a provider stream's token when dropped, so timeouts and caller
/// cancellation never leave an in-flight provider request running in the background.
pub(crate) struct CancelOnDrop(pub(crate) tokio_util::sync::CancellationToken);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

/// Parse the legacy single-choice JSON request accepted by `serve_decision_request`
/// (preserving the Decision API child's strict single-question validation and
/// exact error messages).
pub(crate) fn parse_legacy_decision_request(
    request: Value,
) -> anyhow::Result<TypedDecisionRequest> {
    let Value::Object(mut request) = request else {
        bail!("a decision request needs a request object");
    };
    if let Some(model) = request.remove("model") {
        if !model.is_null() {
            bail!(
                "The decision model comes from the decisionModel setting; the \
                 request carries no model (got {model})."
            );
        }
    }
    let unknown: Vec<String> = request
        .keys()
        .filter(|key| !matches!(key.as_str(), "state" | "questions" | "images"))
        .cloned()
        .collect();
    if !unknown.is_empty() {
        bail!(
            "decision requests carry unsupported fields: {}. Only \"state\", \"questions\", and \
             \"images\" are allowed.",
            unknown
                .iter()
                .map(|key| format!("{key:?}"))
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    let state = request
        .get("state")
        .cloned()
        .ok_or_else(|| anyhow!("a decision request needs a \"state\" value"))?;
    let Some(question) = request
        .get("questions")
        .and_then(Value::as_object)
        .and_then(|questions| questions.get("action"))
        .cloned()
    else {
        bail!("a decision request needs a \"questions\" object with an \"action\" question");
    };
    if let Some(kind) = question.get("type") {
        if kind != "choice" {
            bail!(
                "the \"action\" question must have type \"choice\", not {kind}. The Decision API \
                 serves one action choice per request."
            );
        }
    }
    let instructions = match question.get("instructions") {
        None | Some(Value::Null) => DEFAULT_INSTRUCTIONS.to_string(),
        Some(Value::String(text)) => text.clone(),
        Some(other) => {
            bail!("the \"action\" question's instructions must be a string, not {other}.")
        }
    };
    let criteria = parse_criteria_object(question.get("criteria"))?;
    let images = parse_images(request.get("images"))?;

    let mut questions = BTreeMap::new();
    questions.insert(
        "action".to_string(),
        DecisionQuestion::Choice {
            instructions: Some(instructions),
            criteria,
        },
    );
    Ok(TypedDecisionRequest {
        state,
        questions,
        images,
        min_confidence: None,
        timeout_ms: None,
    })
}

/// Parse one typed question specification from JSON (used by `rlm.decide`
/// batched `questions` mode). Accepts:
/// - `choice`: `"criteria": {"a": "desc"}` OR `"options": ["a", "b"]`
/// - `noul`: optional `"instructions"`, `"true_criteria"`, `"false_criteria"`
/// - `score`: optional `"instructions"`, `"criteria"`
pub(crate) fn parse_typed_question(
    name: &str,
    value: &Value,
    default_instructions: Option<&str>,
) -> anyhow::Result<DecisionQuestion> {
    let Some(obj) = value.as_object() else {
        bail!("question \"{name}\" must be a JSON object");
    };
    let kind = match obj.get("type").and_then(Value::as_str) {
        Some(kind) => kind,
        None if obj.contains_key("criteria") || obj.contains_key("options") => "choice",
        None => bail!(
            "question \"{name}\" requires a \"type\" field (\"choice\", \"noul\", or \"score\")"
        ),
    };
    let instructions = parse_optional_string(obj.get("instructions"), "instructions")?
        .or_else(|| default_instructions.map(str::to_string));

    match kind {
        "choice" => {
            let criteria = match (obj.get("criteria"), obj.get("options")) {
                (Some(c), _) => parse_criteria_object(Some(c))?,
                (None, Some(opts)) => parse_options_array(name, opts)?,
                (None, None) => bail!(
                    "choice question \"{name}\" requires a non-empty \"criteria\" object or \"options\" array"
                ),
            };
            Ok(DecisionQuestion::Choice {
                instructions,
                criteria,
            })
        }
        "noul" => {
            let true_criteria = parse_optional_string(
                obj.get("true_criteria").or_else(|| obj.get("trueCriteria")),
                "true_criteria",
            )?;
            let false_criteria = parse_optional_string(
                obj.get("false_criteria")
                    .or_else(|| obj.get("falseCriteria")),
                "false_criteria",
            )?;
            Ok(DecisionQuestion::Noul {
                instructions,
                true_criteria,
                false_criteria,
            })
        }
        "score" => {
            let criteria = parse_optional_string(obj.get("criteria"), "criteria")?;
            Ok(DecisionQuestion::Score {
                instructions,
                criteria,
            })
        }
        other => bail!(
            "question \"{name}\" has unsupported type \"{other}\" (expected \"choice\", \"noul\", or \"score\")"
        ),
    }
}

fn parse_optional_string(value: Option<&Value>, field: &str) -> anyhow::Result<Option<String>> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => {
            let trimmed = text.trim();
            Ok((!trimmed.is_empty()).then(|| trimmed.to_string()))
        }
        Some(other) => bail!("the \"{field}\" field must be a string, not {other}"),
    }
}

pub(crate) fn parse_criteria_object(
    value: Option<&Value>,
) -> anyhow::Result<Vec<(String, String)>> {
    let Some(criteria_value) = value.and_then(Value::as_object) else {
        bail!(
            "the \"action\" question needs a \"criteria\" object of action names to descriptions"
        );
    };
    if criteria_value.is_empty() {
        bail!(
            "the \"action\" question's \"criteria\" object is empty; a decision needs actions to \
             choose from"
        );
    }
    let mut criteria = Vec::with_capacity(criteria_value.len());
    for (name, applies) in criteria_value {
        let Some(when) = applies.as_str() else {
            bail!(
                "the \"criteria\" entry {name:?} must be a string describing when the action \
                 applies, not {applies}"
            );
        };
        if name.is_empty() {
            bail!("the \"criteria\" object has an empty action name");
        }
        criteria.push((name.clone(), when.to_string()));
    }
    Ok(criteria)
}

fn parse_options_array(
    question_name: &str,
    value: &Value,
) -> anyhow::Result<Vec<(String, String)>> {
    let Some(items) = value.as_array() else {
        bail!("choice question \"{question_name}\" \"options\" must be an array of strings");
    };
    if items.is_empty() {
        bail!("choice question \"{question_name}\" \"options\" must contain at least one option");
    }
    let mut seen = std::collections::HashSet::with_capacity(items.len());
    let mut criteria = Vec::with_capacity(items.len());
    for item in items {
        let Some(option) = item.as_str() else {
            bail!(
                "choice question \"{question_name}\" \"options\" entries must be strings, not {item}"
            );
        };
        let trimmed = option.trim();
        if trimmed.is_empty() {
            bail!("choice question \"{question_name}\" \"options\" entries must be non-empty");
        }
        if !seen.insert(trimmed.to_string()) {
            bail!("choice question \"{question_name}\" contains duplicate option \"{trimmed}\"");
        }
        criteria.push((trimmed.to_string(), String::new()));
    }
    Ok(criteria)
}

/// Parse an optional `"images"` array of up to [`MAX_IMAGES_PER_REQUEST`] data URLs.
pub(crate) fn parse_images(value: Option<&Value>) -> anyhow::Result<Vec<(String, String)>> {
    match value {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(list)) => {
            if list.len() > MAX_IMAGES_PER_REQUEST {
                bail!(
                    "a decision carries at most {MAX_IMAGES_PER_REQUEST} images, got {}",
                    list.len()
                );
            }
            let mut images = Vec::with_capacity(list.len());
            for image in list {
                let Some(url) = image.as_str() else {
                    bail!(
                        "decision images must be data URL strings like \
                         \"data:image/png;base64,...\", got {image}"
                    );
                };
                images.push(parse_image_data_url(url)?);
            }
            Ok(images)
        }
        Some(other) => {
            bail!("decision \"images\" must be an array of data URL strings, not {other}.")
        }
    }
}

fn parse_image_data_url(url: &str) -> anyhow::Result<(String, String)> {
    let invalid =
        || anyhow!("decision images must be data URL strings like \"data:image/png;base64,...\"");
    let (header, data) = url.split_once(',').ok_or_else(invalid)?;
    if !header.starts_with("data:image/") || !header.ends_with(";base64") {
        return Err(invalid());
    }
    let mime = header
        .strip_prefix("data:")
        .and_then(|rest| rest.strip_suffix(";base64"))
        .ok_or_else(invalid)?;
    if mime.is_empty() || data.is_empty() {
        return Err(invalid());
    }
    Ok((mime.to_string(), data.to_string()))
}

/// Parse an optional `"min_confidence"` number in `[0.0, 1.0]`.
pub(crate) fn parse_min_confidence(value: Option<&Value>) -> anyhow::Result<Option<f64>> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(v) => {
            let Some(num) = v.as_f64() else {
                bail!("min_confidence must be a finite number in [0.0, 1.0], not {v}");
            };
            if !num.is_finite() || !(0.0..=1.0).contains(&num) {
                bail!("min_confidence must be a finite number in [0.0, 1.0], got {num}");
            }
            Ok(Some(num))
        }
    }
}

/// Parse raw text (possibly wrapped in a markdown code fence) into a JSON value.
pub(crate) fn parse_reply_json(raw: &str) -> anyhow::Result<Value> {
    if let Ok(value) = serde_json::from_str::<Value>(raw) {
        return Ok(value);
    }
    if let Some(fenced) = strip_json_fence(raw) {
        if let Ok(value) = serde_json::from_str::<Value>(fenced) {
            return Ok(value);
        }
    }
    bail!("the decision model did not return valid JSON")
}

fn strip_json_fence(raw: &str) -> Option<&str> {
    let start = raw.find("```")?;
    let after_open = &raw[start + 3..];
    let body_start = after_open.find('\n')? + 1;
    let body = &after_open[body_start..];
    let end = body.rfind("```")?;
    Some(body[..end].trim())
}

/// Validate a parsed JSON object containing answers for all questions in
/// `questions`, and apply `min_confidence` calibration.
pub(crate) fn parse_typed_answers(
    parsed: &Value,
    questions: &BTreeMap<String, DecisionQuestion>,
    min_confidence: Option<f64>,
) -> anyhow::Result<BTreeMap<String, DecisionAnswer>> {
    let Some(root_obj) = parsed.as_object() else {
        bail!("the decision model reply must be a JSON object");
    };

    let container = if !questions.contains_key("answers")
        && root_obj.get("answers").and_then(Value::as_object).is_some()
        && !questions.keys().all(|k| root_obj.contains_key(k))
    {
        root_obj
            .get("answers")
            .and_then(Value::as_object)
            .expect("checked above")
    } else {
        root_obj
    };

    let mut answers = BTreeMap::new();
    for (name, question) in questions {
        let entry = match container.get(name) {
            Some(value) => value,
            None if questions.len() == 1 && looks_like_direct_answer(container, question) => parsed,
            None => bail!("the decision model reply is missing an answer for \"{name}\""),
        };
        let mut answer = parse_single_answer(name, entry, question)?;
        answer.apply_min_confidence(min_confidence);
        answers.insert(name.clone(), answer);
    }
    Ok(answers)
}

fn looks_like_direct_answer(
    obj: &serde_json::Map<String, Value>,
    question: &DecisionQuestion,
) -> bool {
    match question {
        DecisionQuestion::Choice { .. } => obj.contains_key("choice"),
        DecisionQuestion::Noul { .. } => obj.contains_key("value") || obj.contains_key("answer"),
        DecisionQuestion::Score { .. } => obj.contains_key("score"),
    }
}

fn parse_single_answer(
    name: &str,
    entry: &Value,
    question: &DecisionQuestion,
) -> anyhow::Result<DecisionAnswer> {
    let Some(obj) = entry.as_object() else {
        bail!("the decision model's answer for \"{name}\" must be a JSON object");
    };
    match question {
        DecisionQuestion::Choice { criteria, .. } => parse_choice_answer(obj, criteria),
        DecisionQuestion::Noul { .. } => parse_noul_answer(name, obj),
        DecisionQuestion::Score { .. } => parse_score_answer(name, obj),
    }
}

fn parse_choice_answer(
    obj: &serde_json::Map<String, Value>,
    criteria: &[(String, String)],
) -> anyhow::Result<DecisionAnswer> {
    let choice = obj
        .get("choice")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("the decision model reply is missing a string \"choice\""))?;
    let valid_choices: Vec<&str> = criteria.iter().map(|(name, _)| name.as_str()).collect();
    if !valid_choices.contains(&choice) {
        bail!(
            "the decision model chose \"{choice}\", which is not one of the requested actions: {}",
            valid_choices.join(", ")
        );
    }
    let probabilities = parse_choice_probabilities(obj.get("probabilities"), &valid_choices)?;
    let confidence = parse_optional_confidence(obj.get("confidence"))?
        .or_else(|| probabilities.as_ref().and_then(|p| p.get(choice).copied()));
    Ok(DecisionAnswer::Choice {
        choice: Some(choice.to_string()),
        confidence,
        probabilities,
        uncertain: false,
    })
}

fn parse_noul_answer(
    name: &str,
    obj: &serde_json::Map<String, Value>,
) -> anyhow::Result<DecisionAnswer> {
    let raw_val = obj
        .get("value")
        .or_else(|| obj.get("choice"))
        .or_else(|| obj.get("answer"))
        .ok_or_else(|| anyhow!("the decision model answer for \"{name}\" is missing \"value\""))?;
    let value = parse_bool_value(raw_val).ok_or_else(|| {
        anyhow!("the decision model answer for \"{name}\" must be a boolean, got {raw_val}")
    })?;
    let probabilities = parse_generic_probabilities(obj.get("probabilities"))?;
    let confidence = parse_optional_confidence(obj.get("confidence"))?.or_else(|| {
        probabilities.as_ref().and_then(|probs| {
            let key = if value { "true" } else { "false" };
            probs
                .get(key)
                .copied()
                .or_else(|| probs.values().copied().reduce(f64::max))
        })
    });
    Ok(DecisionAnswer::Noul {
        value: Some(value),
        confidence,
        probabilities,
        uncertain: false,
    })
}

fn parse_score_answer(
    name: &str,
    obj: &serde_json::Map<String, Value>,
) -> anyhow::Result<DecisionAnswer> {
    let raw_score = obj
        .get("score")
        .or_else(|| obj.get("value"))
        .ok_or_else(|| anyhow!("the decision model answer for \"{name}\" is missing \"score\""))?;
    let Some(score) = raw_score.as_f64() else {
        bail!(
            "the decision model answer for \"{name}\" \"score\" must be a number, got {raw_score}"
        );
    };
    if !score.is_finite() || !(0.0..=1.0).contains(&score) {
        bail!(
            "the decision model answer for \"{name}\" \"score\" must be a finite number in [0.0, 1.0], got {score}"
        );
    }
    let confidence = parse_optional_confidence(obj.get("confidence"))?;
    Ok(DecisionAnswer::Score {
        score: Some(score),
        confidence,
        uncertain: false,
    })
}

pub(crate) fn parse_bool_value(value: &Value) -> Option<bool> {
    match value {
        Value::Bool(b) => Some(*b),
        Value::String(s) => match s.trim().to_ascii_lowercase().as_str() {
            "true" | "yes" => Some(true),
            "false" | "no" => Some(false),
            _ => None,
        },
        _ => None,
    }
}

pub(crate) fn parse_optional_confidence(value: Option<&Value>) -> anyhow::Result<Option<f64>> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(v) => match v.as_f64() {
            Some(c) if c.is_finite() => Ok(Some(c.clamp(0.0, 1.0))),
            _ => bail!("the decision model returned a non-numeric confidence: {v}"),
        },
    }
}

pub(crate) fn parse_choice_probabilities(
    value: Option<&Value>,
    valid_choices: &[&str],
) -> anyhow::Result<Option<BTreeMap<String, f64>>> {
    let Some(raw) = value else {
        return Ok(None);
    };
    if raw.is_null() {
        return Ok(None);
    }
    let Some(map) = raw.as_object() else {
        bail!("the decision model returned non-object probabilities");
    };
    let mut out = BTreeMap::new();
    for (action, score) in map {
        if !valid_choices.contains(&action.as_str()) {
            bail!("the decision model returned a probability for unknown action \"{action}\"");
        }
        let Some(p) = score.as_f64() else {
            bail!("the decision model returned a non-numeric probability for \"{action}\"");
        };
        if !p.is_finite() || !(0.0..=1.0).contains(&p) {
            bail!("the decision model returned an out-of-range probability for \"{action}\": {p}");
        }
        out.insert(action.clone(), p);
    }
    Ok(Some(out))
}

pub(crate) fn parse_generic_probabilities(
    value: Option<&Value>,
) -> anyhow::Result<Option<BTreeMap<String, f64>>> {
    let Some(raw) = value else {
        return Ok(None);
    };
    if raw.is_null() {
        return Ok(None);
    }
    let Some(map) = raw.as_object() else {
        bail!("the decision model returned non-object probabilities");
    };
    let mut out = BTreeMap::new();
    for (label, score) in map {
        let Some(p) = score.as_f64() else {
            bail!("the decision model returned a non-numeric probability for \"{label}\"");
        };
        if !p.is_finite() || !(0.0..=1.0).contains(&p) {
            bail!("the decision model returned an out-of-range probability for \"{label}\": {p}");
        }
        out.insert(label.clone(), p);
    }
    Ok(Some(out))
}

/// Convert a [`DecisionAnswer::Choice`] back into the legacy `ServedDecision.action`
/// JSON shape (`{"choice", "confidence", "probabilities"}`).
pub(crate) fn choice_answer_to_legacy_action(answer: &DecisionAnswer) -> anyhow::Result<Value> {
    let DecisionAnswer::Choice {
        choice,
        confidence,
        probabilities,
        ..
    } = answer
    else {
        bail!("expected a choice answer for legacy decision request");
    };
    let probs_value = match probabilities {
        Some(map) => {
            let mut obj = serde_json::Map::new();
            for (k, v) in map {
                obj.insert(k.clone(), json!(v));
            }
            Value::Object(obj)
        }
        None => Value::Null,
    };
    Ok(json!({
        "choice": choice,
        "confidence": confidence,
        "probabilities": probs_value,
    }))
}

/// Build an HTTP [`reqwest::header::HeaderMap`] with `Content-Type: application/json`,
/// optional `Authorization: Bearer`, and any custom model/auth headers.
pub(crate) fn build_http_headers(
    auth: &crate::models::ResolvedRequestAuth,
) -> reqwest::header::HeaderMap {
    let mut headers = reqwest::header::HeaderMap::new();
    headers.insert(
        reqwest::header::CONTENT_TYPE,
        "application/json".parse().expect("content-type header"),
    );
    if let Some(api_key) = auth.api_key.as_deref() {
        if let Ok(value) = reqwest::header::HeaderValue::from_str(&format!("Bearer {api_key}")) {
            headers.insert(reqwest::header::AUTHORIZATION, value);
        }
    }
    for (name, value) in auth.headers.as_ref().into_iter().flatten() {
        if let (Ok(name), Ok(value)) = (
            reqwest::header::HeaderName::from_bytes(name.as_bytes()),
            reqwest::header::HeaderValue::from_str(value),
        ) {
            headers.insert(name, value);
        }
    }
    headers
}

/// Extract endpoint `{input_tokens, output_tokens}` usage and price it through
/// `pa_ai::models::calculate_cost`.
pub(crate) fn usage_from_endpoint(parsed: &Value, model: &pa_types::ai::Model) -> Usage {
    let endpoint = parsed.get("usage");
    let input = endpoint
        .and_then(|u| u.get("input_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let output = endpoint
        .and_then(|u| u.get("output_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let mut usage = Usage {
        input,
        output,
        total_tokens: input.saturating_add(output),
        ..Default::default()
    };
    pa_ai::models::calculate_cost(model, &mut usage, None);
    usage
}
