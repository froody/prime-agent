//! Settings types. All fields optional; JSON values of the wrong type load
//! as `None` (the TS access-time typechecks), never a load error.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum MermaidRenderingMode {
    Off,
    Final,
    Streaming,
}

/// Where project context (AGENTS.md/CLAUDE.md and rules) is discovered.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ContextSearchPolicy {
    /// The global AGENTS.md plus the cwd ancestor chain.
    #[default]
    Default,
    /// Claude Code's discovery: `Default` plus the `.claude/rules` and
    /// `.agents/rules` directories of every ancestor, and on demand the
    /// subtree AGENTS.md/CLAUDE.md files and path-scoped rules covering the
    /// files the agent opens or edits below cwd.
    Claude,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum UpdateChannel {
    Stable,
    Nightly,
}

/// Thinking levels in wire form ("off" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max").
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ThinkingLevelSetting {
    Off,
    Minimal,
    Low,
    Medium,
    High,
    Xhigh,
    Max,
}

impl ThinkingLevelSetting {
    /// The reverse of [`ThinkingLevelSetting::model_level`]: a live switch (daemon
    /// `set_thinking_level`) persists a model-vocabulary level as the settings default.
    #[must_use]
    pub fn from_model_level(level: pa_types::ai::ModelThinkingLevel) -> ThinkingLevelSetting {
        match level {
            pa_types::ai::ModelThinkingLevel::Off => ThinkingLevelSetting::Off,
            pa_types::ai::ModelThinkingLevel::Minimal => ThinkingLevelSetting::Minimal,
            pa_types::ai::ModelThinkingLevel::Low => ThinkingLevelSetting::Low,
            pa_types::ai::ModelThinkingLevel::Medium => ThinkingLevelSetting::Medium,
            pa_types::ai::ModelThinkingLevel::High => ThinkingLevelSetting::High,
            pa_types::ai::ModelThinkingLevel::Xhigh => ThinkingLevelSetting::Xhigh,
            pa_types::ai::ModelThinkingLevel::Max => ThinkingLevelSetting::Max,
        }
    }

    /// The same level in the shared model vocabulary: the settings default
    /// feeds session thinking-level resolution.
    #[must_use]
    pub fn model_level(self) -> pa_types::ai::ModelThinkingLevel {
        match self {
            ThinkingLevelSetting::Off => pa_types::ai::ModelThinkingLevel::Off,
            ThinkingLevelSetting::Minimal => pa_types::ai::ModelThinkingLevel::Minimal,
            ThinkingLevelSetting::Low => pa_types::ai::ModelThinkingLevel::Low,
            ThinkingLevelSetting::Medium => pa_types::ai::ModelThinkingLevel::Medium,
            ThinkingLevelSetting::High => pa_types::ai::ModelThinkingLevel::High,
            ThinkingLevelSetting::Xhigh => pa_types::ai::ModelThinkingLevel::Xhigh,
            ThinkingLevelSetting::Max => pa_types::ai::ModelThinkingLevel::Max,
        }
    }

    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            ThinkingLevelSetting::Off => "off",
            ThinkingLevelSetting::Minimal => "minimal",
            ThinkingLevelSetting::Low => "low",
            ThinkingLevelSetting::Medium => "medium",
            ThinkingLevelSetting::High => "high",
            ThinkingLevelSetting::Xhigh => "xhigh",
            ThinkingLevelSetting::Max => "max",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum QueueModeSetting {
    All,
    #[serde(alias = "oneAtATime")]
    OneAtATime,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum TransportSetting {
    Auto,
    Sse,
    WebSocket,
    #[serde(rename = "websocket-cached")]
    WebSocketCached,
}

impl TransportSetting {
    /// The provider transport this setting asks for.
    #[must_use]
    pub fn provider_transport(self) -> pa_agent::types::Transport {
        match self {
            Self::Auto => pa_agent::types::Transport::Auto,
            Self::Sse => pa_agent::types::Transport::Sse,
            Self::WebSocket => pa_agent::types::Transport::Websocket,
            Self::WebSocketCached => pa_agent::types::Transport::WebsocketCached,
        }
    }
}

fn deserialize_threshold_percent<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<f64>, D::Error> {
    let value = serde_json::Value::deserialize(deserializer)?;
    Ok(value
        .as_f64()
        .filter(|percent| pa_types::compaction::is_valid_threshold_percent(*percent)))
}

/// `number | "unlimited"` autonomous limit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum AutonomousLimitSetting {
    Number(f64),
    Unlimited(String),
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CompactionSettings {
    pub enabled: Option<bool>,
    /// Percentage ceiling for automatic compaction; invalid values behave as unset.
    #[serde(default, deserialize_with = "deserialize_threshold_percent")]
    pub threshold_percent: Option<f64>,
    pub reserve_tokens: Option<u64>,
    pub keep_recent_tokens: Option<u64>,
    pub max_context_tokens: Option<u64>,
    pub agent_callable: Option<bool>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BranchSummarySettings {
    pub reserve_tokens: Option<u64>,
    pub skip_prompt: Option<bool>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AutoRefineSettings {
    pub enabled: Option<bool>,
    pub turn_interval: Option<u64>,
    pub compact: Option<bool>,
    pub cooldown_ms: Option<u64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProviderWaitSettings {
    pub enabled: Option<bool>,
    pub base_delay_ms: Option<u64>,
    pub max_delay_ms: Option<u64>,
    pub max_attempts: Option<u64>,
    pub max_wait_ms: Option<u64>,
    /// Park sessions for provider-reported resets beyond the bounded wait (default true).
    pub pause_until_reset: Option<bool>,
    /// Maximum single park duration (default 24h, clamped to 7d).
    pub max_pause_ms: Option<u64>,
    /// Maximum parks per quota episode (default 8).
    pub max_parks: Option<u64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProviderRetrySettings {
    pub timeout_ms: Option<u64>,
    pub max_retry_delay_ms: Option<u64>,
    pub wait_for_usage: Option<ProviderWaitSettings>,
}

/// Provider-failover settings (`retry.failover`): when another configured
/// provider serves the same model, a provider that exhausts its quick
/// retries hands the turn to the next one instead of failing it.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RetryFailoverSettings {
    pub enabled: Option<bool>,
    /// Retries per provider before switching (default 5).
    pub max_retries: Option<u64>,
    /// First backoff delay, doubling each retry (default 1000ms).
    pub base_delay_ms: Option<u64>,
    /// Backoff ceiling per retry (default 30000ms).
    pub max_delay_ms: Option<u64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RetrySettings {
    pub enabled: Option<bool>,
    pub max_retries: Option<u64>,
    pub base_delay_ms: Option<u64>,
    pub failover: Option<RetryFailoverSettings>,
    pub provider: Option<ProviderRetrySettings>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TerminalSettings {
    pub show_images: Option<bool>,
    pub clear_on_shrink: Option<bool>,
    pub show_terminal_progress: Option<bool>,
    pub fullscreen_mouse: Option<bool>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ImageSettings {
    pub auto_resize: Option<bool>,
    pub block_images: Option<bool>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ThinkingBudgetsSettings {
    pub minimal: Option<u64>,
    pub low: Option<u64>,
    pub medium: Option<u64>,
    pub high: Option<u64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AutonomousSettings {
    pub max_continuations: Option<AutonomousLimitSetting>,
    pub max_turns: Option<AutonomousLimitSetting>,
    pub max_tokens: Option<AutonomousLimitSetting>,
    pub timeout_ms: Option<AutonomousLimitSetting>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MarkdownSettings {
    pub code_block_indent: Option<String>,
    pub mermaid: Option<MermaidRenderingMode>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct SkillSourceConfig {
    pub path: String,
    /// Optional namespace prefix applied to skills loaded under `path`
    /// (e.g. `"hermes"` → `/skill:hermes/<name>`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub namespace: Option<String>,
    /// When `true`, skills from this source default to manual-only
    /// (`disable-model-invocation = true`: hidden from the system prompt,
    /// still callable via `/skill:<name>`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manual: Option<bool>,
    /// When `true`, preserve intermediate subdirectory segments under `path`
    /// in the skill name (e.g. `hermes/apple/apple-notes`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preserve_subdirs: Option<bool>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BundledSkillsSettings {
    pub websearch: Option<bool>,
}

/// `webSearchProvider`: the service the bundled websearch skill queries.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WebSearchProvider {
    #[default]
    Serper,
    /// You.com Eco Search.
    Eco,
}

impl WebSearchProvider {
    /// The provider's id: its settings value, its auth-store slot, and the
    /// kernel's `PRIME_AGENT_WEBSEARCH_PROVIDER` value.
    #[must_use]
    pub fn id(self) -> &'static str {
        match self {
            WebSearchProvider::Serper => crate::auth::SERPER_CREDENTIAL_ID,
            WebSearchProvider::Eco => crate::auth::ECO_CREDENTIAL_ID,
        }
    }

    /// The environment variable whose nonblank value overrides the stored key.
    #[must_use]
    pub fn api_key_env(self) -> &'static str {
        match self {
            WebSearchProvider::Serper => "SERPER_API_KEY",
            WebSearchProvider::Eco => "YOU_API_KEY",
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WarningSettings {
    pub anthropic_extra_usage: Option<bool>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AgentTracesSettings {
    pub enabled: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wire_trace: Option<bool>,
}

/// `factory` (the agent factory's opt-in gate): `factory.enabled` is
/// unset/false by default, and the `/factory on` client command persists
/// it. Both the daemon's `factory_activity` lane advertisement and the
/// kernel's factory gate read the same shared settings key.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FactorySettings {
    pub enabled: Option<bool>,
}

/// Opt-in planner-executor orchestration (`rlm.orchestrate`) for root sessions.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct OrchestratorSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    /// Default executor model selector (`"provider/model-id"` or bare id).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub executor_model: Option<String>,
    /// Optional thinking level for the executor child.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub executor_thinking: Option<ThinkingLevelSetting>,
    /// Optional checkpoint cadence (steps/tool calls) passed to `rlm.orchestrate.delegate`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub review_every: Option<u32>,
}

/// Wake-row routing mode for `agentInbox`:
/// - `auto` (default): buffer notices in the held, coalescing inbox store,
///   showing 1–2 items inline in the wake row (and marking them read) when
///   concurrency and arrival rate are low, and keeping wake rows summary-only
///   (`rlm.inbox.read()`) under large swarms (`>= swarmAgentThreshold`) or
///   rapid bursts (`>= burstThreshold` within `burstWindowMs`).
/// - `pull`: always keep wake rows summary-only so every notice waits for
///   `rlm.inbox.read()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AgentInboxMode {
    #[default]
    Auto,
    Pull,
}

/// `agentInbox` (the machine-notification inbox): enabled by default in
/// frequency-based `auto` mode. `enabled: false` is the kill switch that
/// restores direct notice-row steering. `reminderIntervalMs` (default
/// 10 minutes, `0` disables) repeats the waiting count while the inbox stays
/// unread. `idleDebounceMs` (default 5 s) is the window an idle agent's wake
/// waits to cover every notice that arrives in it. `successHoldMs` (default
/// 30 s) is how long a wake caused only by successful bash completions is held
/// before it delivers.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AgentInboxSettings {
    pub enabled: Option<bool>,
    pub reminder_interval_ms: Option<u64>,
    pub idle_debounce_ms: Option<u64>,
    pub success_hold_ms: Option<u64>,
    pub mode: Option<AgentInboxMode>,
    pub swarm_agent_threshold: Option<usize>,
    pub burst_threshold: Option<usize>,
    pub burst_window_ms: Option<u64>,
}

/// `goals` (thread-goal continuation safety bounds): `maxContinuations` caps
/// how many `[goal: continuation]` turns fire before the goal auto-pauses
/// (default 50; `0` disables the cap).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GoalSettings {
    pub max_continuations: Option<u32>,
}

/// The default maximum `[goal: continuation]` turns per active window before
/// auto-pausing to prevent unattended loops.
pub const DEFAULT_MAX_GOAL_CONTINUATIONS: u32 = 50;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TelemetrySettings {
    pub enabled: Option<bool>,
    pub notice_shown: Option<bool>,
    /// Local JSONL mirror at `<agentDir>/telemetry.jsonl` (default on:
    /// user-observable transparency).
    pub local_mirror: Option<bool>,
}

/// The default time limit for user `python_repl` cells: 60 seconds.
pub const DEFAULT_PYTHON_CELL_TIMEOUT_MS: u64 = 60_000;

/// The default inbox reminder repeat interval: 10 minutes.
pub const DEFAULT_AGENT_INBOX_REMINDER_INTERVAL_MS: u64 = 600_000;

/// The default idle wake debounce window: 5 seconds.
pub const DEFAULT_AGENT_INBOX_IDLE_DEBOUNCE_MS: u64 = 5_000;

/// The default hold of a success-only idle wake: 30 seconds.
pub const DEFAULT_AGENT_INBOX_SUCCESS_HOLD_MS: u64 = 30_000;

/// Active-agent count at or above which `agentInbox` auto mode switches
/// from inline delivery to pull-mode coalesced inbox.
pub const DEFAULT_AGENT_INBOX_SWARM_AGENT_THRESHOLD: usize = 16;

/// Notice arrival count within `DEFAULT_AGENT_INBOX_BURST_WINDOW_MS` at or
/// above which `agentInbox` auto mode switches to pull-mode coalesced inbox.
pub const DEFAULT_AGENT_INBOX_BURST_THRESHOLD: usize = 4;

/// Sliding window (ms) for burst detection in `agentInbox` auto mode.
pub const DEFAULT_AGENT_INBOX_BURST_WINDOW_MS: u64 = 5_000;

/// The settings document: every known field optional; unknown keys preserved.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Settings {
    pub onboarding_shown: Option<bool>,
    pub onboarding_completed: Option<bool>,
    pub default_provider: Option<String>,
    pub default_model: Option<String>,
    pub subagent_default_model: Option<String>,
    pub update_channel: Option<UpdateChannel>,
    pub recent_models: Option<Vec<String>>,
    pub auxiliary_model: Option<String>,
    pub default_thinking_level: Option<ThinkingLevelSetting>,
    /// Default delegation effort (`subagentEffort`): the prompt layer a
    /// session gets when neither the CLI flag nor a spawn override set one.
    /// `None` keeps sessions without the knob entirely.
    pub default_subagent_effort: Option<pa_types::ai::SubagentEffort>,
    pub default_service_tier: Option<String>,
    pub rlm_max_depth: Option<u64>,
    /// `number | "off" | "none"`; raw JSON because the TS getter validates at access time.
    pub idle_eviction_minutes: Option<serde_json::Value>,
    pub transport: Option<TransportSetting>,
    pub steering_mode: Option<QueueModeSetting>,
    pub follow_up_mode: Option<QueueModeSetting>,
    pub theme: Option<String>,
    pub compaction: Option<CompactionSettings>,
    pub goals: Option<GoalSettings>,
    pub auto_refine: Option<AutoRefineSettings>,
    /// Master switch for harness creation and context loading; unset preserves enabled behavior.
    pub harness_refinements: Option<bool>,
    /// Rust-only `longCacheRetention`: request long prompt-cache retention; unset is off.
    pub long_cache_retention: Option<bool>,
    /// Rust-only `promptCacheKeepalive`: an idle session's one 1h-retention cache ping; unset is on.
    pub prompt_cache_keepalive: Option<bool>,
    pub agent_traces: Option<AgentTracesSettings>,
    pub factory: Option<FactorySettings>,
    pub orchestrator: Option<OrchestratorSettings>,
    pub agent_inbox: Option<AgentInboxSettings>,
    pub telemetry: Option<TelemetrySettings>,
    pub branch_summary: Option<BranchSummarySettings>,
    pub retry: Option<RetrySettings>,
    pub provider_backup_model: Option<String>,
    /// Model ("provider/model-id" or a bare model id) that serves turns attaching images when the
    /// session model does not accept image input. Default: none - image turns on a text-only model
    /// fail with a configuration hint instead of silently dropping the images.
    pub image_model: Option<String>,
    /// The Decision API's model reference ("provider/model-id" or a bare
    /// id), resolved through the model registry exactly like `imageModel`.
    /// Unset (or unresolvable): the Decision API stays off.
    pub decision_model: Option<String>,
    /// Opt-in runtime interventions powered by `decisionModel` (all disabled by default).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interventions: Option<InterventionsSettings>,
    /// Default wait budget for user `python_repl` cells, in milliseconds
    /// (default [`DEFAULT_PYTHON_CELL_TIMEOUT_MS`]; `0` disables). A cell
    /// outliving it auto-backgrounds: the call returns early, the cell
    /// keeps running, and its completion lands in the inbox (a full
    /// session row when it carries rich output). The model can pass a
    /// per-call `timeout` instead. Daemonless sessions never arm it.
    pub python_cell_timeout_ms: Option<u64>,
    /// Explicit override for `await bash(cmd)` inline wait window in
    /// milliseconds. When unset, the runtime scales dynamically from 30s
    /// (quiet) down to 1-10s under concurrent background jobs or subagents.
    pub bash_await_timeout_ms: Option<u64>,
    pub autonomous: Option<AutonomousSettings>,
    /// Custom shell that runs every kernel `bash()` and user-bash command as
    /// `<shell> -c <command>`: an absolute path to an existing executable,
    /// validated once at session start (a bad value fails session creation
    /// naming this setting). Only global settings can select this executable.
    pub shell_path: Option<String>,
    pub quiet_startup: Option<bool>,
    pub shell_command_prefix: Option<String>,
    pub npm_command: Option<Vec<String>>,
    /// Execution reads this from global settings only; project overrides are ignored.
    pub mcp_servers: Option<serde_json::Map<String, serde_json::Value>>,
    /// Extra local MCP service-catalog files (~-relative allowed), merged after the
    /// compiled built-ins; first source wins per id, and no bundled id can be shadowed.
    /// Read from global settings only, like executable MCP server configuration.
    pub mcp_catalog_sources: Option<Vec<String>>,
    pub packages: Option<Vec<serde_json::Value>>,
    pub skills: Option<Vec<String>>,
    pub skill_sources: Option<Vec<SkillSourceConfig>>,
    /// Skill names or wildcard patterns (`*`, `?`) forced to manual-only
    /// (hidden from the system prompt, callable via `/skill:<name>`).
    pub manual_skills: Option<Vec<String>>,
    /// Skill names or wildcard patterns (`*`, `?`) forced to auto (shown in
    /// the system prompt), taking precedence over `manual: true` and `manualSkills`.
    pub auto_skills: Option<Vec<String>>,
    pub prompts: Option<Vec<String>>,
    pub themes: Option<Vec<String>>,
    pub enable_skill_commands: Option<bool>,
    pub bundled_skills: Option<BundledSkillsSettings>,
    /// Read from global settings only, like the stored keys it selects between.
    pub web_search_provider: Option<WebSearchProvider>,
    pub enable_builtin_skills: Option<bool>,
    pub terminal: Option<TerminalSettings>,
    pub images: Option<ImageSettings>,
    /// Rust-only daemon-level model allowlist: a model outside fails loudly instead
    /// of resolving, with no fallback. `None` is unrestricted.
    pub allowed_models: Option<Vec<String>>,
    pub tree_filter_mode: Option<String>,
    /// `chatDetail`: the conversation-detail level Ctrl+O cycles and persists
    /// ("overview"/"details"/"all"); `None` reads as the `overview` startup level.
    pub chat_detail: Option<String>,
    /// `agentsViewDetail`: the agents-view row mode Ctrl+O cycles and persists
    /// ("concise"/"details"/"all"); `None` reads as `concise`.
    pub agents_view_detail: Option<String>,
    pub thinking_budgets: Option<ThinkingBudgetsSettings>,
    pub editor_padding_x: Option<u64>,
    pub autocomplete_max_visible: Option<u64>,
    pub show_hardware_cursor: Option<bool>,
    /// Typing `:name` in the prompt editor suggests matching emoji (unset means on).
    pub emoji_shortcodes: Option<bool>,
    pub markdown: Option<MarkdownSettings>,
    pub warnings: Option<WarningSettings>,
    /// Session storage can restore executable kernel state, so only global
    /// settings (or an explicit CLI/environment override) may select it.
    pub session_dir: Option<String>,
    /// Global-only optional directory-scoped session history policy (`"all"`,
    /// `"dir"`, `"subpath"`, `"repo"`, or `{ default, overrides, groups }`).
    /// Project settings cannot override this so repositories cannot silently
    /// hide the user's session history.
    pub session_scope: Option<crate::session::scope::SessionScopeSetting>,
    /// Log per-request provider timing phases to the diagnostic log
    /// (unset means OFF, exactly the TS default).
    pub request_timing: Option<bool>,
    /// Append a compact 1-line model-visible `[turn-meter]` summary of turns,
    /// context usage, cumulative tokens/cost, and elapsed minutes to LLM turns
    /// after the first completed turn (unset means ON).
    pub turn_meter: Option<bool>,
    /// Rust-only `contextSearchPolicy`; unset is [`ContextSearchPolicy::Default`].
    pub context_search_policy: Option<ContextSearchPolicy>,
    /// Rust-only `observationPackRepackIntervals`: `provider/model-id` to the
    /// minimum provider requests between Observation Pack placeholder
    /// switches. Unlisted models switch on every request.
    pub observation_pack_repack_intervals: Option<std::collections::BTreeMap<String, usize>>,
    /// Global-only deterministic lifecycle hooks (`pre_bash`, `post_bash`,
    /// `post_turn`, `on_session_start`). Stripped from project settings on load.
    pub hooks: Option<HooksSettings>,
    /// Opt-in environment filtering/scrubbing policy for child shells and the
    /// Python kernel. Unset preserves inherited environment variables. Global-only.
    #[serde(alias = "shell_environment_policy")]
    pub shell_environment_policy: Option<ShellEnvironmentPolicy>,
    /// Opt-in repository trust gate (`false` by default). When `true`, project
    /// `AGENTS.md`/`CLAUDE.md` files and repo-local skills/prompts only load if
    /// `cwd` is inside a path listed in `trustedProjects` / `repoTrust`. Global-only.
    #[serde(alias = "require_repo_trust")]
    pub require_repo_trust: Option<bool>,
    /// Global list of trusted repository roots (paths or ancestor directories,
    /// `~`-prefixed paths supported). Global-only.
    #[serde(alias = "trusted_projects")]
    pub trusted_projects: Option<Vec<String>>,
    /// Structured global repo-trust configuration (`requireTrust`,
    /// `trustedProjects`). Global-only.
    #[serde(alias = "repo_trust")]
    pub repo_trust: Option<RepoTrustSettings>,
    /// Unknown keys survive load/save round-trips (forward compatibility).
    #[serde(flatten, skip_serializing_if = "serde_json::Map::is_empty")]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// One hook command specification in `settings.hooks.<event>`.
/// Accepts either a plain command string or `{ "command": ..., "timeout_s": ... }`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum HookSpec {
    Command(String),
    Detailed {
        command: String,
        #[serde(default, alias = "timeoutS", skip_serializing_if = "Option::is_none")]
        timeout_s: Option<f64>,
    },
}

fn deserialize_hook_specs<'de, D>(deserializer: D) -> Result<Vec<HookSpec>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = serde_json::Value::deserialize(deserializer)?;
    let items = match value {
        serde_json::Value::Array(items) => items,
        serde_json::Value::String(_) | serde_json::Value::Object(_) => vec![value],
        serde_json::Value::Null | serde_json::Value::Bool(_) | serde_json::Value::Number(_) => {
            return Ok(Vec::new())
        }
    };
    let mut specs = Vec::new();
    for item in items {
        if let Ok(spec) = serde_json::from_value::<HookSpec>(item) {
            specs.push(spec);
        }
    }
    Ok(specs)
}

/// User-configured deterministic lifecycle hooks (`settings.hooks`).
///
/// Loaded only from global user settings (`~/.prime/agent/settings.json`);
/// project settings overrides are stripped on load.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct HooksSettings {
    #[serde(
        default,
        alias = "onSessionStart",
        deserialize_with = "deserialize_hook_specs",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub on_session_start: Vec<HookSpec>,
    #[serde(
        default,
        alias = "preBash",
        deserialize_with = "deserialize_hook_specs",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub pre_bash: Vec<HookSpec>,
    #[serde(
        default,
        alias = "postBash",
        deserialize_with = "deserialize_hook_specs",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub post_bash: Vec<HookSpec>,
    #[serde(
        default,
        alias = "postTurn",
        deserialize_with = "deserialize_hook_specs",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub post_turn: Vec<HookSpec>,
}

/// Which ambient environment variables to inherit before applying exclusions
/// and overrides in [`ShellEnvironmentPolicy`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ShellEnvironmentInherit {
    /// Inherit all ambient environment variables (subject to excludes).
    #[default]
    All,
    /// Inherit only core POSIX/Windows runtime variables (`PATH`, `HOME`, `TERM`, etc.).
    Core,
    /// Inherit no ambient environment variables.
    None,
}

/// Opt-in environment filtering and secret-scrubbing policy for child shells
/// and the Python kernel (`settings.shell_environment_policy` /
/// `settings.shellEnvironmentPolicy`).
///
/// Loaded only from global user settings; project overrides are stripped on load.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ShellEnvironmentPolicy {
    pub inherit: ShellEnvironmentInherit,
    /// When `false` (default), scrubs `*KEY*`, `*SECRET*`, and `*TOKEN*`
    /// case-insensitively before applying `exclude`, `include_only`, and `set`.
    #[serde(default, alias = "ignoreDefaultExcludes")]
    pub ignore_default_excludes: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub exclude: Vec<String>,
    #[serde(default, alias = "includeOnly", skip_serializing_if = "Vec::is_empty")]
    pub include_only: Vec<String>,
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub set: std::collections::BTreeMap<String, String>,
}

/// Whether repository-local instructions (`AGENTS.md`, `CLAUDE.md`) and
/// project-scoped skills/prompts are trusted to load for the current workspace.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RepoTrust {
    Trusted,
    Untrusted,
}

/// Global-only repository trust settings (`settings.repoTrust` /
/// `settings.repo_trust`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct RepoTrustSettings {
    #[serde(
        default,
        alias = "requireTrust",
        alias = "requireRepoTrust",
        alias = "require_repo_trust",
        skip_serializing_if = "Option::is_none"
    )]
    pub require_trust: Option<bool>,
    #[serde(
        default,
        alias = "trustedProjects",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub trusted_projects: Vec<String>,
}

/// What a decision-powered intervention does when the decision model call fails,
/// times out, or returns an unparseable reply.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum InterventionErrorPolicy {
    /// Fail closed: deny or block the action on error.
    #[default]
    Deny,
    /// Fail open: allow the action to proceed on error.
    Proceed,
}

/// Configuration for the `before_tool_call` risk-gating intervention.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ToolRiskGateSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    /// Minimum confidence required to trust an allow decision.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_confidence: Option<f64>,
    /// Behavior when the decision model call fails or times out.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub on_error: Option<InterventionErrorPolicy>,
    /// Whether headless surfaces block (`true`) or proceed (`false`) when a decision requests confirmation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub headless_block_on_confirm: Option<bool>,
    /// Whether medium-risk or uncertain tool calls ask the confirmation host (`true`, default)
    /// or block immediately (`false`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confirm_on_medium_risk: Option<bool>,
    /// Whether `ApproveSession` caches the approved tool name for subsequent calls in the same session.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enable_session_trust: Option<bool>,
    /// Tool names that bypass the risk gate immediately without a decision call.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allowed_tools: Vec<String>,
    /// Optional custom risk-assessment policy rubric passed to the decision model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy: Option<String>,
    /// Per-call timeout override in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_ms: Option<u64>,
}

/// Configuration for the `after_tool_call` prompt-injection guard intervention.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct InjectionGuardSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    /// Minimum confidence required to act on a positive injection detection.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_confidence: Option<f64>,
    /// Action mode when injection is detected: `"annotate"`, `"redact"`, `"quarantine"`, or `"block"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
    /// When `true`, replace detected tool output with a quarantine notice instead of prepending a warning.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quarantine_on_detect: Option<bool>,
    /// Behavior when the decision model call fails or times out.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub on_error: Option<InterventionErrorPolicy>,
    /// Per-call timeout override in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_ms: Option<u64>,
}

/// Configuration for the `after_model_call` steering-critic intervention.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct SteeringCriticSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    /// Minimum confidence required to trigger a steering injection.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_confidence: Option<f64>,
    /// Maximum number of critic steering interventions per run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_interventions_per_run: Option<u32>,
    /// Whether to evaluate turns that emitted tool calls.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub check_tool_call_turns: Option<bool>,
    /// Whether to evaluate final assistant text turns.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub check_final_turns: Option<bool>,
    /// Optional custom critic rubric passed to the decision model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,
    /// Behavior when the decision model call fails or times out.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub on_error: Option<InterventionErrorPolicy>,
    /// Per-call timeout override in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_ms: Option<u64>,
}

/// One candidate model target for the `before_invocation` sticky model router.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ModelRouteCandidate {
    pub model: String,
    #[serde(default)]
    pub description: String,
}

/// Configuration for the `before_invocation` sticky model router intervention.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ModelRouterSettings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    /// Candidate models the decision model chooses among.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub candidates: Vec<ModelRouteCandidate>,
    /// Minimum confidence required to override the session's current model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_confidence: Option<f64>,
    /// When `true`, lock the chosen model for the remainder of the session.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sticky: Option<bool>,
    /// Per-call timeout override in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_ms: Option<u64>,
}

/// Opt-in runtime interventions powered by the configured `decisionModel`.
/// All interventions default to disabled so behavior is unchanged unless configured.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct InterventionsSettings {
    /// Master switch; all interventions stay disabled unless explicitly enabled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    /// Optional model selector override used exclusively for interventions
    /// (takes precedence over `--decision-model` and `decisionModel`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_risk_gate: Option<ToolRiskGateSettings>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub injection_guard: Option<InjectionGuardSettings>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steering_critic: Option<SteeringCriticSettings>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_router: Option<ModelRouterSettings>,
}
