//! Prompt-cache keepalive:
//! - Once a session's turn ends and it goes idle with no running subagents,
//!   one ping re-sends the last request with long cache retention, so the
//!   prompt cache an Anthropic-style provider holds for 5 minutes stays for an
//!   hour.
//! - While a tool call runs after a `ToolUse` reply, OR while an idle session
//!   is waiting on running subagents after a `Stop` reply, periodic pings every
//!   240s refresh the 5-minute cache at the read rate while cumulative ping
//!   spend stays below the write-minus-read break-even ceiling, aborting
//!   immediately when tools finish, subagents complete, or the next turn starts.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use pa_agent::abort::{AbortController, AbortSignal};
use pa_agent::stream::{
    AssistantMessageEvent, LlmContext, ModelStream, StreamFn, StreamRequestOptions,
};
use pa_agent::types::{AssistantMessage, CacheRetention, Model, StopReason, Usage};
use tokio::time::Instant;

use super::model_usage::ModelUsage;

/// Idle time after an end-of-turn reply before the long-retention ping, inside the 5-minute window.
const PING_DELAY: Duration = Duration::from_secs(270);
/// Cadence between in-flight tool-call keepalive refreshes, inside Anthropic's 5-minute TTL.
const TOOL_PING_INTERVAL: Duration = Duration::from_secs(240);
/// Provider 5-minute prompt-cache TTL: once elapsed, refreshing would pay a new cache write.
const CACHE_TTL: Duration = Duration::from_secs(300);
/// Hard cap on keepalive refreshes during a single tool-use episode.
const MAX_TOOL_PINGS: usize = 200;
/// Prompts smaller than this save too little to be worth a ping.
const MIN_CACHED_TOKENS: u64 = 20_000;
/// The ping must cost at most this fraction of the input price per token, so a
/// read is cheap next to the write it saves.
const MAX_READ_TO_INPUT_PRICE: f64 = 0.1;

/// The `model_usage` row source a ping bills under.
pub const PING_USAGE_SOURCE: &str = "cache_keepalive";

/// Where a ping's bill goes; the engine records it as a `model_usage` row.
pub type RecordPing = Arc<dyn Fn(ModelUsage) + Send + Sync>;

/// Read live per ping, so a settings change applies to a running session.
pub type KeepaliveEnabled = Arc<dyn Fn() -> bool + Send + Sync>;

/// Checked before each idle keepalive ping so a parent session waiting on
/// running subagents keeps refreshing its 5-minute cache until they finish.
pub type HasWaitingSubagents = Arc<dyn Fn() -> pa_agent::BoxFut<'static, bool> + Send + Sync>;

#[derive(Clone)]
struct LastRequest {
    model: Model,
    context: LlmContext,
    options: StreamRequestOptions,
}

struct ActiveKeepalive {
    abort: AbortController,
    handle: tokio::task::JoinHandle<()>,
}

impl ActiveKeepalive {
    fn abort_now(self) {
        self.abort.abort();
        self.handle.abort();
    }
}

struct ToolKeepaliveTarget {
    generation: u64,
    last: LastRequest,
    cache_t0: Instant,
    spent_usd: f64,
    ping_cost_usd: f64,
    break_even_ceiling_usd: f64,
    pings_sent: usize,
}

/// One session's ping schedule: every request cancels any pending idle/subagent
/// keepalive and any active tool keepalive; a qualifying end-of-turn reply
/// refreshes periodically while subagents run (or schedules one idle promotion
/// ping when none are running), and a qualifying `ToolUse` reply arms periodic
/// refreshes while tools are actively executing.
struct Schedule {
    generation: u64,
    idle_task: Option<ActiveKeepalive>,
    active_tools: usize,
    tool_target: Option<ToolKeepaliveTarget>,
    tool_task: Option<ActiveKeepalive>,
}

impl Drop for Schedule {
    fn drop(&mut self) {
        if let Some(task) = self.idle_task.take() {
            task.abort_now();
        }
        if let Some(task) = self.tool_task.take() {
            task.abort_now();
        }
    }
}

struct KeepaliveShared {
    enabled: KeepaliveEnabled,
    waiting_subagents: HasWaitingSubagents,
    record: RecordPing,
    inner: StreamFn,
    schedule: Mutex<Schedule>,
}

/// Session-scoped controller that arms in-flight prompt-cache refreshes while
/// tool calls execute and aborts them as soon as tools complete or cancel.
#[derive(Clone)]
pub struct ToolKeepaliveController {
    shared: Arc<KeepaliveShared>,
}

impl ToolKeepaliveController {
    /// Mark one tool execution as active. The returned guard disarms keepalive
    /// when dropped (when the last active tool finishes or cancels).
    #[must_use]
    pub fn arm_tool(&self) -> ToolKeepaliveGuard {
        let mut guard = self
            .shared
            .schedule
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.active_tools += 1;
        maybe_start_tool_task(&self.shared, &mut guard);
        drop(guard);
        ToolKeepaliveGuard {
            shared: Arc::clone(&self.shared),
        }
    }
}

/// RAII guard for one active tool execution; dropping it immediately aborts
/// any in-flight tool-keepalive task and HTTP stream once no tools remain.
pub struct ToolKeepaliveGuard {
    shared: Arc<KeepaliveShared>,
}

impl Drop for ToolKeepaliveGuard {
    fn drop(&mut self) {
        let mut guard = self
            .shared
            .schedule
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.active_tools = guard.active_tools.saturating_sub(1);
        if guard.active_tools == 0 {
            if let Some(task) = guard.tool_task.take() {
                task.abort_now();
            }
        }
    }
}

fn maybe_start_tool_task(shared: &Arc<KeepaliveShared>, guard: &mut Schedule) {
    if guard.active_tools == 0 || guard.tool_task.is_some() {
        return;
    }
    let Some(target) = guard.tool_target.as_ref() else {
        return;
    };
    if target.generation != guard.generation {
        return;
    }
    let generation = target.generation;
    let abort = AbortController::new();
    let signal = abort.signal();
    let shared = Arc::clone(shared);
    let handle = tokio::spawn(async move {
        run_tool_keepalive(shared, generation, signal).await;
    });
    guard.tool_task = Some(ActiveKeepalive { abort, handle });
}

/// Whether a model's cache pricing makes a ping pay: it bills cache writes,
/// and a cache read costs at most [`MAX_READ_TO_INPUT_PRICE`] of input.
fn worth_pinging(model: &Model) -> bool {
    let cost = &model.cost;
    cost.cache_write > 0.0
        && cost.input > 0.0
        && cost.cache_read <= cost.input * MAX_READ_TO_INPUT_PRICE
}

/// Compute per-ping read cost and write-minus-read break-even ceiling (USD).
/// Returns `None` unless `0 < cache_read < cache_write` and at least one ping
/// stays strictly below the write cost it saves.
fn tool_keepalive_economics(model: &Model, cache_tokens: u64) -> Option<(f64, f64)> {
    let read = model.cost.cache_read;
    let write = model.cost.cache_write;
    if !(read > 0.0 && read < write) || cache_tokens == 0 {
        return None;
    }
    let tokens = cache_tokens as f64;
    let ping_cost_usd = tokens * read / 1_000_000.0;
    let break_even_ceiling_usd = tokens * (write - read) / 1_000_000.0;
    (ping_cost_usd < break_even_ceiling_usd).then_some((ping_cost_usd, break_even_ceiling_usd))
}

fn cached_tokens(usage: &Usage) -> u64 {
    usage.cache_read + usage.cache_write
}

/// Wrap `inner` so:
/// - each end-of-turn reply on a model worth pinging schedules one
///   long-retention ping of the same request after [`PING_DELAY`], and
/// - each `ToolUse` reply records a target refreshed every [`TOOL_PING_INTERVAL`]
///   while tools are armed through the returned [`ToolKeepaliveController`].
///
/// Pings run on `inner` directly, so they never reach the agent loop or session
/// history; their usage goes to `record`.
pub(crate) fn wrap_stream_fn(
    enabled: KeepaliveEnabled,
    waiting_subagents: HasWaitingSubagents,
    record: RecordPing,
    inner: StreamFn,
) -> (StreamFn, ToolKeepaliveController) {
    let shared = Arc::new(KeepaliveShared {
        enabled,
        waiting_subagents,
        record,
        inner,
        schedule: Mutex::new(Schedule {
            generation: 0,
            idle_task: None,
            active_tools: 0,
            tool_target: None,
            tool_task: None,
        }),
    });
    let controller = ToolKeepaliveController {
        shared: Arc::clone(&shared),
    };
    let wrapped: StreamFn = Arc::new(move |model, context, options| {
        let generation = {
            let mut schedule = shared
                .schedule
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(task) = schedule.idle_task.take() {
                task.abort_now();
            }
            if let Some(task) = schedule.tool_task.take() {
                task.abort_now();
            }
            schedule.tool_target = None;
            schedule.generation += 1;
            schedule.generation
        };
        let started = Instant::now();
        let last = (worth_pinging(&model)
            && !matches!(
                options.cache_retention,
                Some(CacheRetention::Long | CacheRetention::None)
            ))
        .then(|| LastRequest {
            model: model.clone(),
            context: context.clone(),
            options: options.clone(),
        });
        let stream = (shared.inner)(model, context, options);
        let shared = Arc::clone(&shared);
        Box::pin(async move {
            let stream = stream.await?;
            let Some(last) = last else {
                return Ok(stream);
            };
            let on_reply: OnReply = Box::new(move |reply| {
                let cache_tokens = cached_tokens(&reply.usage);
                if cache_tokens < MIN_CACHED_TOKENS {
                    return;
                }
                let mut guard = shared
                    .schedule
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if guard.generation != generation {
                    return;
                }
                match reply.stop_reason {
                    StopReason::Stop => {
                        let abort = AbortController::new();
                        let signal = abort.signal();
                        let shared_for_idle = Arc::clone(&shared);
                        let handle = tokio::spawn(async move {
                            run_idle_or_subagent_keepalive(
                                shared_for_idle,
                                generation,
                                last,
                                cache_tokens,
                                started,
                                signal,
                            )
                            .await;
                        });
                        guard.idle_task = Some(ActiveKeepalive { abort, handle });
                    }
                    StopReason::ToolUse => {
                        let Some((ping_cost_usd, break_even_ceiling_usd)) =
                            tool_keepalive_economics(&last.model, cache_tokens)
                        else {
                            return;
                        };
                        guard.tool_target = Some(ToolKeepaliveTarget {
                            generation,
                            last,
                            cache_t0: started,
                            spent_usd: 0.0,
                            ping_cost_usd,
                            break_even_ceiling_usd,
                            pings_sent: 0,
                        });
                        maybe_start_tool_task(&shared, &mut guard);
                    }
                    StopReason::Length | StopReason::Error | StopReason::Aborted => {}
                }
            });
            Ok(Box::new(ObservedStream {
                inner: stream,
                on_reply: Some(on_reply),
            }) as Box<dyn ModelStream>)
        })
    });
    (wrapped, controller)
}

enum ToolPingOutcome {
    Refreshed { billed_usd: f64 },
    Failed,
    Aborted,
}

async fn run_tool_keepalive(
    shared: Arc<KeepaliveShared>,
    generation: u64,
    abort_signal: AbortSignal,
) {
    loop {
        let sleep_until = {
            let guard = shared
                .schedule
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if guard.generation != generation || guard.active_tools == 0 {
                return;
            }
            let Some(target) = guard.tool_target.as_ref() else {
                return;
            };
            if target.pings_sent >= MAX_TOOL_PINGS
                || target.spent_usd + target.ping_cost_usd >= target.break_even_ceiling_usd
                || Instant::now().saturating_duration_since(target.cache_t0) >= CACHE_TTL
            {
                return;
            }
            target.cache_t0 + TOOL_PING_INTERVAL
        };

        tokio::select! {
            biased;
            () = abort_signal.aborted() => return,
            () = tokio::time::sleep_until(sleep_until) => {}
        }

        if abort_signal.is_aborted() {
            return;
        }

        let request = {
            let mut guard = shared
                .schedule
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if guard.generation != generation || guard.active_tools == 0 {
                return;
            }
            let Some(target) = guard.tool_target.as_mut() else {
                return;
            };
            let now = Instant::now();
            if target.pings_sent >= MAX_TOOL_PINGS
                || target.spent_usd + target.ping_cost_usd >= target.break_even_ceiling_usd
                || now.saturating_duration_since(target.cache_t0) >= CACHE_TTL
                || !(shared.enabled)()
            {
                return;
            }
            target.cache_t0 = now;
            target.last.clone()
        };

        let outcome = tool_ping(&shared.inner, request, abort_signal.clone(), &shared.record).await;

        let mut guard = shared
            .schedule
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.generation != generation || abort_signal.is_aborted() {
            return;
        }
        match outcome {
            ToolPingOutcome::Refreshed { billed_usd } => {
                if let Some(target) = guard.tool_target.as_mut() {
                    target.pings_sent += 1;
                    let delta = if billed_usd > 0.0 {
                        billed_usd
                    } else {
                        target.ping_cost_usd
                    };
                    target.spent_usd += delta;
                }
            }
            ToolPingOutcome::Failed => {
                guard.tool_target = None;
                return;
            }
            ToolPingOutcome::Aborted => {
                return;
            }
        }
    }
}

/// Idle / subagent-wait keepalive loop after a `Stop` reply:
/// - While running subagents exist, refreshes the 5-minute cache every
///   [`TOOL_PING_INTERVAL`] at the read rate under the write-minus-read
///   break-even ceiling.
/// - When no subagents are running on the first check, waits the remaining
///   delay to [`PING_DELAY`] and sends one long-retention promotion ping.
/// - When subagents finish after one or more refreshes, stops cleanly.
async fn run_idle_or_subagent_keepalive(
    shared: Arc<KeepaliveShared>,
    generation: u64,
    last: LastRequest,
    cache_tokens: u64,
    started: Instant,
    abort_signal: AbortSignal,
) {
    let economics = tool_keepalive_economics(&last.model, cache_tokens);
    let mut cache_t0 = started;
    let mut spent_usd = 0.0;
    let mut pings_sent = 0usize;

    loop {
        let sleep_until = cache_t0 + TOOL_PING_INTERVAL;
        tokio::select! {
            biased;
            () = abort_signal.aborted() => return,
            () = tokio::time::sleep_until(sleep_until) => {}
        }

        if abort_signal.is_aborted() || !generation_is_current(&shared, generation) {
            return;
        }

        let waiting = tokio::select! {
            biased;
            () = abort_signal.aborted() => return,
            waiting = (shared.waiting_subagents)() => waiting,
        };

        if abort_signal.is_aborted() || !generation_is_current(&shared, generation) {
            return;
        }

        if waiting {
            if let Some((ping_cost_usd, break_even_ceiling_usd)) = economics {
                let now = Instant::now();
                if pings_sent >= MAX_TOOL_PINGS
                    || spent_usd + ping_cost_usd >= break_even_ceiling_usd
                    || now.saturating_duration_since(cache_t0) >= CACHE_TTL
                    || !(shared.enabled)()
                {
                    return;
                }
                cache_t0 = now;
                match tool_ping(
                    &shared.inner,
                    last.clone(),
                    abort_signal.clone(),
                    &shared.record,
                )
                .await
                {
                    ToolPingOutcome::Refreshed { billed_usd } => {
                        pings_sent += 1;
                        let delta = if billed_usd > 0.0 {
                            billed_usd
                        } else {
                            ping_cost_usd
                        };
                        spent_usd += delta;
                        continue;
                    }
                    ToolPingOutcome::Failed | ToolPingOutcome::Aborted => return,
                }
            }
            if pings_sent > 0 {
                return;
            }
        } else if pings_sent > 0 {
            return;
        }

        let idle_deadline = cache_t0 + PING_DELAY;
        tokio::select! {
            biased;
            () = abort_signal.aborted() => return,
            () = tokio::time::sleep_until(idle_deadline) => {}
        }
        if !abort_signal.is_aborted()
            && generation_is_current(&shared, generation)
            && (shared.enabled)()
        {
            idle_ping(&shared.inner, last, abort_signal, &shared.record).await;
        }
        return;
    }
}

fn generation_is_current(shared: &KeepaliveShared, generation: u64) -> bool {
    shared
        .schedule
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .generation
        == generation
}

/// The long-retention idle ping: the last request as sent, with a one-token
/// reply. The reasoning setting stays as sent: Anthropic drops the cached
/// messages when thinking changes. The reply is dropped; only the bill is kept.
async fn idle_ping(
    inner: &StreamFn,
    last: LastRequest,
    abort_signal: AbortSignal,
    record: &RecordPing,
) {
    let LastRequest {
        model,
        context,
        mut options,
    } = last;
    options.cache_retention = Some(CacheRetention::Long);
    options.max_tokens = Some(1);
    options.signal = abort_signal.clone();
    let request_fut = async {
        let mut stream = inner(model.clone(), context, options).await?;
        stream.result().await
    };
    let reply = tokio::select! {
        biased;
        () = abort_signal.aborted() => return,
        reply = request_fut => reply,
    };
    if !abort_signal.is_aborted() {
        record_ping_reply(&model, reply, record);
    }
}

/// In-flight tool-call keepalive refresh: preserves the request's 5-minute
/// retention (paying only a cache read, not a 1-hour write), requests a
/// minimal 1-token reply, and wires `abort_signal` so tool completion or
/// cancellation terminates the in-flight request immediately.
async fn tool_ping(
    inner: &StreamFn,
    last: LastRequest,
    abort_signal: AbortSignal,
    record: &RecordPing,
) -> ToolPingOutcome {
    let LastRequest {
        model,
        context,
        mut options,
    } = last;
    options.max_tokens = Some(1);
    options.signal = abort_signal.clone();
    let request_fut = async {
        let mut stream = inner(model.clone(), context, options).await?;
        stream.result().await
    };
    let reply = tokio::select! {
        biased;
        () = abort_signal.aborted() => return ToolPingOutcome::Aborted,
        reply = request_fut => reply,
    };
    if abort_signal.is_aborted() {
        return ToolPingOutcome::Aborted;
    }
    match record_ping_reply(&model, reply, record) {
        Some(billed_usd) => ToolPingOutcome::Refreshed { billed_usd },
        None => ToolPingOutcome::Failed,
    }
}

fn record_ping_reply(
    model: &Model,
    reply: anyhow::Result<AssistantMessage>,
    record: &RecordPing,
) -> Option<f64> {
    match reply {
        Ok(reply) => {
            tracing::debug!(
                cache_read = reply.usage.cache_read,
                cache_write = reply.usage.cache_write,
                "prompt cache keepalive ping"
            );
            let billed_usd = reply.usage.cost.total;
            if let Some(usage) = ModelUsage::new(
                PING_USAGE_SOURCE,
                &model.provider,
                &model.id,
                super::provider_adapter::json_round_trip(&reply.usage).unwrap_or_default(),
            ) {
                record(usage);
            }
            Some(billed_usd)
        }
        Err(error) => {
            tracing::warn!(%error, "prompt cache keepalive ping failed");
            None
        }
    }
}

type OnReply = Box<dyn FnOnce(&AssistantMessage) + Send>;

/// A provider stream whose final reply decides the next ping.
struct ObservedStream {
    inner: Box<dyn ModelStream>,
    on_reply: Option<OnReply>,
}

impl ModelStream for ObservedStream {
    fn next_event(&mut self) -> pa_agent::BoxFut<'_, Option<AssistantMessageEvent>> {
        self.inner.next_event()
    }

    fn result(&mut self) -> pa_agent::BoxFut<'_, anyhow::Result<AssistantMessage>> {
        Box::pin(async move {
            let reply = self.inner.result().await;
            if let (Ok(reply), Some(on_reply)) = (&reply, self.on_reply.take()) {
                on_reply(reply);
            }
            reply
        })
    }

    fn close(&mut self) {
        self.on_reply = None;
        self.inner.close();
    }

    fn live_steer(&self) -> Option<pa_agent::stream::LiveSteerFn> {
        self.inner.live_steer()
    }
}

#[cfg(test)]
#[path = "cache_keepalive_tests.rs"]
mod tests;
