use super::*;
use pa_agent::stream::event_stream;
use pa_agent::types::{AgentTool, AgentToolResult, UsageCost};

fn reply(stop_reason: StopReason, cached: u64) -> AssistantMessage {
    AssistantMessage {
        content: Vec::new(),
        api: "openai-completions".into(),
        provider: "litellm".into(),
        model: "claude".into(),
        response_model: None,
        response_id: None,
        diagnostics: None,
        usage: Usage {
            cache_read: cached,
            total_tokens: cached,
            ..Usage::zero()
        },
        stop_reason,
        stop_reason_raw: None,
        error_message: None,
        timestamp: 0,
    }
}

fn opus() -> Model {
    let mut model = Model::unknown();
    model.cost = UsageCost {
        input: 4.0,
        output: 20.0,
        cache_read: 0.2,
        cache_write: 5.0,
        total: 0.0,
    };
    model
}

/// Every request the provider sees, and the replies it answers with in order.
struct Provider {
    seen: Arc<Mutex<Vec<(LlmContext, StreamRequestOptions)>>>,
    stream_fn: StreamFn,
}

fn provider(replies: Vec<AssistantMessage>) -> Provider {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let replies = Arc::new(Mutex::new(replies.into_iter()));
    let recorded = Arc::clone(&seen);
    let stream_fn: StreamFn = Arc::new(move |_, context, options| {
        recorded.lock().unwrap().push((context, options));
        let reply = replies.lock().unwrap().next().expect("a scripted reply");
        Box::pin(async move {
            let (handle, stream) = event_stream();
            handle.end(Some(reply));
            Ok(Box::new(stream) as Box<dyn ModelStream>)
        })
    });
    Provider { seen, stream_fn }
}

fn no_waiting() -> HasWaitingSubagents {
    Arc::new(|| Box::pin(async { false }))
}

fn bills() -> (RecordPing, Arc<Mutex<Vec<ModelUsage>>>) {
    let billed = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&billed);
    (
        Arc::new(move |usage| sink.lock().unwrap().push(usage)),
        billed,
    )
}

async fn send(stream_fn: &StreamFn, model: Model, context: LlmContext) {
    let options = StreamRequestOptions {
        reasoning: pa_agent::types::ThinkingLevel::High,
        ..StreamRequestOptions::default()
    };
    let mut stream = stream_fn(model, context, options).await.unwrap();
    stream.result().await.unwrap();
}

/// Let spawned tasks run, then advance paused time past the ping delay.
async fn idle(duration: Duration) {
    tokio::task::yield_now().await;
    tokio::time::sleep(duration).await;
    tokio::task::yield_now().await;
}

fn context(text: &str) -> LlmContext {
    LlmContext {
        system_prompt: Some("system".into()),
        messages: vec![pa_agent::types::Message::User(
            pa_agent::types::UserMessage {
                content: pa_agent::types::UserContent::Text(text.into()),
                timestamp: 0,
            },
        )],
        tools: Vec::new(),
    }
}

#[tokio::test(start_paused = true)]
async fn an_idle_end_of_turn_reply_pings_once_with_long_retention() {
    let provider = provider(vec![
        reply(StopReason::ToolUse, 50_000),
        reply(StopReason::Stop, 50_000),
        reply(StopReason::Stop, 50_001),
    ]);
    let (record, billed) = bills();
    let (wrapped, _keepalive) = wrap_stream_fn(
        Arc::new(|| true),
        no_waiting(),
        record,
        Arc::clone(&provider.stream_fn),
    );

    send(&wrapped, opus(), context("tool turn")).await;
    idle(PING_DELAY * 2).await;
    assert_eq!(
        provider.seen.lock().unwrap().len(),
        1,
        "no ping after a tool call without an armed tool"
    );

    send(&wrapped, opus(), context("answer")).await;
    idle(PING_DELAY * 4).await;

    let seen = provider.seen.lock().unwrap();
    assert_eq!(seen.len(), 3, "exactly one ping");
    let (ping_context, ping_options) = &seen[2];
    assert_eq!(
        serde_json::to_value(ping_context).unwrap(),
        serde_json::to_value(context("answer")).unwrap()
    );
    assert_eq!(
        (
            ping_options.cache_retention,
            ping_options.max_tokens,
            ping_options.reasoning
        ),
        (
            Some(CacheRetention::Long),
            Some(1),
            pa_agent::types::ThinkingLevel::High
        )
    );
    assert_eq!(
        billed
            .lock()
            .unwrap()
            .iter()
            .map(|usage| usage.source.as_str())
            .collect::<Vec<_>>(),
        vec![PING_USAGE_SOURCE]
    );
}

#[tokio::test(start_paused = true)]
async fn no_ping_when_it_cannot_pay_or_the_user_returns() {
    let mut no_cache_price = opus();
    no_cache_price.cost.cache_write = 0.0;
    let cases: Vec<(&str, Model, bool, u64)> = vec![
        ("disabled", opus(), false, 50_000),
        ("small prompt", opus(), true, MIN_CACHED_TOKENS - 1),
        ("no cache-write price", no_cache_price, true, 50_000),
    ];
    for (case, model, enabled, cached) in cases {
        let provider = provider(vec![
            reply(StopReason::Stop, cached),
            reply(StopReason::Stop, cached),
        ]);
        let (record, _) = bills();
        let (wrapped, _keepalive) = wrap_stream_fn(
            Arc::new(move || enabled),
            no_waiting(),
            record,
            Arc::clone(&provider.stream_fn),
        );
        send(&wrapped, model, context("answer")).await;
        idle(PING_DELAY * 2).await;
        assert_eq!(provider.seen.lock().unwrap().len(), 1, "{case}");
    }

    let provider = provider(vec![
        reply(StopReason::Stop, 50_000),
        reply(StopReason::ToolUse, 50_000),
    ]);
    let (record, _) = bills();
    let (wrapped, _keepalive) = wrap_stream_fn(
        Arc::new(|| true),
        no_waiting(),
        record,
        Arc::clone(&provider.stream_fn),
    );
    send(&wrapped, opus(), context("answer")).await;
    idle(PING_DELAY / 2).await;
    send(&wrapped, opus(), context("user is back")).await;
    idle(PING_DELAY * 2).await;
    assert_eq!(
        provider.seen.lock().unwrap().len(),
        2,
        "a new request cancels the ping"
    );
}

#[tokio::test(start_paused = true)]
async fn long_running_tool_pings_every_240s_and_stops_when_tool_finishes() {
    let provider = provider(vec![
        reply(StopReason::ToolUse, 50_000),
        reply(StopReason::Stop, 50_000),
        reply(StopReason::Stop, 50_000),
        reply(StopReason::Stop, 50_000),
    ]);
    let (record, billed) = bills();
    let (wrapped, keepalive) = wrap_stream_fn(
        Arc::new(|| true),
        no_waiting(),
        record,
        Arc::clone(&provider.stream_fn),
    );

    send(&wrapped, opus(), context("long build")).await;
    let guard = keepalive.arm_tool();

    idle(TOOL_PING_INTERVAL * 2 + Duration::from_secs(10)).await;
    assert_eq!(provider.seen.lock().unwrap().len(), 3, "two 240s pings");

    // Disarm when tool completes; further idle time must not send another ping.
    drop(guard);
    idle(TOOL_PING_INTERVAL * 3).await;
    let seen = provider.seen.lock().unwrap();
    assert_eq!(seen.len(), 3, "no pings after tool finishes");
    let (_, ping_options) = &seen[1];
    assert_eq!(
        (
            ping_options.cache_retention,
            ping_options.max_tokens,
            ping_options.reasoning
        ),
        (None, Some(1), pa_agent::types::ThinkingLevel::High)
    );
    assert_eq!(billed.lock().unwrap().len(), 2);
}

#[tokio::test(start_paused = true)]
async fn tool_keepalive_stops_at_break_even_cost_ceiling() {
    // read = 1.0, write = 3.5 -> write - read = 2.5 -> at most 2 pings (1.0, 2.0 < 2.5; 3rd would be 3.0 >= 2.5).
    let mut model = opus();
    model.cost = UsageCost {
        input: 10.0,
        output: 20.0,
        cache_read: 1.0,
        cache_write: 3.5,
        total: 0.0,
    };
    let provider = provider(vec![
        reply(StopReason::ToolUse, 50_000),
        reply(StopReason::Stop, 50_000),
        reply(StopReason::Stop, 50_000),
        reply(StopReason::Stop, 50_000),
        reply(StopReason::Stop, 50_000),
    ]);
    let (record, _billed) = bills();
    let (wrapped, keepalive) = wrap_stream_fn(
        Arc::new(|| true),
        no_waiting(),
        record,
        Arc::clone(&provider.stream_fn),
    );

    send(&wrapped, model, context("expensive wait")).await;
    let _guard = keepalive.arm_tool();
    idle(TOOL_PING_INTERVAL * 5).await;

    assert_eq!(
        provider.seen.lock().unwrap().len(),
        3,
        "1 initial call + 2 pings before break-even ceiling"
    );

    // Zero read cost or write <= read must never arm tool keepalive.
    let mut zero_read = opus();
    zero_read.cost.cache_read = 0.0;
    assert!(tool_keepalive_economics(&zero_read, 50_000).is_none());

    let mut read_ge_write = opus();
    read_ge_write.cost.cache_read = read_ge_write.cost.cache_write;
    assert!(tool_keepalive_economics(&read_ge_write, 50_000).is_none());
}

#[tokio::test(start_paused = true)]
async fn tool_keepalive_skips_when_5m_ttl_already_expired() {
    let provider = provider(vec![
        reply(StopReason::ToolUse, 50_000),
        reply(StopReason::Stop, 50_000),
    ]);
    let (record, _billed) = bills();
    let (wrapped, keepalive) = wrap_stream_fn(
        Arc::new(|| true),
        no_waiting(),
        record,
        Arc::clone(&provider.stream_fn),
    );

    send(&wrapped, opus(), context("late arm")).await;
    idle(CACHE_TTL + Duration::from_secs(1)).await;
    let _guard = keepalive.arm_tool();
    idle(TOOL_PING_INTERVAL * 2).await;

    assert_eq!(
        provider.seen.lock().unwrap().len(),
        1,
        "expired cache must not trigger a write-paying refresh"
    );
}

struct HoldingTool(Arc<tokio::sync::Notify>);

impl AgentTool for HoldingTool {
    fn name(&self) -> &'static str {
        "hold"
    }
    fn description(&self) -> &'static str {
        "holds until released"
    }
    fn parameters(&self) -> &serde_json::Value {
        static SCHEMA: std::sync::LazyLock<serde_json::Value> =
            std::sync::LazyLock::new(|| serde_json::json!({ "type": "object" }));
        &SCHEMA
    }
    fn execute(
        self: Arc<Self>,
        _tool_call_id: String,
        _params: serde_json::Value,
        _signal: AbortSignal,
        _on_update: pa_agent::types::AgentToolUpdateCallback,
    ) -> pa_agent::BoxFut<'static, anyhow::Result<AgentToolResult>> {
        let release = Arc::clone(&self.0);
        Box::pin(async move {
            release.notified().await;
            Ok(AgentToolResult::text("done"))
        })
    }
}

#[tokio::test(start_paused = true)]
async fn tool_completion_and_cancel_immediately_abort_in_flight_keepalive_request() {
    let ping_started = Arc::new(tokio::sync::Notify::new());
    let ping_signal_slot: Arc<Mutex<Option<AbortSignal>>> = Arc::new(Mutex::new(None));
    let call_count = Arc::new(std::sync::atomic::AtomicUsize::new(0));

    let started_tx = Arc::clone(&ping_started);
    let signal_slot = Arc::clone(&ping_signal_slot);
    let calls = Arc::clone(&call_count);
    let stream_fn: StreamFn = Arc::new(move |_, _, options| {
        let index = calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let started_tx = Arc::clone(&started_tx);
        let signal_slot = Arc::clone(&signal_slot);
        Box::pin(async move {
            if index == 0 {
                let (handle, stream) = event_stream();
                handle.end(Some(reply(StopReason::ToolUse, 50_000)));
                return Ok(Box::new(stream) as Box<dyn ModelStream>);
            }
            // Hold the keepalive request open until its AbortSignal fires.
            *signal_slot.lock().unwrap() = Some(options.signal.clone());
            started_tx.notify_one();
            options.signal.aborted().await;
            anyhow::bail!("aborted")
        })
    });

    let (record, _billed) = bills();
    let (wrapped, keepalive) = wrap_stream_fn(Arc::new(|| true), no_waiting(), record, stream_fn);
    send(&wrapped, opus(), context("slow ping")).await;

    let release_tool = Arc::new(tokio::sync::Notify::new());
    let tool = super::super::tool_bridge::wrap_tool_with_keepalive(
        Arc::new(HoldingTool(Arc::clone(&release_tool))),
        keepalive,
    );
    let tool_abort = AbortController::new();
    let tool_task = tokio::spawn({
        let signal = tool_abort.signal();
        async move {
            tool.execute(
                "call-1".into(),
                serde_json::json!({}),
                signal,
                Arc::new(|_| {}),
            )
            .await
        }
    });

    tokio::task::yield_now().await;
    tokio::time::sleep(TOOL_PING_INTERVAL).await;
    ping_started.notified().await;

    let ping_signal = ping_signal_slot
        .lock()
        .unwrap()
        .clone()
        .expect("in-flight ping captured its abort signal");
    assert!(!ping_signal.is_aborted());

    // Cancelling the tool must abort the in-flight keepalive socket immediately,
    // before the inner tool itself finishes unwinding.
    tool_abort.abort();
    tokio::task::yield_now().await;
    assert!(
        ping_signal.is_aborted(),
        "in-flight keepalive signal must abort immediately on tool cancel"
    );

    release_tool.notify_one();
    tool_task.await.unwrap().unwrap();
}

#[tokio::test(start_paused = true)]
async fn subagent_wait_keeps_pinging_at_read_rate_while_subagents_run_then_stops() {
    let waiting = Arc::new(std::sync::atomic::AtomicBool::new(true));
    let waiting_probe: HasWaitingSubagents = {
        let waiting = Arc::clone(&waiting);
        Arc::new(move || {
            let active = waiting.load(std::sync::atomic::Ordering::Relaxed);
            Box::pin(async move { active })
        })
    };
    let provider = provider(vec![
        reply(StopReason::Stop, 50_000),
        reply(StopReason::Stop, 50_000),
        reply(StopReason::Stop, 50_000),
        reply(StopReason::Stop, 50_000),
    ]);
    let (record, billed) = bills();
    let (wrapped, _keepalive) = wrap_stream_fn(
        Arc::new(|| true),
        waiting_probe,
        record,
        Arc::clone(&provider.stream_fn),
    );

    send(&wrapped, opus(), context("spawned workers")).await;
    // Two 240s intervals while subagents remain active -> 2 read-rate pings (not Long retention).
    idle(TOOL_PING_INTERVAL).await;
    idle(TOOL_PING_INTERVAL).await;

    {
        let seen = provider.seen.lock().unwrap();
        assert_eq!(seen.len(), 3, "initial turn + 2 subagent-wait pings");
        assert_eq!(seen[1].1.max_tokens, Some(1));
        assert_ne!(seen[1].1.cache_retention, Some(CacheRetention::Long));
        assert_eq!(seen[2].1.max_tokens, Some(1));
        assert_ne!(seen[2].1.cache_retention, Some(CacheRetention::Long));
    }
    assert_eq!(billed.lock().unwrap().len(), 2);

    // Once subagents finish, keepalive stops cleanly without sending another ping.
    waiting.store(false, std::sync::atomic::Ordering::Relaxed);
    idle(TOOL_PING_INTERVAL * 3).await;
    assert_eq!(
        provider.seen.lock().unwrap().len(),
        3,
        "no more pings after subagents finish"
    );
}

#[tokio::test(start_paused = true)]
async fn subagent_wait_keepalive_aborts_immediately_when_next_turn_starts() {
    let ping_started = Arc::new(tokio::sync::Notify::new());
    let ping_signal_slot: Arc<Mutex<Option<AbortSignal>>> = Arc::new(Mutex::new(None));
    let call_count = Arc::new(std::sync::atomic::AtomicUsize::new(0));

    let stream_fn: StreamFn = {
        let ping_started = Arc::clone(&ping_started);
        let ping_signal_slot = Arc::clone(&ping_signal_slot);
        let call_count = Arc::clone(&call_count);
        Arc::new(move |_, _, options| {
            let n = call_count.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let ping_started = Arc::clone(&ping_started);
            let ping_signal_slot = Arc::clone(&ping_signal_slot);
            Box::pin(async move {
                if n == 0 || n == 2 {
                    let (handle, stream) = event_stream();
                    handle.end(Some(reply(StopReason::Stop, 50_000)));
                    return Ok(Box::new(stream) as Box<dyn ModelStream>);
                }
                // Call 1 is the subagent-wait keepalive ping; hold it open until aborted.
                *ping_signal_slot.lock().unwrap() = Some(options.signal.clone());
                ping_started.notify_one();
                options.signal.aborted().await;
                Err(anyhow::anyhow!("aborted"))
            })
        })
    };

    let always_waiting: HasWaitingSubagents = Arc::new(|| Box::pin(async { true }));
    let (record, _billed) = bills();
    let (wrapped, _keepalive) =
        wrap_stream_fn(Arc::new(|| true), always_waiting, record, stream_fn);

    send(&wrapped, opus(), context("spawned workers")).await;
    tokio::task::yield_now().await;
    tokio::time::sleep(TOOL_PING_INTERVAL).await;
    ping_started.notified().await;

    let ping_signal = ping_signal_slot
        .lock()
        .unwrap()
        .clone()
        .expect("in-flight subagent-wait ping captured its abort signal");
    assert!(!ping_signal.is_aborted());

    // Starting the next turn (e.g. a child reply waking the parent) must abort the in-flight ping immediately.
    send(&wrapped, opus(), context("child replied")).await;
    assert!(
        ping_signal.is_aborted(),
        "in-flight subagent-wait ping must abort immediately when next turn starts"
    );
}
