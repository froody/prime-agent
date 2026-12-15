//! Scripted-loop verifier tests for the agent crate: each test replays a
//! scripted tool-call conversation through the loop via [`ScriptedProvider`],
//! checking normal turns, parallel tool calls, tool errors, mid-turn failures
//! with retry, abort, and max-iteration stops.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use pa_agent::abort::AbortSignal;
use pa_agent::agent::{Agent, AgentOptions};
use pa_agent::agent_loop::{run_agent_loop_continue, AgentEventSink, AgentLoopConfig};
use pa_agent::scripted::ScriptedProvider;
use pa_agent::types::{
    AgentContext, AgentEvent, AgentMessage, AgentTool, AgentToolResult, AgentToolUpdateCallback,
    AssistantContent, AssistantMessage, Message, Model, StopReason, TextContent, ToolExecutionMode,
    ToolResultContent, ToolResultMessage, UserContent, UserMessage,
};
use pa_agent::{AfterModelCallAction, AfterModelCallContext, AfterModelCallFn};

fn test_model() -> Model {
    Model {
        id: "test-model".into(),
        name: "Test Model".into(),
        api: "test".into(),
        provider: "test".into(),
        base_url: String::new(),
        reasoning: false,
        cost: pa_agent::types::UsageCost::default(),
        context_window: 100_000,
        max_tokens: 4_096,
        max_tokens_explicit: false,
    }
}

/// Echo tool: returns its `text` argument, optionally after a delay and/or
/// failing; records concurrent executions.
struct EchoTool {
    name: &'static str,
    delay_ms: u64,
    fail: bool,
    concurrent: AtomicUsize,
    max_concurrent: AtomicUsize,
    calls: AtomicUsize,
}

impl EchoTool {
    fn new(name: &'static str) -> Arc<Self> {
        Self::with_options(name, 0, false)
    }

    fn with_options(name: &'static str, delay_ms: u64, fail: bool) -> Arc<Self> {
        Arc::new(EchoTool {
            name,
            delay_ms,
            fail,
            concurrent: AtomicUsize::new(0),
            max_concurrent: AtomicUsize::new(0),
            calls: AtomicUsize::new(0),
        })
    }
}

impl AgentTool for EchoTool {
    fn name(&self) -> &str {
        self.name
    }

    fn description(&self) -> &'static str {
        "Echoes its text argument back."
    }

    fn parameters(&self) -> &serde_json::Value {
        static SCHEMA: OnceLock<serde_json::Value> = OnceLock::new();
        SCHEMA.get_or_init(|| {
            serde_json::json!({
                "type": "object",
                "properties": { "text": { "type": "string" } },
                "required": ["text"],
            })
        })
    }

    fn execute(
        self: Arc<Self>,
        _tool_call_id: String,
        params: serde_json::Value,
        _signal: AbortSignal,
        _on_update: AgentToolUpdateCallback,
    ) -> pa_agent::BoxFut<'static, anyhow::Result<AgentToolResult>> {
        Box::pin(async move {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let running = self.concurrent.fetch_add(1, Ordering::SeqCst) + 1;
            self.max_concurrent.fetch_max(running, Ordering::SeqCst);
            if self.delay_ms > 0 {
                tokio::time::sleep(Duration::from_millis(self.delay_ms)).await;
            }
            self.concurrent.fetch_sub(1, Ordering::SeqCst);
            if self.fail {
                anyhow::bail!("boom from {}", self.name);
            }
            let text = params
                .get("text")
                .and_then(|v| v.as_str())
                .unwrap_or_default()
                .to_string();
            Ok(AgentToolResult::text(format!("echo:{text}")))
        })
    }
}

/// Tool that requests run termination via `terminate: true`.
#[derive(Default)]
struct TerminatingTool;

impl AgentTool for TerminatingTool {
    fn name(&self) -> &'static str {
        "stop_tool"
    }

    fn description(&self) -> &'static str {
        "Stops the agent run."
    }

    fn parameters(&self) -> &serde_json::Value {
        static SCHEMA: OnceLock<serde_json::Value> = OnceLock::new();
        SCHEMA.get_or_init(|| serde_json::json!({ "type": "object", "properties": {} }))
    }

    fn execute(
        self: Arc<Self>,
        _tool_call_id: String,
        _params: serde_json::Value,
        _signal: AbortSignal,
        _on_update: AgentToolUpdateCallback,
    ) -> pa_agent::BoxFut<'static, anyhow::Result<AgentToolResult>> {
        Box::pin(async move {
            let mut result = AgentToolResult::text("stopping");
            result.terminate = Some(true);
            Ok(result)
        })
    }
}

fn assistant_text(message: &AgentMessage) -> &AssistantMessage {
    match message {
        AgentMessage::Standard(Message::Assistant(assistant)) => assistant,
        other => panic!("expected assistant message, got {other:?}"),
    }
}

fn tool_result(message: &AgentMessage) -> &ToolResultMessage {
    match message {
        AgentMessage::Standard(Message::ToolResult(result)) => result,
        other => panic!("expected toolResult message, got {other:?}"),
    }
}

fn single_text(content: &[ToolResultContent]) -> &str {
    match content {
        [ToolResultContent::Text(TextContent { text, .. })] => text,
        other => panic!("expected single text block, got {other:?}"),
    }
}

fn event_type(event: &AgentEvent) -> &'static str {
    match event {
        AgentEvent::AgentStart => "agent_start",
        AgentEvent::AgentEnd { .. } => "agent_end",
        AgentEvent::TurnStart => "turn_start",
        AgentEvent::TurnEnd { .. } => "turn_end",
        AgentEvent::MessageStart { .. } => "message_start",
        AgentEvent::MessageUpdate { .. } => "message_update",
        AgentEvent::MessageEnd { .. } => "message_end",
        AgentEvent::ToolExecutionStart { .. } => "tool_execution_start",
        AgentEvent::ToolExecutionProgress { .. } => "tool_execution_progress",
        AgentEvent::ToolExecutionUpdate { .. } => "tool_execution_update",
        AgentEvent::ToolExecutionEnd { .. } => "tool_execution_end",
    }
}

#[tokio::test]
async fn a_completed_end_keeps_its_outcome_when_a_listener_aborts() {
    let (agent, provider, _) = scripted_agent(vec![]).await;
    provider.push_text_turn("finished");
    let outcomes = Arc::new(Mutex::new(Vec::new()));
    let subscription = agent
        .subscribe({
            let agent = agent.clone();
            let outcomes = Arc::clone(&outcomes);
            move |event, signal| {
                let agent = agent.clone();
                let outcomes = Arc::clone(&outcomes);
                Box::pin(async move {
                    if let AgentEvent::AgentEnd { aborted, .. } = event {
                        agent.abort();
                        outcomes
                            .lock()
                            .unwrap()
                            .push((aborted, signal.is_aborted()));
                    }
                    Ok(())
                })
            }
        })
        .await;
    agent.prompt("go").await.unwrap();
    subscription.unsubscribe().await;
    assert_eq!(*outcomes.lock().unwrap(), vec![(false, true)]);
}

#[tokio::test]
async fn an_abort_after_tools_is_carried_by_the_end_without_an_aborted_message() {
    let echo = EchoTool::new("echo");
    let (agent, provider, _) = scripted_agent(vec![echo.clone()]).await;
    provider.push_tool_call_turn(
        None,
        vec![("call", "echo", serde_json::json!({ "text": "done" }))],
    );
    let outcomes = Arc::new(Mutex::new(Vec::new()));
    let subscription = agent
        .subscribe({
            let agent = agent.clone();
            let outcomes = Arc::clone(&outcomes);
            move |event, _signal| {
                let agent = agent.clone();
                let outcomes = Arc::clone(&outcomes);
                Box::pin(async move {
                    match event {
                        AgentEvent::TurnEnd { tool_results, .. } => {
                            assert_eq!(tool_results.len(), 1);
                            assert_eq!(tool_results[0].tool_call_id, "call");
                            assert!(!tool_results[0].is_error);
                            assert_eq!(single_text(&tool_results[0].content), "echo:done");
                            agent.abort();
                        }
                        AgentEvent::AgentEnd { aborted, messages } => {
                            let assistant_stops: Vec<StopReason> = messages
                                .iter()
                                .filter_map(|message| match message {
                                    AgentMessage::Standard(Message::Assistant(message)) => {
                                        Some(message.stop_reason)
                                    }
                                    _ => None,
                                })
                                .collect();
                            outcomes.lock().unwrap().push((aborted, assistant_stops));
                        }
                        _ => {}
                    }
                    Ok(())
                })
            }
        })
        .await;
    agent.prompt("go").await.unwrap();
    subscription.unsubscribe().await;
    assert_eq!(echo.calls.load(Ordering::SeqCst), 1);
    assert_eq!(provider.calls().len(), 1);
    // The scripted helper retains Stop on its message even for a tool-call
    // event. The completed tool above proves cancellation happened after tools,
    // while the assistant itself still has no Aborted stop reason.
    assert_eq!(
        *outcomes.lock().unwrap(),
        vec![(true, vec![StopReason::Stop])]
    );
}

/// Build an agent wired to the scripted provider, with an event-type log.
async fn scripted_agent(
    tools: Vec<Arc<dyn AgentTool>>,
) -> (Agent, Arc<ScriptedProvider>, Arc<Mutex<Vec<&'static str>>>) {
    scripted_agent_with(tools, None).await
}

async fn scripted_agent_with(
    tools: Vec<Arc<dyn AgentTool>>,
    tool_execution: Option<ToolExecutionMode>,
) -> (Agent, Arc<ScriptedProvider>, Arc<Mutex<Vec<&'static str>>>) {
    let provider = Arc::new(ScriptedProvider::new(test_model()));
    let events: Arc<Mutex<Vec<&'static str>>> = Arc::new(Mutex::new(Vec::new()));
    let agent = Agent::new(AgentOptions {
        initial_state: pa_agent::agent::AgentInitialState {
            tools: Some(tools),
            ..Default::default()
        },
        stream_fn: Some(provider.stream_fn()),
        tool_execution,
        ..Default::default()
    });
    agent.set_model(test_model()).await;
    agent
        .subscribe({
            let events = Arc::clone(&events);
            move |event, _signal| {
                let events = Arc::clone(&events);
                Box::pin(async move {
                    events.lock().unwrap().push(event_type(&event));
                    Ok(())
                })
            }
        })
        .await;
    (agent, provider, events)
}

#[tokio::test]
async fn normal_turn_streams_and_completes() {
    let (agent, provider, events) = scripted_agent(vec![]).await;
    provider.push_text_turn("hello world");

    agent.prompt("hi").await.unwrap();
    agent.wait_for_idle().await;

    let state = agent.state().await;
    assert_eq!(state.messages.len(), 2);
    assert!(matches!(
        &state.messages[0],
        AgentMessage::Standard(Message::User(_))
    ));
    let assistant = assistant_text(&state.messages[1]);
    match &assistant.content[..] {
        [AssistantContent::Text(TextContent { text, .. })] => assert_eq!(text, "hello world"),
        other => panic!("expected single text block, got {other:?}"),
    }
    assert_eq!(assistant.stop_reason, StopReason::Stop);
    assert!(state.error_message.is_none());
    assert!(!state.is_streaming);

    let log: Vec<&str> = events.lock().unwrap().clone();
    assert_eq!(
        log,
        vec![
            "agent_start",
            "turn_start",
            "message_start",
            "message_end",
            "message_start",
            "message_update",
            "message_update",
            "message_update",
            "message_update",
            "message_end",
            "turn_end",
            "agent_end",
        ],
        "event order must match the TS loop for a normal turn"
    );
}

#[tokio::test]
async fn tool_call_turn_dispatches_and_feeds_result_back() {
    let echo = EchoTool::new("echo");
    let (agent, provider, _events) = scripted_agent(vec![echo.clone()]).await;
    provider.push_tool_call_turn(
        Some("calling the tool"),
        vec![("call-1", "echo", serde_json::json!({ "text": "hi" }))],
    );
    provider.push_text_turn("done");

    agent.prompt("use the tool").await.unwrap();
    agent.wait_for_idle().await;

    assert_eq!(echo.calls.load(Ordering::SeqCst), 1);

    let calls = provider.calls();
    assert_eq!(calls.len(), 2);
    let second = &calls[1];
    assert_eq!(second.messages.len(), 3);
    assert!(matches!(&second.messages[0], Message::User(_)));
    assert!(matches!(&second.messages[1], Message::Assistant(_)));
    let result = match &second.messages[2] {
        Message::ToolResult(result) => result,
        other => panic!("expected toolResult, got {other:?}"),
    };
    assert_eq!(result.tool_call_id, "call-1");
    assert!(!result.is_error);
    assert_eq!(single_text(&result.content), "echo:hi");

    let state = agent.state().await;
    // user, assistant(toolUse), toolResult, assistant(final text)
    assert_eq!(state.messages.len(), 4);
    assert_eq!(
        assistant_text(&state.messages[3]).stop_reason,
        StopReason::Stop
    );
}

#[tokio::test]
async fn tool_calls_overlap_only_in_parallel_mode_and_emit_in_order() {
    // Both calls target the same slow tool: overlap shows up as its
    // concurrent-execution high-water mark.
    for (mode, delay_ms, overlaps) in [
        (None, 150, true),
        (Some(ToolExecutionMode::Sequential), 60, false),
    ] {
        let slow = EchoTool::with_options("echo", delay_ms, false);
        let (agent, provider, _events) = scripted_agent_with(vec![slow.clone()], mode).await;
        provider.push_tool_call_turn(
            None,
            vec![
                ("call-a", "echo", serde_json::json!({ "text": "a" })),
                ("call-b", "echo", serde_json::json!({ "text": "b" })),
            ],
        );
        provider.push_text_turn("all done");

        agent.prompt("go").await.unwrap();
        agent.wait_for_idle().await;

        let max_concurrent = slow.max_concurrent.load(Ordering::SeqCst);
        assert_eq!(max_concurrent >= 2, overlaps, "{mode:?}: {max_concurrent}");

        // Tool-result messages are appended in assistant source order.
        let state = agent.state().await;
        assert_eq!(tool_result(&state.messages[2]).tool_call_id, "call-a");
        assert_eq!(tool_result(&state.messages[3]).tool_call_id, "call-b");
    }
}

#[tokio::test]
async fn tool_error_produces_error_tool_result_and_loop_continues() {
    let failing = EchoTool::with_options("bad_tool", 0, true);
    let (agent, provider, _events) = scripted_agent(vec![failing.clone()]).await;
    provider.push_tool_call_turn(
        None,
        vec![("call-1", "bad_tool", serde_json::json!({ "text": "x" }))],
    );
    provider.push_text_turn("recovered");

    agent.prompt("try the tool").await.unwrap();
    agent.wait_for_idle().await;

    assert_eq!(failing.calls.load(Ordering::SeqCst), 1);
    let state = agent.state().await;
    let result = tool_result(&state.messages[2]);
    assert!(result.is_error);
    assert_eq!(single_text(&result.content), "boom from bad_tool");
    assert_eq!(state.messages.len(), 4);
    assert!(matches!(
        &state.messages[3],
        AgentMessage::Standard(Message::Assistant(_))
    ));
}

#[tokio::test]
async fn unknown_tool_name_yields_error_tool_result() {
    let echo = EchoTool::new("echo");
    let (agent, provider, _events) = scripted_agent(vec![echo.clone()]).await;
    provider.push_tool_call_turn(
        None,
        vec![("call-1", "nonexistent", serde_json::json!({ "text": "x" }))],
    );
    provider.push_text_turn("ok");

    agent.prompt("go").await.unwrap();
    agent.wait_for_idle().await;

    assert_eq!(echo.calls.load(Ordering::SeqCst), 0);
    let state = agent.state().await;
    let result = tool_result(&state.messages[2]);
    assert!(result.is_error);
    assert_eq!(single_text(&result.content), "Tool nonexistent not found");
}

#[tokio::test]
async fn provider_stream_failure_mid_turn_ends_run_and_retry_continues() {
    let (agent, provider, _events) = scripted_agent(vec![]).await;
    provider.push_stream_failure_turn("partial answer", "connection reset by peer");

    agent.prompt("hello").await.unwrap();
    agent.wait_for_idle().await;

    let state = agent.state().await;
    assert_eq!(state.messages.len(), 2);
    let failed = assistant_text(&state.messages[1]);
    assert_eq!(failed.stop_reason, StopReason::Error);
    assert_eq!(
        failed.error_message.as_deref(),
        Some("connection reset by peer")
    );
    assert!(
        matches!(&failed.content[..], [AssistantContent::Text(TextContent { text, .. })] if text == "partial answer")
    );
    assert_eq!(
        state.error_message.as_deref(),
        Some("connection reset by peer")
    );

    // Retry via `runAgentLoopContinue`: the context still ends in a user
    // message, so the retry produces a fresh answer.
    let retry_provider = Arc::new(ScriptedProvider::new(test_model()));
    retry_provider.push_text_turn("retried answer");
    let config = AgentLoopConfig::new(test_model(), AgentLoopConfig::default_convert_to_llm());
    let context = AgentContext {
        system_prompt: String::new(),
        tools: Vec::new(),
        messages: vec![AgentMessage::user("hello")],
    };
    let retry_events: Arc<Mutex<Vec<&'static str>>> = Arc::new(Mutex::new(Vec::new()));
    let emit: AgentEventSink = {
        let retry_events = Arc::clone(&retry_events);
        Arc::new(move |event| {
            let retry_events = Arc::clone(&retry_events);
            Box::pin(async move {
                retry_events.lock().unwrap().push(event_type(&event));
                Ok(())
            })
        })
    };
    let stream_fn = retry_provider.stream_fn();
    let messages = run_agent_loop_continue(context, &config, emit, None, Some(&stream_fn))
        .await
        .unwrap();
    assert_eq!(messages.len(), 1);
    let retried = assistant_text(&messages[0]);
    assert_eq!(retried.stop_reason, StopReason::Stop);
    assert!(
        matches!(&retried.content[..], [AssistantContent::Text(TextContent { text, .. })] if text == "retried answer")
    );
    let log: Vec<&str> = retry_events.lock().unwrap().clone();
    assert_eq!(
        log,
        vec![
            "agent_start",
            "turn_start",
            "message_start",
            "message_update",
            "message_update",
            "message_update",
            "message_update",
            "message_end",
            "turn_end",
            "agent_end",
        ]
    );
}

#[tokio::test]
async fn user_abort_mid_stream_finalizes_aborted_assistant_message() {
    let (agent, provider, _events) = scripted_agent(vec![]).await;
    // The provider streams partial text and then stalls; only an abort ends it.
    provider.push_stalled_turn("partial before abort");

    let prompt_task = tokio::spawn({
        let agent = agent.clone();
        async move { agent.prompt("hello").await }
    });

    // Wait until the partial text has been streamed, then abort like a user.
    tokio::time::sleep(Duration::from_millis(150)).await;
    agent.abort();

    prompt_task.await.unwrap().unwrap();
    agent.wait_for_idle().await;

    let state = agent.state().await;
    assert_eq!(state.messages.len(), 2);
    let aborted = assistant_text(&state.messages[1]);
    assert_eq!(aborted.stop_reason, StopReason::Aborted);
    assert_eq!(
        aborted.error_message.as_deref(),
        Some("Request was aborted")
    );
    assert!(
        matches!(&aborted.content[..], [AssistantContent::Text(TextContent { text, .. })] if text == "partial before abort")
    );
    assert!(!state.is_streaming);
    assert!(state.pending_tool_calls.is_empty());
}

#[tokio::test]
async fn abort_during_tool_execution_produces_aborted_tool_result() {
    let slow = EchoTool::with_options("slow_tool", 60_000, false);
    let (agent, provider, _events) = scripted_agent(vec![slow.clone()]).await;
    provider.push_tool_call_turn(
        None,
        vec![("call-1", "slow_tool", serde_json::json!({ "text": "x" }))],
    );

    let prompt_task = tokio::spawn({
        let agent = agent.clone();
        async move { agent.prompt("go").await }
    });
    tokio::time::sleep(Duration::from_millis(150)).await;
    agent.abort();

    prompt_task.await.unwrap().unwrap();
    agent.wait_for_idle().await;

    let state = agent.state().await;
    // user, assistant(toolUse), toolResult(aborted) — the TS abort test
    // asserts exactly this shape: no further assistant turn.
    let result = tool_result(&state.messages[2]);
    assert!(result.is_error);
    assert_eq!(single_text(&result.content), "Tool execution aborted");
    assert_eq!(state.messages.len(), 3);
    assert!(state.pending_tool_calls.is_empty());
    assert!(!state.is_streaming);
}

#[tokio::test]
async fn max_iterations_stops_after_configured_turn_count() {
    let echo = EchoTool::new("echo");
    let (_agent, provider, _events) = scripted_agent(vec![echo.clone()]).await;
    for _ in 0..5 {
        provider.push_tool_call_turn(
            None,
            vec![("call", "echo", serde_json::json!({ "text": "x" }))],
        );
    }

    // Stop before the third turn: `shouldStopBeforeTurn` is evaluated at
    // several boundaries per turn in the TS loop, so the turn count is
    // tracked in `shouldStopAfterTurn` (once per completed turn) and the
    // before-turn hook only reads it.
    let turn_count = Arc::new(AtomicUsize::new(0));
    let count_turns = Arc::clone(&turn_count);
    let turn_count_snapshot = Arc::clone(&turn_count);
    let bounded = Agent::new(AgentOptions {
        initial_state: pa_agent::agent::AgentInitialState {
            tools: Some(vec![echo.clone()]),
            ..Default::default()
        },
        stream_fn: Some(provider.stream_fn()),
        should_stop_after_turn: Some(Arc::new(move |_ctx| {
            let count_turns = Arc::clone(&count_turns);
            Box::pin(async move {
                count_turns.fetch_add(1, Ordering::SeqCst);
                Ok(false)
            })
        })),
        should_stop_before_turn: Some(Arc::new(move || {
            turn_count_snapshot.load(Ordering::SeqCst) >= 2
        })),
        ..Default::default()
    });
    bounded.set_model(test_model()).await;
    bounded.prompt("go").await.unwrap();
    bounded.wait_for_idle().await;

    let state = bounded.state().await;
    let assistant_turns = state
        .messages
        .iter()
        .filter(|m| matches!(m, AgentMessage::Standard(Message::Assistant(_))))
        .count();
    assert_eq!(assistant_turns, 2);
    assert_eq!(echo.calls.load(Ordering::SeqCst), 2);
    assert_eq!(provider.calls().len(), 2);
}

#[tokio::test]
async fn steering_message_injects_before_next_turn() {
    // Slow enough that the mid-run steer (50ms in) lands while turn 1 is
    // still executing its tool call.
    let echo = EchoTool::with_options("echo", 120, false);
    let (agent, provider, _events) = scripted_agent(vec![echo.clone()]).await;
    provider.push_tool_call_turn(
        None,
        vec![("call-1", "echo", serde_json::json!({ "text": "a" }))],
    );
    provider.push_tool_call_turn(
        None,
        vec![("call-2", "echo", serde_json::json!({ "text": "b" }))],
    );
    provider.push_text_turn("finished");

    // `prompt` resolves when the whole run completes (TS parity), so the
    // steering message must be queued concurrently, mid-run.
    let prompt_task = tokio::spawn({
        let agent = agent.clone();
        async move { agent.prompt("start").await }
    });
    tokio::time::sleep(Duration::from_millis(50)).await;
    agent.steer(AgentMessage::user("steered"));
    prompt_task.await.unwrap().unwrap();
    agent.wait_for_idle().await;

    let calls = provider.calls();
    assert!(
        calls.len() >= 2,
        "steering message must start a follow-up turn"
    );
    let last = calls.last().unwrap();
    let user_texts: Vec<&str> = last
        .messages
        .iter()
        .filter_map(|m| match m {
            Message::User(u) => match &u.content {
                UserContent::Text(t) => Some(t.as_str()),
                UserContent::Parts(_) => None,
            },
            _ => None,
        })
        .collect();
    assert!(user_texts.contains(&"steered"));
}

/// The batch terminate rule is ANY, not ALL: a message pairing work calls
/// with the sanctioned end-turn call (`rlm.end_turn()`) executes every call
/// and still ends the turn — the strict all-rule would ignore the yield,
/// stream another assistant message, and reintroduce the no-op churn.
#[tokio::test]
async fn any_terminating_result_ends_the_batch_after_other_calls_execute() {
    let echo = EchoTool::new("echo");
    let (agent, provider, _events) = scripted_agent(vec![
        Arc::clone(&echo) as Arc<dyn AgentTool>,
        Arc::new(TerminatingTool),
    ])
    .await;
    provider.push_tool_call_turn(
        None,
        vec![
            ("call-1", "echo", serde_json::json!({ "text": "work" })),
            ("call-2", "stop_tool", serde_json::json!({})),
        ],
    );

    agent.prompt("go").await.unwrap();
    agent.wait_for_idle().await;

    assert_eq!(
        echo.calls.load(Ordering::SeqCst),
        1,
        "the work call executed"
    );
    // One assistant message only: the non-terminating echo result did not
    // hold the turn open for another response.
    assert_eq!(provider.calls().len(), 1);
    let state = agent.state().await;
    let results = state
        .messages
        .iter()
        .filter(|message| matches!(message, AgentMessage::Standard(Message::ToolResult(_))))
        .count();
    assert_eq!(results, 2, "both tool results landed");
    assert!(!state.is_streaming);
}

#[tokio::test]
async fn prompt_while_processing_is_rejected_with_ts_message() {
    let (agent, provider, _events) = scripted_agent(vec![]).await;
    provider.push_stalled_turn("streaming");

    let first = tokio::spawn({
        let agent = agent.clone();
        async move { agent.prompt("first").await }
    });
    tokio::time::sleep(Duration::from_millis(100)).await;
    let error = agent.prompt("second").await.unwrap_err();
    assert!(
        error
            .to_string()
            .starts_with("Agent is already processing a prompt"),
        "unexpected error: {error:#}"
    );
    agent.abort();
    first.await.unwrap().unwrap();
}

fn scripted_agent_with_after_model_call(
    tools: Vec<Arc<dyn AgentTool>>,
    hook: AfterModelCallFn,
) -> (Agent, Arc<ScriptedProvider>) {
    let provider = Arc::new(ScriptedProvider::new(test_model()));
    let agent = Agent::new(AgentOptions {
        initial_state: pa_agent::agent::AgentInitialState {
            model: Some(test_model()),
            tools: Some(tools),
            ..Default::default()
        },
        stream_fn: Some(provider.stream_fn()),
        after_model_call: Some(hook),
        ..Default::default()
    });
    (agent, provider)
}

#[tokio::test]
async fn steer_with_skip() {
    let echo = EchoTool::new("echo");
    let observed = Arc::new(Mutex::new(Vec::<(usize, usize, bool)>::new()));
    let hook: AfterModelCallFn = {
        let observed = Arc::clone(&observed);
        Arc::new(move |ctx: AfterModelCallContext, _signal: AbortSignal| {
            let observed = Arc::clone(&observed);
            Box::pin(async move {
                observed.lock().unwrap().push((
                    ctx.turn_index,
                    ctx.intervention_count,
                    ctx.has_tool_calls,
                ));
                if ctx.turn_index == 0 {
                    Ok(AfterModelCallAction::Steer {
                        messages: vec![AgentMessage::from(UserMessage {
                            content: UserContent::Text("rethink approach".into()),
                            timestamp: 0,
                        })],
                        skip_tool_calls: true,
                        skip_reason: Some("blocked by critic".into()),
                    })
                } else {
                    Ok(AfterModelCallAction::Continue)
                }
            })
        })
    };
    let (agent, provider) =
        scripted_agent_with_after_model_call(vec![Arc::clone(&echo) as Arc<dyn AgentTool>], hook);
    provider.push_tool_call_turn(
        None,
        vec![
            ("call-1", "echo", serde_json::json!({ "text": "first" })),
            ("call-2", "echo", serde_json::json!({ "text": "second" })),
        ],
    );
    provider.push_text_turn("corrected answer");

    let turn_ends = Arc::new(Mutex::new(Vec::<Vec<ToolResultMessage>>::new()));
    let sub = agent
        .subscribe({
            let turn_ends = Arc::clone(&turn_ends);
            move |event, _signal| {
                let turn_ends = Arc::clone(&turn_ends);
                Box::pin(async move {
                    if let AgentEvent::TurnEnd { tool_results, .. } = event {
                        turn_ends.lock().unwrap().push(tool_results);
                    }
                    Ok(())
                })
            }
        })
        .await;

    agent.prompt("go").await.unwrap();
    sub.unsubscribe().await;

    assert_eq!(echo.calls.load(Ordering::SeqCst), 0);
    assert_eq!(*observed.lock().unwrap(), vec![(0, 0, true), (1, 1, false)]);

    let turn_ends = turn_ends.lock().unwrap();
    assert_eq!(turn_ends.len(), 2);
    assert!(turn_ends[1].is_empty());
    let skipped: Vec<String> = turn_ends[0]
        .iter()
        .map(|tr| {
            let text = single_text(&tr.content);
            format!(
                "{}:{}:{}:{text}",
                tr.tool_call_id, tr.tool_name, tr.is_error
            )
        })
        .collect();
    assert_eq!(
        skipped,
        vec![
            "call-1:echo:true:blocked by critic",
            "call-2:echo:true:blocked by critic",
        ]
    );

    let calls = provider.calls();
    assert_eq!(calls.len(), 2);
    let second_call_roles: Vec<String> = calls[1]
        .messages
        .iter()
        .map(|msg| match msg {
            Message::User(_) => "user".into(),
            Message::Assistant(_) => "assistant".into(),
            Message::ToolResult(tr) => format!(
                "toolResult:{}:{}:{}",
                tr.tool_call_id, tr.tool_name, tr.is_error
            ),
        })
        .collect();
    assert_eq!(
        second_call_roles,
        vec![
            "user",
            "assistant",
            "toolResult:call-1:echo:true",
            "toolResult:call-2:echo:true",
            "user",
        ]
    );
}

#[tokio::test]
async fn steer_on_final_response() {
    let observed = Arc::new(Mutex::new(Vec::<(usize, usize, bool)>::new()));
    let hook: AfterModelCallFn = {
        let observed = Arc::clone(&observed);
        Arc::new(move |ctx: AfterModelCallContext, _signal: AbortSignal| {
            let observed = Arc::clone(&observed);
            Box::pin(async move {
                observed.lock().unwrap().push((
                    ctx.turn_index,
                    ctx.intervention_count,
                    ctx.has_tool_calls,
                ));
                if ctx.turn_index == 0 {
                    Ok(AfterModelCallAction::Steer {
                        messages: vec![AgentMessage::from(UserMessage {
                            content: UserContent::Text("you missed step 2".into()),
                            timestamp: 0,
                        })],
                        skip_tool_calls: false,
                        skip_reason: None,
                    })
                } else {
                    // Fail-open on hook error: second turn still completes cleanly.
                    Err(anyhow::anyhow!("transient critic error"))
                }
            })
        })
    };
    let (agent, provider) = scripted_agent_with_after_model_call(vec![], hook);
    provider.push_text_turn("premature answer");
    provider.push_text_turn("complete answer");

    agent.prompt("go").await.unwrap();

    assert_eq!(
        *observed.lock().unwrap(),
        vec![(0, 0, false), (1, 1, false)]
    );
    let calls = provider.calls();
    assert_eq!(calls.len(), 2);
    let user_texts: Vec<String> = calls[1]
        .messages
        .iter()
        .filter_map(|msg| match msg {
            Message::User(u) => match &u.content {
                UserContent::Text(text) => Some(text.clone()),
                UserContent::Parts(parts) => Some(
                    parts
                        .iter()
                        .filter_map(|part| match part {
                            pa_agent::types::UserPart::Text(t) => Some(t.text.as_str()),
                            pa_agent::types::UserPart::Image(_)
                            | pa_agent::types::UserPart::Video(_) => None,
                        })
                        .collect::<String>(),
                ),
            },
            Message::Assistant(_) | Message::ToolResult(_) => None,
        })
        .collect();
    assert_eq!(user_texts, vec!["go", "you missed step 2"]);

    let state = agent.state().await;
    let assistant_texts: Vec<String> = state
        .messages
        .iter()
        .filter_map(|msg| match msg {
            AgentMessage::Standard(Message::Assistant(assistant)) => Some(
                assistant
                    .content
                    .iter()
                    .filter_map(|part| match part {
                        AssistantContent::Text(t) => Some(t.text.as_str()),
                        AssistantContent::Thinking(_) | AssistantContent::ToolCall(_) => None,
                    })
                    .collect::<String>(),
            ),
            AgentMessage::Standard(Message::User(_) | Message::ToolResult(_))
            | AgentMessage::Custom(_) => None,
        })
        .collect();
    assert_eq!(assistant_texts, vec!["premature answer", "complete answer"]);
}

#[tokio::test]
async fn respects_abort_signal() {
    let echo = EchoTool::new("echo");
    let (entered_tx, entered_rx) = tokio::sync::oneshot::channel::<()>();
    let entered_tx = Arc::new(Mutex::new(Some(entered_tx)));
    let hook: AfterModelCallFn =
        Arc::new(move |_ctx: AfterModelCallContext, _signal: AbortSignal| {
            let entered_tx = Arc::clone(&entered_tx);
            Box::pin(async move {
                if let Some(tx) = entered_tx.lock().unwrap().take() {
                    let _ = tx.send(());
                }
                std::future::pending::<anyhow::Result<AfterModelCallAction>>().await
            })
        });
    let (agent, provider) =
        scripted_agent_with_after_model_call(vec![Arc::clone(&echo) as Arc<dyn AgentTool>], hook);
    provider.push_tool_call_turn(
        None,
        vec![("call-1", "echo", serde_json::json!({ "text": "never" }))],
    );

    let agent_ends = Arc::new(Mutex::new(Vec::<bool>::new()));
    let sub = agent
        .subscribe({
            let agent_ends = Arc::clone(&agent_ends);
            move |event, _signal| {
                let agent_ends = Arc::clone(&agent_ends);
                Box::pin(async move {
                    if let AgentEvent::AgentEnd { aborted, .. } = event {
                        agent_ends.lock().unwrap().push(aborted);
                    }
                    Ok(())
                })
            }
        })
        .await;

    let run = tokio::spawn({
        let agent = agent.clone();
        async move { agent.prompt("go").await }
    });

    tokio::time::timeout(Duration::from_secs(2), entered_rx)
        .await
        .expect("after_model_call hook did not start in time")
        .expect("hook channel closed unexpectedly");
    agent.abort();

    tokio::time::timeout(Duration::from_secs(2), run)
        .await
        .expect("aborted run did not settle in time")
        .expect("run task panicked")
        .expect("aborted run should settle cleanly");
    sub.unsubscribe().await;

    assert_eq!(echo.calls.load(Ordering::SeqCst), 0);
    assert_eq!(provider.calls().len(), 1);
    assert_eq!(*agent_ends.lock().unwrap(), vec![true]);
}
