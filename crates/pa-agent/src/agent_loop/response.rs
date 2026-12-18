//! Streaming one assistant response: context transform, LLM-bound message
//! conversion, the model stream event loop, and the aborted-message
//! finalize path.

use std::sync::Arc;

use crate::abort::{is_abort_error, AbortSignal};
use crate::stream::{LlmContext, StreamFn, StreamRequestOptions, ToolDefinition};
use crate::types::{AgentContext, AgentEvent, AgentMessage, AssistantMessage};

use super::abort::{create_aborted_assistant_message, race_with_abort};
use super::{AgentEventSink, AgentLoopConfig};

pub(crate) async fn stream_assistant_response(
    context: &mut AgentContext,
    config: &AgentLoopConfig,
    signal: Option<&AbortSignal>,
    emit: &AgentEventSink,
    stream_fn: Option<&StreamFn>,
) -> anyhow::Result<AssistantMessage> {
    let mut partial_event: Option<Arc<crate::stream::AssistantMessageEvent>> = None;
    let mut added_partial = false;

    // The TS closure captures `partialMessage`/`addedPartial` by reference;
    // here the finish helper runs inline in the abort path below.
    macro_rules! finish_aborted_message {
        () => {{
            let final_message = create_aborted_assistant_message(
                config,
                partial_event.as_deref().and_then(event_partial),
            );
            if added_partial {
                *context.messages.last_mut().unwrap() = AgentMessage::from(final_message.clone());
            } else {
                context
                    .messages
                    .push(AgentMessage::from(final_message.clone()));
                emit(AgentEvent::MessageStart {
                    message: AgentMessage::from(final_message.clone()),
                })
                .await?;
            }
            emit(AgentEvent::MessageEnd {
                message: AgentMessage::from(final_message.clone()),
            })
            .await?;
            final_message
        }};
    }

    let result = stream_assistant_response_inner(
        context,
        config,
        signal,
        emit,
        stream_fn,
        &mut partial_event,
        &mut added_partial,
    )
    .await;

    match result {
        Ok(message) => Ok(message),
        Err(error) => {
            if signal.is_some_and(AbortSignal::is_aborted) && is_abort_error(&error) {
                return Ok(finish_aborted_message!());
            }
            Err(error)
        }
    }
}

/// Inner body of `streamAssistantResponse`.
// Direct port of the TS `try` block.
#[allow(clippy::too_many_lines)]
async fn stream_assistant_response_inner(
    context: &mut AgentContext,
    config: &AgentLoopConfig,
    signal: Option<&AbortSignal>,
    emit: &AgentEventSink,
    stream_fn: Option<&StreamFn>,
    partial_event: &mut Option<Arc<crate::stream::AssistantMessageEvent>>,
    added_partial: &mut bool,
) -> anyhow::Result<AssistantMessage> {
    crate::abort::throw_if_aborted_signal(signal)?;

    let mut messages: Vec<AgentMessage> = context.messages.clone();
    if let Some(transform) = config.transform_context.as_ref() {
        messages = race_with_abort(
            transform(messages, &config.model, signal.cloned().unwrap_or_default()),
            signal,
        )
        .await?;
    }

    let llm_messages = race_with_abort((config.convert_to_llm)(messages), signal).await?;

    let stream_fn = stream_fn.ok_or_else(|| {
        anyhow::anyhow!(
            "No stream function provided; the agent loop requires a model stream function (pa-ai integration supplies the default)"
        )
    })?;

    let resolved_api_key = match config.get_api_key.as_ref() {
        Some(get_api_key) => {
            match race_with_abort(get_api_key(config.model.provider.clone()), signal).await? {
                Some(key) => Some(key),
                None => config.api_key.clone(),
            }
        }
        None => config.api_key.clone(),
    };

    let llm_context = LlmContext {
        system_prompt: Some(
            config
                .get_system_prompt
                .as_ref()
                .map_or_else(|| context.system_prompt.clone(), |hook| hook()),
        ),
        messages: llm_messages,
        tools: context
            .tools
            .iter()
            .map(|tool| ToolDefinition {
                name: tool.name().to_string(),
                description: tool.description().to_string(),
                parameters: tool.parameters().clone(),
            })
            .collect(),
    };

    let options = StreamRequestOptions {
        temperature: config.temperature,
        max_tokens: config.max_tokens,
        reasoning: config.reasoning,
        session_id: config.session_id.clone(),
        transport: config.transport,
        service_tier: config.service_tier,
        cache_retention: None,
        api_key: resolved_api_key,
        signal: signal.cloned().unwrap_or_default(),
        // The TS loop config's `onPayload`/`onResponse` ride every stream
        // call; the Rust request-timing seam composes them per request at
        // the `StreamFn` boundary instead.
        on_payload: None,
        on_response: None,
        headers: None,
    };

    let mut response = race_with_abort(
        stream_fn(config.model.clone(), llm_context, options),
        signal,
    )
    .await?;

    let accepted_steers: Arc<std::sync::Mutex<Vec<String>>> =
        Arc::new(std::sync::Mutex::new(Vec::new()));
    let _live_steer_guard =
        config
            .live_steer
            .as_ref()
            .zip(response.live_steer())
            .map(|(slot, hook)| {
                let accepted = Arc::clone(&accepted_steers);
                let wrapped: crate::stream::LiveSteerFn = Arc::new(move |input: String| {
                    let hook = Arc::clone(&hook);
                    let accepted = Arc::clone(&accepted);
                    Box::pin(async move {
                        let outcome = hook(input.clone()).await;
                        if outcome == crate::stream::LiveSteerOutcome::Accepted {
                            accepted.lock().unwrap().push(input);
                        }
                        outcome
                    })
                });
                slot.install(wrapped)
            });

    loop {
        let next = match signal {
            Some(signal) => {
                // TS races the iterator with `closeIterator` as the abort
                // callback: cancel the stream when the user aborts mid-read.
                let result = crate::abort::race_with_abort(response.next_event(), signal).await;
                if result.is_err() {
                    response.close();
                }
                result?
            }
            None => response.next_event().await,
        };
        let Some(event) = next else {
            break;
        };

        match event {
            crate::stream::AssistantMessageEvent::Start { partial } => {
                let message = AgentMessage::from(partial.clone());
                *added_partial = true;
                context.messages.push(message.clone());
                *partial_event = Some(Arc::new(crate::stream::AssistantMessageEvent::Start {
                    partial,
                }));
                emit(AgentEvent::MessageStart { message }).await?;
            }
            event if event.is_delta() => {
                let event = Arc::new(event);
                if let Some(partial) = event_partial(&event) {
                    *partial_event = Some(Arc::clone(&event));
                    emit(AgentEvent::MessageUpdate {
                        message: Arc::new(AgentMessage::from(partial.clone())),
                        assistant_message_event: event,
                    })
                    .await?;
                }
            }
            ref event if event.terminal_message().is_some() => {
                let mut final_message = event.terminal_message().unwrap().clone();
                match race_with_abort(response.result(), signal).await {
                    Ok(result_message) => final_message = result_message,
                    Err(error) => {
                        let aborted = signal.is_some_and(AbortSignal::is_aborted);
                        if !(aborted && is_abort_error(&error)) {
                            return Err(error);
                        }
                    }
                }
                finalize_assistant_message(
                    context,
                    *added_partial,
                    &accepted_steers,
                    &final_message,
                );
                if !*added_partial {
                    emit(AgentEvent::MessageStart {
                        message: AgentMessage::from(final_message.clone()),
                    })
                    .await?;
                }
                emit(AgentEvent::MessageEnd {
                    message: AgentMessage::from(final_message.clone()),
                })
                .await?;
                return Ok(final_message);
            }
            _ => {}
        }
    }

    // Stream ended without a terminal event: resolve the final message (TS
    // awaits `response.result()` here too).
    let final_message = race_with_abort(response.result(), signal).await?;
    finalize_assistant_message(context, *added_partial, &accepted_steers, &final_message);
    if !*added_partial {
        emit(AgentEvent::MessageStart {
            message: AgentMessage::from(final_message.clone()),
        })
        .await?;
    }
    emit(AgentEvent::MessageEnd {
        message: AgentMessage::from(final_message.clone()),
    })
    .await?;
    Ok(final_message)
}

/// Insert any accepted mid-turn steered user inputs immediately before the
/// finalized assistant message so conversation history retains them without
/// breaking `Assistant(ToolUse) -> ToolResult` adjacency.
fn finalize_assistant_message(
    context: &mut AgentContext,
    added_partial: bool,
    accepted_steers: &std::sync::Mutex<Vec<String>>,
    final_message: &AssistantMessage,
) {
    let steers: Vec<String> = std::mem::take(&mut *accepted_steers.lock().unwrap());
    let assistant_index = if added_partial {
        let idx = context.messages.len().saturating_sub(1);
        context.messages[idx] = AgentMessage::from(final_message.clone());
        idx
    } else {
        let idx = context.messages.len();
        context
            .messages
            .push(AgentMessage::from(final_message.clone()));
        idx
    };
    for (offset, text) in steers.into_iter().enumerate() {
        let user = AgentMessage::from(crate::types::UserMessage {
            content: crate::types::UserContent::Text(text),
            timestamp: final_message.timestamp,
        });
        context.messages.insert(assistant_index + offset, user);
    }
}

fn event_partial(event: &crate::stream::AssistantMessageEvent) -> Option<&AssistantMessage> {
    match event {
        crate::stream::AssistantMessageEvent::Start { partial }
        | crate::stream::AssistantMessageEvent::TextStart { partial, .. }
        | crate::stream::AssistantMessageEvent::TextDelta { partial, .. }
        | crate::stream::AssistantMessageEvent::TextEnd { partial, .. }
        | crate::stream::AssistantMessageEvent::ThinkingStart { partial, .. }
        | crate::stream::AssistantMessageEvent::ThinkingDelta { partial, .. }
        | crate::stream::AssistantMessageEvent::ThinkingEnd { partial, .. }
        | crate::stream::AssistantMessageEvent::ToolCallStart { partial, .. }
        | crate::stream::AssistantMessageEvent::ToolCallDelta { partial, .. }
        | crate::stream::AssistantMessageEvent::ToolCallEnd { partial, .. } => Some(partial),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stream::{
        event_stream, AssistantMessageEvent, LiveSteerFn, LiveSteerHandle, LiveSteerOutcome,
        ModelStream,
    };
    use crate::types::{
        AssistantContent, Message, Model, StopReason, TextContent, Usage, UserContent,
    };

    struct SteerableStream {
        inner: crate::stream::AssistantMessageEventStream,
        steer: LiveSteerFn,
    }

    impl ModelStream for SteerableStream {
        fn next_event(&mut self) -> crate::BoxFut<'_, Option<AssistantMessageEvent>> {
            self.inner.next_event()
        }

        fn result(&mut self) -> crate::BoxFut<'_, anyhow::Result<AssistantMessage>> {
            self.inner.result()
        }

        fn live_steer(&self) -> Option<LiveSteerFn> {
            Some(Arc::clone(&self.steer))
        }
    }

    fn test_assistant(text: &str) -> AssistantMessage {
        AssistantMessage {
            content: vec![AssistantContent::Text(TextContent {
                text: text.to_string(),
                text_signature: None,
            })],
            api: "openai-codex-responses".into(),
            provider: "openai".into(),
            model: "gpt-5".into(),
            response_model: None,
            response_id: None,
            diagnostics: None,
            usage: Usage::zero(),
            stop_reason: StopReason::Stop,
            stop_reason_raw: None,
            error_message: None,
            timestamp: 100,
        }
    }

    #[tokio::test]
    async fn live_steer_accepted_records_user_message_before_final_assistant_message() {
        let live_steer = LiveSteerHandle::new();
        let (handle, inner) = event_stream();
        let (steer_tx, mut steer_rx) = tokio::sync::mpsc::unbounded_channel::<String>();

        let inner_slot = Arc::new(std::sync::Mutex::new(Some(inner)));
        let stream_fn: StreamFn = Arc::new(move |_model, _ctx, _opts| {
            let handle = handle.clone();
            let steer_tx = steer_tx.clone();
            let inner = inner_slot.lock().unwrap().take().expect("called once");
            Box::pin(async move {
                let partial = test_assistant("part1");
                handle.push(AssistantMessageEvent::Start { partial });
                let steer: LiveSteerFn = Arc::new(move |input: String| {
                    let handle = handle.clone();
                    let steer_tx = steer_tx.clone();
                    Box::pin(async move {
                        let _ = steer_tx.send(input);
                        let final_msg = test_assistant("part1+part2");
                        handle.push(AssistantMessageEvent::Done {
                            reason: StopReason::Stop,
                            message: final_msg.clone(),
                        });
                        handle.end(Some(final_msg));
                        LiveSteerOutcome::Accepted
                    })
                });
                Ok(Box::new(SteerableStream { inner, steer }) as Box<dyn ModelStream>)
            })
        });

        let mut config =
            AgentLoopConfig::new(Model::unknown(), AgentLoopConfig::default_convert_to_llm());
        config.live_steer = Some(live_steer.clone());
        let mut context = AgentContext {
            system_prompt: String::new(),
            messages: Vec::new(),
            tools: Vec::new(),
        };

        let driver = tokio::spawn({
            let live_steer = live_steer.clone();
            async move {
                loop {
                    let out = live_steer.try_steer("steer mid-turn".into()).await;
                    if out == LiveSteerOutcome::Accepted {
                        return out;
                    }
                    tokio::task::yield_now().await;
                }
            }
        });

        let emit: AgentEventSink = Arc::new(|_| Box::pin(async { Ok(()) }));
        let final_msg =
            stream_assistant_response(&mut context, &config, None, &emit, Some(&stream_fn))
                .await
                .expect("stream completes");

        assert_eq!(driver.await.unwrap(), LiveSteerOutcome::Accepted);
        assert_eq!(steer_rx.recv().await.as_deref(), Some("steer mid-turn"));
        assert_eq!(context.messages.len(), 2);
        match &context.messages[0] {
            AgentMessage::Standard(Message::User(u)) => {
                assert_eq!(u.content, UserContent::Text("steer mid-turn".into()));
            }
            other => panic!("expected steered user message first, got {other:?}"),
        }
        assert_eq!(context.messages[1], AgentMessage::from(final_msg));
        // Guard cleared on stream exit.
        assert_eq!(
            live_steer.try_steer("after done".into()).await,
            LiveSteerOutcome::Fallback
        );
    }
}
