//! The agent turn loop: assistant turns, tool-call batches,
//! steering/follow-up/continuation message polling, and stop-hook
//! evaluation.

use crate::abort::AbortSignal;
use crate::stream::StreamFn;
use crate::types::{
    AfterModelCallAction, AfterModelCallContext, AgentContext, AgentEvent, AgentMessage,
    AgentToolResult, ShouldStopAfterTurnContext, StopReason, ToolCall, ToolResultMessage,
};

use super::abort::{
    poll_messages_unless_aborted, race_with_abort, settle_post_turn, PostTurnResult,
};
use super::response::stream_assistant_response;
use super::tool_call::{
    create_tool_result_message, emit_tool_execution_end, emit_tool_result_message,
};
use super::tools::{execute_tool_calls, FinalizedToolCallOutcome};
use super::{AgentEventSink, AgentLoopConfig};

// Direct port of the TS turn loop.
#[allow(clippy::too_many_lines)]
pub(crate) async fn run_loop(
    current_context: &mut AgentContext,
    new_messages: &mut Vec<AgentMessage>,
    config: &AgentLoopConfig,
    signal: Option<&AbortSignal>,
    emit: &AgentEventSink,
    stream_fn: Option<&StreamFn>,
) -> anyhow::Result<()> {
    let mut first_turn = true;
    let mut turn_index: usize = 0;
    let mut intervention_count: usize = 0;
    let mut last_turn: Option<ShouldStopAfterTurnContext> = None;
    let mut pending_messages =
        poll_messages_unless_aborted(config.get_steering_messages.as_ref(), signal).await?;

    macro_rules! should_stop_before_turn {
        () => {
            !first_turn
                && config
                    .should_stop_before_turn
                    .as_ref()
                    .map(|hook| hook())
                    .unwrap_or(false)
        };
    }

    loop {
        crate::abort::throw_if_aborted_signal(signal)?;
        let mut has_more_tool_calls = true;

        while has_more_tool_calls || !pending_messages.is_empty() {
            crate::abort::throw_if_aborted_signal(signal)?;
            if first_turn {
                first_turn = false;
            } else {
                emit(AgentEvent::TurnStart).await?;
            }

            if !pending_messages.is_empty() {
                for message in pending_messages.drain(..) {
                    emit(AgentEvent::MessageStart {
                        message: message.clone(),
                    })
                    .await?;
                    emit(AgentEvent::MessageEnd {
                        message: message.clone(),
                    })
                    .await?;
                    current_context.messages.push(message.clone());
                    new_messages.push(message);
                }
            }

            let message =
                stream_assistant_response(current_context, config, signal, emit, stream_fn).await?;
            new_messages.push(AgentMessage::from(message.clone()));

            if message.stop_reason == StopReason::Error
                || message.stop_reason == StopReason::Aborted
            {
                emit(AgentEvent::TurnEnd {
                    message: AgentMessage::from(message.clone()),
                    tool_results: Vec::new(),
                })
                .await?;
                emit(AgentEvent::AgentEnd {
                    aborted: message.stop_reason == StopReason::Aborted,
                    messages: new_messages.clone(),
                })
                .await?;
                return Ok(());
            }

            let tool_calls = message
                .tool_calls()
                .into_iter()
                .cloned()
                .collect::<Vec<ToolCall>>();
            let has_tool_calls = !tool_calls.is_empty();
            let current_turn_index = turn_index;
            turn_index += 1;

            let after_model_action = if let Some(hook) = config.after_model_call.as_ref() {
                let ctx = AfterModelCallContext {
                    message: message.clone(),
                    has_tool_calls,
                    context: clone_context(current_context),
                    new_messages: new_messages.clone(),
                    turn_index: current_turn_index,
                    intervention_count,
                };
                let hook_signal = signal.cloned().unwrap_or_default();
                let outcome =
                    settle_post_turn(race_with_abort(hook(ctx, hook_signal), signal), signal).await;
                if matches!(outcome, Ok(PostTurnResult::Aborted))
                    || signal.is_some_and(AbortSignal::is_aborted)
                {
                    emit(AgentEvent::TurnEnd {
                        message: AgentMessage::from(message.clone()),
                        tool_results: Vec::new(),
                    })
                    .await?;
                    emit(AgentEvent::AgentEnd {
                        aborted: true,
                        messages: new_messages.clone(),
                    })
                    .await?;
                    return Ok(());
                }
                match outcome {
                    Ok(PostTurnResult::Completed(action)) => action,
                    Ok(PostTurnResult::Aborted) => unreachable!("handled above"),
                    Err(_) => AfterModelCallAction::Continue,
                }
            } else {
                AfterModelCallAction::Continue
            };

            match after_model_action {
                AfterModelCallAction::Continue => {}
                AfterModelCallAction::Steer {
                    messages,
                    skip_tool_calls,
                    skip_reason,
                } => {
                    intervention_count += 1;
                    let mut tool_results: Vec<ToolResultMessage> = Vec::new();
                    if has_tool_calls && skip_tool_calls {
                        let reason = skip_reason.unwrap_or_else(|| {
                            "Skipped by steering critic before execution".to_string()
                        });
                        for tool_call in &tool_calls {
                            emit(AgentEvent::ToolExecutionStart {
                                tool_call_id: tool_call.id.clone(),
                                tool_name: tool_call.name.clone(),
                                args: tool_call.arguments.clone(),
                            })
                            .await?;
                            let finalized = FinalizedToolCallOutcome {
                                tool_call: tool_call.clone(),
                                result: AgentToolResult::error(reason.clone()),
                                is_error: true,
                            };
                            emit_tool_execution_end(&finalized, emit).await?;
                            let tool_result_message = create_tool_result_message(&finalized);
                            emit_tool_result_message(&tool_result_message, emit).await?;
                            current_context
                                .messages
                                .push(AgentMessage::from(tool_result_message.clone()));
                            new_messages.push(AgentMessage::from(tool_result_message.clone()));
                            tool_results.push(tool_result_message);
                        }
                    } else if has_tool_calls {
                        let executed_tool_batch =
                            execute_tool_calls(current_context, &message, config, signal, emit)
                                .await?;
                        tool_results.extend(executed_tool_batch.messages);
                        for result in &tool_results {
                            current_context
                                .messages
                                .push(AgentMessage::from(result.clone()));
                            new_messages.push(AgentMessage::from(result.clone()));
                        }
                    }

                    emit(AgentEvent::TurnEnd {
                        message: AgentMessage::from(message.clone()),
                        tool_results,
                    })
                    .await?;
                    if signal.is_some_and(AbortSignal::is_aborted) {
                        emit(AgentEvent::AgentEnd {
                            aborted: true,
                            messages: new_messages.clone(),
                        })
                        .await?;
                        return Ok(());
                    }

                    pending_messages.extend(messages);
                    has_more_tool_calls = true;
                    continue;
                }
            }

            let mut tool_results: Vec<ToolResultMessage> = Vec::new();
            has_more_tool_calls = false;
            if !tool_calls.is_empty() {
                let executed_tool_batch =
                    execute_tool_calls(current_context, &message, config, signal, emit).await?;
                tool_results.extend(executed_tool_batch.messages);
                has_more_tool_calls = !executed_tool_batch.terminate;

                for result in &tool_results {
                    current_context
                        .messages
                        .push(AgentMessage::from(result.clone()));
                    new_messages.push(AgentMessage::from(result.clone()));
                }
            }

            emit(AgentEvent::TurnEnd {
                message: AgentMessage::from(message.clone()),
                tool_results: tool_results.clone(),
            })
            .await?;
            if signal.is_some_and(AbortSignal::is_aborted) {
                emit(AgentEvent::AgentEnd {
                    aborted: true,
                    messages: new_messages.clone(),
                })
                .await?;
                return Ok(());
            }
            last_turn = Some(ShouldStopAfterTurnContext {
                message: message.clone(),
                tool_results: tool_results.clone(),
                context: clone_context(current_context),
                new_messages: new_messages.clone(),
            });

            let should_stop_result = settle_post_turn(
                race_with_abort(
                    async {
                        match config.should_stop_after_turn.as_ref() {
                            Some(hook) => hook(last_turn.clone().unwrap()).await,
                            None => Ok(false),
                        }
                    },
                    signal,
                ),
                signal,
            )
            .await?;
            match should_stop_result {
                PostTurnResult::Aborted | PostTurnResult::Completed(true) => {
                    emit(AgentEvent::AgentEnd {
                        aborted: matches!(should_stop_result, PostTurnResult::Aborted),
                        messages: new_messages.clone(),
                    })
                    .await?;
                    return Ok(());
                }
                PostTurnResult::Completed(false) => {}
            }
            if should_stop_before_turn!() {
                emit(AgentEvent::AgentEnd {
                    aborted: false,
                    messages: new_messages.clone(),
                })
                .await?;
                return Ok(());
            }

            let steering_messages_result = settle_post_turn(
                poll_messages_unless_aborted(config.get_steering_messages.as_ref(), signal),
                signal,
            )
            .await?;
            match steering_messages_result {
                PostTurnResult::Aborted => {
                    emit(AgentEvent::AgentEnd {
                        aborted: true,
                        messages: new_messages.clone(),
                    })
                    .await?;
                    return Ok(());
                }
                PostTurnResult::Completed(messages) => {
                    pending_messages = messages;
                    // Steering drained by this poll owns the turn boundary;
                    // stop only when it was empty.
                    if pending_messages.is_empty() && should_stop_before_turn!() {
                        emit(AgentEvent::AgentEnd {
                            aborted: false,
                            messages: new_messages.clone(),
                        })
                        .await?;
                        return Ok(());
                    }
                }
            }
        }

        if should_stop_before_turn!() {
            break;
        }
        let follow_up_messages_result = settle_post_turn(
            poll_messages_unless_aborted(config.get_follow_up_messages.as_ref(), signal),
            signal,
        )
        .await?;
        let follow_up_messages = match follow_up_messages_result {
            PostTurnResult::Aborted => {
                emit(AgentEvent::AgentEnd {
                    aborted: true,
                    messages: new_messages.clone(),
                })
                .await?;
                return Ok(());
            }
            PostTurnResult::Completed(messages) => messages,
        };
        if !follow_up_messages.is_empty() {
            pending_messages = follow_up_messages;
            continue;
        }

        if should_stop_before_turn!() {
            break;
        }
        let continuation_messages_result = match last_turn.clone() {
            Some(context) => {
                let continuation_op: crate::BoxFut<'static, anyhow::Result<Vec<AgentMessage>>> =
                    match config.get_continuation_messages.as_ref() {
                        Some(hook) => hook(context, signal.cloned().unwrap_or_default()),
                        None => Box::pin(async { Ok(Vec::new()) }),
                    };
                settle_post_turn(race_with_abort(continuation_op, signal), signal).await?
            }
            None => PostTurnResult::Completed(Vec::new()),
        };
        let continuation_messages = match continuation_messages_result {
            PostTurnResult::Aborted => {
                emit(AgentEvent::AgentEnd {
                    aborted: true,
                    messages: new_messages.clone(),
                })
                .await?;
                return Ok(());
            }
            PostTurnResult::Completed(messages) => messages,
        };
        if !continuation_messages.is_empty() {
            pending_messages = continuation_messages;
            continue;
        }

        break;
    }

    emit(AgentEvent::AgentEnd {
        aborted: false,
        messages: new_messages.clone(),
    })
    .await?;
    Ok(())
}

pub(crate) fn clone_context(context: &AgentContext) -> AgentContext {
    AgentContext {
        system_prompt: context.system_prompt.clone(),
        messages: context.messages.clone(),
        tools: context.tools.clone(),
    }
}
