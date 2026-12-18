//! Codex WebSocket transport: connections and the per-request event loop.
//!
//! Each connection owns a worker task that holds the socket; requests talk to it over a command
//! channel and receive events over a fresh channel per request.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};

use futures::stream::{SplitSink, SplitStream};
use futures::{SinkExt, StreamExt};
use serde_json::{json, Value};
use tokio::net::TcpStream;
use tokio::sync::{mpsc, oneshot};
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::error::{CapacityError, ProtocolError};
use tokio_tungstenite::tungstenite::Error as WsError;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream};

use tokio_util::sync::CancellationToken;

use crate::providers::openai_codex_responses::errors::{
    CodexProtocolError, CodexStreamError, WebSocketTransportError, WEBSOCKET_CLOSE_CODE_ABNORMAL,
    WEBSOCKET_CLOSE_CODE_PROTOCOL, WEBSOCKET_CLOSE_CODE_STATUS, WEBSOCKET_CLOSE_CODE_TOO_BIG,
    WEBSOCKET_CONNECTION_ENDED_REASON,
};
use crate::providers::openai_codex_responses::session::{session_state, CachedConnection};

pub const OPENAI_BETA_RESPONSES_WEBSOCKETS: &str = "responses_websockets=2026-02-06";
pub(crate) const SESSION_WEBSOCKET_CACHE_TTL_MS: u64 = 5 * 60 * 1000;

#[allow(unused_imports)] // re-exported for consumers of the transport module
pub use crate::providers::openai_codex_responses::session::{
    clear_continuation, close_websocket_sessions, is_websocket_sse_fallback_active,
    record_request_stats, record_websocket_failure, record_websocket_sse_fallback,
    schedule_session_websocket_expiry, take_continuation_for,
};

type WsStream = WebSocketStream<MaybeTlsStream<TcpStream>>;

/// Outcome of attempting `response.steer` over an active Responses WebSocket.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SteerResult {
    /// The server accepted `response.steer` and started a continuation response
    /// carrying the steered input.
    Consumed,
    /// Rejected (`response.steer.failed`), ended in a tool call before continuing,
    /// no steerable WebSocket was active, or the socket ended first. Callers keep
    /// the message in their next-step steering queue.
    Fallback,
}

pub(crate) struct SteerCommand {
    pub input: String,
    pub ack: oneshot::Sender<SteerResult>,
}

/// Live mid-response steer handle bound to one active WebSocket request.
#[derive(Clone)]
pub struct ActiveWebSocketSteer {
    tx: mpsc::UnboundedSender<SteerCommand>,
}

impl ActiveWebSocketSteer {
    /// Send `response.steer` with `input` over the active WebSocket and wait until
    /// the server starts a continuation (`Consumed`) or rejects/ends (`Fallback`).
    pub async fn steer(&self, input: String) -> SteerResult {
        let (ack_tx, ack_rx) = oneshot::channel();
        if self.tx.send(SteerCommand { input, ack: ack_tx }).is_err() {
            return SteerResult::Fallback;
        }
        ack_rx.await.unwrap_or(SteerResult::Fallback)
    }
}

/// RAII registration for a session's active mid-turn WebSocket steer handle.
pub(crate) struct ActiveSteerGuard {
    session_id: Option<String>,
    connection_id: u64,
}

impl ActiveSteerGuard {
    pub(crate) fn register(
        session_id: Option<&str>,
        connection_id: u64,
        steer: ActiveWebSocketSteer,
    ) -> Self {
        if let Some(session_id) = session_id {
            if let Ok(mut state) = session_state().lock() {
                state
                    .active_steers
                    .insert(session_id.to_string(), (connection_id, steer));
            }
        }
        Self {
            session_id: session_id.map(str::to_string),
            connection_id,
        }
    }
}

impl Drop for ActiveSteerGuard {
    fn drop(&mut self) {
        let Some(session_id) = self.session_id.as_deref() else {
            return;
        };
        if let Ok(mut state) = session_state().lock() {
            let matches = state
                .active_steers
                .get(session_id)
                .is_some_and(|(id, _)| *id == self.connection_id);
            if matches {
                state.active_steers.remove(session_id);
            }
        }
    }
}

/// Attempt to steer an in-flight Responses WebSocket request for `session_id`.
/// Returns `SteerResult::Fallback` when no steerable WebSocket is active, when
/// the server rejects `response.steer`, or when the response ends in a tool call.
pub async fn try_steer_active_session(session_id: &str, input: String) -> SteerResult {
    let handle = session_state()
        .lock()
        .ok()
        .and_then(|state| state.active_steers.get(session_id).map(|(_, h)| h.clone()));
    match handle {
        Some(steer) => steer.steer(input).await,
        None => SteerResult::Fallback,
    }
}

/// Command sent to a connection's worker task.
pub(crate) enum WorkerCommand {
    /// Send one `response.create` request; events flow over `events`.
    Send {
        body: String,
        events: mpsc::Sender<WorkerEvent>,
        /// This request's own abort signal. A reused connection outlives the request that opened
        /// it, so the worker races each read against the current request's token, never the
        /// opener's (which fires when that first request's stream is dropped).
        signal: Option<CancellationToken>,
        /// Optional channel delivering mid-turn `response.steer` requests while this response streams.
        steer_rx: Option<mpsc::UnboundedReceiver<SteerCommand>>,
    },
    Close,
}

/// Events a worker forwards to the active request.
pub enum WorkerEvent {
    Event(Value),
    /// Pre-steer response completed and a continuation response is starting.
    IntermediateCompleted(Value),
    /// One or more mid-turn `response.steer` inputs were consumed into the continuation response.
    SteerConsumed,
    /// Terminal marker after the completion event (Ok) or an error (Err).
    Terminal(Result<(), CodexStreamError>),
}

pub struct ContinuationState {
    pub last_request_body: Value,
    pub last_response_id: String,
    pub last_response_items: Vec<Value>,
    /// Id of the connection whose server-side response state this chain is anchored to.
    pub connection_id: u64,
}

/// Debug counters.
#[derive(Debug, Clone, Default)]
pub struct WebSocketDebugStats {
    pub requests: u64,
    pub connections_created: u64,
    pub connections_reused: u64,
    pub cached_context_requests: u64,
    pub store_true_requests: u64,
    pub full_context_requests: u64,
    pub delta_requests: u64,
    pub last_input_items: u64,
    pub last_delta_input_items: Option<u64>,
    pub last_previous_response_id: Option<String>,
    pub websocket_failures: u64,
    pub sse_fallbacks: u64,
    pub websocket_fallback_active: Option<bool>,
    pub last_websocket_error: Option<String>,
}

fn next_connection_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::SeqCst)
}

/// Port of the TS runtime's (bun) WebSocket connect-failure surface, probe-verified against the TS
/// binary: every connect-phase failure is a plain `Error` whose message is `WebSocket connection to
/// '<url>' failed: <cause>` with the runtime's own cause texts.
fn bun_connect_failure(url: &str, error: &WsError) -> WebSocketTransportError {
    let cause = match error {
        WsError::Io(io) => {
            // tokio-tungstenite surfaces the rustls handshake failure as a plain io error, so on
            // wss URLs any socket failure after the refused connect maps to the runtime's
            // TLS-handshake text.
            if url.starts_with("wss://")
                && !matches!(
                    io.kind(),
                    std::io::ErrorKind::ConnectionRefused | std::io::ErrorKind::TimedOut
                )
            {
                "TLS handshake failed".to_string()
            } else {
                "Failed to connect".to_string()
            }
        }
        WsError::Tls(_) => "TLS handshake failed".to_string(),
        WsError::Http(_) => "Expected 101 status code".to_string(),
        // The runtime checks the status code before the HTTP shape, so a response the transport
        // rejects for its version or method carries the same non-101 text.
        WsError::Protocol(ProtocolError::WrongHttpVersion | ProtocolError::WrongHttpMethod) => {
            "Expected 101 status code".to_string()
        }
        WsError::Protocol(ProtocolError::SecWebSocketAcceptKeyMismatch) => {
            "Mismatch websocket accept header".to_string()
        }
        other => other.to_string(),
    };
    WebSocketTransportError::runtime(format!("WebSocket connection to '{url}' failed: {cause}"))
}

/// Port of the TS runtime's (bun) WebSocket read-failure surface, probe-verified against the TS
/// binary: every socket or frame failure surfaces as a close event composing `WebSocket closed
/// {code} {reason}`. Unprobed violations compose the runtime's protocol-error envelope with the
/// transport's own detail text.
fn bun_read_failure(error: &WsError) -> WebSocketTransportError {
    match error {
        // The transport's EOF-without-close-frame error is the same socket death the runtime
        // reports as the 1006 close event.
        WsError::Protocol(ProtocolError::ResetWithoutClosingHandshake) => {
            WebSocketTransportError::close(
                WEBSOCKET_CLOSE_CODE_ABNORMAL,
                WEBSOCKET_CONNECTION_ENDED_REASON,
            )
        }
        WsError::Capacity(CapacityError::MessageTooLong { .. }) => {
            WebSocketTransportError::close(WEBSOCKET_CLOSE_CODE_TOO_BIG, "")
        }
        WsError::Io(_)
        | WsError::ConnectionClosed
        | WsError::AlreadyClosed
        | WsError::WriteBufferFull(_)
        | WsError::Capacity(_) => WebSocketTransportError::close(
            WEBSOCKET_CLOSE_CODE_ABNORMAL,
            WEBSOCKET_CONNECTION_ENDED_REASON,
        ),
        WsError::Protocol(ProtocolError::NonZeroReservedBits) => {
            WebSocketTransportError::close(1011, "Compression not implemented yet")
        }
        WsError::Protocol(
            ProtocolError::InvalidOpcode(_)
            | ProtocolError::UnknownDataFrameType(_)
            | ProtocolError::UnknownControlFrameType(_),
        ) => WebSocketTransportError::close(
            WEBSOCKET_CLOSE_CODE_PROTOCOL,
            "Protocol error - unsupported control frame",
        ),
        WsError::Protocol(other) => WebSocketTransportError::close(
            WEBSOCKET_CLOSE_CODE_PROTOCOL,
            &format!("Protocol error - {other}"),
        ),
        other => WebSocketTransportError::close(
            WEBSOCKET_CLOSE_CODE_PROTOCOL,
            &format!("Protocol error - {other}"),
        ),
    }
}

async fn spawn_connection_worker(
    url: &str,
    headers: &[(String, String)],
    signal: Option<CancellationToken>,
) -> Result<(mpsc::Sender<WorkerCommand>, u64), CodexStreamError> {
    let mut request = url.into_client_request().map_err(|error| {
        CodexStreamError::Transport(WebSocketTransportError::runtime(format!(
            "WebSocket connection to '{url}' failed: {error}"
        )))
    })?;
    for (name, value) in headers {
        let name = http::HeaderName::from_bytes(name.as_bytes()).map_err(|_| {
            CodexStreamError::Transport(WebSocketTransportError::runtime(format!(
                "WebSocket connection to '{url}' failed: Invalid WebSocket header {name}"
            )))
        })?;
        let value = http::HeaderValue::from_str(value).map_err(|_| {
            CodexStreamError::Transport(WebSocketTransportError::runtime(format!(
                "WebSocket connection to '{url}' failed: Invalid WebSocket header value"
            )))
        })?;
        request.headers_mut().insert(name, value);
    }

    if signal
        .as_ref()
        .is_some_and(tokio_util::sync::CancellationToken::is_cancelled)
    {
        return Err(CodexStreamError::Aborted);
    }

    let connect = tokio_tungstenite::connect_async_tls_with_config(
        request,
        None,
        false,
        Some(crate::utils_inner::tls::websocket_connector()),
    );
    let (stream, _response) = match signal.as_ref() {
        Some(signal) => {
            tokio::select! {
                () = signal.cancelled() => return Err(CodexStreamError::Aborted),
                result = connect => result,
            }
        }
        None => connect.await,
    }
    .map_err(|error| CodexStreamError::Transport(bun_connect_failure(url, &error)))?;

    let connection_id = next_connection_id();
    let (command_tx, command_rx) = mpsc::channel::<WorkerCommand>(4);
    tokio::spawn(connection_worker(stream, command_rx));
    Ok((command_tx, connection_id))
}

/// The worker parks between requests so a session can reuse one connection.
async fn connection_worker(stream: WsStream, mut commands: mpsc::Receiver<WorkerCommand>) {
    let (mut sink, mut stream) = stream.split();
    loop {
        let Some(command) = commands.recv().await else {
            return;
        };
        match command {
            WorkerCommand::Close => {
                let _ = sink.close().await;
                return;
            }
            WorkerCommand::Send {
                body,
                events,
                signal,
                steer_rx,
            } => {
                if sink.send(Message::Text(body.into())).await.is_err() {
                    // A dead socket surfaces through its close event (the TS runtime's send on a
                    // closed socket is a silent no-op; the close event carries the failure).
                    let _ = events
                        .send(WorkerEvent::Terminal(Err(CodexStreamError::Transport(
                            WebSocketTransportError::close(
                                WEBSOCKET_CLOSE_CODE_ABNORMAL,
                                WEBSOCKET_CONNECTION_ENDED_REASON,
                            ),
                        ))))
                        .await;
                    let _ = sink.close().await;
                    return;
                }
                let terminal =
                    read_request_events(&mut sink, &mut stream, &events, signal.as_ref(), steer_rx)
                        .await;
                if terminal.is_err() {
                    let _ = events.send(WorkerEvent::Terminal(terminal)).await;
                    let _ = sink.close().await;
                    return;
                }
                let _ = events.send(WorkerEvent::Terminal(terminal)).await;
            }
        }
    }
}

#[derive(Default)]
struct PendingSteers {
    /// Arrived before `response.created` provided `current_response_id`.
    early: VecDeque<SteerCommand>,
    /// Sent as `response.steer`, awaiting `.accepted` or `.failed`.
    pending: VecDeque<SteerCommand>,
    /// Server emitted `response.steer.accepted`, awaiting continuation `response.created`.
    accepted: VecDeque<SteerCommand>,
}

impl PendingSteers {
    fn is_awaiting_server(&self) -> bool {
        !self.pending.is_empty() || !self.accepted.is_empty()
    }
}

impl Drop for PendingSteers {
    fn drop(&mut self) {
        for cmd in self
            .early
            .drain(..)
            .chain(self.pending.drain(..))
            .chain(self.accepted.drain(..))
        {
            let _ = cmd.ack.send(SteerResult::Fallback);
        }
    }
}

async fn send_steer_frame(
    sink: &mut SplitSink<WsStream, Message>,
    response_id: &str,
    cmd: SteerCommand,
    pending: &mut VecDeque<SteerCommand>,
) {
    let payload = json!({
        "type": "response.steer",
        "previous_response_id": response_id,
        "input": cmd.input,
    });
    if sink
        .send(Message::Text(payload.to_string().into()))
        .await
        .is_ok()
    {
        pending.push_back(cmd);
    } else {
        let _ = cmd.ack.send(SteerResult::Fallback);
    }
}

fn response_contains_function_call(event: &Value) -> bool {
    event
        .get("response")
        .and_then(|response| response.get("output"))
        .and_then(Value::as_array)
        .is_some_and(|items| {
            items
                .iter()
                .any(|item| item.get("type").and_then(Value::as_str) == Some("function_call"))
        })
}

/// Read one request's events until completion, close, or error, optionally
/// multiplexing mid-turn `response.steer` frames over the active WebSocket.
#[allow(clippy::too_many_lines)]
async fn read_request_events(
    sink: &mut SplitSink<WsStream, Message>,
    stream: &mut SplitStream<WsStream>,
    events: &mpsc::Sender<WorkerEvent>,
    signal: Option<&CancellationToken>,
    mut steer_rx: Option<mpsc::UnboundedReceiver<SteerCommand>>,
) -> Result<(), CodexStreamError> {
    let mut saw_completion = false;
    let mut current_response_id: Option<String> = None;
    let mut streaming = true;
    let mut saw_tool_call = false;
    let mut held_completed: Option<Value> = None;
    let mut steers = PendingSteers::default();

    loop {
        if signal.is_some_and(tokio_util::sync::CancellationToken::is_cancelled) {
            return Err(CodexStreamError::Aborted);
        }
        let message = tokio::select! {
            () = async {
                match signal {
                    Some(token) => token.cancelled().await,
                    None => std::future::pending().await,
                }
            } => return Err(CodexStreamError::Aborted),
            steer = async {
                match steer_rx.as_mut() {
                    Some(rx) => rx.recv().await,
                    None => std::future::pending().await,
                }
            } => {
                match steer {
                    Some(cmd) => {
                        if !streaming && (saw_tool_call || !steers.is_awaiting_server()) {
                            let _ = cmd.ack.send(SteerResult::Fallback);
                        } else if let Some(resp_id) = current_response_id.as_deref() {
                            send_steer_frame(sink, resp_id, cmd, &mut steers.pending).await;
                        } else {
                            steers.early.push_back(cmd);
                        }
                    }
                    None => {
                        steer_rx = None;
                    }
                }
                continue;
            }
            message = stream.next() => message,
        };
        match message {
            // Peer EOF without a close frame: the runtime fires a close event with code 1006
            // ("Connection ended" in the TS runtime).
            None => {
                return Err(CodexStreamError::Transport(WebSocketTransportError::close(
                    WEBSOCKET_CLOSE_CODE_ABNORMAL,
                    WEBSOCKET_CONNECTION_ENDED_REASON,
                )));
            }
            Some(Ok(Message::Text(text))) => {
                let text = text.as_str().to_string();
                match serde_json::from_str::<Value>(&text) {
                    Ok(event) => {
                        let event_type = event.get("type").and_then(Value::as_str);
                        match event_type {
                            Some("response.steer.accepted") => {
                                if let Some(cmd) = steers.pending.pop_front() {
                                    steers.accepted.push_back(cmd);
                                }
                                if !streaming && (saw_tool_call || !steers.is_awaiting_server()) {
                                    if let Some(completed) = held_completed.take() {
                                        if events.send(WorkerEvent::Event(completed)).await.is_err()
                                        {
                                            return Err(CodexStreamError::Transport(
                                                WebSocketTransportError::runtime(
                                                    "WebSocket request cancelled",
                                                ),
                                            ));
                                        }
                                    }
                                    return Ok(());
                                }
                                continue;
                            }
                            Some("response.steer.failed") => {
                                if let Some(cmd) = steers.pending.pop_front() {
                                    let _ = cmd.ack.send(SteerResult::Fallback);
                                }
                                if !streaming && (saw_tool_call || !steers.is_awaiting_server()) {
                                    if let Some(completed) = held_completed.take() {
                                        if events.send(WorkerEvent::Event(completed)).await.is_err()
                                        {
                                            return Err(CodexStreamError::Transport(
                                                WebSocketTransportError::runtime(
                                                    "WebSocket request cancelled",
                                                ),
                                            ));
                                        }
                                    }
                                    return Ok(());
                                }
                                continue;
                            }
                            Some("response.created") => {
                                let new_id = event
                                    .get("response")
                                    .and_then(|response| response.get("id"))
                                    .and_then(Value::as_str)
                                    .map(str::to_string);
                                if current_response_id.is_some() {
                                    if let Some(prev_completed) = held_completed.take() {
                                        if events
                                            .send(WorkerEvent::IntermediateCompleted(
                                                prev_completed,
                                            ))
                                            .await
                                            .is_err()
                                        {
                                            return Err(CodexStreamError::Transport(
                                                WebSocketTransportError::runtime(
                                                    "WebSocket request cancelled",
                                                ),
                                            ));
                                        }
                                    }
                                    let mut any_consumed = false;
                                    while let Some(cmd) = steers.accepted.pop_front() {
                                        any_consumed = true;
                                        let _ = cmd.ack.send(SteerResult::Consumed);
                                    }
                                    if any_consumed
                                        && events.send(WorkerEvent::SteerConsumed).await.is_err()
                                    {
                                        return Err(CodexStreamError::Transport(
                                            WebSocketTransportError::runtime(
                                                "WebSocket request cancelled",
                                            ),
                                        ));
                                    }
                                }
                                current_response_id = new_id;
                                streaming = true;
                                saw_tool_call = false;
                                if let Some(resp_id) = current_response_id.clone() {
                                    while let Some(cmd) = steers.early.pop_front() {
                                        send_steer_frame(sink, &resp_id, cmd, &mut steers.pending)
                                            .await;
                                    }
                                }
                            }
                            Some("response.output_item.added" | "response.output_item.done") => {
                                if event
                                    .get("item")
                                    .and_then(|item| item.get("type"))
                                    .and_then(Value::as_str)
                                    == Some("function_call")
                                {
                                    saw_tool_call = true;
                                }
                            }
                            Some(
                                "response.completed" | "response.done" | "response.incomplete",
                            ) => {
                                if response_contains_function_call(&event) {
                                    saw_tool_call = true;
                                }
                                streaming = false;
                                // A response that ended in a tool call cannot continue server-side;
                                // finish now so any pending/accepted steers fall back cleanly to the
                                // next-step queue.
                                if !saw_tool_call && steers.is_awaiting_server() {
                                    held_completed = Some(event);
                                    continue;
                                }
                                saw_completion = true;
                            }
                            _ => {}
                        }
                        if events.send(WorkerEvent::Event(event)).await.is_err() {
                            // The request consumer is gone (its receiver was dropped); nobody
                            // observes this text.
                            return Err(CodexStreamError::Transport(
                                WebSocketTransportError::runtime("WebSocket request cancelled"),
                            ));
                        }
                        if saw_completion {
                            return Ok(());
                        }
                    }
                    // Port of `parseWebSocket`'s JSON failure: a non-transport protocol error,
                    // thrown without SSE fallback.
                    Err(error) => {
                        return Err(CodexStreamError::Protocol(CodexProtocolError {
                            message: format!("Invalid Codex WebSocket JSON: {error}"),
                            payload: Some(Value::String(text)),
                        }));
                    }
                }
            }
            Some(Ok(Message::Binary(bytes))) => {
                // Codex events are JSON text; binary frames decode as UTF-8.
                let text = String::from_utf8_lossy(&bytes).to_string();
                match serde_json::from_str::<Value>(&text) {
                    Ok(event) => {
                        if events.send(WorkerEvent::Event(event)).await.is_err() {
                            return Err(CodexStreamError::Transport(
                                WebSocketTransportError::runtime("WebSocket request cancelled"),
                            ));
                        }
                    }
                    Err(error) => {
                        return Err(CodexStreamError::Protocol(CodexProtocolError {
                            message: format!("Invalid Codex WebSocket JSON: {error}"),
                            payload: Some(Value::String(text)),
                        }));
                    }
                }
            }
            Some(Ok(Message::Close(close))) => {
                if saw_completion {
                    return Ok(());
                }
                // A close frame without a status code surfaces as the runtime's 1005 close event
                // (probe-verified).
                let error = match close {
                    Some(frame) => {
                        WebSocketTransportError::close(u16::from(frame.code), frame.reason.as_str())
                    }
                    None => WebSocketTransportError::close(WEBSOCKET_CLOSE_CODE_STATUS, ""),
                };
                return Err(CodexStreamError::Transport(error));
            }
            Some(Ok(Message::Ping(_) | Message::Pong(_) | Message::Frame(_))) => {}
            Some(Err(error)) => {
                return Err(CodexStreamError::Transport(bun_read_failure(&error)));
            }
        }
    }
}

/// A session-acquired connection handle.
pub struct AcquiredConnection {
    worker: mpsc::Sender<WorkerCommand>,
    pub session_id: Option<String>,
    pub reused: bool,
    /// A cache entry backs this connection (continuation is possible).
    pub cached: bool,
    pub connection_id: u64,
}

impl AcquiredConnection {
    /// Send the `response.create` request and return the event channel.
    #[cfg(test)]
    pub async fn send_request(
        &self,
        body: &Value,
        signal: Option<CancellationToken>,
    ) -> Result<mpsc::Receiver<WorkerEvent>, CodexStreamError> {
        let (events, _steer) = self.send_request_steerable(body, signal).await?;
        Ok(events)
    }

    /// Send the `response.create` request and return both the event channel and a
    /// live `response.steer` handle bound to this request.
    pub async fn send_request_steerable(
        &self,
        body: &Value,
        signal: Option<CancellationToken>,
    ) -> Result<(mpsc::Receiver<WorkerEvent>, ActiveWebSocketSteer), CodexStreamError> {
        if signal
            .as_ref()
            .is_some_and(tokio_util::sync::CancellationToken::is_cancelled)
        {
            return Err(CodexStreamError::Aborted);
        }
        let mut request = body.clone();
        request["type"] = Value::String("response.create".to_string());
        let (event_tx, event_rx) = mpsc::channel(64);
        let (steer_tx, steer_rx) = mpsc::unbounded_channel();
        self.worker
            .send(WorkerCommand::Send {
                body: request.to_string(),
                events: event_tx,
                signal,
                steer_rx: Some(steer_rx),
            })
            .await
            .map_err(|_| {
                // The worker (socket) is gone; in the TS the socket's close event would surface
                // with the 1006 close text.
                CodexStreamError::Transport(WebSocketTransportError::close(
                    WEBSOCKET_CLOSE_CODE_ABNORMAL,
                    WEBSOCKET_CONNECTION_ENDED_REASON,
                ))
            })?;
        Ok((event_rx, ActiveWebSocketSteer { tx: steer_tx }))
    }

    /// Ask the worker to close the socket.
    pub async fn close(&self) {
        let _ = self.worker.send(WorkerCommand::Close).await;
    }
}

/// Reuse the session's idle connection when possible, otherwise open a fresh connection (cached per
/// session).
pub async fn acquire_websocket(
    url: &str,
    headers: &[(String, String)],
    session_id: Option<&str>,
    signal: Option<CancellationToken>,
) -> Result<AcquiredConnection, CodexStreamError> {
    let Some(session_id) = session_id else {
        // No session: uncached one-shot connection, closed after the request.
        let (worker, connection_id) = spawn_connection_worker(url, headers, signal).await?;
        return Ok(AcquiredConnection {
            worker,
            session_id: None,
            reused: false,
            cached: false,
            connection_id,
        });
    };

    let cached_worker = {
        let mut state = session_state().lock().ok();
        match state
            .as_mut()
            .and_then(|state| state.connections.get_mut(session_id))
        {
            Some(entry) if !entry.busy => {
                entry.busy = true;
                entry.expiry_generation += 1;
                Some((entry.worker.clone(), entry.connection_id))
            }
            _ => None,
        }
    };
    if let Some((worker, connection_id)) = cached_worker {
        return Ok(AcquiredConnection {
            worker,
            session_id: Some(session_id.to_string()),
            reused: true,
            cached: true,
            connection_id,
        });
    }

    // Fresh connection: cache it for the session unless an entry is busy.
    let entry_busy = session_state().lock().is_ok_and(|state| {
        state
            .connections
            .get(session_id)
            .is_some_and(|entry| entry.busy)
    });
    let (worker, connection_id) = spawn_connection_worker(url, headers, signal).await?;

    let cached = if entry_busy {
        false
    } else {
        let Ok(mut state) = session_state().lock() else {
            return Ok(AcquiredConnection {
                worker,
                session_id: Some(session_id.to_string()),
                reused: false,
                cached: false,
                connection_id,
            });
        };
        state.connections.insert(
            session_id.to_string(),
            CachedConnection {
                worker: worker.clone(),
                busy: true,
                continuation: None,
                expiry_generation: 0,
                connection_id,
            },
        );
        true
    };

    Ok(AcquiredConnection {
        worker,
        session_id: Some(session_id.to_string()),
        reused: false,
        cached,
        connection_id,
    })
}

pub async fn release_connection(
    connection: AcquiredConnection,
    keep: bool,
    continuation: Option<ContinuationState>,
) {
    let session_id = connection.session_id.clone();
    let Some(session_id) = session_id else {
        // Uncached connections always close after the request.
        connection.close().await;
        return;
    };
    if !keep {
        close_websocket_sessions(Some(&session_id));
        return;
    }
    let matched = match session_state().lock() {
        Ok(mut state) => match state.connections.get_mut(&session_id) {
            Some(entry) if entry.connection_id == connection.connection_id => {
                entry.busy = false;
                entry.continuation = continuation;
                true
            }
            _ => false,
        },
        Err(_) => false,
    };
    if matched {
        schedule_session_websocket_expiry(&session_id);
    } else {
        connection.close().await;
    }
}

/// Compute the continuation delta (input items beyond the cached baseline) for an
/// otherwise-identical request body.
pub fn get_cached_websocket_input_delta(
    body: &Value,
    continuation: &ContinuationState,
) -> Option<Vec<Value>> {
    let strip = |value: &Value| -> Value {
        let mut stripped = value.clone();
        if let Some(map) = stripped.as_object_mut() {
            map.remove("input");
            map.remove("previous_response_id");
        }
        stripped
    };
    if strip(body) != strip(&continuation.last_request_body) {
        return None;
    }
    let current_input = body.get("input").and_then(Value::as_array).cloned()?;
    let last_input = continuation
        .last_request_body
        .get("input")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut baseline = last_input;
    baseline.extend(continuation.last_response_items.iter().cloned());
    if current_input.len() < baseline.len() {
        return None;
    }
    let prefix = &current_input[..baseline.len()];
    if prefix != baseline.as_slice() {
        return None;
    }
    Some(current_input[baseline.len()..].to_vec())
}

pub fn build_cached_websocket_request_body(
    continuation: Option<&ContinuationState>,
    body: &Value,
    connection_id: u64,
) -> Value {
    let Some(continuation) = continuation else {
        return body.clone();
    };
    // Continuations are anchored to the connection that produced the response; a different socket
    // cannot resolve their previous_response_id.
    if continuation.connection_id != connection_id {
        return body.clone();
    }
    let delta = get_cached_websocket_input_delta(body, continuation);
    match delta {
        Some(delta) if !continuation.last_response_id.is_empty() => {
            let mut request = body.clone();
            request["previous_response_id"] = json!(continuation.last_response_id);
            request["input"] = Value::Array(delta);
            request
        }
        _ => body.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn continuation(last_body: Value, items: Vec<Value>) -> ContinuationState {
        ContinuationState {
            last_request_body: last_body,
            last_response_id: "resp_1".to_string(),
            last_response_items: items,
            connection_id: 42,
        }
    }

    #[test]
    fn computes_input_delta_for_matching_bodies() {
        let base = json!({ "model": "gpt", "input": [ { "type": "a" } ] });
        let items = vec![json!({ "type": "assistant_item" })];
        let cont = continuation(base.clone(), items);
        let next = json!({
            "model": "gpt",
            "input": [ { "type": "a" }, { "type": "assistant_item" }, { "type": "new" } ],
        });
        let request = build_cached_websocket_request_body(Some(&cont), &next, 42);
        assert_eq!(request["previous_response_id"], "resp_1");
        assert_eq!(request["input"], json!([{ "type": "new" }]));

        // A changed non-input field or a diverged input prefix sends the full body.
        let other_model =
            json!({ "model": "other", "input": [ { "type": "a" }, { "type": "b" } ] });
        let cont = continuation(base.clone(), vec![]);
        let request = build_cached_websocket_request_body(Some(&cont), &other_model, 42);
        assert!(request.get("previous_response_id").is_none());
        assert_eq!(request["input"].as_array().unwrap().len(), 2);
        let diverged = json!({ "model": "gpt", "input": [ { "type": "a" }, { "type": "y" } ] });
        let cont = continuation(base, vec![json!({ "type": "x" })]);
        let request = build_cached_websocket_request_body(Some(&cont), &diverged, 42);
        assert!(request.get("previous_response_id").is_none());
    }

    #[test]
    fn rejects_continuation_from_other_connection() {
        let base = json!({ "model": "gpt", "input": [] });
        let cont = continuation(base.clone(), vec![]);
        let request = build_cached_websocket_request_body(Some(&cont), &base, 7);
        assert!(request.get("previous_response_id").is_none());
    }
}

/// Raw-socket WebSocket mocks for the transport tests: one connection, one scripted wire sequence
/// per scenario, pinning the TS-binary-verified texts and the diagnostic error surface in-crate.
#[cfg(test)]
mod ws_wire_tests {
    use super::*;
    use crate::providers::openai_codex_responses::errors::{
        WebSocketTransportError, WEBSOCKET_CLOSE_CODE_ABNORMAL,
    };
    use base64::Engine as _;
    use sha1::Digest as _;
    use std::time::Duration;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};

    const WS_GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
    const OP_TEXT: u8 = 0x1;
    const OP_CLOSE: u8 = 0x8;

    /// The scripted wire sequence the mock serves after the handshake request is read.
    enum MockAction {
        /// Answer the upgrade request with a plain HTTP error.
        RejectHttp(u16),
        /// Complete the 101 handshake with a wrong Sec-WebSocket-Accept.
        BadAcceptKey,
        /// Send a close frame with code + reason, then FIN.
        CloseCode { code: u16, reason: &'static str },
        /// Send a close frame with no status code, then FIN.
        CloseNoCode,
        /// Close the TCP connection without a close frame.
        Fin,
        /// Send a reserved data-opcode frame (0x3).
        ReservedDataOpcode,
        /// Send a reserved control-opcode frame (0xB).
        ReservedControlOpcode,
        /// Send a text frame with RSV1 set.
        RsvBits,
        /// Send a non-JSON text frame.
        InvalidJson,
    }

    async fn read_http_head(socket: &mut TcpStream) -> String {
        let mut buf: Vec<u8> = Vec::new();
        loop {
            let mut chunk = [0u8; 512];
            let read = socket.read(&mut chunk).await.expect("mock read");
            assert!(read > 0, "client closed before the request head");
            buf.extend_from_slice(&chunk[..read]);
            if buf.windows(4).any(|window| window == b"\r\n\r\n") {
                return String::from_utf8_lossy(&buf).to_string();
            }
        }
    }

    fn header_value(head: &str, name: &str) -> Option<String> {
        head.lines().find_map(|line| {
            let (key, value) = line.split_once(':')?;
            key.trim()
                .eq_ignore_ascii_case(name)
                .then(|| value.trim().to_string())
        })
    }

    fn ws_frame(opcode: u8, payload: &[u8]) -> Vec<u8> {
        let mut frame = vec![0x80 | opcode];
        assert!(payload.len() < 126, "mock frames are small");
        // The assert bounds the mock frame (< 126); the wire's small-frame length field is u8.
        #[allow(clippy::cast_possible_truncation)]
        frame.push(payload.len() as u8);
        frame.extend_from_slice(payload);
        frame
    }

    async fn spawn_ws_mock(action: MockAction) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("mock bind");
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.expect("mock accept");
            let head = read_http_head(&mut socket).await;
            let key = header_value(&head, "sec-websocket-key").expect("upgrade key");
            if let MockAction::RejectHttp(status) = action {
                let reason = http::StatusCode::from_u16(status)
                    .ok()
                    .and_then(|status| status.canonical_reason())
                    .unwrap_or("Error");
                socket
                    .write_all(
                        format!("HTTP/1.1 {status} {reason}\r\nContent-Length: 0\r\n\r\n")
                            .as_bytes(),
                    )
                    .await
                    .expect("mock write");
                socket.shutdown().await.ok();
                return;
            }
            let accept = if matches!(action, MockAction::BadAcceptKey) {
                "aW52YWxpZA==".to_string()
            } else {
                base64::engine::general_purpose::STANDARD
                    .encode(sha1::Sha1::digest(format!("{key}{WS_GUID}").as_bytes()))
            };
            socket
                .write_all(
                    format!(
                        "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n\r\n"
                    )
                    .as_bytes(),
                )
                .await
                .expect("mock write");
            // The client sends its response.create; give it time to arrive.
            tokio::time::sleep(Duration::from_millis(50)).await;
            match action {
                MockAction::CloseCode { code, reason } => {
                    let mut payload = code.to_be_bytes().to_vec();
                    payload.extend_from_slice(reason.as_bytes());
                    socket
                        .write_all(&ws_frame(OP_CLOSE, &payload))
                        .await
                        .unwrap();
                    socket.shutdown().await.ok();
                }
                MockAction::CloseNoCode => {
                    socket.write_all(&ws_frame(OP_CLOSE, &[])).await.unwrap();
                    socket.shutdown().await.ok();
                }
                MockAction::Fin => {
                    socket.shutdown().await.ok();
                }
                MockAction::ReservedDataOpcode => {
                    socket.write_all(&[0x83, 0x00]).await.unwrap();
                    socket.shutdown().await.ok();
                }
                MockAction::ReservedControlOpcode => {
                    socket.write_all(&[0x8B, 0x00]).await.unwrap();
                    socket.shutdown().await.ok();
                }
                MockAction::RsvBits => {
                    socket.write_all(&[0xC1, 0x00]).await.unwrap();
                    socket.shutdown().await.ok();
                }
                MockAction::InvalidJson => {
                    socket
                        .write_all(&ws_frame(OP_TEXT, b"not json"))
                        .await
                        .unwrap();
                    socket.shutdown().await.ok();
                }
                MockAction::RejectHttp(_) | MockAction::BadAcceptKey => {}
            }
            // Hold the socket so the failure reaches the client cleanly.
            tokio::time::sleep(Duration::from_millis(200)).await;
        });
        format!("ws://127.0.0.1:{port}/codex/responses")
    }

    /// Drive one acquire+send+read cycle and return the terminal transport error (the read loop
    /// surfaces it after the scripted wire sequence).
    async fn request_terminal_error(action: MockAction) -> CodexStreamError {
        let url = spawn_ws_mock(action).await;
        let connection = acquire_websocket(&url, &[], None, None)
            .await
            .expect("handshake succeeds");
        let mut events = connection
            .send_request(&serde_json::json!({ "model": "gpt" }), None)
            .await
            .expect("request sent");
        loop {
            match events.recv().await.expect("worker stays alive") {
                WorkerEvent::Event(_)
                | WorkerEvent::IntermediateCompleted(_)
                | WorkerEvent::SteerConsumed => {}
                WorkerEvent::Terminal(result) => return result.expect_err("scripted failure"),
            }
        }
    }

    /// Drive one acquire against a mock that fails before the handshake completes and return the
    /// connect-phase error.
    async fn acquire_connect_error(action: MockAction) -> WebSocketTransportError {
        let url = spawn_ws_mock(action).await;
        match acquire_websocket(&url, &[], None, None).await {
            Ok(_) => panic!("expected the connect phase to fail"),
            Err(CodexStreamError::Transport(error)) => error,
            Err(other) => panic!("expected a transport error, got {other}"),
        }
    }

    /// A closing or malformed server frame (reserved opcode, RSV bit) ends the request as a
    /// transport error carrying the close code the diagnostics record.
    #[tokio::test]
    async fn a_closing_or_malformed_frame_ends_the_request_with_its_close_code() {
        for (action, code) in [
            (
                MockAction::CloseCode {
                    code: WEBSOCKET_CLOSE_CODE_TOO_BIG,
                    reason: "",
                },
                1009,
            ),
            (
                MockAction::CloseCode {
                    code: 1011,
                    reason: "mock server reason",
                },
                1011,
            ),
            (MockAction::CloseNoCode, 1005),
            (MockAction::Fin, WEBSOCKET_CLOSE_CODE_ABNORMAL),
            (MockAction::ReservedDataOpcode, 1002),
            (MockAction::ReservedControlOpcode, 1002),
            (MockAction::RsvBits, 1011),
        ] {
            let error = request_terminal_error(action).await;
            let CodexStreamError::Transport(transport) = &error else {
                panic!("expected a transport error, got {error}");
            };
            assert_eq!(transport.close_code(), Some(code), "{transport}");
        }
    }

    /// A non-101 upgrade answer or a wrong `Sec-WebSocket-Accept` never opens the connection.
    #[tokio::test]
    async fn a_failed_handshake_never_connects() {
        for action in [
            MockAction::RejectHttp(401),
            MockAction::RejectHttp(500),
            MockAction::BadAcceptKey,
        ] {
            let error = acquire_connect_error(action).await;
            assert_eq!(error.close_code(), None, "{error}");
        }
    }

    /// An invalid JSON frame is a non-transport protocol error: thrown without the SSE fallback.
    #[tokio::test]
    async fn invalid_json_is_non_transport_error() {
        let error = request_terminal_error(MockAction::InvalidJson).await;
        assert!(error.is_non_transport_error(), "expected a protocol error");
        assert!(
            error
                .to_string()
                .starts_with("Invalid Codex WebSocket JSON: "),
            "unexpected text {error}"
        );
    }

    async fn spawn_ws_server<F, Fut>(handler: F) -> (String, tokio::task::JoinHandle<()>)
    where
        F: FnOnce(tokio_tungstenite::WebSocketStream<TcpStream>) -> Fut + Send + 'static,
        Fut: std::future::Future<Output = ()> + Send + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let task = tokio::spawn(async move {
            let (tcp, _) = listener.accept().await.expect("accept");
            let ws = tokio_tungstenite::accept_async(tcp)
                .await
                .expect("ws accept");
            handler(ws).await;
        });
        (format!("ws://127.0.0.1:{}/responses", addr.port()), task)
    }

    #[tokio::test]
    async fn mid_turn_steer_accepted_sends_frame_and_continues_response() {
        let (url, server) = spawn_ws_server(|mut ws| async move {
            let create = ws.next().await.expect("create").expect("frame");
            let create_json: Value = serde_json::from_str(&create.into_text().unwrap()).unwrap();
            assert_eq!(create_json["type"], "response.create");

            ws.send(Message::Text(
                json!({"type": "response.created", "response": {"id": "resp_1"}})
                    .to_string()
                    .into(),
            ))
            .await
            .unwrap();

            let steer = ws.next().await.expect("steer").expect("frame");
            let steer_json: Value = serde_json::from_str(&steer.into_text().unwrap()).unwrap();
            assert_eq!(
                steer_json,
                json!({
                    "type": "response.steer",
                    "previous_response_id": "resp_1",
                    "input": "pivot to rust"
                })
            );

            for ev in [
                json!({"type": "response.steer.accepted"}),
                json!({"type": "response.completed", "response": {"id": "resp_1", "status": "completed", "output": []}}),
                json!({"type": "response.created", "response": {"id": "resp_2"}}),
                json!({"type": "response.completed", "response": {"id": "resp_2", "status": "completed", "output": []}}),
            ] {
                ws.send(Message::Text(ev.to_string().into())).await.unwrap();
            }
        })
        .await;

        let conn = acquire_websocket(&url, &[], None, None).await.unwrap();
        let (mut events, steer) = conn
            .send_request_steerable(&json!({"model": "gpt-5"}), None)
            .await
            .unwrap();

        // Wait for resp_1 created, then steer mid-turn.
        let Some(WorkerEvent::Event(created)) = events.recv().await else {
            panic!("expected response.created");
        };
        assert_eq!(created["response"]["id"], "resp_1");

        let steer_fut = tokio::spawn(async move { steer.steer("pivot to rust".into()).await });

        let mut saw_intermediate = false;
        let mut saw_consumed = false;
        let mut final_id = None;
        while let Some(ev) = events.recv().await {
            match ev {
                WorkerEvent::IntermediateCompleted(v) => {
                    assert_eq!(v["response"]["id"], "resp_1");
                    saw_intermediate = true;
                }
                WorkerEvent::SteerConsumed => saw_consumed = true,
                WorkerEvent::Event(v) if v["type"] == "response.completed" => {
                    final_id = v["response"]["id"].as_str().map(str::to_string);
                }
                WorkerEvent::Event(_) => {}
                WorkerEvent::Terminal(res) => {
                    res.expect("terminal ok");
                    break;
                }
            }
        }

        assert!(saw_intermediate);
        assert!(saw_consumed);
        assert_eq!(final_id.as_deref(), Some("resp_2"));
        assert_eq!(steer_fut.await.unwrap(), SteerResult::Consumed);
        server.await.unwrap();
    }

    #[tokio::test]
    async fn early_steer_buffers_until_response_created() {
        let (url, server) = spawn_ws_server(|mut ws| async move {
            let _create = ws.next().await.expect("create").expect("frame");
            tokio::time::sleep(std::time::Duration::from_millis(25)).await;
            ws.send(Message::Text(
                json!({"type": "response.created", "response": {"id": "resp_early"}})
                    .to_string()
                    .into(),
            ))
            .await
            .unwrap();

            let steer = ws.next().await.expect("steer").expect("frame");
            let steer_json: Value = serde_json::from_str(&steer.into_text().unwrap()).unwrap();
            assert_eq!(steer_json["previous_response_id"], "resp_early");
            assert_eq!(steer_json["input"], "early nudge");

            for ev in [
                json!({"type": "response.steer.accepted"}),
                json!({"type": "response.completed", "response": {"id": "resp_early", "status": "completed", "output": []}}),
                json!({"type": "response.created", "response": {"id": "resp_early_2"}}),
                json!({"type": "response.completed", "response": {"id": "resp_early_2", "status": "completed", "output": []}}),
            ] {
                ws.send(Message::Text(ev.to_string().into())).await.unwrap();
            }
        })
        .await;

        let conn = acquire_websocket(&url, &[], None, None).await.unwrap();
        let (mut events, steer) = conn
            .send_request_steerable(&json!({"model": "gpt-5"}), None)
            .await
            .unwrap();

        let steer_fut = tokio::spawn(async move { steer.steer("early nudge".into()).await });
        while let Some(ev) = events.recv().await {
            if let WorkerEvent::Terminal(res) = ev {
                res.expect("terminal ok");
                break;
            }
        }
        assert_eq!(steer_fut.await.unwrap(), SteerResult::Consumed);
        server.await.unwrap();
    }

    #[tokio::test]
    async fn steer_rejected_falls_back_and_completes_current_response() {
        let (url, server) = spawn_ws_server(|mut ws| async move {
            let _create = ws.next().await.expect("create").expect("frame");
            ws.send(Message::Text(
                json!({"type": "response.created", "response": {"id": "resp_rej"}})
                    .to_string()
                    .into(),
            ))
            .await
            .unwrap();
            let _steer = ws.next().await.expect("steer").expect("frame");
            for ev in [
                json!({"type": "response.completed", "response": {"id": "resp_rej", "status": "completed", "output": []}}),
                json!({"type": "response.steer.failed"}),
            ] {
                ws.send(Message::Text(ev.to_string().into())).await.unwrap();
            }
        })
        .await;

        let conn = acquire_websocket(&url, &[], None, None).await.unwrap();
        let (mut events, steer) = conn
            .send_request_steerable(&json!({"model": "gpt-5"}), None)
            .await
            .unwrap();
        let _ = events.recv().await; // response.created

        let steer_fut = tokio::spawn(async move { steer.steer("too late".into()).await });
        let mut saw_completed = false;
        while let Some(ev) = events.recv().await {
            match ev {
                WorkerEvent::Event(v) if v["type"] == "response.completed" => saw_completed = true,
                WorkerEvent::Event(_)
                | WorkerEvent::IntermediateCompleted(_)
                | WorkerEvent::SteerConsumed => {}
                WorkerEvent::Terminal(res) => {
                    res.expect("terminal ok");
                    break;
                }
            }
        }
        assert!(saw_completed);
        assert_eq!(steer_fut.await.unwrap(), SteerResult::Fallback);
        server.await.unwrap();
    }

    #[tokio::test]
    async fn response_ending_in_tool_call_falls_back_without_waiting_for_continuation() {
        let (url, server) = spawn_ws_server(|mut ws| async move {
            let _create = ws.next().await.expect("create").expect("frame");
            ws.send(Message::Text(
                json!({"type": "response.created", "response": {"id": "resp_tool"}})
                    .to_string()
                    .into(),
            ))
            .await
            .unwrap();
            let _steer = ws.next().await.expect("steer").expect("frame");
            for ev in [
                json!({"type": "response.steer.accepted"}),
                json!({"type": "response.output_item.done", "item": {"type": "function_call", "name": "bash", "call_id": "call_1", "arguments": "{}"}}),
                json!({"type": "response.completed", "response": {"id": "resp_tool", "status": "completed", "output": [{"type": "function_call"}]}}),
            ] {
                ws.send(Message::Text(ev.to_string().into())).await.unwrap();
            }
        })
        .await;

        let conn = acquire_websocket(&url, &[], None, None).await.unwrap();
        let (mut events, steer) = conn
            .send_request_steerable(&json!({"model": "gpt-5"}), None)
            .await
            .unwrap();
        let _ = events.recv().await; // response.created

        let steer_fut = tokio::spawn(async move { steer.steer("after tool".into()).await });
        while let Some(ev) = events.recv().await {
            if let WorkerEvent::Terminal(res) = ev {
                res.expect("terminal ok");
                break;
            }
        }
        assert_eq!(steer_fut.await.unwrap(), SteerResult::Fallback);
        server.await.unwrap();
    }
}
