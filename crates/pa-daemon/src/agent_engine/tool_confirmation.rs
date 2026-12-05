//! Interactive human-in-the-loop confirmation host for daemon sessions.
//!
//! Bridges `pa-core`'s [`ToolConfirmationHost`] seam with the daemon session
//! event stream (`tool_confirmation_request` / `tool_confirmation_resolved`)
//! and the client-issued `resolve_tool_confirmation` command.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use anyhow::anyhow;
use pa_core::session_engine::interventions::{
    ToolConfirmationFuture, ToolConfirmationHost, ToolConfirmationPrompt,
};
use pa_types::daemon::{
    ToolConfirmationDecision, ToolConfirmationRequestEvent, ToolConfirmationResolvedEvent,
    TOOL_CONFIRMATION_REQUEST_EVENT_TYPE, TOOL_CONFIRMATION_RESOLVED_EVENT_TYPE,
};
use serde_json::{json, Value};
use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;

/// Session-event sink used by [`DaemonToolConfirmationHost`] to broadcast
/// `tool_confirmation_request` and `tool_confirmation_resolved` events.
pub type ToolConfirmationEventEmit = Arc<dyn Fn(Value) + Send + Sync>;

/// Pending confirmation requests keyed by opaque `request_id`.
type PendingMap = HashMap<String, oneshot::Sender<ToolConfirmationDecision>>;

/// Daemon-backed [`ToolConfirmationHost`] that emits session events and awaits
/// `resolve_tool_confirmation` responses from an attached client.
pub struct DaemonToolConfirmationHost {
    emit: ToolConfirmationEventEmit,
    pending: Arc<Mutex<PendingMap>>,
}

impl DaemonToolConfirmationHost {
    /// Construct a host that broadcasts confirmation lifecycle events through `emit`.
    #[must_use]
    pub fn new(emit: ToolConfirmationEventEmit) -> Self {
        Self {
            emit,
            pending: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    /// Resolve a pending confirmation request by `request_id`.
    ///
    /// # Errors
    ///
    /// Returns an error if no request with `request_id` is currently pending or
    /// if the waiting turn has already been cancelled.
    pub fn resolve(
        &self,
        request_id: &str,
        decision: ToolConfirmationDecision,
    ) -> anyhow::Result<()> {
        let sender = self
            .pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(request_id)
            .ok_or_else(|| {
                anyhow!("No pending tool confirmation request with id \"{request_id}\"")
            })?;
        sender.send(decision).map_err(|_| {
            anyhow!("Tool confirmation request \"{request_id}\" is no longer pending")
        })?;
        emit_resolved(&self.emit, request_id, decision);
        Ok(())
    }
}

impl ToolConfirmationHost for DaemonToolConfirmationHost {
    fn confirm(
        &self,
        prompt: ToolConfirmationPrompt,
        cancel: CancellationToken,
    ) -> ToolConfirmationFuture<'_> {
        let request_id = uuid::Uuid::new_v4().to_string();
        let (tx, rx) = oneshot::channel();
        self.pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(request_id.clone(), tx);

        let request_event = ToolConfirmationRequestEvent {
            request_id: request_id.clone(),
            tool_call_id: prompt.tool_call_id,
            tool_name: prompt.tool_name,
            summary: prompt.summary,
            risk_reason: prompt.risk_reason,
            confidence: prompt.confidence,
            options: vec![
                "approve_once".to_string(),
                "approve_session".to_string(),
                "deny".to_string(),
            ],
        };
        emit_request(&self.emit, &request_event);

        let pending = Arc::clone(&self.pending);
        let emit = Arc::clone(&self.emit);

        Box::pin(async move {
            let guard = PendingCleanupGuard {
                request_id: request_id.clone(),
                pending: Arc::clone(&pending),
                emit: Arc::clone(&emit),
            };
            let decision = tokio::select! {
                () = cancel.cancelled() => ToolConfirmationDecision::Deny,
                result = rx => result.unwrap_or(ToolConfirmationDecision::Deny),
            };
            drop(guard);
            Ok(decision)
        })
    }
}

/// Ensures an unsettled pending entry is removed and broadcasts a terminal
/// `deny` resolution if the confirmation is cancelled or dropped before
/// [`DaemonToolConfirmationHost::resolve`] claims it.
struct PendingCleanupGuard {
    request_id: String,
    pending: Arc<Mutex<PendingMap>>,
    emit: ToolConfirmationEventEmit,
}

impl Drop for PendingCleanupGuard {
    fn drop(&mut self) {
        let removed = self
            .pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&self.request_id);
        if removed.is_some() {
            emit_resolved(&self.emit, &self.request_id, ToolConfirmationDecision::Deny);
        }
    }
}

fn emit_request(emit: &ToolConfirmationEventEmit, event: &ToolConfirmationRequestEvent) {
    let mut payload = serde_json::to_value(event).unwrap_or_else(|_| json!({}));
    if let Some(obj) = payload.as_object_mut() {
        obj.insert(
            "type".to_string(),
            Value::String(TOOL_CONFIRMATION_REQUEST_EVENT_TYPE.to_string()),
        );
    }
    emit(payload);
}

fn emit_resolved(
    emit: &ToolConfirmationEventEmit,
    request_id: &str,
    decision: ToolConfirmationDecision,
) {
    let event = ToolConfirmationResolvedEvent {
        request_id: request_id.to_string(),
        decision,
    };
    let mut payload = serde_json::to_value(&event).unwrap_or_else(|_| json!({}));
    if let Some(obj) = payload.as_object_mut() {
        obj.insert(
            "type".to_string(),
            Value::String(TOOL_CONFIRMATION_RESOLVED_EVENT_TYPE.to_string()),
        );
    }
    emit(payload);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_prompt() -> ToolConfirmationPrompt {
        ToolConfirmationPrompt {
            tool_call_id: "call-1".to_string(),
            tool_name: "bash".to_string(),
            summary: "bash(rm -rf /tmp/demo)".to_string(),
            risk_reason: "medium-risk tool call requires confirmation".to_string(),
            confidence: 0.72,
        }
    }

    #[tokio::test]
    async fn confirm_emits_request_resolves_and_rejects_unknown_or_duplicate_ids() {
        let events: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let notify = Arc::new(tokio::sync::Notify::new());
        let sink_events = Arc::clone(&events);
        let sink_notify = Arc::clone(&notify);
        let host = Arc::new(DaemonToolConfirmationHost::new(Arc::new(move |event| {
            sink_events.lock().unwrap().push(event);
            sink_notify.notify_one();
        })));

        // Unknown request id fails clearly.
        let unknown_err = host
            .resolve("missing-id", ToolConfirmationDecision::ApproveOnce)
            .expect_err("unknown id must fail");
        assert!(unknown_err.to_string().contains("missing-id"));

        let cancel = CancellationToken::new();
        let host_for_task = Arc::clone(&host);
        let task =
            tokio::spawn(async move { host_for_task.confirm(sample_prompt(), cancel).await });

        notify.notified().await;
        let request_id = {
            let captured = events.lock().unwrap();
            assert_eq!(captured.len(), 1);
            assert_eq!(captured[0]["type"], TOOL_CONFIRMATION_REQUEST_EVENT_TYPE);
            assert_eq!(captured[0]["toolCallId"], "call-1");
            assert_eq!(captured[0]["toolName"], "bash");
            assert_eq!(
                captured[0]["options"],
                json!(["approve_once", "approve_session", "deny"])
            );
            captured[0]["requestId"]
                .as_str()
                .expect("requestId string")
                .to_string()
        };

        host.resolve(&request_id, ToolConfirmationDecision::ApproveSession)
            .expect("resolve pending request");
        // Second resolve on the same id fails clearly.
        assert!(host
            .resolve(&request_id, ToolConfirmationDecision::Deny)
            .is_err());

        let decision = task.await.expect("join confirm").expect("confirm ok");
        assert_eq!(decision, ToolConfirmationDecision::ApproveSession);

        let captured = events.lock().unwrap();
        assert_eq!(captured.len(), 2);
        assert_eq!(captured[1]["type"], TOOL_CONFIRMATION_RESOLVED_EVENT_TYPE);
        assert_eq!(captured[1]["requestId"], request_id);
        assert_eq!(captured[1]["decision"], "approve_session");
    }

    #[tokio::test]
    async fn cancelled_confirm_fails_closed_clears_pending_and_emits_denied_resolution() {
        let events: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let notify = Arc::new(tokio::sync::Notify::new());
        let sink_events = Arc::clone(&events);
        let sink_notify = Arc::clone(&notify);
        let host = Arc::new(DaemonToolConfirmationHost::new(Arc::new(move |event| {
            sink_events.lock().unwrap().push(event);
            sink_notify.notify_one();
        })));

        let cancel = CancellationToken::new();
        let cancel_clone = cancel.clone();
        let host_for_task = Arc::clone(&host);
        let task =
            tokio::spawn(async move { host_for_task.confirm(sample_prompt(), cancel_clone).await });

        notify.notified().await;
        let request_id = events.lock().unwrap()[0]["requestId"]
            .as_str()
            .expect("requestId")
            .to_string();

        cancel.cancel();
        let decision = task.await.expect("join confirm").expect("confirm ok");
        assert_eq!(decision, ToolConfirmationDecision::Deny);

        // Pending map was cleaned up, so a late resolve is rejected.
        assert!(host
            .resolve(&request_id, ToolConfirmationDecision::ApproveOnce)
            .is_err());

        let captured = events.lock().unwrap();
        assert_eq!(captured.len(), 2);
        assert_eq!(captured[1]["type"], TOOL_CONFIRMATION_RESOLVED_EVENT_TYPE);
        assert_eq!(captured[1]["requestId"], request_id);
        assert_eq!(captured[1]["decision"], "deny");
    }
}
