//! Inline (daemonless) RLM subagents for the print runtime: the
//! in-process child-session host over a tree of session nodes, the
//! agent-messaging controller for that tree, the quiescence drive that
//! holds a print run open until every admitted descendant settles, and
//! the exit disposal. TS parity is `_createInlineRlmSubagentRuntime` +
//! `waitForRlmQuiescence` minus the #2270 bug (print must wait for RLM
//! quiescence, not just headless idle).

use std::sync::{Arc, OnceLock, Weak};
use std::time::Duration;

use pa_core::session_engine::agent_messaging::{
    create_agent_session_message_id, create_agent_session_message_prompt,
    create_agent_session_message_row, AgentFamilyMember, AgentFamilyRelationship,
    AgentMessageController, AgentMessageDeliveryStatus, AgentMessagePromptPayload,
    AgentMessageReceipt, AgentMessageSendInput, AgentSessionMessageRowPayload,
};
use pa_core::session_engine::engine::SessionEngine;
use pa_core::session_engine::goal_boundary::custom_message_to_loop_row;
use pa_core::session_engine::provider_adapter::model_thinking_level;
use pa_core::session_engine::rlm_host::{
    resolve_rlm_max_depth, rlm_child_session_dir, rlm_create_session_daemonless_error,
    rlm_depth_limit_error, spawn_name_unavailable_error, RlmChildResult, RlmCreateSessionHandle,
    RlmCreateSessionRequest, RlmDeleteSubagentResult, RlmHostFuture, RlmSpawnHandle, RlmSpawnKind,
    RlmSpawnRequest, RlmSubagentEntry, RlmSubagentHost,
};

use pa_core::session_engine::rlm_notices::{
    create_rlm_child_failure_message, create_rlm_child_terminal_notice, RlmChildTerminalNotice,
};
use pa_daemon::rlm_child_model::{cap_text, compact_rlm_text, ANSWER_TEXT_MAX_CHARS};
use pa_types::ai::Model;
use pa_types::session::CustomMessage;
use serde_json::{json, Value};
use tokio::sync::{Mutex, Notify};

use crate::print_auto_retry::{PrintAutoRetry, PrintRetryCancel};
use crate::print_boundary::TurnBoundary;
use crate::print_runtime::{ChildEngineOverrides, ChildLane, FauxChildQueue, HeadlessEmbedding};

/// Everything a spawned child inherits from the print invocation: the
/// invocation's own config (cwd, agent dir, prompt/skill paths) and the
/// parsed faux script when the run is scripted. A child spawned with a
/// `cwd` gets a copy carrying that cwd.
pub(crate) struct PrintRecipe {
    pub options: crate::mode::RunOptions,
    pub faux: Option<Value>,
}

/// One inline session in the print process: the root print session or a
/// spawned child. The node tree is the one ownership graph behind the
/// host, the messaging controller, and the quiescence drive.
pub(crate) struct InlineSessionNode {
    /// The durable session id (family addressing, the artifacts tree).
    pub(crate) session_id: String,
    pub(crate) session_file: Option<String>,
    /// Shared ephemeral swarm board path for `--no-session` inline trees.
    pub(crate) board_path: Option<std::path::PathBuf>,
    /// The session's directory (the spawn handle and roster rows carry it).
    pub(crate) session_dir: String,
    /// The recorded session name (children: the spawn name).
    session_name: std::sync::Mutex<Option<String>>,
    /// Serializes same-parent spawn admissions (the name check through
    /// the children push); host requests run as detached tasks.
    spawn_gate: tokio::sync::Mutex<()>,
    /// Serializes message admission with disposal; never held across an await.
    delivery_gate: std::sync::Mutex<()>,
    pub(crate) depth: u32,
    pub(crate) max_depth: u32,
    /// The session's model selector (`provider/id`), inherited by children.
    model_selector: std::sync::Mutex<Option<String>>,
    /// The session's effective thinking level, inherited by children.
    thinking: std::sync::Mutex<Option<pa_types::ai::ModelThinkingLevel>>,
    /// The session's delegation effort; children inherit it stepped down.
    subagent_effort: std::sync::Mutex<Option<pa_types::ai::SubagentEffort>>,
    pub(crate) parent: Option<Weak<InlineSessionNode>>,
    pub(crate) children: Mutex<Vec<Arc<InlineChild>>>,
    /// The session's engine, set right after the build (the host is
    /// passed into the engine config before the engine exists).
    engine: OnceLock<Weak<SessionEngine>>,
    /// For Decision API children, incoming `agent_message` requests queue here
    /// instead of on a `SessionEngine`.
    decision_inbox: OnceLock<InlineDecisionInbox>,
    /// Receipt callbacks must finish before the print tree can report quiescence.
    pending_receipts: std::sync::atomic::AtomicUsize,
    late_receipt_error: std::sync::Mutex<Option<String>>,
    /// Fired on every event the quiescence drive waits for: a delivered
    /// message, a child's settle, a re-run, a disposal.
    pub(crate) activity: Notify,
    pub(crate) recipe: Arc<PrintRecipe>,
    /// Set by `rlm.delete_subagent` and the exit disposal: the drive
    /// loops and the driver task observe it and stop.
    disposed: std::sync::atomic::AtomicBool,
}

impl InlineSessionNode {
    /// The live parent node, when this node is a spawned child.
    fn parent_node(&self) -> Option<Arc<InlineSessionNode>> {
        self.parent.as_ref().and_then(Weak::upgrade)
    }

    pub(crate) fn is_disposed(&self) -> bool {
        self.disposed.load(std::sync::atomic::Ordering::SeqCst)
    }

    pub(crate) fn session_name(&self) -> Option<String> {
        self.session_name.lock().unwrap().clone()
    }

    /// The endpoint block a delivered row's `from`/`target` fields carry.
    fn endpoint(&self) -> Value {
        let mut endpoint = json!({
            "activeSessionId": self.session_id,
            "sessionId": self.session_id,
        });
        if let Some(name) = self.session_name() {
            endpoint["sessionName"] = json!(name);
        }
        endpoint
    }

    /// The session's own name for prompts (the recorded name, else the id).
    fn sender_name(&self) -> String {
        self.session_name()
            .unwrap_or_else(|| self.session_id.clone())
    }

    /// Resolve one direct child by every selector the roster exposes.
    async fn find_child(&self, target: &str) -> Result<Arc<InlineChild>, String> {
        let children: Vec<Arc<InlineChild>> = self.children.lock().await.clone();
        let mut matches = Vec::new();
        for child in &children {
            let name = child.node.session_name();
            if child.rlm_child_id == target
                || child.node.session_id == target
                || name.as_deref() == Some(target)
            {
                matches.push(Arc::clone(child));
            }
        }
        match matches.len() {
            0 => Err(format!(
                "No direct RLM child matches \"{target}\" in the current parent session"
            )),
            1 => Ok(matches.into_iter().next().expect("one match")),
            _ => Err(format!(
                "RLM child selector \"{target}\" is ambiguous in the current parent session"
            )),
        }
    }
}

/// Incoming request channel and in-flight counter for an inline Decision child.
struct InlineDecisionInbox {
    tx: tokio::sync::mpsc::UnboundedSender<String>,
    in_flight: Arc<std::sync::atomic::AtomicUsize>,
}

/// Lightweight in-process runtime for a `kind="decision"` child (no tools, no kernel).
struct InlineDecisionChild {
    resolved: pa_core::session_engine::decision_api::ResolvedDecisionModel,
    cancel: tokio_util::sync::CancellationToken,
    in_flight: Arc<std::sync::atomic::AtomicUsize>,
}

/// Execution backend for one spawned inline child.
enum InlineChildRuntime {
    Agent {
        engine: Arc<SessionEngine>,
        model: Box<Model>,
        api_key: Option<String>,
        /// The child's retry-backoff cancel: disposal trips it, so a backoff
        /// never outlives the child.
        retry_cancel: Arc<PrintRetryCancel>,
    },
    Decision(Arc<InlineDecisionChild>),
}

/// One spawned child: its node, runtime backend, driver task, and live state.
pub(crate) struct InlineChild {
    pub(crate) rlm_child_id: String,
    /// A factory state's child: the factory reads its settle through
    /// collect, so no terminal notice reaches the parent.
    factory: bool,
    pub(crate) node: Arc<InlineSessionNode>,
    runtime: InlineChildRuntime,
    driver: Mutex<Option<tokio::task::JoinHandle<()>>>,
    state: Mutex<InlineChildState>,
}

struct InlineChildState {
    /// `running` | `done` | `error` | `cancelled`.
    status: &'static str,
    settled: bool,
    /// The full final-answer text, bounded by [`ANSWER_TEXT_MAX_CHARS`].
    answer_text: Option<String>,
    error: Option<String>,
    started_at_ms: u64,
    /// When the run settled: a settled child's duration stops here.
    settled_at_ms: Option<u64>,
    /// An agent message to the parent arrived since the task was
    /// admitted; the no-reply terminal notice is withheld once set.
    replied_since_task: bool,
}

/// The print root's node: the max-depth bound resolves here (chat
/// override > global setting > env > default — the print root inherits
/// nothing).
pub(crate) fn root_node(
    options: &crate::mode::RunOptions,
    session_manager: &pa_core::session::manager::SessionManager,
    faux: Option<Value>,
) -> Arc<InlineSessionNode> {
    let (max_depth, _) = resolve_rlm_max_depth(
        session_manager
            .get_session_file()
            .map(|path| path.display().to_string())
            .as_deref(),
        /*inherited*/ None,
        &options.config.cwd,
        &options.config.agent_dir,
    );
    let session_id = session_manager.get_session_id().to_string();
    let session_file = session_manager
        .get_session_file()
        .map(|path| path.display().to_string());
    let board_path = session_file
        .is_none()
        .then(|| pa_core::session_engine::swarm_board::ephemeral_swarm_board_path(&session_id));
    Arc::new(InlineSessionNode {
        session_id,
        session_file,
        board_path,
        session_dir: session_manager.get_session_dir().display().to_string(),
        session_name: std::sync::Mutex::new(None),
        spawn_gate: tokio::sync::Mutex::new(()),
        delivery_gate: std::sync::Mutex::new(()),
        depth: 0,
        max_depth: u32::try_from(max_depth).unwrap_or(u32::MAX),
        model_selector: std::sync::Mutex::new(None),
        thinking: std::sync::Mutex::new(None),
        subagent_effort: std::sync::Mutex::new(crate::print_runtime::resolve_subagent_effort(
            &options.config,
        )),
        parent: None,
        children: Mutex::new(Vec::new()),
        engine: OnceLock::new(),
        decision_inbox: OnceLock::new(),
        pending_receipts: std::sync::atomic::AtomicUsize::new(0),
        late_receipt_error: std::sync::Mutex::new(None),
        activity: Notify::new(),
        recipe: Arc::new(PrintRecipe {
            options: options.clone(),
            faux,
        }),
        disposed: std::sync::atomic::AtomicBool::new(false),
    })
}

/// Publish the built engine onto its node: the host and the messaging
/// controller reach the session through this weak edge.
pub(crate) async fn adopt_built_engine(
    node: &Arc<InlineSessionNode>,
    engine: &Arc<SessionEngine>,
    model: &Model,
) {
    let _ = node.engine.set(Arc::downgrade(engine));
    *node.model_selector.lock().unwrap() = Some(format!("{}/{}", model.provider, model.id));
    let level = engine.session.agent().state().await.thinking_level;
    *node.thinking.lock().unwrap() = Some(model_thinking_level(level));
}

/// The inline host and the agent-message handlers one engine build wires
/// over its node (the root and every child get both).
pub(crate) fn inline_subagent_wiring(
    node: &Arc<InlineSessionNode>,
) -> (
    Arc<dyn RlmSubagentHost>,
    pa_core::kernel::shared::HostRequestHandlers,
) {
    let mut handlers = pa_core::kernel::shared::HostRequestHandlers::default();
    pa_core::session_engine::agent_messaging::register_agent_message_host_handlers(
        std::sync::Arc::new(InlineMessages(Arc::clone(node))),
        &mut handlers,
    );
    (Arc::new(InlineHost(Arc::clone(node))), handlers)
}

/// The late fire-and-forget `agent_message.send` receipt sink: the
/// receipt records through the node's adopted engine (the engine is
/// published by `adopt_built_engine` right after the build).
pub(crate) fn late_sent_agent_message_sink(
    node: &Arc<InlineSessionNode>,
) -> pa_core::LateSentAgentMessageHandler {
    let node = Arc::clone(node);
    Arc::new(move |tool_call_id, message| {
        // Account on the whole ancestor chain before spawning: even a previously
        // settled child may receive a late callback while the root is parking.
        let mut pending_nodes = Vec::new();
        let mut current = Some(Arc::clone(&node));
        while let Some(current_node) = current {
            current_node
                .pending_receipts
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            // Admission must wake an already armed zero-count quiescence scan;
            // waiting only for completion leaves a window for false success.
            current_node.activity.notify_waiters();
            current = current_node.parent_node();
            pending_nodes.push(current_node);
        }
        let node = Arc::clone(&node);
        let tool_call_id = tool_call_id.to_string();
        tokio::spawn(async move {
            let failure = record_late_sent_receipt(node, tool_call_id, message)
                .await
                .err()
                .map(|error| format!("{error:#}"));
            for pending_node in pending_nodes {
                if let Some(error) = &failure {
                    *pending_node.late_receipt_error.lock().unwrap() = Some(error.clone());
                }
                pending_node
                    .pending_receipts
                    .fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
                pending_node.activity.notify_waiters();
            }
        });
    })
}

/// Record one late receipt through the node's adopted engine; the sync
/// sink spawns this, but correctness no longer depends on its timing.
async fn record_late_sent_receipt(
    node: Arc<InlineSessionNode>,
    tool_call_id: String,
    message: pa_core::kernel::shared::KernelSentAgentMessage,
) -> anyhow::Result<()> {
    let Some(engine) = node.engine.get().and_then(Weak::upgrade) else {
        anyhow::bail!("late receipt arrived without a live print session engine");
    };
    engine
        .record_late_sent_agent_message(&tool_call_id, message)
        .await
}

// The quiescence drive

/// Whether one child has live work (TS `child.isSessionActive`): not
/// settled, or a delivered row waiting in its lane, or a turn
/// streaming. (Live backgrounded cells are a child's own-drive hold,
/// via [`has_unsettled_rlm_work`]'s engine arm — a child never settles
/// while one of its cells is still running in the background, so it
/// needs no arm here. A lingering background `bash()` handle is not
/// live work: neither the root nor a child stays open for a detached
/// process the model left behind.)
/// The quiescence predicate, the collect wait, and the roster rows all
/// read this one fact — never a second bookkeeping writer — so a
/// follow-up delivered to a settled child reads unsettled until its
/// driver re-admits the run. A disposed child keeps no live work: its
/// terminal verdict stands.
async fn child_is_unsettled(child: &Arc<InlineChild>) -> bool {
    if child.node.is_disposed() {
        return false;
    }
    if child
        .node
        .pending_receipts
        .load(std::sync::atomic::Ordering::SeqCst)
        > 0
        || !child.state.lock().await.settled
    {
        return true;
    }
    match &child.runtime {
        InlineChildRuntime::Agent { engine, .. } => {
            let agent = engine.session.agent();
            agent.has_queued_messages() || agent.state().await.is_streaming
        }
        InlineChildRuntime::Decision(decision) => {
            decision.in_flight.load(std::sync::atomic::Ordering::SeqCst) > 0
        }
    }
}

/// Whether inline subagent work is unsettled (TS
/// `_hasUnsettledRlmQuiescenceWork`): a running child, a delivered row
/// waiting in a child's lane, or a row queued on the root's own agent,
/// plus live backgrounded cells on either (a detached cell's terminal
/// notice must still drain). Live background `bash()` handles do NOT
/// hold the run: the daemon lane's headless barrier never waits for
/// them (TS `--print` exits before the background command), so a
/// lingering daemon the model left behind must not keep `-p` open —
/// its completion still steers a row while other unsettled work holds
/// the run, and the exit teardown reaps the process group.
/// The goal/autonomous continuation gates and the drive's return read
/// this one predicate: the live session state — not a bookkeeping flag
/// alone — is the fact (TS `child.isSessionActive`).
pub(crate) async fn has_unsettled_rlm_work(node: &Arc<InlineSessionNode>) -> bool {
    if node
        .pending_receipts
        .load(std::sync::atomic::Ordering::SeqCst)
        > 0
    {
        return true;
    }
    for child in node.children.lock().await.iter() {
        if child_is_unsettled(child).await {
            return true;
        }
    }
    node.engine
        .get()
        .and_then(Weak::upgrade)
        .is_some_and(|engine| {
            engine.session.agent().has_queued_messages()
                || engine.has_background_cells()
                || engine.has_awaited_bash_snapshots()
        })
}

/// Drive one inline session to quiescence: drain delivered messages as
/// turns (through the print turn-boundary pair), wait out unsettled
/// descendants, and return once the session is idle with an empty queue
/// and a settled subtree — `true` when any turn drained (the drive loop
/// re-enters the boundary so the turns it armed drain).
pub(crate) async fn drive_to_quiescence(
    node: &Arc<InlineSessionNode>,
    engine: &Arc<SessionEngine>,
    boundary: &mut TurnBoundary,
    model: &Model,
    api_key: Option<String>,
) -> Result<bool, String> {
    let mut drained = false;
    loop {
        if node.is_disposed() {
            return Ok(drained);
        }
        // The wake registers before the checks (the enable-then-check
        // pattern): a settle or delivery that lands mid-scan still wakes
        // the parked drive; `notify_waiters` is the one event source.
        let notified = node.activity.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        if let Some(error) = node.late_receipt_error.lock().unwrap().clone() {
            return Err(error);
        }
        let agent = engine.session.agent();
        let streaming = agent.state().await.is_streaming;
        if !streaming && agent.has_queued_messages() {
            boundary
                .run_pre_turn(engine, model, api_key.clone())
                .await?;
            boundary
                .auto_retry()
                .run_turn(
                    engine,
                    crate::print_auto_retry::TurnAdmission::Queued,
                    boundary.retry_cancel(),
                )
                .await
                .map_err(|error| format!("{error:#}"))?;
            // A Ctrl-C that cancelled a retry backoff ends the drive: the
            // caller stops on the same cancel.
            if boundary.retry_cancel().is_cancelled() {
                return Ok(true);
            }
            boundary
                .run_at_settled_turn(engine, model, api_key.clone())
                .await?;
            drained = true;
            continue;
        }
        if !streaming && !has_unsettled_rlm_work(node).await {
            // A settle that landed mid-scan fires the armed wake: poll
            // it once instead of returning a false quiescence (the zero
            // timeout is the one non-blocking poll).
            if tokio::time::timeout(std::time::Duration::ZERO, notified.as_mut())
                .await
                .is_ok()
            {
                continue;
            }
            return Ok(drained);
        }
        notified.await;
    }
}

/// One child's driver task: run its task to quiescence, settle it, then
/// keep listening — a settled child re-runs on a later message until it
/// is disposed or deleted (TS `child.isSessionActive`).
async fn drive_child(child: Arc<InlineChild>) {
    let InlineChildRuntime::Agent {
        engine,
        model,
        api_key,
        retry_cancel,
    } = &child.runtime
    else {
        return;
    };
    // The child's turns retry transient provider failures like the root's,
    // under the child's own model; its retry events stay off the root's json
    // stream, and its backoff has its own cancel, tripped by disposal (the
    // root's Ctrl-C watcher tracks only the root's waits).
    let config = &child.node.recipe.options.config;
    let auto_retry = PrintAutoRetry::from_settings(
        &config.cwd,
        &config.agent_dir,
        model,
        /*json_mode*/ false,
    );
    loop {
        let mut boundary = TurnBoundary::new(/*json_mode*/ false)
            .with_auto_retry(auto_retry.clone(), Arc::clone(retry_cancel));
        let run_error =
            drive_to_quiescence(&child.node, engine, &mut boundary, model, api_key.clone())
                .await
                .err();
        if child.node.is_disposed() {
            return;
        }
        settle_child(&child, engine, run_error).await;
        // A settled child keeps listening: the enable-then-check park —
        // a delivered row that lands mid-scan still wakes the driver.
        loop {
            let notified = child.node.activity.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if child.node.is_disposed() {
                return;
            }
            if engine.session.agent().has_queued_messages() {
                break;
            }
            notified.await;
        }
        let mut state = child.state.lock().await;
        state.settled = false;
        state.settled_at_ms = None;
        state.status = "running";
        state.started_at_ms = crate::util_time::now_ms();
        state.error = None;
    }
}

/// Deliver a JSON decision reply back to the parent's message inbox.
fn deliver_decision_reply(child: &Arc<InlineChild>, reply_text: &str) {
    let Some(parent) = child.node.parent_node() else {
        return;
    };
    if parent.is_disposed() || child.node.is_disposed() {
        return;
    }
    let prompt = create_agent_session_message_prompt(&AgentMessagePromptPayload {
        message: reply_text.to_string(),
        sender_name: child.node.sender_name(),
        from_relationship: Some(AgentFamilyRelationship::Child),
    });
    let id = create_agent_session_message_id();
    let row = create_agent_session_message_row(&AgentSessionMessageRowPayload {
        id: &id,
        prompt: &prompt,
        message: reply_text,
        from: &child.node.endpoint(),
        from_relationship: Some(AgentFamilyRelationship::Child),
        target: Some(&parent.endpoint()),
        timestamp: crate::util_time::now_ms(),
    });
    let _ = deliver_row(&parent, row);
}

/// Lightweight driver loop for a `kind="decision"` inline child: announces
/// readiness with a null-seq reply, then serves each incoming `agent_message`
/// directly through `serve_decision_request` (no tools, no kernel).
async fn drive_decision_child(
    child: Arc<InlineChild>,
    decision: Arc<InlineDecisionChild>,
    mut rx: tokio::sync::mpsc::UnboundedReceiver<String>,
) {
    if !child.node.is_disposed() && !decision.cancel.is_cancelled() {
        let ready = json!({
            "type": "decision_api.decision",
            "seq": Value::Null,
            "note": "Decision child ready.",
        });
        deliver_decision_reply(&child, &ready.to_string());
        let mut state = child.state.lock().await;
        state.status = "done";
        state.settled = true;
        state.answer_text = Some("Decision child ready.".to_string());
        state.error = None;
        state.settled_at_ms = Some(crate::util_time::now_ms());
        state.replied_since_task = true;
        drop(state);
        child.node.activity.notify_waiters();
        if let Some(parent) = child.node.parent_node() {
            parent.activity.notify_waiters();
        }
    }

    loop {
        let body = tokio::select! {
            () = decision.cancel.cancelled() => return,
            received = rx.recv() => match received {
                Some(body) => body,
                None => return,
            },
        };
        if child.node.is_disposed() || decision.cancel.is_cancelled() {
            decision
                .in_flight
                .fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
            return;
        }
        {
            let mut state = child.state.lock().await;
            state.status = "running";
            state.settled = false;
            state.error = None;
            state.started_at_ms = crate::util_time::now_ms();
            state.settled_at_ms = None;
            state.replied_since_task = false;
        }
        let (seq, result) = match serde_json::from_str::<Value>(&body) {
            Ok(mut parsed) => {
                let seq = parsed
                    .as_object_mut()
                    .and_then(|object| object.remove("seq"))
                    .unwrap_or(Value::Null);
                let served = tokio::select! {
                    () = decision.cancel.cancelled() => {
                        decision
                            .in_flight
                            .fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
                        return;
                    }
                    res = pa_core::session_engine::decision_api::serve_decision_request(
                        parsed,
                        &decision.resolved,
                    ) => res,
                };
                (seq, served)
            }
            Err(error) => (
                Value::Null,
                Err(anyhow::anyhow!(
                    "a decision request must be a JSON object; the message is not JSON ({error})"
                )),
            ),
        };
        if child.node.is_disposed() || decision.cancel.is_cancelled() {
            decision
                .in_flight
                .fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
            return;
        }
        match result {
            Ok(served) => {
                let answer_text = json!({ "action": &served.action }).to_string();
                let reply = json!({
                    "type": "decision_api.decision",
                    "seq": seq,
                    "model": decision.resolved.label(),
                    "decision": served.action,
                });
                deliver_decision_reply(&child, &reply.to_string());
                let mut state = child.state.lock().await;
                state.status = "done";
                state.settled = true;
                state.answer_text = Some(answer_text);
                state.error = None;
                state.settled_at_ms = Some(crate::util_time::now_ms());
                state.replied_since_task = true;
            }
            Err(error) => {
                let message = format!("{error:#}");
                let reply = json!({
                    "type": "decision_api.decision",
                    "seq": seq,
                    "error": message,
                });
                deliver_decision_reply(&child, &reply.to_string());
                let mut state = child.state.lock().await;
                state.status = "done";
                state.settled = true;
                state.error = Some(message);
                state.settled_at_ms = Some(crate::util_time::now_ms());
                state.replied_since_task = true;
            }
        }
        decision
            .in_flight
            .fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
        child.node.activity.notify_waiters();
        if let Some(parent) = child.node.parent_node() {
            parent.activity.notify_waiters();
        }
    }
}

/// Settle one child: capture its last assistant text as the answer,
/// publish the terminal status, deliver the no-reply notice or the
/// failure row to the parent, and fire the parent's activity. A terminal
/// assistant row that stopped on a provider error settles failed like a
/// drive error (the run path itself returns `Ok` for it).
async fn settle_child(child: &Arc<InlineChild>, engine: &SessionEngine, run_error: Option<String>) {
    // The last assistant row: its text is the answer the collect envelope
    // and the no-reply notice carry (trailing non-assistant rows are
    // skipped); a provider-error stop on it is the terminal error.
    let (answer, terminal_error) =
        if let Some(pa_types::session::AgentMessage::Assistant(assistant)) =
            engine.session.last_assistant_message().await
        {
            let text = assistant
                .content
                .iter()
                .filter_map(|block| match block {
                    pa_types::ai::AssistantContentBlock::Text(text) => Some(text.text.clone()),
                    pa_types::ai::AssistantContentBlock::Thinking(_)
                    | pa_types::ai::AssistantContentBlock::ToolCall(_) => None,
                })
                .collect::<String>();
            let terminal_error = if assistant.stop_reason == pa_types::ai::StopReason::Error {
                Some(
                    assistant
                        .error_message
                        .unwrap_or_else(|| "Assistant response failed".to_string()),
                )
            } else {
                None
            };
            ((!text.is_empty()).then_some(text), terminal_error)
        } else {
            (None, None)
        };
    let name = child
        .node
        .session_name()
        .unwrap_or_else(|| child.rlm_child_id.clone());
    let parent = child.node.parent_node();
    {
        let mut state = child.state.lock().await;
        if state.settled || child.node.is_disposed() {
            return;
        }
        state.settled = true;
        state.settled_at_ms = Some(crate::util_time::now_ms());
        state.answer_text = answer.map(|text| cap_text(&text, ANSWER_TEXT_MAX_CHARS));
        let notice = if let Some(error) = run_error.or(terminal_error) {
            state.status = "error";
            state.error = Some(error.clone());
            Some(create_rlm_child_failure_message(
                &child.rlm_child_id,
                &name,
                &error,
                crate::util_time::now_ms(),
            ))
        } else {
            state.status = "done";
            (!state.replied_since_task).then(|| {
                create_rlm_child_terminal_notice(
                    &RlmChildTerminalNotice::CompletedWithoutReply {
                        child_id: child.rlm_child_id.clone(),
                        session_name: name.clone(),
                        last_assistant_text_preview: state
                            .answer_text
                            .as_deref()
                            .map(compact_rlm_text),
                    },
                    crate::util_time::now_ms(),
                )
            })
        };
        // The notice queues on the parent's lane while this lock is held:
        // every reader of `settled` reads it under this same lock, so none
        // can observe the settled child before the parent's queue holds its
        // row — the quiescence check reads the child state before the
        // parent's queue and cannot return through the gap.
        if let (Some(parent), Some(notice)) = (&parent, notice.filter(|_| !child.factory)) {
            let delivered = match serde_json::to_value(notice) {
                Ok(value) => deliver_row(parent, value),
                Err(error) => Err(anyhow::anyhow!(
                    "the notice failed its wire conversion: {error}"
                )),
            };
            if let Err(error) = delivered {
                eprintln!("pa-cli: RLM child notice was not delivered: {error:#}");
            }
        }
    }
    if let Some(parent) = parent {
        parent.activity.notify_waiters();
    }
}

/// Deliver one custom row to a node's session: steer the loop form into
/// the agent's steering lane (a streaming target picks it up at its next
/// turn boundary; the quiescence drive drains it when idle), then fire
/// the node's activity. One delivery path for kickoffs, replies, and
/// notices alike.
fn deliver_row(node: &Arc<InlineSessionNode>, row: Value) -> anyhow::Result<()> {
    let _delivery_guard = node.delivery_gate.lock().unwrap();
    if node.is_disposed() {
        anyhow::bail!("Cannot deliver to a disposed inline session");
    }
    let custom: CustomMessage = serde_json::from_value(row).map_err(|error| {
        anyhow::anyhow!("the delivered row failed its wire conversion: {error}")
    })?;
    let engine = node
        .engine
        .get()
        .and_then(Weak::upgrade)
        .ok_or_else(|| anyhow::anyhow!("the target session is not running"))?;
    let loop_row = custom_message_to_loop_row(&custom)
        .ok_or_else(|| anyhow::anyhow!("the delivered row failed its loop conversion"))?;
    engine.session.agent().steer(loop_row);
    node.activity.notify_waiters();
    Ok(())
}

// The exit disposal (TS `disposeHostedSubagentRuntimes`)

/// Tear one inline child down, its subtree with it: mark it disposed,
/// abort any running turn, dispose the kernel with a final namespace
/// snapshot, and join the driver task. No child kernel may outlive the
/// print process.
async fn dispose_child(child: &Arc<InlineChild>) {
    let mut pending = vec![Arc::clone(child)];
    while let Some(current) = pending.pop() {
        {
            let _delivery_guard = current.node.delivery_gate.lock().unwrap();
            current
                .node
                .disposed
                .store(true, std::sync::atomic::Ordering::SeqCst);
        }
        current.node.activity.notify_waiters();
        match &current.runtime {
            InlineChildRuntime::Agent {
                engine,
                retry_cancel,
                ..
            } => {
                engine.session.agent().abort();
                retry_cancel.abort();
                engine.dispose_kernel().await;
            }
            InlineChildRuntime::Decision(decision) => {
                decision.cancel.cancel();
            }
        }
        if let Some(driver) = current.driver.lock().await.take() {
            let _ = driver.await;
        }
        pending.extend(std::mem::take(&mut *current.node.children.lock().await));
    }
}

/// Tear every inline descendant of the root down.
pub(crate) async fn dispose_inline_subagents(root: &Arc<InlineSessionNode>) {
    {
        let _delivery_guard = root.delivery_gate.lock().unwrap();
        root.disposed
            .store(true, std::sync::atomic::Ordering::SeqCst);
    }
    root.activity.notify_waiters();
    let children = std::mem::take(&mut *root.children.lock().await);
    for child in children {
        dispose_child(&child).await;
    }
}

// The host (the `rlm.*` kernel surface)

/// The inline child-session host: one node per parent, its children in
/// the same process, driven by the quiescence loop.
struct InlineHost(Arc<InlineSessionNode>);

impl RlmSubagentHost for InlineHost {
    /// Admit one inline child (TS `_startRlmChildRun` minus the usage
    /// attribution the daemonless host does not keep): depth gate, name
    /// uniqueness, model resolution, the child session + engine, the
    /// kickoff row, and the driver task. Returns at admission; the task
    /// run is the driver's.
    fn spawn(&self, request: RlmSpawnRequest) -> RlmHostFuture<RlmSpawnHandle> {
        let node = Arc::clone(&self.0);
        Box::pin(async move {
            if node.depth >= node.max_depth {
                return Err(rlm_depth_limit_error(node.depth, node.max_depth));
            }
            let recipe = match request.cwd.as_deref() {
                None => Arc::clone(&node.recipe),
                Some(requested) => {
                    let mut options = node.recipe.options.clone();
                    options.config.cwd = pa_daemon::rlm_child_model::resolve_child_cwd(
                        &options.config.cwd,
                        Some(requested),
                        "rlm.spawn",
                    )?;
                    Arc::new(PrintRecipe {
                        options,
                        faux: node.recipe.faux.clone(),
                    })
                }
            };
            let config = &recipe.options.config;
            let child_id = format!("sub-{}", &uuid::Uuid::new_v4().simple().to_string()[..8]);
            let name = request.name.clone().unwrap_or_else(|| {
                pa_core::kernel::rlm_runtime::create_default_rlm_subagent_session_name(
                    &request.prompt,
                    &child_id,
                )
            });
            // Host requests run as detached tasks: same-parent spawns
            // serialize on the node's spawn gate so the name check and the
            // push are atomic.
            let spawn_gate = node.spawn_gate.lock().await;
            if node.is_disposed() {
                anyhow::bail!("Cannot spawn from a disposed inline session");
            }
            {
                let children = node.children.lock().await.clone();
                for child in &children {
                    if child.node.session_name().as_deref() == Some(name.as_str()) {
                        return Err(spawn_name_unavailable_error(&name, node.depth + 1));
                    }
                }
            }
            if request.kind == RlmSpawnKind::Decision {
                if let Some(model) = request.model.as_deref() {
                    anyhow::bail!(
                        "The decision child's model comes from the decisionModel setting; the                          spawn carries no model (got {model:?})."
                    );
                }
                if let Some(thinking) = request.thinking.as_deref() {
                    anyhow::bail!(
                        "The decision child's model comes from the decisionModel setting; the                          spawn carries no thinking level (got {thinking:?})."
                    );
                }
                let resolved =
                    pa_core::session_engine::decision_api::resolve_decision_model_with_override(
                        &config.cwd,
                        &config.agent_dir,
                        config.decision_model.as_deref(),
                    )
                    .map_err(anyhow::Error::msg)?;
                let selector = resolved.label();
                let child_dir = rlm_child_session_dir(
                    &config.agent_dir,
                    node.session_file
                        .is_some()
                        .then(|| node.session_id.clone())
                        .as_deref(),
                    &child_id,
                )?;
                let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
                let in_flight = Arc::new(std::sync::atomic::AtomicUsize::new(0));
                let cancel = tokio_util::sync::CancellationToken::new();
                let decision_child = Arc::new(InlineDecisionChild {
                    resolved,
                    cancel,
                    in_flight: Arc::clone(&in_flight),
                });
                let decision_inbox = OnceLock::new();
                let _ = decision_inbox.set(InlineDecisionInbox { tx, in_flight });
                let child_node = Arc::new(InlineSessionNode {
                    session_id: uuid::Uuid::new_v4().to_string(),
                    session_file: None,
                    session_dir: child_dir.display().to_string(),
                    session_name: std::sync::Mutex::new(Some(name.clone())),
                    spawn_gate: tokio::sync::Mutex::new(()),
                    delivery_gate: std::sync::Mutex::new(()),
                    depth: node.depth + 1,
                    max_depth: node.max_depth,
                    model_selector: std::sync::Mutex::new(Some(selector.clone())),
                    thinking: std::sync::Mutex::new(None),
                    board_path: node.board_path.clone(),
                    subagent_effort: std::sync::Mutex::new(None),
                    parent: Some(Arc::downgrade(&node)),
                    children: Mutex::new(Vec::new()),
                    engine: OnceLock::new(),
                    decision_inbox,
                    pending_receipts: std::sync::atomic::AtomicUsize::new(0),
                    late_receipt_error: std::sync::Mutex::new(None),
                    activity: Notify::new(),
                    recipe: Arc::clone(&recipe),
                    disposed: std::sync::atomic::AtomicBool::new(false),
                });
                let child = Arc::new(InlineChild {
                    rlm_child_id: child_id.clone(),
                    factory: request.factory.is_some(),
                    node: Arc::clone(&child_node),
                    runtime: InlineChildRuntime::Decision(Arc::clone(&decision_child)),
                    driver: Mutex::new(None),
                    state: Mutex::new(InlineChildState {
                        status: "running",
                        settled: false,
                        answer_text: None,
                        error: None,
                        started_at_ms: crate::util_time::now_ms(),
                        settled_at_ms: None,
                        replied_since_task: false,
                    }),
                });
                let mut children = node.children.lock().await;
                if node.is_disposed() {
                    drop(children);
                    anyhow::bail!("Cannot spawn from a disposed inline session");
                }
                children.push(Arc::clone(&child));
                drop(children);
                drop(spawn_gate);
                let driver =
                    tokio::spawn(drive_decision_child(Arc::clone(&child), decision_child, rx));
                *child.driver.lock().await = Some(driver);
                return Ok(RlmSpawnHandle {
                    rlm_child_id: child_id,
                    name,
                    session_dir: child_node.session_dir.clone(),
                    model: selector,
                });
            }
            // The child's thinking: the requested level, else the parent's
            // effective one; a real-provider child clamps it to what its
            // model supports.
            let thinking = request
                .thinking
                .as_deref()
                .and_then(pa_ai::models::thinking_level_from_str)
                .or(*node.thinking.lock().unwrap())
                .unwrap_or(pa_types::ai::ModelThinkingLevel::Medium);
            // The child's effort: the spawn override, else the parent's
            // effort stepped down one rung.
            let subagent_effort = pa_types::ai::inherited_subagent_effort(
                request.subagent_effort,
                *node.subagent_effort.lock().unwrap(),
            );
            // The model lane: a scripted child runs its own faux queue under
            // `children.<spawn name>`; a real-provider child resolves against
            // the catalog, inheriting the parent's selector.
            let (selector, lane, thinking) = if let Some(script) = recipe.faux.as_ref() {
                let queue = script
                .get("children")
                .and_then(|children| children.get(&name))
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "PRIME_AGENT_FAUX_SCRIPT has no \"children.{name}\" entry: a scripted print run \
                         must script every spawned child"
                    )
                })?;
                let steps = crate::print_runtime::faux_response_steps(
                    queue
                        .get("responses")
                        .and_then(Value::as_array)
                        .ok_or_else(|| {
                            anyhow::anyhow!(
                            "PRIME_AGENT_FAUX_SCRIPT children.{name} requires a responses array"
                        )
                        })?,
                )
                .map_err(anyhow::Error::msg)?;
                let repeat_last = queue
                    .get("repeatLastResponse")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                (
                    "faux/faux-1".to_string(),
                    ChildLane::Faux(FauxChildQueue {
                        child_id: child_id.clone(),
                        steps,
                        repeat_last,
                    }),
                    thinking,
                )
            } else {
                let subagent_default = (request.model.is_none()
                    && request.kind == RlmSpawnKind::Subagent)
                    .then(|| {
                        pa_core::settings::SettingsManager::create(&config.cwd, &config.agent_dir)
                            .get_subagent_default_model()
                    })
                    .flatten();
                let selector = pa_daemon::rlm_child_model::resolve_child_model_unchecked(
                    &config.agent_dir,
                    request.model.as_deref().or(subagent_default.as_deref()),
                    node.model_selector.lock().unwrap().as_deref(),
                    "subagent",
                )
                .map_err(|error| anyhow::anyhow!("{error:#}"))?;
                pa_daemon::rlm_child_model::assert_thinking_supported(
                    &config.agent_dir,
                    request.thinking.as_deref(),
                    &selector,
                )
                .map_err(|error| anyhow::anyhow!("{error:#}"))?;
                let auth = pa_core::auth::AuthStorage::create(&config.agent_dir);
                let registry = pa_core::models::ModelRegistry::create(
                    auth,
                    config.agent_dir.join("models.json"),
                );
                let all: Vec<Model> = registry.get_all().to_vec();
                let resolved = crate::print_runtime::resolve_cli_model_warning_to_stderr(
                    /*cli_provider*/ None, &selector, &all,
                );
                if let Some(error) = resolved.error {
                    return Err(anyhow::Error::msg(error));
                }
                let Some(model) = resolved.model else {
                    return Err(anyhow::Error::msg("No matching model found."));
                };
                let thinking = pa_ai::models::clamp_thinking_level(&model, thinking);
                (selector, ChildLane::Real(Box::new(model)), thinking)
            };
            // The child's session: its own directory under the parent's
            // artifacts tree; a persisted parent gives the child its own file
            // with the parent edge, a no-session parent keeps the child in
            // memory (TS `_createInlineRlmSubagentRuntime`), still pinned to
            // the child's dir for its artifacts.
            let child_dir = rlm_child_session_dir(
                &config.agent_dir,
                node.session_file
                    .is_some()
                    .then(|| node.session_id.clone())
                    .as_deref(),
                &child_id,
            )?;
            let mut child_manager = if let Some(parent_file) = &node.session_file {
                let mut manager =
                    pa_core::session::manager::SessionManager::persisted(&config.cwd, &child_dir);
                manager.new_session(&pa_core::session::manager::NewSessionOptions {
                    parent_session: Some(parent_file.clone()),
                    rlm_depth: Some(u64::from(node.depth + 1)),
                    ..Default::default()
                });
                manager
            } else {
                pa_core::session::manager::SessionManager::in_memory_in_session_dir(
                    &config.cwd,
                    &child_dir,
                )
            };
            if let Some(board_path) = &node.board_path {
                child_manager.set_ephemeral_board_path(board_path.clone());
            }
            child_manager
                .append_session_info(&name)
                .map_err(anyhow::Error::from)?;
            let child_node = Arc::new(InlineSessionNode {
                session_id: child_manager.get_session_id().to_string(),
                session_file: child_manager
                    .get_session_file()
                    .map(|path| path.display().to_string()),
                board_path: node.board_path.clone(),
                session_dir: child_dir.display().to_string(),
                session_name: std::sync::Mutex::new(Some(name.clone())),
                spawn_gate: tokio::sync::Mutex::new(()),
                delivery_gate: std::sync::Mutex::new(()),
                depth: node.depth + 1,
                max_depth: node.max_depth,
                model_selector: std::sync::Mutex::new(Some(selector.clone())),
                thinking: std::sync::Mutex::new(Some(thinking)),
                subagent_effort: std::sync::Mutex::new(subagent_effort),
                parent: Some(Arc::downgrade(&node)),
                children: Mutex::new(Vec::new()),
                engine: OnceLock::new(),
                decision_inbox: OnceLock::new(),
                pending_receipts: std::sync::atomic::AtomicUsize::new(0),
                late_receipt_error: std::sync::Mutex::new(None),
                activity: Notify::new(),
                recipe: Arc::clone(&recipe),
                disposed: std::sync::atomic::AtomicBool::new(false),
            });
            let overrides = ChildEngineOverrides {
                node: Arc::clone(&child_node),
                lane,
                thinking,
                subagent_effort,
                semantic_parent_session_id: Some(node.session_id.clone()),
                spawned_by_request_id: request.spawned_by_request_id.clone(),
                factory_child: request.factory.is_some(),
                factory_contract: request
                    .factory
                    .as_ref()
                    .and_then(|factory| factory.contract.clone()),
            };
            let headless = crate::print_runtime::build_engine(
                &recipe.options,
                recipe.faux.as_ref(),
                Some(child_manager),
                "subagent",
                &HeadlessEmbedding::Child(Box::new(overrides)),
            )
            .await
            .map_err(anyhow::Error::msg)?;
            let engine = Arc::new(headless.engine);
            let _ = child_node.engine.set(Arc::downgrade(&engine));
            let child = Arc::new(InlineChild {
                rlm_child_id: child_id.clone(),
                factory: request.factory.is_some(),
                node: Arc::clone(&child_node),
                runtime: InlineChildRuntime::Agent {
                    engine: Arc::clone(&engine),
                    model: Box::new(headless.model),
                    api_key: headless.api_key,
                    retry_cancel: Arc::new(PrintRetryCancel::new()),
                },
                driver: Mutex::new(None),
                state: Mutex::new(InlineChildState {
                    status: "running",
                    settled: false,
                    answer_text: None,
                    error: None,
                    started_at_ms: crate::util_time::now_ms(),
                    settled_at_ms: None,
                    replied_since_task: false,
                }),
            });
            // Teardown can run while the engine is being built. Check while
            // holding the roster lock so disposal either takes this child or
            // admission rejects it; no child can land after the teardown drain.
            let mut children = node.children.lock().await;
            if node.is_disposed() {
                drop(children);
                engine.dispose_kernel().await;
                anyhow::bail!("Cannot spawn from a disposed inline session");
            }
            children.push(Arc::clone(&child));
            drop(children);
            drop(spawn_gate);
            // The kickoff: the task prompt rides the parent's `agent_message` row
            // (TS `spawnMessage`), delivered through the one steer path.
            let kickoff_content = format!("[task from parent]\n\n{}", request.prompt);
            let kickoff_row = create_agent_session_message_row(&AgentSessionMessageRowPayload {
                id: &format!(
                    "{}{child_id}",
                    pa_core::session_engine::agent_messaging::SPAWN_KICKOFF_ID_PREFIX
                ),
                prompt: &kickoff_content,
                message: &request.prompt,
                from: &node.endpoint(),
                from_relationship: Some(AgentFamilyRelationship::Parent),
                target: None,
                timestamp: crate::util_time::now_ms(),
            });
            deliver_row(&child_node, kickoff_row)?;
            let driver = tokio::spawn(drive_child(Arc::clone(&child)));
            *child.driver.lock().await = Some(driver);
            Ok(RlmSpawnHandle {
                rlm_child_id: child_id,
                name,
                session_dir: child_node.session_dir.clone(),
                model: selector,
            })
        })
    }

    fn create_session(
        &self,
        _request: RlmCreateSessionRequest,
    ) -> RlmHostFuture<RlmCreateSessionHandle> {
        Box::pin(async { Err(rlm_create_session_daemonless_error()) })
    }

    fn list_subagents(&self) -> RlmHostFuture<Vec<RlmSubagentEntry>> {
        let node = Arc::clone(&self.0);
        Box::pin(async move {
            let children = node.children.lock().await.clone();
            let mut entries = Vec::with_capacity(children.len());
            for child in &children {
                let unsettled = child_is_unsettled(child).await;
                let state = child.state.lock().await;
                entries.push(roster_entry(child, &state, unsettled));
            }
            Ok(entries)
        })
    }

    fn delete_subagent(&self, target: String) -> RlmHostFuture<RlmDeleteSubagentResult> {
        let node = Arc::clone(&self.0);
        Box::pin(async move {
            let child = node.find_child(&target).await.map_err(anyhow::Error::msg)?;
            let was_running = !child.state.lock().await.settled;
            // Cancel the child and its subtree: runs abort, kernels get
            // their final snapshots, drivers join.
            dispose_child(&child).await;
            let unsettled = child_is_unsettled(&child).await;
            let entry = {
                let mut state = child.state.lock().await;
                state.settled = true;
                if was_running {
                    state.settled_at_ms = Some(crate::util_time::now_ms());
                    state.status = "cancelled";
                    state.error = Some("Deleted by parent orchestrator".to_string());
                }
                roster_entry(&child, &state, unsettled)
            };
            node.children
                .lock()
                .await
                .retain(|other| !Arc::ptr_eq(other, &child));
            // The settle that the parked parent drive waits for.
            node.activity.notify_waiters();
            Ok(RlmDeleteSubagentResult {
                subagent: entry,
                outcome: Some("deleted"),
            })
        })
    }

    fn collect(
        &self,
        targets: Vec<String>,
        timeout_ms: u64,
        wait_any: bool,
    ) -> RlmHostFuture<Vec<RlmChildResult>> {
        let node = Arc::clone(&self.0);
        Box::pin(async move {
            let children: Vec<Arc<InlineChild>> = if targets.is_empty() {
                node.children.lock().await.clone()
            } else {
                let mut resolved = Vec::with_capacity(targets.len());
                for target in &targets {
                    resolved.push(node.find_child(target).await.map_err(anyhow::Error::msg)?);
                }
                resolved
            };
            let deadline = tokio::time::Instant::now() + Duration::from_millis(timeout_ms);
            loop {
                // The wake registers before the snapshot: a settle that
                // lands mid-scan still wakes the collect.
                let notified = node.activity.notified();
                tokio::pin!(notified);
                notified.as_mut().enable();
                let mut all_settled = true;
                let mut any_settled = false;
                let mut results = Vec::with_capacity(children.len());
                for child in &children {
                    let unsettled = child_is_unsettled(child).await;
                    let has_bg_bash = child
                        .node
                        .engine
                        .get()
                        .and_then(Weak::upgrade)
                        .is_some_and(|engine| engine.has_background_bash());
                    let state = child.state.lock().await;
                    all_settled &= !unsettled;
                    any_settled |= !unsettled;
                    results.push(RlmChildResult {
                        rlm_child_id: child.rlm_child_id.clone(),
                        session_name: Some(
                            child
                                .node
                                .session_name()
                                .unwrap_or_else(|| child.rlm_child_id.clone()),
                        ),
                        session_dir: Some(child.node.session_dir.clone()),
                        status: if unsettled { "running" } else { state.status },
                        settled: !unsettled,
                        // A factory child's task work is busy while it is
                        // unsettled or a background `bash()` it left behind
                        // is still live: the settle no longer waits out that
                        // command, and the daemon lane's
                        // `outstandingBackgroundJobs` counts it.
                        factory_task_busy: child.factory.then_some(unsettled || has_bg_bash),
                        answer_preview: state.answer_text.as_deref().map(compact_rlm_text),
                        answer_text: state.answer_text.clone(),
                        error: state.error.clone(),
                        duration_ms: Some(
                            state
                                .settled_at_ms
                                .filter(|_| !unsettled)
                                .unwrap_or_else(crate::util_time::now_ms)
                                .saturating_sub(state.started_at_ms),
                        ),
                        tool_uses: None,
                        input_tokens: None,
                        output_tokens: None,
                        cost_usd: None,
                        board_posts: None,
                        replied_since_task: Some(state.replied_since_task),
                    });
                }
                if all_settled
                    || (wait_any && any_settled)
                    || deadline <= tokio::time::Instant::now()
                {
                    return Ok(results);
                }
                let _ = tokio::time::timeout_at(deadline, notified.as_mut()).await;
            }
        })
    }

    fn rename(&self, name: String, session_id: Option<String>) -> RlmHostFuture<String> {
        let node = Arc::clone(&self.0);
        Box::pin(async move {
            let self_target = session_id
                .as_deref()
                .is_none_or(|target| target == node.session_id);
            if self_target {
                rename_session(&node, &name).await?;
                return Ok(name);
            }
            let target = session_id.unwrap_or_default();
            let children = node.children.lock().await.clone();
            let mut by_ids = None;
            let mut by_name = false;
            for child in &children {
                if child.node.session_id == target || child.rlm_child_id == target {
                    by_ids = Some(Arc::clone(child));
                    break;
                }
                if child.node.session_name().as_deref() == Some(target.as_str()) {
                    by_name = true;
                }
            }
            let Some(child) = by_ids else {
                if by_name {
                    anyhow::bail!(
                        "rlm.rename session_id \"{target}\" must be the full session id or a child handle, not a session name or id suffix"
                    );
                }
                anyhow::bail!(
                    "rlm.rename can only rename the current session or one of its direct children"
                );
            };
            rename_session(&child.node, &name).await?;
            Ok(name)
        })
    }
}

/// Append one durable `session_info` name row to a node's session.
async fn rename_session(node: &Arc<InlineSessionNode>, name: &str) -> anyhow::Result<()> {
    let parent = node.parent_node();
    let _name_guard = if let Some(parent) = &parent {
        Some(parent.spawn_gate.lock().await)
    } else {
        None
    };
    if let Some(parent) = &parent {
        for sibling in parent.children.lock().await.iter() {
            if !Arc::ptr_eq(&sibling.node, node)
                && sibling.node.session_name().as_deref() == Some(name)
            {
                return Err(spawn_name_unavailable_error(name, node.depth));
            }
        }
    }
    let engine = node
        .engine
        .get()
        .and_then(Weak::upgrade)
        .ok_or_else(|| anyhow::anyhow!("the target session is not running"))?;
    let persistence = engine.session.shared_persistence();
    let mut session = persistence.lock().await;
    session
        .append_session_info(name)
        .map_err(anyhow::Error::from)?;
    *node.session_name.lock().unwrap() = Some(name.to_string());
    Ok(())
}

fn roster_entry(
    child: &Arc<InlineChild>,
    state: &InlineChildState,
    unsettled: bool,
) -> RlmSubagentEntry {
    RlmSubagentEntry {
        rlm_child_id: child.rlm_child_id.clone(),
        active_session_id: Some(child.node.session_id.clone()),
        session_id: Some(child.node.session_id.clone()),
        session_name: child
            .node
            .session_name()
            .unwrap_or_else(|| child.rlm_child_id.clone()),
        session_dir: child.node.session_dir.clone(),
        status: if unsettled {
            "running"
        } else {
            match state.status {
                "done" => "completed",
                other => other,
            }
        },
        activity: None,
        tool_use_count: None,
        duration_ms: Some(crate::util_time::now_ms().saturating_sub(state.started_at_ms)),
        answer_preview: state.answer_text.as_deref().map(compact_rlm_text),
        replied_since_task: Some(state.replied_since_task),
        progress_note: None,
        label: None,
        last_activity_at: Some(state.started_at_ms),
        activity_stale_ms: None,
    }
}

// The messaging controller (the `agent_message.*` kernel surface)

/// The family roster and delivery controller over one node's tree
/// position: the parent, the siblings, and the children.
struct InlineMessages(Arc<InlineSessionNode>);

impl AgentMessageController for InlineMessages {
    async fn family(&self) -> anyhow::Result<Vec<AgentFamilyMember>> {
        let node = &self.0;
        let mut members = Vec::new();
        let mut siblings = Vec::new();
        if let Some(parent) = node.parent_node() {
            members.push(AgentFamilyMember {
                relationship: AgentFamilyRelationship::Parent,
                id: parent.session_id.clone(),
                name: parent.session_name().filter(|name| !name.is_empty()),
                aliases: Vec::new(),
            });
            for sibling in parent.children.lock().await.clone() {
                if Arc::ptr_eq(&sibling.node, node) {
                    continue;
                }
                siblings.push(AgentFamilyMember {
                    relationship: AgentFamilyRelationship::Sibling,
                    id: sibling.node.session_id.clone(),
                    name: sibling.node.session_name(),
                    aliases: vec![sibling.rlm_child_id.clone()],
                });
            }
        }
        siblings.sort_by(|left, right| left.member_name().cmp(right.member_name()));
        let mut children = Vec::new();
        for child in node.children.lock().await.clone() {
            children.push(AgentFamilyMember {
                relationship: AgentFamilyRelationship::Child,
                id: child.node.session_id.clone(),
                name: child.node.session_name(),
                aliases: vec![child.rlm_child_id.clone()],
            });
        }
        children.sort_by(|left, right| left.member_name().cmp(right.member_name()));
        members.extend(siblings);
        members.extend(children);
        Ok(members)
    }

    async fn send_agent_message(
        &self,
        input: AgentMessageSendInput,
    ) -> anyhow::Result<AgentMessageReceipt> {
        let node = &self.0;
        if input.target == node.session_id {
            anyhow::bail!("Agent messaging cannot target the sending session");
        }
        // The sender's relationship to the target: the parent (the
        // sender is its child), a sibling, or one of the sender's own
        // children (the sender is their parent).
        let mut target: Option<(Arc<InlineSessionNode>, AgentFamilyRelationship)> = None;
        if let Some(parent) = node.parent_node() {
            if parent.session_id == input.target {
                target = Some((Arc::clone(&parent), AgentFamilyRelationship::Child));
            }
            if target.is_none() {
                for sibling in parent.children.lock().await.iter() {
                    if !Arc::ptr_eq(&sibling.node, node) && sibling.node.session_id == input.target
                    {
                        target =
                            Some((Arc::clone(&sibling.node), AgentFamilyRelationship::Sibling));
                        break;
                    }
                }
            }
        }
        if target.is_none() {
            for child in node.children.lock().await.iter() {
                if child.node.session_id == input.target {
                    target = Some((Arc::clone(&child.node), AgentFamilyRelationship::Parent));
                    break;
                }
            }
        }
        let Some((target_node, relationship)) = target else {
            anyhow::bail!("No family member matches \"{}\"", input.target);
        };
        // Marked before the delivery, so a fast child's reply cannot race
        // the marking: a reply to the parent withholds the no-reply
        // notice; a fresh task from the parent means silence this round
        // earns it.
        match relationship {
            AgentFamilyRelationship::Child => {
                for child in target_node.children.lock().await.iter() {
                    if Arc::ptr_eq(&child.node, node) {
                        child.state.lock().await.replied_since_task = true;
                    }
                }
            }
            AgentFamilyRelationship::Parent => {
                for child in node.children.lock().await.iter() {
                    if Arc::ptr_eq(&child.node, &target_node) {
                        child.state.lock().await.replied_since_task = false;
                    }
                }
            }
            AgentFamilyRelationship::Sibling => {}
        }
        let id = create_agent_session_message_id();
        let streaming = if let Some(decision_inbox) = target_node.decision_inbox.get() {
            let prev_in_flight = {
                let _delivery_guard = target_node.delivery_gate.lock().unwrap();
                if target_node.is_disposed() {
                    anyhow::bail!("the target session has been disposed");
                }
                let prev = decision_inbox
                    .in_flight
                    .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                if decision_inbox.tx.send(input.message.clone()).is_err() {
                    decision_inbox
                        .in_flight
                        .fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
                    anyhow::bail!("the target decision child is not running");
                }
                prev
            };
            target_node.activity.notify_waiters();
            if let Some(parent) = target_node.parent_node() {
                parent.activity.notify_waiters();
            }
            prev_in_flight > 0
        } else {
            let prompt = create_agent_session_message_prompt(&AgentMessagePromptPayload {
                message: input.message.clone(),
                sender_name: node.sender_name(),
                from_relationship: Some(relationship),
            });
            let row = create_agent_session_message_row(&AgentSessionMessageRowPayload {
                id: &id,
                prompt: &prompt,
                message: &input.message,
                from: &node.endpoint(),
                from_relationship: Some(relationship),
                target: Some(&target_node.endpoint()),
                timestamp: crate::util_time::now_ms(),
            });
            let engine = target_node
                .engine
                .get()
                .and_then(Weak::upgrade)
                .ok_or_else(|| anyhow::anyhow!("the target session is not running"))?;
            // One delivery path: the steer lane; a streaming target picks
            // the row up at its next turn boundary, the drive drains it when
            // idle.
            let streaming = engine.session.agent().state().await.is_streaming;
            deliver_row(&target_node, row)?;
            streaming
        };
        let (delivered_at, queued_at, status) = if streaming {
            (
                None,
                Some(crate::util_time::now_iso8601()),
                AgentMessageDeliveryStatus::Queued,
            )
        } else {
            (
                Some(crate::util_time::now_iso8601()),
                None,
                AgentMessageDeliveryStatus::Delivered,
            )
        };
        Ok(AgentMessageReceipt {
            id,
            target: target_node.session_id.clone(),
            target_session_id: Some(target_node.session_id.clone()),
            target_session_name: target_node.session_name().filter(|name| !name.is_empty()),
            target_runtime_kind: None,
            message: input.message.clone(),
            delivery_status: status,
            delivery_mode: Some("steer"),
            receiver_role: input.receiver_role,
            delivered_at,
            queued_at,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pa_core::session_engine::rlm_host::RlmSpawnKind;

    fn run_options(directory: &std::path::Path) -> crate::mode::RunOptions {
        crate::mode::RunOptions {
            app_mode: crate::mode::AppMode::Print,
            config: crate::mode::RuntimeConfig {
                cwd: directory.to_path_buf(),
                agent_dir: directory.join("agent"),
                ..Default::default()
            },
            session: crate::mode::SessionOptions::default(),
            messages: Vec::new(),
            file_args: Vec::new(),
            daemon_socket: None,
            a2a: crate::args::A2aArgs::default(),
            list_models: None,
            initial_message: None,
            initial_images: Vec::new(),
            verbose: false,
            offline: true,
            agents_view_requested: false,
            attach_agent: None,
        }
    }

    #[tokio::test]
    async fn spawn_waiting_for_admission_rejects_a_disposed_parent() {
        let directory = tempfile::tempdir().unwrap();
        let options = run_options(directory.path());
        std::fs::create_dir_all(&options.config.agent_dir).unwrap();
        let manager = pa_core::session::manager::SessionManager::in_memory(directory.path());
        let mut node = root_node(
            &options,
            &manager,
            Some(json!({
                "responses": ["parent"],
                "children": { "late": { "responses": ["child"] } },
            })),
        );
        Arc::get_mut(&mut node).unwrap().max_depth = 2;
        let gate = node.spawn_gate.lock().await;
        let mut spawn = InlineHost(Arc::clone(&node)).spawn(RlmSpawnRequest {
            prompt: "finish the task".to_string(),
            name: Some("late".to_string()),
            model: None,
            thinking: None,
            subagent_effort: None,
            kind: RlmSpawnKind::Subagent,
            cwd: None,
            spawned_by_request_id: None,
            factory: None,
        });
        std::future::poll_fn(|context| {
            assert!(spawn.as_mut().poll(context).is_pending());
            std::task::Poll::Ready(())
        })
        .await;
        node.disposed
            .store(true, std::sync::atomic::Ordering::SeqCst);
        drop(gate);
        let result = spawn.await;
        let admitted = node.children.lock().await.len();
        dispose_inline_subagents(&node).await;
        let error = result.expect_err("a disposed parent must not admit a queued spawn");
        assert!(error.to_string().contains("disposed"), "{error:#}");
        assert_eq!(admitted, 0);
    }

    #[tokio::test]
    async fn an_inline_child_retries_a_transient_provider_failure() {
        let directory = tempfile::tempdir().unwrap();
        let options = run_options(directory.path());
        std::fs::create_dir_all(&options.config.agent_dir).unwrap();
        std::fs::write(
            options.config.agent_dir.join("settings.json"),
            json!({ "retry": { "enabled": true, "maxRetries": 2, "baseDelayMs": 1 } }).to_string(),
        )
        .unwrap();
        let manager = pa_core::session::manager::SessionManager::in_memory(directory.path());
        let mut node = root_node(
            &options,
            &manager,
            Some(json!({
                "responses": ["parent"],
                "children": { "worker": { "responses": [
                    { "text": "", "stopReason": "error", "errorMessage": "429 Too Many Requests" },
                    "child answer",
                ] } },
            })),
        );
        Arc::get_mut(&mut node).unwrap().max_depth = 2;
        InlineHost(Arc::clone(&node))
            .spawn(RlmSpawnRequest {
                prompt: "finish the task".to_string(),
                name: Some("worker".to_string()),
                model: None,
                thinking: None,
                subagent_effort: None,
                kind: RlmSpawnKind::Subagent,
                cwd: None,
                spawned_by_request_id: None,
                factory: None,
            })
            .await
            .expect("the child spawns");
        let child = Arc::clone(&node.children.lock().await[0]);
        loop {
            let settled = node.activity.notified();
            tokio::pin!(settled);
            settled.as_mut().enable();
            if child.state.lock().await.settled {
                break;
            }
            tokio::time::timeout(std::time::Duration::from_secs(30), settled)
                .await
                .expect("the child settles");
        }
        let state = child.state.lock().await;
        let outcome = (state.status, state.answer_text.clone(), state.error.clone());
        drop(state);
        dispose_inline_subagents(&node).await;
        assert_eq!(
            outcome,
            ("done", Some("child answer".to_string()), None),
            "the 429 retries instead of failing the child"
        );
    }

    /// The fake python tool of the landing test: records one late receipt
    /// through the print path (the factored async fn) while its cell's
    /// result row has not landed.
    struct LateReceiptPythonTool {
        node: Arc<InlineSessionNode>,
    }

    impl pa_agent::types::AgentTool for LateReceiptPythonTool {
        fn name(&self) -> &'static str {
            "python_repl"
        }

        fn description(&self) -> &'static str {
            "Runs a python cell."
        }

        fn parameters(&self) -> &serde_json::Value {
            static SCHEMA: std::sync::OnceLock<serde_json::Value> = std::sync::OnceLock::new();
            SCHEMA.get_or_init(|| serde_json::json!({ "type": "object", "properties": {} }))
        }

        fn execute(
            self: Arc<Self>,
            tool_call_id: String,
            _params: serde_json::Value,
            _signal: pa_agent::abort::AbortSignal,
            _on_update: pa_agent::types::AgentToolUpdateCallback,
        ) -> pa_agent::BoxFut<'static, anyhow::Result<pa_agent::types::AgentToolResult>> {
            let node = Arc::clone(&self.node);
            Box::pin(async move {
                record_late_sent_receipt(
                    node,
                    tool_call_id,
                    pa_core::kernel::shared::KernelSentAgentMessage {
                        id: "agentmsg_1".to_string(),
                        message: "Ping.".to_string(),
                        delivery_status: pa_core::kernel::shared::SentDeliveryStatus::Delivered,
                        receiver_role: Some(pa_core::kernel::shared::ReceiverRole::Parent),
                        target: pa_core::kernel::shared::SentAgentMessageTarget {
                            active_session_id: "a1".to_string(),
                            session_id: "s1".to_string(),
                            session_name: Some("Worker".to_string()),
                        },
                    },
                )
                .await?;
                Ok(pa_agent::types::AgentToolResult::text("cell done"))
            })
        }
    }

    #[tokio::test]
    async fn detached_receipt_failure_holds_quiescence_and_wakes_the_error_path() {
        let directory = tempfile::tempdir().unwrap();
        let options = run_options(directory.path());
        let manager = pa_core::session::manager::SessionManager::in_memory(directory.path());
        let node = root_node(&options, &manager, None);
        let notified = node.activity.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        let sink = late_sent_agent_message_sink(&node);
        sink(
            "call-1",
            pa_core::kernel::shared::KernelSentAgentMessage {
                id: "agentmsg_1".to_string(),
                message: "Ping.".to_string(),
                delivery_status: pa_core::kernel::shared::SentDeliveryStatus::Delivered,
                receiver_role: Some(pa_core::kernel::shared::ReceiverRole::Parent),
                target: pa_core::kernel::shared::SentAgentMessageTarget {
                    active_session_id: "a1".to_string(),
                    session_id: "s1".to_string(),
                    session_name: None,
                },
            },
        );
        assert!(has_unsettled_rlm_work(&node).await);
        assert!(
            tokio::time::timeout(std::time::Duration::ZERO, notified)
                .await
                .is_ok(),
            "admission must wake an armed quiescence scan before the recorder runs"
        );
        let completed = node.activity.notified();
        tokio::pin!(completed);
        completed.as_mut().enable();
        tokio::time::timeout(std::time::Duration::from_secs(5), completed)
            .await
            .expect("receipt completion must wake the parked drive");
        assert_eq!(
            node.pending_receipts
                .load(std::sync::atomic::Ordering::SeqCst),
            0
        );
        assert!(node
            .late_receipt_error
            .lock()
            .unwrap()
            .as_deref()
            .unwrap()
            .contains("without a live print session engine"));
    }

    #[tokio::test]
    async fn a_receipt_on_an_idle_child_holds_and_wakes_ancestor_quiescence() {
        let directory = tempfile::tempdir().unwrap();
        let options = run_options(directory.path());
        let manager = pa_core::session::manager::SessionManager::in_memory(directory.path());
        let root = root_node(&options, &manager, None);
        let mut child = root_node(&options, &manager, None);
        Arc::get_mut(&mut child).unwrap().parent = Some(Arc::downgrade(&root));
        let notified = root.activity.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        late_sent_agent_message_sink(&child)(
            "call-1",
            pa_core::kernel::shared::KernelSentAgentMessage {
                id: "agentmsg_1".to_string(),
                message: "Ping.".to_string(),
                delivery_status: pa_core::kernel::shared::SentDeliveryStatus::Delivered,
                receiver_role: Some(pa_core::kernel::shared::ReceiverRole::Parent),
                target: pa_core::kernel::shared::SentAgentMessageTarget {
                    active_session_id: "a1".to_string(),
                    session_id: "s1".to_string(),
                    session_name: None,
                },
            },
        );
        // Even with no active child turn in the root's roster, pending work holds it.
        assert!(has_unsettled_rlm_work(&root).await);
        assert!(
            tokio::time::timeout(std::time::Duration::ZERO, notified)
                .await
                .is_ok(),
            "child receipt admission must wake the ancestor before recording starts"
        );
        let completed = root.activity.notified();
        tokio::pin!(completed);
        completed.as_mut().enable();
        tokio::time::timeout(std::time::Duration::from_secs(5), completed)
            .await
            .expect("a child's completed recorder must wake its ancestor");
        assert_eq!(
            root.pending_receipts
                .load(std::sync::atomic::Ordering::SeqCst),
            0
        );
        assert!(root
            .late_receipt_error
            .lock()
            .unwrap()
            .as_deref()
            .unwrap()
            .contains("without a live print session engine"));
    }

    #[tokio::test]
    async fn late_receipts_record_through_the_print_path_apply_on_landing() {
        let directory = tempfile::tempdir().unwrap();
        let options = run_options(directory.path());
        std::fs::create_dir_all(&options.config.agent_dir).unwrap();
        let manager = pa_core::session::manager::SessionManager::persisted(
            directory.path(),
            &directory.path().join("sessions"),
        );
        let script = json!({
            "responses": [
                { "content": [
                    { "type": "toolCall", "id": "call-1", "name": "python_repl", "arguments": {} }
                ] },
                "all done",
            ],
        });
        let node = root_node(&options, &manager, Some(script.clone()));
        let headless = crate::print_runtime::build_engine(
            &options,
            Some(&script),
            Some(manager),
            "print",
            &HeadlessEmbedding::Root {
                node: Arc::clone(&node),
            },
        )
        .await
        .unwrap();
        let engine = Arc::new(headless.engine);
        adopt_built_engine(&node, &engine, &headless.model).await;
        // The scripted turn runs a fake python tool in place of the
        // kernel-backed one: the tool records the receipt while its cell's
        // result row has not landed.
        engine
            .session
            .agent()
            .set_tools(vec![Arc::new(LateReceiptPythonTool {
                node: Arc::clone(&node),
            })])
            .await;

        let outcome = engine
            .prompt(
                "run the cell",
                pa_core::session_engine::PromptOptions::default(),
            )
            .await
            .unwrap();
        assert_eq!(outcome, pa_core::session_engine::PromptOutcome::Prompt);
        engine.session.agent().wait_for_idle().await;

        // The landed row carries the receipt in live state.
        let state = engine.session.agent().state().await;
        let result = state
            .messages
            .iter()
            .find_map(|row| match row {
                pa_agent::types::AgentMessage::Standard(pa_agent::types::Message::ToolResult(
                    result,
                )) if result.tool_call_id == "call-1" => Some(result.clone()),
                _ => None,
            })
            .expect("the landed tool result");
        let details = result.details.as_ref().expect("the receipt rides the row");
        assert_eq!(
            details["sentAgentMessages"][0]["id"], "agentmsg_1",
            "the live state row carries the receipt"
        );

        let entries = engine.session.entries().await;
        assert!(
            entries.iter().any(|entry| matches!(
                entry,
                pa_types::session::FileEntry::Custom { payload, .. }
                    if payload.custom_type == "ipython_sent_agent_message"
            )),
            "the receipt persists as a custom entry"
        );
        engine.dispose_kernel().await;
    }

    #[tokio::test]
    async fn delivery_to_a_disposed_session_rejects_without_queuing() {
        let directory = tempfile::tempdir().unwrap();
        let options = run_options(directory.path());
        std::fs::create_dir_all(&options.config.agent_dir).unwrap();
        let manager = pa_core::session::manager::SessionManager::in_memory(directory.path());
        let script = json!({ "responses": ["parent"] });
        let node = root_node(&options, &manager, Some(script.clone()));
        let headless = crate::print_runtime::build_engine(
            &options,
            Some(&script),
            Some(manager),
            "print",
            &HeadlessEmbedding::Root {
                node: Arc::clone(&node),
            },
        )
        .await
        .unwrap();
        let engine = Arc::new(headless.engine);
        adopt_built_engine(&node, &engine, &headless.model).await;
        let endpoint = node.endpoint();
        let row = create_agent_session_message_row(&AgentSessionMessageRowPayload {
            id: "late-message",
            prompt: "late message",
            message: "late message",
            from: &endpoint,
            from_relationship: None,
            target: Some(&endpoint),
            timestamp: 0,
        });
        dispose_inline_subagents(&node).await;
        assert!(!engine.session.agent().has_queued_messages());
        let result = deliver_row(&node, row);
        let queued = engine.session.agent().has_queued_messages();
        engine.dispose_kernel().await;
        let error = result.expect_err("a disposed session must reject a retained delivery target");
        assert!(error.to_string().contains("disposed"), "{error:#}");
        assert!(
            !queued,
            "rejected delivery must not enqueue an unread message"
        );
    }

    #[test]
    fn no_session_root_node_assigns_ephemeral_board_path_and_persisted_root_leaves_none() {
        let dir = tempfile::tempdir().unwrap();
        let options = run_options(dir.path());
        let in_mem = pa_core::session::manager::SessionManager::in_memory(dir.path());
        let ephemeral_root = root_node(&options, &in_mem, None);
        let board = ephemeral_root
            .board_path
            .as_ref()
            .expect("--no-session root must have an ephemeral board path");
        assert!(board.starts_with(std::env::temp_dir()));
        assert_eq!(
            board.file_name().and_then(std::ffi::OsStr::to_str),
            Some(pa_core::session_engine::swarm_board::SWARM_BOARD_FILE_NAME)
        );

        let persisted =
            pa_core::session::manager::SessionManager::persisted(dir.path(), &dir.path().join("s"));
        let persisted_root = root_node(&options, &persisted, None);
        assert!(
            persisted_root.board_path.is_none(),
            "persisted root must use the durable session-artifacts board walk"
        );
    }

    #[tokio::test]
    async fn decision_child_rejects_overrides_and_routes_through_decision_api() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        // Local mock `/systemone` HTTP server: verifies the request hits the
        // decision backend directly (no full agent engine spawned).
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let captured_paths = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let server_paths = Arc::clone(&captured_paths);
        let server = tokio::spawn(async move {
            let Ok((mut stream, _)) = listener.accept().await else {
                return;
            };
            let mut req_bytes = Vec::new();
            let mut chunk = [0u8; 4096];
            let mut expected_len: Option<usize> = None;
            while let Ok(n) = stream.read(&mut chunk).await {
                if n == 0 {
                    break;
                }
                req_bytes.extend_from_slice(&chunk[..n]);
                if expected_len.is_none() {
                    if let Some(header_end) = req_bytes
                        .windows(4)
                        .position(|window| window == b"\r\n\r\n")
                    {
                        let headers = String::from_utf8_lossy(&req_bytes[..header_end]);
                        let content_len = headers
                            .lines()
                            .find_map(|line| {
                                let (name, value) = line.split_once(':')?;
                                name.eq_ignore_ascii_case("content-length")
                                    .then(|| value.trim().parse::<usize>().ok())
                                    .flatten()
                            })
                            .unwrap_or(0);
                        expected_len = Some(header_end + 4 + content_len);
                    }
                }
                if expected_len.is_some_and(|total| req_bytes.len() >= total) {
                    break;
                }
            }
            let req = String::from_utf8_lossy(&req_bytes);
            if let Some(first_line) = req.lines().next() {
                server_paths.lock().unwrap().push(first_line.to_string());
            }
            let body = json!({
                "answers": {
                    "action": {
                        "choice": "ship",
                        "confidence": 0.94
                    }
                }
            })
            .to_string();
            let resp = format!(
                "HTTP/1.1 200 OK
content-type: application/json
content-length: {}
connection: close

{}",
                body.len(),
                body
            );
            let _ = stream.write_all(resp.as_bytes()).await;
            let _ = stream.shutdown().await;
        });

        let directory = tempfile::tempdir().unwrap();
        let mut options = run_options(directory.path());
        std::fs::create_dir_all(&options.config.agent_dir).unwrap();
        std::fs::write(
            options.config.agent_dir.join("models.json"),
            json!({
                "providers": {
                    "mock-sys1": {
                        "baseUrl": format!("http://{addr}"),
                        "apiKey": "test-key",
                        "api": "systemone",
                        "models": [
                            { "id": "decide-v1", "input": ["text"] }
                        ]
                    }
                }
            })
            .to_string(),
        )
        .unwrap();
        options.config.decision_model = Some("mock-sys1/decide-v1".to_string());

        let manager = pa_core::session::manager::SessionManager::in_memory(directory.path());
        let script = json!({ "responses": ["parent"] });
        let node = root_node(&options, &manager, Some(script.clone()));
        let headless = crate::print_runtime::build_engine(
            &options,
            Some(&script),
            Some(manager),
            "print",
            &HeadlessEmbedding::Root {
                node: Arc::clone(&node),
            },
        )
        .await
        .unwrap();
        let engine = Arc::new(headless.engine);
        adopt_built_engine(&node, &engine, &headless.model).await;

        let host = InlineHost(Arc::clone(&node));
        // Model and thinking overrides must be rejected for `kind="decision"`.
        let model_err = host
            .spawn(RlmSpawnRequest {
                prompt: "ready".to_string(),
                name: Some("decider-bad-model".to_string()),
                model: Some("openai/gpt-4.1".to_string()),
                thinking: None,
                cwd: None,
                kind: RlmSpawnKind::Decision,
                spawned_by_request_id: None,
                subagent_effort: None,
                factory: None,
            })
            .await
            .expect_err("decision child must reject explicit model override");
        assert!(
            model_err.to_string().contains("decisionModel"),
            "{model_err:#}"
        );

        let thinking_err = host
            .spawn(RlmSpawnRequest {
                prompt: "ready".to_string(),
                name: Some("decider-bad-thinking".to_string()),
                model: None,
                thinking: Some("high".to_string()),
                cwd: None,
                kind: RlmSpawnKind::Decision,
                spawned_by_request_id: None,
                subagent_effort: None,
                factory: None,
            })
            .await
            .expect_err("decision child must reject explicit thinking override");
        assert!(
            thinking_err.to_string().contains("decisionModel"),
            "{thinking_err:#}"
        );

        // Spawn the lightweight decision child and wait for its ready settle.
        let handle = host
            .spawn(RlmSpawnRequest {
                prompt: "ready".to_string(),
                name: Some("decider".to_string()),
                model: None,
                thinking: None,
                cwd: None,
                kind: RlmSpawnKind::Decision,
                spawned_by_request_id: None,
                subagent_effort: None,
                factory: None,
            })
            .await
            .expect("decision child spawns");
        assert_eq!(handle.model, "mock-sys1/decide-v1");

        let settled = host
            .collect(
                vec![handle.rlm_child_id.clone()],
                5_000,
                /*wait_any*/ false,
            )
            .await
            .unwrap();
        assert_eq!(settled.len(), 1);
        assert!(settled[0].settled);
        assert_eq!(
            settled[0].answer_preview.as_deref(),
            Some("Decision child ready.")
        );

        let child_session_id = {
            let children = node.children.lock().await;
            assert!(
                children[0].node.engine.get().is_none(),
                "decision child must not construct a full SessionEngine"
            );
            children[0].node.session_id.clone()
        };

        // Send a decision request via the inline agent messaging controller.
        let controller = InlineMessages(Arc::clone(&node));
        let request_payload = json!({
            "seq": 7,
            "state": { "diff": "clean" },
            "questions": {
                "action": {
                    "type": "choice",
                    "criteria": {
                        "ship": "Ship when checks pass",
                        "hold": "Hold when checks fail"
                    }
                }
            }
        });
        let receipt = controller
            .send_agent_message(AgentMessageSendInput {
                target: child_session_id,
                message: request_payload.to_string(),
                receiver_role: Some(AgentFamilyRelationship::Child),
                delivery_mode: None,
            })
            .await
            .expect("decision request delivers");
        assert_eq!(
            receipt.delivery_status,
            AgentMessageDeliveryStatus::Delivered
        );

        // Wait for the decision child to finish serving and reply to parent.
        let deadline = tokio::time::Instant::now() + Duration::from_secs(15);
        loop {
            let previews = engine.session.agent().steering_previews();
            if previews.len() >= 2 {
                break;
            }
            let notified = node.activity.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if engine.session.agent().steering_previews().len() >= 2 {
                break;
            }
            tokio::time::timeout_at(deadline, notified)
                .await
                .expect("timed out waiting for decision reply");
        }

        let queued = engine.session.agent().remove_queued_messages(|_| true);
        let payloads: Vec<Value> = queued
            .iter()
            .filter_map(|row| match row {
                pa_agent::types::AgentMessage::Custom(custom) => custom
                    .payload
                    .get("details")
                    .and_then(|details| details.get("message"))
                    .and_then(Value::as_str)
                    .and_then(|text| serde_json::from_str::<Value>(text).ok()),
                pa_agent::types::AgentMessage::Standard(_) => None,
            })
            .collect();
        assert!(
            payloads.iter().any(|p| {
                p["type"] == "decision_api.decision"
                    && p["seq"].is_null()
                    && p["note"] == "Decision child ready."
            }),
            "expected ready reply in {payloads:?}"
        );
        assert!(
            payloads.iter().any(|p| {
                p["type"] == "decision_api.decision"
                    && p["seq"] == 7
                    && p["model"] == "mock-sys1/decide-v1"
                    && p["decision"]["choice"] == "ship"
                    && p["decision"]["confidence"] == 0.94
            }),
            "expected seq=7 decision reply in {payloads:?}"
        );
        let paths = captured_paths.lock().unwrap().clone();
        assert_eq!(paths, vec!["POST /systemone HTTP/1.1".to_string()]);

        dispose_inline_subagents(&node).await;
        engine.dispose_kernel().await;
        let _ = server.await;
    }
}
