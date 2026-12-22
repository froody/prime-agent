//! The `subagentEffort` step-down contract: a spawned child inherits the
//! parent's resolved effort one rung down, an explicit spawn override wins,
//! and a parent without the knob sends no key.

use super::*;
use crate::protocol::{response_failure, response_success};
use pa_core::session_engine::rlm_host::RlmSpawnKind;
use pa_types::ai::SubagentEffort;
use pa_types::platform::transport::bind_transport;
use serde_json::{json, Value};
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::mpsc;

/// A fake supervisor that echoes every `create` command it receives.
/// The restricted dir guard moves into the accept task, keeping the
/// socket's directory alive (and 0700) for the connection's lifetime.
async fn recording_supervisor(
    dir: tempfile::TempDir,
    socket: std::path::PathBuf,
    seen_tx: mpsc::UnboundedSender<Value>,
) {
    let listener = bind_transport(&socket).await.unwrap();
    tokio::spawn(async move {
        let _dir = dir;
        loop {
            let Ok(stream) = listener.accept().await else {
                return;
            };
            let seen_tx = seen_tx.clone();
            tokio::spawn(async move {
                let (reader, mut writer) = stream.split();
                let mut reader = BufReader::new(reader);
                writer
                    .write_all(
                        b"{\"type\":\"daemon_hello\",\"protocol\":{\"name\":\"prime-agent.daemon\",\"version\":7}}\n",
                    )
                    .await
                    .unwrap();
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).await.unwrap() == 0 {
                        return;
                    }
                    let value: Value = serde_json::from_str(line.trim()).unwrap();
                    let id = value["id"].as_str().unwrap_or_default().to_string();
                    let command = value["command"].clone();
                    let command_type: &str = command["type"].as_str().unwrap_or_default();
                    let response = match command_type {
                        "create" => {
                            let _ = seen_tx.send(command.clone());
                            let session_name = command["name"].as_str().unwrap_or_default();
                            response_success(
                                Some(&id),
                                command_type,
                                Some(json!({
                                    "activeSessionId": "child-live",
                                    "sessionId": "child-file",
                                    "sessionFile": "/tmp/child.jsonl",
                                    "sessionName": session_name,
                                })),
                            )
                        }
                        "prompt" | "wait_for_idle" | "kill" => {
                            response_success(Some(&id), command_type, None)
                        }
                        "get_state" => response_success(
                            Some(&id),
                            command_type,
                            Some(json!({
                                "isStreaming": false,
                                "sessionActions": { "queuedCount": 0 },
                            })),
                        ),
                        other => response_failure(Some(&id), other, "unexpected command", None),
                    };
                    let mut line = serde_json::to_string(&response).unwrap();
                    line.push('\n');
                    if writer.write_all(line.as_bytes()).await.is_err() {
                        return;
                    }
                }
            });
        }
    });
}

async fn sessions_recording_creates(
    seen_tx: mpsc::UnboundedSender<Value>,
    subagent_effort: Option<SubagentEffort>,
) -> SupervisorChildSessions {
    // A restricted dir: the transport refuses world-writable socket dirs.
    let dir = crate::test_support::restricted_temp_dir();
    let socket = dir.path().join("supervisor.sock");
    recording_supervisor(dir, socket.clone(), seen_tx).await;
    let link = Arc::new(crate::supervisor_link::SupervisorLink::new(socket));
    let sessions = SupervisorChildSessions::new(
        link,
        std::env::temp_dir(),
        "parent-live".to_string(),
        std::sync::Arc::new(crate::model_allowlist::ModelRefusalTelemetry::new(
            std::env::temp_dir(),
            /*telemetry_disabled*/ true,
        )),
        String::new(),
    );
    sessions.set_identity(ParentIdentity {
        model: Some("mock/mock-1".to_string()),
        cwd: Some(std::env::temp_dir().to_string_lossy().to_string()),
        subagent_effort,
        ..ParentIdentity::with_default_depth()
    });
    sessions
}

fn spawn_request(name: &str, subagent_effort: Option<SubagentEffort>) -> RlmSpawnRequest {
    RlmSpawnRequest {
        prompt: "ship the lane".to_string(),
        name: Some(name.to_string()),
        model: None,
        thinking: None,
        subagent_effort,
        kind: RlmSpawnKind::Subagent,
        cwd: None,
        spawned_by_request_id: None,
        factory: None,
    }
}

async fn spawned_create_config(
    parent_effort: Option<SubagentEffort>,
    request_effort: Option<SubagentEffort>,
) -> Value {
    let (seen_tx, mut seen_rx) = mpsc::unbounded_channel();
    let sessions = sessions_recording_creates(seen_tx, parent_effort).await;
    sessions
        .spawn(spawn_request("worker", request_effort))
        .await
        .expect("spawn admission");
    seen_rx
        .recv()
        .await
        .expect("the create must reach the recording supervisor")["config"]
        .clone()
}

#[tokio::test]
async fn a_child_inherits_the_parent_effort_stepped_down() {
    let config = spawned_create_config(Some(SubagentEffort::High), None).await;
    assert_eq!(config["subagentEffort"], json!("medium"));
    let config = spawned_create_config(Some(SubagentEffort::Medium), None).await;
    assert_eq!(config["subagentEffort"], json!("low"));
    let config = spawned_create_config(Some(SubagentEffort::Low), None).await;
    assert_eq!(config["subagentEffort"], json!("off"));
    // `off` stays `off`: the floor is exact.
    let config = spawned_create_config(Some(SubagentEffort::Off), None).await;
    assert_eq!(config["subagentEffort"], json!("off"));
}

#[tokio::test]
async fn an_explicit_spawn_override_wins_over_the_step_down() {
    let config = spawned_create_config(Some(SubagentEffort::High), Some(SubagentEffort::Low)).await;
    assert_eq!(config["subagentEffort"], json!("low"));
}

#[tokio::test]
async fn a_parent_without_the_effort_sends_no_key() {
    let config = spawned_create_config(None, None).await;
    assert!(config.get("subagentEffort").is_none());
}

/// A refinement child never inherits the effort: its engine refuses every
/// spawn, so the inherited layer's fan-out instructions would only
/// mislead it (`refine_children.rs` spawns with no override, so the
/// inheritance alone would pin `medium` under a `high` parent).
#[tokio::test]
async fn a_refine_child_never_inherits_the_effort() {
    let (seen_tx, mut seen_rx) = mpsc::unbounded_channel();
    let sessions = sessions_recording_creates(seen_tx, Some(SubagentEffort::High)).await;
    let mut request = spawn_request("refine-child", None);
    request.kind = RlmSpawnKind::Refine;
    sessions.spawn(request).await.expect("spawn admission");
    let config = seen_rx
        .recv()
        .await
        .expect("the create must reach the recording supervisor")["config"]
        .clone();
    assert!(
        config.get("subagentEffort").is_none(),
        "the refine child carries no effort layer: {config}"
    );
}

#[tokio::test]
async fn subagent_default_model_applies_only_to_unpinned_subagent_spawns() {
    let agent_dir = tempfile::TempDir::new().unwrap();
    let cwd = tempfile::TempDir::new().unwrap();
    std::fs::write(
        agent_dir.path().join("models.json"),
        json!({
            "providers": {
                "test-provider": {
                    "baseUrl": "http://localhost:9",
                    "apiKey": "test-key",
                    "api": "openai-completions",
                    "models": [
                        { "id": "planner", "name": "Planner", "contextWindow": 1000, "maxTokens": 100 },
                        { "id": "executor", "name": "Executor", "contextWindow": 1000, "maxTokens": 100 }
                    ]
                }
            }
        })
        .to_string(),
    )
    .unwrap();
    std::fs::write(
        agent_dir.path().join("settings.json"),
        json!({ "subagentDefaultModel": "test-provider/executor" }).to_string(),
    )
    .unwrap();

    let (seen_tx, mut seen_rx) = mpsc::unbounded_channel();
    let sock_dir = crate::test_support::restricted_temp_dir();
    let socket = sock_dir.path().join("supervisor.sock");
    recording_supervisor(sock_dir, socket.clone(), seen_tx).await;
    let link = Arc::new(crate::supervisor_link::SupervisorLink::new(socket));
    let sessions = SupervisorChildSessions::new(
        link,
        agent_dir.path().to_path_buf(),
        "parent-live".to_string(),
        Arc::new(crate::model_allowlist::ModelRefusalTelemetry::new(
            agent_dir.path().to_path_buf(),
            /*telemetry_disabled*/ true,
        )),
        String::new(),
    );
    sessions.set_identity(ParentIdentity {
        model: Some("test-provider/planner".to_string()),
        cwd: Some(cwd.path().to_string_lossy().to_string()),
        ..ParentIdentity::with_default_depth()
    });

    // 1. Unpinned subagent spawn uses subagentDefaultModel.
    sessions
        .spawn(spawn_request("default-child", None))
        .await
        .expect("default spawn");
    let c1 = seen_rx.recv().await.expect("create 1")["config"].clone();
    assert_eq!(c1["provider"], "test-provider");
    assert_eq!(c1["model"], "executor");

    // 2. Explicit model overrides subagentDefaultModel.
    let mut pinned = spawn_request("pinned-child", None);
    pinned.model = Some("test-provider/planner".to_string());
    sessions.spawn(pinned).await.expect("pinned spawn");
    let c2 = seen_rx.recv().await.expect("create 2")["config"].clone();
    assert_eq!(c2["provider"], "test-provider");
    assert_eq!(c2["model"], "planner");

    // 3. Refine spawn ignores subagentDefaultModel and inherits parent.
    let mut refine = spawn_request("refine-child", None);
    refine.kind = RlmSpawnKind::Refine;
    sessions.spawn(refine).await.expect("refine spawn");
    let c3 = seen_rx.recv().await.expect("create 3")["config"].clone();
    assert_eq!(c3["provider"], "test-provider");
    assert_eq!(c3["model"], "planner");
}
