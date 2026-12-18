// The fleet-uniform integration-test disposition (see src/lib.rs): engine
// futures are large and the end-to-end scenario reads best as one test.
#![allow(clippy::large_futures, clippy::too_many_lines)]

//! End-to-end verification of per-turn snapshots, `tools_gate`, `/diff`, and
//! 3-way-merge `/undo` through `create_session` + `execute_session_command`.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use pa_agent::abort::AbortSignal;
use pa_agent::types::{AgentTool, AgentToolResult, AgentToolUpdateCallback};
use pa_ai::faux::{
    faux_assistant_message, faux_assistant_text_message, faux_text, faux_tool_call,
    register_faux_provider, FauxAssistantMessageOptions, FauxModelDefinition, FauxResponseStep,
    RegisterFauxProviderOptions,
};
use pa_core::session::manager::SessionManager;
use pa_core::session_engine::engine::{create_session, SessionEngine, SessionEngineConfig};
use pa_core::session_engine::provider_adapter::{json_round_trip, real_stream_fn};
use pa_core::session_engine::session_commands::{
    execute_session_command, SessionCommandExecution, SessionCommandParams,
};
use pa_core::session_engine::{PromptOptions, PromptOutcome};
use pa_types::ai::{ModelInput, StopReason, UserContent};
use serde_json::json;

fn git(dir: &Path, args: &[&str]) {
    let output = Command::new("git")
        .current_dir(dir)
        .args(["-c", "user.name=Test", "-c", "user.email=test@example.com"])
        .args(args)
        .output()
        .expect("git command should run");
    assert!(
        output.status.success(),
        "git {:?} failed: {}",
        args,
        String::from_utf8_lossy(&output.stderr)
    );
}

struct WriteFileTool {
    workdir: PathBuf,
    parameters: serde_json::Value,
}

impl AgentTool for WriteFileTool {
    fn name(&self) -> &'static str {
        "write_file"
    }
    fn description(&self) -> &'static str {
        "write a file inside workdir"
    }
    fn parameters(&self) -> &serde_json::Value {
        &self.parameters
    }
    fn execute(
        self: Arc<Self>,
        _tool_call_id: String,
        params: serde_json::Value,
        _signal: AbortSignal,
        _on_update: AgentToolUpdateCallback,
    ) -> pa_agent::BoxFut<'static, anyhow::Result<AgentToolResult>> {
        Box::pin(async move {
            let rel = params["path"].as_str().expect("path param");
            let content = params["content"].as_str().expect("content param");
            std::fs::write(self.workdir.join(rel), content)?;
            Ok(AgentToolResult::text(format!("wrote {rel}")))
        })
    }
}

async fn run_slash(
    engine: &SessionEngine,
    model: &pa_ai::types::Model,
    text: &str,
) -> SessionCommandExecution {
    let PromptOutcome::SessionCommand(command) = engine
        .session
        .prompt(text, PromptOptions::default())
        .await
        .expect("slash prompt")
    else {
        panic!("{text} should be classified as a session command");
    };
    let mut autonomous = pa_core::autonomous::create_autonomous_runtime_state(None, None);
    execute_session_command(
        engine,
        &mut SessionCommandParams {
            model: &json_round_trip(model).unwrap(),
            compaction_abort: None,
            api_key: None,
            autonomous: &mut autonomous,
        },
        &command,
        &[],
    )
    .await
}

fn result_text(execution: &SessionCommandExecution) -> String {
    let last = execution.messages.last().expect("result row");
    match &last.content {
        UserContent::Text(text) => text.clone(),
        UserContent::Blocks(_) => panic!("expected text content"),
    }
}

#[tokio::test]
async fn session_snapshots_gate_tools_diff_and_three_way_undo_end_to_end() {
    let dir = tempfile::tempdir().unwrap();
    let agent_dir = dir.path().join("agent");
    let repo_dir = dir.path().join("repo");
    std::fs::create_dir_all(&agent_dir).unwrap();
    std::fs::create_dir_all(&repo_dir).unwrap();
    git(&repo_dir, &["init", "-q"]);

    let mut initial = String::new();
    for n in 1..=12 {
        writeln!(initial, "line {n}").unwrap();
    }
    std::fs::write(repo_dir.join("notes.txt"), &initial).unwrap();
    git(&repo_dir, &["add", "notes.txt"]);
    git(&repo_dir, &["commit", "-q", "-m", "initial"]);

    let after_turn1 = initial.replacen("line 1\n", "AGENT TURN 1\n", 1);

    let main = register_faux_provider(RegisterFauxProviderOptions {
        api: Some("snapshots-e2e".to_string()),
        provider: Some("snapshots-e2e".to_string()),
        models: Some(vec![FauxModelDefinition {
            id: "main-1".to_string(),
            name: Some("main-1".to_string()),
            reasoning: Some(false),
            input: Some(vec![ModelInput::Text]),
            cost: None,
            context_window: Some(200_000),
            max_tokens: Some(4_096),
        }]),
        ..Default::default()
    });
    main.set_responses(vec![
        // Turn 1: agent calls write_file (gated by tools_gate until turn-start snapshot finishes).
        FauxResponseStep::Message(faux_assistant_message(
            vec![
                faux_text("editing notes.txt"),
                faux_tool_call(
                    "write_file",
                    &json!({ "path": "notes.txt", "content": after_turn1 }),
                    Some("call-write-1"),
                ),
            ],
            FauxAssistantMessageOptions {
                stop_reason: Some(StopReason::ToolUse),
                ..Default::default()
            },
        )),
        FauxResponseStep::Message(faux_assistant_text_message(
            "Updated line 1.",
            FauxAssistantMessageOptions::default(),
        )),
    ]);

    let model = main.get_model();
    let session_dir = dir.path().join("sessions").join("project");
    let manager = SessionManager::persisted(&repo_dir, &session_dir);
    let engine = create_session(SessionEngineConfig {
        cwd: repo_dir.clone(),
        agent_dir,
        model: Some(json_round_trip(&model).unwrap()),
        stream_fn: Some(real_stream_fn(None, model.clone())),
        tools: vec![Arc::new(WriteFileTool {
            workdir: repo_dir.clone(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "content": { "type": "string" }
                },
                "required": ["path", "content"]
            }),
        })],
        session_manager: Some(manager),
        ..Default::default()
    })
    .await
    .unwrap();

    // Run turn 1.
    engine
        .session
        .prompt("edit line 1 of notes.txt", PromptOptions::default())
        .await
        .unwrap();
    engine.session.agent().wait_for_idle().await;

    // `/diff` reports the turn's changes cleanly with severity = "diff".
    let diff_exec = run_slash(&engine, &model, "/diff").await;
    assert_eq!(diff_exec.error, None);
    let diff_row = diff_exec.messages.last().unwrap();
    assert_eq!(
        diff_row
            .details
            .as_ref()
            .and_then(|d| d.get("severity"))
            .and_then(serde_json::Value::as_str),
        Some("diff")
    );
    let diff_body = result_text(&diff_exec);
    assert!(diff_body.contains("notes.txt"), "{diff_body}");
    assert!(diff_body.contains("-line 1"), "{diff_body}");
    assert!(diff_body.contains("+AGENT TURN 1"), "{diff_body}");

    // Human edits line 12 concurrently after the turn ends.
    let with_human = after_turn1.replacen("line 12\n", "HUMAN LINE 12\n", 1);
    std::fs::write(repo_dir.join("notes.txt"), &with_human).unwrap();

    // `/undo` reverts ONLY the agent's line 1 while preserving the human's line 12.
    let undo_exec = run_slash(&engine, &model, "/undo").await;
    assert_eq!(undo_exec.error, None);
    let undo_body = result_text(&undo_exec);
    assert!(
        undo_body.contains("Preserved your non-overlapping edits in: notes.txt"),
        "{undo_body}"
    );
    let final_notes = std::fs::read_to_string(repo_dir.join("notes.txt")).unwrap();
    assert!(final_notes.starts_with("line 1\n"), "{final_notes}");
    assert!(final_notes.ends_with("HUMAN LINE 12\n"), "{final_notes}");

    main.unregister();
}
