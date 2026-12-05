//! Headless integration tests for the interactive tool-confirmation overlay:
//! `tool_confirmation_request` mounts the multi-option confirm panel, user choice
//! (or Esc -> Deny) sends `resolve_tool_confirmation` and closes it, and
//! `tool_confirmation_resolved` dismisses the matching overlay.
#![cfg(unix)]

mod support;

use std::sync::{Arc, Mutex};

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use pa_tui::interactive::{HeadlessPlan, HeadlessStep};
use pa_types::daemon::{
    TOOL_CONFIRMATION_REQUEST_EVENT_TYPE, TOOL_CONFIRMATION_RESOLVED_EVENT_TYPE,
};
use serde_json::{json, Value};

use support::{
    accept_within_idle_window, attach_response, create_response, detach_response, options,
    run_headless, serve_connection, write_json, MockSupervisor, Request,
};

fn key(code: KeyCode) -> KeyEvent {
    KeyEvent::new(code, KeyModifiers::NONE)
}

fn confirmation_request_event(request_id: &str) -> Value {
    json!({
        "type": "session_event",
        "activeSessionId": "s1",
        "event": {
            "type": TOOL_CONFIRMATION_REQUEST_EVENT_TYPE,
            "requestId": request_id,
            "toolCallId": "call-1",
            "toolName": "bash",
            "summary": "rm -rf /tmp/demo",
            "riskReason": "Destructive file deletion",
            "confidence": 0.92,
            "options": ["approve_once", "approve_session", "deny"],
        },
    })
}

fn confirmation_resolved_event(request_id: &str, decision: &str) -> Value {
    json!({
        "type": "session_event",
        "activeSessionId": "s1",
        "event": {
            "type": TOOL_CONFIRMATION_RESOLVED_EVENT_TYPE,
            "requestId": request_id,
            "decision": decision,
        },
    })
}

fn serve_confirmation_scenario(
    supervisor: &MockSupervisor,
    recorded: &Mutex<Vec<Value>>,
    on_attach_events: &[Value],
) {
    let Some(stream) = accept_within_idle_window(&supervisor.listener) else {
        return;
    };
    serve_connection(stream, &[], |writer, Request { id, kind, command }| {
        match kind {
            "create" => write_json(writer, &create_response(id)),
            "attach" => {
                write_json(writer, &attach_response(id, "confirm session"));
                for event in on_attach_events {
                    write_json(writer, event);
                }
            }
            "resolve_tool_confirmation" => {
                recorded.lock().expect("recorded lock").push(command);
                write_json(
                    writer,
                    &json!({
                        "type": "response",
                        "id": id,
                        "command": "resolve_tool_confirmation",
                        "success": true,
                        "data": {},
                    }),
                );
            }
            "detach" => write_json(writer, &detach_response(id)),
            _ => return false,
        }
        true
    });
}

#[test]
fn tool_confirmation_request_opens_overlay_and_sends_selected_decision() {
    let recorded = Arc::new(Mutex::new(Vec::new()));
    let recorded_for_mock = recorded.clone();
    let plan = HeadlessPlan {
        steps: vec![
            HeadlessStep::WaitRender {
                needle: "Confirm tool: bash".into(),
                timeout_ms: 5000,
            },
            HeadlessStep::Key(key(KeyCode::Down)),
            HeadlessStep::WaitRender {
                needle: "› Approve for session".into(),
                timeout_ms: 5000,
            },
            HeadlessStep::Key(key(KeyCode::Enter)),
            // Closing the overlay restores the editor prompt frame.
            HeadlessStep::WaitRender {
                needle: "confirm session".into(),
                timeout_ms: 5000,
            },
            HeadlessStep::Key(key(KeyCode::Char('x'))),
            HeadlessStep::WaitRender {
                needle: "x".into(),
                timeout_ms: 5000,
            },
        ],
        width: 100,
        height: 30,
    };

    let outcome = run_headless(plan, options, |socket| {
        let supervisor = MockSupervisor::bind(socket);
        let events = vec![confirmation_request_event("req-42")];
        move || serve_confirmation_scenario(&supervisor, &recorded_for_mock, &events)
    });

    assert!(outcome
        .frames
        .iter()
        .any(|frame| frame.contains("rm -rf /tmp/demo")
            && frame.contains("Risk: Destructive file deletion (confidence 92%)")));
    let commands = recorded.lock().expect("recorded lock");
    assert_eq!(commands.len(), 1);
    assert_eq!(commands[0]["activeSessionId"], "s1");
    assert_eq!(commands[0]["requestId"], "req-42");
    assert_eq!(commands[0]["decision"], "approve_session");
}

#[test]
fn tool_confirmation_escape_sends_deny_and_closes_overlay() {
    let recorded = Arc::new(Mutex::new(Vec::new()));
    let recorded_for_mock = recorded.clone();
    let plan = HeadlessPlan {
        steps: vec![
            HeadlessStep::WaitRender {
                needle: "Confirm tool: bash".into(),
                timeout_ms: 5000,
            },
            HeadlessStep::Key(key(KeyCode::Esc)),
            HeadlessStep::Key(key(KeyCode::Char('z'))),
            HeadlessStep::WaitRender {
                needle: "z".into(),
                timeout_ms: 5000,
            },
        ],
        width: 100,
        height: 30,
    };

    let _outcome = run_headless(plan, options, |socket| {
        let supervisor = MockSupervisor::bind(socket);
        let events = vec![confirmation_request_event("req-esc")];
        move || serve_confirmation_scenario(&supervisor, &recorded_for_mock, &events)
    });

    let commands = recorded.lock().expect("recorded lock");
    assert_eq!(commands.len(), 1);
    assert_eq!(commands[0]["requestId"], "req-esc");
    assert_eq!(commands[0]["decision"], "deny");
}

#[test]
fn tool_confirmation_resolved_dismisses_matching_overlay_only() {
    let recorded = Arc::new(Mutex::new(Vec::new()));
    let recorded_for_mock = recorded.clone();
    let plan = HeadlessPlan {
        steps: vec![
            // After a mismatched resolved event + a matching resolved event, the overlay is
            // dismissed and typing lands directly in the editor.
            HeadlessStep::WaitRender {
                needle: "confirm session".into(),
                timeout_ms: 5000,
            },
            HeadlessStep::Key(key(KeyCode::Char('k'))),
            HeadlessStep::WaitRender {
                needle: "k".into(),
                timeout_ms: 5000,
            },
        ],
        width: 100,
        height: 30,
    };

    let outcome = run_headless(plan, options, |socket| {
        let supervisor = MockSupervisor::bind(socket);
        let events = vec![
            confirmation_request_event("req-live"),
            confirmation_resolved_event("req-other", "deny"),
            confirmation_resolved_event("req-live", "approve_once"),
        ];
        move || serve_confirmation_scenario(&supervisor, &recorded_for_mock, &events)
    });

    assert!(recorded.lock().expect("recorded lock").is_empty());
    let last_frame = outcome.frames.last().expect("final frame");
    assert!(
        !last_frame.contains("Confirm tool: bash"),
        "expected resolved overlay to be dismissed:
{last_frame}"
    );
}
