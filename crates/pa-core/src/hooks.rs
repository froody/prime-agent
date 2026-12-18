//! User-configured deterministic lifecycle hooks (`pre_bash`, `post_bash`,
//! `post_turn`, `on_session_start`), configured ONLY in global user settings
//! (`~/.prime/agent/settings.json`; project settings are stripped on load).
//!
//! Each hook receives a JSON event object on stdin. A non-zero exit from a
//! blocking hook (`pre_bash`) blocks execution and returns its stderr (or
//! stdout if stderr is empty) back to the model as the refusal reason.
//! Observational hooks (`post_bash`, `post_turn`, `on_session_start`) never
//! fail a tool call or turn.
//!
//! Hook stdin/stdout/stderr use temporary files rather than pipes so a hook
//! that forks a background notifier never blocks waiting for pipe EOF.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use pa_agent::agent_loop::{AfterToolCallFn, BeforeToolCallFn};
use pa_agent::types::BeforeToolCallResult;
use serde_json::{json, Map, Value};

use crate::platform::perms::set_private_mode;
use crate::platform::shell::get_shell_config;
use crate::settings::{HookSpec, HooksSettings, SettingsManager};

pub const DEFAULT_HOOK_TIMEOUT_S: f64 = 15.0;
pub const MIN_HOOK_TIMEOUT_S: f64 = 1.0;
pub const MAX_HOOK_TIMEOUT_S: f64 = 120.0;
const MAX_HOOK_STREAM_BYTES: usize = 64 * 1024;
const MAX_HOOK_REASON_CHARS: usize = 1000;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Lifecycle hook event kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HookEvent {
    OnSessionStart,
    PreBash,
    PostBash,
    PostTurn,
}

impl HookEvent {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OnSessionStart => "on_session_start",
            Self::PreBash => "pre_bash",
            Self::PostBash => "post_bash",
            Self::PostTurn => "post_turn",
        }
    }
}

/// Whether a non-zero exit / failure / timeout blocks execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HookMode {
    Blocking,
    Observational,
}

struct NormalizedHook {
    command: String,
    timeout: Duration,
}

fn normalize_specs(specs: &[HookSpec]) -> Vec<NormalizedHook> {
    let mut out = Vec::new();
    for spec in specs {
        let (raw_cmd, raw_timeout) = match spec {
            HookSpec::Command(cmd) => (cmd.as_str(), None),
            HookSpec::Detailed { command, timeout_s } => (command.as_str(), *timeout_s),
        };
        let command = raw_cmd.trim();
        if command.is_empty() {
            continue;
        }
        let timeout_secs = match raw_timeout {
            Some(value) if value.is_finite() => value.clamp(MIN_HOOK_TIMEOUT_S, MAX_HOOK_TIMEOUT_S),
            Some(_) | None => DEFAULT_HOOK_TIMEOUT_S,
        };
        out.push(NormalizedHook {
            command: command.to_string(),
            timeout: Duration::from_secs_f64(timeout_secs),
        });
    }
    out
}

/// Temporary file backing hook stdio. On Unix the path is unlinked immediately
/// after open so forked background processes holding the FD never leave files
/// behind on disk.
struct HookTempFile {
    file: File,
    #[cfg(not(unix))]
    path: PathBuf,
}

impl HookTempFile {
    fn create(tag: &str) -> std::io::Result<Self> {
        let dir = std::env::temp_dir();
        let pid = std::process::id();
        for _ in 0..32 {
            let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = dir.join(format!("pa-hook-{pid}-{seq}-{tag}.tmp"));
            let mut opts = std::fs::OpenOptions::new();
            opts.read(true).write(true).create_new(true);
            set_private_mode(&mut opts);
            match opts.open(&path) {
                Ok(file) => {
                    #[cfg(unix)]
                    {
                        let _ = std::fs::remove_file(&path);
                        return Ok(Self { file });
                    }
                    #[cfg(not(unix))]
                    {
                        return Ok(Self { file, path });
                    }
                }
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(error),
            }
        }
        Err(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "failed to allocate unique temp file for hook stdio",
        ))
    }
}

#[cfg(not(unix))]
impl Drop for HookTempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn read_hook_reason(stderr: &mut File, stdout: &mut File) -> String {
    for stream in [stderr, stdout] {
        if stream.seek(SeekFrom::Start(0)).is_err() {
            continue;
        }
        let mut buf = Vec::new();
        let mut limited = stream.take(MAX_HOOK_STREAM_BYTES as u64);
        if limited.read_to_end(&mut buf).is_err() {
            continue;
        }
        let text = String::from_utf8_lossy(&buf);
        let trimmed = text.trim();
        if !trimmed.is_empty() {
            return trimmed.chars().take(MAX_HOOK_REASON_CHARS).collect();
        }
    }
    String::new()
}

fn format_timeout_secs(timeout: Duration) -> String {
    let secs = timeout.as_secs_f64();
    if (secs - secs.round()).abs() < f64::EPSILON {
        format!("{}", secs as u64)
    } else {
        format!("{secs:.1}")
    }
}

/// Run all `specs` for `event`, feeding `payload` (augmented with `"event"`) as
/// JSON on stdin. When `mode == HookMode::Blocking`, the first non-zero exit,
/// timeout, or spawn failure returns `Some(reason)`.
pub async fn run_event_specs(
    event: HookEvent,
    specs: &[HookSpec],
    payload: Map<String, Value>,
    cwd: Option<&Path>,
    mode: HookMode,
) -> Option<String> {
    let hooks = normalize_specs(specs);
    if hooks.is_empty() {
        return None;
    }

    let mut event_obj = Map::with_capacity(payload.len() + 1);
    event_obj.insert(
        "event".to_string(),
        Value::String(event.as_str().to_string()),
    );
    for (key, value) in payload {
        event_obj.insert(key, value);
    }
    let mut body = serde_json::to_vec(&Value::Object(event_obj)).unwrap_or_default();
    body.push(b'\n');

    let shell = match get_shell_config(None) {
        Ok(shell) => shell,
        Err(error) => {
            return match mode {
                HookMode::Blocking => Some(format!("hook could not run ({error})")),
                HookMode::Observational => None,
            };
        }
    };

    for hook in hooks {
        let result = run_single_hook(&shell, &hook, &body, cwd, mode).await;
        if let Some(reason) = result {
            return Some(reason);
        }
    }
    None
}

async fn run_single_hook(
    shell: &crate::platform::shell::ShellConfig,
    hook: &NormalizedHook,
    body: &[u8],
    cwd: Option<&Path>,
    mode: HookMode,
) -> Option<String> {
    let mut stdin_tmp = match HookTempFile::create("in") {
        Ok(file) => file,
        Err(error) => {
            return match mode {
                HookMode::Blocking => Some(format!("hook could not run ({error})")),
                HookMode::Observational => None,
            };
        }
    };
    if let Err(error) = stdin_tmp
        .file
        .write_all(body)
        .and_then(|()| stdin_tmp.file.flush())
        .and_then(|()| stdin_tmp.file.seek(SeekFrom::Start(0)).map(|_| ()))
    {
        return match mode {
            HookMode::Blocking => Some(format!("hook could not run ({error})")),
            HookMode::Observational => None,
        };
    }

    let mut stdout_tmp = match HookTempFile::create("out") {
        Ok(file) => file,
        Err(error) => {
            return match mode {
                HookMode::Blocking => Some(format!("hook could not run ({error})")),
                HookMode::Observational => None,
            };
        }
    };
    let mut stderr_tmp = match HookTempFile::create("err") {
        Ok(file) => file,
        Err(error) => {
            return match mode {
                HookMode::Blocking => Some(format!("hook could not run ({error})")),
                HookMode::Observational => None,
            };
        }
    };

    let (stdin_fd, stdout_fd, stderr_fd) = match (
        stdin_tmp.file.try_clone(),
        stdout_tmp.file.try_clone(),
        stderr_tmp.file.try_clone(),
    ) {
        (Ok(i), Ok(o), Ok(e)) => (i, o, e),
        (Err(error), _, _) | (_, Err(error), _) | (_, _, Err(error)) => {
            return match mode {
                HookMode::Blocking => Some(format!("hook could not run ({error})")),
                HookMode::Observational => None,
            };
        }
    };

    let mut cmd = tokio::process::Command::new(&shell.shell);
    cmd.args(&shell.args)
        .arg(&hook.command)
        .stdin(Stdio::from(stdin_fd))
        .stdout(Stdio::from(stdout_fd))
        .stderr(Stdio::from(stderr_fd));
    crate::platform::process::set_no_window(cmd.as_std_mut());
    if let Some(dir) = cwd.filter(|path| path.is_dir()) {
        cmd.current_dir(dir);
    }

    let mut child = match cmd.spawn() {
        Ok(child) => child,
        Err(error) => {
            return match mode {
                HookMode::Blocking => Some(format!("hook could not run ({error})")),
                HookMode::Observational => None,
            };
        }
    };

    // Temp files, not pipes: `child.wait()` returns as soon as the direct hook
    // process exits, even if it spawned a background process that kept stdio open.
    match tokio::time::timeout(hook.timeout, child.wait()).await {
        Ok(Ok(status)) => {
            if mode == HookMode::Blocking && !status.success() {
                let reason = read_hook_reason(&mut stderr_tmp.file, &mut stdout_tmp.file);
                if !reason.is_empty() {
                    return Some(reason);
                }
                return Some(match status.code() {
                    Some(code) => format!("hook exited with status {code}"),
                    None => "hook terminated by signal".to_string(),
                });
            }
            None
        }
        Ok(Err(error)) => match mode {
            HookMode::Blocking => Some(format!("hook could not run ({error})")),
            HookMode::Observational => None,
        },
        Err(_elapsed) => {
            let _ = child.start_kill();
            let _ = child.wait().await;
            match mode {
                HookMode::Blocking => {
                    let secs = format_timeout_secs(hook.timeout);
                    Some(format!("hook timed out after {secs}s"))
                }
                HookMode::Observational => None,
            }
        }
    }
}

/// Session-scoped runner for user lifecycle hooks, reading exclusively from
/// global user settings.
pub struct HookRunner {
    settings: Arc<Mutex<SettingsManager>>,
    session_id: String,
    cwd: PathBuf,
    bash_starts: Mutex<HashMap<String, Instant>>,
}

impl HookRunner {
    #[must_use]
    pub fn new(settings: Arc<Mutex<SettingsManager>>, session_id: String, cwd: PathBuf) -> Self {
        Self {
            settings,
            session_id,
            cwd,
            bash_starts: Mutex::new(HashMap::new()),
        }
    }

    fn hooks_settings(&self) -> HooksSettings {
        self.settings
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get_hooks()
    }

    /// Fire `on_session_start` asynchronously if configured. Never blocks
    /// session startup.
    pub fn spawn_session_start(self: &Arc<Self>) {
        let specs = self.hooks_settings().on_session_start;
        if specs.is_empty() {
            return;
        }
        let runner = Arc::clone(self);
        tokio::spawn(async move {
            let mut payload = Map::new();
            payload.insert("session".into(), json!(runner.session_id));
            payload.insert("cwd".into(), json!(runner.cwd.display().to_string()));
            let _ = run_event_specs(
                HookEvent::OnSessionStart,
                &specs,
                payload,
                Some(&runner.cwd),
                HookMode::Observational,
            )
            .await;
        });
    }

    /// Run `pre_bash` hooks for `command`. Returns `Some(reason)` if blocked.
    pub async fn run_pre_bash(&self, command: &str) -> Option<String> {
        let specs = self.hooks_settings().pre_bash;
        if specs.is_empty() {
            return None;
        }
        let mut payload = Map::new();
        payload.insert("session".into(), json!(self.session_id));
        payload.insert("cwd".into(), json!(self.cwd.display().to_string()));
        payload.insert("command".into(), json!(command));
        run_event_specs(
            HookEvent::PreBash,
            &specs,
            payload,
            Some(&self.cwd),
            HookMode::Blocking,
        )
        .await
    }

    /// Run `post_bash` hooks observationally.
    pub async fn run_post_bash(&self, command: &str, exit_code: i64, duration_s: f64) {
        let specs = self.hooks_settings().post_bash;
        if specs.is_empty() {
            return;
        }
        let duration_s = (duration_s * 1000.0).round() / 1000.0;
        let mut payload = Map::new();
        payload.insert("session".into(), json!(self.session_id));
        payload.insert("cwd".into(), json!(self.cwd.display().to_string()));
        payload.insert("command".into(), json!(command));
        payload.insert("exit_code".into(), json!(exit_code));
        payload.insert("duration_s".into(), json!(duration_s));
        let _ = run_event_specs(
            HookEvent::PostBash,
            &specs,
            payload,
            Some(&self.cwd),
            HookMode::Observational,
        )
        .await;
    }

    /// Run `post_turn` hooks observationally.
    pub async fn run_post_turn(&self, status: &str, elapsed_s: f64) {
        let specs = self.hooks_settings().post_turn;
        if specs.is_empty() {
            return;
        }
        let elapsed_s = (elapsed_s * 10.0).round() / 10.0;
        let mut payload = Map::new();
        payload.insert("session".into(), json!(self.session_id));
        payload.insert("cwd".into(), json!(self.cwd.display().to_string()));
        payload.insert("status".into(), json!(status));
        payload.insert("elapsed_s".into(), json!(elapsed_s));
        let _ = run_event_specs(
            HookEvent::PostTurn,
            &specs,
            payload,
            Some(&self.cwd),
            HookMode::Observational,
        )
        .await;
    }

    /// Wrap the agent loop's `before_tool_call` hook: deterministic user
    /// `pre_bash` runs before `inner` so a blocked command skips any downstream
    /// risk-gate call.
    #[must_use]
    pub fn wrap_before_tool_call(
        self: &Arc<Self>,
        inner: Option<BeforeToolCallFn>,
    ) -> BeforeToolCallFn {
        let runner = Arc::clone(self);
        Arc::new(move |context, signal| {
            let runner = Arc::clone(&runner);
            let inner = inner.clone();
            Box::pin(async move {
                if context.tool_call.name == "bash" {
                    let command = context
                        .args
                        .get("command")
                        .and_then(Value::as_str)
                        .unwrap_or_default();
                    if let Some(reason) = runner.run_pre_bash(command).await {
                        return Ok(Some(BeforeToolCallResult {
                            block: true,
                            reason: Some(reason),
                        }));
                    }
                    runner
                        .bash_starts
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .insert(context.tool_call.id.clone(), Instant::now());
                }
                match inner {
                    Some(hook) => hook(context, signal).await,
                    None => Ok(None),
                }
            })
        })
    }

    /// Wrap the agent loop's `after_tool_call` hook: runs `inner` and fires
    /// observational `post_bash` hooks for `"bash"` tool calls without mutating
    /// the tool result.
    #[must_use]
    pub fn wrap_after_tool_call(
        self: &Arc<Self>,
        inner: Option<AfterToolCallFn>,
    ) -> AfterToolCallFn {
        let runner = Arc::clone(self);
        Arc::new(move |context, signal| {
            let runner = Arc::clone(&runner);
            let inner = inner.clone();
            Box::pin(async move {
                if context.tool_call.name == "bash" {
                    let command = context
                        .args
                        .get("command")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string();
                    let exit_code = context
                        .result
                        .details
                        .get("exitCode")
                        .or_else(|| context.result.details.get("exit_code"))
                        .and_then(Value::as_i64)
                        .unwrap_or_else(|| i64::from(context.is_error));
                    let duration_s = runner
                        .bash_starts
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .remove(&context.tool_call.id)
                        .map_or(0.0, |started| started.elapsed().as_secs_f64());
                    runner.run_post_bash(&command, exit_code, duration_s).await;
                }
                match inner {
                    Some(hook) => hook(context, signal).await,
                    None => Ok(None),
                }
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::{InMemorySettingsStorage, SettingsScope, SettingsStorage};

    fn settings_with(
        global_json: &Value,
        project_json: Option<&Value>,
    ) -> Arc<Mutex<SettingsManager>> {
        let storage = Arc::new(InMemorySettingsStorage::default());
        storage
            .with_lock(SettingsScope::Global, &mut |_| {
                Some(global_json.to_string())
            })
            .unwrap();
        if let Some(project) = project_json {
            storage
                .with_lock(SettingsScope::Project, &mut |_| Some(project.to_string()))
                .unwrap();
        }
        Arc::new(Mutex::new(SettingsManager::from_storage(storage)))
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn pre_bash_blocks_with_stderr_and_receives_json_on_stdin() {
        let tmp = tempfile::tempdir().unwrap();
        let captured = tmp.path().join("payload.json");
        let script = format!(
            "cat > '{}'; echo 'blocked: forbidden command' >&2; exit 2",
            captured.display()
        );
        let settings = settings_with(
            &json!({
                "hooks": {
                    "pre_bash": [{"command": script, "timeout_s": 20}]
                }
            }),
            None,
        );
        let runner = HookRunner::new(settings, "sess-1".into(), tmp.path().to_path_buf());
        let reason = runner.run_pre_bash("rm -rf /tmp/nope").await;
        assert_eq!(reason.as_deref(), Some("blocked: forbidden command"));

        let payload: Value =
            serde_json::from_str(&std::fs::read_to_string(&captured).unwrap()).unwrap();
        assert_eq!(payload["event"], "pre_bash");
        assert_eq!(payload["session"], "sess-1");
        assert_eq!(payload["command"], "rm -rf /tmp/nope");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn pre_bash_falls_back_to_stdout_when_stderr_empty_and_allows_on_zero() {
        let tmp = tempfile::tempdir().unwrap();
        let settings = settings_with(
            &json!({
                "hooks": {
                    "pre_bash": ["echo 'stdout reason'; exit 1"]
                }
            }),
            None,
        );
        let runner = HookRunner::new(settings, "sess-2".into(), tmp.path().to_path_buf());
        assert_eq!(
            runner.run_pre_bash("echo hi").await.as_deref(),
            Some("stdout reason")
        );

        let allow_settings = settings_with(
            &json!({
                "hooks": {
                    "pre_bash": "exit 0"
                }
            }),
            None,
        );
        let allow_runner =
            HookRunner::new(allow_settings, "sess-2".into(), tmp.path().to_path_buf());
        assert_eq!(allow_runner.run_pre_bash("echo hi").await, None);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn hook_with_forked_background_child_does_not_hang_waiting_for_pipe_eof() {
        let tmp = tempfile::tempdir().unwrap();
        let pid_file = tmp.path().join("bg.pid");
        // Background child intentionally inherits stdout/stderr and sleeps 30s.
        // With pipe-based capture this would block until the 10s timeout; with
        // temp files it returns immediately after the hook shell exits.
        let script = format!("sleep 30 & echo $! > '{}'; exit 0", pid_file.display());
        let settings = settings_with(
            &json!({
                "hooks": {
                    "post_turn": [{"command": script, "timeout_s": 20}]
                }
            }),
            None,
        );
        let runner = HookRunner::new(settings, "sess-bg".into(), tmp.path().to_path_buf());
        let started = Instant::now();
        runner.run_post_turn("completed", 1.2).await;
        let elapsed = started.elapsed();

        // Clean up the background sleep process so the test leaves no stray sleeper.
        if let Ok(pid_str) = std::fs::read_to_string(&pid_file) {
            if let Ok(pid) = pid_str.trim().parse::<i32>() {
                let _ = nix::sys::signal::kill(
                    nix::unistd::Pid::from_raw(pid),
                    nix::sys::signal::Signal::SIGKILL,
                );
            }
        }

        assert!(
            elapsed < Duration::from_secs(15),
            "hook with background child hung for {elapsed:?} waiting for stdio EOF"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn project_settings_hooks_are_ignored() {
        let tmp = tempfile::tempdir().unwrap();
        let marker = tmp.path().join("project-hook-ran");
        let settings = settings_with(
            &json!({}),
            Some(&json!({
                "hooks": {
                    "pre_bash": [format!("touch '{}'; exit 1", marker.display())],
                    "post_bash": [format!("touch '{}'", marker.display())],
                    "post_turn": [format!("touch '{}'", marker.display())]
                }
            })),
        );
        let runner = HookRunner::new(settings, "sess-proj".into(), tmp.path().to_path_buf());
        assert_eq!(runner.run_pre_bash("echo safe").await, None);
        runner.run_post_bash("echo safe", 0, 0.1).await;
        runner.run_post_turn("completed", 0.5).await;
        assert!(!marker.exists(), "project settings hook must never execute");
    }
}
