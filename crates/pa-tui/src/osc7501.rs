//! Herdr-core (`hc`) OSC 7501 status reporting.
//!
//! Unlike the legacy `herdr` multiplexer's daemon-side JSON-RPC socket
//! (`HERDR_SOCKET_PATH`), `herdr-core` reads terminal-scoped program status
//! directly from PTY stdout via Ghostty's `osc_program_status` (OSC 7501):
//! `\x1b]7501;state=<state>:app=prime-agent[:kind=<kind>][:msg=<b64>]\x1b\\`.

use base64::Engine;
use std::io::{IsTerminal, Write};

const APP_NAME: &str = "prime-agent";
const MAX_MSG_BYTES: usize = 200;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StatusState {
    Idle,
    Working,
    Done,
    Blocked,
    Error,
}

impl StatusState {
    fn as_str(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Working => "working",
            Self::Done => "done",
            Self::Blocked => "blocked",
            Self::Error => "error",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BlockedKind {
    Auth,
    Question,
}

impl BlockedKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::Auth => "auth",
            Self::Question => "question",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct StatusReport {
    pub(crate) state: StatusState,
    pub(crate) kind: Option<BlockedKind>,
    pub(crate) msg: Option<String>,
}

impl StatusReport {
    pub(crate) fn idle() -> Self {
        Self {
            state: StatusState::Idle,
            kind: None,
            msg: None,
        }
    }

    pub(crate) fn working() -> Self {
        Self {
            state: StatusState::Working,
            kind: None,
            msg: None,
        }
    }

    pub(crate) fn done() -> Self {
        Self {
            state: StatusState::Done,
            kind: None,
            msg: None,
        }
    }

    pub(crate) fn blocked(kind: BlockedKind, msg: Option<&str>) -> Self {
        Self {
            state: StatusState::Blocked,
            kind: Some(kind),
            msg: msg.and_then(normalize_msg),
        }
    }

    pub(crate) fn error(msg: Option<&str>) -> Self {
        Self {
            state: StatusState::Error,
            kind: None,
            msg: msg.and_then(normalize_msg),
        }
    }

    pub(crate) fn encode(&self) -> String {
        let mut seq = format!("\x1b]7501;state={}:app={APP_NAME}", self.state.as_str());
        if self.state == StatusState::Blocked {
            if let Some(kind) = self.kind {
                seq.push_str(":kind=");
                seq.push_str(kind.as_str());
            }
        }
        if let Some(msg) = self.msg.as_deref() {
            let encoded = base64::engine::general_purpose::STANDARD.encode(msg.as_bytes());
            seq.push_str(":msg=");
            seq.push_str(&encoded);
        }
        seq.push_str("\x1b\\");
        seq
    }
}

fn normalize_msg(raw: &str) -> Option<String> {
    let collapsed: String = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.is_empty() {
        return None;
    }
    if collapsed.len() <= MAX_MSG_BYTES {
        return Some(collapsed);
    }
    let mut end = MAX_MSG_BYTES;
    while !collapsed.is_char_boundary(end) {
        end -= 1;
    }
    let truncated = collapsed[..end].trim_end();
    if truncated.is_empty() {
        None
    } else {
        Some(truncated.to_string())
    }
}

enum Sink {
    Terminal,
    #[cfg(test)]
    Buffer(Vec<u8>),
}

impl Sink {
    fn write(&mut self, seq: &str) {
        match self {
            Self::Terminal => {
                let mut out = std::io::stdout();
                if out.is_terminal() {
                    let _ = out.write_all(seq.as_bytes());
                    let _ = out.flush();
                }
            }
            #[cfg(test)]
            Self::Buffer(buf) => buf.extend_from_slice(seq.as_bytes()),
        }
    }
}

/// Deduplicated OSC 7501 emitter owned by the foreground TUI renderer.
pub(crate) struct Osc7501Reporter {
    sink: Sink,
    last: Option<StatusReport>,
}

impl Osc7501Reporter {
    pub(crate) fn terminal() -> Self {
        Self {
            sink: Sink::Terminal,
            last: None,
        }
    }

    #[cfg(test)]
    pub(crate) fn buffer() -> Self {
        Self {
            sink: Sink::Buffer(Vec::new()),
            last: None,
        }
    }

    pub(crate) fn report(&mut self, next: StatusReport) {
        if self.last.as_ref() == Some(&next) {
            return;
        }
        let seq = next.encode();
        self.sink.write(&seq);
        self.last = Some(next);
    }

    pub(crate) fn force_republish(&mut self) {
        if let Some(last) = self.last.as_ref() {
            let seq = last.encode();
            self.sink.write(&seq);
        }
    }

    #[cfg(test)]
    pub(crate) fn bytes(&self) -> &[u8] {
        match &self.sink {
            Sink::Buffer(buf) => buf,
            Sink::Terminal => &[],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_idle_working_done_sequences() {
        assert_eq!(
            StatusReport::idle().encode(),
            "\x1b]7501;state=idle:app=prime-agent\x1b\\"
        );
        assert_eq!(
            StatusReport::working().encode(),
            "\x1b]7501;state=working:app=prime-agent\x1b\\"
        );
        assert_eq!(
            StatusReport::done().encode(),
            "\x1b]7501;state=done:app=prime-agent\x1b\\"
        );
    }

    #[test]
    fn encodes_blocked_and_error_with_base64_message() {
        let blocked = StatusReport::blocked(BlockedKind::Question, Some("Confirm  delete?\nnow"));
        let expected_msg = base64::engine::general_purpose::STANDARD.encode("Confirm delete? now");
        assert_eq!(
            blocked.encode(),
            format!("\x1b]7501;state=blocked:app=prime-agent:kind=question:msg={expected_msg}\x1b\\")
        );

        let err = StatusReport::error(Some("rate limit\nexceeded"));
        let expected_err = base64::engine::general_purpose::STANDARD.encode("rate limit exceeded");
        assert_eq!(
            err.encode(),
            format!("\x1b]7501;state=error:app=prime-agent:msg={expected_err}\x1b\\")
        );
    }

    #[test]
    fn truncates_long_utf8_messages_on_char_boundary() {
        let long = "\u{1f680}".repeat(80); // 320 bytes
        let report = StatusReport::error(Some(&long));
        let msg = report.msg.as_deref().expect("non-empty message");
        assert!(msg.len() <= MAX_MSG_BYTES);
        assert_eq!(msg.len() % 4, 0);
    }

    #[test]
    fn deduplicates_identical_reports_and_republishes_on_force() {
        let mut reporter = Osc7501Reporter::buffer();
        reporter.report(StatusReport::idle());
        reporter.report(StatusReport::idle());
        assert_eq!(
            String::from_utf8_lossy(reporter.bytes()),
            "\x1b]7501;state=idle:app=prime-agent\x1b\\"
        );

        reporter.report(StatusReport::working());
        reporter.force_republish();
        assert_eq!(
            String::from_utf8_lossy(reporter.bytes()),
            "\x1b]7501;state=idle:app=prime-agent\x1b\\\x1b]7501;state=working:app=prime-agent\x1b\\\x1b]7501;state=working:app=prime-agent\x1b\\"
        );
    }
}
