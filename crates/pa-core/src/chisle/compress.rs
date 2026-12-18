//! Pure text logic of Chisle's tool-output compressor (upstream
//! `hooks/chisle-compress-output.js`, MIT, Jay Pokale): a scrub tier (ANSI
//! strip, pretty-JSON minification, blank/repeat/passing-run collapse),
//! head/tail elision with error-line salvage, and the duplicate-output marker.
//!
//! Upstream measures lengths in UTF-16 units; this port counts chars and only
//! ever cuts on char boundaries.

use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use fancy_regex::Regex;

use super::command_filters::filter_command;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Limits {
    pub(crate) max_chars: usize,
    pub(crate) head_lines: usize,
    pub(crate) tail_lines: usize,
}

impl Limits {
    pub(crate) const DEFAULT: Limits = Limits {
        max_chars: 8000,
        head_lines: 60,
        tail_lines: 40,
    };
}

/// Outputs shorter than this are never replaced by a duplicate marker.
pub(crate) const DEDUP_MIN: usize = 2048;
/// Below this, scrubbing is not worth it.
const SCRUB_MIN: usize = 1024;
/// Identical consecutive lines before collapsing.
const REPEAT_MIN: usize = 4;
/// Consecutive passing-test or progress lines before collapsing.
const NOISE_MIN: usize = 6;
/// Emit transformed output only if it saves at least this many chars.
const MIN_WIN: usize = 64;
/// Error lines rescued from the elided middle.
const MAX_SALVAGED: usize = 12;
/// Per-line char cap on salvaged and preview lines.
const MAX_SALVAGE_LINE: usize = 300;

static ANSI: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")
        .expect("ansi regex compiles")
});

// JS `[ \t]+$` under the `m` flag: `$` also matches before `\r`, U+2028 and U+2029.
static TRAILING_WS: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"[ \t]+(?=[\n\r\u{2028}\u{2029}]|\z)").expect("trailing-whitespace regex compiles")
});

static BLANK_RUN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\n{3,}").expect("blank-run regex compiles"));

// Letter/digit boundaries, not \b: `_` is a word char, so \b missed severities
// inside codes like FATAL_MEMORY_PROBE / APP_ERROR_CODE (upstream #38), and
// `err!` followed by a space has no trailing \b.
static SALVAGE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)(?<![A-Za-z0-9])(?:err!|(?:error|fail(ed|ure|ing)?|exception|traceback|panic|fatal|denied|refused|timed?[ _-]?out|assert(ion)?|segfault|npe|undefined reference|cannot find|not found|warning)(?![A-Za-z0-9]))",
    )
    .expect("salvage regex compiles")
});

static ERROR_LIKE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)error-like").expect("error-like regex compiles"));

// Passing-test and progress status lines. Kept narrow so CSV or log data rows
// that merely look alike are left untouched.
static NOISE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"^\s*(?:[✓✔√]\s|PASS\s|ok \d+\b|\[PASS\])|\sPASSED\b|^\s*(?:Downloading|Downloaded|Fetching|Resolving|Receiving objects|Compiling|Installing|Extracting|Unpacking|Progress)\b",
    )
    .expect("noise regex compiles")
});

/// Scrub tier: strip ANSI/OSC escapes, minify pretty-printed JSON at the text
/// level (preserving big integer IDs), strip trailing whitespace, squeeze
/// blank-line runs, collapse runs of identical non-empty lines, and collapse
/// ≥6 consecutive passing-test or progress lines (broken by any `SALVAGE` line).
pub(crate) fn scrub(text: &str) -> String {
    let stripped = ANSI.replace_all(text, "");
    // Pretty-printed JSON -> minified by dropping whitespace outside strings.
    // Text-level so big integer IDs are never rounded through float/i64 re-serialization.
    let trimmed = stripped.trim();
    let minified = if trimmed.starts_with(['{', '['])
        && trimmed.match_indices('\n').any(|(idx, _)| {
            trimmed[idx + 1..]
                .chars()
                .next()
                .is_some_and(char::is_whitespace)
        })
        && serde_json::from_str::<serde::de::IgnoredAny>(trimmed).is_ok()
    {
        let mut out = String::with_capacity(trimmed.len());
        let mut in_str = false;
        let mut chars = trimmed.chars();
        while let Some(c) = chars.next() {
            if in_str {
                out.push(c);
                if c == '\\' {
                    if let Some(escaped) = chars.next() {
                        out.push(escaped);
                    }
                } else if c == '"' {
                    in_str = false;
                }
            } else if c == '"' {
                in_str = true;
                out.push(c);
            } else if !matches!(c, ' ' | '\n' | '\r' | '\t') {
                out.push(c);
            }
        }
        std::borrow::Cow::Owned(out)
    } else {
        stripped
    };
    let t = TRAILING_WS.replace_all(&minified, "");
    let t = BLANK_RUN.replace_all(&t, "\n\n");
    let lines: Vec<&str> = t.split('\n').collect();
    let mut out: Vec<String> = Vec::with_capacity(lines.len());
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i];
        let n = lines[i..].iter().take_while(|l| **l == line).count();
        if n >= REPEAT_MIN && !line.trim().is_empty() {
            out.push(line.to_owned());
            out.push(format!("... [chisle: line repeated {n}×] ..."));
        } else {
            out.extend(std::iter::repeat_n(line.to_owned(), n));
        }
        i += n;
    }
    let noisy = |line: &str| {
        NOISE.is_match(line).unwrap_or(false) && !SALVAGE.is_match(line).unwrap_or(false)
    };
    let mut kept: Vec<String> = Vec::with_capacity(out.len());
    let mut i = 0;
    while i < out.len() {
        let n = out[i..].iter().take_while(|line| noisy(line)).count();
        if n >= NOISE_MIN {
            kept.push(out[i].clone());
            kept.push(out[i + 1].clone());
            kept.push(format!(
                "... [chisle: {} more passing/progress lines like these] ...",
                n - 3
            ));
            kept.push(out[i + n - 1].clone());
            i += n;
        } else {
            let step = n.max(1);
            kept.extend_from_slice(&out[i..i + step]);
            i += step;
        }
    }
    kept.join("\n")
}

/// upstream `compress()`: `None` when it would not shrink.
pub(crate) fn elide(text: &str, limits: Limits, spill_path: Option<&Path>) -> Option<String> {
    let Limits {
        max_chars,
        head_lines,
        tail_lines,
    } = limits;
    let lines: Vec<&str> = text.split('\n').collect();
    let recover = recovery_note(spill_path);
    let text_chars = text.chars().count();

    if lines.len() <= head_lines + tail_lines {
        // Big in chars, few lines (one giant line): hard char cut.
        let keep = max_chars / 2;
        let elided = text_chars.checked_sub(2 * keep).filter(|n| *n > 0)?;
        let head = char_slice(text, 0, keep);
        let tail = char_slice(text, text_chars - keep, text_chars);
        let elided = en_us(elided);
        return Some(format!(
            "{head}\n... [chisle: elided {elided} chars from the middle.{recover}] ...\n{tail}"
        ));
    }

    let head = &lines[..head_lines];
    let tail = &lines[lines.len() - tail_lines..];
    let middle = &lines[head_lines..lines.len() - tail_lines];
    let salvaged: Vec<String> = middle
        .iter()
        .filter_map(|line| {
            // The elision marker itself says "error-like"; re-eliding must not salvage it.
            // The replacement keeps the char count, so probe char offsets index `line`.
            let probe = ERROR_LIKE.replace_all(line, "diagnostic");
            let found = SALVAGE.find(probe.as_ref()).ok().flatten()?;
            let len = line.chars().count();
            if len <= MAX_SALVAGE_LINE {
                return Some((*line).to_owned());
            }
            // Window the long line around the match.
            let content_limit = MAX_SALVAGE_LINE - 2;
            let index = probe[..found.start()].chars().count();
            let lead = content_limit.saturating_sub(found.as_str().chars().count()) / 2;
            let start = index.saturating_sub(lead).min(len - content_limit);
            let end = start + content_limit;
            let open = if start > 0 { "…" } else { "" };
            let close = if end < len { "…" } else { "" };
            Some(format!("{open}{}{close}", char_slice(line, start, end)))
        })
        .take(MAX_SALVAGED)
        .collect();
    let salvage_note = match salvaged.len() {
        0 => String::new(),
        n => format!(", and {n} error-like line(s) below"),
    };
    let elided = en_us(middle.len());
    let marker = format!(
        "... [chisle: elided {elided} lines, kept first {head_lines}, last {tail_lines}{salvage_note}.{recover}] ..."
    );
    let out = head
        .iter()
        .copied()
        .chain(std::iter::once(marker.as_str()))
        .chain(salvaged.iter().map(String::as_str))
        .chain(tail.iter().copied())
        .collect::<Vec<_>>()
        .join("\n");
    (out.chars().count() < text_chars).then_some(out)
}

/// Options controlling [`transform`].
#[derive(Clone, Copy)]
pub(crate) struct TransformOptions<'a> {
    pub(crate) limits: Limits,
    pub(crate) scrub: bool,
    pub(crate) filters: bool,
    pub(crate) command: Option<&'a str>,
}

/// Upstream `transform(text, opts)`: command filter (at any size), then scrub,
/// then elide when still over `max_chars`. `spill` runs only when elision
/// triggers and receives the raw original `text`. Returns `None` when neither
/// the command filter shrank the text nor generic tiers saved >= `MIN_WIN`.
pub(crate) fn transform(
    text: &str,
    options: TransformOptions<'_>,
    spill: impl FnOnce(&str) -> Option<PathBuf>,
) -> Option<String> {
    if text.is_empty() {
        return None;
    }
    let text_chars = text.chars().count();
    let filtered = options
        .filters
        .then_some(options.command)
        .flatten()
        .and_then(|command| filter_command(command, text));
    let was_filtered = filtered
        .as_ref()
        .is_some_and(|out| out.chars().count() < text_chars);
    let mut t = if let Some(out) = filtered {
        out
    } else {
        if text_chars <= SCRUB_MIN {
            return None;
        }
        text.to_owned()
    };
    if options.scrub && t.chars().count() > SCRUB_MIN {
        t = scrub(&t);
    }
    if t.chars().count() > options.limits.max_chars {
        let spill_path = spill(text);
        if let Some(elided) = elide(&t, options.limits, spill_path.as_deref()) {
            t = elided;
        }
    }
    let out_chars = t.chars().count();
    (out_chars + MIN_WIN <= text_chars || (was_filtered && out_chars < text_chars)).then_some(t)
}

/// upstream `duplicateMarker(toolName, text, 'earlier')`, plus, when `spill_path` is `Some`, the recovery
/// note inside the bracket: "...unchanged. Full output: P (grep it, do not re-run). First lines:]".
/// Without a path, byte-identical to upstream.
pub(crate) fn duplicate_marker(tool_name: &str, text: &str, spill_path: Option<&Path>) -> String {
    let lines: Vec<&str> = text.split('\n').collect();
    let preview = lines
        .iter()
        .take(5)
        .map(|line| {
            if line.chars().count() > MAX_SALVAGE_LINE {
                format!("{}…", char_slice(line, 0, MAX_SALVAGE_LINE - 1))
            } else {
                (*line).to_owned()
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    let chars = en_us(text.chars().count());
    let line_count = lines.len();
    let recover = recovery_note(spill_path);
    let recover_end = if recover.is_empty() { "" } else { "." };
    format!(
        "[chisle: output byte-identical to an earlier {tool_name} result — {chars} chars / {line_count} lines, unchanged.{recover}{recover_end} First lines:]\n{preview}"
    )
}

fn recovery_note(spill_path: Option<&Path>) -> String {
    match spill_path {
        Some(path) => format!(" Full output: {} (grep it, do not re-run)", path.display()),
        None => String::new(),
    }
}

/// Chars `[start, end)` of `text`, clamped to its length.
fn char_slice(text: &str, start: usize, end: usize) -> &str {
    let byte_at = |n: usize| text.char_indices().nth(n).map_or(text.len(), |(i, _)| i);
    let start = byte_at(start);
    let end = byte_at(end).max(start);
    &text[start..end]
}

/// `Number.prototype.toLocaleString('en-US')` for integers: thousands commas.
fn en_us(n: usize) -> String {
    let digits = n.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, digit) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(digit);
    }
    out
}

#[cfg(test)]
mod tests;
