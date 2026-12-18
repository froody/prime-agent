//! Cross-harness token and cost statistics (`prime-agent stats`):
//! aggregates local logs from Prime Agent, Codex (`~/.codex/sessions/**/rollout-*.jsonl`),
//! and Claude Code (`~/.claude/projects/*/*.jsonl`), pricing unpriced entries
//! via `pa-ai`'s compiled model catalog.

use std::collections::{BTreeMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use pa_types::ai::{Model, Usage};
use serde::Serialize;
use serde_json::Value;

/// Options controlling [`collect_stats`].
#[derive(Debug, Clone)]
pub struct StatsOptions {
    pub days: f64,
    pub by_model: bool,
    pub agent_dir: PathBuf,
    pub codex_sessions_dir: Option<PathBuf>,
    pub claude_projects_dir: Option<PathBuf>,
}

impl StatsOptions {
    #[must_use]
    pub fn for_agent_dir(agent_dir: PathBuf, days: f64, by_model: bool) -> Self {
        let home = std::env::var_os("HOME")
            .or_else(|| std::env::var_os("USERPROFILE"))
            .map(PathBuf::from);
        Self {
            days,
            by_model,
            agent_dir,
            codex_sessions_dir: home.as_ref().map(|h| h.join(".codex").join("sessions")),
            claude_projects_dir: home.as_ref().map(|h| h.join(".claude").join("projects")),
        }
    }
}

/// Aggregated token & cost totals for one harness (or harness + model) row.
#[derive(Debug, Clone, Default, Serialize)]
pub struct HarnessTotals {
    #[serde(skip)]
    session_ids: HashSet<String>,
    pub sessions: usize,
    pub calls: u64,
    /// Total input tokens (plain + cache read + cache write).
    pub input: u64,
    pub cached: u64,
    pub written: u64,
    pub output: u64,
    pub cost_usd: f64,
    /// Input tokens for calls whose model has no known price.
    pub unpriced_input: u64,
}

impl HarnessTotals {
    #[allow(clippy::too_many_arguments)]
    fn add(
        &mut self,
        session_id: &str,
        model: Option<&str>,
        calls: u64,
        input: u64,
        cached: u64,
        written: u64,
        output: u64,
        recorded_cost: Option<f64>,
    ) {
        if self.session_ids.insert(session_id.to_string()) {
            self.sessions = self.session_ids.len();
        }
        self.calls = self.calls.saturating_add(calls);
        self.input = self.input.saturating_add(input);
        self.cached = self.cached.saturating_add(cached);
        self.written = self.written.saturating_add(written);
        self.output = self.output.saturating_add(output);

        let cost = recorded_cost.or_else(|| estimate_cost(model, input, cached, written, output));
        match cost {
            Some(c) => self.cost_usd += c,
            None => self.unpriced_input = self.unpriced_input.saturating_add(input),
        }
    }

    fn merge(&mut self, other: &Self) {
        for sid in &other.session_ids {
            self.session_ids.insert(sid.clone());
        }
        self.sessions = self.session_ids.len();
        self.calls = self.calls.saturating_add(other.calls);
        self.input = self.input.saturating_add(other.input);
        self.cached = self.cached.saturating_add(other.cached);
        self.written = self.written.saturating_add(other.written);
        self.output = self.output.saturating_add(other.output);
        self.cost_usd += other.cost_usd;
        self.unpriced_input = self.unpriced_input.saturating_add(other.unpriced_input);
    }
}

/// One formatted row in [`StatsReport`].
#[derive(Debug, Clone, Serialize)]
pub struct StatsRow {
    pub name: String,
    pub totals: HarnessTotals,
}

/// Complete cross-harness stats report.
#[derive(Debug, Clone, Serialize)]
pub struct StatsReport {
    pub days: f64,
    pub by_model: bool,
    pub rows: Vec<StatsRow>,
}

impl StatsReport {
    /// Format an aligned human-readable summary table.
    #[must_use]
    pub fn format_text(&self) -> String {
        if self.rows.is_empty() {
            return format!("No sessions found in the last {:.1} days.", self.days);
        }
        let width = self
            .rows
            .iter()
            .map(|r| r.name.len())
            .max()
            .unwrap_or(8)
            .max(8);
        let mut lines = Vec::with_capacity(self.rows.len() + 1);
        lines.push(format!(
            "{:<width$}  {:>8}  {:>6}  {:>8}  {:>6}  {:>8}  est. cost at API prices",
            "", "sessions", "calls", "input", "cached", "output"
        ));
        for row in &self.rows {
            let t = &row.totals;
            let cached = if t.input > 0 {
                format!("{:.0}%", 100.0 * (t.cached as f64) / (t.input as f64))
            } else {
                "-".to_string()
            };
            let mut cost = format!("${:.2}", t.cost_usd);
            if t.unpriced_input > 0 {
                cost.push_str(" + unpriced");
            }
            lines.push(format!(
                "{:<width$}  {:>8}  {:>6}  {:>7.2}M  {:>6}  {:>7.3}M  {cost}",
                row.name,
                t.sessions,
                t.calls,
                (t.input as f64) / 1_000_000.0,
                cached,
                (t.output as f64) / 1_000_000.0,
            ));
        }
        lines.join("\n")
    }
}

/// Estimate API cost in USD for a model name using `pa-ai`'s compiled model catalog.
#[must_use]
pub fn estimate_cost(
    model_name: Option<&str>,
    total_input: u64,
    cached: u64,
    written: u64,
    output: u64,
) -> Option<f64> {
    let raw = model_name?.trim();
    if raw.is_empty() {
        return None;
    }
    let model = lookup_model(raw)?;
    let plain_input = total_input.saturating_sub(cached).saturating_sub(written);
    let usage = Usage {
        input: plain_input,
        output,
        cache_read: cached,
        cache_write: written,
        total_tokens: total_input.saturating_add(output),
        cost: pa_types::ai::UsageCost::default(),
    };
    let computed = pa_ai::models::calculate_cost_values(model, &usage, None);
    Some(computed.total.as_f64())
}

fn lookup_model(raw_name: &str) -> Option<&'static Model> {
    // Strip optional `provider/` prefix (e.g. `anthropic/claude-sonnet-4-6`).
    let candidate = raw_name.rsplit_once('/').map_or(raw_name, |(_, id)| id);
    let providers = pa_ai::models_generated::get_providers();

    // Exact match first across providers.
    for provider in &providers {
        if let Some(m) = pa_ai::models_generated::get_model(provider, candidate) {
            return Some(m);
        }
    }
    // Date-suffix fallback (e.g. `claude-sonnet-4-20250514` -> prefix match).
    let base = strip_date_suffix(candidate);
    if base != candidate {
        for provider in &providers {
            if let Some(m) = pa_ai::models_generated::get_model(provider, base) {
                return Some(m);
            }
        }
    }
    for provider in &providers {
        for model in pa_ai::models_generated::get_models(provider) {
            if model.id.starts_with(base) || base.starts_with(model.id.as_str()) {
                return Some(model);
            }
        }
    }
    None
}

fn strip_date_suffix(name: &str) -> &str {
    // Strip `-YYYYMMDD` or `-YYYY-MM-DD` suffix when present.
    if let Some((head, tail)) = name.rsplit_once('-') {
        if tail.len() == 8 && tail.bytes().all(|b| b.is_ascii_digit()) {
            return head;
        }
    }
    name
}

fn mtime_at_or_after(path: &Path, cutoff: SystemTime) -> bool {
    std::fs::metadata(path)
        .and_then(|meta| meta.modified())
        .is_ok_and(|mtime| mtime >= cutoff)
}

fn collect_jsonl_files(root: &Path, match_fn: impl Fn(&Path) -> bool) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if !root.is_dir() {
        return out;
    }
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(meta) = std::fs::symlink_metadata(&path) else {
                continue;
            };
            if meta.file_type().is_symlink() {
                continue;
            }
            if meta.is_dir() {
                stack.push(path);
            } else if meta.is_file() && match_fn(&path) {
                out.push(path);
            }
        }
    }
    out
}

fn read_json_lines(path: &Path, mut on_val: impl FnMut(Value)) {
    let Ok(file) = File::open(path) else {
        return;
    };
    let reader = BufReader::new(file);
    for line in reader.lines().map_while(Result::ok) {
        if line.trim().is_empty() {
            continue;
        }
        if let Ok(val) = serde_json::from_str::<Value>(&line) {
            on_val(val);
        }
    }
}

fn collect_prime_agent(
    root: &Path,
    cutoff: SystemTime,
    by: &mut BTreeMap<(String, String), HarnessTotals>,
) {
    let sessions_root = root.join("sessions");
    let files = collect_jsonl_files(&sessions_root, |p| {
        p.extension().and_then(|e| e.to_str()) == Some("jsonl")
    });
    for path in files {
        if !mtime_at_or_after(&path, cutoff) {
            continue;
        }
        let sid = path
            .file_stem()
            .map_or_else(String::new, |s| s.to_string_lossy().into_owned());
        read_json_lines(&path, |ev| {
            if ev.get("type").and_then(Value::as_str) != Some("message") {
                return;
            }
            let Some(msg) = ev.get("message").and_then(Value::as_object) else {
                return;
            };
            if msg.get("role").and_then(Value::as_str) != Some("assistant") {
                return;
            }
            let Some(usage) = msg.get("usage").and_then(Value::as_object) else {
                return;
            };
            let plain = usage.get("input").and_then(Value::as_u64).unwrap_or(0);
            let cached = usage.get("cacheRead").and_then(Value::as_u64).unwrap_or(0);
            let written = usage.get("cacheWrite").and_then(Value::as_u64).unwrap_or(0);
            let output = usage.get("output").and_then(Value::as_u64).unwrap_or(0);
            let total_in = plain.saturating_add(cached).saturating_add(written);
            if total_in == 0 && output == 0 {
                return;
            }
            let model = msg
                .get("model")
                .and_then(Value::as_str)
                .unwrap_or("unknown");
            let recorded_cost = usage
                .get("cost")
                .and_then(|c| c.get("total"))
                .and_then(Value::as_f64)
                .filter(|c| *c > 0.0);
            by.entry(("Prime Agent".to_string(), model.to_string()))
                .or_default()
                .add(
                    &sid,
                    Some(model),
                    1,
                    total_in,
                    cached,
                    written,
                    output,
                    recorded_cost,
                );
        });
    }
}

fn collect_codex(
    root: &Path,
    cutoff: SystemTime,
    by: &mut BTreeMap<(String, String), HarnessTotals>,
) {
    let files = collect_jsonl_files(root, |p| {
        p.file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.starts_with("rollout-"))
            && p.extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("jsonl"))
    });
    for path in files {
        if !mtime_at_or_after(&path, cutoff) {
            continue;
        }
        let sid = path
            .file_stem()
            .map_or_else(String::new, |s| s.to_string_lossy().into_owned());
        let mut model: Option<String> = None;
        let mut last_total: Option<Value> = None;
        let mut calls = 0u64;

        read_json_lines(&path, |ev| {
            let kind = ev.get("type").and_then(Value::as_str);
            let Some(payload) = ev.get("payload").and_then(Value::as_object) else {
                return;
            };
            if kind == Some("turn_context") {
                if let Some(m) = payload.get("model").and_then(Value::as_str) {
                    model = Some(m.to_string());
                }
            } else if kind == Some("event_msg")
                && payload.get("type").and_then(Value::as_str) == Some("token_count")
            {
                if let Some(info) = payload.get("info").and_then(Value::as_object) {
                    calls += 1;
                    if let Some(total) = info.get("total_token_usage") {
                        last_total = Some(total.clone());
                    }
                }
            }
        });

        if let Some(total) = last_total.as_ref().and_then(Value::as_object) {
            let input = total
                .get("input_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let cached = total
                .get("cached_input_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let written = total
                .get("cache_write_input_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let output = total
                .get("output_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let model_name = model.as_deref().unwrap_or("unknown");
            by.entry(("Codex".to_string(), model_name.to_string()))
                .or_default()
                .add(
                    &sid,
                    model.as_deref(),
                    calls,
                    input,
                    cached,
                    written,
                    output,
                    None,
                );
        }
    }
}

fn collect_claude_code(
    root: &Path,
    cutoff: SystemTime,
    by: &mut BTreeMap<(String, String), HarnessTotals>,
) {
    // Claude Code logs live at `<root>/<project>/*.jsonl` (depth 2).
    let Ok(projects) = std::fs::read_dir(root) else {
        return;
    };
    for proj in projects.flatten() {
        let proj_path = proj.path();
        if !proj_path.is_dir() {
            continue;
        }
        let Ok(files) = std::fs::read_dir(&proj_path) else {
            continue;
        };
        for file in files.flatten() {
            let path = file.path();
            if path.extension().and_then(|e| e.to_str()) != Some("jsonl")
                || !mtime_at_or_after(&path, cutoff)
            {
                continue;
            }
            let sid = path
                .file_stem()
                .map_or_else(String::new, |s| s.to_string_lossy().into_owned());
            let mut seen: HashSet<(Option<String>, Option<String>)> = HashSet::new();
            read_json_lines(&path, |ev| {
                if ev.get("type").and_then(Value::as_str) != Some("assistant") {
                    return;
                }
                let Some(msg) = ev.get("message").and_then(Value::as_object) else {
                    return;
                };
                let Some(u) = msg.get("usage").and_then(Value::as_object) else {
                    return;
                };
                let key = (
                    msg.get("id")
                        .and_then(Value::as_str)
                        .map(ToString::to_string),
                    ev.get("requestId")
                        .and_then(Value::as_str)
                        .map(ToString::to_string),
                );
                if !seen.insert(key) {
                    return;
                }
                let plain = u.get("input_tokens").and_then(Value::as_u64).unwrap_or(0);
                let read = u
                    .get("cache_read_input_tokens")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                let written = u
                    .get("cache_creation_input_tokens")
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                let output = u.get("output_tokens").and_then(Value::as_u64).unwrap_or(0);
                let model = msg
                    .get("model")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown");
                by.entry(("Claude Code".to_string(), model.to_string()))
                    .or_default()
                    .add(
                        &sid,
                        Some(model),
                        1,
                        plain.saturating_add(read).saturating_add(written),
                        read,
                        written,
                        output,
                        None,
                    );
            });
        }
    }
}

/// Collect cross-harness usage totals over the requested window.
#[must_use]
pub fn collect_stats(options: &StatsOptions) -> StatsReport {
    let days = options.days.max(0.0);
    let cutoff = SystemTime::now()
        .checked_sub(Duration::from_secs_f64(days * 86_400.0))
        .unwrap_or(SystemTime::UNIX_EPOCH);

    let mut raw: BTreeMap<(String, String), HarnessTotals> = BTreeMap::new();
    collect_prime_agent(&options.agent_dir, cutoff, &mut raw);
    if let Some(codex_dir) = options.codex_sessions_dir.as_deref() {
        collect_codex(codex_dir, cutoff, &mut raw);
    }
    if let Some(claude_dir) = options.claude_projects_dir.as_deref() {
        collect_claude_code(claude_dir, cutoff, &mut raw);
    }

    let mut grouped: BTreeMap<String, HarnessTotals> = BTreeMap::new();
    for ((tool, model), totals) in &raw {
        let name = if options.by_model {
            format!("{tool} · {model}")
        } else {
            tool.clone()
        };
        grouped.entry(name).or_default().merge(totals);
    }

    let mut rows: Vec<StatsRow> = grouped
        .into_iter()
        .map(|(name, totals)| StatsRow { name, totals })
        .collect();
    rows.sort_by(|a, b| {
        b.totals
            .input
            .cmp(&a.totals.input)
            .then_with(|| a.name.cmp(&b.name))
    });

    StatsReport {
        days,
        by_model: options.by_model,
        rows,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn collects_and_deduplicates_prime_agent_codex_and_claude_code_fixtures() {
        let dir = tempdir().expect("tempdir");
        let agent_dir = dir.path().join("prime");
        let codex_dir = dir.path().join("codex");
        let claude_dir = dir.path().join("claude");

        // 1. Prime Agent fixture
        let pa_sess = agent_dir.join("sessions").join("proj-a");
        std::fs::create_dir_all(&pa_sess).expect("mkdir prime");
        std::fs::write(
            pa_sess.join("pa-1.jsonl"),
            concat!(
                "{\"type\":\"session\",\"id\":\"pa-1\"}\n",
                "{\"type\":\"message\",\"message\":{\"role\":\"assistant\",\"model\":\"claude-sonnet-4-6\",\"usage\":{\"input\":1000,\"cacheRead\":4000,\"cacheWrite\":500,\"output\":250,\"cost\":{\"total\":0.05}}}}\n"
            ),
        )
        .expect("write prime session");

        // 2. Codex fixture (cumulative token_count: last event wins, calls counted)
        let cx_dir = codex_dir.join("2026").join("12");
        std::fs::create_dir_all(&cx_dir).expect("mkdir codex");
        std::fs::write(
            cx_dir.join("rollout-001.jsonl"),
            concat!(
                "{\"type\":\"turn_context\",\"payload\":{\"model\":\"gpt-5\"}}\n",
                "{\"type\":\"event_msg\",\"payload\":{\"type\":\"token_count\",\"info\":{\"total_token_usage\":{\"input_tokens\":2000,\"cached_input_tokens\":500,\"output_tokens\":100}}}}\n",
                "{\"type\":\"event_msg\",\"payload\":{\"type\":\"token_count\",\"info\":{\"total_token_usage\":{\"input_tokens\":5000,\"cached_input_tokens\":2000,\"output_tokens\":300}}}}\n"
            ),
        )
        .expect("write codex rollout");

        // 3. Claude Code fixture (duplicate message.id + requestId must be deduplicated!)
        let cc_proj = claude_dir.join("-Users-dev-repo");
        std::fs::create_dir_all(&cc_proj).expect("mkdir claude");
        std::fs::write(
            cc_proj.join("cc-1.jsonl"),
            concat!(
                "{\"type\":\"assistant\",\"requestId\":\"req-1\",\"message\":{\"id\":\"msg-1\",\"model\":\"claude-sonnet-4-6\",\"usage\":{\"input_tokens\":300,\"cache_read_input_tokens\":1200,\"cache_creation_input_tokens\":100,\"output_tokens\":80}}}\n",
                "{\"type\":\"assistant\",\"requestId\":\"req-1\",\"message\":{\"id\":\"msg-1\",\"model\":\"claude-sonnet-4-6\",\"usage\":{\"input_tokens\":300,\"cache_read_input_tokens\":1200,\"cache_creation_input_tokens\":100,\"output_tokens\":80}}}\n",
                "{\"type\":\"assistant\",\"requestId\":\"req-2\",\"message\":{\"id\":\"msg-2\",\"model\":\"claude-sonnet-4-6\",\"usage\":{\"input_tokens\":200,\"cache_read_input_tokens\":800,\"cache_creation_input_tokens\":0,\"output_tokens\":40}}}\n"
            ),
        )
        .expect("write claude session");

        let report = collect_stats(&StatsOptions {
            days: 7.0,
            by_model: false,
            agent_dir: agent_dir.clone(),
            codex_sessions_dir: Some(codex_dir.clone()),
            claude_projects_dir: Some(claude_dir.clone()),
        });
        assert_eq!(report.rows.len(), 3);

        let pa = report
            .rows
            .iter()
            .find(|r| r.name == "Prime Agent")
            .expect("prime");
        assert_eq!(pa.totals.sessions, 1);
        assert_eq!(pa.totals.calls, 1);
        assert_eq!(pa.totals.input, 5500);
        assert_eq!(pa.totals.cached, 4000);
        assert_eq!(pa.totals.output, 250);
        assert!((pa.totals.cost_usd - 0.05).abs() < 1e-9);

        let cx = report
            .rows
            .iter()
            .find(|r| r.name == "Codex")
            .expect("codex");
        assert_eq!(cx.totals.sessions, 1);
        assert_eq!(cx.totals.calls, 2);
        assert_eq!(cx.totals.input, 5000);
        assert_eq!(cx.totals.cached, 2000);
        assert_eq!(cx.totals.output, 300);

        let cc = report
            .rows
            .iter()
            .find(|r| r.name == "Claude Code")
            .expect("claude");
        assert_eq!(cc.totals.sessions, 1);
        assert_eq!(cc.totals.calls, 2); // duplicate (msg-1, req-1) dropped
        assert_eq!(cc.totals.input, (300 + 1200 + 100) + (200 + 800));
        assert_eq!(cc.totals.cached, 2000);
        assert_eq!(cc.totals.output, 120);

        // by_model splits into "<tool> · <model>" rows and formats a readable table.
        let by_model = collect_stats(&StatsOptions {
            days: 7.0,
            by_model: true,
            agent_dir,
            codex_sessions_dir: Some(codex_dir),
            claude_projects_dir: Some(claude_dir),
        });
        assert!(by_model
            .rows
            .iter()
            .any(|r| r.name == "Claude Code · claude-sonnet-4-6"));
        let table = by_model.format_text();
        assert!(table.contains("est. cost at API prices"));
        assert!(table.contains("Prime Agent · claude-sonnet-4-6"));
    }
}
