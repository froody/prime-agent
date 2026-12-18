//! SHA-256 content-addressed lossless wire trace (`blobs.jsonl` + `requests.jsonl`).
//!
//! Records every outbound LLM request body and its response/outcome under
//! `<agent_dir>/traces/<session_id>/` (outside any workspace directory the model
//! reads or edits):
//!
//! - `blobs.jsonl`: each distinct JSON value stored once, keyed by the lowercase
//!   hex SHA-256 of its compact UTF-8 JSON representation: `{"h":"<sha256>","v":<json>}`.
//! - `requests.jsonl`: append-only stream of request deltas (`frame` hash + `key` +
//!   prefix `keep` count + `add` hashes + `sha` + `bytes` + optional `cache_points`),
//!   responses (`ok`, `latency_s`, `output` blob hashes, `usage`, `status`, `error`),
//!   context `edit` records, and per-request `note` records.
//!
//! Prompt-cache breakpoints (`cache_control: {"type": "ephemeral"}`) on the last
//! content block of Anthropic-style items are stripped before hashing and stored
//! beside the request in `cache_points`, so moving cache breakpoints across turns
//! do not bust content-addressed deduplication while [`WireTraceReader::body`]
//! reconstructs the exact wire payload and [`WireTraceReader::verify`] checks its
//! SHA-256 digest.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use pa_agent::stream::{AssistantMessageEvent, ModelStream, OnPayloadHook, StreamFn};
use pa_agent::types::StopReason;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};

use crate::platform::perms;

/// Environment opt-in for lossless wire tracing (`1`/`true`/`yes`, case-insensitive).
pub const WIRE_TRACE_ENV: &str = "PRIME_WIRE_TRACE";

/// Placeholder written into stored frames where the item list sits.
pub const FRAME_ITEMS_HOLE: &str = "<items>";

const BLOBS_FILENAME: &str = "blobs.jsonl";
const REQUESTS_FILENAME: &str = "requests.jsonl";

/// Check whether lossless wire tracing is enabled via settings or `PRIME_WIRE_TRACE`.
#[must_use]
pub fn is_wire_trace_enabled(settings_flag: bool) -> bool {
    settings_flag
        || std::env::var(WIRE_TRACE_ENV)
            .ok()
            .as_deref()
            .is_some_and(is_truthy_flag)
}

fn is_truthy_flag(value: &str) -> bool {
    let normalized = value.trim().to_ascii_lowercase();
    normalized == "1" || normalized == "true" || normalized == "yes"
}

/// Trace storage directory for `session_id` under `<agent_dir>/traces/<session_id>`.
/// Lives outside any project workspace so the model cannot inspect removed context.
#[must_use]
pub fn wire_trace_dir(agent_dir: &Path, session_id: &str) -> PathBuf {
    let safe_id: String = session_id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let dir_name = if safe_id.is_empty() || safe_id == "." || safe_id == ".." {
        "session".to_string()
    } else {
        safe_id
    };
    agent_dir.join("traces").join(dir_name)
}

/// Detect the message/item list key in a provider request body.
#[must_use]
pub fn detect_items_key(body: &Map<String, Value>) -> Option<&'static str> {
    ["messages", "input", "contents"]
        .into_iter()
        .find(|&key| body.get(key).is_some_and(Value::is_array))
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    hex::encode(digest)
}

fn compact_json(value: &Value) -> io::Result<String> {
    serde_json::to_string(value)
        .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err.to_string()))
}

fn now_epoch_secs_rounded() -> f64 {
    let ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();
    (ms as f64) / 1000.0
}

fn is_ephemeral_cache_control(value: &Value) -> bool {
    value.as_object().is_some_and(|obj| {
        obj.len() == 1 && obj.get("type").and_then(Value::as_str) == Some("ephemeral")
    })
}

/// Strip `cache_control: {"type": "ephemeral"}` from the last content block of
/// each item that carries one, returning `(unmarked_items, cache_point_indices)`.
#[must_use]
pub fn strip_cache_points(items: &[Value]) -> (Vec<Value>, Vec<usize>) {
    let mut out = Vec::with_capacity(items.len());
    let mut points = Vec::new();
    for (idx, item) in items.iter().enumerate() {
        let stripped = item
            .as_object()
            .and_then(|obj| obj.get("content").and_then(Value::as_array))
            .and_then(|content| {
                let last = content.last()?.as_object()?;
                if last
                    .get("cache_control")
                    .is_some_and(is_ephemeral_cache_control)
                {
                    let mut new_last = last.clone();
                    new_last.remove("cache_control");
                    let mut new_content = content.clone();
                    *new_content.last_mut()? = Value::Object(new_last);
                    let mut new_item = item.as_object()?.clone();
                    new_item.insert("content".to_string(), Value::Array(new_content));
                    Some(Value::Object(new_item))
                } else {
                    None
                }
            });
        if let Some(clean) = stripped {
            points.push(idx);
            out.push(clean);
        } else {
            out.push(item.clone());
        }
    }
    (out, points)
}

/// Re-attach `cache_control: {"type": "ephemeral"}` to the last content block of
/// each item index in `points`; leaves other items unchanged.
#[must_use]
pub fn mark_cache_points(items: &[Value], points: &[usize]) -> Vec<Value> {
    if points.is_empty() {
        return items.to_vec();
    }
    let mut out = items.to_vec();
    for &idx in points {
        let Some(item_obj) = out.get_mut(idx).and_then(Value::as_object_mut) else {
            continue;
        };
        let Some(last_obj) = item_obj
            .get_mut("content")
            .and_then(Value::as_array_mut)
            .and_then(|blocks| blocks.last_mut())
            .and_then(Value::as_object_mut)
        else {
            continue;
        };
        last_obj.insert("cache_control".to_string(), json!({"type": "ephemeral"}));
    }
    out
}

/// Append-only SHA-256 content-addressed wire trace writer (`blobs.jsonl` + `requests.jsonl`).
#[derive(Debug)]
pub struct WireTrace {
    dir: PathBuf,
    blobs_path: PathBuf,
    requests_path: PathBuf,
    seen: HashSet<String>,
    next_n: u64,
    last_items: Vec<String>,
}

impl WireTrace {
    /// Open or resume a wire trace in `dir`, loading previously written blob hashes
    /// and the latest request item-hash prefix list.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if `dir` cannot be created or existing trace files cannot be read.
    pub fn open(dir: impl Into<PathBuf>) -> io::Result<Self> {
        let dir = dir.into();
        perms::create_dir_all_private(&dir)?;
        let blobs_path = dir.join(BLOBS_FILENAME);
        let requests_path = dir.join(REQUESTS_FILENAME);

        let mut seen = HashSet::new();
        if blobs_path.exists() {
            for line in read_jsonl_values(&blobs_path)? {
                if let Some(hash) = line.get("h").and_then(Value::as_str) {
                    seen.insert(hash.to_string());
                }
            }
        }

        let mut next_n = 0u64;
        let mut last_items: Vec<String> = Vec::new();
        if requests_path.exists() {
            for rec in read_jsonl_values(&requests_path)? {
                if rec.get("kind").and_then(Value::as_str) == Some("request") {
                    let n = rec.get("n").and_then(Value::as_u64).unwrap_or(next_n);
                    let keep = rec.get("keep").and_then(Value::as_u64).unwrap_or(0) as usize;
                    let mut rebuilt: Vec<String> = last_items.iter().take(keep).cloned().collect();
                    if let Some(added) = rec.get("add").and_then(Value::as_array) {
                        for item in added {
                            if let Some(h) = item.as_str() {
                                rebuilt.push(h.to_string());
                            }
                        }
                    }
                    next_n = n;
                    last_items = rebuilt;
                }
            }
        }

        Ok(Self {
            dir,
            blobs_path,
            requests_path,
            seen,
            next_n,
            last_items,
        })
    }

    #[must_use]
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    #[must_use]
    pub fn blobs_path(&self) -> &Path {
        &self.blobs_path
    }

    #[must_use]
    pub fn requests_path(&self) -> &Path {
        &self.requests_path
    }

    #[must_use]
    pub fn blob_count(&self) -> usize {
        self.seen.len()
    }

    /// Store `value` in `blobs.jsonl` if its SHA-256 hash has not been written yet,
    /// returning the 64-character lowercase hex digest.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if serialization or appending to `blobs.jsonl` fails.
    pub fn put(&mut self, value: &Value) -> io::Result<String> {
        let text = compact_json(value)?;
        let hash = sha256_hex(text.as_bytes());
        if !self.seen.contains(&hash) {
            let line = format!("{{\"h\":\"{hash}\",\"v\":{text}}}\n");
            append_private_line(&self.blobs_path, &line)?;
            self.seen.insert(hash.clone());
        }
        Ok(hash)
    }

    /// Record an outbound request body (`body` carries unmarked items under `items_key`,
    /// with optional prompt-cache breakpoint indices in `cache_points`). Returns the
    /// monotonic 1-based request sequence number `n`.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if writing to `blobs.jsonl` or `requests.jsonl` fails.
    pub fn record_request(
        &mut self,
        body: &Map<String, Value>,
        items_key: &str,
        turn: u64,
        cache_points: Option<&[usize]>,
    ) -> io::Result<u64> {
        let empty = Vec::new();
        let items = body
            .get(items_key)
            .and_then(Value::as_array)
            .unwrap_or(&empty);
        let mut hashes = Vec::with_capacity(items.len());
        for item in items {
            hashes.push(self.put(item)?);
        }

        let keep = hashes
            .iter()
            .zip(self.last_items.iter())
            .take_while(|(a, b)| a == b)
            .count();

        let sent_body = if let Some(points) = cache_points.filter(|p| !p.is_empty()) {
            let mut marked = body.clone();
            marked.insert(
                items_key.to_string(),
                Value::Array(mark_cache_points(items, points)),
            );
            Value::Object(marked)
        } else {
            Value::Object(body.clone())
        };
        let raw_sent = compact_json(&sent_body)?;
        let sha = sha256_hex(raw_sent.as_bytes());
        let bytes = raw_sent.len();

        let mut frame = Map::with_capacity(body.len());
        for (k, v) in body {
            if k == items_key {
                frame.insert(k.clone(), Value::String(FRAME_ITEMS_HOLE.to_string()));
            } else {
                frame.insert(k.clone(), v.clone());
            }
        }
        let frame_hash = self.put(&Value::Object(frame))?;

        self.next_n += 1;
        let n = self.next_n;
        let mut rec = Map::new();
        rec.insert("n".to_string(), json!(n));
        rec.insert("kind".to_string(), json!("request"));
        rec.insert("ts".to_string(), json!(now_epoch_secs_rounded()));
        rec.insert("turn".to_string(), json!(turn));
        rec.insert("frame".to_string(), json!(frame_hash));
        rec.insert("key".to_string(), json!(items_key));
        rec.insert("keep".to_string(), json!(keep));
        rec.insert("add".to_string(), json!(&hashes[keep..]));
        rec.insert("items".to_string(), json!(hashes.len()));
        rec.insert("sha".to_string(), json!(sha));
        rec.insert("bytes".to_string(), json!(bytes));
        if let Some(points) = cache_points.filter(|p| !p.is_empty()) {
            rec.insert("cache_points".to_string(), json!(points));
        }

        self.append_record(&Value::Object(rec))?;
        self.last_items = hashes;
        Ok(n)
    }

    /// Record a raw outbound request body that may already contain Anthropic-style
    /// ephemeral `cache_control` breakpoints: automatically detects the item list
    /// key (`messages`/`input`/`contents`), strips moving cache points before hashing,
    /// and preserves byte-identical reconstruction via `cache_points`.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if writing to `blobs.jsonl` or `requests.jsonl` fails.
    pub fn record_wire_payload(&mut self, payload: &Value, turn: u64) -> io::Result<u64> {
        let Some(obj) = payload.as_object() else {
            let mut wrapped = Map::new();
            wrapped.insert("payload".to_string(), payload.clone());
            wrapped.insert("items".to_string(), Value::Array(Vec::new()));
            return self.record_request(&wrapped, "items", turn, None);
        };
        let Some(key) = detect_items_key(obj) else {
            let mut body = obj.clone();
            body.insert("__wire_items".to_string(), Value::Array(Vec::new()));
            return self.record_request(&body, "__wire_items", turn, None);
        };
        let items = obj
            .get(key)
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or_default();
        let (unmarked, cache_points) = strip_cache_points(items);
        if cache_points.is_empty() {
            self.record_request(obj, key, turn, None)
        } else {
            let mut clean_body = obj.clone();
            clean_body.insert(key.to_string(), Value::Array(unmarked));
            self.record_request(&clean_body, key, turn, Some(&cache_points))
        }
    }

    /// Record the outcome for request `n` (response items are content-addressed in `blobs.jsonl`).
    ///
    /// # Errors
    ///
    /// Returns an I/O error if writing to `blobs.jsonl` or `requests.jsonl` fails.
    #[allow(clippy::too_many_arguments)]
    pub fn record_response(
        &mut self,
        n: u64,
        ok: bool,
        latency_s: Option<f64>,
        output: Option<&[Value]>,
        usage: Option<&Value>,
        status: Option<u16>,
        error: Option<&str>,
    ) -> io::Result<()> {
        let mut rec = Map::new();
        rec.insert("n".to_string(), json!(n));
        rec.insert("kind".to_string(), json!("response"));
        rec.insert("ts".to_string(), json!(now_epoch_secs_rounded()));
        rec.insert("ok".to_string(), json!(ok));
        if let Some(latency) = latency_s {
            rec.insert(
                "latency_s".to_string(),
                json!((latency * 1000.0).round() / 1000.0),
            );
        }
        if let Some(items) = output {
            let mut hashes = Vec::with_capacity(items.len());
            for item in items {
                hashes.push(self.put(item)?);
            }
            rec.insert("output".to_string(), json!(hashes));
        }
        if let Some(usage_val) = usage {
            rec.insert("usage".to_string(), usage_val.clone());
        }
        if let Some(code) = status {
            rec.insert("status".to_string(), json!(code));
        }
        if let Some(err_msg) = error {
            rec.insert("error".to_string(), json!(err_msg));
        }
        self.append_record(&Value::Object(rec))
    }

    /// Record a context edit (`removed`, `added`, and full `after` blob hash list).
    ///
    /// # Errors
    ///
    /// Returns an I/O error if writing to `blobs.jsonl` or `requests.jsonl` fails.
    pub fn record_edit(
        &mut self,
        turn: u64,
        when: &str,
        old: &[Value],
        new: &[Value],
    ) -> io::Result<()> {
        let mut before = Vec::with_capacity(old.len());
        for item in old {
            before.push(self.put(item)?);
        }
        let mut after = Vec::with_capacity(new.len());
        for item in new {
            after.push(self.put(item)?);
        }
        let in_before: HashSet<&str> = before.iter().map(String::as_str).collect();
        let in_after: HashSet<&str> = after.iter().map(String::as_str).collect();
        let removed: Vec<&str> = before
            .iter()
            .map(String::as_str)
            .filter(|h| !in_after.contains(h))
            .collect();
        let added: Vec<&str> = after
            .iter()
            .map(String::as_str)
            .filter(|h| !in_before.contains(h))
            .collect();

        let rec = json!({
            "kind": "edit",
            "ts": now_epoch_secs_rounded(),
            "turn": turn,
            "when": when,
            "removed": removed,
            "added": added,
            "after": after,
        });
        self.append_record(&rec)
    }

    /// Record an auxiliary note about request `n` (e.g. a streamed reasoning summary).
    ///
    /// # Errors
    ///
    /// Returns an I/O error if writing to `requests.jsonl` fails.
    pub fn record_note(
        &mut self,
        n: Option<u64>,
        kind: &str,
        extra: Map<String, Value>,
    ) -> io::Result<()> {
        let mut rec = extra;
        rec.insert("n".to_string(), json!(n));
        rec.insert("kind".to_string(), json!(kind));
        rec.insert("ts".to_string(), json!(now_epoch_secs_rounded()));
        self.append_record(&Value::Object(rec))
    }

    fn append_record(&self, rec: &Value) -> io::Result<()> {
        let mut line = compact_json(rec)?;
        line.push('\n');
        append_private_line(&self.requests_path, &line)
    }
}

/// Parsed request entry stored inside [`WireTraceReader`].
#[derive(Debug, Clone)]
pub struct RecordedRequest {
    pub n: u64,
    pub turn: u64,
    pub frame: String,
    pub key: String,
    pub keep: usize,
    pub add: Vec<String>,
    pub list: Vec<String>,
    pub sha: String,
    pub bytes: usize,
    pub cache_points: Vec<usize>,
}

/// Replay and lossless reconstruction reader for a [`WireTrace`] directory.
#[derive(Debug, Default)]
pub struct WireTraceReader {
    blobs: HashMap<String, Value>,
    requests: BTreeMap<u64, RecordedRequest>,
    responses: BTreeMap<u64, Vec<Value>>,
    edits: Vec<Value>,
    notes: Vec<Value>,
}

impl WireTraceReader {
    /// Load `blobs.jsonl` and `requests.jsonl` from `dir`, tolerating a truncated
    /// trailing line caused by a crash mid-write.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if an existing file cannot be opened or read.
    pub fn open(dir: &Path) -> io::Result<Self> {
        let mut blobs = HashMap::new();
        let blobs_path = dir.join(BLOBS_FILENAME);
        if blobs_path.exists() {
            for rec in read_jsonl_values(&blobs_path)? {
                if let (Some(h), Some(v)) = (rec.get("h").and_then(Value::as_str), rec.get("v")) {
                    blobs.insert(h.to_string(), v.clone());
                }
            }
        }

        let mut requests = BTreeMap::new();
        let mut responses: BTreeMap<u64, Vec<Value>> = BTreeMap::new();
        let mut edits = Vec::new();
        let mut notes = Vec::new();
        let mut prev_hashes: Vec<String> = Vec::new();

        let requests_path = dir.join(REQUESTS_FILENAME);
        if requests_path.exists() {
            for rec in read_jsonl_values(&requests_path)? {
                match rec.get("kind").and_then(Value::as_str) {
                    Some("request") => {
                        let Some(n) = rec.get("n").and_then(Value::as_u64) else {
                            continue;
                        };
                        let Some(frame) = rec.get("frame").and_then(Value::as_str) else {
                            continue;
                        };
                        let Some(key) = rec.get("key").and_then(Value::as_str) else {
                            continue;
                        };
                        let keep = rec.get("keep").and_then(Value::as_u64).unwrap_or(0) as usize;
                        let add: Vec<String> = rec
                            .get("add")
                            .and_then(Value::as_array)
                            .map(|arr| {
                                arr.iter()
                                    .filter_map(|v| v.as_str().map(ToString::to_string))
                                    .collect()
                            })
                            .unwrap_or_default();
                        let mut item_hashes: Vec<String> =
                            prev_hashes.iter().take(keep).cloned().collect();
                        item_hashes.extend(add.iter().cloned());
                        prev_hashes.clone_from(&item_hashes);
                        let cache_points: Vec<usize> = rec
                            .get("cache_points")
                            .and_then(Value::as_array)
                            .map(|arr| {
                                arr.iter()
                                    .filter_map(|v| v.as_u64().map(|idx| idx as usize))
                                    .collect()
                            })
                            .unwrap_or_default();
                        requests.insert(
                            n,
                            RecordedRequest {
                                n,
                                turn: rec.get("turn").and_then(Value::as_u64).unwrap_or(0),
                                frame: frame.to_string(),
                                key: key.to_string(),
                                keep,
                                add,
                                list: item_hashes,
                                sha: rec
                                    .get("sha")
                                    .and_then(Value::as_str)
                                    .unwrap_or_default()
                                    .to_string(),
                                bytes: rec.get("bytes").and_then(Value::as_u64).unwrap_or(0)
                                    as usize,
                                cache_points,
                            },
                        );
                    }
                    Some("response") => {
                        if let Some(n) = rec.get("n").and_then(Value::as_u64) {
                            responses.entry(n).or_default().push(rec);
                        }
                    }
                    Some("edit") => edits.push(rec),
                    _ => notes.push(rec),
                }
            }
        }

        Ok(Self {
            blobs,
            requests,
            responses,
            edits,
            notes,
        })
    }

    #[must_use]
    pub fn blob_count(&self) -> usize {
        self.blobs.len()
    }

    #[must_use]
    pub fn request_numbers(&self) -> Vec<u64> {
        self.requests.keys().copied().collect()
    }

    #[must_use]
    pub fn request(&self, n: u64) -> Option<&RecordedRequest> {
        self.requests.get(&n)
    }

    #[must_use]
    pub fn responses(&self, n: u64) -> &[Value] {
        self.responses.get(&n).map_or(&[], Vec::as_slice)
    }

    #[must_use]
    pub fn edits(&self) -> &[Value] {
        &self.edits
    }

    #[must_use]
    pub fn notes(&self) -> &[Value] {
        &self.notes
    }

    /// Reconstruct request `n` exactly as it was sent over HTTP, including restored
    /// prompt-cache breakpoints.
    #[must_use]
    pub fn body(&self, n: u64) -> Option<Value> {
        let rec = self.requests.get(&n)?;
        let mut frame = self.blobs.get(&rec.frame)?.as_object()?.clone();
        let mut items = Vec::with_capacity(rec.list.len());
        for hash in &rec.list {
            items.push(self.blobs.get(hash)?.clone());
        }
        let restored = mark_cache_points(&items, &rec.cache_points);
        frame.insert(rec.key.clone(), Value::Array(restored));
        Some(Value::Object(frame))
    }

    /// Verify that reconstructing request `n` reproduces the exact SHA-256 recorded
    /// before transmission.
    #[must_use]
    pub fn verify(&self, n: u64) -> bool {
        let Some(rec) = self.requests.get(&n) else {
            return false;
        };
        let Some(body) = self.body(n) else {
            return false;
        };
        let Ok(raw) = compact_json(&body) else {
            return false;
        };
        sha256_hex(raw.as_bytes()) == rec.sha
    }

    /// Reconstruct the successful response output list for request `n`, if recorded.
    #[must_use]
    pub fn output(&self, n: u64) -> Option<Vec<Value>> {
        for rec in self.responses(n) {
            if rec.get("ok").and_then(Value::as_bool) != Some(true) {
                continue;
            }
            let Some(hashes) = rec.get("output").and_then(Value::as_array) else {
                continue;
            };
            let mut items = Vec::with_capacity(hashes.len());
            for h in hashes {
                let hash = h.as_str()?;
                items.push(self.blobs.get(hash)?.clone());
            }
            return Some(items);
        }
        None
    }
}

fn read_jsonl_values(path: &Path) -> io::Result<Vec<Value>> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut out = Vec::new();
    for line_res in reader.lines() {
        let line = line_res?;
        if line.trim().is_empty() {
            continue;
        }
        if let Ok(value) = serde_json::from_str::<Value>(&line) {
            out.push(value);
        }
    }
    Ok(out)
}

fn append_private_line(path: &Path, line: &str) -> io::Result<()> {
    let mut options = std::fs::OpenOptions::new();
    options.create(true).append(true);
    perms::set_private_mode(&mut options);
    let mut file = options.open(path)?;
    file.write_all(line.as_bytes())?;
    file.flush()
}

/// Shared runtime toggle for [`wrap_stream_fn`].
pub type WireTraceEnabled = Arc<dyn Fn() -> bool + Send + Sync>;

struct WireTraceState {
    dir: PathBuf,
    trace: Option<WireTrace>,
    turn: u64,
}

impl WireTraceState {
    fn open_or_get(&mut self) -> io::Result<&mut WireTrace> {
        if self.trace.is_none() {
            self.trace = Some(WireTrace::open(&self.dir)?);
        }
        self.trace
            .as_mut()
            .ok_or_else(|| io::Error::other("wire trace unavailable"))
    }
}

/// Wrap a provider [`StreamFn`] to record content-addressed wire traces when
/// `enabled()` returns `true`. Zero overhead when disabled.
#[must_use]
pub fn wrap_stream_fn(enabled: WireTraceEnabled, dir: PathBuf, inner: StreamFn) -> StreamFn {
    let state = Arc::new(Mutex::new(WireTraceState {
        dir,
        trace: None,
        turn: 0,
    }));
    Arc::new(move |model, context, mut options| {
        let inner = Arc::clone(&inner);
        let enabled = Arc::clone(&enabled);
        let state = Arc::clone(&state);
        Box::pin(async move {
            if !enabled() {
                return inner(model, context, options).await;
            }
            let started = Instant::now();
            let req_n = Arc::new(Mutex::new(None::<u64>));
            let inner_payload: Option<OnPayloadHook> = options.on_payload.take();
            let state_for_payload = Arc::clone(&state);
            let req_n_for_payload = Arc::clone(&req_n);
            options.on_payload = Some(Arc::new(move |payload, hook_model| {
                let next = inner_payload
                    .as_ref()
                    .and_then(|hook| hook(payload.clone(), hook_model))
                    .unwrap_or(payload);
                if let Ok(mut guard) = state_for_payload.lock() {
                    guard.turn += 1;
                    let turn = guard.turn;
                    match guard
                        .open_or_get()
                        .and_then(|t| t.record_wire_payload(&next, turn))
                    {
                        Ok(n) => {
                            if let Ok(mut slot) = req_n_for_payload.lock() {
                                *slot = Some(n);
                            }
                        }
                        Err(error) => {
                            tracing::debug!(%error, "wire trace request append failed");
                        }
                    }
                }
                Some(next)
            }));

            match inner(model, context, options).await {
                Err(error) => {
                    if let Some(n) = req_n.lock().ok().and_then(|g| *g) {
                        if let Ok(mut guard) = state.lock() {
                            let err_text = error.to_string();
                            let _ = guard.open_or_get().and_then(|t| {
                                t.record_response(
                                    n,
                                    false,
                                    Some(started.elapsed().as_secs_f64()),
                                    None,
                                    None,
                                    None,
                                    Some(&err_text),
                                )
                            });
                        }
                    }
                    Err(error)
                }
                Ok(stream) => Ok(Box::new(WireTraceStream {
                    inner: stream,
                    state,
                    req_n,
                    started,
                    recorded_response: false,
                }) as Box<dyn ModelStream>),
            }
        })
    })
}

struct WireTraceStream {
    inner: Box<dyn ModelStream>,
    state: Arc<Mutex<WireTraceState>>,
    req_n: Arc<Mutex<Option<u64>>>,
    started: Instant,
    recorded_response: bool,
}

impl ModelStream for WireTraceStream {
    fn next_event(&mut self) -> pa_agent::BoxFut<'_, Option<AssistantMessageEvent>> {
        Box::pin(async move {
            let event = self.inner.next_event().await?;
            if !self.recorded_response {
                match &event {
                    AssistantMessageEvent::Done { message, .. } => {
                        self.recorded_response = true;
                        let n = self.req_n.lock().ok().and_then(|g| *g);
                        if let Some(n) = n {
                            let output: Vec<Value> = message
                                .content
                                .iter()
                                .filter_map(|block| serde_json::to_value(block).ok())
                                .collect();
                            let usage = serde_json::to_value(&message.usage).ok();
                            if let Ok(mut guard) = self.state.lock() {
                                let _ = guard.open_or_get().and_then(|t| {
                                    t.record_response(
                                        n,
                                        true,
                                        Some(self.started.elapsed().as_secs_f64()),
                                        Some(&output),
                                        usage.as_ref(),
                                        None,
                                        None,
                                    )
                                });
                            }
                        }
                    }
                    AssistantMessageEvent::Error { reason, error } => {
                        self.recorded_response = true;
                        let n = self.req_n.lock().ok().and_then(|g| *g);
                        if let Some(n) = n {
                            let usage = serde_json::to_value(&error.usage).ok();
                            let msg = error.error_message.as_deref().unwrap_or(match reason {
                                StopReason::Aborted => "aborted",
                                _ => "provider error",
                            });
                            if let Ok(mut guard) = self.state.lock() {
                                let _ = guard.open_or_get().and_then(|t| {
                                    t.record_response(
                                        n,
                                        false,
                                        Some(self.started.elapsed().as_secs_f64()),
                                        None,
                                        usage.as_ref(),
                                        None,
                                        Some(msg),
                                    )
                                });
                            }
                        }
                    }
                    AssistantMessageEvent::Start { .. }
                    | AssistantMessageEvent::TextStart { .. }
                    | AssistantMessageEvent::TextDelta { .. }
                    | AssistantMessageEvent::TextEnd { .. }
                    | AssistantMessageEvent::ThinkingStart { .. }
                    | AssistantMessageEvent::ThinkingDelta { .. }
                    | AssistantMessageEvent::ThinkingEnd { .. }
                    | AssistantMessageEvent::ToolCallStart { .. }
                    | AssistantMessageEvent::ToolCallDelta { .. }
                    | AssistantMessageEvent::ToolCallEnd { .. } => {}
                }
            }
            Some(event)
        })
    }

    fn result(
        &mut self,
    ) -> pa_agent::BoxFut<'_, anyhow::Result<pa_agent::types::AssistantMessage>> {
        self.inner.result()
    }

    fn close(&mut self) {
        self.inner.close();
    }

    fn live_steer(&self) -> Option<pa_agent::stream::LiveSteerFn> {
        self.inner.live_steer()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn dedup_prefix_delta_cache_points_and_lossless_reconstruction() {
        let dir = tempdir().expect("tempdir");
        let trace_path = dir.path().join("trace");
        let mut trace = WireTrace::open(&trace_path).expect("open trace");

        let user_turn1 = json!({"role": "user", "content": [{"type": "text", "text": "hello"}]});
        let assistant_turn1 =
            json!({"role": "assistant", "content": [{"type": "text", "text": "hi there"}]});
        let user_turn2 =
            json!({"role": "user", "content": [{"type": "text", "text": "check tests"}]});

        // Turn 1: one message with an ephemeral cache breakpoint at index 0.
        let body1 = json!({
            "model": "claude-sonnet-4-6",
            "max_tokens": 1024,
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "hello", "cache_control": {"type": "ephemeral"}}]}
            ]
        });
        let n1 = trace.record_wire_payload(&body1, 1).expect("record req 1");
        assert_eq!(n1, 1);
        let blobs_after_1 = trace.blob_count();
        assert_eq!(blobs_after_1, 2); // frame + unmarked msg_u1

        trace
            .record_response(
                n1,
                true,
                Some(0.42),
                Some(std::slice::from_ref(&assistant_turn1)),
                Some(&json!({"input_tokens": 10, "output_tokens": 5})),
                None,
                None,
            )
            .expect("record resp 1");

        // Turn 2: cache breakpoint moves from index 0 to index 2!
        // msg_u1 and msg_a1 must NOT be re-stored in blobs.jsonl; keep == 1 (msg_u1).
        let body2 = json!({
            "model": "claude-sonnet-4-6",
            "max_tokens": 1024,
            "messages": [
                user_turn1,
                assistant_turn1,
                {"role": "user", "content": [{"type": "text", "text": "check tests", "cache_control": {"type": "ephemeral"}}]}
            ]
        });
        let n2 = trace.record_wire_payload(&body2, 2).expect("record req 2");
        assert_eq!(n2, 2);
        // Only msg_u2 is new; frame, msg_u1, and msg_a1 were already stored!
        assert_eq!(trace.blob_count(), blobs_after_1 + 2); // +msg_a1 (from response) +msg_u2

        // Turn 3 (retry of turn 2): zero new blobs, full prefix keep == 3, add == [].
        let n3 = trace.record_wire_payload(&body2, 2).expect("record retry");
        assert_eq!(n3, 3);
        assert_eq!(trace.blob_count(), blobs_after_1 + 2);

        // Context edit + note.
        trace
            .record_edit(
                3,
                "mid-turn",
                &[user_turn1, assistant_turn1.clone()],
                std::slice::from_ref(&user_turn2),
            )
            .expect("record edit");
        let mut note_extra = Map::new();
        note_extra.insert("text".to_string(), json!("Checking tests"));
        trace
            .record_note(Some(n2), "summary", note_extra)
            .expect("record note");

        // Re-open writer to verify session-resume continuity (seen set + last_items + n).
        let mut resumed = WireTrace::open(&trace_path).expect("reopen trace");
        let n4 = resumed
            .record_wire_payload(&body2, 3)
            .expect("record req 4");
        assert_eq!(n4, 4);
        assert_eq!(resumed.blob_count(), blobs_after_1 + 2);

        // Reader replays, reconstructs byte-identically, and verifies SHA-256.
        let reader = WireTraceReader::open(&trace_path).expect("open reader");
        assert_eq!(reader.request_numbers(), vec![1, 2, 3, 4]);
        for n in [1, 2, 3, 4] {
            assert!(
                reader.verify(n),
                "sha256 verification failed for request {n}"
            );
        }
        assert_eq!(reader.body(1).expect("body 1"), body1);
        assert_eq!(reader.body(2).expect("body 2"), body2);
        assert_eq!(reader.body(3).expect("body 3"), body2);
        assert_eq!(reader.body(4).expect("body 4"), body2);

        let rec2 = reader.request(2).expect("rec 2");
        assert_eq!(rec2.keep, 1);
        assert_eq!(rec2.add.len(), 2);
        assert_eq!(rec2.cache_points, vec![2]);

        let rec3 = reader.request(3).expect("rec 3");
        assert_eq!(rec3.keep, 3);
        assert!(rec3.add.is_empty());

        assert_eq!(reader.output(1), Some(vec![assistant_turn1]));
        assert_eq!(reader.edits().len(), 1);
        assert_eq!(reader.notes().len(), 1);
    }

    #[test]
    fn reader_survives_truncated_trailing_jsonl_line() {
        let dir = tempdir().expect("tempdir");
        let trace_path = dir.path().join("trace");
        let mut trace = WireTrace::open(&trace_path).expect("open");
        let body = json!({"model": "gpt-5", "input": [{"role": "user", "content": "ping"}]});
        let n = trace.record_wire_payload(&body, 1).expect("record");
        assert_eq!(n, 1);

        // Simulate a mid-write crash leaving an incomplete JSON line in both files.
        append_private_line(trace.blobs_path(), "{\"h\":\"deadbeef\",\"v\":{").expect("corrupt");
        append_private_line(trace.requests_path(), "{\"n\":2,\"kind\":\"req").expect("corrupt");

        let reader = WireTraceReader::open(&trace_path).expect("open reader");
        assert_eq!(reader.request_numbers(), vec![1]);
        assert!(reader.verify(1));
        assert_eq!(reader.body(1), Some(body));
    }
}
