# Research Analysis: Chisle Upstream, Microsoft FreeHand, and Directory-Scoped Session History

Captured on 2026-12-18 against `feat/decision-model-interventions` (pre-rebase baseline `2f5450c6a`, rebased onto `origin/main` `cd41100ea` at `707969b5f`).

---

## Part 1: JayPokale/Chisle Upstream Audit (`v3.6.1` → `904811c`)

Upstream audit: `JayPokale/Chisle` cloned at `/tmp/upstream-chisle` (`904811c`, 7 commits past `v3.14.2`).
Local baseline: `bbfb70ca1` ported upstream `v3.6.1` (`868464c`); `162acfb13` intentionally dropped `ipython`/`python_repl` from `DEFAULT_TOOLS`.
Unchanged upstream since `v3.6.1`: `audit.md`, `review.md`, `chisle-help`, `chisle-mode.js` (toggle regexes & section headings).

### Worth slurping

1. **Leaner ruleset (`rules.md`)** — upstream `8aedb22` (v3.8.0), `35ff4a2` (v3.9.0) (`skills/chisle/SKILL.md`) → `crates/pa-core/src/chisle/rules.md`.
   - Tightens `## Thinking Is Billed Too`: no restating request, no drafting reply/code in thinking, no rule re-checking, pick common default for unstated stack/DB/lang in one line.
   - Drops 3 deliberation-heavy bullets from `## Code Rules` (ship-lazy-and-ask, `// chisle:` shortcut markers, mandatory runnable check).

2. **`SALVAGE` regex boundary bugfix** — upstream `31d7fef` (v3.8.0, #38) (`hooks/chisle-compress-output.js`) → `crates/pa-core/src/chisle/compress.rs` + `compress/tests.rs`.
   - Current `ASCII_BOUNDARY` treats `_` as a word char and expects a boundary after `err!`, dropping `FATAL_MEMORY_PROBE`, `APP_ERROR_CODE`, and `npm ERR! ...` from elided middles.
   - Switch to `(?<![A-Za-z0-9])(?:err!|(?:...)(?![A-Za-z0-9]))`.

3. **Scrub tier: text-level JSON minification + passing-test/progress run collapse** — upstream `7b39773` (v3.9.0) (`hooks/chisle-compress-output.js`) → `crates/pa-core/src/chisle/compress.rs` + `compress/tests.rs`.
   - `minify_json` after ANSI strip: validates JSON (`IgnoredAny`), strips whitespace outside string literals at text level (preserves big-int IDs); useful for `mcp__*` JSON outputs.
   - Collapses ≥6 consecutive `NOISE_RE` (passing test / download / compile) lines to first 2 + `... [chisle: N more passing/progress lines like these] ...` + last 1; any `SALVAGE` match breaks the run.

4. **Spill raw original instead of scrubbed copy** — upstream `0daa691` (v3.13.0) (`hooks/chisle-compress-output.js` `transform`) → `crates/pa-core/src/chisle/compress.rs` + `compress/tests.rs`.
   - Pass raw `text` (not post-scrub/filter `t`) to `spill(...)` so recovery files preserve exact unfiltered output.

5. **Command-aware output filters (RTK-style, post-hoc)** — upstream `0daa691` (v3.13.0), `cc9e51d`, `6afe62c`, `d258323` (v3.14.0), `4a724bd` (#61), `10fed7e` (#59), `b735937` (#66) (`hooks/chisle-command-filters.js`, `hooks/chisle-compress-output.js`, `NOTICE`) → new `crates/pa-core/src/chisle/command_filters.rs` + `compress.rs`, `config.rs` (`compress.filters` / `CHISLE_COMPRESS_FILTERS=0`), `session.rs` (read `context.args["command"]`).
   - Runs before `scrub`/`elide` at any size (any shrink wins; `SCRUB_MIN`/`MIN_WIN` gate only generic tiers).
   - Filters `git status/push/pull/fetch/clone/log/show/diff/branch`, `ls -l`, `wc`, `grep -rn`/`rg`, test runners (`pytest`, `jest`, `vitest`, `mocha`, `node --test` spec+TAP, `go test -v`, `cargo test`/`nextest`, pkg-manager/make tests), install/build progress (`npm/pnpm/yarn/bun/pip/uv/poetry/cargo/go/docker`).
   - Safety: skips non-`head`/`tail` pipes (`| cat` = raw), skips `rtk`, requires every printing segment in compound calls to share a kind, keeps `git log` trailers and multi-commit `-p` blank context lines.
   - Note: credit RTK design in module doc per upstream `NOTICE` (no RTK code copied).

### Skip / N/A

- **`hooks/chisle-run.js` PreToolUse wrapper** (`cc9e51d`, `cf2e0d0`, `CHISLE_COMPRESS_WRAP`): Claude Code `PostToolUseFailure` cannot rewrite failed Bash output; prime-agent's `after_tool_call` (`pa-agent/src/agent_loop/tool_call.rs`) already runs on `is_error == true`.
- **`npx chisle tools` schema/skill trimmer** (`48cd345`, `1b3c45a`): rewrites Claude Code `settings.json` (`permissions.deny` / `skillOverrides`).
- **`hooks/chisle-mcp-proxy.js` / `mcp wrap`** (`8e4de93`, `01fee66`, `1931b0a`): prime-agent already compresses `mcp__*` at `after_tool_call`.
- **Host-specific plumbing**: OpenCode v2 (`f1e4915`), Copilot CLI (`8e4de93`), Antigravity (`cf2e0d0`), Claude Code `PowerShell` matcher (`e2fd6aa`), Pi OMP `systemPrompt` array & `promptHasRules` fix (`7b05eb8`, `ebc38df` — prime-agent tracks rules via `RULES_CUSTOM_TYPE` custom rows in `owed_row`), installer star prompt, site/README art/benchmarks.
- **Keep local divergence `162acfb13`**: keep `python_repl` (`ipython`) out of `DEFAULT_TOOLS`.

### Optional / ask user

- **Command filters on RLM kernel `bash()`**: In RLM mode the model calls `bash(...)` inside `python_repl` (excluded from `DEFAULT_TOOLS` by `162acfb13`), not a top-level `"bash"` tool — so wiring command filters only into `after_tool_call` won't affect RLM `bash()` calls unless also applied at the kernel `bash()` / `bash-done` notice boundary. Ask whether to port for `after_tool_call` only or also wire RLM kernel `bash()`.
- **Resume nudge** (`1b2ec06`, v3.9.0, `hooks/chisle-mode-tracker.js`): user-only notice suggesting `/compact` or `/clear` after ≥60m idle with ≥150k context (expired prompt cache). Would require surface/notice plumbing beyond `crates/pa-core/src/chisle/`.
- **Atomic + symlink-safe spill writes** (`75ab7e8`, `e6c0d0a`, `b8268f8`) → `crates/pa-core/src/chisle/session.rs` (`spill`): switch `fs::write` + `metadata()` to `symlink_metadata()` + `pa-core`'s atomic write helper. Minor hardening since spill dir is already under per-session artifacts.

---

## Part 2: Microsoft FreeHand Audit (`microsoft/FreeHand`)

## What FreeHand Is
**Microsoft Research's Freehand** (`microsoft/FreeHand`, arXiv:2612.02442) is a Python agent harness built around the Bitter Lesson: a ~200-word descriptive system prompt (`src/freehand/prompt.md`), a single `bash` tool with model-chosen timeouts, a per-turn token/cost/time meter, and a model-editable `transcript.json` instead of mandatory auto-compaction. Around that tiny model-facing core sits a polished human-facing stack: TUI, local web UI, Electron desktop workbench (files/diff/git/PTY/worktrees), per-turn 3-way-merge `/undo`, ACP v1, and user lifecycle hooks.

---

## Ideas Worth Copying into `prime-agent` (Ranked by Value vs Effort)

### 1. In-flight Anthropic prompt-cache keepalive during long tool calls *(High value / Low effort)*
- **FreeHand:** `src/freehand/runtime/agent.py:1615-1684` (`_wait_command`, `_refresh_cache`)
- **Gap in `prime-agent`:** `pa-core/src/session_engine/cache_keepalive.rs` only pings *once when idle after turn end* (at 270s) to promote 5m→1h TTL. A 6+ minute `bash()` / `python_repl` build still expires the 5-minute Anthropic cache mid-turn.
- **Copy:** Ping every ~240s *while a tool call is running* (`max_tokens: 0`), guarded by FreeHand's break-even ceiling (`cost + cache_tokens * (write - read)`) and immediate socket abort when the tool finishes or cancels.
- **Fit:** Extend `pa-core/src/session_engine/cache_keepalive.rs` + arm during active tool execution in `pa-core/src/session_engine/tool_bridge.rs`.

### 2. Per-turn file snapshots + 3-way-merge `/undo` and `/diff` *(High value / Medium effort)*
- **FreeHand:** `src/freehand/snapshots.py` (610 lines) + `runtime/agent.py:1534-1536` (`tools_gate`)
- **Gap in `prime-agent`:** `/tree` and `/fork` rewind conversation state, not working-tree files.
- **Copy:**
  - Private bare-style git dir per workdir (`~/.prime/agent/snapshots/<name>-<hash>`) borrowing `.git/objects` via `objects/info/alternates` (zero duplication, never mutates the repo's `.git`/index/branches; skips `.gitignore`, `>1MB`, `node_modules`/`.venv`/etc.).
  - Run turn-start snapshot **concurrently with the first LLM call**, gating only the first tool call (`tools_gate`) → zero TTFT regression.
  - Record turn-start + turn-end commits and run `git merge-file` (`ours=current, base=turn-end, theirs=turn-start`) so `/undo` reverts *only the agent's lines* while preserving concurrent human edits; fail closed on overlapping conflicts, nested `.git` repos, or symlinks escaping `workdir`.
- **Fit:** New `pa-core/src/snapshots.rs` + turn/tool hooks in `pa-core/src/session_engine/` + `/undo` & `/diff` in `pa-types/src/slash_commands.rs`, `pa-daemon`, `pa-tui`.

### 3. Mid-turn WebSocket `response.steer` for OpenAI Responses *(High value / Low-Medium effort)*
- **FreeHand:** `src/freehand/runtime/providers.py:362-490`, `src/freehand/runtime/wsclient.py`
- **Gap in `prime-agent`:** Already has Responses WebSocket transport (`pa-ai/src/providers/openai_codex_responses/websocket.rs`) and next-step steering, but not live mid-stream `response.steer`.
- **Copy:** Send `{"type": "response.steer", "previous_response_id": ..., "input": text}` over the active WS when the user steers mid-generation; model finishes its current item and pivots in a continuation response without aborting/discarding partial work; fall back cleanly to the existing next-step queue if rejected or if the response ends in a tool call.
- **Fit:** `pa-ai/src/providers/openai_codex_responses/websocket.rs` + `pa-agent/src/agent_loop/response.rs` + `pa-daemon/src/worker/turn.rs`.

### 4. User lifecycle hooks (`pre_bash`/`post_bash`/`post_turn`) & `shell_environment_policy` *(Medium-High value / Low effort)*
- **FreeHand:** `src/freehand/hooks.py` (113 lines), `src/freehand/runtime/shellenv.py` (43 lines)
- **Gap in `prime-agent`:** `tool_risk_gate.rs` is LLM-backed; `pa-core/src/kernel/python_env.rs` scrubs Python path hijacks (`PYTHONPATH`, etc.) but not secret env vars for child commands.
- **Copy:**
  - User-config-only (never repo-level) deterministic hooks receiving JSON on stdin; non-zero `pre_bash` blocks execution and feeds stderr back to the model. Nice implementation detail: redirect hook stdio to temp files instead of pipes so hooks that fork background notifiers don't hang waiting for pipe EOF.
  - Opt-in `shell_environment_policy` (`inherit: all|core|none`, `ignore_default_excludes: false` scrubbing `*KEY*`/`*SECRET*`/`*TOKEN*`, `exclude`/`include_only`/`set`).
- **Fit:** `pa-core/src/settings/types.rs`, `pa-core/src/session_engine/interventions/` (as a `BeforeToolCallFn`), `pa-core/src/kernel/python_env.rs` + `rlm_runtime.rs`.

### 5. Per-turn model-visible meter + optional model-driven context pruning *(Medium-High value / Low for meter, Medium for pruning)*
- **FreeHand:** `src/freehand/runtime/agent.py:1703-1712` (`status_line`), `agent.py:1016-1071` (`load_transcript_if_edited`)
- **Copy:**
  - **Meter (trivial):** Append a 1-line trailing status note (`turn N | context X/Y tokens | cached Z% | $C | T min`) so the model knows its own context/cost/time budget without spending a tool call on `compact.status()`. (Trailing append preserves prompt-cache prefix.)
  - **Self-pruning (medium):** Rather than a raw mutable `transcript.json` (bad fit for append-only JSONL + daemon workers), expose an RLM context-pruning primitive (e.g. drop/summarize selected earlier turn ranges) alongside `pa-core/src/sol/online_compact.rs`, while keeping the on-disk JSONL lossless.
- **Fit:** `pa-core/src/session_engine/turn_boundary.rs` / `sol/online_compact.rs` + `rlm_runtime.rs`.

### 6. Terminal light/dark auto-detection (DEC mode 2031 + OSC 11) *(Medium value / Low effort)*
- **FreeHand:** `src/freehand/terminal_theme.py` (123 lines)
- **Gap in `prime-agent`:** `pa-tui/src/theme.rs` has static `prime`/`dark`/`light` themes with no terminal appearance negotiation.
- **Copy:** Probe DEC private mode 2031 (`[?2031$p` → `[?2031h` for live OS dark/light switch events) with OSC 11 (`]11;?\`) fallback, parsed inside the input stream with bracketed-paste exclusion so escape reports never leak into keybindings.
- **Fit:** `pa-tui/src/theme.rs` + `pa-tui/src/input.rs`.

### 7. Repo trust gate + safe read-only git flags *(Medium value / Low-Medium effort)*
- **FreeHand:** `docs/security.md`, `src/freehand/snapshots.py:37` (`-c core.fsmonitor=false`), `session.py` (`projects` trusted/untrusted map)
- **Copy:** Prompt once per repo before loading project `AGENTS.md` / repo skills (skip in headless unless trusted), and pass `-c core.fsmonitor=false` + disable external diff/`textconv` drivers on read-only git probes (`pa-core/src/session/manager/git.rs`) so opening an untrusted repo never runs `.git/config` commands.
- **Fit:** `pa-core/src/settings/types.rs`, `pa-core/src/resources/resolution.rs`, `pa-core/src/skills/discovery.rs`, `pa-core/src/session/manager/git.rs`.

### 8. Small high-leverage ops/runtime touches *(Low effort each)*
- **Content-addressed lossless wire trace** (`src/freehand/runtime/calltrace.py`, 182 lines): `blobs.jsonl` (SHA-256 deduped JSON items) + `requests.jsonl` (`keep: N`, `add: [hashes]`, `cache_points`) → tiny disk footprint for exact wire replay & cache-breakpoint debugging (`pa-core/src/agent_traces/` or `request_timing/payload.rs`).
- **Zero-extra-call progress reminder** (`src/freehand/runtime/progress.py`, 52 lines): rides the next existing request after 5 silent tool turns or 60s without user-facing text (max 3 per turn); useful for root interactive sessions (`pa-core/src/session_engine/`).
- **Local-refused fast-fail vs unbounded remote retry** (`runtime/agent.py:617-680, 1179-1212`): fail fast (3 tries) on localhost connection refused, keep waiting (5→60s backoff, optional `retry_budget_s`) on dropped remote networks (`pa-core/src/session_engine/provider_retry.rs`).
- **CLI ops**: `doctor` (offline env/security check), `gc --days N --dry-run`, and cross-harness `stats` (`src/freehand/stats.py` comparing token/cache/cost against `~/.codex` and `~/.claude`) in `pa-cli`.

---

## Already in `prime-agent` or Not Worth Copying
- **Already present in `prime-agent` (at `2f5450c6a`):** ACP v1 (`pa-daemon/src/acp/`), self-contained HTML export (`pa-core/src/export_html/`), OpenAI Responses `service_tier` & `/fast`/`/tier`, idle prompt-cache keepalive (`cache_keepalive.rs`), `/btw` side questions, `/tree`/`/fork`/`/clone`, external editor (`external_editor.rs`), transcript search (`transcript_search.rs`), mouse toggle, quota-park (`provider_park.rs`), cache-economics online compaction (`pa-core/src/sol/online_compact.rs`).
- **Skip / bad fit:**
  - *7-line prompt + bash-only*: conflicts with `prime-agent`'s RLM Python REPL, multi-agent/board/factory, and continual-harness model (and FreeHand's own paper shows it regresses on non-frontier models).
  - *Web UI + Electron desktop workbench* (`server.py`, `workbench.py`, `desktop/`): massive surface area outside `prime-agent`'s TUI + daemon + ACP/A2A architecture.
  - *`next_question` ghost suggestions* (`suggestions.py`): extra uncached LLM call per turn with low payoff in a power-user TUI.
  - *60fps spark/shake context-slam animation* (`meter.py`): novelty visual effect; misaligned with `pa-tui`'s low-latency/minimal-chrome posture.
  - *Mandatory `description` arg on bash tool* (`runtime/agent.py:286-303`): adds per-call output tokens and changes the frozen tool surface contract (`AGENTS.md`).

---

## Part 3: Optional Directory-Scoped Session History Design

# Optional Directory-Scoped Session History — Research & Design

## 1. Current `prime-agent` Architecture (`2f5450c6a`)

- **Storage & header (`crates/pa-types/src/session.rs`, `crates/pa-core/src/session/manager/lifecycle.rs`, `git.rs`):**
  - Flat `~/.prime/agent/sessions/<id>.jsonl`. Line 1 is `SessionHeader` with `id`, `timestamp`, `cwd`, `parent_session`, `rlm_depth`, and **`git: Option<GitContext>`** (`repo_url`, `commit`, `branch`).
  - `capture_git_context(&cwd)` already runs 3 concurrent `git --no-optional-locks` probes (`rev-parse HEAD`, `branch --show-current`, `remote get-url origin`) and normalizes `repo_url` via `crate::packages::parse_git_url`. It does **not** yet capture `git-common-dir` or repo-relative `subpath`/`repo_root`.
- **Indexing & cache (`crates/pa-daemon/src/session_store/info.rs`, `info_sidecar.rs`, `session_scan.rs`):**
  - `SessionInfo` + LRU `SessionInfoScanCache` (4096 entries) + persisted `<stem>.info-cache.json` sidecars (`INFO_SIDECAR_VERSION = 5`).
  - **Gap:** `SessionScanState::build_info` copies `header.cwd` into `SessionInfo`, but **drops `header.git`**.
  - `list_sessions_with` paginates mtime-sorted `.jsonl` files via `snapshot:<uuid>:<offset>` cursors.
- **Daemon wire & filtering (`crates/pa-types/src/daemon/command.rs`, `outbound.rs`, `crates/pa-daemon/src/supervisor/sessions.rs`, `known_sessions.rs`):**
  - `DaemonCommand::ListSavedSessions` **already has** `cwd: Option<String>` and `scope: Value`. Today `handle_saved_session_list` only checks `scope.as_str() == Some("current")` with exact string match `info.cwd == scan_cwd` (same exact match in `known_sessions::scan_known_sessions` for `List`).
  - `DaemonSavedSessionInfo` carries `cwd`, no git/repo/subpath metadata.
  - `search_session_content` (`crates/pa-daemon/src/session_content_search.rs`) scans all `.jsonl` files in `session_dir` with no scope filter.
- **TUI picker (`crates/pa-tui/src/agents_view.rs`, `agents_view_state.rs`, `agents_view_search.rs`):**
  - `spawn_saved_catalog_fetch` always sends `scope: Value::Null` (unscoped global list).
  - Reconciles live daemon roster + saved catalog (`reconcile_unified_sessions`); `retain_hits_with_ancestors` preserves subagent tree parents.
  - Search (`agents_view_search.rs`) matches `(name, id, cwd)` via fuzzy/phrase/`re:`; `ctrl+g` toggles `search_session_content`.
- **CLI `--continue` / `--resume` (`crates/pa-core/src/session/discovery.rs`, `crates/pa-cli/src/interactive_mode.rs`, `print_runtime.rs`):**
  - `find_most_recent_session_for_cwd` and `resolve_session_path` (local vs global tier) use exact `normalize_cwd(header.cwd) == normalize_cwd(cwd)`.
- **Settings (`crates/pa-core/src/settings/types.rs`, `manager.rs`, `interactive_settings.rs`):**
  - `~/.prime/agent/settings.json` deep-merged with `.prime/settings.json`; unknown keys preserved via `extra`.

---

## 2. How `opencode` Does It (`anomalyco/opencode` `dev`)

- **Project identity (`packages/core/src/project.ts`):**
  - Resolves a `ProjectID` per checkout in priority order: (1) hash of normalized `origin` URL (`git-remote:<host>/<path>`), (2) cached `<git-common-dir>/opencode`, (3) first git root commit (`git rev-list --max-parents=0`), (4) hash of `directory:<abs-path>` outside git.
  - Detects linked worktrees via `git-common-dir`; all worktrees/clones of one repo share one `ProjectID`. Each session stores `(project_id, directory, subpath)` where `subpath` is relative to the worktree root.
- **UI & config (`packages/cli-rs/crates/tui/src/dialogs/session_list.rs`, `packages/core/src/session/store.ts`):**
  - Config `tabs.scope: "cwd" | "global"` (defaults to `"cwd"`). Picker has one binary toggle (`ctrl+a`: current scope ↔ all projects), persisted in local TUI storage.
- **What works:** Worktrees of the same repo unify automatically; remote-based ID survives deleted/recreated worktrees and separate clones; cached `.git` fingerprint avoids repeated git spawns.
- **Where it falls short for our workflows:**
  1. `SessionStore.list` enforces **exact** `project_id = X AND path = input.subpath` (`store.ts:181`). Launching from `polez` root (`subpath=""`) and `polez/tools/python/apps/harness` (`subpath="tools/python/apps/harness"`) puts sessions into **disjoint buckets** — no subtree matching and no repo-wide rung between current dir and all projects.
  2. Binary toggle (`cwd` vs `all`) has no middle rungs (`dir` / `subpath` / `repo`) and no multi-repo grouping (`polez` + `infra`).

---

## 3. Scope Key Tradeoffs

| Key | Strengths | Weaknesses |
|---|---|---|
| Exact `cwd` | Zero git calls; strict isolation (good for `prime-agent`). | Splits worktrees and subdirs. |
| `cwd` subtree (`prefix`) | Includes subdirs under one checkout. | Splits across git worktrees. |
| `git-common-dir` | 100% local, handles all worktrees of a clone, works without `origin` or with local forks. | Does not unify two separate clones; breaks if clone path moves. |
| `git-remote` (`origin`) | **Already in `SessionHeader.git.repo_url`!** Unifies worktrees + separate clones; still matches sessions from **deleted worktrees** (zero migration for existing JSONL). | Absent in local-only repos (needs `git-common-dir` fallback). |
| `repo_id + relpath` (subtree) | Matches `polez-wt*/tools/python/apps/harness` across all worktrees AND includes descendants. | Launching inside subdir excludes root-started sessions unless user steps up to `repo` scope. |
| Workspace groups (config) | Only clean, explicit way to unify multi-repo workflows (`polez` + `infra`). | Requires user config (opt-in). |

**Recommended composite repo identity (`repo_id`):**
`normalized origin remote (host/path)` → fallback `canonical git-common-dir` → fallback `None` (non-git: uses `cwd`).
This gives instant backward compatibility with existing `SessionHeader.git.repo_url`, survives deleted worktrees, and still unifies worktrees of local-only repos.

---

## 4. Recommended Design

Keep v1 small: **one scope ladder**, **one global setting** (with string shorthand + optional overrides/groups), and **one picker cycle key**.

### A. The Scope Ladder (resolved from launch `cwd`)
1. `"all"` *(default — preserves current unscoped behavior)*: every session.
2. `"group:<name>"` *(only present in cycle if launch `cwd` belongs to a configured group)*: union of member matchers (repos and/or paths).
3. `"repo"`: same `repo_id` across all worktrees, clones, and subdirs (falls back to `"dir"` outside git).
4. `"subpath"`: same `repo_id` AND session `relpath` equals or is a descendant of current `relpath` (`rel == cur || rel.starts_with(cur + "/")`) across all worktrees (outside git: `cwd` subtree).
5. `"dir"`: exact normalized `cwd` match only.

### B. Global Setting (`~/.prime/agent/settings.json`)
`sessionScope` accepts either a simple string or an object:

```json
// Simple (most users):
{ "sessionScope": "repo" }   // "all" (default) | "repo" | "subpath" | "dir"

// Power-user form (covers all 5 workflows):
{
  "sessionScope": {
    "default": "repo",
    "overrides": {
      "~/src/prime-agent": "dir",
      "repo:neara/polez/tools/python/apps/harness": "subpath",
      "repo:neara/polez": "group:polez-infra",
      "repo:neara/infra": "group:polez-infra"
    },
    "groups": {
      "polez-infra": ["repo:neara/polez", "repo:neara/infra"]
    }
  }
}
```

- **Precedence for `overrides`:** exact path > longest path prefix > `repo:<id>/<subpath>` (longest subpath) > `repo:<id>` > `default`. (`repo:` matches suffix of normalized `repo_url`, so `repo:neara/polez` matches `github.com/neara/polez` cleanly without forcing host boilerplate.)
- **Global-only vs project-merge:** Keep `sessionScope` global-only (like `harnessRefinements` in `interactive_settings.rs`) so worktrees don't need `.prime/settings.json` files and repos can't silently hide the user's history.

### C. How Each Workflow Maps Cleanly
1. **Strict directory (`prime-agent`):** `overrides["~/src/prime-agent"] = "dir"` → exact `cwd` match.
2. **Any worktree of `polez`:** `default: "repo"` (or `repo:neara/polez` override) → all `polez` worktrees share one `repo_id` (`github.com/neara/polez`, fallback `git-common-dir`). Deleted worktrees still match via `header.git.repo_url`.
3. **Subdirectory `polez/tools/python/apps/harness`:** `subpath` scope matches `(repo_id == polez, relpath == "tools/python/apps/harness" || descendant)` across every worktree.
4. **Working on `harness` from `polez` root:**
   - Started from `polez` root (`relpath == ""`): both `repo` and `subpath` include root + `harness` sessions.
   - Started from `polez/.../harness` wanting root-started `harness` sessions: **one keypress** in `agents_view` steps `subpath → repo` (and typing `harness` filters titles/cwds immediately).
   - *Explicitly deferred (avoid v1 over-engineering):* do NOT track every file touched during a session in v1 (noisy + high write churn). Only revisit if stepping `subpath → repo` + typing `harness` proves insufficient in practice.
5. **Multi-repo (`polez` + `infra`):** `groups["polez-infra"]` unifies both repos (across all worktrees of both). Launching in either repo starts in `group:polez-infra`; cycling still lets you narrow to `repo`/`subpath`/`dir` or widen to `all`.

### D. TUI & CLI UX Details
- **1-key scope cycle in `agents_view`:** Add keybinding `app.agents.cycleScope` (e.g. `ctrl+s` or `alt+s`, avoiding `ctrl+g` content search) cycling through applicable rungs: `dir → subpath → repo → [group] → all` (omitting `subpath`/`repo` outside git).
- **Header badge + running-elsewhere indicator:** Render active scope in the splash/prompt header (e.g. `scope: repo (polez)` or `scope: group:polez-infra`). When scoped hides live Running/Idle daemon sessions from other repos, show `· N running elsewhere` so background agents never disappear invisibly.
- **Live + saved consistency:** Apply the same scope predicate to live roster rows (preserving subagent trees via `retain_hits_with_ancestors` — if a root session matches, keep its children even if a child spawned with a different `cwd`).
- **Search query escape hatch:** Keep existing fuzzy match on `(name, id, cwd)`; optionally add `in:all` / `dir:<frag>` token later if needed, though 1-key cycle already covers switching to `all`.
- **`--continue` (`-c`) behavior:**
  - When `sessionScope` is unset/`"all"`: keep existing exact-`cwd` matching (no behavioral change).
  - When `sessionScope` resolves to `dir | subpath | repo | group`: resolve most recent session in that scope (safe because interactive `-c` opens `agents_view` preselected on the candidate rather than blindly resuming).
- **Content search (`ctrl+g`):** Pass the active `scope` filter to `search_session_content` too, so full-text search only scans in-scope `.jsonl` files (faster and avoids leaking out-of-scope hits).

---

## 5. Exact `prime-agent` Seams & Backward Compatibility

Layering stays strictly within existing crate ownership (`pa-types` → `pa-core` → `pa-daemon` / `pa-tui` → `pa-cli`):

1. **`crates/pa-types/src/session.rs`:**
   - Extend `GitContext` with optional `#[serde(default, skip_serializing_if = "Option::is_none")]`: `common_dir: Option<String>`, `repo_root: Option<String>` (or `relpath: Option<String>`). Wire/JSONL backward compatible.
2. **`crates/pa-types/src/daemon/command.rs` & `outbound.rs`:**
   - Define a typed `SessionScopeFilter` (or structured JSON accepted by existing `ListSavedSessions.scope: Value` alongside legacy `"current"` string) and optional `scope` on `SearchSessionContent`.
   - Optionally expose `git: Option<GitContext>` on `DaemonSavedSessionInfo` so TUI can also filter live/already-loaded rows locally when narrowing scope without re-fetching.
3. **`crates/pa-core/src/session/manager/git.rs`:**
   - Add 2 concurrent probes to `capture_git_context`: `rev-parse --path-format=absolute --git-common-dir` and `rev-parse --show-toplevel` (same parallel spawn, ~0ms added wall time).
   - Add a small pure scope-resolver module (e.g. `crates/pa-core/src/session/scope.rs`): `resolve_dir_identity(cwd)` + `SessionScopeMatcher::matches(cwd, git)` shared by `discovery.rs`, `pa-daemon`, and `pa-cli`.
4. **`crates/pa-core/src/settings/types.rs`, `interactive_settings.rs`, `merge.rs`:**
   - Add `session_scope: Option<SessionScopeSetting>` (untagged enum: `Mode(SessionScopeMode)` | `Config(SessionScopeConfig)`).
   - Expose getter/setter in `interactive_settings.rs` (global-only) and a `/settings` row cycling `all / dir / subpath / repo`.
5. **`crates/pa-core/src/session/discovery.rs`:**
   - Add `find_most_recent_session_for_scope` (reusing `SessionScopeMatcher`) for `--continue`.
6. **`crates/pa-daemon/src/session_store/info.rs` & `info_sidecar.rs`:**
   - Retain `header.git: Option<GitContext>` on `SessionInfo`.
   - Bump `INFO_SIDECAR_VERSION` (`5 -> 6`) so old sidecars cold-rescan once cleanly.
7. **`crates/pa-daemon/src/supervisor/sessions.rs`, `known_sessions.rs`, `session_content_search.rs`:**
   - **Server-side filtering in `handle_saved_session_list`:** Crucial because `ListSavedSessions` paginates (`limit`/`cursor`) — filtering only in TUI would fill page 1 with out-of-scope rows.
   - **Legacy JSONL compatibility (zero migration):** Keep a daemon-local `HashMap<PathBuf, DirGitIdentity>` cache (bounded/TTL'd). When an older `.jsonl` header has `cwd` (and maybe `git.repo_url`) but lacks `common_dir`/`repo_root`, probe `header.cwd` once per unique directory if it still exists on disk; if the worktree was deleted, match `repo` scope via `header.git.repo_url` alone.
   - Note: `ListSavedSessions` should count `limit` against **in-scope** emitted rows (or bounded file-scan budget) so page 1 returns a full page of matching sessions instead of an empty page with `remaining > 0`.
8. **`crates/pa-tui/src/agents_view.rs`, `agents_view_state.rs`, `agents_view/render.rs`, `keybindings.rs`:**
   - Pass initial resolved scope via `AgentsViewOptions` (wired in `crates/pa-cli/src/interactive_mode.rs` from `SettingsManager`).
   - Send `scope` in `spawn_saved_catalog_fetch` and `content_search.rs`; filter live roster rows with the same matcher while counting hidden running agents for the header badge; wire `app.agents.cycleScope` to cycle rungs and re-fetch (or filter client-side when narrowing from an already-loaded `"all"` catalog).
   - Add telemetry event in `pa-telemetry` if shipping as a user-visible feature (primitives only: scope mode name, cycle action — no paths or repo names).
