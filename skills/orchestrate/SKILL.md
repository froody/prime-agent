---
name: orchestrate
description: "Planner-executor loop over a persistent RLM executor child (rlm.orchestrate). Keeps the parent planner model and prompt cache warm while a cheaper executor runs plans, builds, and tests and hands back compact DONE / REPLAN / CHECKPOINT reports."
---

# Orchestrate

`rlm.orchestrate` ports Antigravity's bidirectional planner-executor workflow (`planexecute`) onto Prime Agent's persistent RLM child sessions instead of swapping models inside one conversation.

## Why RLM instead of in-session model switching

Swapping models mid-conversation splits provider prefix caches per model, forces cross-model re-uploads of the full trajectory, and strips thinking signatures (`transform_messages.rs`). With `rlm.orchestrate`, the parent stays on one planner model with a warm cache (kept alive across long child runs by `cache_keepalive`), while a single persistent executor child runs compact plan packets on its own cheaper model and warm cache.

Use the right tool for each pattern:

- Questions, reviews, or small settled edits: answer directly on the current model (single-agent collapse, no child spawned).
- Upfront per-prompt model routing (like Gemini web "Auto"): enable `interventions.modelRouter` (`StickyModelRouter`).
- Sequential planner-executor feature work, fixes, and debugging: `rlm.orchestrate`.
- Parallel independent tasks: `rlm.spawn_many`.
- Multi-stage DAGs or guarded state machines: `rlm.factory`.

## API

- `await rlm.orchestrate.delegate(plan, *, replan_if=None, model=None, thinking=None, cwd=None, name="executor", review_every=8, reset=False) -> OrchestrateDispatch`: spawns a persistent executor child on the first call and reuses it via `agent_message.send` on subsequent revisions so its prompt cache stays warm. Pass `model` and `thinking` (for example `model="litellm/gemini-4-hydrogen"`, `thinking="high"`) on the first call; pass `reset=True` to change executor model or clear stale context. `plan` is framed as a non-system instruction with explicit `Re-plan if:` triggers and an optional `review_every` checkpoint cadence.
- `await rlm.orchestrate.report(name="executor", *, timeout_ms=0) -> OrchestrateReport`: drains executor inbox messages, parses the leading `STATUS: DONE | REPLAN | CHECKPOINT` line, and attaches the `RLMChildResult` snapshot. Non-blocking by default (`timeout_ms=0`).
- `await rlm.orchestrate.status(name="executor") -> RLMChildResult | None`: non-blocking child snapshot.
- `await rlm.orchestrate.stop(name="executor") -> RLMSubagent | None`: deletes the persistent executor child when finished.

## Workflow

1. Explore read-only on the parent planner model and write a concrete plan with explicit `replan_if` conditions and verification commands.
2. Call `await rlm.orchestrate.delegate(plan, model=..., thinking=..., replan_if=[...])` and end the turn if no parallel work remains.
3. When the executor replies, inspect `await rlm.orchestrate.report()`. On `DONE`, verify summary/diff if needed and respond to the user. On `REPLAN` or `CHECKPOINT`, update the plan on the still-warm parent cache and call `await rlm.orchestrate.delegate(revised_plan, ...)` to reuse the same executor child.
4. Call `await rlm.orchestrate.stop()` when starting an unrelated task that should not inherit executor context.
