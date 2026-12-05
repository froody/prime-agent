# Decision Model, `rlm.decide`, and Runtime Interventions

Prime Agent supports a dedicated `decisionModel` for fast, structured classification and routing calls. You can invoke it directly from the persistent Python REPL with `rlm.decide`, spawn a lightweight `kind="decision"` child with `rlm.spawn`, or enable opt-in runtime interventions (`toolRiskGate`, `injectionGuard`, `steeringCritic`, `modelRouter`) in `settings.json`.

## Configuring `decisionModel`

Set `decisionModel` in `~/.prime/agent/settings.json` (or per-project `.prime/settings.json`), select it interactively in `/settings` under **Decision model**, or override it for a single CLI invocation with `--decision-model <provider/model-id>`.

```sh
prime-agent --decision-model local-systemone/decide-v1
```

In `/settings`, the **Decision model** picker lists native decision backends (`api: "systemone"` and `api: "decisions-api"`) first, followed by standard chat models and `(unset)` to clear the setting. When `allowedModels` is configured, the resolved decision model is checked against the allowlist before every call.

### Supported backends

Prime Agent dispatches decision calls automatically based on the resolved model's `api` field in `models.json`:

- `systemone` (`POST {baseUrl}/systemone`): native System One structured-decision backend, compatible with TypeSafe Jev, Cloudflare Clef, and local Laya-MLX servers. Serves batched `choice`, `noul`, and `score` questions in a single request and returns calibrated confidences and probabilities.
- `decisions-api` (`POST {baseUrl}/v1/decide`): native Decisions API backend (for example Strands `/v1/decide`). Serves single-action `choice` questions natively, and executes multi-question requests with bounded parallel fan-out.
- Standard chat LLMs (any other provider `api`): forced-tool / structured-JSON fallback against any configured chat model when no native decision backend is configured.

Example custom `systemone` provider entry in `~/.prime/agent/models.json`:

```json
{
  "providers": {
    "local-systemone": {
      "baseUrl": "http://127.0.0.1:8080",
      "apiKey": "local-key",
      "api": "systemone",
      "models": [
        { "id": "decide-v1", "input": ["text"] }
      ]
    }
  }
}
```

## Calling `rlm.decide` from the Python REPL

`rlm.decide` sends a structured decision request directly to the configured `decisionModel` without spawning a subagent or starting another kernel.

```python
result = await rlm.decide(
    state={"diff_lines": 18, "tests_passed": True},
    actions={
        "ship": "All checks pass and the diff is focused.",
        "hold": "Checks fail or risky changes need review.",
    },
    instructions="Choose whether to ship this change.",
    min_confidence=0.80,
)
# {"choice": "ship", "confidence": 0.94, "probabilities": {...}, "uncertain": False}
```

Pass either `actions` (single-action mode) or `questions` (batched multi-question mode), never both. Optional `images` accepts up to 4 `data:<mime>;base64,...` strings (requires a decision model whose `input` includes `"image"`).

### Question primitives (`choice`, `noul`, `score`)

In batched `questions` mode, each entry in `questions` is a typed question object and `rlm.decide` returns `{"answers": {<name>: ...}}`:

- `choice`: picks one option from `criteria` (`{"option": "when it applies"}`) or `options` (`["a", "b"]`). Returns `{"choice": str | None, "confidence": float | None, "probabilities": dict | None, "uncertain": bool}`.
- `noul`: evaluates a boolean predicate with optional `instructions`, `true_criteria`, and `false_criteria`. Returns `{"value": bool | None, "confidence": float | None, "uncertain": bool}`.
- `score`: rates the state on a continuous numeric scale with optional `instructions` and `criteria`. Returns `{"score": float | None, "confidence": float | None, "uncertain": bool}`.

```python
batch = await rlm.decide(
    state={"summary": "Touches auth middleware and adds two regression tests."},
    questions={
        "route": {
            "type": "choice",
            "criteria": {
                "merge": "Low risk and ready to merge.",
                "review": "Needs human security review.",
            },
        },
        "touches_auth": {
            "type": "noul",
            "true_criteria": "Modifies authentication, tokens, or permissions.",
            "false_criteria": "Does not touch authentication or permissions.",
        },
        "risk": {
            "type": "score",
            "criteria": "0.0 for trivial edits, 1.0 for high-risk production changes.",
        },
    },
    min_confidence=0.75,
)
```

### Confidence gating (`min_confidence` and `uncertain`)

When `min_confidence` is set (between `0.0` and `1.0`), any answer whose reported `confidence` is below the threshold is returned with `"uncertain": True` and its primary value (`choice`, `value`, or `score`) cleared to `None`. Callers can branch on `answer["uncertain"]` to escalate to a slower model or ask the user.

## Spawning a Decision child (`kind="decision"`)

For message-driven workflows or compatibility with Decision API loops, `rlm.spawn(..., name="decider", kind="decision")` starts a lightweight decision child backed by `decisionModel` with no tools and no Python kernel. Both daemon mode and headless print mode (`prime-agent -p`) support `kind="decision"`.

- Do not pass `model` or `thinking` to `rlm.spawn(..., kind="decision")`; the child always uses `decisionModel`.
- On startup, the child sends a readiness message `{"type": "decision_api.decision", "seq": null, "note": "Decision child ready."}`.
- Send JSON requests (`{"seq": 1, "state": ..., "questions": {"action": {"type": "choice", "criteria": {...}}}}`) via `agent_message.send(...)` and read matching `{"type": "decision_api.decision", "seq": 1, ...}` replies from the inbox.

## Opt-in Runtime Interventions

Runtime interventions are configured under the `interventions` key in `settings.json`. Every intervention is disabled by default until both `interventions.enabled` and the specific intervention's `enabled` flag are set to `true`. Set `interventions.model` to use a different decision model for interventions than `decisionModel` / `--decision-model`.

```json
{
  "decisionModel": "local-systemone/decide-v1",
  "interventions": {
    "enabled": true,
    "toolRiskGate": {
      "enabled": true,
      "minConfidence": 0.85,
      "confirmOnMediumRisk": true,
      "enableSessionTrust": true,
      "headlessBlockOnConfirm": true,
      "allowedTools": ["read"],
      "onError": "deny",
      "timeoutMs": 3000
    },
    "injectionGuard": {
      "enabled": true,
      "minConfidence": 0.80,
      "mode": "annotate",
      "quarantineOnDetect": false,
      "onError": "proceed",
      "timeoutMs": 3000
    },
    "steeringCritic": {
      "enabled": true,
      "minConfidence": 0.85,
      "maxInterventionsPerRun": 2,
      "checkToolCallTurns": true,
      "checkFinalTurns": true,
      "onError": "proceed",
      "timeoutMs": 3000
    },
    "modelRouter": {
      "enabled": true,
      "sticky": true,
      "minConfidence": 0.80,
      "timeoutMs": 2000,
      "candidates": [
        { "model": "anthropic/claude-haiku-4-5", "description": "Simple lookups and quick edits." },
        { "model": "anthropic/claude-sonnet-4-5", "description": "Multi-file refactors and debugging." }
      ]
    }
  }
}
```

### Intervention behaviors

- `toolRiskGate` (`before_tool_call`): classifies each tool invocation before execution. Tools listed in `allowedTools` bypass the check. High-risk calls are blocked; medium-risk or uncertain calls prompt the interactive user (Allow once, Allow for session when `enableSessionTrust` is enabled, or Deny) or block in headless mode when `headlessBlockOnConfirm` is `true`. Use `policy` to supply a custom risk rubric and `onError` (`"deny"` default, or `"proceed"`) for call failures.
- `injectionGuard` (`after_tool_call`): inspects tool outputs for prompt-injection attempts. Supports `mode` values `"annotate"` (prepend a warning), `"redact"`, `"quarantine"` (or `quarantineOnDetect: true` to replace output with a quarantine notice), and `"block"`.
- `steeringCritic` (`after_model_call`): evaluates assistant turns (`checkToolCallTurns`, `checkFinalTurns`) against the user goal and optional custom `instructions`, injecting a corrective steering message when the model drifts, capped at `maxInterventionsPerRun`.
- `modelRouter` (`before_invocation`): routes top-level user prompts across `candidates` before the main model runs. When `sticky` is `true`, the first chosen candidate stays pinned for the session. Image-carrying turns still give `imageModel` precedence over the routed model, and disallowed candidates under `allowedModels` fall back cleanly to the session's default model.
