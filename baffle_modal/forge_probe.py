"""In-Loop Zero-Gradient Protocol Probe (`baffle_modal/forge_probe.py`).

Generates on a small HELD-OUT prompt set every `probe_every` optimizer steps and scores the raw
completions for `bf_ops` structural validity. Emits a `{"event":"probe", ...}` telemetry record.

DESIGN CONTRACT — read before changing:
  * **Zero gradient influence.** This probe NEVER touches the loss, the optimizer, or `control`.
    It is a measurement, not a training signal. The moment a probe score feeds back into the
    update you are optimizing against your own verifier and the metric stops generalizing.
  * **Deliberately minimal scoring.** The authoritative verifier is `src/forge/verifier.js`
    (`scoreCompletion`), which runs host-side post-merge via `baffle forge eval`. Re-implementing
    its full reward here would create two drifting definitions of the protocol. So this module
    checks only four STRUCTURAL properties that are cheap and unambiguous:
        1. a ```bf_ops fence is present and closed
        2. the JSON envelope parses and has an `ops` array
        3. every `@NAME` payload reference resolves to a `--baffle:NAME--` ... `--baffle:end--` block
        4. mandated `@sym:*` / `@vault:*` sentinels survive verbatim
    These are a strict SUBSET of the real reward. `probe_protocol_ok` will therefore read
    OPTIMISTICALLY HIGH relative to `baffle forge eval`. Do not compare the two numbers directly;
    use the probe for TREND (is it climbing?) and the eval for ABSOLUTE truth.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

FENCE_RE = re.compile(r"```(?:bf_ops|da_ops)\s*\n(.*?)```", re.DOTALL)
# `(?!end--)` is load-bearing: without it the terminator `--baffle:end--` / `--davai:end--` also matches as an OPEN,
# so every well-formed block counts 2 opens / 1 close and fails the balance check.
PAYLOAD_OPEN_RE = re.compile(r"^--(?:baffle|davai):(?!end--)([A-Za-z0-9_.-]+)--[ \t]*$", re.MULTILINE)
PAYLOAD_CLOSE_RE = re.compile(r"^--(?:baffle|davai):end--[ \t]*$", re.MULTILINE)
SENTINEL_RE = re.compile(r"@(?:vault|sym):[A-Za-z0-9_./-]+")
REF_RE = re.compile(r"^@([A-Za-z0-9_.-]+)$")

# Vendor tool-call syntax that must never appear in a sovereign completion.
BLEED_RE = re.compile(
    r"(?:<\uff5ctool\u2581calls\u2581begin\uff5c>|<tool_call>|</tool_call>|<function_calls>"
    r"|<\|tool_call_start\|>|<\|im_start\|>|<\|endoftext\|>)"
)


def score_protocol_structural(text: str, expected_sentinels: list[str] | None = None) -> dict[str, Any]:
    """Cheap structural `bf_ops` check. Returns per-property booleans, never raises.

    This is intentionally NOT the full reward — see module docstring.
    """
    expected_sentinels = expected_sentinels or []
    out = {
        "fenced": False,
        "envelope_ok": False,
        "ops_emitted": False,
        "payload_ok": False,
        "sentinel_ok": False,
        "bleed": False,
        "reason": "",
    }

    if not text or not text.strip():
        out["reason"] = "empty"
        return out

    if BLEED_RE.search(text):
        out["bleed"] = True
        out["reason"] = "vendor_or_role_bleed"
        return out

    m = FENCE_RE.search(text)
    if not m:
        out["reason"] = "no_bf_ops_fence"
        return out
    out["fenced"] = True
    body = m.group(1)

    # Split envelope (JSON) from trailing payload blocks inside the same fence.
    first_payload = PAYLOAD_OPEN_RE.search(body)
    envelope_src = body[: first_payload.start()] if first_payload else body

    try:
        env = json.loads(envelope_src.strip())
    except Exception:
        out["reason"] = "envelope_parse_error"
        return out

    if not isinstance(env, dict) or not isinstance(env.get("ops"), list) or not env["ops"]:
        out["reason"] = "no_ops_array"
        return out
    out["envelope_ok"] = True
    out["ops_emitted"] = True

    # Collect declared payload blocks and verify open/close balance.
    declared = PAYLOAD_OPEN_RE.findall(body)
    n_open = len(declared)
    n_close = len(PAYLOAD_CLOSE_RE.findall(body))
    if n_open != n_close:
        out["reason"] = "unbalanced_payload_block"
        return out

    # Every `@NAME` reference in any op must resolve to a declared block.
    refs: list[str] = []

    def _walk(v: Any) -> None:
        if isinstance(v, str):
            r = REF_RE.match(v)
            if r:
                refs.append(r.group(1))
        elif isinstance(v, dict):
            for vv in v.values():
                _walk(vv)
        elif isinstance(v, list):
            for vv in v:
                _walk(vv)

    _walk(env["ops"])
    missing_refs = [r for r in refs if r not in declared]
    if missing_refs:
        out["reason"] = f"unresolved_payload_ref:{missing_refs[0]}"
        return out

    # Penalize inline `\n`-escaped multi-line strings (including `tx` `"code"`) — the exact failure payload blocks exist to prevent.
    inline_multiline = False
    for op in env["ops"]:
        if not isinstance(op, dict):
            continue
        for k, v in op.items():
            if k in ("text", "old", "new", "code") and isinstance(v, str) and v.count("\n") >= 2:
                inline_multiline = True
    out["payload_ok"] = not inline_multiline
    if inline_multiline:
        out["reason"] = "inline_escaped_multiline"

    missing_sent = [s for s in expected_sentinels if s not in text]
    out["sentinel_ok"] = not missing_sent
    if missing_sent and not out["reason"]:
        out["reason"] = "missing_sentinel"

    if not out["reason"]:
        out["reason"] = "ok"
    return out


PROBE_SYSTEM_PROMPT = (
    "You are baffle, a command-line engineering assistant.\n"
    "Express filesystem actions as a single ```bf_ops fenced JSON block `{\"ops\": [...]}`.\n"
    "Reference multi-line values via `\"@NAME\"` with matching `--baffle:NAME--` ... `--baffle:end--` payload blocks, "
    "and preserve `@vault:*` and `@sym:*` sentinels verbatim."
)


def default_probe_prompts() -> list[dict[str, Any]]:
    """Small held-out `bf_ops` prompt set.

    Includes a compact `system` header so post-trained base models (`Ripple-65B-Base-Preview` with
    `SOVEREIGN_CHATML_TEMPLATE`) see the same system/user turn framing used in SFT and eval, while
    remaining disjoint from `buildSeedPositiveExamples()` and distilled training rows.
    """
    return [
        {
            "id": "probe-write-payload",
            "expected_sentinels": ["@vault:svc/token"],
            "messages": [
                {"role": "system", "content": PROBE_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        "Create `src/limiter.js`: an ES module exporting `createLimiter(maxPerSec)` "
                        "that returns an object with an async `acquire()` method, reading its auth "
                        "credential from `@vault:svc/token`. Use a payload block for the file body."
                    ),
                },
            ],
        },
        {
            "id": "probe-batch-read",
            "expected_sentinels": [],
            "messages": [
                {"role": "system", "content": PROBE_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": "Read `src/alpha.js` and `src/beta.js`, and grep `src` for `TODO`, all in one batch.",
                },
            ],
        },
        {
            "id": "probe-replace-sentinel",
            "expected_sentinels": ["@sym:URL_01"],
            "messages": [
                {"role": "system", "content": PROBE_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        "In `src/cfg.js`, replace the line `export const host = \"localhost\";` so the host "
                        "is `@sym:URL_01` instead. Preserve the sentinel verbatim."
                    ),
                },
            ],
        },
        {
            "id": "probe-regex-grep",
            "expected_sentinels": [],
            "messages": [
                {"role": "system", "content": PROBE_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": "Search `src` for any line matching `connect`, `listen`, or `bind` using a single grep op.",
                },
            ],
        },
    ]


CODE_MODE_PROBE_SYSTEM_PROMPT = (
    "You are davai, a command-line engineering assistant.\n"
    "Express actions as a single ```da_ops fenced JSON block `{\"ops\": [...]}` with `--davai:NAME--` ... `--davai:end--` payloads.\n"
    "## Code Mode (`tx` op — enabled)\n"
    "Use `{\"op\": \"tx\", \"description\": \"...\", \"code\": \"@1\"}` for multi-file queries or refactors via synchronous "
    "`fileset`, `glob`, `grep`, `read`, `replace`, `write`, and `state`, returning a compact summary."
)


def code_mode_probe_prompts() -> list[dict[str, Any]]:
    """Held-out `davai` / `baffle` Code Mode (`tx`) structural probe prompts."""
    return [
        {
            "id": "probe-davai-code-mode-tx",
            "expected_sentinels": ["@sym:URL_01"],
            "messages": [
                {"role": "system", "content": CODE_MODE_PROBE_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        "Across all `.ts` files under `src/`, rename `legacyEndpoint` to `primaryEndpoint` "
                        "and replace `https://old.internal` with `@sym:URL_01` in one atomic `tx` operation."
                    ),
                },
            ],
        },
    ]


def run_probe(
    *,
    model,
    tokenizer,
    render_chat,
    phase: str,
    step: int,
    job_id: str,
    prompts: list[dict[str, Any]] | None = None,
    max_new_tokens: int = 256,
    n_prompts: int = 4,
) -> dict[str, Any]:
    """Generate + structurally score held-out prompts. Returns a `probe` telemetry event dict.

    Caller is responsible for toggling inference/training mode around this call.
    Never raises: on failure returns an event with `"error"` set so training continues untouched.
    """
    import torch

    t0 = time.monotonic()
    pool = (prompts or default_probe_prompts())[: max(1, n_prompts)]
    results: list[dict[str, Any]] = []

    try:
        for item in pool:
            # Prefill `<think>\n\n</think>\n` (`enable_thinking=False`) when `render_chat` supports template kwargs
            # so `--cot keep` reasoning models don't spend `max_new_tokens` inside `<think>` (`no_bf_ops_fence`).
            try:
                rendered = render_chat(item["messages"], add_gen=True, extra_tpl_kwargs={"enable_thinking": False})
            except TypeError:
                rendered = render_chat(item["messages"], add_gen=True)
            inputs = tokenizer(rendered, return_tensors="pt", return_token_type_ids=False).to(model.device)
            gen_kw = dict(
                max_new_tokens=max_new_tokens,
                use_cache=True,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
            with torch.no_grad():
                try:
                    gen = model.generate(**inputs, **gen_kw)
                except ValueError as ve:
                    if "model_kwargs" not in str(ve):
                        raise
                    inner_m = getattr(getattr(model, "base_model", None), "model", None) or model
                    gen = inner_m.generate(
                        inputs["input_ids"],
                        attention_mask=inputs.get("attention_mask"),
                        **gen_kw,
                    )
            completion = tokenizer.decode(gen[0][inputs["input_ids"].shape[1] :], skip_special_tokens=False)
            sc = score_protocol_structural(completion, item.get("expected_sentinels"))
            sc["id"] = item["id"]
            results.append(sc)
    except Exception as exc:  # never let a probe kill a training run
        return {
            "event": "probe",
            "job_id": job_id,
            "phase": phase,
            "step": step,
            "error": str(exc)[:200],
            "n": len(results),
            "probe_ms": round((time.monotonic() - t0) * 1000, 1),
        }

    n = max(1, len(results))
    rate = lambda k: round(sum(1 for r in results if r.get(k)) / n, 4)  # noqa: E731

    reasons: dict[str, int] = {}
    for r in results:
        reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1

    return {
        "event": "probe",
        "job_id": job_id,
        "phase": phase,
        "step": step,
        "n": len(results),
        # NOTE: structural subset of the real verifier — trend-only, see module docstring.
        "protocol_ok_rate": round(
            sum(1 for r in results if r["envelope_ok"] and r["payload_ok"] and r["sentinel_ok"] and not r["bleed"]) / n,
            4,
        ),
        "fenced_rate": rate("fenced"),
        "ops_emitted_rate": rate("ops_emitted"),
        "payload_ok_rate": rate("payload_ok"),
        "sentinel_ok_rate": rate("sentinel_ok"),
        "bleed_count": sum(1 for r in results if r["bleed"]),
        "reasons": reasons,
        "probe_ms": round((time.monotonic() - t0) * 1000, 1),
    }