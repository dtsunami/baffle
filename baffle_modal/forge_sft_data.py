"""Pure SFT row helpers: tag filters, CoT projection, turn selection, compaction, and row weights."""

from __future__ import annotations

import re
from typing import Any


def _parse_tag_csv(raw: str) -> list[str]:
    return [t.strip().lower() for t in (raw or "").split(",") if t.strip()]


def _row_matches_tag_filter(row: dict[str, Any], include_tags: list[str], exclude_tags: list[str]) -> bool:
    if not include_tags and not exclude_tags:
        return True
    row_tags = {str(t).strip().lower() for t in (row.get("tags") or []) if t}
    repo = str(row.get("repo") or row.get("source") or "").lower()
    if repo and "/" in repo:
        row_tags.add(f"src:{repo.rsplit('/', 1)[-1]}")
    if row.get("harness"):
        row_tags.add(f"harness:{str(row['harness']).lower()}")
    if row.get("dialect"):
        row_tags.add(f"dialect:{str(row['dialect']).lower()}")

    def _hit(tok: str) -> bool:
        if tok in row_tags:
            return True
        # Allow prefix/substring shorthand like `toucan` matching `src:toucan-1.5m` or `domain:crm`
        return any(rt == tok or rt.endswith(f":{tok}") or tok in rt for rt in row_tags)

    if exclude_tags and any(_hit(ex) for ex in exclude_tags):
        return False
    if include_tags and not any(_hit(inc) for inc in include_tags):
        return False
    return True


def _filter_rows_by_tags(rows: list[dict[str, Any]], include_csv: str, exclude_csv: str) -> tuple[list[dict[str, Any]], int]:
    inc = _parse_tag_csv(include_csv)
    exc = _parse_tag_csv(exclude_csv)
    if not inc and not exc:
        return rows, 0
    kept = [r for r in rows if _row_matches_tag_filter(r, inc, exc)]
    return kept, len(rows) - len(kept)


_INLINE_COT_SPAN_RE = re.compile(r"(?:<think>([\s\S]*?)</think>|<ctrl1>([\s\S]*?)<ctrl2>)\s*", re.IGNORECASE)
_COT_CODE_SPAN_MASK_RE = re.compile(r"`{3,}[\s\S]*?`{3,}|`[^`\n]+`")
_ABORTED_DRAFT_IN_COT_RE = re.compile(
    r"<(?:da_ops|bf_ops|dr_ops|bl_ops|tool_call|function_calls)\b|<｜DSML｜|```(?:da_ops|bf_ops|dr_ops|bl_ops)\b|--(?:davai|baffle|davag|blenderbot):|\"ops\"\s*:\s*\[",
    re.IGNORECASE,
)
_UNQUOTED_COT_CLOSE_RE = re.compile(r"</think>|<ctrl2>", re.IGNORECASE)
_UNQUOTED_COT_ANY_TAG_RE = re.compile(r"</?think>|<ctrl[12]>", re.IGNORECASE)
_UNQUOTED_COT_BLEED_RE = re.compile(
    r"<(?:da_ops|bf_ops|dr_ops|bl_ops|tool_call|function_calls)\b|<｜DSML｜",
    re.IGNORECASE,
)


def _sanitize_cot_text(raw_cot: str) -> str:
    """Scrub unquoted nested `</think>` + aborted `<da_ops`/`<bf_ops` drafts inside `reasoning_content`."""
    s = str(raw_cot or "").strip()
    if not s:
        return ""
    spans: list[str] = []

    def _mask(m: re.Match[str]) -> str:
        tok = f"\x00CSPAN_{len(spans)}\x00"
        spans.append(m.group(0))
        return tok

    def _unmask(val: str) -> str:
        cur = val
        while "\x00CSPAN_" in cur:
            cur = re.sub(r"\x00CSPAN_(\d+)\x00", lambda mm: spans[int(mm.group(1))], cur)
        return cur

    masked = _COT_CODE_SPAN_MASK_RE.sub(_mask, s)
    masked = re.sub(r"^(?:<think>|<ctrl1>)\s*", "", masked, flags=re.IGNORECASE)
    m_close = _UNQUOTED_COT_CLOSE_RE.search(masked)
    if m_close:
        pre = masked[: m_close.start()].strip()
        post = masked[m_close.end() :].strip()
        if _ABORTED_DRAFT_IN_COT_RE.search(_unmask(post)):
            masked = pre
        else:
            clean_post = _UNQUOTED_COT_ANY_TAG_RE.sub("", post).strip()
            masked = f"{pre}\n{clean_post}".strip() if (pre and clean_post) else (pre or clean_post)
    masked = _UNQUOTED_COT_ANY_TAG_RE.sub("", masked)
    m_bleed = _UNQUOTED_COT_BLEED_RE.search(masked)
    if m_bleed:
        masked = masked[: m_bleed.start()].strip()
    return _unmask(masked).strip()


def _split_inline_cot(text: str) -> tuple[str, str]:
    extracted: list[str] = []

    def _sub(m: re.Match[str]) -> str:
        body = (m.group(1) or m.group(2) or "").strip()
        if body:
            extracted.append(body)
        return ""

    cleaned = _INLINE_COT_SPAN_RE.sub(_sub, str(text or "")).strip()
    return cleaned, "\n".join(extracted).strip()


def _is_tool_observation_user_turn(content: str) -> bool:
    """Return True when a `role == 'user'` turn is a harness `bf_results` / `da_results` observation
    rather than a new human prompt (so intra-episode `reasoning_content` is retained across tool steps!).
    """
    s = str(content or "").lstrip()
    return (
        ("```bf_results" in s)
        or ("```da_results" in s)
        or ("```fb_results" in s)
        or s.startswith("Results of your da_ops batch")
        or s.startswith("Results of your bf_ops batch")
    )


def _apply_cot_mode_to_messages(
    messages: list[dict[str, Any]],
    cot_mode: str = "strip",
    *,
    pad_missing_cot: bool = False,
    force_empty_think: bool = False,
    native_reasoning_field: bool = False,
    family_name: str = "",
) -> list[dict[str, Any]]:
    """Project stored `reasoning_content` / inline `<think>` according to train-time `cot_mode` (`strip` | `keep`).

    - `strip` (default): strips any `<think>...</think>` / `<ctrl1>...<ctrl2>` from assistant `content` and
      drops `reasoning_content` so training supervises 100% direct answers/ops with zero CoT token overhead.
    - `keep`: strips historical CoT on earlier turns (`clear_thinking` KV hygiene) and wraps the final
      assistant turn's `reasoning_content` (or inline `<think>`) as `<think>\\n...\\n</think>\\n<body>`.
      When `pad_missing_cot=True` (used on `<think>`-aligned RL models like `Ripple-65B-Preview` for harvested
      `davai` sessions lacking raw provider CoT) or `force_empty_think=True` (explicit `enable_thinking: false`
      zero-CoT conditioning rows, matching runtime `add_generation_prompt` `<think>\\n\\n</think>\\n` prefill),
      wraps the final turn with `<think>\\n\\n</think>\\n` so the trainer masks those prefix tokens (`-100`)
      and supervises ONLY the post-`</think>` body!
    - `native_reasoning_field=True` (`deepseek_frontier` / `DeepSeek-V4.1-Flash-1214`, `ds1214_agent.md` §4.2):
      `1214`'s Jinja template natively wraps `m.reasoning_content` in `<think>...</think>` before emitting
      `m.content`. Stuffing `<think>...</think>` into `content` would render `<｜Assistant｜><think></think><think>...`!
      Instead, keeps `content = clean_body` and populates `reasoning_content` on active-episode turns
      (`i > last_human_user_idx`, ignoring `bf_results` / `da_results` tool observations) while pruning prior
      human episodes automatically!
    """
    mode = str(cot_mode or "strip").strip().lower()
    last_asst_idx = -1
    last_human_user_idx = -1
    for i, m in enumerate(messages or []):
        if not isinstance(m, dict):
            continue
        r_i = m.get("role")
        if r_i == "assistant":
            last_asst_idx = i
        elif r_i == "user" and not _is_tool_observation_user_turn(str(m.get("content") or "")):
            last_human_user_idx = i

    out: list[dict[str, str]] = []
    for i, m in enumerate(messages or []):
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "")
        raw_content = str(m.get("content") or "")
        if role != "assistant":
            out.append({"role": role, "content": raw_content})
            continue

        clean_body, inline_cot = _split_inline_cot(raw_content)
        stored_cot = str(m.get("reasoning_content") or m.get("reasoning") or "").strip()
        cot_text = _sanitize_cot_text(stored_cot or inline_cot)
        body_out = clean_body or raw_content.strip()

        if native_reasoning_field:
            msg_out: dict[str, Any] = {"role": "assistant", "content": body_out}
            if i == last_asst_idx and force_empty_think:
                msg_out["reasoning_content"] = ""
                if family_name == "muse_glimmer":
                    msg_out["empty_self_channel"] = True
            elif mode == "keep" and i > last_human_user_idx:
                if cot_text:
                    msg_out["reasoning_content"] = cot_text
                elif i == last_asst_idx and pad_missing_cot:
                    msg_out["reasoning_content"] = ""
                    if family_name == "muse_glimmer":
                        msg_out["empty_self_channel"] = True
            out.append(msg_out)
            continue

        if i == last_asst_idx and force_empty_think and body_out:
            final_content = f"<think>\n\n</think>\n{body_out}"
        elif mode == "keep" and i == last_asst_idx:
            if cot_text:
                final_content = f"<think>\n{cot_text}\n</think>\n{clean_body}" if clean_body else f"<think>\n{cot_text}\n</think>"
            elif pad_missing_cot and body_out:
                final_content = f"<think>\n\n</think>\n{body_out}"
            else:
                final_content = body_out
        else:
            final_content = body_out
        out.append({"role": "assistant", "content": final_content})
    return out


def _row_requires_final_turn_only_loss_mask(
    row: dict[str, Any],
    cot_mode: str = "strip",
    *,
    native_reasoning_field: bool = False,
) -> tuple[bool, int]:
    """Return `(needs_final_only, num_assistant_turns)` for SFT response-only masking.

    Masks historical assistant turns (`0 .. k-1`) to `-100` whenever:
      1. `cot_mode == "keep"` on a multi-turn trajectory whose earlier assistant turns had `<think>` /
         `reasoning_content` stripped (either `native_reasoning_field=False`, prior completed human episodes
         exist before `last_human_user_idx`, or any intermediate assistant turn lacks banked CoT),
      2. any historical turn contains an `[…omitted for context…]` compaction stub, OR
      3. the row is a Turn-2 CoW sandbox recovery trajectory (`tx-sandbox-recovery` tag or `:live_turn2` source),
         whose Turn-1 assistant message is an intentionally broken sandbox error even under `cot_mode == "strip"`!

    When `native_reasoning_field=True` (`muse_glimmer` `to=self`, `deepseek_frontier` `<think>`) and every
    assistant turn in the active tool-observation episode (`i > last_human_user_idx`) carries non-empty
    `reasoning_content`, `_apply_cot_mode_to_messages` retains CoT on ALL turns — keeping `needs_final_only=False`
    supervises the complete multi-step `shell` + `bf_ops` + `tx` verification loop without CoT-dropout bias!
    """
    raw_msgs = [m for m in (row.get("messages") or []) if isinstance(m, dict)]
    asst_msgs = [m for m in raw_msgs if m.get("role") == "assistant"]
    if len(asst_msgs) <= 1:
        return False, len(asst_msgs)
    has_stub = any("omitted for context" in str(m.get("content") or "") for m in asst_msgs[:-1])
    tags = row.get("tags") or []
    src = str(row.get("source") or "")
    is_sandbox_recovery = (
        (isinstance(tags, list) and "tx-sandbox-recovery" in tags)
        or src.endswith(":live_turn2")
        or "ro-turn2-recovery-" in src
    )
    if has_stub or is_sandbox_recovery:
        return True, len(asst_msgs)
    is_keep = str(cot_mode or "strip").lower() == "keep"
    if not is_keep:
        return False, len(asst_msgs)
    if native_reasoning_field:
        last_human_user_idx = -1
        for i, m in enumerate(raw_msgs):
            if m.get("role") == "user" and not _is_tool_observation_user_turn(str(m.get("content") or "")):
                last_human_user_idx = i
        all_active_have_cot = True
        for i, m in enumerate(raw_msgs):
            if m.get("role") != "assistant":
                continue
            if i <= last_human_user_idx:
                all_active_have_cot = False
                break
            _, inline_cot = _split_inline_cot(str(m.get("content") or ""))
            stored_cot = str(m.get("reasoning_content") or m.get("reasoning") or "").strip()
            if not _sanitize_cot_text(stored_cot or inline_cot):
                all_active_have_cot = False
                break
        if all_active_have_cot:
            return False, len(asst_msgs)
    return True, len(asst_msgs)


_ZERO_MUTATION_REJECT_MARKERS: tuple[str, ...] = (
    "BATCH REJECTED",
    "[PROTOCOL_ERROR]",
    "[STALL_NUDGE]",
    "[EMPTY_THINKING_TURN]",
)
_OBS_OP_HEADER_RE = re.compile(r"^\[\d+\]\s+([A-Za-z0-9_.-]+)\b(.*)$")
_ZERO_MUTATION_FAILED_OPS = frozenset({"read", "list", "grep", "glob", "replace", "tx"})


def _is_failed_fb_results_obs(obs: str) -> bool:
    """Return True when an `fb_results` JSON observation reports tool/calculator errors (`"error"` or `"errors"`),
    so SFT masks the malformed `fb_ops` assistant turn to `-100` while retaining recovery context.
    """
    if "```fb_results" not in obs:
        return False
    return ('"errors":' in obs) or ('"error":' in obs)


def _is_all_failed_zero_mutation_obs(obs: str) -> bool:
    """Return True when a `bf_results` / `da_results` / `fb_results` observation failed (zero-mutation `FAILED`
    or `fb_results` `"error"` / `"errors"`), so SFT masks the failed assistant turn to `-100`.
    """
    if _is_failed_fb_results_obs(obs):
        return True
    if "```bf_results" not in obs and "```da_results" not in obs:
        return False
    op_headers = 0
    for raw_ln in obs.split("\n"):
        m = _OBS_OP_HEADER_RE.match(raw_ln.strip())
        if not m:
            continue
        op_headers += 1
        op_name = m.group(1).lower()
        rest = m.group(2).strip()
        if op_name not in _ZERO_MUTATION_FAILED_OPS or not rest.startswith("FAILED"):
            return False
    return op_headers > 0


def _find_rejected_assistant_turn_indices(row: dict[str, Any]) -> set[int]:
    """Identify 0-based assistant turn indices (`0 .. K-2`, never the final winning turn `K-1`) whose
    immediately following user observation indicates a rejected/aborted protocol or zero-mutation failed batch
    (`BATCH REJECTED`, `[PROTOCOL_ERROR]`, `[STALL_NUDGE]`, `[EMPTY_THINKING_TURN]`, or 100%-failed
    zero-mutation `read`/`list`/`grep`/`glob`/`replace`/`tx` path guesses).

    Masking these spans to `labels = -100` under full-episode multi-turn SFT (`native_reasoning_field=True`)
    keeps the recovery observation in KV context while ensuring zero positive gradient reinforces
    hallucinated paths or failed `replace`/`tx` attempts.
    """
    raw_msgs = [m for m in (row.get("messages") or []) if isinstance(m, dict)]
    total_asst = sum(1 for m in raw_msgs if m.get("role") == "assistant")
    if total_asst <= 1:
        return set()
    bad_indices: set[int] = set()
    asst_ord = 0
    for i, m in enumerate(raw_msgs):
        if m.get("role") != "assistant":
            continue
        if asst_ord < total_asst - 1 and i + 1 < len(raw_msgs):
            nxt = raw_msgs[i + 1]
            if isinstance(nxt, dict) and nxt.get("role") == "user":
                obs = str(nxt.get("content") or "")
                if any(marker in obs for marker in _ZERO_MUTATION_REJECT_MARKERS) or _is_all_failed_zero_mutation_obs(obs):
                    bad_indices.add(asst_ord)
        asst_ord += 1
    return bad_indices


def _compact_sft_messages_to_fit_context(
    messages: list[dict[str, Any]],
    max_seq_length: int = 32768,
) -> tuple[list[dict[str, Any]], bool, bool]:
    """Compact middle `bf_results` / `da_results` observations when a multi-turn trajectory would exceed
    `max_seq_length` and suffer right-truncation (cutting off the final winning patch & prose stop turn!).

    Returns `(compacted_messages, did_compact, fits_budget)`.
    Preserves `system`, the initial user goal, all assistant actions, and the final 2 exchanges verbatim.
    """
    max_chars = max(16000, int(max_seq_length * 2.85))
    hard_cap_chars = max(20000, int(max_seq_length * 3.35))

    def _msg_chars(m: dict[str, Any]) -> int:
        return len(str(m.get("content") or "")) + len(str(m.get("reasoning_content") or m.get("reasoning") or ""))

    def _tot_chars(arr: list[dict[str, Any]]) -> int:
        return sum(_msg_chars(x) for x in arr if isinstance(x, dict))

    cur = [dict(m) for m in (messages or []) if isinstance(m, dict)]
    if _tot_chars(cur) <= max_chars or len(cur) <= 6:
        return cur, False, (_tot_chars(cur) <= hard_cap_chars)

    target_chars = int(max_chars * 0.80)
    protected_from = max(2, len(cur) - 4)  # protect system + user goal + final 2 exchanges
    did_compact = False

    for i in range(2, protected_from):
        if _tot_chars(cur) <= target_chars:
            break
        m = cur[i]
        txt = str(m.get("content") or "")
        if m.get("role") == "user" and ("```bf_results" in txt[:256] or "```da_results" in txt[:256] or "```fb_results" in txt[:256]) and len(txt) > 900:
            hdrs = [
                "  " + ln[:140]
                for ln in txt.split("\n")
                if re.match(r"^\[\d+\]\s+\w+", ln.strip())
            ][:8]
            kb = max(1, round(len(txt) / 1024))
            m["content"] = (
                f"[earlier bf_results compacted to free context (~{kb} KB); re-read specific line ranges if needed]\n"
                + ("\n".join(hdrs) if hdrs else "  (op results omitted)")
            )
            did_compact = True

    for i in range(2, len(cur) - 1):
        if _tot_chars(cur) <= max_chars:
            break
        m = cur[i]
        txt = str(m.get("content") or "")
        if m.get("role") == "user" and len(txt) > 12000:
            m["content"] = f"{txt[:6000]}\n…[earlier observation output compacted]…\n{txt[-3000:]}"
            did_compact = True

    return cur, did_compact, (_tot_chars(cur) <= hard_cap_chars)


def _compute_sft_row_marginal_weight(
    row: dict[str, Any],
    *,
    needs_final_only: bool = False,
    rejected_turn_count: int = 0,
) -> float:
    """Compute per-row SFT importance & turn-mass normalization weight in `[0.15, 2.0]`.

    1. Honors explicit `row["sft_weight"]` when supplied by mix builders (`marginal-win=1.25`, `breadth-reserve=0.60`).
    2. Normalizes multi-turn supervised token mass by `1 / sqrt(K_supervised)` when all intermediate turns
       are supervised (`needs_final_only=False`), preventing 15-turn exploratory trajectories from exerting
       15x-20x the gradient pull of concise 1-turn RFT protocol/convergence examples.
    3. Boosts high-signal marginal / targeted-weakness rows (`marginal-win`, `anti-repetition`,
       `tx-sandbox-recovery`, `grounded-spec`, `weakness:*`) while down-weighting `breadth-reserve` / easy replay.
    """
    raw_msgs = [m for m in (row.get("messages") or []) if isinstance(m, dict)]
    total_asst = max(1, sum(1 for m in raw_msgs if m.get("role") == "assistant"))
    sup_turns = 1 if needs_final_only else max(1, total_asst - max(0, int(rejected_turn_count)))

    explicit_w = row.get("sft_weight")
    if isinstance(explicit_w, (int, float)) and not isinstance(explicit_w, bool) and explicit_w > 0:
        base_w = float(explicit_w)
    else:
        base_w = 1.0
        tags = {str(t) for t in (row.get("tags") or []) if t}
        if "marginal-win" in tags or any(t.startswith("weakness:") for t in tags):
            base_w *= 1.25
        elif tags.intersection({"anti-repetition", "tx-sandbox-recovery", "grounded-spec", "multihunk-edits-payload"}):
            base_w *= 1.15
        elif "breadth-reserve" in tags or "easy-replay" in tags:
            base_w *= 0.55

    turn_norm = 1.0 / (float(sup_turns) ** 0.5) if sup_turns > 1 else 1.0
    return round(min(2.0, max(0.15, base_w * turn_norm)), 4)
