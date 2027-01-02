"""Pure DPO row helpers: CoT projection, pair weights, and stratified ordering."""

from __future__ import annotations

from typing import Any

from baffle_modal.forge_sft_data import (
    _apply_cot_mode_to_messages,
    _sanitize_cot_text,
    _split_inline_cot,
)


def _apply_cot_mode_to_dpo_row(
    row: dict[str, Any],
    cot_mode: str = "strip",
    *,
    family_name: str = "",
) -> tuple[list[dict[str, Any]], str, str]:
    mode = str(cot_mode or "strip").strip().lower()
    is_muse = family_name == "muse_glimmer"
    prompt_msgs = _apply_cot_mode_to_messages(
        row.get("prompt") or [],
        "keep" if (is_muse and mode == "keep") else "strip",
        native_reasoning_field=is_muse,
        family_name=family_name,
    )
    raw_chosen = str(row.get("chosen") or "")
    raw_rejected = str(row.get("rejected") or "")
    failure_mode = str(row.get("failureMode") or "")
    clean_chosen, inline_cot = _split_inline_cot(raw_chosen)
    chosen_cot = _sanitize_cot_text(str(row.get("chosenReasoning") or "").strip() or inline_cot)
    if is_muse:
        clean_rej, rej_cot = _split_inline_cot(raw_rejected)
        rej_body = (clean_rej or raw_rejected).lstrip()
        chosen_body = clean_chosen or raw_chosen
        if mode == "keep" and chosen_cot:
            # Prompt with `add_generation_prompt=True, enable_thinking=True` ends at `<|start|>assistant`;
            # emit identical ` to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>` prefix
            # on both `chosen` and `rejected` so DPO log-ratios cancel across reasoning tokens!
            muse_cot_esc = chosen_cot.replace("<|", "< |")
            cot_prefix = f" to=self<|message|>{muse_cot_esc}<|eom|><|start|>assistant to=user<|message|>"
            chosen_out = f"{cot_prefix}{chosen_body}"
            if failure_mode != "leaked-cot-think-tag" and not rej_cot:
                rejected_out = f"{cot_prefix}{rej_body}"
            else:
                eff_rc = _sanitize_cot_text(rej_cot).replace("<|", "< |")
                rejected_out = (
                    f" to=self<|message|>{eff_rc}<|eom|><|start|>assistant to=user<|message|>{rej_body}"
                    if eff_rc and failure_mode != "leaked-cot-think-tag"
                    else f"{cot_prefix}{raw_rejected.lstrip()}"
                )
        else:
            # Prompt with `add_generation_prompt=True, enable_thinking=False` pre-opens
            # `<|start|>assistant to=self<|message|><|eom|><|start|>assistant to=user<|message|>`.
            chosen_out = chosen_body
            rejected_out = raw_rejected if failure_mode == "leaked-cot-think-tag" else (clean_rej or raw_rejected)
        return prompt_msgs, chosen_out, rejected_out
    if mode == "keep" and chosen_cot:
        cot_prefix = f"<think>\n{chosen_cot}\n</think>\n"
        chosen_out = f"{cot_prefix}{clean_chosen}" if clean_chosen else f"<think>\n{chosen_cot}\n</think>"
        # Share the identical `<think>...</think>` prefix onto CoT-less `rejected` variants (except
        # `leaked-cot-think-tag`, which explicitly tests malformed `</think>` leakage) so the DPO
        # log-ratio `log pi(y_w|x) - log pi(y_l|x)` cancels to exact 0 across reasoning tokens and
        # never trains the policy to game `<think>` presence or CoT length asymmetry!
        _, rej_cot = _split_inline_cot(raw_rejected)
        if (
            failure_mode != "leaked-cot-think-tag"
            and not rej_cot
            and "<think>" not in raw_rejected
            and "</think>" not in raw_rejected
        ):
            rejected_out = f"{cot_prefix}{raw_rejected.lstrip()}"
        else:
            rejected_out = raw_rejected
    else:
        chosen_out = clean_chosen or raw_chosen
        if mode != "keep" and failure_mode != "leaked-cot-think-tag":
            clean_rej, _ = _split_inline_cot(raw_rejected)
            rejected_out = clean_rej or raw_rejected
        else:
            rejected_out = raw_rejected
    return prompt_msgs, chosen_out, rejected_out


DPO_FAILURE_MODE_WEIGHTS: dict[str, float] = {
    "shared-cot-minimal-repair": 1.0,
    "real-session-inline-json": 1.0,
    "distill-inline-json": 1.0,
    "native-tool-bleed": 1.0,
    "distill-native-tool-bleed": 1.0,
    "unclosed-payload": 0.95,
    "distill-invalid_bf_ops_schema": 0.85,
    "hallucinated-field": 0.75,
    "inline-json-escaping": 0.75,
    "inline-json-mega-write": 0.70,
    "leaked-cot-think-tag": 0.70,
    "code-mode-missed-tx-opportunity": 0.95,
    "distill-code-mode-missed-tx-opportunity": 0.95,
    "distill-missed-tx-opportunity": 0.95,
    "code-mode-async-or-ambient-api": 0.95,
    "tx-when-code-mode-disabled": 0.95,
    "code-mode-inline-json-code": 0.92,
    "code-mode-read-string-not-array": 0.92,
    "grep-missing-regex-flag": 0.90,
    "code-mode-context-bloat-dump": 0.80,
    "missing-next-steps-runargs": 0.35,
    "distill-missing-next-steps-runargs": 0.35,
    "base-runon-user-turn": 0.65,
    "unnecessary-ops-on-chat": 0.30,
    "distill-ok": 0.30,
    "hesitant-prose-no-op": 0.25,
    "distill-hesitant-prose-no-op": 0.25,
}


def _compute_dpo_pair_weight(row: dict[str, Any], family_spec: Any = None) -> float:
    """Compute per-pair importance weight `w_i` in `[0.05, 2.0]` for Robust DPO.

    Down-weights noisy behavioral/style heuristics (`hesitant-prose-no-op=0.25`, `unnecessary-ops-on-chat=0.30`,
    `distill-ok=0.20..0.55`) and adjusts `base-runon-user-turn` by whether the target checkpoint is a pure
    base model (`0.85`) vs already EOS-aligned instruct checkpoint (`0.35`).
    """
    mode = str(row.get("failureMode") or "").strip()
    is_base_ckpt = bool(getattr(family_spec, "inject_sovereign_chatml", False)) if family_spec is not None else False

    if mode == "base-runon-user-turn" and family_spec is not None:
        return 0.85 if is_base_ckpt else 0.35

    explicit_w = row.get("weight")
    if isinstance(explicit_w, (int, float)) and not isinstance(explicit_w, bool) and explicit_w > 0:
        return round(min(2.0, max(0.05, float(explicit_w))), 4)

    w = DPO_FAILURE_MODE_WEIGHTS.get(mode)
    if w is None and mode.startswith("onpolicy:"):
        reason_tail = mode[len("onpolicy:") :].lower()
        if any(
            k in reason_tail
            for k in (
                "tx execution failed",
                "tx syntax/async error",
                "tx references unavailable",
                "used inline escaped",
                "unterminated",
                "emitted 2 ",
                "needed parser recovery",
            )
        ):
            w = 0.95
        elif "missed code mode opportunity" in reason_tail or "emitted forbidden op" in reason_tail:
            w = 0.85
        elif "hallucinated/forbidden token" in reason_tail:
            w = 0.75
        elif "hesitated / emitted prose only" in reason_tail:
            w = 0.25
        elif "missing required grounded token" in reason_tail:
            w = 0.20
    if w is None:
        w = 0.75 if mode.startswith("distill-") else 0.65
    if mode == "distill-ok":
        gap = row.get("scoreGap")
        if isinstance(gap, (int, float)) and gap > 0:
            w = min(0.55, max(0.20, float(gap) * 1.1))
    return round(min(2.0, max(0.05, float(w))), 4)


def _order_and_weight_dpo_rows(
    rows: list[dict[str, Any]],
    family_spec: Any = None,
) -> tuple[list[dict[str, Any]], list[float], dict[str, Any]]:
    """Stratify & interleave DPO pairs across `(failureMode, source)` buckets and attach calibrated weights `w_i`.

    Why two-level stratification (`failureMode` outer round-robin, `source` inner round-robin) is critical:
      In a 4,000-pair corpus where 900 `inline-json` pairs all carry `w=1.0`, sorting purely by `w` puts all
      900 `inline-json` pairs ahead of `w=0.95` `code-mode-*` and `w=0.70` `missing-next-steps-runargs` pairs,
      so a 15-30 step (`60-120` pair) DPO burst visits ZERO `code-mode` or `engineer` pairs!
      Stratifying across `failureMode` queues ordered by top weight guarantees EVERY mini-batch visits every
      structural, Code-Mode (`tx`), regex-grep, and Engineer Next-Steps failure mode in balanced proportion!
    """
    if not rows:
        return [], [], {"meanWeight": 0.0, "minWeight": 0.0, "maxWeight": 0.0, "tiers": {}}

    all_sources: set[str] = set()
    by_mode_source: dict[str, dict[str, list[tuple[float, int, dict[str, Any]]]]] = {}
    for idx, r in enumerate(rows):
        w = _compute_dpo_pair_weight(r, family_spec)
        mode_key = str(r.get("failureMode") or "unspecified").strip() or "unspecified"
        src = str(r.get("source") or f"row:{idx}")
        all_sources.add(src)
        by_mode_source.setdefault(mode_key, {}).setdefault(src, []).append((w, idx, r))

    # Build a source-interleaved queue inside each `failureMode`
    mode_queues: dict[str, list[tuple[float, int, dict[str, Any]]]] = {}
    for mode_key, src_map in by_mode_source.items():
        for items in src_map.values():
            items.sort(key=lambda t: (-t[0], t[1]))
        ordered_srcs = sorted(src_map.keys(), key=lambda s: (-src_map[s][0][0], src_map[s][0][1]))
        mq: list[tuple[float, int, dict[str, Any]]] = []
        r_i = 0
        while True:
            progressed = False
            for s in ordered_srcs:
                sq = src_map[s]
                if r_i < len(sq):
                    mq.append(sq[r_i])
                    progressed = True
            if not progressed:
                break
            r_i += 1
        if mq:
            mode_queues[mode_key] = mq

    # Order failure-mode queues by highest weight (tie-breaking on earliest discovery index)
    ordered_modes = sorted(
        mode_queues.keys(),
        key=lambda m: (-mode_queues[m][0][0], mode_queues[m][0][1]),
    )

    interleaved_rows: list[dict[str, Any]] = []
    interleaved_weights: list[float] = []
    tiers = {"high_structural": 0, "mid_schema": 0, "low_behavioral": 0}

    round_idx = 0
    while True:
        added_any = False
        for m in ordered_modes:
            q = mode_queues[m]
            if round_idx < len(q):
                w, _, r = q[round_idx]
                interleaved_rows.append(r)
                interleaved_weights.append(w)
                if w >= 0.9:
                    tiers["high_structural"] += 1
                elif w >= 0.5:
                    tiers["mid_schema"] += 1
                else:
                    tiers["low_behavioral"] += 1
                added_any = True
        if not added_any:
            break
        round_idx += 1

    summary = {
        "meanWeight": round(sum(interleaved_weights) / len(interleaved_weights), 4),
        "minWeight": round(min(interleaved_weights), 4),
        "maxWeight": round(max(interleaved_weights), 4),
        "uniqueSources": len(all_sources),
        "uniqueModes": len(ordered_modes),
        "tiers": tiers,
    }
    return interleaved_rows, interleaved_weights, summary
