"""SFT row rendering, response-label masking, and preflight for `forge_trainer.py`.

Imports neither `modal` nor `torch`, so everything here is testable on CPU. Any failure to mask or weight
rows raises: training on partially masked data is worse than not training.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable

from baffle_modal.forge_losses import _install_weighted_marginal_sft_loss
from baffle_modal.forge_sft_data import (
    _apply_cot_mode_to_messages,
    _compact_sft_messages_to_fit_context,
    _compute_sft_row_marginal_weight,
    _find_rejected_assistant_turn_indices,
    _row_requires_final_turn_only_loss_mask,
)
from baffle_modal.model_specs import (
    apply_harness_mode_to_messages,
    detect_response_delimiters,
    normalize_harness_template_kwargs,
)

# Carried through response masking so row plans stay aligned even when Unsloth filters rows out.
ROW_INDEX_COLUMN = "baffle_row_idx"
_STATUS_COLUMN = "baffle_mask_status"
_SUPERVISED_COLUMN = "baffle_supervised_tokens"
PREFLIGHT_MAX_ROWS = 256
MAX_BAD_ROW_FRACTION = 0.10


class SftMaskError(RuntimeError):
    """SFT labels or row weights could not be applied as planned."""


@dataclass(frozen=True)
class PreparedSft:
    rows: list[dict[str, Any]]
    texts: list[dict[str, str]]
    padded_flags: list[bool]
    compacted: int
    dropped_overlong: int


@dataclass(frozen=True)
class RowPlan:
    final_only: bool
    assistant_turns: int
    rejected: frozenset[int]
    padded: bool
    weight: float


@dataclass(frozen=True)
class MaskTokens:
    boundary: frozenset[int]
    prefilled_think: frozenset[int]
    empty_think_len: int


def resolve_template_mode(family_spec: Any) -> tuple[bool, bool]:
    """Return `(uses_sovereign_jinja, uses_native_reasoning_field)`."""
    sovereign = bool(
        family_spec.inject_sovereign_chatml or getattr(family_spec, "use_sovereign_template_on_lora", False)
    )
    native = (
        bool(getattr(family_spec, "uses_native_reasoning_field", False) or family_spec.family == "deepseek_frontier")
        and not sovereign
    )
    return sovereign, native


def render_training_chat(
    tokenizer: Any,
    family_spec: Any,
    messages: list[dict[str, Any]],
    *,
    reasoning_effort: str,
    add_gen: bool = False,
    extra_tpl_kwargs: dict[str, Any] | None = None,
) -> str:
    sovereign, native = resolve_template_mode(family_spec)
    norm_extra = normalize_harness_template_kwargs(extra_tpl_kwargs)
    eff_msgs = messages if (sovereign or native) else apply_harness_mode_to_messages(messages, norm_extra)
    tpl_kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": add_gen}
    if family_spec.supports_reasoning_effort_kwarg:
        row_effort = extra_tpl_kwargs.get("reasoning_effort") if isinstance(extra_tpl_kwargs, dict) else None
        tpl_kwargs["reasoning_effort"] = row_effort if row_effort is not None else reasoning_effort
    if sovereign or native:
        tpl_kwargs.update(norm_extra)
    elif family_spec.supports_enable_thinking_kwarg and "enable_thinking" in norm_extra:
        tpl_kwargs["enable_thinking"] = norm_extra["enable_thinking"]
    return tokenizer.apply_chat_template(eff_msgs, **tpl_kwargs)


def duplicate_bos_prefix(tokenizer: Any) -> str:
    """Return the BOS string when tokenizing template output would prepend a second BOS, else `""`."""
    bos = getattr(tokenizer, "bos_token", None)
    if not isinstance(bos, str) or not bos:
        return ""
    ids = tokenizer.encode(bos + "x", add_special_tokens=True)
    return bos if len(ids) >= 2 and ids[0] == ids[1] else ""


def prepare_sft_rows(
    sft_rows: list[dict[str, Any]],
    *,
    tokenizer: Any,
    family_spec: Any,
    cot_mode: str,
    max_seq_length: int,
    reasoning_effort: str,
    strip_leading_bos: str = "",
) -> PreparedSft:
    """Compact, project CoT, and render rows. `rows`, `texts`, and `padded_flags` stay index-aligned."""
    sovereign, native = resolve_template_mode(family_spec)
    supports_think_kw = bool(family_spec.supports_enable_thinking_kwarg or sovereign)
    pad_cotless = str(cot_mode or "strip").lower() == "keep" and supports_think_kw

    rows: list[dict[str, Any]] = []
    texts: list[dict[str, str]] = []
    padded_flags: list[bool] = []
    compacted = 0
    dropped = 0
    for r in sft_rows:
        comp_msgs, did_comp, fits_ctx = _compact_sft_messages_to_fit_context(
            r.get("messages") or [],
            max_seq_length=max_seq_length,
        )
        if not fits_ctx and len(sft_rows) > 8:
            # Right-truncation would cut off the winning patch and the stop turn.
            dropped += 1
            continue
        if did_comp:
            compacted += 1
            r = {**r, "messages": comp_msgs}

        row_kw = r.get("chat_template_kwargs") or {}
        force_empty = bool(supports_think_kw and row_kw.get("enable_thinking") is False)
        allow_pad = pad_cotless and not force_empty
        proj = _apply_cot_mode_to_messages(
            r["messages"],
            cot_mode,
            pad_missing_cot=allow_pad,
            force_empty_think=force_empty,
            native_reasoning_field=native,
            family_name=family_spec.family,
        )
        last_asst = next((m for m in reversed(proj) if m.get("role") == "assistant"), None)
        padded = bool(
            (allow_pad or force_empty)
            and last_asst is not None
            and (
                str(last_asst.get("content") or "").startswith("<think>\n\n</think>\n")
                or last_asst.get("empty_self_channel")
            )
        )
        text = render_training_chat(
            tokenizer,
            family_spec,
            proj,
            reasoning_effort=reasoning_effort,
            extra_tpl_kwargs=r.get("chat_template_kwargs"),
        )
        if strip_leading_bos and text.startswith(strip_leading_bos):
            text = text[len(strip_leading_bos) :]
        rows.append(r)
        texts.append({"text": text})
        padded_flags.append(padded)

    if sft_rows and not rows:
        raise SftMaskError(f"All {len(sft_rows)} SFT rows exceed max_seq_length={max_seq_length}")
    return PreparedSft(rows, texts, padded_flags, compacted, dropped)


def _compute_response_only_labels(
    input_ids: list[int],
    inst_ids: list[int],
    resp_ids: list[int],
) -> list[int]:
    """Pure-Python response-only label builder (`-100` on prompts and role delimiters, `input_ids[i]` on
    assistant completions). Also used by preflight, where no trainer exists yet.
    """
    n = len(input_ids)
    r_len = len(resp_ids)
    u_len = len(inst_ids)
    if n == 0 or r_len == 0 or u_len == 0:
        return list(input_ids)
    labels = [-100] * n
    supervising = False
    supervised_count = 0
    i = 0
    while i < n:
        if i + r_len <= n and input_ids[i : i + r_len] == resp_ids:
            supervising = True
            i += r_len
            continue
        if i + u_len <= n and input_ids[i : i + u_len] == inst_ids:
            supervising = False
            i += u_len
            continue
        if supervising:
            labels[i] = input_ids[i]
            supervised_count += 1
        i += 1
    if supervised_count == 0 and n > 0:
        labels[-1] = input_ids[-1]
    return labels


def _apply_native_response_only_loss_mask(
    tr: Any,
    tokenizer: Any,
    instruction_part: str,
    response_part: str,
) -> Any:
    """Attach response-only labels and a padding collator to `SFTTrainer` without importing `unsloth`."""
    from transformers import DataCollatorForSeq2Seq

    inst_ids = tokenizer.encode(instruction_part, add_special_tokens=False)
    resp_ids = tokenizer.encode(response_part, add_special_tokens=False)

    def _map_labels(example: dict[str, Any]) -> dict[str, Any]:
        example["labels"] = _compute_response_only_labels(list(example["input_ids"]), inst_ids, resp_ids)
        return example

    if getattr(tokenizer, "pad_token", None) is None and getattr(tokenizer, "eos_token", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token
    keep = ("input_ids", "attention_mask", "labels", ROW_INDEX_COLUMN)
    drop_cols = [c for c in tr.train_dataset.column_names if c not in keep]
    tr.train_dataset = tr.train_dataset.map(_map_labels, remove_columns=drop_cols)
    tr.data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True, label_pad_token_id=-100)
    return tr


def resolve_sft_delimiters(sample_text: str, family_spec: Any) -> tuple[str, str]:
    delims = detect_response_delimiters(sample_text, family_spec) if sample_text else None
    if not delims:
        raise SftMaskError(
            f"Chat template delimiters for family '{family_spec.family}' not found in the rendered sample; "
            "training would supervise user and system tokens"
        )
    # A stricter turn-start delimiter keeps mid-turn channel switches inside one supervised span.
    turn_start = getattr(family_spec, "sft_turn_start_response_part", None)
    if isinstance(turn_start, str) and turn_start and turn_start in sample_text:
        return delims[0], turn_start
    return delims[0], delims[1]


def resolve_mask_tokens(tokenizer: Any, family_spec: Any, *, any_padded: bool) -> MaskTokens:
    unk_id = getattr(tokenizer, "unk_token_id", None)

    def _ids(names: tuple[str, ...]) -> frozenset[int]:
        found = (tokenizer.convert_tokens_to_ids(name) for name in names)
        return frozenset(t for t in found if isinstance(t, int) and t >= 0 and t != unk_id)

    boundary = _ids(
        (
            "<|im_end|>",
            "<|im_start|>",
            "<|endoftext|>",
            "<｜end▁of▁sentence｜>",
            "<｜User｜>",
            "<｜Assistant｜>",
            "<｜System｜>",
            *(getattr(family_spec, "atomic_boundary_tokens", ()) or ()),
        )
    )
    # DeepSeek's generation prompt already contains this tag, so it must not receive gradient.
    _, native = resolve_template_mode(family_spec)
    prefilled = (
        _ids(("<think>", "</think>")) if family_spec.family == "deepseek_frontier" and native else frozenset()
    )
    empty_len = 0
    if any_padded:
        prefix = (
            " to=self<|message|><|eom|><|start|>assistant to=user<|message|>"
            if family_spec.family == "muse_glimmer"
            else "<think>\n\n</think>\n"
        )
        empty_len = len(tokenizer.encode(prefix, add_special_tokens=False))
        if not 1 <= empty_len <= 24:
            raise SftMaskError(f"Empty-reasoning prefix encoded to {empty_len} tokens (expected 1-24)")
    return MaskTokens(boundary, prefilled, empty_len)


def build_row_plans(prepared: PreparedSft, *, family_spec: Any, cot_mode: str) -> list[RowPlan]:
    _, native = resolve_template_mode(family_spec)
    plans: list[RowPlan] = []
    for row, padded in zip(prepared.rows, prepared.padded_flags):
        final_only, turns = _row_requires_final_turn_only_loss_mask(row, cot_mode, native_reasoning_field=native)
        rejected = _find_rejected_assistant_turn_indices(row)
        weight = _compute_sft_row_marginal_weight(
            row,
            needs_final_only=final_only,
            rejected_turn_count=len(rejected),
        )
        plans.append(RowPlan(final_only, turns, frozenset(rejected), padded, weight))
    return plans


def _label_spans(labels: list[int]) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    start: int | None = None
    for pos, val in enumerate(labels):
        if val != -100 and start is None:
            start = pos
        elif val == -100 and start is not None:
            spans.append((start, pos))
            start = None
    if start is not None:
        spans.append((start, len(labels)))
    return spans


def mask_sft_labels(
    labels: list[int],
    plan: RowPlan,
    tokens: MaskTokens,
    *,
    truncated: bool = False,
) -> tuple[list[int], str]:
    """Apply one row's plan to response-only labels.

    Returns `(labels, status)`; only `status == "ok"` rows are safe to train on. The other statuses are
    `truncated`, `span_mismatch` (turn indices do not map onto label spans), and `unsupervised`.
    """
    out = list(labels)
    if truncated:
        return out, "truncated"
    spans = _label_spans(out)
    if not spans:
        return out, "unsupervised"
    if plan.rejected and not plan.final_only and len(spans) != plan.assistant_turns:
        return out, "span_mismatch"

    for start, end in spans:
        if end - start >= 2 and out[start] in tokens.prefilled_think:
            out[start] = -100
        # Keep the last two tokens so the real turn-closing token (and a trailing newline) stays supervised.
        for pos in range(start, max(start, end - 2)):
            if out[pos] in tokens.boundary:
                out[pos] = -100

    if plan.final_only:
        last_start = spans[-1][0]
        out[:last_start] = [-100] * last_start
    else:
        for idx in plan.rejected:
            if idx < len(spans) - 1:
                start, end = spans[idx]
                out[start:end] = [-100] * (end - start)

    if plan.padded and tokens.empty_think_len > 0:
        start, end = spans[-1]
        if end - start >= tokens.empty_think_len + 2:
            out[start : start + tokens.empty_think_len] = [-100] * tokens.empty_think_len

    return out, "ok" if any(v != -100 for v in out) else "unsupervised"


def _find_problem(counts: Counter[str], total: int) -> str:
    if counts["ok"] == 0:
        return f"No trainable SFT rows after masking: {dict(counts)}"
    bad = counts["span_mismatch"] + counts["unsupervised"]
    if bad > total * MAX_BAD_ROW_FRACTION:
        return f"{bad}/{total} SFT rows could not be masked correctly: {dict(counts)}"
    return ""


def install_sft_masks_and_weights(
    tr: Any,
    *,
    prepared: PreparedSft,
    tokenizer: Any,
    family_spec: Any,
    cot_mode: str,
    max_seq_length: int,
    response_masker: Callable[..., Any],
) -> tuple[Any, dict[str, Any]]:
    """Mask labels and attach row weights on an `SFTTrainer`, or raise.

    `response_masker(tr, instruction_part=..., response_part=...)` creates the base response-only labels
    and may drop rows. Rows that cannot be masked safely are dropped and counted in the report.
    """
    total = len(prepared.rows)
    if len(tr.train_dataset) != total:
        raise SftMaskError(f"Tokenized dataset has {len(tr.train_dataset)} rows, expected {total}")
    instruction_part, response_part = resolve_sft_delimiters(prepared.texts[0]["text"], family_spec)
    plans = build_row_plans(prepared, family_spec=family_spec, cot_mode=cot_mode)
    tokens = resolve_mask_tokens(tokenizer, family_spec, any_padded=any(prepared.padded_flags))

    tr.train_dataset = tr.train_dataset.add_column(ROW_INDEX_COLUMN, list(range(total)))
    tr = response_masker(tr, instruction_part=instruction_part, response_part=response_part)
    ds = tr.train_dataset
    missing = [c for c in ("labels", ROW_INDEX_COLUMN) if c not in ds.column_names]
    if missing:
        raise SftMaskError(f"Response masking lost required columns: {missing}")
    dropped_by_masker = total - len(ds)

    def _mask(example: dict[str, Any]) -> dict[str, Any]:
        labels, status = mask_sft_labels(
            example["labels"],
            plans[int(example[ROW_INDEX_COLUMN])],
            tokens,
            truncated=len(example["input_ids"]) >= max_seq_length,
        )
        return {
            **example,
            "labels": labels,
            _STATUS_COLUMN: status,
            _SUPERVISED_COLUMN: sum(1 for v in labels if v != -100),
        }

    ds = ds.map(_mask)
    counts = Counter(ds[_STATUS_COLUMN]) if len(ds) else Counter()
    counts["unsupervised"] += dropped_by_masker
    problem = _find_problem(counts, total)
    if problem:
        raise SftMaskError(problem)
    if counts["ok"] != len(ds):
        ds = ds.filter(lambda example: example[_STATUS_COLUMN] == "ok")

    kept = [int(i) for i in ds[ROW_INDEX_COLUMN]]
    supervised = sum(int(n) for n in ds[_SUPERVISED_COLUMN])
    tr.train_dataset = ds
    # Easy-example damping suits RL-calibrated checkpoints, not blank-slate pretrain bases.
    _install_weighted_marginal_sft_loss(
        tr,
        [plans[i].weight for i in kept],
        min_ce_margin=0.0 if family_spec.inject_sovereign_chatml else 0.18,
    )
    return tr, {
        "instruction_part": instruction_part,
        "response_part": response_part,
        "rows_in": total,
        "rows_trained": len(kept),
        "row_status": dict(counts),
        "supervised_tokens": supervised,
        "rejected_spans_masked": sum(len(plans[i].rejected) for i in kept if not plans[i].final_only),
    }


def preflight_sft_rows(
    prepared: PreparedSft,
    *,
    tokenizer: Any,
    family_spec: Any,
    cot_mode: str,
    max_seq_length: int,
) -> dict[str, Any]:
    """Tokenize and mask real rows without a trainer. Reports counts only, never row content."""
    instruction_part, response_part = resolve_sft_delimiters(prepared.texts[0]["text"], family_spec)
    inst_ids = list(tokenizer.encode(instruction_part, add_special_tokens=False))
    resp_ids = list(tokenizer.encode(response_part, add_special_tokens=False))
    plans = build_row_plans(prepared, family_spec=family_spec, cot_mode=cot_mode)
    tokens = resolve_mask_tokens(tokenizer, family_spec, any_padded=any(prepared.padded_flags))

    counts: Counter[str] = Counter()
    supervised = 0
    missing_stop = 0
    for text, plan in zip(prepared.texts, plans):
        ids = list(tokenizer.encode(text["text"], add_special_tokens=False))
        labels, status = mask_sft_labels(
            _compute_response_only_labels(ids, inst_ids, resp_ids),
            plan,
            tokens,
            truncated=len(ids) >= max_seq_length,
        )
        counts[status] += 1
        if status != "ok":
            continue
        targets = [v for v in labels if v != -100]
        supervised += len(targets)
        if not tokens.boundary.intersection(targets[-2:]):
            missing_stop += 1

    problem = _find_problem(counts, len(prepared.rows))
    return {
        "ok": not problem,
        "problem": problem,
        "rows_checked": len(prepared.rows),
        "row_status": dict(counts),
        "supervised_tokens": supervised,
        "rows_missing_stop_token": missing_stop,
        "final_turn_only_rows": sum(1 for p in plans if p.final_only),
        "rejected_spans_masked": sum(len(p.rejected) for p in plans if not p.final_only),
        "compacted_rows": prepared.compacted,
        "dropped_overlong_rows": prepared.dropped_overlong,
        "weight_min": min(p.weight for p in plans),
        "weight_max": max(p.weight for p in plans),
    }