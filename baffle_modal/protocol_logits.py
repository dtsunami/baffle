"""Stateful `bf_ops` / `da_ops` Protocol FSM LogitsProcessor (`baffle_modal/protocol_logits.py`).

Implements `ds1214_agent.md` §3.2 Nudge 1 for `DeepSeek-V4.1-Flash-1214` (and any vLLM-served model):
  - Rule A (Inline `\\n` Ban Inside Multi-Line Target JSON Keys):
    Inside a ```bf_ops / ```da_ops JSON envelope (before `--baffle:NAME--` / `--davai:NAME--`),
    when inside a JSON string value for `"old"`, `"new"`, `"text"`, or `"code"`, masks literal
    escaped-newline (`\\n`) transitions to `-inf` so multi-line payloads MUST use `"@NAME"` references
    (eliminating `batched-multihunk-replace:nocot`'s single recurring failure at `p = 0`), while
    allowing verbatim newlines freely inside `--baffle:NAME-- ... --baffle:end--` payload blocks.
  - Rule B (`@NAME` Payload-Debt Lock on Closing ```):
    Tracks every `"@NAME"` referenced in the JSON envelope and masks closing triple-backtick fences
    at line start until every referenced `--baffle:NAME-- ... --baffle:end--` (or `--davai:NAME--`)
    block has been emitted and closed.
  - Rule C (Soft Hazard-Rate `</think>` Logit Ramp):
    Applies a smooth positive logit bias `alpha * (think_tokens - think_budget)` to `</think>` once
    `think_tokens` exceeds `think_budget` (doubled at clause boundaries `.`, `\\n`, `!`, `?`).
  - Rule D (Active `@sym:*` / `@vault:*` Sentinel Suffix Trie Guard):
    When `allowed_sentinels` is non-empty and the generated text ends with `@sym:...` or `@vault:...`,
    masks tokens that would diverge from any in-scope sentinel handle.

Pure-Python + optional PyTorch tensor support so `$0` CPU unit tests (`PC-2`) run without GPU.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

_OPEN_OPS_FENCE_RE = re.compile(r"(?:^|\n)[ \t]*`{3,}[ \t]*(?:bf_ops|da_ops)[ \t]*\r?\n")
_PAYLOAD_HEADER_RE = re.compile(r"(?:^|\n)--(?:baffle|davai):([A-Za-z0-9_-]+)--[ \t]*\r?\n")
_CLOSED_PAYLOAD_RE = re.compile(
    r"(?:^|\n)--(?:baffle|davai):([A-Za-z0-9_-]+)--[ \t]*\r?\n[\s\S]*?\r?\n--(?:baffle|davai):end--[ \t]*(?=\r?\n|$)"
)
_PAYLOAD_REF_RE = re.compile(r'"@([A-Za-z0-9_-]+)"')
# Matches when cursor is currently inside an unclosed JSON string value for "old", "new", "text", or "code"
# (including a trailing dangling backslash `\\?` right before an escape letter like `n` or `r`!)
_TARGET_JSON_VALUE_OPEN_RE = re.compile(
    r'"(?:old|new|text|code)"\s*:\s*"((?:\\.|[^"\\])*\\?)$'
)
_TRAILING_SENTINEL_PREFIX_RE = re.compile(r"(@(?:sym|vault):[A-Za-z0-9_./-]*)$")
_SENTINEL_CONT_CHAR_RE = re.compile(r"^[A-Za-z0-9_./-]+")
_PROMPT_SENTINEL_RE = re.compile(r"@(?:sym:[A-Za-z0-9_]+|vault:[A-Za-z0-9_]+(?:/[A-Za-z0-9_.-]*[A-Za-z0-9_])?)")
_TURN_MODE_EFFORT_RE = re.compile(r'<turn_mode\b[^>]*\beffort="([A-Za-z0-9_.-]+)"')
_TURN_MODE_STRENGTH_RE = re.compile(r'<turn_mode\b[^>]*\bstrength="(\d+)"')
_REASONING_STRENGTH_HDR_RE = re.compile(r"Reasoning strength:\s*(\d+)\.")
_NAMED_EFFORT_BUDGETS: dict[str, int] = {
    "none": 0,
    "off": 0,
    "0": 0,
    "minimal": 2048,
    "low": 3072,
    "medium": 6144,
    "high": 9216,
    "xhigh": 12288,
    "max": 12288,
}
_MUSE_CHANNEL_HDR_RE = re.compile(r"(?:<\|start\|>assistant\s*)?(?:to=([^\s<]+))?<\|message\|>")
_MUSE_CHANNEL_END_RE = re.compile(r"<\|eom\|>|<\|eot\|>|<\|end_of_text\|>|<\|start\|>")


def _muse_strength_to_think_budget(strength: int) -> int:
    if strength <= 0:
        return 0
    if strength <= 8:
        return 3072
    if strength <= 32:
        return 6144
    if strength <= 256:
        return 9216
    return 12288


def _inspect_muse_channels(text: str, *, starts_in_think: bool) -> tuple[bool, bool, str]:
    """Return `(is_muse_text, in_think, visible_slice)` when Muse special tokens are present."""
    has_muse_markers = "<|message|>" in text or "<|eom|>" in text or "<|start|>assistant" in text
    if not has_muse_markers:
        return False, False, text

    headers = list(_MUSE_CHANNEL_HDR_RE.finditer(text))
    if not headers:
        # Still inside the initial `<|start|>assistant to=...` header before `<|message|>`
        return True, True, ""

    last_h = headers[-1]
    rec = (last_h.group(1) or "self").strip()
    after_h = text[last_h.end() :]
    closed = _MUSE_CHANNEL_END_RE.search(after_h) is not None
    if rec == "self":
        return True, True, ""
    if closed:
        # Between `<|eom|>` and the next channel's `<|message|>` header
        return True, True, ""
    _ = starts_in_think
    return True, False, after_h


def _has_exited_initial_think(gen_text: str) -> bool:
    if "</think>" in gen_text or "[/THINK]" in gen_text:
        return True
    if "<|message|>" in gen_text:
        is_muse, muse_in_think, _ = _inspect_muse_channels(gen_text, starts_in_think=True)
        if is_muse and not muse_in_think:
            return True
    return False


def infer_prompt_protocol_config(
    prompt_text: str,
    *,
    default_starts_in_think: bool = False,
    default_think_budget: int = 0,
) -> tuple[bool, int, tuple[str, ...]]:
    """Derive `(starts_in_think, think_budget, allowed_sentinels)` from a rendered prompt string.

    Works across `baffle_deepseek_v41.jinja` (`<｜Assistant｜><think>` vs `<｜Assistant｜></think>`),
    `baffle_nemochonk_v15.jinja` (`[THINK]` vs `[THINK][/THINK]`), `SOVEREIGN_CHATML_TEMPLATE`,
    and `baffle_muse_glimmer.jinja` (`<|start|>assistant` vs pre-opened `to=user<|message|>`).
    """
    if not prompt_text:
        return default_starts_in_think, default_think_budget, ()

    tail = prompt_text[-256:]
    rstripped_tail = tail.rstrip()
    last_open = max(tail.rfind("<think>"), tail.rfind("[THINK]"))
    last_close = max(tail.rfind("</think>"), tail.rfind("[/THINK]"))
    if last_open != -1 or last_close != -1:
        starts_in_think = last_open > last_close
    elif rstripped_tail.endswith("<|start|>assistant") or rstripped_tail.endswith("<|start|>assistant to=self<|message|>"):
        starts_in_think = True
    elif "<|start|>assistant to=user<|message|>" in tail and tail.rfind("<|start|>assistant to=user<|message|>") > tail.rfind("<|eom|>"):
        starts_in_think = False
    else:
        starts_in_think = default_starts_in_think

    think_budget = default_think_budget
    if starts_in_think and think_budget <= 0:
        tail_512 = prompt_text[-512:]
        m_str = _TURN_MODE_STRENGTH_RE.search(tail_512)
        m_eff = _TURN_MODE_EFFORT_RE.search(tail_512)
        if m_eff and m_eff.group(1).isdigit():
            eff = int(m_eff.group(1))
            # Generous soft ceiling above normal deliberation (`effort=15 -> 2048`, `effort=50 -> 6144`,
            # `effort=90 -> 10800`) that still prevents 32k-token infinite `<think>` spirals!
            think_budget = max(2048, eff * 120) if eff > 0 else 0
        elif m_str:
            think_budget = _muse_strength_to_think_budget(int(m_str.group(1)))
        elif m_eff and m_eff.group(1).lower() in _NAMED_EFFORT_BUDGETS:
            think_budget = _NAMED_EFFORT_BUDGETS[m_eff.group(1).lower()]
        else:
            m_hdr = _REASONING_STRENGTH_HDR_RE.search(prompt_text[:4096])
            think_budget = _muse_strength_to_think_budget(int(m_hdr.group(1))) if m_hdr else 12288

    sentinels = tuple(sorted(set(_PROMPT_SENTINEL_RE.findall(prompt_text))))
    return starts_in_think, think_budget, sentinels


@dataclass
class ProtocolInspection:
    in_think: bool = False
    think_tokens: int = 0
    in_ops_fence: bool = False
    in_payload_block: bool = False
    in_target_json_string: bool = False
    trailing_unescaped_backslash: bool = False
    pending_payloads: set[str] = field(default_factory=set)
    at_line_start: bool = False
    active_sentinel_prefix: str = ""


def inspect_generation_prefix(
    generated_text: str,
    *,
    starts_in_think: bool = False,
    think_token_count: int = 0,
) -> ProtocolInspection:
    """Inspect a partial assistant generation and return exact FSM constraints for the next token."""
    s = generated_text or ""
    is_muse, muse_in_think, muse_visible = _inspect_muse_channels(s, starts_in_think=starts_in_think)
    if is_muse:
        if muse_in_think:
            return ProtocolInspection(
                in_think=True,
                think_tokens=think_token_count,
                at_line_start=(not s) or s.endswith("\n"),
            )
        visible = muse_visible
    else:
        last_close_pos = max(s.rfind("</think>"), s.rfind("[/THINK]"))
        last_open_pos = max(s.rfind("<think>"), s.rfind("[THINK]"))
        has_close_think = last_close_pos != -1
        has_open_think = last_open_pos != -1
        in_think = (starts_in_think and not has_close_think) or (
            has_open_think and last_open_pos > last_close_pos
        )

        if in_think:
            return ProtocolInspection(
                in_think=True,
                think_tokens=think_token_count,
                at_line_start=(not s) or s.endswith("\n"),
            )

        if has_close_think:
            close_tag_len = 8 if s.find("</think>", last_close_pos) == last_close_pos else 8
            visible = s[last_close_pos + close_tag_len :]
        else:
            visible = s
    fence_matches = list(_OPEN_OPS_FENCE_RE.finditer(visible))
    if not fence_matches:
        sent_m = _TRAILING_SENTINEL_PREFIX_RE.search(visible)
        return ProtocolInspection(
            in_think=False,
            in_ops_fence=False,
            at_line_start=(not visible) or visible.endswith("\n"),
            active_sentinel_prefix=sent_m.group(1) if sent_m else "",
        )

    last_fence = fence_matches[-1]
    after_open = visible[last_fence.end() :]

    # Check if this ops fence was already closed on a standalone ``` line outside payload blocks
    closed_fence = False
    in_pay = False
    for ln in after_open.split("\n")[:-1]:
        stripped = ln.strip()
        if not in_pay and re.match(r"^--(?:baffle|davai):[A-Za-z0-9_-]+--$", stripped):
            in_pay = True
        elif in_pay and re.match(r"^--(?:baffle|davai):end--$", stripped):
            in_pay = False
        elif not in_pay and re.match(r"^`{3,}$", stripped):
            closed_fence = True
            break

    sent_m = _TRAILING_SENTINEL_PREFIX_RE.search(visible)
    sentinel_prefix = sent_m.group(1) if sent_m else ""
    if closed_fence:
        return ProtocolInspection(
            in_think=False,
            in_ops_fence=False,
            at_line_start=after_open.endswith("\n"),
            active_sentinel_prefix=sentinel_prefix,
        )

    # Split JSON envelope (before first `--baffle:NAME--` / `--davai:NAME--`) from payload section
    first_pay = _PAYLOAD_HEADER_RE.search(after_open)
    envelope_part = after_open[: first_pay.start()] if first_pay else after_open

    referenced = set(_PAYLOAD_REF_RE.findall(envelope_part))
    closed_names = {m.group(1) for m in _CLOSED_PAYLOAD_RE.finditer(after_open)}
    pending = referenced - closed_names

    in_target_str = False
    trailing_bs = False
    if first_pay is None:
        m_val = _TARGET_JSON_VALUE_OPEN_RE.search(envelope_part)
        if m_val is not None:
            in_target_str = True
            val_body = m_val.group(1)
            bs_count = 0
            for ch in reversed(val_body):
                if ch == "\\":
                    bs_count += 1
                else:
                    break
            trailing_bs = (bs_count % 2) == 1

    return ProtocolInspection(
        in_think=False,
        in_ops_fence=True,
        in_payload_block=in_pay,
        in_target_json_string=in_target_str,
        trailing_unescaped_backslash=trailing_bs,
        pending_payloads=pending,
        at_line_start=(not after_open) or after_open.endswith("\n"),
        active_sentinel_prefix=sentinel_prefix,
    )


class BaffleProtocolLogitsProcessor:
    """vLLM-compatible per-request stateful FSM LogitsProcessor."""

    def __init__(
        self,
        id_to_piece: dict[int, str] | Sequence[str] | Callable[[int], str],
        *,
        vocab_size: int | None = None,
        think_close_token_ids: Iterable[int] = (),
        starts_in_think: bool = False,
        think_budget: int = 0,
        think_ramp_alpha: float = 0.18,
        allowed_sentinels: Iterable[str] = (),
    ) -> None:
        if callable(id_to_piece):
            if vocab_size is None:
                raise ValueError("vocab_size is required when id_to_piece is a callable")
            self._pieces: dict[int, str] = {i: id_to_piece(i) for i in range(vocab_size)}
        elif isinstance(id_to_piece, dict):
            self._pieces = dict(id_to_piece)
        else:
            self._pieces = {i: s for i, s in enumerate(id_to_piece)}

        self.starts_in_think = bool(starts_in_think)
        self.think_budget = max(0, int(think_budget or 0))
        self.think_ramp_alpha = float(think_ramp_alpha)
        self.allowed_sentinels = tuple(sorted({s.strip() for s in allowed_sentinels if s and s.strip()}))

        explicit_close = [int(t) for t in think_close_token_ids]
        if not explicit_close:
            explicit_close = [
                tid for tid, piece in self._pieces.items() if piece in ("</think>", "[/THINK]", "<|eom|>")
            ]
        self.think_close_token_ids = tuple(explicit_close)

        self._escaped_nl_token_ids: list[int] = []
        self._starts_with_nr_token_ids: list[int] = []
        self._closing_fence_token_ids: list[int] = []

        for tid, piece in self._pieces.items():
            if not piece:
                continue
            if "\\n" in piece or "\\r" in piece or "\n" in piece:
                self._escaped_nl_token_ids.append(tid)
            if piece[0] in ("n", "r"):
                self._starts_with_nr_token_ids.append(tid)
            lstripped = piece.lstrip(" \t")
            if lstripped.startswith("```"):
                self._closing_fence_token_ids.append(tid)

    def _decode_past(self, past_token_ids: Sequence[int]) -> str:
        return "".join(self._pieces.get(int(t), "") for t in past_token_ids)

    @staticmethod
    def _mask_ids(logits: Any, bad_ids: Iterable[int]) -> None:
        neg_inf = -math.inf
        ids = list(bad_ids)
        if not ids:
            return
        if hasattr(logits, "index_fill_") and hasattr(logits, "device"):
            import torch

            idx_t = torch.tensor(ids, dtype=torch.long, device=logits.device)
            if getattr(logits, "ndim", 1) == 2:
                logits[:, idx_t] = neg_inf
            else:
                logits[idx_t] = neg_inf
        else:
            max_len = len(logits)
            for tid in ids:
                if 0 <= tid < max_len:
                    logits[tid] = neg_inf

    @staticmethod
    def _add_bias(logits: Any, target_ids: Iterable[int], delta: float) -> None:
        if delta == 0.0:
            return
        ids = list(target_ids)
        if not ids:
            return
        if hasattr(logits, "device"):
            for tid in ids:
                if getattr(logits, "ndim", 1) == 2:
                    logits[:, tid] = logits[:, tid] + delta
                else:
                    logits[tid] = logits[tid] + delta
        else:
            max_len = len(logits)
            for tid in ids:
                if 0 <= tid < max_len:
                    logits[tid] = float(logits[tid]) + delta

    def apply_to_row(
        self,
        logits: Any,
        gen_text: str,
        gen_token_count: int,
        *,
        starts_in_think: bool | None = None,
        think_budget: int | None = None,
        allowed_sentinels: Sequence[str] | None = None,
    ) -> Any:
        eff_starts = self.starts_in_think if starts_in_think is None else bool(starts_in_think)
        eff_budget = self.think_budget if think_budget is None else max(0, int(think_budget))
        eff_sents = self.allowed_sentinels if allowed_sentinels is None else tuple(allowed_sentinels)

        st = inspect_generation_prefix(
            gen_text,
            starts_in_think=eff_starts,
            think_token_count=gen_token_count,
        )

        # Rule C: Soft hazard-rate `</think>` logit ramp past `think_budget`
        if st.in_think:
            if eff_budget > 0 and st.think_tokens > eff_budget and self.think_close_token_ids:
                over = st.think_tokens - eff_budget
                clause_mult = 2.0 if gen_text.endswith((".", "\n", "!", "?")) else 1.0
                bias = min(24.0, self.think_ramp_alpha * over * clause_mult)
                self._add_bias(logits, self.think_close_token_ids, bias)
            return logits

        # Rule A: Ban inline `\n` escapes inside JSON `"old"`, `"new"`, `"text"`, `"code"` string values
        if st.in_ops_fence and not st.in_payload_block and st.in_target_json_string:
            self._mask_ids(logits, self._escaped_nl_token_ids)
            if st.trailing_unescaped_backslash:
                self._mask_ids(logits, self._starts_with_nr_token_ids)

        # Rule B: Lock closing ``` fence until all referenced `@NAME` payloads are emitted and closed
        if st.in_ops_fence and st.at_line_start and (st.in_payload_block or len(st.pending_payloads) > 0):
            self._mask_ids(logits, self._closing_fence_token_ids)

        # Rule D: Active `@sym:*` / `@vault:*` sentinel suffix trie guard
        if eff_sents and st.active_sentinel_prefix:
            pref = st.active_sentinel_prefix
            ns = "@sym:" if pref.startswith("@sym:") else "@vault:"
            ns_allowed = [s for s in eff_sents if s.startswith(ns)]
            if ns_allowed:
                bad_sent_ids: list[int] = []
                exact_ok = pref in ns_allowed
                for tid, piece in self._pieces.items():
                    if not piece:
                        continue
                    cont_m = _SENTINEL_CONT_CHAR_RE.match(piece)
                    if cont_m:
                        cand = pref + cont_m.group(0)
                        has_remainder = len(piece) > len(cont_m.group(0))
                        if has_remainder:
                            if cand not in ns_allowed:
                                bad_sent_ids.append(tid)
                        else:
                            if not any(a.startswith(cand) for a in ns_allowed):
                                bad_sent_ids.append(tid)
                    else:
                        if not exact_ok:
                            bad_sent_ids.append(tid)
                if bad_sent_ids:
                    self._mask_ids(logits, bad_sent_ids)

        return logits

    def __call__(
        self,
        prompt_token_ids: Sequence[int],
        past_token_ids: Sequence[int],
        logits: Any,
    ) -> Any:
        starts_override: bool | None = None
        budget_override: int | None = None
        sents_override: Sequence[str] | None = None
        if prompt_token_ids:
            prompt_txt = self._decode_past(prompt_token_ids)
            p_starts, p_budget, p_sents = infer_prompt_protocol_config(
                prompt_txt,
                default_starts_in_think=self.starts_in_think,
                default_think_budget=self.think_budget,
            )
            starts_override = p_starts
            if self.think_budget <= 0:
                budget_override = p_budget
            if not self.allowed_sentinels and p_sents:
                sents_override = p_sents

        gen_text = self._decode_past(past_token_ids)
        return self.apply_to_row(
            logits,
            gen_text,
            len(past_token_ids),
            starts_in_think=starts_override,
            think_budget=budget_override,
            allowed_sentinels=sents_override,
        )


def _load_vocab_pieces_from_model_dir(model_dir: str, trust_remote_code: bool = True) -> dict[int, str]:
    """Build `token_id -> decoded_piece` map from HuggingFace `AutoTokenizer` for vLLM worker startup."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=trust_remote_code, local_files_only=True)
    vocab_len = max(len(tok), int(getattr(tok, "vocab_size", 0) or 0))
    all_ids = list(range(vocab_len))
    decoded = tok.batch_decode([[i] for i in all_ids], skip_special_tokens=False, clean_up_tokenization_spaces=False)
    return {i: s for i, s in enumerate(decoded)}


try:
    from vllm.v1.sample.logits_processor import LogitsProcessor as _VllmV1LogitsProcessorBase
except Exception:  # pragma: no cover — pure-CPU environments without vLLM installed
    _VllmV1LogitsProcessorBase = object  # type: ignore[misc,assignment]


@dataclass
class _VllmBatchRowState:
    output_tok_ids: Sequence[int]
    starts_in_think: bool
    think_budget: int
    allowed_sentinels: tuple[str, ...]
    decoded_count: int = 0
    gen_text: str = ""
    closed_think_seen: bool = False


class BaffleVllmLogitsProcessor(_VllmV1LogitsProcessorBase):  # type: ignore[misc]
    """vLLM V1 `--logits-processors baffle_modal.protocol_logits:BaffleVllmLogitsProcessor` plugin.

    Maintains `O(1)` incremental per-sequence decoded state across `BatchUpdate` steps so 128-way
    KV-Forest Boost waves get hard `p = 0` inline-`\\n` protection (Rule A), `@NAME` closing-fence
    locks (Rule B), soft `</think>` hazard ramps (Rule C), and sentinel suffix trie guards (Rule D)
    with negligible decode overhead.
    """

    def __init__(self, vllm_config: Any, device: Any, is_pin_memory: bool) -> None:
        _ = (device, is_pin_memory)
        try:
            super().__init__(vllm_config, device, is_pin_memory)  # type: ignore[call-arg]
        except TypeError:
            pass
        model_cfg = getattr(vllm_config, "model_config", None)
        tok_path = str(
            getattr(model_cfg, "tokenizer", None)
            or getattr(model_cfg, "model", None)
            or ""
        )
        trust_rc = bool(getattr(model_cfg, "trust_remote_code", True))
        pieces = _load_vocab_pieces_from_model_dir(tok_path, trust_remote_code=trust_rc) if tok_path else {}
        self._fsm = BaffleProtocolLogitsProcessor(pieces)
        self._rows: dict[int, _VllmBatchRowState] = {}

    def is_argmax_invariant(self) -> bool:
        return False

    @classmethod
    def validate_params(cls, sampling_params: Any) -> None:
        _ = sampling_params

    def update_state(self, batch_update: Any) -> None:
        if batch_update is None:
            return

        for idx in getattr(batch_update, "removed", ()):
            self._rows.pop(int(idx), None)

        for entry in getattr(batch_update, "added", ()):
            # vLLM V1 `AddedRequest`: `(index, params, prompt_tok_ids, output_tok_ids)`
            idx = int(entry[0])
            prompt_ids = entry[2] if len(entry) > 2 and entry[2] is not None else ()
            output_ids = entry[3] if len(entry) > 3 and entry[3] is not None else ()
            prompt_txt = self._fsm._decode_past(prompt_ids) if prompt_ids else ""
            starts_thk, thk_budget, sents = infer_prompt_protocol_config(prompt_txt)
            init_gen = self._fsm._decode_past(output_ids) if output_ids else ""
            self._rows[idx] = _VllmBatchRowState(
                output_tok_ids=output_ids,
                starts_in_think=starts_thk,
                think_budget=thk_budget,
                allowed_sentinels=sents,
                decoded_count=len(output_ids),
                gen_text=init_gen,
                closed_think_seen=_has_exited_initial_think(init_gen) or (not starts_thk),
            )

        for mv in getattr(batch_update, "moved", ()):
            src_i, dst_i = int(mv[0]), int(mv[1])
            mode = mv[2] if len(mv) > 2 else None
            is_swap = str(mode).endswith("SWAP") or mode == 1
            if is_swap:
                s_row = self._rows.pop(src_i, None)
                d_row = self._rows.pop(dst_i, None)
                if s_row is not None:
                    self._rows[dst_i] = s_row
                if d_row is not None:
                    self._rows[src_i] = d_row
            else:
                s_row = self._rows.pop(src_i, None)
                if s_row is not None:
                    self._rows[dst_i] = s_row

    def apply(self, logits: Any) -> Any:
        if not self._rows:
            return logits
        num_rows = logits.shape[0] if hasattr(logits, "shape") else len(logits)
        pieces = self._fsm._pieces
        for idx, st in list(self._rows.items()):
            if idx < 0 or idx >= num_rows:
                continue
            out_ids = st.output_tok_ids
            cur_len = len(out_ids)
            if cur_len > st.decoded_count:
                delta_txt = "".join(pieces.get(int(t), "") for t in out_ids[st.decoded_count : cur_len])
                st.gen_text += delta_txt
                st.decoded_count = cur_len
                if not st.closed_think_seen and any(
                    m in delta_txt for m in ("</think>", "[/THINK]", "<|message|>")
                ):
                    st.closed_think_seen = _has_exited_initial_think(st.gen_text)
            elif cur_len < st.decoded_count:
                st.gen_text = self._fsm._decode_past(out_ids)
                st.decoded_count = cur_len
                st.closed_think_seen = _has_exited_initial_think(st.gen_text) or (not st.starts_in_think)

            # Fast path while inside `<think>` below `think_budget`: 0 regex scans & 0 tensor writes!
            if not st.closed_think_seen and (st.think_budget <= 0 or cur_len <= st.think_budget):
                continue

            self._fsm.apply_to_row(
                logits[idx],
                st.gen_text,
                cur_len,
                starts_in_think=st.starts_in_think,
                think_budget=st.think_budget,
                allowed_sentinels=st.allowed_sentinels,
            )
        return logits