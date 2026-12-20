"""Control-Token-Exact Tekken-v15 Jinja2 Template & Custom vLLM Renderer for Mistral 5 NemoChonk
(`baffle_modal/nemochonk_template.py`).

CRITICAL FOR MODAL CONTAINERS:
Modal's `.add_local_python_source("baffle_modal")` mounts ONLY `.py` module files into `/root/baffle_modal`
inside remote GPU/CPU containers — non-`.py` files (`*.jinja`) are excluded unless `copy=True` is set.
Embedding `BAFFLE_NEMOCHONK_V15_TEMPLATE` as a pure-Python raw-string constant guarantees zero-rebuild
Modal mounts, while `NC-PC-1` asserts byte-for-byte equality with `baffle_modal/templates/baffle_nemochonk_v15.jinja`.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable

BAFFLE_NEMOCHONK_V15_TEMPLATE: str = r'''{#- Baffle Custom Tekken-v15 Agentic Template for Mistral 5 NemoChonk (95B Nano & 422B Flash) -#}
{%- set has_sys = (messages | length > 0) and (messages[0]['role'] == 'system') -%}
{%- set raw_sys = messages[0]['content'] if has_sys else '' -%}
{%- if enable_ops is defined -%}
    {%- set eff_ops = true if enable_ops else false -%}
{%- elif enable_da_ops is defined -%}
    {%- set eff_ops = true if enable_da_ops else false -%}
{%- elif enable_bf_ops is defined -%}
    {%- set eff_ops = true if enable_bf_ops else false -%}
{%- elif ops_mode is defined -%}
    {%- set eff_ops = false if ops_mode in ['none', 'off', 'false', ''] else true -%}
{%- else -%}
    {%- set eff_ops = ('# The bf_ops protocol' in raw_sys or '# The da_ops protocol' in raw_sys or '```bf_ops' in raw_sys or '```da_ops' in raw_sys) -%}
{%- endif -%}
{%- if enable_tx is defined -%}
    {%- set eff_tx = true if enable_tx else false -%}
{%- elif code_mode is defined -%}
    {%- set eff_tx = true if code_mode else false -%}
{%- else -%}
    {%- set eff_tx = ('Code Mode (`tx` op' in raw_sys) -%}
{%- endif -%}
{%- if enable_engineer is defined -%}
    {%- set eff_eng = true if enable_engineer else false -%}
{%- elif engineer_mode is defined -%}
    {%- set eff_eng = true if engineer_mode else false -%}
{%- elif enable_next_steps is defined -%}
    {%- set eff_eng = true if enable_next_steps else false -%}
{%- else -%}
    {%- set eff_eng = ('Engineer mode:' in raw_sys or 'Next Steps' in raw_sys) -%}
{%- endif -%}
{%- set eff_ag = (agentic_mode if agentic_mode is defined and agentic_mode else '') -%}
{%- set eff_tail = (tail_turn_mode if tail_turn_mode is defined else true) -%}
{%- set eff_drop_cot = (drop_thinking if drop_thinking is defined else true) -%}
{%- set raw_re = (reasoning_effort if reasoning_effort is defined and reasoning_effort is not none else 'high') -%}
{%- set eff_think = (enable_thinking if enable_thinking is defined else (false if raw_re in ['none', '0', 0] else true)) -%}
{%- if raw_re in ['max', 'xhigh'] or (raw_re is integer and raw_re >= 76) -%}
    {%- set nc_effort = 'max' -%}
{%- elif raw_re in ['none', 'minimal', 'low', '0'] or (raw_re is integer and raw_re <= 30) -%}
    {%- set nc_effort = 'low' -%}
{%- else -%}
    {%- set nc_effort = 'high' -%}
{%- endif -%}
{%- set ns = namespace(last_human_idx=-1, last_user_idx=-1) -%}
{%- for m in messages -%}
    {%- if m['role'] == 'user' -%}
        {%- set ns.last_user_idx = loop.index0 -%}
        {%- set mtxt = m['content'] or '' -%}
        {%- if '```bf_results' not in mtxt and '```da_results' not in mtxt and not mtxt.startswith('Results of your bf_ops batch') and not mtxt.startswith('Results of your da_ops batch') -%}
            {%- set ns.last_human_idx = loop.index0 -%}
        {%- endif -%}
    {%- endif -%}
{%- endfor -%}
{{- '<s>' -}}
{%- set any_kw = (enable_ops is defined) or (enable_tx is defined) or (code_mode is defined) or (enable_engineer is defined) or (eff_ag != '') -%}
{%- if has_sys or any_kw or eff_ops or eff_tx or eff_eng -%}
    {{- '[SYSTEM_PROMPT]' -}}
    {%- if (any_kw or eff_ops or eff_tx or eff_eng) and '<harness_mode ' not in raw_sys -%}
        {{- '<harness_mode ops="' ~ ('enabled' if eff_ops else 'disabled') ~ '" tx="' ~ ('enabled' if eff_tx else 'disabled') ~ '" engineer="' ~ ('enabled' if eff_eng else 'disabled') ~ '"' ~ (' agentic="' ~ eff_ag ~ '"' if eff_ag else '') ~ ' />' -}}
        {%- if eff_ops and '# The bf_ops protocol' not in raw_sys and '# The da_ops protocol' not in raw_sys and '```bf_ops' not in raw_sys and '```da_ops' not in raw_sys -%}
            {{- '\nExpress actions as at most ONE ```bf_ops (or ```da_ops alias) fenced block `{"ops": [...]}`. Reference multi-line strings as `"@NAME"` with `--baffle:NAME--` ... `--baffle:end--` (or `--davai:NAME--` ... `--davai:end--`) payload blocks, and preserve `@vault:*` and `@sym:*` sentinels verbatim.' -}}
        {%- endif -%}
        {%- if eff_tx and 'Code Mode (`tx` op' not in raw_sys -%}
            {{- '\n## Code Mode (`tx` op — enabled)\nFor multi-file queries, bulk exploration, or cross-file refactors, emit `{"op": "tx", "description": "...", "code": "@1"}` inside ```bf_ops (or ```da_ops). `code` runs synchronously in a sealed Copy-on-Write JS sandbox (`read`, `exists`, `list`, `glob`, `grep`, `write`, `replace`, `remove`, `move`, `fileset`, `state`, `preview`, `log` — no `await`, `require`, `import`, or `process`) and must return a compact summary rather than raw full files.' -}}
        {%- endif -%}
        {%- if eff_eng and 'Engineer mode:' not in raw_sys -%}
            {{- '\nEngineer mode: be concise and direct. When concluding an engineering edit, CLI/config change, build, or operational workflow, end with a `Next Steps` fenced shell block showing exact copy-pasteable operator runargs and key flag options.' -}}
        {%- endif -%}
        {%- if raw_sys -%}{{- '\n\n' ~ raw_sys -}}{%- endif -%}
    {%- else -%}
        {{- raw_sys -}}
    {%- endif -%}
    {{- '[/SYSTEM_PROMPT]' -}}
{%- endif -%}
{%- for m in messages -%}
    {%- set idx = loop.index0 -%}
    {%- if idx == 0 and has_sys -%}
    {%- elif m['role'] == 'user' -%}
        {{- '[INST]' ~ (m['content'] or '') -}}
        {%- if eff_tail and idx == ns.last_user_idx and ((turn_role is defined and turn_role) or (turn_lens is defined and turn_lens) or (eff_ag in ['boost', 'shard'])) -%}
            {{- '\n<turn_mode effort="' ~ nc_effort ~ '" think="' ~ ('on' if eff_think else 'off') ~ '" role="' ~ (turn_role if turn_role is defined and turn_role else 'candidate') ~ '"' ~ (' lens="' ~ turn_lens ~ '"' if turn_lens is defined and turn_lens else '') ~ ' />' -}}
        {%- endif -%}
        {{- '[/INST]' -}}
    {%- elif m['role'] == 'assistant' -%}
        {%- set keep_cot = (not eff_drop_cot) or (idx > ns.last_human_idx) -%}
        {%- set hist_effort = m.get('reasoning_effort', 'high') if m.get('reasoning_effort') in ['low', 'high', 'max'] else 'high' -%}
        {{- '[MODEL_SETTINGS]{"reasoning_effort": "' ~ hist_effort ~ '"}[/MODEL_SETTINGS]' -}}
        {%- if keep_cot and m.get('reasoning_content') -%}
            {{- '[THINK]' ~ m['reasoning_content'] ~ '[/THINK]' -}}
        {%- endif -%}
        {{- (m['content'] or '') -}}
        {%- if not m.get('wo_eos', false) -%}{{- '</s>' -}}{%- endif -%}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '[MODEL_SETTINGS]{"reasoning_effort": "' ~ nc_effort ~ '"}[/MODEL_SETTINGS]' -}}
    {%- if prefill_thinking is defined and prefill_thinking -%}
        {{- '[THINK]' ~ prefill_thinking ~ '[/THINK]' -}}
    {%- elif not eff_think -%}
        {{- '[THINK][/THINK]' -}}
    {%- else -%}
        {{- '[THINK]' -}}
    {%- endif -%}
    {%- if prefill_assistant is defined and prefill_assistant -%}
        {{- prefill_assistant -}}
    {%- endif -%}
{%- endif -%}'''

ZWSP = "\u200b"

TEKKEN_V15_SPECIAL_TOKEN_IDS: dict[str, int] = {
    "<unk>": 0,
    "<s>": 1,
    "</s>": 2,
    "[INST]": 3,
    "[/INST]": 4,
    "[AVAILABLE_TOOLS]": 5,
    "[/AVAILABLE_TOOLS]": 6,
    "[TOOL_RESULTS]": 7,
    "[/TOOL_RESULTS]": 8,
    "[TOOL_CALLS]": 9,
    "[IMG]": 10,
    "<pad>": 11,
    "[IMG_BREAK]": 12,
    "[IMG_END]": 13,
    "[PREFIX]": 14,
    "[MIDDLE]": 15,
    "[SUFFIX]": 16,
    "[SYSTEM_PROMPT]": 17,
    "[/SYSTEM_PROMPT]": 18,
    "[TOOL_CONTENT]": 19,
    "[AUDIO]": 24,
    "[BEGIN_AUDIO]": 25,
    "[ARGS]": 32,
    "[CALL_ID]": 33,
    "[THINK]": 34,
    "[/THINK]": 35,
    "[MODEL_SETTINGS]": 36,
    "[/MODEL_SETTINGS]": 37,
}

STRUCTURAL_TEKKEN_TAGS: tuple[str, ...] = (
    "<s>",
    "</s>",
    "[SYSTEM_PROMPT]",
    "[/SYSTEM_PROMPT]",
    "[INST]",
    "[/INST]",
    "[AVAILABLE_TOOLS]",
    "[/AVAILABLE_TOOLS]",
    "[TOOL_RESULTS]",
    "[/TOOL_RESULTS]",
    "[TOOL_CALLS]",
    "[ARGS]",
    "[CALL_ID]",
    "[MODEL_SETTINGS]",
    "[/MODEL_SETTINGS]",
    "[THINK]",
    "[/THINK]",
)

_STRUCTURAL_TAG_SPLIT_RE = re.compile(
    "(" + "|".join(re.escape(tag) for tag in sorted(STRUCTURAL_TEKKEN_TAGS, key=len, reverse=True)) + ")"
)

NEMOCHONK_VALID_EFFORTS: tuple[str, ...] = ("low", "high", "max")
NEMOCHONK_BAD_WORDS: tuple[str, ...] = (
    "[TOOL_CALLS]",
    "[AVAILABLE_TOOLS]",
    "[/AVAILABLE_TOOLS]",
    "[ARGS]",
    "[CALL_ID]",
)


def normalize_nemochonk_reasoning_effort(raw_effort: Any) -> tuple[str, bool]:
    if raw_effort is None or isinstance(raw_effort, bool):
        return "high", False
    if isinstance(raw_effort, (int, float)):
        val = int(raw_effort)
        if val <= 0:
            return "low", True
        if val <= 30:
            return "low", False
        if val >= 76:
            return "max", False
        return "high", False

    s = str(raw_effort).strip().lower()
    if not s:
        return "high", False
    if s in ("none", "0", "off"):
        return "low", True
    if s in ("minimal", "low"):
        return "low", False
    if s in ("max", "xhigh"):
        return "max", False
    if s in ("medium", "high"):
        return "high", False
    if s.isdigit():
        return normalize_nemochonk_reasoning_effort(int(s))
    return "high", False


def defang_tekken_controls_in_text(text: str) -> str:
    if not text or ("[" not in text and "<" not in text):
        return text
    return _STRUCTURAL_TAG_SPLIT_RE.sub(lambda m: f"{m.group(0)[0]}{ZWSP}{m.group(0)[1:]}", text)


def defang_tekken_controls_in_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    safe: list[dict[str, Any]] = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        item = dict(m)
        if isinstance(item.get("content"), str):
            item["content"] = defang_tekken_controls_in_text(item["content"])
        elif isinstance(item.get("content"), list):
            parts: list[str] = []
            for p in item["content"]:
                if isinstance(p, str):
                    parts.append(p)
                elif isinstance(p, dict) and isinstance(p.get("text"), str):
                    parts.append(p["text"])
            item["content"] = defang_tekken_controls_in_text("\n".join(parts))
        if isinstance(item.get("reasoning_content"), str):
            item["reasoning_content"] = defang_tekken_controls_in_text(item["reasoning_content"])
        safe.append(item)
    return safe


def _render_nemochonk_stdlib(
    messages: list[dict[str, Any]],
    *,
    add_generation_prompt: bool = True,
    **kw: Any,
) -> str:
    """Exact stdlib mirror of `baffle_nemochonk_v15.jinja` (zero third-party dependency fallback for minimal CPU venvs)."""
    has_sys = bool(messages) and messages[0].get("role") == "system"
    raw_sys = str(messages[0].get("content") or "") if has_sys else ""

    if "enable_ops" in kw:
        eff_ops = bool(kw["enable_ops"])
    elif "enable_da_ops" in kw:
        eff_ops = bool(kw["enable_da_ops"])
    elif "enable_bf_ops" in kw:
        eff_ops = bool(kw["enable_bf_ops"])
    elif "ops_mode" in kw:
        eff_ops = str(kw["ops_mode"]) not in ("none", "off", "false", "")
    else:
        eff_ops = any(t in raw_sys for t in ("# The bf_ops protocol", "# The da_ops protocol", "```bf_ops", "```da_ops"))

    if "enable_tx" in kw:
        eff_tx = bool(kw["enable_tx"])
    elif "code_mode" in kw:
        eff_tx = bool(kw["code_mode"])
    else:
        eff_tx = "Code Mode (`tx` op" in raw_sys

    if "enable_engineer" in kw:
        eff_eng = bool(kw["enable_engineer"])
    elif "engineer_mode" in kw:
        eff_eng = bool(kw["engineer_mode"])
    elif "enable_next_steps" in kw:
        eff_eng = bool(kw["enable_next_steps"])
    else:
        eff_eng = ("Engineer mode:" in raw_sys) or ("Next Steps" in raw_sys)

    eff_ag = str(kw.get("agentic_mode") or "") if kw.get("agentic_mode") else ""
    eff_tail = bool(kw["tail_turn_mode"]) if "tail_turn_mode" in kw else True
    eff_drop_cot = bool(kw["drop_thinking"]) if "drop_thinking" in kw else True
    raw_re = kw.get("reasoning_effort") if kw.get("reasoning_effort") is not None else "high"
    nc_effort, zero_cot = normalize_nemochonk_reasoning_effort(raw_re)
    eff_think = bool(kw["enable_thinking"]) if "enable_thinking" in kw else (not zero_cot)

    last_human_idx = -1
    last_user_idx = -1
    for idx, m in enumerate(messages):
        if m.get("role") == "user":
            last_user_idx = idx
            mtxt = str(m.get("content") or "")
            if (
                "```bf_results" not in mtxt
                and "```da_results" not in mtxt
                and not mtxt.startswith("Results of your bf_ops batch")
                and not mtxt.startswith("Results of your da_ops batch")
            ):
                last_human_idx = idx

    out: list[str] = ["<s>"]
    any_kw = ("enable_ops" in kw) or ("enable_tx" in kw) or ("code_mode" in kw) or ("enable_engineer" in kw) or bool(eff_ag)
    if has_sys or any_kw or eff_ops or eff_tx or eff_eng:
        out.append("[SYSTEM_PROMPT]")
        if (any_kw or eff_ops or eff_tx or eff_eng) and "<harness_mode " not in raw_sys:
            ag_attr = f' agentic="{eff_ag}"' if eff_ag else ""
            out.append(
                f'<harness_mode ops="{"enabled" if eff_ops else "disabled"}" '
                f'tx="{"enabled" if eff_tx else "disabled"}" '
                f'engineer="{"enabled" if eff_eng else "disabled"}"{ag_attr} />'
            )
            if eff_ops and not any(t in raw_sys for t in ("# The bf_ops protocol", "# The da_ops protocol", "```bf_ops", "```da_ops")):
                out.append(
                    '\nExpress actions as at most ONE ```bf_ops (or ```da_ops alias) fenced block `{"ops": [...]}`. '
                    'Reference multi-line strings as `"@NAME"` with `--baffle:NAME--` ... `--baffle:end--` '
                    "(or `--davai:NAME--` ... `--davai:end--`) payload blocks, and preserve `@vault:*` and `@sym:*` sentinels verbatim."
                )
            if eff_tx and "Code Mode (`tx` op" not in raw_sys:
                out.append(
                    "\n## Code Mode (`tx` op — enabled)\n"
                    'For multi-file queries, bulk exploration, or cross-file refactors, emit `{"op": "tx", "description": "...", "code": "@1"}` '
                    "inside ```bf_ops (or ```da_ops). `code` runs synchronously in a sealed Copy-on-Write JS sandbox "
                    "(`read`, `exists`, `list`, `glob`, `grep`, `write`, `replace`, `remove`, `move`, `fileset`, `state`, `preview`, `log` "
                    "— no `await`, `require`, `import`, or `process`) and must return a compact summary rather than raw full files."
                )
            if eff_eng and "Engineer mode:" not in raw_sys:
                out.append(
                    "\nEngineer mode: be concise and direct. When concluding an engineering edit, CLI/config change, build, "
                    "or operational workflow, end with a `Next Steps` fenced shell block showing exact copy-pasteable operator runargs and key flag options."
                )
            if raw_sys:
                out.append(f"\n\n{raw_sys}")
        else:
            out.append(raw_sys)
        out.append("[/SYSTEM_PROMPT]")

    turn_role = str(kw.get("turn_role") or "")
    turn_lens = str(kw.get("turn_lens") or "")
    for idx, m in enumerate(messages):
        if idx == 0 and has_sys:
            continue
        role = m.get("role")
        if role == "user":
            out.append(f"[INST]{m.get('content') or ''}")
            if eff_tail and idx == last_user_idx and (bool(turn_role) or bool(turn_lens) or eff_ag in ("boost", "shard")):
                r_str = turn_role or "candidate"
                l_attr = f' lens="{turn_lens}"' if turn_lens else ""
                out.append(f'\n<turn_mode effort="{nc_effort}" think="{"on" if eff_think else "off"}" role="{r_str}"{l_attr} />')
            out.append("[/INST]")
        elif role == "assistant":
            keep_cot = (not eff_drop_cot) or (idx > last_human_idx)
            hist_effort = m.get("reasoning_effort") if m.get("reasoning_effort") in ("low", "high", "max") else "high"
            out.append(f'[MODEL_SETTINGS]{{"reasoning_effort": "{hist_effort}"}}[/MODEL_SETTINGS]')
            if keep_cot and m.get("reasoning_content"):
                out.append(f"[THINK]{m['reasoning_content']}[/THINK]")
            out.append(str(m.get("content") or ""))
            if not m.get("wo_eos", False):
                out.append("</s>")

    if add_generation_prompt:
        out.append(f'[MODEL_SETTINGS]{{"reasoning_effort": "{nc_effort}"}}[/MODEL_SETTINGS]')
        if kw.get("prefill_thinking"):
            out.append(f"[THINK]{kw['prefill_thinking']}[/THINK]")
        elif not eff_think:
            out.append("[THINK][/THINK]")
        else:
            out.append("[THINK]")
        if kw.get("prefill_assistant"):
            out.append(str(kw["prefill_assistant"]))

    return "".join(out)


def render_nemochonk_jinja(
    messages: list[dict[str, Any]],
    *,
    add_generation_prompt: bool = True,
    template_source: str | None = None,
    defang_content: bool = True,
    **kwargs: Any,
) -> str:
    """Render `baffle_nemochonk_v15.jinja` with Jinja2 (falling back to `_render_nemochonk_stdlib` if `jinja2` is absent)."""
    eff_msgs = defang_tekken_controls_in_messages(messages) if defang_content else messages
    clean_kw = dict(kwargs)
    if isinstance(clean_kw.get("prefill_thinking"), str):
        clean_kw["prefill_thinking"] = defang_tekken_controls_in_text(clean_kw["prefill_thinking"])
    if isinstance(clean_kw.get("prefill_assistant"), str):
        clean_kw["prefill_assistant"] = defang_tekken_controls_in_text(clean_kw["prefill_assistant"])

    try:
        import jinja2
        import jinja2.sandbox

        env = jinja2.sandbox.ImmutableSandboxedEnvironment(
            trim_blocks=False,
            lstrip_blocks=False,
            keep_trailing_newline=True,
        )
        tpl = env.from_string(template_source if template_source is not None else BAFFLE_NEMOCHONK_V15_TEMPLATE)
        return tpl.render(
            messages=eff_msgs,
            add_generation_prompt=bool(add_generation_prompt),
            **clean_kw,
        )
    except ImportError:
        return _render_nemochonk_stdlib(
            eff_msgs,
            add_generation_prompt=bool(add_generation_prompt),
            **clean_kw,
        )


def encode_nemochonk_jinja_to_token_ids(
    rendered: str,
    encode_plain_span: Callable[[str], list[int]],
    *,
    special_token_map: dict[str, int] | None = None,
) -> list[int]:
    if not rendered:
        return []
    tok_map = special_token_map if special_token_map is not None else TEKKEN_V15_SPECIAL_TOKEN_IDS
    out_ids: list[int] = []
    for piece in _STRUCTURAL_TAG_SPLIT_RE.split(rendered):
        if not piece:
            continue
        special_id = tok_map.get(piece)
        if special_id is not None:
            out_ids.append(int(special_id))
        else:
            out_ids.extend(int(t) for t in encode_plain_span(piece))
    return out_ids


def render_and_encode_nemochonk_prompt(
    messages: list[dict[str, Any]],
    encode_plain_span: Callable[[str], list[int]],
    *,
    add_generation_prompt: bool = True,
    continue_final_message: bool = False,
    **kwargs: Any,
) -> list[int]:
    eff_msgs = [dict(m) for m in messages if isinstance(m, dict)]
    eff_add_gen = bool(add_generation_prompt) and not bool(continue_final_message)
    if continue_final_message and eff_msgs and eff_msgs[-1].get("role") == "assistant":
        eff_msgs[-1] = {**eff_msgs[-1], "wo_eos": True}
    rendered = render_nemochonk_jinja(
        eff_msgs,
        add_generation_prompt=eff_add_gen,
        **kwargs,
    )
    return encode_nemochonk_jinja_to_token_ids(rendered, encode_plain_span)


def register_baffle_nemochonk_vllm_renderer() -> bool:
    try:
        import vllm.tokenizers.mistral as _vllm_mistral_tok
        from vllm.renderers.mistral import MistralRenderer
        from vllm.renderers.registry import RENDERER_REGISTRY
        from vllm.tokenizers.mistral import MistralTokenizer
        from vllm.tokenizers.registry import TokenizerRegistry
    except Exception:
        return False

    class BaffleMistralTokenizer(MistralTokenizer):
        def apply_chat_template(
            self,
            messages: list[dict[str, Any]],
            tools: list[dict[str, Any]] | None = None,
            **kwargs: Any,
        ) -> list[int] | str:
            _ = tools
            add_gen = bool(kwargs.pop("add_generation_prompt", False))
            cont_final = bool(kwargs.pop("continue_final_message", False))
            tokenize = bool(kwargs.pop("tokenize", True))
            truncation = bool(kwargs.pop("truncation", False))
            max_length = kwargs.pop("max_length", None)
            for drop_k in ("padding", "return_tensors", "return_dict", "chat_template"):
                kwargs.pop(drop_k, None)

            if not tokenize:
                eff_msgs = [dict(m) for m in messages if isinstance(m, dict)]
                if cont_final and eff_msgs and eff_msgs[-1].get("role") == "assistant":
                    eff_msgs[-1] = {**eff_msgs[-1], "wo_eos": True}
                return render_nemochonk_jinja(
                    eff_msgs,
                    add_generation_prompt=add_gen and not cont_final,
                    **kwargs,
                )

            live_map = dict(TEKKEN_V15_SPECIAL_TOKEN_IDS)
            rev_special = getattr(self.tokenizer, "_special_tokens_reverse_vocab", None)
            if isinstance(rev_special, dict):
                for tag in STRUCTURAL_TEKKEN_TAGS:
                    if tag in rev_special:
                        live_map[tag] = int(rev_special[tag])

            def _enc_span(span: str) -> list[int]:
                return list(self.tokenizer.encode(span, bos=False, eos=False))

            eff_msgs = [dict(m) for m in messages if isinstance(m, dict)]
            if cont_final and eff_msgs and eff_msgs[-1].get("role") == "assistant":
                eff_msgs[-1] = {**eff_msgs[-1], "wo_eos": True}
            rendered = render_nemochonk_jinja(
                eff_msgs,
                add_generation_prompt=add_gen and not cont_final,
                **kwargs,
            )
            ids = encode_nemochonk_jinja_to_token_ids(rendered, _enc_span, special_token_map=live_map)
            if truncation and isinstance(max_length, int) and max_length > 0:
                ids = ids[-max_length:]
            return ids

    class BaffleMistralRenderer(MistralRenderer):
        pass

    _orig_validate = getattr(_vllm_mistral_tok, "validate_request_params", None)
    if callable(_orig_validate) and not getattr(_orig_validate, "_baffle_patched", False):

        def _baffle_validate_request_params(request: Any) -> None:
            saved_kw = getattr(request, "chat_template_kwargs", None)
            saved_tpl = getattr(request, "chat_template", None)
            try:
                if saved_kw is not None:
                    request.chat_template_kwargs = None
                if saved_tpl is not None:
                    request.chat_template = None
                _orig_validate(request)
            finally:
                if saved_kw is not None:
                    request.chat_template_kwargs = saved_kw
                if saved_tpl is not None:
                    request.chat_template = saved_tpl

        _baffle_validate_request_params._baffle_patched = True  # type: ignore[attr-defined]
        _vllm_mistral_tok.validate_request_params = _baffle_validate_request_params

    sys_mod = __name__
    globals()["BaffleMistralTokenizer"] = BaffleMistralTokenizer
    globals()["BaffleMistralRenderer"] = BaffleMistralRenderer
    TokenizerRegistry.tokenizers["baffle_mistral"] = (sys_mod, "BaffleMistralTokenizer")
    RENDERER_REGISTRY.renderers["baffle_mistral"] = (sys_mod, "BaffleMistralRenderer")
    return True


def install_nemochonk_sitecustomize_hook(site_dir: Path = Path("/tmp/baffle_nemochonk_site")) -> Path:
    site_dir.mkdir(parents=True, exist_ok=True)
    hook_code = (
        "import os\n"
        "if os.environ.get('BAFFLE_ENABLE_NEMOCHONK_RENDERER') == '1':\n"
        "    try:\n"
        "        from baffle_modal.nemochonk_template import register_baffle_nemochonk_vllm_renderer\n"
        "        register_baffle_nemochonk_vllm_renderer()\n"
        "    except Exception:\n"
        "        pass\n"
    )
    (site_dir / "sitecustomize.py").write_text(hook_code, encoding="utf-8")
    return site_dir