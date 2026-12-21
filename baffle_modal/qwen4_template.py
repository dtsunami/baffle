"""Control-Token-Exact Segment Jinja2 Template & Custom vLLM Renderer for `Qwen/Qwen4-35B-A3B`
(`baffle_modal/qwen4_template.py`).

CRITICAL FOR MODAL CONTAINERS:
Modal's `.add_local_python_source("baffle_modal")` mounts ONLY `.py` module files into `/root/baffle_modal`
inside remote GPU/CPU containers — non-`.py` files (`*.jinja`) are excluded unless `copy=True` is set.
Embedding `BAFFLE_QWEN4_TEMPLATE` as a pure-Python raw-string constant guarantees zero-rebuild Modal mounts,
while unit tests enforce byte-for-byte equality with `baffle_modal/templates/baffle_qwen4.jinja`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable

BAFFLE_QWEN4_TEMPLATE: str = r'''{#- Baffle Custom Agentic Chat Template for `Qwen/Qwen4-35B-A3B` (`baffle_qwen4.jinja`).
    Co-optimized across vLLM (`vllm/vllm-openai:qwen4` + `--tokenizer-mode baffle_qwen4` + `--reasoning-parser qwen4`
    + `--kv-cache-dtype nvfp4` + 3-token MTP) <-> Segment-Exact `tiktoken` Encoder <-> Baffle (`bf_ops` + CoW `tx`):

    1. Control-Token-Exact Segment Encoding (`Qwen4ChatEncoder` Parity):
       Compiled by `baffle_modal/qwen4_template.py` into exact `EncodeSegment` boundaries so structural scaffolding
       (`<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`, `<tool_call>`, `</tool_call>`) resolves to single
       control token IDs (`248045`, `248046`, `248068`, `248069`, `248058`, `248059`) via `allow_special=True`,
       while all message data & reasoning text tokenizes with `allow_special=False` (`disallowed_special=()`),
       matching `encoding_qwen4.py` token-for-token with zero special-token injection surface!

    2. KV-Prefix-Invariant System Effort Header & Tail `<turn_mode />`:
       Emits Qwen4's native leading `<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n` block.
       Under `tail_turn_mode` / Multi-Trunk KV-Forest `boost`, pins the leading system block to `high` and stamps
       per-leaf `<turn_mode effort="xhigh|high|low|off" think="on|off" role="..." lens="..." />` at the tail of
       the final user message so 16-128 parallel Boost leaves share 99.9% of PagedAttention KV blocks!

    3. Observation-Aware `preserve_thinking` Active-Episode CoT Retention:
       Recognizes `bf_results` / `da_results` user messages as harness tool observations rather than new human tasks,
       preserving active-episode `<think>{reasoning}</think>` across all 1..30 multi-turn agentic steps (matching
       Qwen4's default `preserve_thinking=True` RL regime) while pruning completed prior human episodes when
       `drop_thinking=true`.

    4. Tight `<think>` Framing, Zero `<tools>` Schema Bloat, `:nocot` & `prefill_thinking` Splicing:
       Matches Qwen4's tight `<|im_start|>assistant\n<think>{reasoning}</think>{content}<|im_end|>\n` framing
       (no extra padding newline; `<think></think>` when `effort == 'off'`), suppresses ~800 tokens of XML
       `<tools>` boilerplate when `eff_ops=true`, and supports `prefill_thinking` / `prefill_assistant` / `wo_eos`. -#}
{%- set tools = tools | default(none) -%}
{%- set add_generation_prompt = add_generation_prompt | default(false) -%}
{%- set allow_native = (allow_native_tools if allow_native_tools is defined else false) -%}

{#- ── A. Normalize `enable_thinking` + `reasoning_effort` -> `xhigh | high | low | off` ── -#}
{%- set raw_re = reasoning_effort if (reasoning_effort is defined and reasoning_effort is not none and reasoning_effort != '') else 'high' -%}
{%- set zero_cot_from_re = false -%}
{%- if raw_re is boolean -%}
    {%- set norm_re = 'high' if raw_re else 'off' -%}
    {%- set zero_cot_from_re = (not raw_re) -%}
{%- elif raw_re is integer -%}
    {%- if raw_re <= 0 -%}
        {%- set norm_re = 'off' -%}
        {%- set zero_cot_from_re = true -%}
    {%- elif raw_re <= 30 -%}
        {%- set norm_re = 'low' -%}
    {%- elif raw_re < 80 -%}
        {%- set norm_re = 'high' -%}
    {%- else -%}
        {%- set norm_re = 'xhigh' -%}
    {%- endif -%}
{%- elif raw_re is string -%}
    {%- set re_low = raw_re | lower | trim -%}
    {%- if re_low in ['off', 'none', '0', 'false'] -%}
        {%- set norm_re = 'off' -%}
        {%- set zero_cot_from_re = true -%}
    {%- elif re_low in ['minimal', 'low'] -%}
        {%- set norm_re = 'low' -%}
    {%- elif re_low in ['medium', 'high'] -%}
        {%- set norm_re = 'high' -%}
    {%- elif re_low in ['xhigh', 'max'] -%}
        {%- set norm_re = 'xhigh' -%}
    {%- elif re_low.isdigit() -%}
        {%- set re_int = re_low | int -%}
        {%- if re_int <= 0 -%}
            {%- set norm_re = 'off' -%}
            {%- set zero_cot_from_re = true -%}
        {%- elif re_int <= 30 -%}
            {%- set norm_re = 'low' -%}
        {%- elif re_int < 80 -%}
            {%- set norm_re = 'high' -%}
        {%- else -%}
            {%- set norm_re = 'xhigh' -%}
        {%- endif -%}
    {%- else -%}
        {%- set norm_re = 'high' -%}
    {%- endif -%}
{%- else -%}
    {%- set norm_re = 'high' -%}
{%- endif -%}

{%- if enable_thinking is defined and enable_thinking is not none -%}
    {%- set eff_think = true if enable_thinking else false -%}
{%- else -%}
    {%- set eff_think = false if zero_cot_from_re else true -%}
{%- endif -%}
{%- set q4_effort = 'off' if not eff_think else ('high' if norm_re == 'off' else norm_re) -%}

{#- ── B. Content & Native XML Tool Macros ── -#}
{%- macro render_content(content) -%}
    {%- if content is string -%}
        {{- content -}}
    {%- elif content is iterable and content is not mapping -%}
        {%- for item in content -%}
            {%- if item is string -%}
                {{- item -}}
            {%- elif item is mapping -%}
                {%- set ptype = item.get('type', '') -%}
                {%- if ptype in ['text', 'input_text', 'output_text'] -%}
                    {{- item.get('text', '') | default('', true) -}}
                {%- elif ptype in ['image', 'image_url', 'input_image'] -%}
                    {{- '<|vision_start|><|image_pad|><|vision_end|>' -}}
                {%- elif ptype in ['video', 'video_url', 'input_video'] -%}
                    {{- '<|vision_start|><|video_pad|><|vision_end|>' -}}
                {%- elif ptype in ['audio', 'audio_url', 'input_audio'] -%}
                    {{- '<|audio_start|><|audio_pad|><|audio_end|>' -}}
                {%- endif -%}
            {%- endif -%}
        {%- endfor -%}
    {%- elif content is not none -%}
        {{- content | tojson -}}
    {%- endif -%}
{%- endmacro -%}

{%- macro render_reasoning(reasoning) -%}
    {%- if reasoning is string -%}
        {{- reasoning -}}
    {%- elif reasoning is iterable and reasoning is not mapping -%}
        {%- for item in reasoning -%}
            {%- if item is string -%}
                {{- item -}}
            {%- elif item is mapping and item.get('type') in [none, 'text'] -%}
                {{- item.get('text', '') | default('', true) -}}
            {%- endif -%}
        {%- endfor -%}
    {%- elif reasoning is not none -%}
        {{- reasoning | string -}}
    {%- endif -%}
{%- endmacro -%}

{%- macro render_tools(tool_list) -%}
    {{- '# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n' -}}
    {%- for tool in tool_list -%}
        {%- if tool is mapping and tool.get('type') == 'function' and 'function' in tool -%}
            {{- tool | tojson -}}
        {%- elif tool is mapping and 'function' in tool -%}
            {{- ({'type': 'function', 'function': tool['function']}) | tojson -}}
        {%- else -%}
            {{- ({'type': 'function', 'function': tool}) | tojson -}}
        {%- endif -%}
        {{- '\n' -}}
    {%- endfor -%}
    {{- '</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>' -}}
{%- endmacro -%}

{%- macro render_tool_calls(tool_calls) -%}
    {%- for tc in tool_calls -%}
        {%- if tc is mapping and tc.get('function') is mapping -%}
            {%- set fn_name = tc['function'].get('name', '') -%}
            {%- set fn_args = tc['function'].get('arguments') -%}
        {%- elif tc is mapping -%}
            {%- set fn_name = tc.get('name', '') -%}
            {%- set fn_args = tc.get('arguments') -%}
        {%- else -%}
            {%- set fn_name = '' -%}
            {%- set fn_args = none -%}
        {%- endif -%}
        {{- '<tool_call>\n<function=' ~ fn_name ~ '>\n' -}}
        {%- if fn_args is mapping -%}
            {%- for arg_k, arg_v in fn_args | items -%}
                {{- '<parameter=' ~ arg_k ~ '>\n' ~ (arg_v if arg_v is string else (arg_v | tojson)) ~ '\n</parameter>\n' -}}
            {%- endfor -%}
        {%- endif -%}
        {{- '</function>\n</tool_call>' -}}
    {%- endfor -%}
{%- endmacro -%}

{#- ── C. Resolve Baffle `<harness_mode>` & Tail `<turn_mode>` Switches ── -#}
{%- set has_leading_sys = (messages | length > 0) and (messages[0].get('role') in ['system', 'developer']) -%}
{%- set raw_sys_0 = render_content(messages[0].get('content')) if has_leading_sys else '' -%}

{%- if enable_ops is defined and enable_ops is not none -%}
    {%- set eff_ops = true if enable_ops else false -%}
{%- elif enable_da_ops is defined and enable_da_ops is not none -%}
    {%- set eff_ops = true if enable_da_ops else false -%}
{%- elif enable_bf_ops is defined and enable_bf_ops is not none -%}
    {%- set eff_ops = true if enable_bf_ops else false -%}
{%- elif ops_mode is defined and ops_mode is not none -%}
    {%- set eff_ops = false if ops_mode in ['none', 'off', 'false', ''] else true -%}
{%- else -%}
    {%- set eff_ops = ('# The bf_ops protocol' in raw_sys_0 or '# The da_ops protocol' in raw_sys_0 or '```bf_ops' in raw_sys_0 or '```da_ops' in raw_sys_0) -%}
{%- endif -%}

{%- if enable_tx is defined and enable_tx is not none -%}
    {%- set eff_tx = true if enable_tx else false -%}
{%- elif code_mode is defined and code_mode is not none -%}
    {%- set eff_tx = true if code_mode else false -%}
{%- else -%}
    {%- set eff_tx = ('Code Mode (`tx` op' in raw_sys_0) -%}
{%- endif -%}

{%- if enable_engineer is defined and enable_engineer is not none -%}
    {%- set eff_eng = true if enable_engineer else false -%}
{%- elif engineer_mode is defined and engineer_mode is not none -%}
    {%- set eff_eng = true if engineer_mode else false -%}
{%- elif enable_next_steps is defined and enable_next_steps is not none -%}
    {%- set eff_eng = true if enable_next_steps else false -%}
{%- else -%}
    {%- set eff_eng = ('Engineer mode:' in raw_sys_0 or 'Next Steps' in raw_sys_0) -%}
{%- endif -%}

{%- set eff_ag = (agentic_mode if (agentic_mode is defined and agentic_mode) else '') -%}
{%- set eff_role = (turn_role if (turn_role is defined and turn_role) else '') -%}
{%- set eff_lens = (turn_lens if (turn_lens is defined and turn_lens) else '') -%}
{%- set use_tail_mode = (tail_turn_mode is defined and tail_turn_mode) or (eff_role != '') or (eff_lens != '') or (eff_ag in ['boost', 'shard']) -%}
{%- set any_kw = (enable_ops is defined) or (enable_da_ops is defined) or (enable_bf_ops is defined) or (ops_mode is defined) or (enable_tx is defined) or (code_mode is defined) or (enable_engineer is defined) or (engineer_mode is defined) or (enable_next_steps is defined) or (eff_ag != '') -%}
{%- set emit_harness_tag = any_kw or eff_ops or eff_tx or eff_eng -%}
{%- set emit_native_tools = (tools is not none and (tools | length > 0)) and (allow_native or not eff_ops) -%}

{#- Observation-aware CoT retention (`drop_thinking` + Qwen4 `preserve_thinking`):
    - `bf_results` / `da_results` user turns are tool observations, NOT new human prompts, so active-episode
      `<think>...</think>` survives across all 1..30 multi-turn steps while completed prior human episodes prune cleanly.
    - Explicit `preserve_thinking=false` additionally prunes intermediate tool steps before `last_user_idx`. -#}
{%- set eff_drop_cot = (drop_thinking if drop_thinking is defined else true) -%}
{%- set explicit_no_preserve = (preserve_thinking is defined and preserve_thinking is false) -%}
{%- set ep = namespace(last_human_idx=-1, last_user_idx=-1) -%}
{%- for m in messages -%}
    {%- if m.get('role') == 'user' -%}
        {%- set ep.last_user_idx = loop.index0 -%}
        {%- set utxt = render_content(m.get('content')) | trim -%}
        {%- if ('```bf_results' not in utxt) and ('```da_results' not in utxt) and (not utxt.startswith('Results of your bf_ops batch')) and (not utxt.startswith('Results of your da_ops batch')) -%}
            {%- set ep.last_human_idx = loop.index0 -%}
        {%- endif -%}
    {%- endif -%}
{%- endfor -%}

{#- ── D. Leading Qwen4 Effort System Block + Baffle `<harness_mode>` System Block ── -#}
{%- set header_effort = 'high' if use_tail_mode else q4_effort -%}
{{- '<|im_start|>system\nReasoning effort is set to ' ~ header_effort ~ '.' -}}
{%- if emit_native_tools and not has_leading_sys and not emit_harness_tag -%}
    {{- '\n\n' ~ render_tools(tools) -}}
{%- endif -%}
{{- '<|im_end|>\n' -}}

{%- if has_leading_sys or emit_harness_tag -%}
    {{- '<|im_start|>system\n' -}}
    {%- if emit_harness_tag and '<harness_mode ' not in raw_sys_0 -%}
        {{- '<harness_mode ops="' ~ ('enabled' if eff_ops else 'disabled') ~ '" tx="' ~ ('enabled' if eff_tx else 'disabled') ~ '" engineer="' ~ ('enabled' if eff_eng else 'disabled') ~ '"' ~ (' agentic="' ~ eff_ag ~ '"' if eff_ag else '') ~ ' />' -}}
        {%- if eff_ops and '# The bf_ops protocol' not in raw_sys_0 and '# The da_ops protocol' not in raw_sys_0 and '```bf_ops' not in raw_sys_0 and '```da_ops' not in raw_sys_0 -%}
            {{- '\nExpress actions as at most ONE ```bf_ops (or ```da_ops alias) fenced block `{"ops": [...]}`. Reference multi-line strings as `"@NAME"` with `--baffle:NAME--` ... `--baffle:end--` (or `--davai:NAME--` ... `--davai:end--`) payload blocks, and preserve `@vault:*` and `@sym:*` sentinels verbatim.' -}}
        {%- endif -%}
        {%- if eff_tx and 'Code Mode (`tx` op' not in raw_sys_0 -%}
            {{- '\n## Code Mode (`tx` op — enabled)\nFor multi-file queries, bulk exploration, or cross-file refactors, emit `{"op": "tx", "description": "...", "code": "@1"}` inside ```bf_ops (or ```da_ops). `code` runs synchronously in a sealed Copy-on-Write JS sandbox (`read`, `exists`, `list`, `glob`, `grep`, `write`, `replace`, `remove`, `move`, `fileset`, `state`, `preview`, `log` — no `await`, `require`, `import`, or `process`) and must return a compact summary rather than raw full files.' -}}
        {%- endif -%}
        {%- if eff_eng and 'Engineer mode:' not in raw_sys_0 -%}
            {{- '\nEngineer mode: be concise and direct. When concluding an engineering edit, CLI/config change, build, or operational workflow, end with a `Next Steps` fenced shell block showing exact copy-pasteable operator runargs and key flag options.' -}}
        {%- endif -%}
        {%- if raw_sys_0 -%}{{- '\n\n' ~ raw_sys_0 -}}{%- endif -%}
    {%- else -%}
        {{- raw_sys_0 -}}
    {%- endif -%}
    {%- if emit_native_tools -%}
        {{- '\n\n' ~ render_tools(tools) -}}
    {%- endif -%}
    {{- '<|im_end|>\n' -}}
{%- endif -%}

{#- ── E. Conversation Turns ── -#}
{%- for message in messages -%}
    {%- set idx = loop.index0 -%}
    {%- set mrole = message.get('role') -%}
    {%- set role = 'system' if mrole == 'developer' else mrole -%}
    {%- if idx == 0 and has_leading_sys -%}
    {%- elif role == 'system' -%}
        {{- '<|im_start|>system\n' ~ render_content(message.get('content')) ~ '<|im_end|>\n' -}}
    {%- elif role == 'user' -%}
        {%- set ubody = render_content(message.get('content')) -%}
        {%- if use_tail_mode and idx == ep.last_user_idx -%}
            {%- set ubody = ubody ~ '\n<turn_mode effort="' ~ q4_effort ~ '" think="' ~ ('off' if q4_effort == 'off' else 'on') ~ '" role="' ~ (eff_role if eff_role else 'candidate') ~ '"' ~ (' lens="' ~ eff_lens ~ '"' if eff_lens else '') ~ ' />' -%}
        {%- endif -%}
        {{- '<|im_start|>user\n' ~ ubody ~ '<|im_end|>\n' -}}
    {%- elif role == 'assistant' -%}
        {%- if explicit_no_preserve and idx < ep.last_user_idx -%}
            {%- set keep_cot = false -%}
        {%- else -%}
            {%- set keep_cot = (not eff_drop_cot) or (idx > ep.last_human_idx) -%}
        {%- endif -%}
        {%- if keep_cot and message.get('reasoning_content') -%}
            {%- set reasoning = render_reasoning(message.get('reasoning_content')) | trim -%}
        {%- elif keep_cot and message.get('reasoning') -%}
            {%- set reasoning = render_reasoning(message.get('reasoning')) | trim -%}
        {%- else -%}
            {%- set reasoning = '' -%}
        {%- endif -%}
        {%- set body = render_content(message.get('content')) | trim -%}
        {{- '<|im_start|>assistant\n<think>' ~ reasoning ~ '</think>' ~ body -}}
        {%- if message.get('tool_calls') -%}
            {{- render_tool_calls(message.get('tool_calls')) -}}
        {%- endif -%}
        {%- if not message.get('wo_eos', false) -%}
            {{- '<|im_end|>\n' -}}
        {%- endif -%}
    {%- elif role == 'tool' -%}
        {{- '<|im_start|>tool\n' ~ render_content(message.get('content')) ~ '\n<|im_end|>\n' -}}
    {%- endif -%}
{%- endfor -%}

{#- ── F. Generation Prompt (Tight `<think>` / `<think></think>` / `prefill_thinking`) ── -#}
{%- if add_generation_prompt -%}
    {{- '<|im_start|>assistant\n' -}}
    {%- if prefill_thinking is defined and prefill_thinking -%}
        {{- '<think>' ~ prefill_thinking ~ '</think>' -}}
    {%- elif q4_effort == 'off' -%}
        {{- '<think></think>' -}}
    {%- else -%}
        {{- '<think>' -}}
    {%- endif -%}
    {%- if prefill_assistant is defined and prefill_assistant -%}
        {{- prefill_assistant -}}
    {%- endif -%}
{%- endif -%}'''
_DATA_ESCAPE_MARK = "\ue000"
_TH_O = "<" + "think>"
_TH_C = "</" + "think>"
_TC_O = "<" + "tool_call>"
_TC_C = "</" + "tool_call>"
_TR_O = "<" + "tool_response>"
_TR_C = "</" + "tool_response>"

QWEN4_SPECIAL_TOKEN_IDS: dict[str, int] = {
    "<|endoftext|>": 248044,
    "<|im_start|>": 248045,
    "<|im_end|>": 248046,
    "<|object_ref_start|>": 248047,
    "<|object_ref_end|>": 248048,
    "<|box_start|>": 248049,
    "<|box_end|>": 248050,
    "<|quad_start|>": 248051,
    "<|quad_end|>": 248052,
    "<|vision_start|>": 248053,
    "<|vision_end|>": 248054,
    "<|vision_pad|>": 248055,
    "<|image_pad|>": 248056,
    "<|video_pad|>": 248057,
    _TC_O: 248058,
    _TC_C: 248059,
    _TR_O: 248066,
    _TR_C: 248067,
    _TH_O: 248068,
    _TH_C: 248069,
    "<|audio_start|>": 248070,
    "<|audio_end|>": 248071,
    "<|audio_pad|>": 248076,
}

# Exact `EncodeSegment(allow_special=True)` scaffolding chunks matching `Qwen4ChatEncoder` (`encoding_qwen4.py`),
# including role-header trailing `\n` so leading whitespace in message content never coalesces across role boundaries!
QWEN4_SCAFFOLD_CHUNKS: tuple[str, ...] = (
    "<|im_start|>assistant\n",
    "<|im_start|>system\n",
    "<|im_start|>user\n",
    "<|im_start|>tool\n",
    "\n<|im_end|>\n",
    "<|im_end|>\n",
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<|vision_start|><|image_pad|><|vision_end|>",
    "<|vision_start|><|video_pad|><|vision_end|>",
    "<|audio_start|><|audio_pad|><|audio_end|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|vision_pad|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<|audio_start|>",
    "<|audio_end|>",
    "<|audio_pad|>",
    _TC_O + "\n",
    _TC_O,
    _TC_C,
    _TR_O,
    _TR_C,
    _TH_O,
    _TH_C,
)

_RAW_CONTROL_TAG_RE = re.compile(
    "(" + "|".join(re.escape(tok) for tok in sorted(QWEN4_SPECIAL_TOKEN_IDS.keys(), key=len, reverse=True)) + ")"
)
_SCAFFOLD_SPLIT_RE = re.compile(
    "(" + "|".join(re.escape(ch) for ch in sorted(QWEN4_SCAFFOLD_CHUNKS, key=len, reverse=True)) + ")"
)
_SCAFFOLD_SET = frozenset(QWEN4_SCAFFOLD_CHUNKS)

QWEN4_VALID_EFFORTS: tuple[str, ...] = ("xhigh", "high", "low", "off")
QWEN4_BAD_WORDS: tuple[str, ...] = (_TC_O, _TC_C, _TR_O, _TR_C)


def normalize_qwen4_reasoning_effort(
    raw_effort: Any,
    *,
    enable_thinking: bool | None = None,
    default_effort: str = "high",
) -> tuple[str, bool]:
    """Normalize any Baffle/OpenAI `reasoning_effort` + `enable_thinking` combination into
    Qwen4's native `("xhigh" | "high" | "low" | "off", zero_cot)`.
    """
    fallback = default_effort if default_effort in QWEN4_VALID_EFFORTS else "high"
    zero_cot = False
    norm = fallback

    if raw_effort is None or raw_effort == "":
        norm = fallback
    elif isinstance(raw_effort, bool):
        norm = fallback if raw_effort else "off"
        zero_cot = not raw_effort
    elif isinstance(raw_effort, (int, float)):
        n = int(raw_effort)
        if n <= 0:
            norm, zero_cot = "off", True
        elif n <= 30:
            norm = "low"
        elif n < 80:
            norm = "high"
        else:
            norm = "xhigh"
    else:
        s = str(raw_effort).strip().lower()
        if s in ("off", "none", "0", "false"):
            norm, zero_cot = "off", True
        elif s in ("minimal", "low"):
            norm = "low"
        elif s in ("medium", "high"):
            norm = "high"
        elif s in ("xhigh", "max"):
            norm = "xhigh"
        elif s.isdigit():
            return normalize_qwen4_reasoning_effort(
                int(s),
                enable_thinking=enable_thinking,
                default_effort=fallback,
            )

    if enable_thinking is False:
        return "off", True
    if enable_thinking is True and norm == "off":
        return (fallback if fallback != "off" else "high"), False
    return norm, (norm == "off" or zero_cot)


def _protect_data_controls_in_text(text: str) -> str:
    if not text or "<" not in text:
        return text
    cleaned = text.replace(_DATA_ESCAPE_MARK, "")
    return _RAW_CONTROL_TAG_RE.sub(lambda m: f"<{_DATA_ESCAPE_MARK}{m.group(0)[1:]}", cleaned)


def _unprotect_data_controls_in_text(text: str) -> str:
    if not text or _DATA_ESCAPE_MARK not in text:
        return text
    return text.replace(f"<{_DATA_ESCAPE_MARK}", "<")


def _protect_any_strings(val: Any) -> Any:
    if isinstance(val, str):
        return _protect_data_controls_in_text(val)
    if isinstance(val, list):
        return [_protect_any_strings(v) for v in val]
    if isinstance(val, dict):
        return {_protect_data_controls_in_text(str(k)): _protect_any_strings(v) for k, v in val.items()}
    return val


def _protect_data_controls_in_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        item = dict(m)
        c = item.get("content")
        if isinstance(c, str):
            item["content"] = _protect_data_controls_in_text(c)
        elif isinstance(c, list):
            new_parts: list[Any] = []
            for p in c:
                if isinstance(p, str):
                    new_parts.append(_protect_data_controls_in_text(p))
                elif isinstance(p, dict):
                    pc = dict(p)
                    if isinstance(pc.get("text"), str):
                        pc["text"] = _protect_data_controls_in_text(pc["text"])
                    new_parts.append(pc)
                else:
                    new_parts.append(p)
            item["content"] = new_parts
        for rk in ("reasoning_content", "reasoning"):
            rv = item.get(rk)
            if isinstance(rv, str):
                item[rk] = _protect_data_controls_in_text(rv)
            elif isinstance(rv, list):
                item[rk] = _protect_any_strings(rv)
        if isinstance(item.get("tool_calls"), list):
            norm_tcs: list[dict[str, Any]] = []
            for tc in item["tool_calls"]:
                if not isinstance(tc, dict):
                    continue
                tcc = dict(tc)
                fn = dict(tcc["function"]) if isinstance(tcc.get("function"), dict) else None
                target = fn if fn is not None else tcc
                if isinstance(target.get("name"), str):
                    target["name"] = _protect_data_controls_in_text(target["name"])
                raw_args = target.get("arguments")
                if isinstance(raw_args, str):
                    try:
                        parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                    except ValueError:
                        parsed_args = {"raw": raw_args}
                    raw_args = parsed_args
                if isinstance(raw_args, dict):
                    target["arguments"] = {
                        _protect_data_controls_in_text(str(k)): (
                            _protect_data_controls_in_text(v) if isinstance(v, str) else v
                        )
                        for k, v in raw_args.items()
                    }
                if fn is not None:
                    tcc["function"] = fn
                norm_tcs.append(tcc)
            item["tool_calls"] = norm_tcs
        out.append(item)
    return out


def _content_to_text_stdlib(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                ptype = item.get("type", "")
                if ptype in ("text", "input_text", "output_text"):
                    parts.append(str(item.get("text") or ""))
                elif ptype in ("image", "image_url", "input_image"):
                    parts.append("<|vision_start|><|image_pad|><|vision_end|>")
                elif ptype in ("video", "video_url", "input_video"):
                    parts.append("<|vision_start|><|video_pad|><|vision_end|>")
                elif ptype in ("audio", "audio_url", "input_audio"):
                    parts.append("<|audio_start|><|audio_pad|><|audio_end|>")
        return "".join(parts)
    return json.dumps(content, ensure_ascii=False)


def _render_qwen4_stdlib(
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    add_generation_prompt: bool = True,
    **kw: Any,
) -> str:
    """Exact stdlib mirror of `baffle_qwen4.jinja` (zero third-party dependency fallback for minimal CPU venvs)."""
    q4_effort, _ = normalize_qwen4_reasoning_effort(
        kw.get("reasoning_effort"),
        enable_thinking=kw.get("enable_thinking"),
    )
    allow_native = bool(kw.get("allow_native_tools", False))

    has_leading_sys = bool(messages) and messages[0].get("role") in ("system", "developer")
    raw_sys_0 = _content_to_text_stdlib(messages[0].get("content")) if has_leading_sys else ""

    if kw.get("enable_ops") is not None:
        eff_ops = bool(kw["enable_ops"])
    elif kw.get("enable_da_ops") is not None:
        eff_ops = bool(kw["enable_da_ops"])
    elif kw.get("enable_bf_ops") is not None:
        eff_ops = bool(kw["enable_bf_ops"])
    elif kw.get("ops_mode") is not None:
        eff_ops = str(kw["ops_mode"]) not in ("none", "off", "false", "")
    else:
        eff_ops = any(t in raw_sys_0 for t in ("# The bf_ops protocol", "# The da_ops protocol", "```bf_ops", "```da_ops"))

    if kw.get("enable_tx") is not None:
        eff_tx = bool(kw["enable_tx"])
    elif kw.get("code_mode") is not None:
        eff_tx = bool(kw["code_mode"])
    else:
        eff_tx = "Code Mode (`tx` op" in raw_sys_0

    if kw.get("enable_engineer") is not None:
        eff_eng = bool(kw["enable_engineer"])
    elif kw.get("engineer_mode") is not None:
        eff_eng = bool(kw["engineer_mode"])
    elif kw.get("enable_next_steps") is not None:
        eff_eng = bool(kw["enable_next_steps"])
    else:
        eff_eng = ("Engineer mode:" in raw_sys_0) or ("Next Steps" in raw_sys_0)

    eff_ag = str(kw.get("agentic_mode") or "")
    eff_role = str(kw.get("turn_role") or "")
    eff_lens = str(kw.get("turn_lens") or "")
    use_tail_mode = bool(kw.get("tail_turn_mode") or eff_role or eff_lens or eff_ag in ("boost", "shard"))
    any_kw = any(
        k in kw
        for k in (
            "enable_ops",
            "enable_da_ops",
            "enable_bf_ops",
            "ops_mode",
            "enable_tx",
            "code_mode",
            "enable_engineer",
            "engineer_mode",
            "enable_next_steps",
        )
    ) or bool(eff_ag)
    emit_harness_tag = any_kw or eff_ops or eff_tx or eff_eng
    emit_native_tools = bool(tools) and (allow_native or not eff_ops)

    eff_drop_cot = bool(kw.get("drop_thinking", True))
    explicit_no_preserve = kw.get("preserve_thinking") is False

    last_human_idx = -1
    last_user_idx = -1
    for idx, m in enumerate(messages):
        if m.get("role") == "user":
            last_user_idx = idx
            utxt = _content_to_text_stdlib(m.get("content")).strip()
            if (
                "```bf_results" not in utxt
                and "```da_results" not in utxt
                and not utxt.startswith("Results of your bf_ops batch")
                and not utxt.startswith("Results of your da_ops batch")
            ):
                last_human_idx = idx

    def _fmt_tools(tlist: list[dict[str, Any]]) -> str:
        lines = [
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
        ]
        for t in tlist:
            if isinstance(t, dict) and t.get("type") == "function" and "function" in t:
                obj = t
            elif isinstance(t, dict) and "function" in t:
                obj = {"type": "function", "function": t["function"]}
            else:
                obj = {"type": "function", "function": t}
            lines.append(json.dumps(obj, ensure_ascii=False) + "\n")
        lines.append(
            "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
            + _TC_O
            + "\n<function={function-name}>\n<parameter={parameter-name}>\n"
            + "{parameter-value}\n</parameter>\n</function>\n"
            + _TC_C
        )
        return "".join(lines)

    out: list[str] = []
    header_effort = "high" if use_tail_mode else q4_effort
    out.append(f"<|im_start|>system\nReasoning effort is set to {header_effort}.")
    if emit_native_tools and not has_leading_sys and not emit_harness_tag and tools:
        out.append("\n\n" + _fmt_tools(tools))
    out.append("<|im_end|>\n")

    if has_leading_sys or emit_harness_tag:
        out.append("<|im_start|>system\n")
        if emit_harness_tag and "<harness_mode " not in raw_sys_0:
            ag_attr = f' agentic="{eff_ag}"' if eff_ag else ""
            out.append(
                f'<harness_mode ops="{"enabled" if eff_ops else "disabled"}" '
                f'tx="{"enabled" if eff_tx else "disabled"}" '
                f'engineer="{"enabled" if eff_eng else "disabled"}"{ag_attr} />'
            )
            if eff_ops and not any(
                t in raw_sys_0 for t in ("# The bf_ops protocol", "# The da_ops protocol", "```bf_ops", "```da_ops")
            ):
                out.append(
                    '\nExpress actions as at most ONE ```bf_ops (or ```da_ops alias) fenced block `{"ops": [...]}`. '
                    'Reference multi-line strings as `"@NAME"` with `--baffle:NAME--` ... `--baffle:end--` '
                    "(or `--davai:NAME--` ... `--davai:end--`) payload blocks, and preserve `@vault:*` and `@sym:*` sentinels verbatim."
                )
            if eff_tx and "Code Mode (`tx` op" not in raw_sys_0:
                out.append(
                    "\n## Code Mode (`tx` op — enabled)\n"
                    'For multi-file queries, bulk exploration, or cross-file refactors, emit `{"op": "tx", "description": "...", "code": "@1"}` '
                    "inside ```bf_ops (or ```da_ops). `code` runs synchronously in a sealed Copy-on-Write JS sandbox "
                    "(`read`, `exists`, `list`, `glob`, `grep`, `write`, `replace`, `remove`, `move`, `fileset`, `state`, `preview`, `log` "
                    "— no `await`, `require`, `import`, or `process`) and must return a compact summary rather than raw full files."
                )
            if eff_eng and "Engineer mode:" not in raw_sys_0:
                out.append(
                    "\nEngineer mode: be concise and direct. When concluding an engineering edit, CLI/config change, "
                    "build, or operational workflow, end with a `Next Steps` fenced shell block showing exact copy-pasteable operator runargs and key flag options."
                )
            if raw_sys_0:
                out.append("\n\n" + raw_sys_0)
        else:
            out.append(raw_sys_0)
        if emit_native_tools and tools:
            out.append("\n\n" + _fmt_tools(tools))
        out.append("<|im_end|>\n")

    for idx, m in enumerate(messages):
        if idx == 0 and has_leading_sys:
            continue
        mrole = m.get("role")
        role = "system" if mrole == "developer" else mrole
        if role == "system":
            out.append(f"<|im_start|>system\n{_content_to_text_stdlib(m.get('content'))}<|im_end|>\n")
        elif role == "user":
            ubody = _content_to_text_stdlib(m.get("content"))
            if use_tail_mode and idx == last_user_idx:
                r_attr = eff_role or "candidate"
                l_attr = f' lens="{eff_lens}"' if eff_lens else ""
                th_attr = "off" if q4_effort == "off" else "on"
                ubody += f'\n<turn_mode effort="{q4_effort}" think="{th_attr}" role="{r_attr}"{l_attr} />'
            out.append(f"<|im_start|>user\n{ubody}<|im_end|>\n")
        elif role == "assistant":
            if explicit_no_preserve and idx < last_user_idx:
                keep_cot = False
            else:
                keep_cot = (not eff_drop_cot) or (idx > last_human_idx)
            rc_raw = m.get("reasoning_content") if m.get("reasoning_content") is not None else m.get("reasoning")
            if isinstance(rc_raw, list):
                rc_str = "".join(
                    p if isinstance(p, str) else str(p.get("text") or "")
                    for p in rc_raw
                    if isinstance(p, (str, dict))
                )
            else:
                rc_str = str(rc_raw or "")
            reasoning = rc_str.strip() if keep_cot and rc_str else ""
            body = _content_to_text_stdlib(m.get("content")).strip()
            out.append(f"<|im_start|>assistant\n{_TH_O}{reasoning}{_TH_C}{body}")
            for tc in m.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                fn = tc["function"] if isinstance(tc.get("function"), dict) else tc
                fn_name = fn.get("name", "")
                fn_args = fn.get("arguments")
                if isinstance(fn_args, str) and fn_args.strip():
                    try:
                        fn_args = json.loads(fn_args)
                    except ValueError:
                        fn_args = {}
                out.append(f"{_TC_O}\n<function={fn_name}>\n")
                if isinstance(fn_args, dict):
                    for ak, av in fn_args.items():
                        av_s = av if isinstance(av, str) else json.dumps(av, ensure_ascii=False)
                        out.append(f"<parameter={ak}>\n{av_s}\n</parameter>\n")
                out.append(f"</function>\n{_TC_C}")
            if not m.get("wo_eos", False):
                out.append("<|im_end|>\n")
        elif role == "tool":
            out.append(f"<|im_start|>tool\n{_content_to_text_stdlib(m.get('content'))}\n<|im_end|>\n")

    if add_generation_prompt:
        out.append("<|im_start|>assistant\n")
        if kw.get("prefill_thinking"):
            out.append(f"{_TH_O}{kw['prefill_thinking']}{_TH_C}")
        elif q4_effort == "off":
            out.append(f"{_TH_O}{_TH_C}")
        else:
            out.append(_TH_O)
        if kw.get("prefill_assistant"):
            out.append(str(kw["prefill_assistant"]))

    return "".join(out)


def render_qwen4_jinja(
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    add_generation_prompt: bool = True,
    template_source: str | None = None,
    protect_data_controls: bool = False,
    **kwargs: Any,
) -> str:
    """Render `baffle_qwen4.jinja` via Jinja2 (falling back to `_render_qwen4_stdlib` when `jinja2` is absent)."""
    eff_msgs = _protect_data_controls_in_messages(messages) if protect_data_controls else messages
    eff_tools = _protect_any_strings(tools) if (protect_data_controls and tools) else tools
    clean_kw = dict(kwargs)
    if protect_data_controls:
        if isinstance(clean_kw.get("prefill_thinking"), str):
            clean_kw["prefill_thinking"] = _protect_data_controls_in_text(clean_kw["prefill_thinking"])
        if isinstance(clean_kw.get("prefill_assistant"), str):
            clean_kw["prefill_assistant"] = _protect_data_controls_in_text(clean_kw["prefill_assistant"])
        if isinstance(clean_kw.get("turn_lens"), str):
            clean_kw["turn_lens"] = _protect_data_controls_in_text(clean_kw["turn_lens"])

    try:
        import jinja2
        import jinja2.sandbox

        env = jinja2.sandbox.ImmutableSandboxedEnvironment(
            trim_blocks=False,
            lstrip_blocks=False,
            keep_trailing_newline=True,
        )
        tpl = env.from_string(template_source if template_source is not None else BAFFLE_QWEN4_TEMPLATE)
        return tpl.render(
            messages=eff_msgs,
            tools=eff_tools,
            add_generation_prompt=bool(add_generation_prompt),
            **clean_kw,
        )
    except ImportError:
        return _render_qwen4_stdlib(
            eff_msgs,
            tools=eff_tools,
            add_generation_prompt=bool(add_generation_prompt),
            **clean_kw,
        )


def encode_qwen4_jinja_to_token_ids(
    rendered: str,
    tokenize_segment_fn: Callable[..., list[int]],
) -> list[int]:
    """Compile a `_protect_data_controls`-escaped `baffle_qwen4.jinja` string into exact Qwen4 token IDs.

    Protocol scaffolding chunks (`<|im_start|>role\n`, `<|im_end|>\n`, `<think>`, `</think>`, `<tool_call>\n`,
    `</tool_call>`) are encoded with `allow_special=True`, while unescaped message data spans are encoded with
    `allow_special=False` (`disallowed_special=()`), reproducing `Qwen4ChatEncoder.render_tokens()` 100%!
    """
    if not rendered:
        return []
    out_ids: list[int] = []
    for piece in _SCAFFOLD_SPLIT_RE.split(rendered):
        if not piece:
            continue
        if piece in _SCAFFOLD_SET:
            out_ids.extend(int(t) for t in tokenize_segment_fn(piece, allow_special=True))
        else:
            plain = _unprotect_data_controls_in_text(piece)
            if plain:
                out_ids.extend(int(t) for t in tokenize_segment_fn(plain, allow_special=False))
    return out_ids


def render_and_encode_qwen4_prompt(
    messages: list[dict[str, Any]],
    tokenize_segment_fn: Callable[..., list[int]],
    *,
    tools: list[dict[str, Any]] | None = None,
    add_generation_prompt: bool = True,
    continue_final_message: bool = False,
    template_source: str | None = None,
    **kwargs: Any,
) -> list[int]:
    eff_msgs = [dict(m) for m in messages if isinstance(m, dict)]
    eff_add_gen = bool(add_generation_prompt) and not bool(continue_final_message)
    if continue_final_message and eff_msgs and eff_msgs[-1].get("role") == "assistant":
        eff_msgs[-1] = {**eff_msgs[-1], "wo_eos": True}
    rendered = render_qwen4_jinja(
        eff_msgs,
        tools=tools,
        add_generation_prompt=eff_add_gen,
        template_source=template_source,
        protect_data_controls=True,
        **kwargs,
    )
    return encode_qwen4_jinja_to_token_ids(rendered, tokenize_segment_fn)


def register_baffle_qwen4_vllm_renderer() -> bool:
    """Register `tokenizer_mode="baffle_qwen4"` + `renderer_mode="baffle_qwen4"` in vLLM's registries."""
    try:
        from vllm.renderers.qwen4 import Qwen4Renderer
        from vllm.renderers.registry import RENDERER_REGISTRY
        from vllm.tokenizers.hf import CachedHfTokenizer
        from vllm.tokenizers.registry import TokenizerRegistry
    except Exception:
        return False

    def _baffle_qwen4_apply_chat_template(
        self: Any,
        conversation: Any,
        tools: list[dict[str, Any]] | None = None,
        add_generation_prompt: bool = True,
        tokenize: bool = False,
        padding: Any = False,
        truncation: bool = False,
        max_length: int | None = None,
        return_tensors: Any = None,
        return_dict: bool = False,
        continue_final_message: bool = False,
        chat_template: str | None = None,
        **kwargs: Any,
    ) -> Any:
        is_batched = bool(
            isinstance(conversation, (list, tuple))
            and conversation
            and isinstance(conversation[0], (list, tuple))
        )
        conv_list = list(conversation) if is_batched else [conversation]
        eff_add_gen = bool(add_generation_prompt) and not bool(continue_final_message)

        if not tokenize:
            rendered_batches: list[str] = []
            for msgs in conv_list:
                eff_m = [dict(m) for m in msgs if isinstance(m, dict)]
                if continue_final_message and eff_m and eff_m[-1].get("role") == "assistant":
                    eff_m[-1] = {**eff_m[-1], "wo_eos": True}
                rendered_batches.append(
                    render_qwen4_jinja(
                        eff_m,
                        tools=tools,
                        add_generation_prompt=eff_add_gen,
                        template_source=chat_template,
                        protect_data_controls=False,
                        **kwargs,
                    )
                )
            return rendered_batches if is_batched else rendered_batches[0]

        tok_seg = getattr(self, "tokenize_segment", None)
        if not callable(tok_seg):
            def _fallback_seg(txt: str, *, allow_special: bool = False) -> list[int]:
                return list(self.encode(txt, add_special_tokens=allow_special))
            tok_seg = _fallback_seg

        encoded_batches = [
            render_and_encode_qwen4_prompt(
                list(msgs),
                tok_seg,
                tools=tools,
                add_generation_prompt=add_generation_prompt,
                continue_final_message=continue_final_message,
                template_source=chat_template,
                **kwargs,
            )
            for msgs in conv_list
        ]
        fmt_fn = getattr(self, "_format_chat_token_output", None)
        if callable(fmt_fn):
            return fmt_fn(
                encoded_batches,
                is_batched=is_batched,
                padding=padding,
                truncation=truncation,
                max_length=max_length,
                return_tensors=return_tensors,
                return_dict=return_dict,
            )
        if truncation and isinstance(max_length, int) and max_length > 0:
            encoded_batches = [ids[:max_length] for ids in encoded_batches]
        return encoded_batches if is_batched else encoded_batches[0]

    class BaffleQwen4Tokenizer(CachedHfTokenizer):
        @classmethod
        def from_pretrained(cls, path_or_repo_id: str | Path, *args: Any, **kwargs: Any) -> Any:
            kwargs["trust_remote_code"] = True
            tok = super().from_pretrained(path_or_repo_id, *args, **kwargs)
            orig_cls = tok.__class__
            if not getattr(orig_cls, "_baffle_qwen4_patched", False):
                class _PatchedQwen4Tokenizer(orig_cls):  # type: ignore[valid-type, misc]
                    _baffle_qwen4_patched = True
                    apply_chat_template = _baffle_qwen4_apply_chat_template
                _PatchedQwen4Tokenizer.__name__ = f"Baffle{orig_cls.__name__}"
                tok.__class__ = _PatchedQwen4Tokenizer
            return tok

    class BaffleQwen4Renderer(Qwen4Renderer):
        def _apply_chat_template(self, conversation: Any, params: Any) -> list[int]:
            tokenizer = self.get_tokenizer()
            kwargs = dict(params.get_apply_chat_template_kwargs())
            tpl_override = kwargs.pop("chat_template", None)
            cont_final = bool(
                kwargs.pop("continue_final_message", False)
                or getattr(params, "continue_final_message", False)
            )
            # Preserve `prefill_thinking` when `thinking=False` was set solely for `Qwen4Parser` state alignment!
            if "thinking" in kwargs:
                th_val = kwargs.pop("thinking")
                if not kwargs.get("prefill_thinking") and "enable_thinking" not in kwargs:
                    kwargs["enable_thinking"] = th_val
            if kwargs.get("reasoning_effort") == "none":
                kwargs["reasoning_effort"] = "off"
            tools = kwargs.pop("tools", None)
            kwargs.pop("return_dict", None)
            kwargs.pop("tokenize", None)
            add_gen = bool(kwargs.pop("add_generation_prompt", True))
            return list(
                tokenizer.apply_chat_template(
                    conversation,
                    tools=tools,
                    add_generation_prompt=add_gen,
                    continue_final_message=cont_final,
                    chat_template=tpl_override,
                    tokenize=True,
                    return_dict=False,
                    **kwargs,
                )
            )

    sys_mod = __name__
    globals()["BaffleQwen4Tokenizer"] = BaffleQwen4Tokenizer
    globals()["BaffleQwen4Renderer"] = BaffleQwen4Renderer
    TokenizerRegistry.tokenizers["baffle_qwen4"] = (sys_mod, "BaffleQwen4Tokenizer")
    RENDERER_REGISTRY.renderers["baffle_qwen4"] = (sys_mod, "BaffleQwen4Renderer")
    return True


def install_qwen4_sitecustomize_hook(site_dir: Path = Path("/tmp/baffle_qwen4_site")) -> Path:
    site_dir.mkdir(parents=True, exist_ok=True)
    hook_code = (
        "import os\n"
        "if os.environ.get('BAFFLE_ENABLE_QWEN4_RENDERER') == '1':\n"
        "    try:\n"
        "        from baffle_modal.qwen4_template import register_baffle_qwen4_vllm_renderer\n"
        "        register_baffle_qwen4_vllm_renderer()\n"
        "    except Exception:\n"
        "        pass\n"
    )
    (site_dir / "sitecustomize.py").write_text(hook_code, encoding="utf-8")
    return site_dir
