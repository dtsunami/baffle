"""Pure-Python Modal-safe export of `baffle_deepseek_v41.jinja` (`baffle_modal/deepseek_v41_template.py`).

CRITICAL FOR MODAL CONTAINERS:
Modal's `.add_local_python_source("baffle_modal")` mounts ONLY `.py` module files into `/root/baffle_modal`
inside remote GPU/CPU containers — non-`.py` data files (`*.jinja`, `*.json`) are excluded unless
`add_local_dir(..., copy=True)` is used (which invalidates and rebuilds multi-GB vLLM/Unsloth image layers!).
Keeping `BAFFLE_DEEPSEEK_V41_TEMPLATE` as a pure Python raw-string constant guarantees instant zero-rebuild
Modal mounts across `ephemeral_vllm.py`, `forge_distill.py`, and `forge_trainer.py`, while `PC-1` asserts
byte-for-byte equality with `baffle_modal/templates/baffle_deepseek_v41.jinja`.
"""

from __future__ import annotations

BAFFLE_DEEPSEEK_V41_TEMPLATE = r'''{#- Baffle Agentic DeepSeek-V4.1-Flash-1214 Chat Template (`baffle_deepseek_v41.jinja`).
    Upgraded from `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`encoding/encoding.py`) for Baffle & Davai:

    1. KV-Prefix-Invariant Harness Header (`<harness_mode ... />`):
       Synthesizes `<harness_mode ops="..." tx="..." engineer="..." agentic="..." />` at the top of
       `<｜System｜>` from `enable_ops`, `enable_tx`, `enable_engineer`, and `agentic_mode` kwargs
       (or auto-detects them from the system prompt when omitted).

    2. Tail-Only `<turn_mode>` Diversification via `<｜latest_reminder｜>` (`tail_turn_mode=true`):
       Stock `1214` embeds `Reasoning Effort: <budget>` at Token 0 of `<｜System｜>`, which busts
       PagedAttention block-0 prefix cache hashes whenever parallel boost streams sweep different
       `reasoning_effort` values! When `tail_turn_mode=true` (or `turn_role` / `turn_lens` is passed),
       the system header stays 100% invariant across all 16-128 streams and `<turn_mode ... />` is
       emitted inside `<｜latest_reminder｜>` right before the live `<｜Assistant｜>` boundary (99.9% KV hit!).

    3. Observation-Aware `last_human_user` Episode CoT Retention:
       Stock `1214` advances `state.last_user` on EVERY `role == "user"` text turn, mistakenly treating
       in-band `bf_results` / `da_results` harness observations as brand-new human prompts and wiping
       Turn-1..k `reasoning_content` mid-episode! Here, `is_harness_obs` recognizes `bf_results` / `da_results`
       observation turns so intra-episode `<think>` stays intact across tool loops and auto-prunes cleanly
       the moment the next real human prompt arrives.

    4. Zero `<｜DSML｜>` Schema Bloat When `eff_ops` Is Active + Native Asymmetric Continuation:
       Suppresses the ~1,000-token DSML XML preamble when `eff_ops=true` (unless `allow_dsml=true`),
       and supports both `wo_eos=true` assistant messages and `prefill_thinking` / `prefill_assistant` kwargs. -#}
{%- set IMG = "<｜deepseek_image｜>" -%}
{%- set DSML = "｜DSML｜" -%}

{#- ── A. Resolve Thinking Mode & Continuous Reasoning Effort Budget (1..100) ── -#}
{%- if thinking_mode is not defined -%}
    {%- if thinking is defined and thinking is not none -%}
        {%- set thinking_mode = "thinking" if thinking else "chat" -%}
    {%- elif enable_thinking is defined and enable_thinking is not none -%}
        {%- set thinking_mode = "thinking" if enable_thinking else "chat" -%}
    {%- else -%}
        {%- set thinking_mode = "chat" if (reasoning_effort is defined and reasoning_effort in ["none", "0", 0]) else "thinking" -%}
    {%- endif -%}
{%- endif -%}
{%- if thinking_mode not in ["chat", "thinking"] -%}
    {{- raise_exception("Invalid thinking_mode `" ~ thinking_mode ~ "`, should be \"chat\" or \"thinking\"") -}}
{%- endif -%}
{%- if drop_thinking is not defined -%}{%- set drop_thinking = true -%}{%- endif -%}
{%- if add_generation_prompt is not defined -%}{%- set add_generation_prompt = false -%}{%- endif -%}
{%- if tools is not defined -%}{%- set tools = none -%}{%- endif -%}
{%- if allow_dsml is not defined -%}{%- set allow_dsml = false -%}{%- endif -%}

{%- if reasoning_effort is not defined or reasoning_effort is none -%}{%- set reasoning_effort = "low" -%}{%- endif -%}
{%- set effort_map = {"none": 0, "0": 0, "minimal": 20, "low": 50, "medium": 75, "high": 75, "xhigh": 85, "max": 100} -%}
{%- if reasoning_effort is string and reasoning_effort in effort_map -%}
    {%- set budget = effort_map[reasoning_effort] -%}
{%- elif reasoning_effort is string and reasoning_effort.isdigit() and 0 <= (reasoning_effort | int) <= 100 -%}
    {%- set budget = reasoning_effort | int -%}
{%- elif reasoning_effort is integer and 0 <= reasoning_effort <= 100 -%}
    {%- set budget = reasoning_effort -%}
{%- else -%}
    {{- raise_exception("Invalid reasoning effort: " ~ reasoning_effort ~ ", should be int within [0,100] or none/minimal/low/medium/high/xhigh/max") -}}
{%- endif -%}
{%- if budget == 0 and enable_thinking is not defined and thinking is not defined -%}
    {%- set thinking_mode = "chat" -%}
{%- endif -%}

{#- ── B. Resolve Baffle / Davai `<harness_mode>` & Tail `<turn_mode>` Switches ── -#}
{%- set has_leading_sys = (messages | length > 0) and (messages[0].get("role") == "system") -%}
{%- set raw_sys_0 = (messages[0].get("content") or "") if (has_leading_sys and messages[0].get("content") is string) else "" -%}

{%- if enable_ops is defined and enable_ops is not none -%}
    {%- set eff_ops = true if enable_ops else false -%}
{%- elif enable_da_ops is defined and enable_da_ops is not none -%}
    {%- set eff_ops = true if enable_da_ops else false -%}
{%- elif enable_bf_ops is defined and enable_bf_ops is not none -%}
    {%- set eff_ops = true if enable_bf_ops else false -%}
{%- elif ops_mode is defined and ops_mode is not none -%}
    {%- set eff_ops = false if ops_mode in ["none", "off", "false", ""] else true -%}
{%- elif "# The da_ops protocol" in raw_sys_0 or "# The bf_ops protocol" in raw_sys_0 or "```da_ops" in raw_sys_0 or "```bf_ops" in raw_sys_0 or "```fb_ops" in raw_sys_0 -%}
    {%- set eff_ops = true -%}
{%- else -%}
    {%- set eff_ops = false -%}
{%- endif -%}

{%- if enable_tx is defined and enable_tx is not none -%}
    {%- set eff_tx = true if enable_tx else false -%}
{%- elif code_mode is defined and code_mode is not none -%}
    {%- set eff_tx = true if code_mode else false -%}
{%- elif "Code Mode (`tx` op" in raw_sys_0 -%}
    {%- set eff_tx = true -%}
{%- else -%}
    {%- set eff_tx = false -%}
{%- endif -%}

{%- if enable_engineer is defined and enable_engineer is not none -%}
    {%- set eff_eng = true if enable_engineer else false -%}
{%- elif engineer_mode is defined and engineer_mode is not none -%}
    {%- set eff_eng = true if engineer_mode else false -%}
{%- elif enable_next_steps is defined and enable_next_steps is not none -%}
    {%- set eff_eng = true if enable_next_steps else false -%}
{%- else -%}
    {%- set eff_eng = true if ("Engineer mode:" in raw_sys_0 or "Next Steps" in raw_sys_0) else false -%}
{%- endif -%}

{%- set eff_agentic = agentic_mode if (agentic_mode is defined and agentic_mode) else "" -%}
{%- set any_harness_kw = (enable_ops is defined) or (enable_da_ops is defined) or (enable_bf_ops is defined) or (ops_mode is defined) or (enable_tx is defined) or (code_mode is defined) or (enable_engineer is defined) or (engineer_mode is defined) or (enable_next_steps is defined) or (eff_agentic != "") -%}
{%- set emit_harness_tag = any_harness_kw or eff_ops or eff_tx or eff_eng -%}

{%- set eff_turn_role = turn_role if (turn_role is defined and turn_role) else "" -%}
{%- set eff_turn_lens = turn_lens if (turn_lens is defined and turn_lens) else "" -%}
{%- set use_tail_turn_mode = (tail_turn_mode is defined and tail_turn_mode) or (eff_turn_role != "") or (eff_turn_lens != "") or (eff_agentic in ["boost", "shard"]) -%}

{#- ── C. Content & Optional DSML Tool Macros ── -#}
{%- macro joined_text(blocks) -%}
    {%- set jt = namespace(parts=[]) -%}
    {%- for b in blocks -%}
        {%- if b.type == "text" -%}
            {%- if IMG in (b.text or "") -%}{{- raise_exception("Text block contains image placeholder " ~ IMG ~ ". Images should be separate content blocks.") -}}{%- endif -%}
            {%- set jt.parts = jt.parts + [b.text or ""] -%}
        {%- elif b.type in ["image", "image_url"] -%}
            {%- set jt.parts = jt.parts + [IMG] -%}
        {%- endif -%}
    {%- endfor -%}
    {{- jt.parts | join("\n\n") -}}
{%- endmacro -%}

{%- macro is_baffle_obs_text(txt) -%}
    {%- set s = (txt or "") | trim -%}
    {%- if ("```bf_results" in s) or ("```da_results" in s) or ("```fb_results" in s) or s.startswith("Results of your da_ops batch") or s.startswith("Results of your bf_ops batch") -%}
        {{- "1" -}}
    {%- else -%}
        {{- "" -}}
    {%- endif -%}
{%- endmacro -%}

{%- macro qualified_name(name, ns) -%}
    {%- if ns is mapping -%}{%- set ns = ns.name -%}{%- endif -%}
    {%- set parts = name.split("::", 1) -%}
    {%- if parts | length == 2 -%}
        {%- if ns is not none and ns != parts[0] -%}{{- raise_exception("Conflicting tool namespaces: " ~ ns ~ " != " ~ parts[0]) -}}{%- endif -%}
        {%- set ns = parts[0] -%}
        {%- set name = parts[1] -%}
    {%- endif -%}
    {%- if "::" in name -%}{{- raise_exception("Tool name must not contain '::': " ~ name) -}}{%- endif -%}
    {%- if ns is not none and "::" in ns -%}{{- raise_exception("Tool namespace must not contain '::': " ~ ns) -}}{%- endif -%}
    {{- name if ns is none else ns ~ "::" ~ name -}}
{%- endmacro -%}

{%- macro render_tools(tool_list) -%}
    {%- set ts = namespace(schemas=[]) -%}
    {%- for tool in tool_list -%}
        {%- set fn = tool.function if tool.function is defined else tool -%}
        {%- set ns = tool.namespace if tool.namespace is defined and tool.namespace is not none else fn.get("namespace") -%}
        {%- set schema = namespace(d={}) -%}
        {%- for k, v in fn.items() if k != "namespace" -%}{%- set schema.d = dict(schema.d, **{k: v}) -%}{%- endfor -%}
        {%- set schema.d = dict(schema.d, name=qualified_name(fn.name, ns)) -%}
        {%- if ns is mapping and ns.description -%}
            {%- set schema.d = dict(schema.d, description=ns.description ~ "\n" ~ (fn.description or "")) -%}
        {%- endif -%}
        {%- set ts.schemas = ts.schemas + [schema.d | tojson] -%}
    {%- endfor -%}
    {{- "## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<｜DSML｜ calls>\" block like the following:\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"$TOOL_NAME\">\n<｜DSML｜ parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n...\n</｜DSML｜ invoke>\n</｜DSML｜ calls>\n\n### Available Tool Schemas\n\n" -}}
    {{- ts.schemas | join("\n") -}}
    {{- "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n" -}}
{%- endmacro -%}

{#- ── 1. Normalize & Merge Tool Results / Consecutive User Blocks ── -#}
{%- set mns = namespace(list=[]) -%}
{%- for msg in messages -%}
    {%- set content = msg.get("content") -%}
    {%- if msg.role == "user" and msg.get("content_blocks") is not none -%}
        {%- set content = msg.content_blocks -%}
    {%- elif msg.role == "tool" and msg.get("content_blocks") and content is not string -%}
        {%- set content = msg.content_blocks -%}
    {%- endif -%}
    {%- set is_blocks = content is iterable and content is not string and content is not mapping -%}
    {%- if content is string and IMG in content -%}
        {{- raise_exception("Message content contains image special token " ~ IMG ~ ". Images should be provided as image content blocks.") -}}
    {%- endif -%}
    {%- set rc = msg.reasoning_content if msg.get("reasoning_content") is not none else msg.get("thinking") -%}
    {%- if rc is string and IMG in rc -%}
        {{- raise_exception("reasoning_content contains image special token " ~ IMG) -}}
    {%- endif -%}
    {%- set prev = mns.list[-1] if mns.list else none -%}
    {%- if msg.role == "tool" -%}
        {%- set tblock = {"type": "tool_result", "tool_use_id": msg.get("tool_call_id", ""), "content": content if is_blocks else (content or "")} -%}
        {%- if prev is not none and prev.role == "user" -%}
            {%- set mns.list = mns.list[:-1] + [dict(prev, content_blocks=prev.content_blocks + [tblock])] -%}
        {%- else -%}
            {%- set mns.list = mns.list + [{"role": "user", "content_blocks": [tblock]}] -%}
        {%- endif -%}
    {%- elif msg.role == "user" -%}
        {%- set blocks = content if is_blocks else [{"type": "text", "text": content or ""}] -%}
        {%- if prev is not none and prev.role == "user" and prev.get("task") is none -%}
            {%- set mns.list = mns.list[:-1] + [dict(prev, content_blocks=prev.content_blocks + blocks)] -%}
        {%- else -%}
            {%- set mns.list = mns.list + [dict(msg, content_blocks=blocks)] -%}
        {%- endif -%}
    {%- else -%}
        {%- set mns.list = mns.list + [msg] -%}
    {%- endif -%}
{%- endfor -%}

{#- Synthesize or attach leading system message when `<harness_mode>` or DSML tools are active -#}
{%- set effective_tools = tools if (tools and (allow_dsml or not eff_ops)) else none -%}
{%- if effective_tools or (emit_harness_tag and not (mns.list and mns.list[0].role == "system")) -%}
    {%- if mns.list and mns.list[0].role == "system" -%}
        {%- if effective_tools and not mns.list[0].get("tools") -%}
            {%- set mns.list = [dict(mns.list[0], tools=effective_tools)] + mns.list[1:] -%}
        {%- endif -%}
    {%- else -%}
        {%- set mns.list = [{"role": "system", "content": "", "tools": effective_tools}] + mns.list -%}
    {%- endif -%}
{%- endif -%}

{#- ── 2. Reorder Tool Results & Append Tail `<turn_mode>` Latest Reminder if Active ── -#}
{%- set sns = namespace(list=[], ids=[]) -%}
{%- for m in mns.list -%}
    {%- if m.role == "assistant" and m.get("tool_calls") -%}
        {%- set sns.ids = [] -%}
        {%- for tc in m.tool_calls -%}
            {%- set sns.ids = sns.ids + [tc.get("id") or tc.get("function", {}).get("id", "")] -%}
        {%- endfor -%}
        {%- set sns.list = sns.list + [m] -%}
    {%- elif m.role == "user" and m.content_blocks -%}
        {%- set tb = namespace(blocks=[]) -%}
        {%- for b in m.content_blocks if b.type == "tool_result" -%}
            {%- set order = namespace(idx=0) -%}
            {%- for tc_id in sns.ids -%}
                {%- if tc_id and tc_id == b.get("tool_use_id", "") -%}{%- set order.idx = loop.index0 -%}{%- endif -%}
            {%- endfor -%}
            {%- set tb.blocks = tb.blocks + [dict(b, _order=order.idx)] -%}
        {%- endfor -%}
        {%- if tb.blocks | length > 1 -%}
            {%- set sorted_blocks = tb.blocks | sort(attribute="_order") -%}
            {%- set rb = namespace(blocks=[], i=0) -%}
            {%- for b in m.content_blocks -%}
                {%- if b.type == "tool_result" -%}
                    {%- set rb.blocks = rb.blocks + [sorted_blocks[rb.i]] -%}
                    {%- set rb.i = rb.i + 1 -%}
                {%- else -%}
                    {%- set rb.blocks = rb.blocks + [b] -%}
                {%- endif -%}
            {%- endfor -%}
            {%- set sns.list = sns.list + [dict(m, content_blocks=rb.blocks)] -%}
        {%- else -%}
            {%- set sns.list = sns.list + [m] -%}
        {%- endif -%}
    {%- else -%}
        {%- set sns.list = sns.list + [m] -%}
    {%- endif -%}
{%- endfor -%}

{#- Support explicit `prefill_thinking` / `prefill_assistant` kwargs via asymmetric `wo_eos=true` tail -#}
{%- set pf_think = prefill_thinking if (prefill_thinking is defined and prefill_thinking) else "" -%}
{%- set pf_asst = prefill_assistant if (prefill_assistant is defined and prefill_assistant) else "" -%}
{%- set has_kw_prefill = (pf_think != "") or (pf_asst != "") -%}

{%- if use_tail_turn_mode and sns.list -%}
    {%- set tm_role = eff_turn_role if eff_turn_role else "candidate" -%}
    {%- set tm_tag = '<turn_mode effort="' ~ budget ~ '" role="' ~ tm_role ~ '"' ~ (' lens="' ~ eff_turn_lens ~ '"' if eff_turn_lens else '') ~ ' />' -%}
    {%- if (add_generation_prompt or has_kw_prefill) and sns.list[-1].role != "latest_reminder" -%}
        {%- set sns.list = sns.list + [{"role": "latest_reminder", "content": tm_tag}] -%}
    {%- elif (not add_generation_prompt) and (not has_kw_prefill) and sns.list[-1].role == "assistant" and (sns.list | length < 2 or sns.list[-2].role != "latest_reminder") -%}
        {#- SFT parity: place `<｜latest_reminder｜><turn_mode ... />` right before the target assistant turn so SFT matches inference byte-for-byte! -#}
        {%- set sns.list = sns.list[:-1] + [{"role": "latest_reminder", "content": tm_tag}, sns.list[-1]] -%}
    {%- endif -%}
{%- endif -%}

{%- set pf_cont_think = (continue_thinking is defined and continue_thinking) and (pf_think != "") and (pf_asst == "") -%}
{%- if has_kw_prefill -%}
    {%- set sns.list = sns.list + [{"role": "assistant", "reasoning_content": pf_think, "content": pf_asst, "wo_eos": true, "open_thinking": pf_cont_think}] -%}
    {%- set add_generation_prompt = false -%}
{%- endif -%}

{%- set msgs = sns.list -%}

{#- ── 3. Observation-Aware `last_user` Episode Boundary Detection ──
    `bf_results` / `da_results` user messages are tool observations (`is_baffle_obs_text == "1"`),
    NOT new human requests — they MUST NOT advance `state.last_user` or strip intra-episode CoT! -#}
{%- set state = namespace(last_user=-1, has_tools=false) -%}
{%- for m in msgs -%}
    {%- set starts_turn = (m.role == "system" and loop.index0 > 0) -%}
    {%- if m.role == "user" -%}
        {%- set turn = namespace(found=not m.content_blocks) -%}
        {%- for b in m.content_blocks or [] -%}
            {%- if b.type in ["image", "image_url"] -%}
                {%- set turn.found = true -%}
            {%- elif b.type == "text" and is_baffle_obs_text(b.text or "") != "1" -%}
                {%- set turn.found = true -%}
            {%- endif -%}
        {%- endfor -%}
        {%- set starts_turn = turn.found -%}
    {%- endif -%}
    {%- if starts_turn -%}{%- set state.last_user = loop.index0 -%}{%- endif -%}
    {%- if m.get("tools") and (allow_dsml or not eff_ops) -%}{%- set state.has_tools = true -%}{%- endif -%}
{%- endfor -%}
{%- set effective_drop = drop_thinking and not state.has_tools -%}
{%- set is_thinking = thinking_mode == "thinking" -%}
{#- Under `use_tail_turn_mode`, `enable_thinking` / `reasoning_effort` govern ONLY the live final turn so
    `:nocot` scouts (`enable_thinking=false`) and `:think` workhorses (`enable_thinking=true`) share 100%
    byte-identical historical KV blocks across the entire active episode! -#}
{%- set hist_thinking = true if use_tail_turn_mode else is_thinking -%}
{%- set total_msgs = msgs | length -%}

{{- "<｜begin▁of▁sentence｜>" -}}
{#- ── 4. Render Full Token Stream ── -#}
{%- for m in msgs -%}
    {%- set idx = loop.index0 -%}
    {%- set content = m.get("content") -%}
    {%- if m.role != "user" and content is not string and m.get("content_blocks") -%}{%- set content = m.content_blocks -%}{%- endif -%}
    {%- if content is iterable and content is not string and content is not mapping -%}{%- set content = joined_text(content) -%}{%- endif -%}

    {%- if idx == 0 -%}
        {%- if (is_thinking and not use_tail_turn_mode) or m.role == "system" -%}{{- "<｜System｜>" -}}{%- endif -%}
        {%- if is_thinking and not use_tail_turn_mode -%}
            {{- "Reasoning Effort: " ~ (budget if budget >= 1 else 50) ~ " (range 1-100, the higher the value, the more thorough the reasoning)\n\n" -}}
        {%- endif -%}
    {%- endif -%}

    {%- if m.role == "system" -%}
        {%- if idx > 0 -%}{{- "<｜System｜>" -}}{%- endif -%}
        {%- set sys_body = content or "" -%}
        {%- if idx == 0 and emit_harness_tag and "<harness_mode " not in sys_body -%}
            {%- set hm_agentic = ' agentic="' ~ eff_agentic ~ '"' if eff_agentic else '' -%}
            {{- '<harness_mode ops="' ~ ('enabled' if eff_ops else 'disabled') ~ '" tx="' ~ ('enabled' if eff_tx else 'disabled') ~ '" engineer="' ~ ('enabled' if eff_eng else 'disabled') ~ '"' ~ hm_agentic ~ ' />' -}}
            {%- if eff_ops and "# The da_ops protocol" not in sys_body and "# The bf_ops protocol" not in sys_body and "```da_ops" not in sys_body and "```bf_ops" not in sys_body and "```fb_ops" not in sys_body -%}
                {{- '\nExpress actions as at most ONE ```bf_ops (or ```da_ops alias) fenced block `{"ops": [...]}`. Reference multi-line strings as `"@NAME"` with `--baffle:NAME--` ... `--baffle:end--` (or `--davai:NAME--` ... `--davai:end--`) payload blocks, and preserve `@vault:*` and `@sym:*` sentinels verbatim.' -}}
            {%- endif -%}
            {%- if eff_tx and "Code Mode (`tx` op" not in sys_body -%}
                {{- '\n## Code Mode (`tx` op — enabled)\nFor multi-file queries, bulk exploration, or cross-file refactors, emit `{"op": "tx", "description": "...", "code": "@1"}` inside ```bf_ops (or ```da_ops). `code` runs synchronously in a sealed Copy-on-Write JS sandbox (`read`, `exists`, `list`, `glob`, `grep`, `write`, `replace`, `remove`, `move`, `fileset`, `state`, `preview`, `log` — no `await`, `require`, `import`, or `process`) and must return a compact summary rather than raw full files.' -}}
            {%- endif -%}
            {%- if eff_eng and "Engineer mode:" not in sys_body -%}
                {{- '\nEngineer mode: be concise and direct. When concluding an engineering edit, CLI/config change, build, or operational workflow, end with a `Next Steps` fenced shell block showing exact copy-pasteable operator runargs and key flag options.' -}}
            {%- endif -%}
            {%- if sys_body -%}{{- "\n\n" ~ sys_body -}}{%- endif -%}
        {%- else -%}
            {{- sys_body -}}
        {%- endif -%}
        {%- if m.get("tools") and (allow_dsml or not eff_ops) -%}{{- "\n\n" ~ render_tools(m.tools) -}}{%- endif -%}
        {%- if m.get("response_format") -%}
            {{- "\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n" ~ (m.response_format | tojson) -}}
        {%- endif -%}

    {%- elif m.role == "user" -%}
        {{- "<｜User｜>" -}}
        {%- set up = namespace(parts=[]) -%}
        {%- for b in m.content_blocks -%}
            {%- if b.type == "text" -%}
                {%- if IMG in (b.text or "") -%}{{- raise_exception("Text block contains image placeholder " ~ IMG ~ ". Images should be separate content blocks.") -}}{%- endif -%}
                {%- set up.parts = up.parts + [b.text or ""] -%}
            {%- elif b.type in ["image", "image_url"] -%}
                {%- set up.parts = up.parts + [IMG] -%}
            {%- elif b.type == "tool_result" -%}
                {%- set tc = b.get("content", "") -%}
                {%- if tc is iterable and tc is not string and tc is not mapping -%}
                    {%- set sub = namespace(parts=[]) -%}
                    {%- for s in tc -%}
                        {%- if s.type == "text" -%}
                            {%- if IMG in (s.get("text") or "") -%}{{- raise_exception("Text block contains image placeholder " ~ IMG ~ ". Images should be separate content blocks.") -}}{%- endif -%}
                            {%- set sub.parts = sub.parts + [s.get("text") or ""] -%}
                        {%- elif s.type in ["image", "image_url"] -%}{%- set sub.parts = sub.parts + [IMG] -%}
                        {%- else -%}{%- set sub.parts = sub.parts + ["[Unsupported " ~ s.type ~ "]"] -%}
                        {%- endif -%}
                    {%- endfor -%}
                    {%- set tc = sub.parts | join("\n\n") -%}
                {%- endif -%}
                {%- set up.parts = up.parts + ["<tool_result>" ~ tc ~ "</tool_result>"] -%}
            {%- else -%}
                {%- set up.parts = up.parts + ["[Unsupported " ~ b.type ~ "]"] -%}
            {%- endif -%}
        {%- endfor -%}
        {{- up.parts | join("\n\n") -}}

    {%- elif m.role == "latest_reminder" -%}
        {{- "<｜latest_reminder｜>" ~ (content or "") -}}

    {%- elif m.role == "assistant" -%}
        {%- set prev_has_task = idx > 0 and msgs[idx - 1].get("task") is not none -%}
        {%- set is_live_asst = (not add_generation_prompt) and loop.last -%}
        {%- set asst_thinking = is_thinking if is_live_asst else hist_thinking -%}
        {%- if asst_thinking and not prev_has_task and (not effective_drop or idx > state.last_user) -%}
            {{- ((m.reasoning_content if m.get("reasoning_content") is not none else m.get("thinking")) or "") ~ ("" if m.get("open_thinking", false) else "</think>") -}}
        {%- endif -%}
        {{- content or "" -}}
        {%- if m.get("tool_calls") and (allow_dsml or not eff_ops) -%}
            {%- set tcs = namespace(lines=[]) -%}
            {%- for tc in m.tool_calls -%}
                {%- set fn = tc.function -%}
                {%- set params = namespace(lines=[]) -%}
                {%- if fn.arguments is string -%}{{- raise_exception("Tool call arguments must be a dict, not a JSON string") -}}{%- endif -%}
                {%- set args = fn.arguments if fn.arguments is mapping else {"arguments": fn.arguments} -%}
                {%- for k, v in args.items() -%}
                    {%- set params.lines = params.lines + ["<" ~ DSML ~ " parameter name=\"" ~ k ~ "\" string=\"" ~ ("true" if v is string else "false") ~ "\">" ~ (v if v is string else v | tojson) ~ "</" ~ DSML ~ " parameter>"] -%}
                {%- endfor -%}
                {%- set name = qualified_name(fn.name, tc.get("namespace") or fn.get("namespace")) -%}
                {%- set tcs.lines = tcs.lines + ["<" ~ DSML ~ " invoke name=\"" ~ name ~ "\">\n" ~ params.lines | join("\n") ~ "\n</" ~ DSML ~ " invoke>"] -%}
            {%- endfor -%}
            {{- "\n\n<" ~ DSML ~ " calls>\n" ~ tcs.lines | join("\n") ~ "\n</" ~ DSML ~ " calls>" -}}
        {%- endif -%}
        {%- if not m.get("wo_eos", false) -%}{{- "<｜end▁of▁sentence｜>" -}}{%- endif -%}

    {%- else -%}
        {{- raise_exception("Unknown role: " ~ m.role) -}}
    {%- endif -%}

    {#- Transition tokens, including `<｜latest_reminder｜> -> <｜Assistant｜><think|</think>`! -#}
    {%- if loop.last or msgs[idx + 1].role in ["assistant", "latest_reminder"] -%}
        {%- set next_is_reminder = (not loop.last) and (msgs[idx + 1].role == "latest_reminder") -%}
        {%- set is_live_trans = (add_generation_prompt and loop.last) or ((not add_generation_prompt) and (idx == total_msgs - 2) and (msgs[total_msgs - 1].role == "assistant")) -%}
        {%- set trans_thinking = is_thinking if is_live_trans else hist_thinking -%}
        {%- set task = m.get("task") -%}
        {%- if task is not none and not next_is_reminder -%}
            {%- set task_tokens = {"action": "<｜action｜>", "query": "<｜query｜>", "authority": "<｜authority｜>", "domain": "<｜domain｜>", "title": "<｜title｜>", "read_url": "<｜read_url｜>"} -%}
            {%- if task not in task_tokens -%}{{- raise_exception("Invalid task: '" ~ task ~ "'") -}}{%- endif -%}
            {%- if task == "action" -%}{{- "<｜Assistant｜>" ~ ("<think>" if trans_thinking else "</think>") -}}{%- endif -%}
            {{- task_tokens[task] -}}
        {%- elif not next_is_reminder and (m.role in ["user", "latest_reminder"] or (m.role == "system" and idx > 0)) and (add_generation_prompt or not loop.last) -%}
            {{- "<｜Assistant｜>" ~ ("<think>" if trans_thinking and (not effective_drop or idx >= state.last_user) else "</think>") -}}
        {%- endif -%}
    {%- endif -%}
{%- endfor -%}'''
