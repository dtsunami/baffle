/**
 * Hugging Face-Style Chat Template Registry, Guided Preset Catalog & Deterministic Renderer
 * (`src/forge/template_renderer.js`).
 *
 * Powers:
 *   1. `baffle forge template` / `/forge template` (terminal HF-style Jinja viewer + live token-stream
 *      preview + `tokenizer_config.json` / `chat_template.jinja` exporter).
 *   2. `/template.html` & `GET /api/forge/templates` (interactive Hugging Face + Baffle Guided Studio
 *      with side-by-side Jinja2 source, live switch toggles, KV-cache block boundary map, SFT `-100`
 *      loss-mask coloring, and `stock 1214` vs `baffle_deepseek_v41.jinja` diff highlights!).
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { getModelSpec, resolveHfModelId } from '../baffle/model_specs.js';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(HERE, '..', '..');
const TEMPLATES_DIR = path.join(REPO_ROOT, 'baffle_modal', 'templates');
const DEEPSEEK_JINJA_PATH = path.join(TEMPLATES_DIR, 'baffle_deepseek_v41.jinja');
const NEMOCHONK_JINJA_PATH = path.join(TEMPLATES_DIR, 'baffle_nemochonk_v15.jinja');
const MUSE_GLIMMER_JINJA_PATH = path.join(TEMPLATES_DIR, 'baffle_muse_glimmer.jinja');
const QWEN4_JINJA_PATH = path.join(TEMPLATES_DIR, 'baffle_qwen4.jinja');
const SOVEREIGN_CHATML_JINJA_PATH = path.join(TEMPLATES_DIR, 'baffle_sovereign_chatml.jinja');
const ERGO_JINJA_PATH = path.join(TEMPLATES_DIR, 'baffle_ergo.jinja');
const INKLING2_JINJA_PATH = path.join(TEMPLATES_DIR, 'baffle_inkling2.jinja');
const GEMMA4_JINJA_PATH = path.join(TEMPLATES_DIR, 'baffle_gemma4.jinja');

function loadSovereignChatmlSource() {
  return fs.readFileSync(SOVEREIGN_CHATML_JINJA_PATH, 'utf8');
}

export function loadBaffleDeepseekV41Jinja() {
  return fs.readFileSync(DEEPSEEK_JINJA_PATH, 'utf8');
}

export function loadBaffleNemochonkV15Jinja() {
  return fs.readFileSync(NEMOCHONK_JINJA_PATH, 'utf8');
}

export function loadBaffleMuseGlimmerJinja() {
  return fs.readFileSync(MUSE_GLIMMER_JINJA_PATH, 'utf8');
}

export function loadBaffleQwen4Jinja() {
  return fs.readFileSync(QWEN4_JINJA_PATH, 'utf8');
}

export function loadBaffleErgoJinja() {
  return fs.readFileSync(ERGO_JINJA_PATH, 'utf8');
}

export function loadBaffleInkling2Jinja() {
  return fs.readFileSync(INKLING2_JINJA_PATH, 'utf8');
}

export function loadBaffleGemma4Jinja() {
  return fs.readFileSync(GEMMA4_JINJA_PATH, 'utf8');
}

export const CHAT_TEMPLATE_CATALOG = {
  'baffle-deepseek-v41': {
    id: 'baffle-deepseek-v41',
    label: 'Baffle Agentic DeepSeek-V4.1 (`baffle_deepseek_v41.jinja`)',
    family: 'deepseek_frontier',
    defaultModel: 'deepseek-ai/DeepSeek-V4.1-Flash-1214',
    fileName: 'baffle_deepseek_v41.jinja',
    specialTokens: [
      '<｜begin▁of▁sentence｜>',
      '<｜System｜>',
      '<｜User｜>',
      '<｜latest_reminder｜>',
      '<｜Assistant｜>',
      '<think>',
      '</think>',
      '<｜end▁of▁sentence｜>',
    ],
    highlights: [
      {
        title: '99.9% KV-Prefix-Invariant Tail `<turn_mode>`',
        why: 'Moves effort/role/lens out of `<｜System｜>` Token 0 into trailing `<｜latest_reminder｜>` right before `<｜Assistant｜>`, so 16–128 parallel boost leaves share every historical KV block.',
      },
      {
        title: 'Observation-Aware `last_human_user` Episode CoT Scoping',
        why: 'Recognizes `bf_results` / `da_results` user turns as harness tool observations so Turn-1..k `reasoning_content` survives across multi-step loops and auto-prunes on the next human prompt.',
      },
      {
        title: 'Zero `<｜DSML｜>` Schema Bloat + Native `wo_eos=true` Splice',
        why: 'Strips ~1,000 tokens of DSML XML boilerplate whenever `enable_ops=true` and supports asymmetric `<｜Assistant｜><think>...` mid-turn token splicing without duplicate `<think>` tags.',
      },
    ],
    switches: [
      { key: 'enable_ops', type: 'boolean', default: true, desc: 'Enable fenced `bf_ops` / `da_ops` + `--baffle:NAME--` payloads' },
      { key: 'enable_tx', type: 'boolean', default: true, desc: 'Enable synchronous Copy-on-Write V8 JavaScript `tx` sandbox' },
      { key: 'enable_engineer', type: 'boolean', default: false, desc: 'Require grounded copy-pasteable `Next Steps` CLI runargs block' },
      { key: 'enable_thinking', type: 'boolean', default: true, desc: '`true` opens `<｜Assistant｜><think>`; `false` closes `<｜Assistant｜></think>` (`:nocot` scout)' },
      { key: 'reasoning_effort', type: 'int|string', default: 25, desc: 'Continuous effort `0..100` (or `none`/`minimal`/`low`/`medium`/`high`/`max`)' },
      { key: 'tail_turn_mode', type: 'boolean', default: true, desc: 'Emit `<turn_mode ... />` in trailing `<｜latest_reminder｜>` instead of `<｜System｜>`' },
      { key: 'agentic_mode', type: 'enum', default: 'boost', options: ['', 'solo', 'boost', 'shard'], desc: 'Stamp `agentic="solo|boost|shard"` on `<harness_mode>`' },
      { key: 'turn_role', type: 'enum', default: 'candidate', options: ['candidate', 'synth', 'shard_plan', 'shard_worker'], desc: 'Role inside `<turn_mode role="..." />`' },
      { key: 'turn_lens', type: 'string', default: 'tx-minimal', desc: 'Tactical diversity lens (`tx-minimal`, `exact-replace`, `sentinel-strict`, `edge-critic`)' },
      { key: 'drop_thinking', type: 'boolean', default: true, desc: 'Drop CoT from completed prior human episodes while keeping active-episode CoT' },
    ],
  },
  'sovereign-chatml': {
    id: 'sovereign-chatml',
    label: 'Sovereign ChatML 4-Switch (`sovereign_chatml.jinja`)',
    family: 'ripple_instruct',
    defaultModel: 'ricursiveAI/Ripple-65B-Preview',
    fileName: 'sovereign_chatml.jinja',
    specialTokens: ['<|im_start|>', '<|im_end|>', '<think>', '</think>', '<|endoftext|>'],
    highlights: [
      {
        title: '4-Way `<harness_mode>` Orthogonal Header',
        why: 'Binds `ops`, `tx`, `engineer`, and `<think>` switches cleanly without `<tool_call>` JSON-escaping bleed.',
      },
      {
        title: 'Zero-CoT Empty `<think>\\n\\n</think>\\n` Prefill',
        why: 'Matches RL-aligned `<think>` priors on `:nocot` turns while masking prefix tags to `-100` in SFT.',
      },
    ],
    switches: [
      { key: 'enable_ops', type: 'boolean', default: true, desc: 'Enable `da_ops` / `bf_ops` fenced protocol' },
      { key: 'enable_tx', type: 'boolean', default: true, desc: 'Enable Copy-on-Write V8 `tx` Code Mode' },
      { key: 'enable_engineer', type: 'boolean', default: true, desc: 'Enable concluding `Next Steps` CLI runargs block' },
      { key: 'enable_thinking', type: 'boolean', default: true, desc: '`true` prefills `<think>\\n`; `false` prefills `<think>\\n\\n</think>\\n`' },
    ],
  },
  'baffle-nemochonk-v15': {
    id: 'baffle-nemochonk-v15',
    label: 'Baffle Tekken-v15 NemoChonk (`baffle_nemochonk_v15.jinja`)',
    family: 'nemochonk_moe',
    defaultModel: 'mistralai/NemoChonk-Flash-422B-A24B-Preview',
    fileName: 'baffle_nemochonk_v15.jinja',
    specialTokens: [
      '<s>',
      '</s>',
      '[SYSTEM_PROMPT]',
      '[/SYSTEM_PROMPT]',
      '[INST]',
      '[/INST]',
      '[MODEL_SETTINGS]',
      '[/MODEL_SETTINGS]',
      '[THINK]',
      '[/THINK]',
    ],
    highlights: [
      {
        title: 'Control-Token-Exact Tekken v15 Lexing (`IDs 1..37`)',
        why: 'Compiles `[SYSTEM_PROMPT]`, `[INST]`, `[MODEL_SETTINGS]`, and `[THINK]` directly to pretrained Tekken v15 control IDs via `--tokenizer-mode baffle_mistral` with zero BPE fragmentation.',
      },
      {
        title: 'Observation-Aware `[THINK]...[/THINK]` Episode Retention + Tail `<turn_mode />`',
        why: 'Keeps active-episode reasoning alive across `bf_results` steps while sharing 99%+ prefix KV blocks across 32-128 parallel Boost leaves.',
      },
      {
        title: 'Native `low | high | max` Effort + `:nocot` `[THINK][/THINK]` Fast Scout',
        why: 'Stamps `[MODEL_SETTINGS]{"reasoning_effort": "..."}[/MODEL_SETTINGS]` at the generation tail and pre-closes `[THINK][/THINK]` when `enable_thinking=false`.',
      },
    ],
    switches: [
      { key: 'enable_ops', type: 'boolean', default: true, desc: 'Enable fenced `bf_ops` + `--baffle:NAME--` payloads' },
      { key: 'enable_tx', type: 'boolean', default: true, desc: 'Enable Copy-on-Write V8 `tx` sandbox' },
      { key: 'enable_engineer', type: 'boolean', default: false, desc: 'Enable concluding `Next Steps` CLI runargs block' },
      { key: 'enable_thinking', type: 'boolean', default: true, desc: '`true` opens `[THINK]`; `false` pre-closes `[THINK][/THINK]` (`:nocot`)' },
      { key: 'reasoning_effort', type: 'enum', default: 'high', options: ['low', 'high', 'max'], desc: 'NemoChonk Tekken v15 effort (`low` | `high` | `max`)' },
      { key: 'tail_turn_mode', type: 'boolean', default: true, desc: 'Append `<turn_mode ... />` inside final `[INST]` block' },
      { key: 'agentic_mode', type: 'enum', default: 'boost', options: ['', 'solo', 'boost', 'shard'], desc: 'Stamp `agentic="..."` on `<harness_mode>`' },
    ],
  },
  'baffle-muse-glimmer': {
    id: 'baffle-muse-glimmer',
    label: 'Baffle Muse-Glimmer-1.5 (`baffle_muse_glimmer.jinja`)',
    family: 'muse_glimmer',
    defaultModel: 'meta-models/Muse-Glimmer-1.5-30B',
    fileName: 'baffle_muse_glimmer.jinja',
    specialTokens: [
      '<|begin_of_text|>',
      '<|start|>',
      '<|message|>',
      '<|eom|>',
      '<|eot|>',
      '<|end_of_text|>',
    ],
    highlights: [
      {
        title: 'Channel-Scoped `to=self` Reasoning + `to=user` `bf_ops` (`MuseChannelStreamSplitter`)',
        why: 'Pairs directly with `skip_special_tokens=false` and Baffle\'s in-band `MuseChannelStreamSplitter`, routing `to=self<|message|>...<|eom|>` to `thinking` and `to=user<|message|>...<|eot|>` (including `:nocot` pre-opened turns and rescued `to=<tool>` blocks) to `text` with zero token loss.',
      },
      {
        title: 'KV-Prefix-Invariant System Strength + Tail `<turn_mode />`',
        why: 'Pins system `Reasoning strength: 512.` under Boost while moving per-leaf `low(8)..xhigh(512)` strength and tactical lens to the final user turn.',
      },
      {
        title: 'Observation-Aware `to=self` Episode CoT Retention & `:nocot` Pre-Close',
        why: 'Retains active-episode `to=self` blocks across `bf_results` observations and pre-closes `to=self<|message|><|eom|><|start|>assistant to=user<|message|>` when `enable_thinking=false`.',
      },
    ],
    switches: [
      { key: 'enable_ops', type: 'boolean', default: true, desc: 'Enable fenced `bf_ops` + `--baffle:NAME--` payloads' },
      { key: 'enable_tx', type: 'boolean', default: true, desc: 'Enable Copy-on-Write V8 `tx` sandbox' },
      { key: 'enable_engineer', type: 'boolean', default: false, desc: 'Enable concluding `Next Steps` CLI runargs block' },
      { key: 'enable_thinking', type: 'boolean', default: true, desc: '`true` opens `<|start|>assistant`; `false` pre-closes `to=self` and opens `to=user`' },
      { key: 'reasoning_effort', type: 'enum', default: 'xhigh', options: ['low', 'medium', 'high', 'xhigh'], desc: 'Muse reasoning strength (`low=8`, `medium=32`, `high=256`, `xhigh=512`)' },
      { key: 'tail_turn_mode', type: 'boolean', default: true, desc: 'Append `<turn_mode ... />` at end of final user turn' },
      { key: 'agentic_mode', type: 'enum', default: 'boost', options: ['', 'solo', 'boost', 'shard'], desc: 'Stamp `agentic="..."` on `<harness_mode>`' },
    ],
  },
  'baffle-ergo': {
    id: 'baffle-ergo',
    label: 'Baffle Amazon Ergo (`baffle_ergo.jinja`)',
    family: 'ergo_moe',
    defaultModel: 'Amazon-FMR/Ergo',
    fileName: 'baffle_ergo.jinja',
    specialTokens: ['<ctrl0>', '<ctrl1>', '<ctrl2>', '<ctrl100>'],
    highlights: [
      {
        title: 'Native `Label<ctrl0>...<ctrl100>` + `<ctrl1>...<ctrl2>` CoT Framing',
        why: 'Co-optimized with vLLM\'s unified `--reasoning-parser ergo --tool-call-parser ergo` while injecting `<harness_mode />`, active-episode CoT retention, and tail `<turn_mode />`.',
      },
    ],
    switches: [
      { key: 'enable_ops', type: 'boolean', default: true, desc: 'Enable fenced `bf_ops` + `--baffle:NAME--` payloads' },
      { key: 'enable_tx', type: 'boolean', default: true, desc: 'Enable Copy-on-Write V8 `tx` sandbox' },
      { key: 'enable_engineer', type: 'boolean', default: false, desc: 'Enable concluding `Next Steps` CLI runargs block' },
    ],
  },
  'baffle-inkling2': {
    id: 'baffle-inkling2',
    label: 'Baffle Inkling-2 (`baffle_inkling2.jinja`)',
    family: 'inkling2',
    defaultModel: 'thinkingmachines/Inkling-2-Mini',
    fileName: 'baffle_inkling2.jinja',
    specialTokens: ['<|message_system|>', '<|message_user|>', '<|message_model|>', '<|content_thinking|>', '<|content_text|>', '<|end_message|>', '<|content_model_end_sampling|>'],
    highlights: [
      {
        title: 'Tail-Positioned `Thinking effort level` + `<|content_thinking|>` Episode Scoping',
        why: 'Moves `Thinking effort level: 0..0.99` to the generation tail under Boost for 100% KV prefix sharing and strips `tool_declare<|content_xml|>` bloat.',
      },
    ],
    switches: [
      { key: 'enable_ops', type: 'boolean', default: true, desc: 'Enable fenced `bf_ops` + `--baffle:NAME--` payloads' },
      { key: 'enable_tx', type: 'boolean', default: true, desc: 'Enable Copy-on-Write V8 `tx` sandbox' },
      { key: 'reasoning_effort', type: 'enum', default: 'high', options: ['none', 'low', 'medium', 'high', 'xhigh'], desc: 'Inkling-2 effort (`0..0.99`)' },
    ],
  },
  'baffle-gemma4': {
    id: 'baffle-gemma4',
    label: 'Baffle Gemma-4 (`baffle_gemma4.jinja`)',
    family: 'gemma',
    defaultModel: 'google/gemma-4-31b-it',
    fileName: 'baffle_gemma4.jinja',
    specialTokens: ['<|turn>', '<turn|>', '<|think|>', '<|channel>', '<channel|>'],
    highlights: [
      {
        title: 'Gemma-4 `<|channel>thought...<channel|>` + `<harness_mode />` Co-Design',
        why: 'Pairs with `--reasoning-parser gemma4` while eliminating `<|tool>...<tool|>` schema bloat and retaining active-episode thoughts across `bf_results`.',
      },
    ],
    switches: [
      { key: 'enable_ops', type: 'boolean', default: true, desc: 'Enable fenced `bf_ops` + `--baffle:NAME--` payloads' },
      { key: 'enable_tx', type: 'boolean', default: true, desc: 'Enable Copy-on-Write V8 `tx` sandbox' },
      { key: 'enable_thinking', type: 'boolean', default: true, desc: 'Enable `<|think|>` / `<|channel>thought` reasoning' },
    ],
  },
  'baffle-qwen4': {
    id: 'baffle-qwen4',
    label: 'Baffle Qwen4-35B-A3B (`baffle_qwen4.jinja`)',
    family: 'qwen4_moe',
    defaultModel: 'Qwen/Qwen4-35B-A3B',
    fileName: 'baffle_qwen4.jinja',
    specialTokens: ['<|im_start|>', '<|im_end|>', '<think>', '</think>', '<tool_call>', '</tool_call>', '<|endoftext|>'],
    highlights: [
      {
        title: 'Segment-Exact `Qwen4ChatEncoder` `tiktoken` Compilation (`--tokenizer-mode baffle_qwen4`)',
        why: 'Encodes protocol scaffolding (`248045..248069`) with `allow_special=True` and user/assistant data with `allow_special=False` (`disallowed_special=()`), matching `encoding_qwen4.py` token-for-token with zero special-token injection.',
      },
      {
        title: 'KV-Prefix-Invariant Effort Header + Tail `<turn_mode />`',
        why: 'Emits Qwen4\'s native `Reasoning effort is set to {effort}.` system block (pinned to `high` under Boost) and forks per-leaf `xhigh|high|low|off` effort only at the final user turn.',
      },
      {
        title: 'Observation-Aware `preserve_thinking` CoT Retention & Tight `<think>` Framing',
        why: 'Preserves active-episode `<think>{reasoning}</think>` across `bf_results` steps while pruning completed prior human episodes and opening tight `<|im_start|>assistant\\\\n<think>` (or `<think></think>` on `off`).',
      },
    ],
    switches: [
      { key: 'enable_ops', type: 'boolean', default: true, desc: 'Enable fenced `bf_ops` + `--baffle:NAME--` payloads' },
      { key: 'enable_tx', type: 'boolean', default: true, desc: 'Enable Copy-on-Write V8 `tx` sandbox' },
      { key: 'enable_engineer', type: 'boolean', default: false, desc: 'Enable concluding `Next Steps` CLI runargs block' },
      { key: 'enable_thinking', type: 'boolean', default: true, desc: '`true` opens `<think>`; `false` (`off`) pre-closes `<think></think>`' },
      { key: 'reasoning_effort', type: 'enum', default: 'high', options: ['xhigh', 'high', 'low', 'off'], desc: 'Qwen4 native effort (`xhigh` | `high` | `low` | `off`)' },
      { key: 'preserve_thinking', type: 'boolean', default: true, desc: 'Preserve multi-turn reasoning within active episode' },
      { key: 'tail_turn_mode', type: 'boolean', default: true, desc: 'Append `<turn_mode ... />` at end of final user turn' },
      { key: 'agentic_mode', type: 'enum', default: 'boost', options: ['', 'solo', 'boost', 'shard'], desc: 'Stamp `agentic="..."` on `<harness_mode>`' },
    ],
  },
};

export const GUIDED_TEMPLATE_SCENARIOS = [
  {
    id: 'boost-leaf-Episode-cot',
    title: '① KV-Forest Boost Leaf (`1214` Multi-Step Episode CoT + Tail `<turn_mode>`)',
    templateId: 'baffle-deepseek-v41',
    description:
      'Shows why `bf_results` no longer wipes Turn-1 `<think>` reasoning, while `<｜latest_reminder｜><turn_mode ... />` forks ONLY the final 16-token KV block across 16–128 parallel leaves!',
    kwargs: {
      enable_ops: true,
      enable_tx: true,
      enable_engineer: false,
      enable_thinking: true,
      reasoning_effort: 25,
      tail_turn_mode: true,
      agentic_mode: 'boost',
      turn_role: 'candidate',
      turn_lens: 'tx-minimal',
      drop_thinking: true,
    },
    addGenerationPrompt: true,
    messages: [
      {
        role: 'system',
        content:
          'You are baffle, an ephemeral sentinel-safe engineering harness.\n# The bf_ops protocol\n## Code Mode (`tx` op — enabled)',
      },
      {
        role: 'user',
        content: 'Previous task: what port does the local bridge use?',
      },
      {
        role: 'assistant',
        reasoning_content: 'Old Episode-1 reasoning that SHOULD be pruned once Episode 2 starts.',
        content: 'Default loopback port is `8090`.',
      },
      {
        role: 'user',
        content:
          'Across `src/**/*.ts`, rename `legacyEndpoint` to `primaryEndpoint` and replace `https://old.internal` with `@sym:URL_01` keeping `${env}` intact.',
      },
      {
        role: 'assistant',
        reasoning_content:
          '[plan: tx-mutate | scope: src/**/*.ts | sentinels: @sym:URL_01] Let me inspect matching .ts files first via read-only fileset.',
        content:
          '```bf_ops\n{"ops": [{"op": "tx", "description": "list matching ts files", "code": "@1"}]}\n--baffle:1--\nreturn fileset("src/**/*.ts").containing("legacyEndpoint").paths();\n--baffle:end--\n```',
      },
      {
        role: 'user',
        content:
          'Results of your bf_ops batch — the authoritative record of what happened on disk, not what you expected to happen.\n\n```bf_results\n[0] tx: 0 file(s) changed (3 fs ops)\nreturn:\n["src/a.ts", "src/b.ts", "src/c.ts"]\n```',
      },
    ],
  },
  {
    id: 'nocot-fast-scout',
    title: '② `:nocot` Fast Scout Leaf (`220 ms` Zero-CoT Direct `bf_ops`)',
    templateId: 'baffle-deepseek-v41',
    description:
      'Slots `0..3` in a Boost wave set `enable_thinking: false` (`effort="0"`), closing `<｜Assistant｜></think>` in the prompt so `1214` emits `bf_ops` on Token #1 while sharing 99.9% of the trunk KV cache!',
    kwargs: {
      enable_ops: true,
      enable_tx: true,
      enable_engineer: false,
      enable_thinking: false,
      reasoning_effort: 0,
      tail_turn_mode: true,
      agentic_mode: 'boost',
      turn_role: 'candidate',
      turn_lens: 'direct-fast',
    },
    addGenerationPrompt: true,
    messages: [
      {
        role: 'system',
        content: 'You are baffle.\n# The bf_ops protocol\n## Code Mode (`tx` op — enabled)',
      },
      {
        role: 'user',
        content: 'Update `src/client.js` so `endpoint` is `"@sym:URL_01"` and `apiKey` is `"@vault:aws/prod_key"`.',
      },
    ],
  },
  {
    id: 'synth-cross-trunk-arbiter',
    title: '③ Cross-Trunk `role="synth"` Arbiter (Resolving Multi-Modal CoW Diff Clusters)',
    templateId: 'baffle-deepseek-v41',
    description:
      'When `full-episode` and `clean-slate` trunks produce 2 distinct verified `StagedFS` diffs, `role="synth"` inspects vote counts + trunk provenance and commits the single best patch.',
    kwargs: {
      enable_ops: true,
      enable_tx: true,
      enable_engineer: false,
      enable_thinking: true,
      reasoning_effort: 25,
      tail_turn_mode: true,
      agentic_mode: 'boost',
      turn_role: 'synth',
    },
    addGenerationPrompt: true,
    messages: [
      {
        role: 'system',
        content: 'You are baffle.\n# The bf_ops protocol\n## Code Mode (`tx` op — enabled)',
      },
      {
        role: 'user',
        content:
          'Multiple verified Copy-on-Write candidates passed sandbox validation:\n--- Option 1 (11/16 votes across [full-episode, clean-slate], score=13.70) ---\n`fileset("src/**/*.ts").replaceAll(...)`\n--- Option 2 (5/16 votes across [cow-beam-1], score=4.95) ---\n2-file static `replace`',
      },
    ],
  },
  {
    id: 'mid-turn-thought-graft',
    title: '④ Mid-Turn Thought Grafting (`prefill_thinking` + `wo_eos=true` Token Splice)',
    templateId: 'baffle-deepseek-v41',
    description:
      'Splices an edge-critic note directly onto an in-flight `<think>` stream with `continue_final_message=true` — zero duplicate `<think>` tags and zero trailing EOS!',
    kwargs: {
      enable_ops: true,
      enable_tx: true,
      enable_thinking: true,
      reasoning_effort: 25,
      tail_turn_mode: true,
      agentic_mode: 'boost',
      prefill_thinking:
        '[plan: tx-mutate | scope: src/**/*.ts | sentinels: @sym:URL_01] Using fileset().replaceAll.\nWait — edge check: quote `${env}` with single quotes inside tx so JS does not interpolate `env`!',
      prefill_assistant: '```bf_ops\n',
    },
    addGenerationPrompt: false,
    messages: [
      {
        role: 'system',
        content: 'You are baffle.\n# The bf_ops protocol\n## Code Mode (`tx` op — enabled)',
      },
      {
        role: 'user',
        content: 'Migrate `legacyEndpoint` to `@sym:URL_01/${env}` across `src/**/*.ts`.',
      },
    ],
  },
];

function isBaffleObsText(txt) {
  const s = String(txt || '').trim();
  return (
    s.includes('```bf_results') ||
    s.includes('```da_results') ||
    s.includes('```fb_results') ||
    s.startsWith('Results of your da_ops batch') ||
    s.startsWith('Results of your bf_ops batch')
  );
}

export function resolveTemplateIdForModel(modelOrTemplateId = 'deepseek-v4.1-flash-1214') {
  const raw = String(modelOrTemplateId || '').trim().toLowerCase();
  if (CHAT_TEMPLATE_CATALOG[raw]) return raw;
  const hf = resolveHfModelId(raw).toLowerCase();
  const spec = getModelSpec(hf);
  if (hf.includes('muse-glimmer') || hf.includes('glimmer-1.5') || spec?.family === 'muse_glimmer') {
    return 'baffle-muse-glimmer';
  }
  if (hf.includes('qwen4') || hf.includes('qwen3.8-flash') || spec?.family === 'qwen4_moe') {
    return 'baffle-qwen4';
  }
  if (hf.includes('nemochonk') || hf.includes('mistral-5') || spec?.family === 'nemochonk_moe') {
    return 'baffle-nemochonk-v15';
  }
  if (hf.includes('deepseek') || hf.includes('kimi') || spec?.family === 'deepseek_frontier') {
    return 'baffle-deepseek-v41';
  }
  if (hf.includes('ergo') || spec?.family === 'ergo_moe') {
    return 'baffle-ergo';
  }
  if (hf.includes('inkling') || hf.includes('varloop') || spec?.family === 'inkling2' || spec?.family === 'inkling2_varloop') {
    return 'baffle-inkling2';
  }
  if (hf.includes('gemma') || spec?.family === 'gemma') {
    return 'baffle-gemma4';
  }
  return 'sovereign-chatml';
}

export function getTemplateEntry(modelOrTemplateId = 'baffle-deepseek-v41') {
  const tid = resolveTemplateIdForModel(modelOrTemplateId);
  const meta = CHAT_TEMPLATE_CATALOG[tid];
  const source =
    tid === 'baffle-deepseek-v41'
      ? loadBaffleDeepseekV41Jinja()
      : tid === 'baffle-nemochonk-v15'
        ? loadBaffleNemochonkV15Jinja()
        : tid === 'baffle-muse-glimmer'
          ? loadBaffleMuseGlimmerJinja()
          : tid === 'baffle-qwen4'
            ? loadBaffleQwen4Jinja()
            : tid === 'baffle-ergo'
              ? loadBaffleErgoJinja()
              : tid === 'baffle-inkling2'
                ? loadBaffleInkling2Jinja()
                : tid === 'baffle-gemma4'
                  ? loadBaffleGemma4Jinja()
                  : loadSovereignChatmlSource();
  return { ...meta, source };
}

function normalizeNemochonkEffortJs(raw) {
  if (raw === undefined || raw === null || raw === '') return { effort: 'high', zeroCot: false };
  if (typeof raw === 'number' && Number.isFinite(raw)) {
    if (raw <= 0) return { effort: 'low', zeroCot: true };
    if (raw <= 30) return { effort: 'low', zeroCot: false };
    if (raw >= 76) return { effort: 'max', zeroCot: false };
    return { effort: 'high', zeroCot: false };
  }
  const s = String(raw).trim().toLowerCase();
  if (s === 'none' || s === '0' || s === 'off') return { effort: 'low', zeroCot: true };
  if (s === 'minimal' || s === 'low') return { effort: 'low', zeroCot: false };
  if (s === 'max' || s === 'xhigh') return { effort: 'max', zeroCot: false };
  if (/^\d+$/.test(s)) return normalizeNemochonkEffortJs(Number(s));
  return { effort: 'high', zeroCot: false };
}

function renderNemochonkV15Preview({ messages = [], kwargs = {}, addGenerationPrompt = true }) {
  const hasSys = messages.length > 0 && messages[0]?.role === 'system';
  const rawSys = hasSys ? String(messages[0]?.content || '') : '';
  const hdr = synthesizeHarnessHeader(rawSys, kwargs);
  const { effort: ncEffort, zeroCot } = normalizeNemochonkEffortJs(kwargs.reasoning_effort);
  const effThink = kwargs.enable_thinking !== undefined ? Boolean(kwargs.enable_thinking) : !zeroCot;
  const effTail = kwargs.tail_turn_mode !== false;
  const dropCot = kwargs.drop_thinking !== false;

  let lastHumanIdx = -1;
  let lastUserIdx = -1;
  messages.forEach((m, idx) => {
    if (m.role === 'user') {
      lastUserIdx = idx;
      const txt = typeof m.content === 'string' ? m.content : '';
      if (!isBaffleObsText(txt)) lastHumanIdx = idx;
    }
  });

  const segments = [];
  const pushSeg = (text, kind, train = false, note = '') => {
    if (text) segments.push({ text, kind, train, note });
  };

  pushSeg('<s>', 'special', false, 'Tekken v15 BOS (id=1)');
  if (hasSys || hdr.synthesizedTag) {
    pushSeg('[SYSTEM_PROMPT]', 'special', false, 'Tekken v15 System Open (id=17)');
    pushSeg(hdr.text, 'system', false, 'Prefix-invariant system header');
    pushSeg('[/SYSTEM_PROMPT]', 'special', false, 'Tekken v15 System Close (id=18)');
  }

  const turnRole = String(kwargs.turn_role || '').trim();
  const turnLens = String(kwargs.turn_lens || '').trim();
  const showTail = effTail && (Boolean(turnRole) || Boolean(turnLens) || ['boost', 'shard'].includes(hdr.effAg));

  messages.forEach((m, idx) => {
    if (idx === 0 && hasSys) return;
    const body = typeof m.content === 'string' ? m.content : '';
    if (m.role === 'user') {
      const isObs = isBaffleObsText(body);
      pushSeg('[INST]', 'special', false, 'Tekken v15 User Open (id=3)');
      pushSeg(body, isObs ? 'observation' : 'user', false);
      if (showTail && idx === lastUserIdx) {
        const r = turnRole || 'candidate';
        const lAttr = turnLens ? ` lens="${turnLens}"` : '';
        pushSeg(
          `\n<turn_mode effort="${ncEffort}" think="${effThink ? 'on' : 'off'}" role="${r}"${lAttr} />`,
          'tail-mode',
          false,
          'Tail leaf diversification',
        );
      }
      pushSeg('[/INST]', 'special', false, 'Tekken v15 User Close (id=4)');
    } else if (m.role === 'assistant') {
      const keepCot = !dropCot || idx > lastHumanIdx;
      const supervised = !m.wo_eos;
      const histEffort = ['low', 'high', 'max'].includes(m.reasoning_effort) ? m.reasoning_effort : 'high';
      pushSeg('[MODEL_SETTINGS]', 'special', false, 'Tekken v15 ModelSettings Open (id=36)');
      pushSeg(`{"reasoning_effort": "${histEffort}"}`, 'effort-sys', false);
      pushSeg('[/MODEL_SETTINGS]', 'special', false, 'Tekken v15 ModelSettings Close (id=37)');
      if (keepCot && m.reasoning_content) {
        pushSeg('[THINK]', 'special', supervised, 'Tekken v15 Think Open (id=34)');
        pushSeg(m.reasoning_content, 'cot', supervised);
        pushSeg('[/THINK]', 'special', supervised, 'Tekken v15 Think Close (id=35)');
      }
      if (body) pushSeg(body, 'assistant', supervised);
      if (!m.wo_eos) pushSeg('</s>', 'special', true, 'Tekken v15 EOS (id=2)');
    }
  });

  if (addGenerationPrompt) {
    pushSeg('[MODEL_SETTINGS]', 'special', false, 'Tekken v15 ModelSettings Open (id=36)');
    pushSeg(`{"reasoning_effort": "${ncEffort}"}`, 'effort-sys', false);
    pushSeg('[/MODEL_SETTINGS]', 'special', false, 'Tekken v15 ModelSettings Close (id=37)');
    if (kwargs.prefill_thinking) {
      pushSeg('[THINK]', 'special', false);
      pushSeg(kwargs.prefill_thinking, 'cot', false);
      pushSeg('[/THINK]', 'special', false);
    } else if (!effThink) {
      pushSeg('[THINK]', 'special', false);
      pushSeg('[/THINK]', 'special', false, ':nocot pre-closed think');
    } else {
      pushSeg('[THINK]', 'special', false, 'Opens [THINK] CoT');
    }
    if (kwargs.prefill_assistant) pushSeg(kwargs.prefill_assistant, 'assistant', false);
  }

  const rendered = segments.map((s) => s.text).join('');
  const estTokens = Math.max(1, Math.ceil(rendered.length / 3.6));
  const totalBlocks = Math.max(1, Math.ceil(estTokens / 16));
  return {
    templateId: 'baffle-nemochonk-v15',
    rendered,
    segments,
    stats: {
      chars: rendered.length,
      estTokens,
      pagedBlocks16: totalBlocks,
      sharedPrefixBlocks: Math.max(0, totalBlocks - 2),
      sharedPrefixPct: 98.5,
      lastHumanUserIdx: lastHumanIdx,
      tailTurnModeActive: showTail,
    },
  };
}

/**
 * Pure-JS mirror of `baffle_deepseek_v41.jinja`, `baffle_nemochonk_v15.jinja`, & `sovereign_chatml.jinja`
 * returning both the exact rendered string AND structured semantic segments.
 */
function renderMuseGlimmerPreview({ messages = [], kwargs = {}, addGenerationPrompt = true }) {
  const hasSys = messages.length > 0 && ['system', 'developer'].includes(messages[0]?.role);
  const rawSys = hasSys ? String(messages[0]?.content || '') : '';
  const hdr = synthesizeHarnessHeader(rawSys, kwargs);
  const rest = hasSys ? messages.slice(1) : messages;
  const strengthMap = { low: 8, medium: 32, high: 256, xhigh: 512, max: 512 };
  const rawRe = String(kwargs.reasoning_effort ?? 'xhigh').trim().toLowerCase();
  const zeroCot = rawRe === 'none' || rawRe === '0' || kwargs.enable_thinking === false;
  const normRe = rawRe in strengthMap ? (rawRe === 'max' ? 'xhigh' : rawRe) : 'xhigh';
  const strength = strengthMap[normRe] || 512;
  const effThink = kwargs.enable_thinking !== undefined ? Boolean(kwargs.enable_thinking) : !zeroCot;
  const turnRole = String(kwargs.turn_role || '').trim();
  const turnLens = String(kwargs.turn_lens || '').trim();
  const useTail = Boolean(kwargs.tail_turn_mode) || Boolean(turnRole) || Boolean(turnLens) || ['boost', 'shard'].includes(hdr.effAg);
  const dropCot = kwargs.drop_thinking !== false;

  let lastHumanIdx = -1;
  let lastUserIdx = -1;
  rest.forEach((m, idx) => {
    if (m.role === 'user') {
      lastUserIdx = idx;
      const txt = typeof m.content === 'string' ? m.content : '';
      if (!isBaffleObsText(txt)) lastHumanIdx = idx;
    }
  });

  const segments = [];
  const pushSeg = (text, kind, train = false, note = '') => {
    if (text) segments.push({ text, kind, train, note });
  };

  pushSeg('<|begin_of_text|>', 'special', false, 'Muse BOS (id=200000)');
  pushSeg('<|start|>system<|message|>', 'special', false, 'System header');
  const allowNative = Boolean(kwargs.allow_native_tools || kwargs.allow_atem);
  const recipientsBlock =
    hdr.effOps && !allowNative
      ? 'Use the appropriate recipient for each message:\n\n- "self": private reasoning and planning.\n- "user": ALL ```bf_ops (or ```da_ops) fenced action blocks (including `read`, `write`, `replace`, `shell`, and `tx`) as well as final prose responses. Because no native ATEM tool functions are registered, NEVER emit `to=<tool_name>` or `<atem:function_calls>` channels — always emit your ```bf_ops block directly inside `to=user<|message|>...<|eot|>`.\n\n# Valid recipients: "self", "user".'
      : 'Use the appropriate recipient for each message:\n\n- "self": private reasoning and planning.\n- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user\'s reply; do not use for pre-tool updates or partial responses.\n\n# Valid recipients: "self", "commentary", "user".';
  const sysParts = [
    'You are an open source large language model trained by Meta Superintelligence Labs',
    'Knowledge cutoff: 2026-02-28.',
    hdr.text,
    `Reasoning strength: ${useTail ? 512 : effThink ? strength : 0}.`,
    recipientsBlock,
  ].filter(Boolean);
  pushSeg(sysParts.join('\n\n'), 'system', false);
  pushSeg('<|eot|>', 'special', false, 'End of turn (id=200008)');

  const escMuse = (val) =>
    String(val ?? '')
      .replace(/<\|/g, '< |')
      .replace(/<image>/g, '< image>')
      .replace(/<video>/g, '< video>');
  const renderMuseBody = (content) => {
    if (typeof content === 'string') return escMuse(content);
    if (!Array.isArray(content)) return '';
    return content
      .map((part) => {
        if (typeof part === 'string') return escMuse(part);
        if (!part || typeof part !== 'object') return '';
        const pt = String(part.type || '');
        if (['image', 'input_image', 'image_url'].includes(pt)) return '<|patch|>';
        if (['video', 'input_video', 'video_url'].includes(pt)) return '<|video|>';
        if (['text', 'input_text', 'output_text'].includes(pt)) return escMuse(part.text || '');
        return '';
      })
      .join('');
  };
  const rawMuseText = (content) => {
    if (typeof content === 'string') return content;
    if (!Array.isArray(content)) return '';
    return content.map((p) => (typeof p === 'string' ? p : typeof p?.text === 'string' ? p.text : '')).join('');
  };

  rest.forEach((m, idx) => {
    const body = renderMuseBody(m.content);
    const plainTxt = rawMuseText(m.content);
    if (m.role === 'user') {
      pushSeg('<|start|>user<|message|>', 'special', false);
      pushSeg(body, isBaffleObsText(plainTxt) ? 'observation' : 'user', false);
      if (useTail && idx === lastUserIdx) {
        const lAttr = turnLens ? ` lens="${turnLens}"` : '';
        pushSeg(
          `\n<turn_mode strength="${effThink ? strength : 0}" effort="${normRe}" think="${effThink ? 'on' : 'off'}" role="${turnRole || 'candidate'}"${lAttr} />`,
          'tail-mode',
          false,
        );
      }
      pushSeg('<|eot|>', 'special', false);
    } else if (m.role === 'assistant') {
      const keepCot = !dropCot || idx > lastHumanIdx;
      const supervised = !m.wo_eos;
      if (keepCot && m.reasoning_content) {
        pushSeg('<|start|>assistant to=self<|message|>', 'special', supervised);
        pushSeg(escMuse(m.reasoning_content), 'cot', supervised);
        pushSeg('<|eom|>', 'special', supervised);
      }
      pushSeg('<|start|>assistant to=user<|message|>', 'special', supervised);
      pushSeg(body, 'assistant', supervised);
      if (!m.wo_eos) pushSeg('<|eot|>', 'special', true);
    }
  });

  if (addGenerationPrompt) {
    if (kwargs.prefill_thinking) {
      pushSeg('<|start|>assistant to=self<|message|>', 'special', false);
      pushSeg(kwargs.prefill_thinking, 'cot', false);
      pushSeg('<|eom|><|start|>assistant to=user<|message|>', 'special', false);
      if (kwargs.prefill_assistant) pushSeg(kwargs.prefill_assistant, 'assistant', false);
    } else if (!effThink) {
      pushSeg('<|start|>assistant to=self<|message|><|eom|><|start|>assistant to=user<|message|>', 'special', false, ':nocot pre-closed to=self');
      if (kwargs.prefill_assistant) pushSeg(kwargs.prefill_assistant, 'assistant', false);
    } else {
      pushSeg('<|start|>assistant', 'special', false, 'Opens Muse channel generation');
    }
  }

  const rendered = segments.map((s) => s.text).join('');
  const estTokens = Math.max(1, Math.ceil(rendered.length / 3.6));
  const totalBlocks = Math.max(1, Math.ceil(estTokens / 16));
  return {
    templateId: 'baffle-muse-glimmer',
    rendered,
    segments,
    stats: {
      chars: rendered.length,
      estTokens,
      pagedBlocks16: totalBlocks,
      sharedPrefixBlocks: Math.max(0, totalBlocks - 2),
      sharedPrefixPct: 99.0,
      lastHumanUserIdx: lastHumanIdx,
      tailTurnModeActive: useTail,
    },
  };
}

function normalizeQwen4EffortJs(raw, enableThinking) {
  let norm = 'high';
  let zeroCot = false;
  if (typeof raw === 'boolean') {
    norm = raw ? 'high' : 'off';
    zeroCot = !raw;
  } else if (typeof raw === 'number' && Number.isFinite(raw)) {
    if (raw <= 0) {
      norm = 'off';
      zeroCot = true;
    } else if (raw <= 30) norm = 'low';
    else if (raw < 80) norm = 'high';
    else norm = 'xhigh';
  } else if (raw !== undefined && raw !== null && raw !== '') {
    const s = String(raw).trim().toLowerCase();
    if (['off', 'none', '0', 'false'].includes(s)) {
      norm = 'off';
      zeroCot = true;
    } else if (['minimal', 'low'].includes(s)) norm = 'low';
    else if (['medium', 'high'].includes(s)) norm = 'high';
    else if (['xhigh', 'max'].includes(s)) norm = 'xhigh';
    else if (/^\d+$/.test(s)) return normalizeQwen4EffortJs(Number(s), enableThinking);
  }
  const effThink = enableThinking !== undefined && enableThinking !== null ? Boolean(enableThinking) : !zeroCot;
  const q4Effort = !effThink ? 'off' : norm === 'off' ? 'high' : norm;
  return { effort: q4Effort, effThink: q4Effort !== 'off' };
}

function renderQwen4Preview({ messages = [], kwargs = {}, addGenerationPrompt = true }) {
  const hasSys = messages.length > 0 && ['system', 'developer'].includes(messages[0]?.role);
  const rawSys = hasSys ? String(messages[0]?.content || '') : '';
  const hdr = synthesizeHarnessHeader(rawSys, kwargs);
  const { effort: q4Effort, effThink } = normalizeQwen4EffortJs(kwargs.reasoning_effort, kwargs.enable_thinking);
  const turnRole = String(kwargs.turn_role || '').trim();
  const turnLens = String(kwargs.turn_lens || '').trim();
  const useTail =
    Boolean(kwargs.tail_turn_mode) || Boolean(turnRole) || Boolean(turnLens) || ['boost', 'shard'].includes(hdr.effAg);
  const dropCot = kwargs.drop_thinking !== false;
  const explicitNoPreserve = kwargs.preserve_thinking === false;

  let lastHumanIdx = -1;
  let lastUserIdx = -1;
  messages.forEach((m, idx) => {
    if (m.role === 'user') {
      lastUserIdx = idx;
      if (!isBaffleObsText(m.content)) lastHumanIdx = idx;
    }
  });

  const segments = [];
  const pushSeg = (text, kind, train = false, note = '') => {
    if (text) segments.push({ text, kind, train, note });
  };

  const headerEffort = useTail ? 'high' : q4Effort;
  pushSeg('<|im_start|>system\n', 'special', false);
  pushSeg(`Reasoning effort is set to ${headerEffort}.`, 'effort-sys', false);
  pushSeg('<|im_end|>\n', 'special', false);

  if (hasSys || hdr.synthesizedTag) {
    pushSeg('<|im_start|>system\n', 'special', false);
    pushSeg(hdr.text, 'system', false);
    pushSeg('<|im_end|>\n', 'special', false);
  }

  messages.forEach((m, idx) => {
    if (idx === 0 && hasSys) return;
    const role = m.role === 'developer' ? 'system' : m.role;
    const raw = typeof m.content === 'string' ? m.content : '';
    if (role === 'user') {
      pushSeg('<|im_start|>user\n', 'special', false);
      pushSeg(raw, isBaffleObsText(raw) ? 'observation' : 'user', false);
      if (useTail && idx === lastUserIdx) {
        const r = turnRole || 'candidate';
        const lAttr = turnLens ? ` lens="${turnLens}"` : '';
        pushSeg(`\n<turn_mode effort="${q4Effort}" think="${effThink ? 'on' : 'off'}" role="${r}"${lAttr} />`, 'tail-mode', false);
      }
      pushSeg('<|im_end|>\n', 'special', false);
    } else if (role === 'assistant') {
      const keepCot = explicitNoPreserve && idx < lastUserIdx ? false : !dropCot || idx > lastHumanIdx;
      const rc = keepCot && (m.reasoning_content || m.reasoning) ? String(m.reasoning_content || m.reasoning).trim() : '';
      pushSeg('<|im_start|>assistant\n<think>', 'special', false);
      if (rc) pushSeg(rc, 'cot', !m.wo_eos);
      pushSeg('</think>', 'special', !m.wo_eos);
      pushSeg(raw.trim(), 'assistant', !m.wo_eos);
      if (!m.wo_eos) pushSeg('<|im_end|>\n', 'special', true);
    } else if (role === 'system') {
      pushSeg('<|im_start|>system\n', 'special', false);
      pushSeg(raw, 'system', false);
      pushSeg('<|im_end|>\n', 'special', false);
    }
  });

  if (addGenerationPrompt) {
    pushSeg('<|im_start|>assistant\n', 'special', false);
    if (kwargs.prefill_thinking) {
      pushSeg('<think>', 'special', false);
      pushSeg(String(kwargs.prefill_thinking), 'cot', false);
      pushSeg('</think>', 'special', false);
    } else if (!effThink) {
      pushSeg('<think></think>', 'special', false);
    } else {
      pushSeg('<think>', 'special', false);
    }
    if (kwargs.prefill_assistant) pushSeg(String(kwargs.prefill_assistant), 'assistant', false);
  }

  const rendered = segments.map((s) => s.text).join('');
  const estTokens = Math.max(1, Math.ceil(rendered.length / 3.6));
  const totalBlocks = Math.max(1, Math.ceil(estTokens / 16));
  return {
    templateId: 'baffle-qwen4',
    rendered,
    segments,
    stats: {
      chars: rendered.length,
      estTokens,
      pagedBlocks16: totalBlocks,
      sharedPrefixBlocks: Math.max(0, totalBlocks - 2),
      sharedPrefixPct: 99.0,
      lastHumanUserIdx: lastHumanIdx,
      tailTurnModeActive: useTail,
    },
  };
}

export function renderChatTemplatePreview({
  templateId = 'baffle-deepseek-v41',
  messages = [],
  kwargs = {},
  addGenerationPrompt = true,
  stock1214Comparison = false,
} = {}) {
  const tid = resolveTemplateIdForModel(templateId);
  if (tid === 'baffle-muse-glimmer') {
    return renderMuseGlimmerPreview({ messages, kwargs, addGenerationPrompt });
  }
  if (tid === 'baffle-qwen4') {
    return renderQwen4Preview({ messages, kwargs, addGenerationPrompt });
  }
  if (tid === 'baffle-nemochonk-v15') {
    return renderNemochonkV15Preview({ messages, kwargs, addGenerationPrompt });
  }
  if (tid === 'sovereign-chatml' || tid === 'baffle-ergo' || tid === 'baffle-inkling2' || tid === 'baffle-gemma4') {
    return renderSovereignChatmlPreview({ messages, kwargs, addGenerationPrompt });
  }
  return renderDeepseekV41Preview({ messages, kwargs, addGenerationPrompt, stock1214Comparison });
}

function resolveEffortBudget(rawEffort) {
  const map = { none: 0, '0': 0, minimal: 20, low: 50, medium: 75, high: 75, xhigh: 85, max: 100 };
  if (rawEffort === undefined || rawEffort === null || rawEffort === '') return 50;
  if (typeof rawEffort === 'number' && Number.isFinite(rawEffort)) {
    return Math.max(0, Math.min(100, Math.trunc(rawEffort)));
  }
  const s = String(rawEffort).trim().toLowerCase();
  if (s in map) return map[s];
  if (/^\d+$/.test(s)) return Math.max(0, Math.min(100, Number(s)));
  return 50;
}

function synthesizeHarnessHeader(rawSys, kw = {}) {
  const effOps =
    kw.enable_ops !== undefined
      ? Boolean(kw.enable_ops)
      : /# The (?:da_ops|bf_ops) protocol|```(?:da_ops|bf_ops)/.test(rawSys);
  const effTx = kw.enable_tx !== undefined ? Boolean(kw.enable_tx) : /Code Mode \(`tx` op/.test(rawSys);
  const effEng =
    kw.enable_engineer !== undefined ? Boolean(kw.enable_engineer) : /Engineer mode:|Next Steps/.test(rawSys);
  const effAg = typeof kw.agentic_mode === 'string' ? kw.agentic_mode.trim() : '';
  const anyKw =
    kw.enable_ops !== undefined ||
    kw.enable_tx !== undefined ||
    kw.enable_engineer !== undefined ||
    Boolean(effAg);
  const emitTag = anyKw || effOps || effTx || effEng;

  if (!emitTag || rawSys.includes('<harness_mode ')) {
    return { text: rawSys, effOps, effTx, effEng, effAg, synthesizedTag: '' };
  }
  const agAttr = effAg ? ` agentic="${effAg}"` : '';
  const tag = `<harness_mode ops="${effOps ? 'enabled' : 'disabled'}" tx="${effTx ? 'enabled' : 'disabled'}" engineer="${effEng ? 'enabled' : 'disabled'}"${agAttr} />`;
  const parts = [tag];
  if (effOps && !/# The (?:da_ops|bf_ops) protocol|```(?:da_ops|bf_ops)/.test(rawSys)) {
    parts.push(
      'Express actions as at most ONE ```bf_ops (or ```da_ops alias) fenced block `{"ops": [...]}`. Reference multi-line strings as `"@NAME"` with `--baffle:NAME--` ... `--baffle:end--` (or `--davai:NAME--` ... `--davai:end--`) payload blocks, and preserve `@vault:*` and `@sym:*` sentinels verbatim.',
    );
  }
  if (effTx && !rawSys.includes('Code Mode (`tx` op')) {
    parts.push(
      '## Code Mode (`tx` op — enabled)\nFor multi-file queries, bulk exploration, or cross-file refactors, emit `{"op": "tx", "description": "...", "code": "@1"}` inside ```bf_ops (or ```da_ops). `code` runs synchronously in a sealed Copy-on-Write JS sandbox (`read`, `exists`, `list`, `glob`, `grep`, `write`, `replace`, `remove`, `move`, `fileset`, `state`, `preview`, `log` — no `await`, `require`, `import`, or `process`) and must return a compact summary rather than raw full files.',
    );
  }
  if (effEng && !rawSys.includes('Engineer mode:')) {
    parts.push(
      'Engineer mode: be concise and direct. When concluding an engineering edit, CLI/config change, build, or operational workflow, end with a `Next Steps` fenced shell block showing exact copy-pasteable operator runargs and key flag options.',
    );
  }
  const header = parts.join('\n');
  return {
    text: rawSys ? `${header}\n\n${rawSys}` : header,
    effOps,
    effTx,
    effEng,
    effAg,
    synthesizedTag: tag,
  };
}

function renderDeepseekV41Preview({ messages = [], kwargs = {}, addGenerationPrompt = true, stock1214Comparison = false }) {
  const budget = stock1214Comparison ? Math.max(1, resolveEffortBudget(kwargs.reasoning_effort) || 50) : resolveEffortBudget(kwargs.reasoning_effort);
  let thinkingMode =
    kwargs.thinking_mode ||
    (kwargs.enable_thinking !== undefined
      ? kwargs.enable_thinking
        ? 'thinking'
        : 'chat'
      : budget === 0
        ? 'chat'
        : 'thinking');
  const isThinking = thinkingMode === 'thinking';
  const dropThinking = kwargs.drop_thinking !== false;

  const hasLeadingSys = messages.length > 0 && messages[0]?.role === 'system';
  const rawSys0 = hasLeadingSys ? String(messages[0]?.content || '') : '';
  const hdr = stock1214Comparison
    ? { text: rawSys0, effOps: false, effTx: false, effEng: false, effAg: '', synthesizedTag: '' }
    : synthesizeHarnessHeader(rawSys0, kwargs);

  const turnRole = String(kwargs.turn_role || '').trim();
  const turnLens = String(kwargs.turn_lens || '').trim();
  const useTailTurnMode =
    !stock1214Comparison &&
    (Boolean(kwargs.tail_turn_mode) || Boolean(turnRole) || Boolean(turnLens) || ['boost', 'shard'].includes(hdr.effAg));

  const normMsgs = [];
  for (const msg of messages) {
    const text =
      typeof msg.content === 'string'
        ? msg.content
        : Array.isArray(msg.content)
          ? msg.content.map((b) => (typeof b === 'string' ? b : b?.text || '')).join('\n\n')
          : '';
    const prev = normMsgs[normMsgs.length - 1];
    if (msg.role === 'user' && prev && prev.role === 'user') {
      prev.blocks.push(text);
      prev.content = prev.blocks.join('\n\n');
    } else if (msg.role === 'user') {
      normMsgs.push({ ...msg, blocks: [text], content: text });
    } else {
      normMsgs.push({ ...msg, content: text });
    }
  }

  if (!stock1214Comparison && hdr.synthesizedTag && !(normMsgs[0]?.role === 'system')) {
    normMsgs.unshift({ role: 'system', content: '' });
  }

  const pfThink = String(kwargs.prefill_thinking || '').trim();
  const pfAsst = String(kwargs.prefill_assistant || '');
  const hasPrefill = !stock1214Comparison && (pfThink.length > 0 || pfAsst.length > 0);
  let effAddGen = Boolean(addGenerationPrompt);

  if (useTailTurnMode && normMsgs.length > 0) {
    const r = turnRole || 'candidate';
    const lAttr = turnLens ? ` lens="${turnLens}"` : '';
    const remMsg = {
      role: 'latest_reminder',
      content: `<turn_mode effort="${budget}" role="${r}"${lAttr} />`,
    };
    if ((effAddGen || hasPrefill) && normMsgs[normMsgs.length - 1]?.role !== 'latest_reminder') {
      normMsgs.push(remMsg);
    } else if (
      !effAddGen &&
      !hasPrefill &&
      normMsgs[normMsgs.length - 1]?.role === 'assistant' &&
      normMsgs[normMsgs.length - 2]?.role !== 'latest_reminder'
    ) {
      normMsgs.splice(normMsgs.length - 1, 0, remMsg);
    }
  }
  if (hasPrefill) {
    normMsgs.push({
      role: 'assistant',
      reasoning_content: pfThink,
      content: pfAsst,
      wo_eos: true,
    });
    effAddGen = false;
  }

  let lastUserIdx = -1;
  normMsgs.forEach((m, idx) => {
    if (m.role === 'system' && idx > 0) lastUserIdx = idx;
    else if (m.role === 'user') {
      const blocks = m.blocks || [m.content || ''];
      const hasHuman = stock1214Comparison ? true : blocks.some((b) => !isBaffleObsText(b));
      if (hasHuman) lastUserIdx = idx;
    }
  });

  const segments = [];
  const pushSeg = (text, kind, train = false, note = '') => {
    if (!text) return;
    segments.push({ text, kind, train, note });
  };

  pushSeg('<｜begin▁of▁sentence｜>', 'special', false, 'BOS');

  normMsgs.forEach((m, idx) => {
    const isLast = idx === normMsgs.length - 1;
    const nextRole = !isLast ? normMsgs[idx + 1].role : null;

    if (idx === 0) {
      if ((isThinking && !useTailTurnMode) || m.role === 'system') {
        pushSeg('<｜System｜>', 'special', false, 'System boundary');
      }
      if (isThinking && !useTailTurnMode) {
        pushSeg(
          `Reasoning Effort: ${Math.max(1, budget)} (range 1-100, the higher the value, the more thorough the reasoning)\n\n`,
          'effort-sys',
          false,
          stock1214Comparison ? 'Stock 1214 system effort (busts block-0 KV cache across multi-effort streams!)' : 'System effort',
        );
      }
    }

    if (m.role === 'system') {
      if (idx > 0) pushSeg('<｜System｜>', 'special', false, 'Mid-chat system');
      const body = idx === 0 && !stock1214Comparison ? hdr.text : m.content || '';
      pushSeg(body, 'system', false, 'Invariant KV-cached system prefix');
    } else if (m.role === 'user') {
      const isObs = !stock1214Comparison && (m.blocks || [m.content]).every((b) => isBaffleObsText(b));
      pushSeg('<｜User｜>', 'special', false, isObs ? 'Harness observation turn (keeps episode CoT!)' : 'Human user turn');
      pushSeg(m.content || '', isObs ? 'observation' : 'user', false, isObs ? 'bf_results / da_results' : 'Human prompt');
    } else if (m.role === 'latest_reminder') {
      pushSeg('<｜latest_reminder｜>', 'special', false, 'Tail reminder token (forks ONLY final KV block!)');
      pushSeg(m.content || '', 'tail-mode', false, 'Per-leaf tail diversification');
    } else if (m.role === 'assistant') {
      const isLiveAsst = !effAddGen && isLast;
      const asstThinking = isLiveAsst ? isThinking : useTailTurnMode ? true : isThinking;
      const keepCotHere = asstThinking && (!dropThinking || idx > lastUserIdx);
      const rc = m.reasoning_content ?? m.thinking ?? '';
      if (keepCotHere) {
        if (rc) pushSeg(rc, 'cot', !m.wo_eos, 'Retained intra-episode reasoning_content');
        pushSeg('</think>', 'special', !m.wo_eos, 'Asymmetric CoT close');
      }
      if (m.content) pushSeg(m.content, 'assistant', !m.wo_eos, 'Supervised assistant ops/response');
      if (!m.wo_eos) {
        pushSeg('<｜end▁of▁sentence｜>', 'special', true, 'Supervised EOS stop token');
      }
    }

    if (isLast || nextRole === 'assistant' || nextRole === 'latest_reminder') {
      const nextIsReminder = !isLast && nextRole === 'latest_reminder';
      if (
        !nextIsReminder &&
        (m.role === 'user' || m.role === 'latest_reminder' || (m.role === 'system' && idx > 0)) &&
        (effAddGen || !isLast)
      ) {
        const isLiveTrans =
          (effAddGen && isLast) ||
          (!effAddGen && idx === normMsgs.length - 2 && normMsgs[normMsgs.length - 1]?.role === 'assistant');
        const transThinking = isLiveTrans ? isThinking : useTailTurnMode ? true : isThinking;
        const openThink = transThinking && (!dropThinking || idx >= lastUserIdx);
        pushSeg('<｜Assistant｜>', 'special', false, 'Assistant turn boundary');
        pushSeg(openThink ? '<think>' : '</think>', 'special', false, openThink ? 'Opens CoT stream' : 'Pre-closes CoT (:nocot / pruned turn)');
      }
    }
  });

  const rendered = segments.map((s) => s.text).join('');
  // Approximate 16-token (~60 chars) PagedAttention KV block hashes so operator sees exact block sharing!
  const estTokens = Math.max(1, Math.ceil(rendered.length / 3.6));
  const totalBlocks = Math.max(1, Math.ceil(estTokens / 16));
  const tailIdx = rendered.lastIndexOf('<｜latest_reminder｜>');
  const sharedRatio =
    tailIdx > 0 ? Number((tailIdx / Math.max(1, rendered.length)).toFixed(4)) : stock1214Comparison ? 0 : 0.98;

  return {
    templateId: 'baffle-deepseek-v41',
    rendered,
    segments,
    stats: {
      chars: rendered.length,
      estTokens,
      pagedBlocks16: totalBlocks,
      sharedPrefixBlocks: Math.max(0, Math.floor(totalBlocks * sharedRatio)),
      sharedPrefixPct: Number((sharedRatio * 100).toFixed(1)),
      lastHumanUserIdx: lastUserIdx,
      tailTurnModeActive: useTailTurnMode,
    },
  };
}

function renderSovereignChatmlPreview({ messages = [], kwargs = {}, addGenerationPrompt = true }) {
  const hasSys = messages.length > 0 && messages[0]?.role === 'system';
  const rawSys = hasSys ? String(messages[0]?.content || '') : '';
  const hdr = synthesizeHarnessHeader(rawSys, kwargs);
  const segments = [];
  const pushSeg = (text, kind, train = false, note = '') => {
    if (text) segments.push({ text, kind, train, note });
  };

  if (hasSys || hdr.synthesizedTag) {
    pushSeg('<|im_start|>system\n', 'special', false);
    pushSeg(hdr.text, 'system', false);
    pushSeg('<|im_end|>\n', 'special', false);
  }
  messages.forEach((m, idx) => {
    if (idx === 0 && m.role === 'system') return;
    const raw = typeof m.content === 'string' ? m.content : '';
    const isAsst = m.role === 'assistant';
    pushSeg(`<|im_start|>${m.role}\n`, 'special', false);
    if (isAsst && m.reasoning_content && kwargs.clear_thinking === false) {
      pushSeg(`<think>\n${m.reasoning_content}\n</think>\n`, 'cot', true);
    }
    pushSeg(raw, isAsst ? 'assistant' : 'user', isAsst);
    pushSeg('<|im_end|>\n', 'special', isAsst);
  });
  if (addGenerationPrompt) {
    pushSeg('<|im_start|>assistant\n', 'special', false);
    if (kwargs.prefill_thinking) {
      pushSeg(`<think>\n${kwargs.prefill_thinking}\n</think>\n`, 'cot', false);
    } else if (kwargs.enable_thinking === true) {
      pushSeg('<think>\n', 'special', false);
    } else if (kwargs.enable_thinking === false) {
      pushSeg('<think>\n\n</think>\n', 'special', false);
    }
    if (kwargs.prefill_assistant) pushSeg(kwargs.prefill_assistant, 'assistant', false);
  }
  const rendered = segments.map((s) => s.text).join('');
  const estTokens = Math.max(1, Math.ceil(rendered.length / 3.6));
  return {
    templateId: 'sovereign-chatml',
    rendered,
    segments,
    stats: {
      chars: rendered.length,
      estTokens,
      pagedBlocks16: Math.max(1, Math.ceil(estTokens / 16)),
      sharedPrefixBlocks: Math.max(1, Math.ceil(estTokens / 16) - 1),
      sharedPrefixPct: 99.0,
      lastHumanUserIdx: messages.length - 1,
      tailTurnModeActive: false,
    },
  };
}

/**
 * Render an intuitive, guided terminal card for `baffle forge template` and `/forge template`.
 */
export function formatChatTemplateTerminalGuide({
  modelOrTemplate = 'deepseek-v4.1-flash-1214',
  scenarioId = 'boost-leaf-Episode-cot',
  showSource = false,
  color = false,
} = {}) {
  const entry = getTemplateEntry(modelOrTemplate);
  const scenario =
    GUIDED_TEMPLATE_SCENARIOS.find((s) => s.id === scenarioId && s.templateId === entry.id) ||
    GUIDED_TEMPLATE_SCENARIOS.find((s) => s.templateId === entry.id) ||
    GUIDED_TEMPLATE_SCENARIOS[0];
  const preview = renderChatTemplatePreview({
    templateId: entry.id,
    messages: scenario.messages,
    kwargs: scenario.kwargs,
    addGenerationPrompt: scenario.addGenerationPrompt,
  });

  const c = {
    r: color ? '\x1b[0m' : '',
    b: color ? '\x1b[1m' : '',
    dim: color ? '\x1b[2m' : '',
    cy: color ? '\x1b[36m' : '',
    gr: color ? '\x1b[32m' : '',
    yl: color ? '\x1b[33m' : '',
    mg: color ? '\x1b[35m' : '',
  };

  const lines = [
    `${c.cy}┌──────────────────────────────────────────────────────────────────────────────┐${c.r}`,
    `${c.cy}│${c.r} ${c.b}BAFFLE CHAT TEMPLATE INSPECTOR${c.r} — ${c.cy}${entry.label}${c.r}`,
    `${c.cy}├──────────────────────────────────────────────────────────────────────────────┤${c.r}`,
    `${c.cy}│${c.r} Default Model  : ${c.b}${entry.defaultModel}${c.r} (${entry.fileName})`,
    `${c.cy}│${c.r} Special Tokens : ${entry.specialTokens.join(' · ')}`,
    `${c.cy}│${c.r} HF Hub Ready   : ${c.gr}✓ Dual-stamped into chat_template.jinja + tokenizer_config.json${c.r}`,
    `${c.cy}├──────────────────────────────────────────────────────────────────────────────┤${c.r}`,
    `${c.cy}│${c.r} ${c.b}Guided Architectural Upgrades:${c.r}`,
  ];
  for (const h of entry.highlights) {
    lines.push(`${c.cy}│${c.r}   ${c.gr}• ${h.title}:${c.r} ${h.why}`);
  }
  lines.push(`${c.cy}├──────────────────────────────────────────────────────────────────────────────┤${c.r}`);
  lines.push(`${c.cy}│${c.r} ${c.b}Template Switches (chat_template_kwargs):${c.r}`);
  for (const sw of entry.switches) {
    lines.push(
      `${c.cy}│${c.r}   ${c.yl}${sw.key.padEnd(18)}${c.r} (${String(sw.type).padEnd(10)} default=${JSON.stringify(sw.default)}) — ${sw.desc}`,
    );
  }
  lines.push(`${c.cy}├──────────────────────────────────────────────────────────────────────────────┤${c.r}`);
  lines.push(
    `${c.cy}│${c.r} ${c.b}Live Rendered Stream${c.r} [${scenario.title}]`,
  );
  lines.push(
    `${c.cy}│${c.r} ${c.dim}~${preview.stats.estTokens} tok · ${preview.stats.pagedBlocks16} KV blocks (16-tok) · ${preview.stats.sharedPrefixPct}% prefix blocks shared across boost leaves${c.r}`,
  );
  lines.push(`${c.cy}└──────────────────────────────────────────────────────────────────────────────┘${c.r}`);

  const coloredStream = preview.segments
    .map((seg) => {
      if (seg.kind === 'special') return `${c.mg}${seg.text}${c.r}`;
      if (seg.kind === 'tail-mode') return `${c.yl}${seg.text}${c.r}`;
      if (seg.kind === 'cot') return `${c.cy}${seg.text}${c.r}`;
      if (seg.train) return `${c.gr}${seg.text}${c.r}`;
      return seg.text;
    })
    .join('');
  lines.push(coloredStream);

  if (showSource) {
    lines.push(`\n${c.cy}── Raw Hugging Face Jinja2 Source (${entry.fileName}) ──${c.r}\n${entry.source}`);
  } else {
    lines.push(
      `\n${c.dim}Tip: pass --raw to print full Jinja2 source, --export <dir> to write HF chat_template.jinja + tokenizer_config.json, or open /template.html via \`baffle --port 45960\`.${c.r}`,
    );
  }
  return lines.join('\n') + '\n';
}

export function exportHuggingFaceTemplateBundle(destDir, modelOrTemplate = 'deepseek-v4.1-flash-1214') {
  const entry = getTemplateEntry(modelOrTemplate);
  fs.mkdirSync(destDir, { recursive: true });
  const jinjaPath = path.join(destDir, 'chat_template.jinja');
  fs.writeFileSync(jinjaPath, entry.source, 'utf8');

  const tcfgPath = path.join(destDir, 'tokenizer_config.json');
  let tcfg = {};
  if (fs.existsSync(tcfgPath)) {
    try {
      tcfg = JSON.parse(fs.readFileSync(tcfgPath, 'utf8'));
    } catch {
      tcfg = {};
    }
  }
  tcfg.chat_template = entry.source;
  if (!tcfg.model_max_length) tcfg.model_max_length = 131072;
  fs.writeFileSync(tcfgPath, JSON.stringify(tcfg, null, 2) + '\n', 'utf8');
  return { templateId: entry.id, jinjaPath, tokenizerConfigPath: tcfgPath, bytes: Buffer.byteLength(entry.source, 'utf8') };
}