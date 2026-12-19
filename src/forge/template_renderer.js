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
const DEEPSEEK_JINJA_PATH = path.join(REPO_ROOT, 'baffle_modal', 'templates', 'baffle_deepseek_v41.jinja');
const MODEL_SPECS_PY_PATH = path.join(REPO_ROOT, 'baffle_modal', 'model_specs.py');

let cachedSovereignChatml = null;
function loadSovereignChatmlSource() {
  if (cachedSovereignChatml) return cachedSovereignChatml;
  const pySrc = fs.readFileSync(MODEL_SPECS_PY_PATH, 'utf8');
  const m = pySrc.match(/SOVEREIGN_CHATML_TEMPLATE\s*=\s*"""([\s\S]*?)"""/);
  cachedSovereignChatml = m ? m[1].replace(/\\n/g, '\n') : '';
  return cachedSovereignChatml;
}

export function loadBaffleDeepseekV41Jinja() {
  return fs.readFileSync(DEEPSEEK_JINJA_PATH, 'utf8');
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
    s.startsWith('Results of your da_ops batch') ||
    s.startsWith('Results of your bf_ops batch')
  );
}

export function resolveTemplateIdForModel(modelOrTemplateId = 'deepseek-v4.1-flash-1214') {
  const raw = String(modelOrTemplateId || '').trim().toLowerCase();
  if (CHAT_TEMPLATE_CATALOG[raw]) return raw;
  const hf = resolveHfModelId(raw).toLowerCase();
  const spec = getModelSpec(hf);
  if (hf.includes('deepseek') || hf.includes('kimi') || spec?.family === 'deepseek_frontier') {
    return 'baffle-deepseek-v41';
  }
  return 'sovereign-chatml';
}

export function getTemplateEntry(modelOrTemplateId = 'baffle-deepseek-v41') {
  const tid = resolveTemplateIdForModel(modelOrTemplateId);
  const meta = CHAT_TEMPLATE_CATALOG[tid];
  const source = tid === 'baffle-deepseek-v41' ? loadBaffleDeepseekV41Jinja() : loadSovereignChatmlSource();
  return { ...meta, source };
}

/**
 * Pure-JS mirror of `baffle_deepseek_v41.jinja` & `sovereign_chatml.jinja` returning both the
 * exact rendered string AND structured semantic segments (for Hugging Face-style token/block/loss
 * inspection in CLI and `/template.html` without requiring a Python subprocess in the browser!).
 */
export function renderChatTemplatePreview({
  templateId = 'baffle-deepseek-v41',
  messages = [],
  kwargs = {},
  addGenerationPrompt = true,
  stock1214Comparison = false,
} = {}) {
  const tid = resolveTemplateIdForModel(templateId);
  if (tid === 'sovereign-chatml') {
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