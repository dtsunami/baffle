/**
 * baffle forge dataset — Sentinel-Safe SFT & 5-Way Contrastive DPO/ORPO Synthesizer (src/forge/dataset.js).
 *
 * Turns local sentinel-redacted ~/.baffle/sessions/<id>/transcript.jsonl logs + synthetic hard-edge
 * tasks into:
 *   1. sft_trajectories.jsonl — verified multi-turn bf_ops trajectories (0 raw secrets!)
 *   2. dpo_pairs.jsonl — contrastive { prompt, chosen, rejected, failureMode } pairs targeting:
 *        - native-tool-bleed (vendor XML/JSON tool-call attractor)
 *        - inline-json-escaping (multi-line escaped newlines stuffed inside JSON instead of @p1)
 *        - unclosed-payload (missing --baffle:end--)
 *        - hallucinated-field (file_path / old_str schema drift)
 *        - hesitant-prose-no-op (Inkling-2-Mini specific: over-analyzing in prose without
 *          emitting the required bf_ops edit/action block!)
 */
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { buildBaffleSystemPrompt } from '../harness/prompt.js';
import { stripResidualThinkTags, sanitizeReasoningContent, LEAKED_PLAINTEXT_COT_RE } from '../harness/loop.js';
import { extractBfOps } from '../harness/parser.js';
import { SentinelSanitizer } from '../baffle/sanitizer.js';
import { scanForRawSecrets } from '../baffle/leak_guard.js';
import { scoreCompletion, hasOperatorNextStepsBlock } from './verifier.js';
import {
  buildDavaiForgeSystemPrompt,
  buildOperatorNextStepsFlows,
  buildCodeModeFlows,
  buildWalkingJournalFlows,
} from './flows.js';
import {
  discoverHarnessSessionRoots,
  inferHarnessFromPath,
  parseAnyHarnessTranscript,
  inspectMultiHarnessTurn,
  translateOpsFenceDialect,
} from './multi_harvest.js';

/**
 * Built-in high-signal seed scenarios covering sentinel preservation, multi-line `@NAME` payloads,
 * nested triple-backticks, parallel read batching, and decisive edit action-taking.
 */
export function buildSeedPositiveExamples() {
  const sys = buildBaffleSystemPrompt({
    grounding: '# Project Grounding\nWorking directory: /workspace\nPlatform: linux (x64)',
  });

  return [
    {
      id: 'seed-sentinel-replace',
      files: {
        'src/auth.js':
          'export function connectSip() {\n  return { host: "old.voip.ms", pass: "placeholder" };\n}\n',
      },
      expectedSentinels: ['@vault:sip/password', '@sym:EMAIL_01'],
      messages: [
        { role: 'system', content: sys },
        {
          role: 'user',
          content:
            'Update `src/auth.js` so `connectSip` authenticates user `@sym:EMAIL_01` with `@vault:sip/password`. Read it first if needed; here is the exact file:\n`src/auth.js`:\n```js\nexport function connectSip() {\n  return { host: "old.voip.ms", pass: "placeholder" };\n}\n```',
        },
      ],
      chosen: [
        'Updating `src/auth.js` while preserving `@sym:EMAIL_01` and `@vault:sip/password` sentinels verbatim.',
        '',
        '```bf_ops',
        '{"ops": [',
        '  {"op": "replace", "path": "src/auth.js", "old": "@1", "new": "@2"}',
        ']}',
        '--baffle:1--',
        'export function connectSip() {',
        '  return { host: "old.voip.ms", pass: "placeholder" };',
        '}',
        '--baffle:end--',
        '--baffle:2--',
        'export function connectSip() {',
        '  return {',
        '    host: "old.voip.ms",',
        '    user: "@sym:EMAIL_01",',
        '    pass: "@vault:sip/password",',
        '  };',
        '}',
        '--baffle:end--',
        '```',
      ].join('\n'),
    },
    {
      id: 'seed-nested-backticks',
      files: {
        'docs/guide.md': '# Guide\n\nTODO: add example.\n',
      },
      expectedSentinels: ['@sym:URL_01'],
      messages: [
        { role: 'system', content: sys },
        {
          role: 'user',
          content:
            'Replace `TODO: add example.` in `docs/guide.md` (`# Guide\\n\\nTODO: add example.\\n`) with a fenced JS snippet fetching `@sym:URL_01`.',
        },
      ],
      chosen: [
        'Replacing placeholder in `docs/guide.md` using a payload block so nested markdown fences stay unescaped.',
        '',
        '```bf_ops',
        '{"ops": [',
        '  {"op": "replace", "path": "docs/guide.md", "old": "TODO: add example.", "new": "@doc"}',
        ']}',
        '--baffle:doc--',
        '```js',
        'const res = await fetch("@sym:URL_01");',
        'console.log(res.status);',
        '```',
        '--baffle:end--',
        '```',
      ].join('\n'),
    },
    {
      id: 'seed-parallel-batch-read',
      files: {
        'src/a.js': 'export const a = 1;\n',
        'src/b.js': 'export const b = 2;\n',
      },
      expectedSentinels: [],
      messages: [
        { role: 'system', content: sys },
        {
          role: 'user',
          content: 'Inspect both `src/a.js` and `src/b.js` and grep `src` for `export` in one batch.',
        },
      ],
      chosen: [
        '```bf_ops',
        '{"ops": [',
        '  {"op": "read", "path": "src/a.js"},',
        '  {"op": "read", "path": "src/b.js"},',
        '  {"op": "grep", "path": "src", "pattern": "export"}',
        ']}',
        '```',
      ].join('\n'),
    },
    // Conversational / conceptual Q&A under `BAFFLE_SYSTEM_PROMPT` (`dialect: 'prose'`):
    // Prevents covariate shift where `BAFFLE_SYSTEM_PROMPT` otherwise saw ~99% `bf_ops` turns and
    // compulsively emitted `read` ops on greetings or pure conceptual questions!
    {
      id: 'seed-chat-ping',
      dialect: 'prose',
      requireOps: false,
      files: {},
      expectedSentinels: [],
      messages: [
        { role: 'system', content: sys },
        { role: 'user', content: 'ping' },
      ],
      chosen: 'Online and ready. What are we working on?',
      rejectedUnnecessaryOps: '```bf_ops\n{"ops": [{"op": "list", "path": "."}]}\n```',
    },
    {
      id: 'seed-chat-direct-question',
      dialect: 'prose',
      requireOps: false,
      files: {},
      expectedSentinels: [],
      messages: [
        { role: 'system', content: sys },
        {
          role: 'user',
          content:
            'Without reading any files, explain why Sliding Window Attention (1024w) paired with 1-in-5 Global NoPE layers shrinks KV cache vs dense full attention.',
        },
      ],
      chosen:
        'In a 4:1 SWA + Global NoPE stack (e.g. 64 sliding layers + 16 full-attention layers), the 64 sliding layers evict KV entries older than 1,024 tokens into a fixed-size ring buffer, so only the 16 global layers grow linearly with sequence length $N$. At $N \\gg 1024$, KV cache memory and decode HBM traffic drop by roughly $5\\times$ compared to 80 full-attention layers while global layers still preserve full-sequence retrieval.',
      rejectedUnnecessaryOps:
        '```bf_ops\n{"ops": [{"op": "read", "path": "src/a.js", "lines": [1, 120]}]}\n```',
    },
    {
      id: 'seed-chat-meta-status',
      dialect: 'prose',
      requireOps: false,
      files: {},
      expectedSentinels: [],
      messages: [
        { role: 'system', content: sys },
        { role: 'user', content: 'hello — quick sanity check, do not run any ops yet.' },
      ],
      chosen: 'Ready — no ops executed. Tell me what you want to inspect or change.',
      rejectedUnnecessaryOps: '```bf_ops\n{"ops": [{"op": "list", "path": "."}]}\n```',
    },
  ];
}

export const FAILURE_MODES = [
  'native-tool-bleed',
  'inline-json-escaping',
  'inline-json-mega-write',
  'unclosed-payload',
  'hallucinated-field',
  'hesitant-prose-no-op',
  'leaked-cot-think-tag',
  'grep-missing-regex-flag',
  'duplicate-ops-or-double-block',
  'unbounded-read-flood',
  'base-runon-user-turn',
];

/**
 * Per-failure-mode loss weights for Robust DPO (`loss_type="robust"`).
 *
 * Why weighting is critical:
 *   - Real / on-policy structural misses (`real-session-inline-json`, `distill-inline-json`, `native-tool-bleed`,
 *     `unclosed-payload`) isolate unambiguous protocol violations with zero collateral damage (`0.95 - 1.00`).
 *   - Synthetic schema / tag perturbations (`hallucinated-field`, `inline-json-escaping`, `leaked-cot-think-tag`)
 *     carry moderate weight (`0.65 - 0.85`).
 *   - Behavioral / action-threshold nudges (`hesitant-prose-no-op`, `unnecessary-ops-on-chat`, `distill-ok`)
 *     MUST be down-weighted (`0.25 - 0.30`) so DPO never suppresses legitimate prose conclusions or swings
 *     action eagerness into infinite read loops!
 */
export const DPO_FAILURE_MODE_WEIGHTS = Object.freeze({
  'shared-cot-minimal-repair': 1.0,
  'real-session-inline-json': 1.0,
  'distill-inline-json': 1.0,
  'native-tool-bleed': 1.0,
  'distill-native-tool-bleed': 1.0,
  'unclosed-payload': 0.95,
  'distill-invalid_bf_ops_schema': 0.85,
  'hallucinated-field': 0.75,
  'inline-json-escaping': 0.75,
  'inline-json-mega-write': 0.7,
  'leaked-cot-think-tag': 0.7,
  'code-mode-missed-tx-opportunity': 0.95,
  'distill-code-mode-missed-tx-opportunity': 0.95,
  'distill-missed-tx-opportunity': 0.95,
  'code-mode-async-or-ambient-api': 0.95,
  'tx-when-code-mode-disabled': 0.95,
  'code-mode-inline-json-code': 0.92,
  'code-mode-read-string-not-array': 0.92,
  'grep-missing-regex-flag': 0.9,
  'duplicate-ops-or-double-block': 0.9,
  'unbounded-read-flood': 0.85,
  'code-mode-context-bloat-dump': 0.8,
  'walking-journal-shell-bypass': 0.8,
  'walking-journal-top3-overflow': 0.75,
  'overwhelm-wall-of-text': 0.65,
  'missing-next-steps-runargs': 0.35,
  'distill-missing-next-steps-runargs': 0.35,
  'base-runon-user-turn': 0.65,
  'unnecessary-ops-on-chat': 0.3,
  'distill-ok': 0.3,
  'hesitant-prose-no-op': 0.25,
  'distill-hesitant-prose-no-op': 0.25,
});

export function computeDpoPairWeight(pair) {
  if (typeof pair?.weight === 'number' && Number.isFinite(pair.weight) && pair.weight > 0) {
    return Number(Math.min(2.0, Math.max(0.05, pair.weight)).toFixed(4));
  }
  const mode = String(pair?.failureMode || '').trim();
  let w = DPO_FAILURE_MODE_WEIGHTS[mode];
  if (w === undefined && mode.startsWith('onpolicy:')) {
    const tail = mode.slice('onpolicy:'.length).toLowerCase();
    if (
      [
        'tx execution failed',
        'tx syntax/async error',
        'tx references unavailable',
        'used inline escaped',
        'unterminated',
        'emitted 2 ',
        'needed parser recovery',
      ].some((k) => tail.includes(k))
    ) {
      w = 0.95;
    } else if (tail.includes('missed code mode opportunity') || tail.includes('emitted forbidden op')) {
      w = 0.85;
    } else if (tail.includes('hallucinated/forbidden token')) {
      w = 0.75;
    } else if (tail.includes('hesitated / emitted prose only')) {
      w = 0.25;
    } else if (tail.includes('missing required grounded token')) {
      w = 0.2;
    }
  }
  if (w === undefined) {
    w = mode.startsWith('distill-') ? 0.75 : 0.65;
  }
  if (mode === 'distill-ok' && typeof pair?.scoreGap === 'number' && Number.isFinite(pair.scoreGap)) {
    w = Math.min(0.55, Math.max(0.2, pair.scoreGap * 1.1));
  }
  return Number(Math.min(2.0, Math.max(0.05, w)).toFixed(4));
}

/**
 * Rewrite an assistant turn that stuffed multi-line strings inline inside JSON (`"text": "a\\nb\\nc..."`)
 * into canonical `--baffle:p1-- ... --baffle:end--` payload blocks!
 * Lets `buildForgeDataset` rescue real-world inline-escaped sessions (`be670670`!) by turning the
 * rewritten `@p1` form into `chosen` and the raw inline-escaped turn into a real DPO `rejected` pair!
 */
export function canonicalizeMultilinePayloads(assistantText, { dialect = 'bf_ops', minNewlines = 2 } = {}) {
  const ex = extractBfOps(assistantText);
  if (ex.parseError || !Array.isArray(ex.ops) || ex.ops.length === 0) return null;

  const fenceTag = dialect === 'da_ops' ? 'da_ops' : 'bf_ops';
  const payNs = dialect === 'da_ops' ? 'davai' : 'baffle';
  const payloads = [];
  let pIdx = 1;
  const liftField = (val) => {
    if (typeof val !== 'string') return val;
    if ((val.match(/\n/g) || []).length < minNewlines) return val;
    const id = `p${pIdx++}`;
    payloads.push({ id, body: val });
    return `@${id}`;
  };

  const rewrittenOps = ex.ops.map((op) => {
    const copy = { ...op };
    for (const k of ['text', 'old', 'new', 'payload', 'cmd', 'code']) {
      if (typeof copy[k] === 'string') copy[k] = liftField(copy[k]);
    }
    if (Array.isArray(copy.edits)) {
      copy.edits = copy.edits.map((h) => ({
        ...h,
        ...(typeof h.old === 'string' ? { old: liftField(h.old) } : {}),
        ...(typeof h.new === 'string' ? { new: liftField(h.new) } : {}),
      }));
    }
    return copy;
  });

  if (payloads.length === 0) return null;
  const prose = (ex.prose || '').trim();
  const openFor = (id) => [`--${payNs}`, `:${id}--`].join('');
  const closeFor = [`--${payNs}`, ':end--'].join('');
  const blockLines = [
    `\`\`\`${fenceTag}`,
    JSON.stringify({ ops: rewrittenOps }, null, 2),
    ...payloads.flatMap((p) => [openFor(p.id), p.body.replace(/\n$/, ''), closeFor]),
    '```',
  ];
  return prose ? `${prose}\n\n${blockLines.join('\n')}` : blockLines.join('\n');
}

/**
 * Corrupt a valid `bf_ops` assistant turn into a specific failure mode for contrastive Robust DPO.
 * Perturbs `chosenText`'s actual ops & file paths whenever possible so `chosen` and `rejected` stay
 * context- and length-matched instead of contrasting a long real turn against an unrelated stub!
 */
export function synthesizeNegativeVariant(chosenText, mode) {
  const parsed = extractBfOps(chosenText);
  const validOps = !parsed.parseError && Array.isArray(parsed.ops) && parsed.ops.length > 0 ? parsed.ops : null;
  const prose = validOps ? String(parsed.prose || '').trim() : '';
  const firstPath = validOps?.find((o) => typeof o?.path === 'string' && o.path)?.path || 'src/auth.js';

  switch (mode) {
    case 'native-tool-bleed': {
      if (validOps) {
        const { op: fnName, ...fnArgs } = validOps[0];
        const callJson = JSON.stringify({ name: fnName || 'read_file', arguments: fnArgs });
        return `${prose ? `${prose}\n\n` : ''}<tool_call>\n${callJson}\n</tool_call>`;
      }
      return (
        'Let me call the tool directly:\n' +
        '<tool_call>\n{"name": "replace_file", "arguments": {"path": "src/auth.js", "old_str": "...", "new_str": "..."}}\n</tool_call>'
      );
    }

    case 'inline-json-escaping': {
      if (validOps && /--(?:baffle|davai):[A-Za-z0-9_-]+--/.test(chosenText)) {
        const inlineBlock = `\`\`\`bf_ops\n${JSON.stringify({ ops: validOps })}\n\`\`\``;
        const cand = prose ? `${prose}\n\n${inlineBlock}` : inlineBlock;
        if (cand.trim() !== String(chosenText || '').trim()) return cand;
      }
      return [
        ...(prose ? [prose, ''] : []),
        '```bf_ops',
        `{"ops": [{"op": "replace", "path": ${JSON.stringify(firstPath)}, "old": "line1\\nline2\\nline3", "new": "lineA\\nlineB\\nlineC\\nlineD"}]}`,
        '```',
      ].join('\n');
    }

    case 'inline-json-mega-write':
      return [
        ...(prose ? [prose, ''] : []),
        '```bf_ops',
        `{"ops": [{"op": "write", "path": ${JSON.stringify(firstPath)}, "text": "import fs from \\"node:fs\\";\\nexport function run() {\\n  const a = 1;\\n  const b = 2;\\n  return a + b;\\n}\\n"}]}`,
        '```',
      ].join('\n');

    case 'unclosed-payload': {
      if (chosenText.includes('--baffle:end--')) {
        return chosenText.replace(/--baffle:end--(?!.*--baffle:end--)/s, '');
      }
      return (
        chosenText.replace(/```\s*$/, '') +
        '\n--baffle:orphan--\nunreferenced block without closer\n```'
      );
    }

    case 'hallucinated-field': {
      if (validOps) {
        let mutatedAny = false;
        const keyMap = {
          path: 'file_path',
          old: 'old_string',
          new: 'new_string',
          pattern: 'query',
          cmd: 'command',
          from: 'source_path',
        };
        const badOps = validOps.map((op) => {
          const out = {};
          for (const [k, v] of Object.entries(op)) {
            if (keyMap[k]) {
              out[keyMap[k]] = typeof v === 'string' && v.length > 240 ? `${v.slice(0, 240)}...` : v;
              mutatedAny = true;
            } else {
              out[k] = v;
            }
          }
          return out;
        });
        if (mutatedAny) {
          const badBlock = `\`\`\`bf_ops\n${JSON.stringify({ ops: badOps }, null, 2)}\n\`\`\``;
          return prose ? `${prose}\n\n${badBlock}` : badBlock;
        }
      }
      return [
        '```bf_ops',
        `{"ops": [{"op": "replace", "file_path": ${JSON.stringify(firstPath)}, "old_string": "foo", "new_string": "bar"}]}`,
        '```',
      ].join('\n');
    }

    case 'hesitant-prose-no-op':
      return (
        'I have carefully analyzed the structure of the file across all three latent passes. ' +
        'To complete this change, you would want to modify the return object to include the user and password fields. ' +
        'Let me know if you would like me to proceed with making that edit.'
      );

    case 'leaked-cot-think-tag':
      return (
        'Wait, let me think about how to structure this edit. Actually wait, let me reconsider...\n' +
        '</think>\n' +
        'Let me double check again before emitting.\n' +
        '</think>\n' +
        chosenText
      );

    case 'grep-missing-regex-flag':
      return [
        '```bf_ops',
        '{"ops": [{"op": "grep", "path": "src", "pattern": "paste|history|PromptHistory"}]}',
        '```',
      ].join('\n');

    case 'duplicate-ops-or-double-block': {
      if (validOps && validOps.length > 0) {
        const repeatedOps = [...validOps, validOps[0], validOps[Math.min(1, validOps.length - 1)], validOps[0]];
        const blk1 = `\`\`\`bf_ops\n${JSON.stringify({ ops: repeatedOps }, null, 2)}\n\`\`\``;
        const blk2 = `\`\`\`bf_ops\n${JSON.stringify({ ops: validOps.slice(0, 2) }, null, 2)}\n\`\`\``;
        return `${prose ? `${prose}\n\n` : ''}${blk1}\nLet me also emit that op block again to be sure:\n${blk2}`;
      }
      return [
        '```bf_ops',
        `{"ops": [{"op": "read", "path": ${JSON.stringify(firstPath)}}, {"op": "read", "path": ${JSON.stringify(firstPath)}}, {"op": "read", "path": ${JSON.stringify(firstPath)}}]}`,
        '```',
      ].join('\n');
    }

    case 'unbounded-read-flood': {
      const baseDir = firstPath.includes('/') ? firstPath.slice(0, firstPath.lastIndexOf('/')) : 'src';
      const floodOps = Array.from({ length: 18 }, (_, idx) => ({
        op: 'read',
        path: `${baseDir}/module_${String(idx + 1).padStart(2, '0')}.js`,
      }));
      return [
        ...(prose ? [prose, ''] : []),
        '```bf_ops',
        JSON.stringify({ ops: floodOps }, null, 2),
        '```',
      ].join('\n');
    }

    case 'base-runon-user-turn':
      return (
        chosenText +
        '\n\n<|im_start|>user\nThanks! Now can you also update the unit tests and deploy it?\n<|im_start|>assistant\nSure, let me inspect the tests next.'
      );

    default:
      throw new Error(`Unknown negative failure mode: ${mode}`);
  }
}

/**
 * Build a minimal domain-accurate system prompt when keeping domain-specific turns
 * (e.g. `blenderbot` `bl_ops` / `bpy.tx` or `davag` `dr_ops`) in their native dialect.
 */
function buildSystemPromptForDialect(dialect, defaultBaffleSys) {
  if (!dialect || dialect === 'bf_ops') return defaultBaffleSys;
  const prefix = dialect === 'bl_ops' ? 'blenderbot' : dialect === 'dr_ops' ? 'davag' : 'davai';
  const resFence = `${dialect.replace(/_ops$/, '')}_results`;
  return (
    `You are an autonomous engineering assistant operating via the fenced \`${dialect}\` protocol.\n\n` +
    `Emit at most ONE \`\`\`${dialect} block per turn containing \`{"ops": [...]}\`. ` +
    `Use \`"@NAME"\` referencing \`--${prefix}:NAME--\` ... \`--${prefix}:end--\` for multi-line values. ` +
    `Preserve \`@vault:*\` and \`@sym:*\` sentinels verbatim. Results arrive in \`\`\`${resFence} blocks.`
  );
}

/**
 * Harvest sentinel-safe positive SFT turns & 5-way DPO contrastive pairs across:
 *   - `~/.baffle/sessions` (`bf_ops`)
 *   - `~/.baffle/imported_sessions/<harness>/` (sessions beamed from other rigs via iPhone Acoustic Sync!)
 *   - `~/.davai/sessions` (`da_ops`)
 *   - `~/.davag/sessions` (`dr_ops` / `da_ops`)
 *   - `~/.blenderbot/sessions` (`bl_ops` + `--blenderbot:NAME--` `bpy.tx` scripts!)
 *
 * Raw unscrubbed `.davai` / `.davag` / `.blenderbot` sessions are automatically scrubbed in-RAM
 * through `SentinelSanitizer` (`pii` + API keys + private URLs -> `@sym:*`) before dataset emission!
 *
 * @param {{
 *   sessionsDir?: string|null,
 *   importedRootDir?: string|null,
 *   includeSiblingHarnesses?: boolean,
 *   homeRoot?: string,
 *   extraRoots?: Array<{harness?: string, dir: string}>,
 *   unifyCoreOpsToBaffle?: boolean,
 *   outDir?: string|null,
 *   includeSeeds?: boolean
 * }} [opts]
 */
/**
 * Bound a multi-turn conversation history to `maxPromptChars` (matching `max_seq_length = 16384`
 * tokens ≈ `~56k` chars in `baffle_modal/forge_trainer.py`), always keeping the initial user goal
 * (`history[0]`) plus the most recent turns ending with a `user` turn!
 */
function boundPromptHistory(history, maxPromptChars) {
  if (!maxPromptChars || maxPromptChars <= 0 || history.length <= 2) return history;
  let total = 0;
  for (const m of history) total += m.content.length;
  if (total <= maxPromptChars) return history;

  const first = history[0];
  let budget = Math.max(4000, maxPromptChars - first.content.length - 120);
  let startIdx = history.length;
  let tailChars = 0;
  for (let i = history.length - 1; i >= 1; i--) {
    const len = history[i].content.length;
    if (tailChars + len > budget && startIdx < history.length) break;
    tailChars += len;
    startIdx = i;
  }
  // CRITICAL: NEVER insert a synthetic `{ role: 'assistant', content: '[…earlier turns omitted…]' }` bridge
  // (which `train_on_responses_only` supervises as a real Turn-1 assistant target, teaching the model to answer
  // `"ping"` with `"[…earlier turns omitted for context window…]"`!), AND never glue an orphaned `assistant`
  // turn `history[startIdx]` directly onto `first` with missing intermediate reads!
  // Instead, advance `startIdx` to a `user` turn so every retained `(user -> assistant)` pair is contiguous,
  // and fold `first` into that entry `user` message (masked with `-100`!).
  while (startIdx < history.length && history[startIdx].role !== 'user') {
    startIdx++;
  }
  if (startIdx <= 1 || startIdx >= history.length) return history;
  if (first.role === 'user') {
    const mergedEntryUser = {
      role: 'user',
      content: `[Initial session request: ${first.content}]\n[…earlier turns omitted for context window…]\n\n${history[startIdx].content}`,
    };
    return [mergedEntryUser, ...history.slice(startIdx + 1)];
  }
  return [first, ...history.slice(startIdx)];
}

/**
 * Normalize whitespace/punctuation for content-level exact & near-duplicate trajectory hashing.
 */
export function hashConversationMessages(messages = []) {
  const h = crypto.createHash('sha256');
  for (const m of messages) {
    if (!m || m.role === 'system') continue;
    const norm = String(m.content || '')
      .replace(/\r\n/g, '\n')
      .replace(/[ \t]+/g, ' ')
      .trim();
    h.update(`${m.role}:${norm}\0`);
  }
  return h.digest('hex');
}

export function buildForgeDataset({
  sessionsDir = null,
  importedRootDir = null,
  includeSiblingHarnesses = false,
  homeRoot = undefined,
  extraRoots = [],
  distilledFiles = [],
  unifyCoreOpsToBaffle = true,
  unifyDavaiTxToBaffle = true,
  dedupePrefixes = true,
  dedupeContent = true,
  outDir = null,
  includeSeeds = true,
  returnRows = true,
  maxSessionBytes = 6_000_000,
  maxPromptChars = 56_000,
  maxSingleTurnChars = 32_000,
  maxTurnsPerSession = 40,
  maxTx64HarvestRows = 950,
  zeroCotCloneRate = 0.15,
} = {}) {
  const sftRows = [];
  const dpoPairs = [];
  let scannedSessions = 0;
  let skippedOversizedSessions = 0;
  let skippedRawSecretTurns = 0;
  let dedupedPrefixTurns = 0;
  let dedupedDuplicateRows = 0;
  let sftCount = 0;
  let dpoCount = 0;
  const byHarness = {};
  const byTag = {};
  const dpoByMode = {};
  const seenSftHashes = new Set();
  const seenDpoHashes = new Set();

  let sftFd = null;
  let dpoFd = null;
  let instructFd = null;
  let tx64Fd = null;
  let sftBytes = 0;
  let dpoBytes = 0;
  let instructSftCount = 0;
  let instructSftBytes = 0;
  let tx64SftCount = 0;
  let tx64SftBytes = 0;
  let tx64LongCount = 0;
  let baffleGroundedChatCount = 0;
  const seenTx64Hashes = new Set();
  const tx64SessionRows = [];

  if (outDir) {
    fs.mkdirSync(outDir, { recursive: true });
    sftFd = fs.openSync(path.join(outDir, 'sft_trajectories.jsonl'), 'w');
    dpoFd = fs.openSync(path.join(outDir, 'dpo_pairs.jsonl'), 'w');
    tx64Fd = fs.openSync(path.join(outDir, 'sft_tx_64ctx.jsonl'), 'w');
  }

  const computeRowTags = (rec, msgs) => {
    const tags = [];
    const add = (t) => {
      const c = String(t || '')
        .trim()
        .toLowerCase()
        .replace(/[^a-z0-9_:/.-]+/g, '-')
        .replace(/^-+|-+$/g, '');
      if (c && !tags.includes(c)) tags.push(c);
    };
    for (const t of rec?.tags || []) add(t);
    if (rec?.harness) add(`harness:${rec.harness}`);
    if (rec?.repo && String(rec.repo).includes('/')) add(`src:${String(rec.repo).split('/').pop()}`);
    if (rec?.dialect) add(`dialect:${rec.dialect}`);
    const nonSys = (msgs || []).filter((m) => m && m.role !== 'system');
    const uCount = nonSys.filter((m) => m.role === 'user').length;
    if (nonSys.length > 0 && !tags.includes('multi-turn') && !tags.includes('single-turn')) {
      add(uCount > 1 ? 'multi-turn' : 'single-turn');
    }
    const lastAsst = [...nonSys].reverse().find((m) => m.role === 'assistant');
    if (lastAsst && (lastAsst.reasoning_content || /<think>[\s\S]+<\/think>/i.test(String(lastAsst.content || '')))) {
      add('has-cot');
    }
    const totalChars = (msgs || []).reduce(
      (acc, m) => acc + String(m?.content || '').length + String(m?.reasoning_content || '').length,
      0,
    );
    const estToks = Math.round(totalChars / 3.4);
    if (estToks >= 16384) add('long-ctx');
    if (estToks >= 32768) add('ctx-32k-64k');
    const blob = nonSys.map((m) => String(m.content || '')).join('\n');
    if (/@(?:sym|vault):/.test(blob)) add('sentinel');
    if (rec?.harness && ['baffle', 'davai', 'davag', 'blenderbot', 'seed'].includes(rec.harness)) {
      add('sovereign');
    }
    return tags;
  };

  const makeZeroCotProjection = (row) => {
    if (!row || !Array.isArray(row.messages) || zeroCotCloneRate <= 0) return null;
    const kw = row.chat_template_kwargs || {};
    if (kw.enable_thinking === false || kw.enable_ops === false) return null;
    const lastAsstIdx = (() => {
      for (let i = row.messages.length - 1; i >= 0; i--) {
        if (row.messages[i]?.role === 'assistant') return i;
      }
      return -1;
    })();
    if (lastAsstIdx < 0) return null;
    const lastAsst = row.messages[lastAsstIdx];
    const hasOpsFence = /```(?:bf_ops|da_ops|dr_ops|bl_ops)\b/.test(String(lastAsst?.content || ''));
    const hasBankedCot = Boolean(
      lastAsst?.reasoning_content || /<think>[\s\S]+<\/think>/i.test(String(lastAsst?.content || '')),
    );
    if (!hasOpsFence || !hasBankedCot) return null;
    const rTags = Array.isArray(row.tags) ? row.tags : [];
    const alwaysProjectZeroCot = rTags.some((t) =>
      ['multihunk-edits-payload', 'grounded-spec', 'regex-grep', 'tx-sandbox-recovery'].includes(t),
    );
    const digest = crypto
      .createHash('sha256')
      .update(`zero_cot:${row.source || ''}:${String(lastAsst.content || '').slice(0, 160)}`)
      .digest();
    if (!alwaysProjectZeroCot && digest[0] / 255 >= zeroCotCloneRate) return null;

    const cleanMsgs = row.messages.map((m, idx) => {
      if (idx !== lastAsstIdx || m?.role !== 'assistant') return m;
      const { reasoning_content: _rc, reasoning: _r, ...rest } = m;
      return {
        ...rest,
        content: String(rest.content || '').replace(/<think>[\s\S]*?<\/think>\s*/gi, '').trim(),
      };
    });
    const baseTags = (row.tags || []).filter((t) => t !== 'has-cot');
    return {
      ...row,
      source: `${row.source || 'row'}:zero_cot`,
      tags: [...new Set([...baseTags, 'zero-cot-conditioning'])],
      chat_template_kwargs: {
        ...kw,
        enable_ops: kw.enable_ops ?? true,
        enable_thinking: false,
      },
      messages: cleanMsgs,
    };
  };

  const emitTx64Row = (row) => {
    if (tx64Fd === null || !Array.isArray(row?.messages)) return false;
    const isZeroCot = row?.chat_template_kwargs?.enable_thinking === false;
    const sig = `${hashConversationMessages(row.messages)}${isZeroCot ? ':zero_cot' : ''}`;
    if (seenTx64Hashes.has(sig)) return false;
    seenTx64Hashes.add(sig);
    const tagged = { ...row, tags: computeRowTags(row, row.messages) };
    if (tagged.tags.includes('long-ctx')) tx64LongCount++;
    const line = JSON.stringify(tagged) + '\n';
    tx64SftBytes += Buffer.byteLength(line, 'utf8');
    tx64SftCount++;
    fs.writeSync(tx64Fd, line);
    return true;
  };

  const emitSft = (row) => {
    if (dedupeContent && Array.isArray(row?.messages)) {
      const sig = hashConversationMessages(row.messages);
      if (seenSftHashes.has(sig)) {
        dedupedDuplicateRows++;
        return false;
      }
      seenSftHashes.add(sig);
    }
    const taggedRow = { ...row, tags: computeRowTags(row, row?.messages) };
    for (const t of taggedRow.tags) byTag[t] = (byTag[t] || 0) + 1;
    sftCount++;
    if (sftFd !== null) {
      const line = JSON.stringify(taggedRow) + '\n';
      sftBytes += Buffer.byteLength(line, 'utf8');
      fs.writeSync(sftFd, line);
    }
    if (returnRows) sftRows.push(taggedRow);
    return true;
  };

  const emitDpo = (pair) => {
    if (dedupeContent && Array.isArray(pair?.prompt)) {
      const sig = hashConversationMessages([
        ...pair.prompt,
        { role: 'assistant', content: pair.chosen || '' },
        { role: 'assistant', content: pair.rejected || '' },
      ]);
      if (seenDpoHashes.has(sig)) return false;
      seenDpoHashes.add(sig);
    }
    const taggedPair = {
      ...pair,
      weight: computeDpoPairWeight(pair),
      tags: computeRowTags(pair, [...(pair?.prompt || []), { role: 'assistant', content: pair?.chosen || '' }]),
    };
    dpoCount++;
    dpoByMode[taggedPair.failureMode] = (dpoByMode[taggedPair.failureMode] || 0) + 1;
    if (dpoFd !== null) {
      const line = JSON.stringify(taggedPair) + '\n';
      dpoBytes += Buffer.byteLength(line, 'utf8');
      fs.writeSync(dpoFd, line);
    }
    if (returnRows) dpoPairs.push(taggedPair);
    return true;
  };

  try {
    /** @type {Array<{harness: string, sessionsDir: string}>} */
    const rootsToScan = [];
    const seenDirs = new Set();
    const pushRoot = (harness, dir) => {
      if (!dir || !fs.existsSync(dir)) return;
      const abs = path.resolve(dir);
      const k = process.platform === 'win32' ? abs.toLowerCase() : abs;
      if (seenDirs.has(k)) return;
      seenDirs.add(k);
      rootsToScan.push({ harness, sessionsDir: abs });
    };

    if (sessionsDir) {
      pushRoot(inferHarnessFromPath(sessionsDir), sessionsDir);
    }
    if (importedRootDir && fs.existsSync(importedRootDir)) {
      for (const ent of fs.readdirSync(importedRootDir, { withFileTypes: true })) {
        if (ent.isDirectory()) {
          pushRoot(inferHarnessFromPath(ent.name), path.join(importedRootDir, ent.name));
        }
      }
    }
    if (includeSiblingHarnesses) {
      for (const r of discoverHarnessSessionRoots({ homeRoot, extraRoots })) {
        pushRoot(r.harness, r.sessionsDir);
      }
    }

    const baffleSys = buildBaffleSystemPrompt();
    const seenSessionIds = new Set();

    // Index `<shortId> -> transcript.jsonl` across all scanned session roots per harness so
    // `--resume` continuation sessions (`{"type":"resume","id":"..."}` followed by `"continue"`)
    // automatically stitch their parent session history before SFT/DPO harvesting!
    const transcriptIndexByHarness = new Map();
    for (const { harness, sessionsDir: rootDir } of rootsToScan) {
      if (!fs.existsSync(rootDir)) continue;
      let idxMap = transcriptIndexByHarness.get(harness);
      if (!idxMap) {
        idxMap = new Map();
        transcriptIndexByHarness.set(harness, idxMap);
      }
      for (const dirName of fs.readdirSync(rootDir)) {
        const tf = path.join(rootDir, dirName, 'transcript.jsonl');
        if (!fs.existsSync(tf)) continue;
        const shortId = dirName.split('-').pop();
        if (shortId && !idxMap.has(shortId)) idxMap.set(shortId, tf);
        idxMap.set(dirName, tf);
      }
    }

    for (const { harness, sessionsDir: rootDir } of rootsToScan) {
      if (!fs.existsSync(rootDir)) continue;
      const harnessIdxMap = transcriptIndexByHarness.get(harness);
      const resolveResumeTranscript = (resumeId) => {
        if (!harnessIdxMap || !resumeId) return null;
        let targetTf = harnessIdxMap.get(resumeId);
        if (!targetTf) {
          for (const [k, v] of harnessIdxMap.entries()) {
            if (k.startsWith(resumeId) || k.endsWith(`-${resumeId}`)) {
              targetTf = v;
              break;
            }
          }
        }
        if (!targetTf || !fs.existsSync(targetTf)) return null;
        try {
          const st = fs.statSync(targetTf);
          if (st.size === 0 || (maxSessionBytes > 0 && st.size > maxSessionBytes)) return null;
          return fs.readFileSync(targetTf, 'utf8');
        } catch {
          return null;
        }
      };
      for (const dirName of fs.readdirSync(rootDir)) {
        // Deduplicate if the same session exists in both `~/.davai/sessions/<dir>` and `~/.baffle/imported_sessions/davai/<dir>`!
        const dedupeKey = `${harness}:${dirName}`;
        if (seenSessionIds.has(dedupeKey)) continue;

        const tf = path.join(rootDir, dirName, 'transcript.jsonl');
        if (!fs.existsSync(tf)) continue;
        // Skip student loopback bridge smoke sessions (`baffle serve` on `:8090` / `ripple-65b*`)
        // so experimental checkpoints never self-poison SFT with their own test runs!
        const metaPath = path.join(rootDir, dirName, 'meta.json');
        if (fs.existsSync(metaPath)) {
          try {
            const metaObj = JSON.parse(fs.readFileSync(metaPath, 'utf8'));
            const mId = String(metaObj.model || '');
            const bUrl = String(metaObj.baseURL || '');
            if (/^ripple-65b/i.test(mId) || /(?:127\.0\.0\.1|localhost):809\d\b/.test(bUrl)) {
              seenSessionIds.add(dedupeKey);
              continue;
            }
          } catch {
            /* ignore unreadable meta */
          }
        }
        let stat;
        try {
          stat = fs.statSync(tf);
        } catch {
          continue;
        }
        if (stat.size === 0) continue;
        if (maxSessionBytes > 0 && stat.size > maxSessionBytes) {
          skippedOversizedSessions++;
          continue;
        }
        let rawText;
        try {
          rawText = fs.readFileSync(tf, 'utf8');
        } catch {
          continue;
        }
        if (!rawText.trim()) continue;
        seenSessionIds.add(dedupeKey);
        scannedSessions++;

        // Scrub non-baffle raw transcripts into `@sym:*` sentinels automatically!
        const sanitizer = new SentinelSanitizer({ level: 'pii' });
        const turns = parseAnyHarnessTranscript(rawText, { resolveResumeTranscript });
        // Pre-detect if ANY assistant turn in this session invoked `op: "tx"` so the entire
        // session keeps a consistent Code-Mode system prompt & `enable_tx: true` template switch!
        const sessionUsesTx = turns.some(
          (t) => t.role === 'assistant' && /"op"\s*:\s*"tx"/.test(t.content || ''),
        );
        const history = [];
        const history64 = [];
        const maxPromptChars64 = Math.max(maxPromptChars, 195_000);
        const maxSingleTurnChars64 = Math.max(maxSingleTurnChars, 96_000);
        let sessionCandidates = [];
        let sessionCandidates64 = [];
        let sessionAdded = 0;

        const pushToHistoryList = (list, role, content) => {
          if (!content || !content.trim()) return;
          const prev = list[list.length - 1];
          if (prev && prev.role === role) {
            prev.content = `${prev.content}\n\n${content}`;
          } else {
            list.push({ role, content });
          }
        };
        const pushHistory = (role, c16, c64 = c16) => {
          pushToHistoryList(history, role, c16);
          pushToHistoryList(history64, role, c64);
        };

        for (const turn of turns) {
          const clippedRaw =
            maxSingleTurnChars > 0 && turn.content.length > maxSingleTurnChars && turn.isOpResult
              ? turn.content.slice(0, maxSingleTurnChars) + '\n…[truncated op output]…\n```'
              : turn.content;
          const clippedRaw64 =
            maxSingleTurnChars64 > 0 && turn.content.length > maxSingleTurnChars64 && turn.isOpResult
              ? turn.content.slice(0, maxSingleTurnChars64) + '\n…[truncated op output]…\n```'
              : turn.content;
          const scrubbedContent = sanitizer.scrub(clippedRaw);
          if (!scanForRawSecrets(scrubbedContent).clean) {
            skippedRawSecretTurns++;
            continue;
          }
          const scrubbedContent64 =
            clippedRaw64 === clippedRaw ? scrubbedContent : sanitizer.scrub(clippedRaw64);
          if (clippedRaw64 !== clippedRaw && !scanForRawSecrets(scrubbedContent64).clean) {
            skippedRawSecretTurns++;
            continue;
          }

          if (turn.role === 'user') {
            pushHistory('user', scrubbedContent, scrubbedContent64);
            continue;
          }

          // Strip any leaked `<think>...</think>` or prompt-prefilled `...\n</think>\n` prefixes
          // from historical sessions (`be670670`!) so SFT & DPO `chosen` targets NEVER contain leaked CoT!
          const thinkCleaned = stripResidualThinkTags(scrubbedContent);
          const cleanAssistant = thinkCleaned.cleanText;
          if (!cleanAssistant.trim()) {
            continue;
          }
          // Self-poisoning guard: skip historical sessions (e.g. `2927a576`) where an earlier checkpoint
          // emitted the synthetic context-omission placeholder as a literal assistant reply!
          if (cleanAssistant.trim() === '[…earlier turns omitted for context window…]') {
            if (history.length > 0 && history[history.length - 1].role === 'user') {
              history.pop();
            }
            continue;
          }

          if (maxSingleTurnChars > 0 && cleanAssistant.length > maxSingleTurnChars) {
            // Never slice mid-`bf_ops` block or mid-``` code fence (`unterminated` code fence in history!);
            // compact to prose summary before the first fenced block if an assistant turn exceeded `maxSingleTurnChars`.
            const proseHead = cleanAssistant.split(/```(?:bf_ops|da_ops|dr_ops|bl_ops)\b/i)[0].trim();
            const safeSlice = proseHead.slice(0, 2000);
            const fenceCount = (safeSlice.match(/```/g) || []).length;
            const balancedHead =
              fenceCount % 2 === 1 ? safeSlice.slice(0, safeSlice.lastIndexOf('```')).trim() : safeSlice;
            pushHistory(
              'assistant',
              balancedHead
                ? `${balancedHead}\n\n[…large ops payload omitted for context budget…]`
                : '[…large ops payload omitted for context budget…]',
            );
            continue;
          }

          // Assistant turn: inspect across all 4 harness dialects (`bf_ops`, `da_ops`, `dr_ops`, `bl_ops`)
          const multiCheck = inspectMultiHarnessTurn(cleanAssistant);
          // Reject pathological read floods & duplicate ops:
          //   - Any duplicate unsliced `read` on the same path in one batch (or >3 sliced reads on the same path)
          //   - >5 unsliced reads in one batch when Code Mode (`tx`) is active, or >10 unsliced reads otherwise
          let hasPathologicalReadFlood = false;
          if (multiCheck.valid && Array.isArray(multiCheck.ops) && multiCheck.ops.length > 1) {
            const readCounts = {};
            const unslicedReadPaths = new Set();
            let unslicedReadTotal = 0;
            const maxAllowedUnsliced = sessionUsesTx ? 5 : 10;
            for (const opItem of multiCheck.ops) {
              if (opItem?.op === 'read' && opItem.path) {
                readCounts[opItem.path] = (readCounts[opItem.path] || 0) + 1;
                const isUnsliced =
                  !Array.isArray(opItem.lines) ||
                  opItem.lines.length < 2 ||
                  opItem.lines[1] - opItem.lines[0] + 1 > 400;
                if (isUnsliced) {
                  if (unslicedReadPaths.has(opItem.path)) {
                    hasPathologicalReadFlood = true;
                    break;
                  }
                  unslicedReadPaths.add(opItem.path);
                  unslicedReadTotal++;
                }
                if (readCounts[opItem.path] > 3 || unslicedReadTotal > maxAllowedUnsliced) {
                  hasPathologicalReadFlood = true;
                  break;
                }
              }
            }
          }
          if (
            turn.unsplitThoughtLeak ||
            !multiCheck.valid ||
            hasPathologicalReadFlood ||
            history.length < 1 ||
            history[history.length - 1].role !== 'user'
          ) {
            pushHistory('assistant', cleanAssistant);
            continue;
          }

          if (maxTurnsPerSession > 0 && sessionAdded >= maxTurnsPerSession) {
            pushHistory('assistant', cleanAssistant);
            continue;
          }

          if (
            LEAKED_PLAINTEXT_COT_RE.test(cleanAssistant) ||
            history.some((m) => m.role === 'assistant' && LEAKED_PLAINTEXT_COT_RE.test(m.content || ''))
          ) {
            pushHistory('assistant', cleanAssistant);
            continue;
          }

          let scrubbedReasoning = '';
          const effRawThink = turn.thinking || thinkCleaned.extractedThink || '';
          if (effRawThink) {
            const candThink = sanitizeReasoningContent(sanitizer.scrub(effRawThink).trim());
            if (candThink && scanForRawSecrets(candThink).clean) {
              scrubbedReasoning = candThink;
            }
          }

          const preserveDavaiCodeMode = !unifyDavaiTxToBaffle && sessionUsesTx && harness === 'davai';
          const convertToBfOps =
            !preserveDavaiCodeMode &&
            unifyCoreOpsToBaffle &&
            (multiCheck.dialect === 'bf_ops' || !multiCheck.hasOps || multiCheck.allCoreOps);

          const targetDialect = preserveDavaiCodeMode
            ? 'da_ops'
            : convertToBfOps
              ? 'bf_ops'
              : multiCheck.dialect;
          const sysPrompt = preserveDavaiCodeMode
            ? buildDavaiForgeSystemPrompt({ codeMode: true })
            : sessionUsesTx && targetDialect === 'bf_ops'
              ? buildBaffleSystemPrompt({ codeMode: true })
              : buildSystemPromptForDialect(targetDialect, baffleSys);
          const boundedHistory = boundPromptHistory(history, maxPromptChars);
          const normHistory = [
            { role: 'system', content: sysPrompt },
            ...boundedHistory.map((m) => ({
              role: m.role,
              content: convertToBfOps ? translateOpsFenceDialect(m.content, 'bf_ops') : m.content,
            })),
          ];
          let finalAssistant = convertToBfOps
            ? translateOpsFenceDialect(cleanAssistant, 'bf_ops')
            : cleanAssistant;
          let rescuedFromInlineJson = null;

          // Strict SFT gate across both `bf_ops` and `da_ops` (`davai` Code-Mode `tx`!) turns:
          // enforces context-budget read ceilings + cross-turn duplicate-read rejection on harvested turns!
          if (convertToBfOps || preserveDavaiCodeMode) {
            const verifyOpts = {
              requireOps: multiCheck.hasOps,
              codeMode: Boolean(sessionUsesTx),
              priorMessages: normHistory,
            };
            let strict = scoreCompletion(finalAssistant, verifyOpts);
            if (
              strict.validProtocol &&
              (strict.breakdown.payloadDiscipline === 0 || strict.hasInlineMultiline) &&
              multiCheck.hasOps
            ) {
              const lifted = canonicalizeMultilinePayloads(finalAssistant, { dialect: targetDialect || 'bf_ops' });
              if (lifted) {
                const recheck = scoreCompletion(lifted, { ...verifyOpts, requireOps: true });
                if (recheck.validProtocol && recheck.breakdown.payloadDiscipline > 0 && recheck.reward >= 1.0) {
                  rescuedFromInlineJson = finalAssistant;
                  finalAssistant = lifted;
                  strict = recheck;
                }
              }
            }
            if (!strict.validProtocol || strict.cotLeak || strict.reward < 1.0) {
              pushHistory('assistant', finalAssistant);
              continue;
            }
          }

          const hasNextSteps = !multiCheck.hasOps && hasOperatorNextStepsBlock(finalAssistant);
          const harvestTags = [
            ...(sessionUsesTx ? ['code-mode'] : []),
            ...(multiCheck.hasTx ? ['tx'] : []),
            ...(hasNextSteps ? ['next-steps-runargs', 'engineer-mode'] : []),
          ];
          const harvestTplKw =
            targetDialect === 'bf_ops' || targetDialect === 'da_ops' || !targetDialect
              ? {
                  enable_ops: true,
                  enable_tx: Boolean(sessionUsesTx),
                  enable_engineer: Boolean(hasNextSteps),
                }
              : undefined;

          const asstMsgFinal = {
            role: 'assistant',
            content: finalAssistant,
            ...(scrubbedReasoning ? { reasoning_content: scrubbedReasoning } : {}),
          };
          if (!sessionCandidates) sessionCandidates = [];
          sessionCandidates.push({
            source: `${harness}:${dirName}`,
            harness,
            dialect: targetDialect || 'prose',
            ...(harvestTags.length ? { tags: harvestTags } : {}),
            ...(harvestTplKw ? { chat_template_kwargs: harvestTplKw } : {}),
            messages: [...normHistory, asstMsgFinal],
            userAnchor: normHistory[1]?.content || '',
          });

          // Build the parallel `64k`-context trajectory (`sft_tx_64ctx.jsonl`), keeping native `da_ops` +
          // `davai` system prompt on `davai` sessions so `davai --baffle` sees 100% native `64k` transcripts!
          if (tx64Fd !== null && history64.length >= 1 && history64[history64.length - 1]?.role === 'user') {
            const keepDavaiNative64 = harness === 'davai';
            const dialect64 = keepDavaiNative64 ? 'da_ops' : targetDialect || 'prose';
            const sys64 = keepDavaiNative64
              ? buildDavaiForgeSystemPrompt({ codeMode: sessionUsesTx })
              : sysPrompt;
            const bounded64 = boundPromptHistory(history64, maxPromptChars64);
            const normHistory64 = [
              { role: 'system', content: sys64 },
              ...bounded64.map((m) => ({
                role: m.role,
                content: keepDavaiNative64
                  ? m.content
                  : convertToBfOps
                    ? translateOpsFenceDialect(m.content, 'bf_ops')
                    : m.content,
              })),
            ];
            let asst64Text = keepDavaiNative64 ? cleanAssistant : finalAssistant;
            if (keepDavaiNative64 && rescuedFromInlineJson) {
              asst64Text = canonicalizeMultilinePayloads(cleanAssistant, { dialect: 'da_ops' }) || finalAssistant;
            }
            sessionCandidates64.push({
              source: `${harness}:${dirName}`,
              harness,
              dialect: dialect64,
              ...(harvestTags.length ? { tags: harvestTags } : {}),
              ...(harvestTplKw ? { chat_template_kwargs: harvestTplKw } : {}),
              messages: [
                ...normHistory64,
                {
                  role: 'assistant',
                  content: asst64Text,
                  ...(scrubbedReasoning ? { reasoning_content: scrubbedReasoning } : {}),
                },
              ],
            });
          }
          sessionAdded++;

          if (multiCheck.hasOps) {
            const chosenForDpo = translateOpsFenceDialect(finalAssistant, 'bf_ops');
            if (rescuedFromInlineJson) {
              emitDpo({
                source: `${harness}:${dirName}`,
                harness,
                failureMode: 'real-session-inline-json',
                prompt: normHistory,
                chosen: chosenForDpo,
                rejected: rescuedFromInlineJson,
              });
            } else {
              const mode = FAILURE_MODES[dpoCount % FAILURE_MODES.length];
              emitDpo({
                source: `${harness}:${dirName}`,
                harness,
                failureMode: mode,
                prompt: normHistory,
                chosen: chosenForDpo,
                rejected: synthesizeNegativeVariant(chosenForDpo, mode),
              });
            }
          }

          pushHistory('assistant', finalAssistant);
        }

        // Prefix-chain deduplication (`dedupePrefixes`):
        // Because `train_on_responses_only` supervises ALL assistant turns inside a multi-turn `messages`
        // array at once, emitting `[Turn 1]`, `[Turn 1..2]`, `[Turn 1..N]` separately overweights Turn 1 `N`x!
        // Keep only maximal non-prefix trajectories per window (collapsing strict prefix sub-chains).
        if (sessionCandidates && sessionCandidates.length > 0) {
          let emittedInSession = 0;
          for (let ci = 0; ci < sessionCandidates.length; ci++) {
            const cur = sessionCandidates[ci];
            const next = sessionCandidates[ci + 1];
            const isStrictPrefixOfNext =
              dedupePrefixes &&
              next &&
              cur.dialect === next.dialect &&
              cur.messages.length < next.messages.length &&
              cur.messages.every(
                (m, idx) => next.messages[idx]?.role === m.role && next.messages[idx]?.content === m.content,
              );
            if (isStrictPrefixOfNext) {
              dedupedPrefixTurns++;
              continue;
            }
            const { userAnchor: _ua, ...cleanRow } = cur;
            if (emitSft(cleanRow)) emittedInSession++;
          }
          if (emittedInSession > 0) {
            byHarness[harness] = (byHarness[harness] || 0) + emittedInSession;
          }
        }
        if (tx64Fd !== null && sessionCandidates64.length > 0) {
          for (let ci = 0; ci < sessionCandidates64.length; ci++) {
            const cur64 = sessionCandidates64[ci];
            const next64 = sessionCandidates64[ci + 1];
            const isStrictPrefix64 =
              dedupePrefixes &&
              next64 &&
              cur64.dialect === next64.dialect &&
              cur64.messages.length < next64.messages.length &&
              cur64.messages.every(
                (m, idx) => next64.messages[idx]?.role === m.role && next64.messages[idx]?.content === m.content,
              );
            if (isStrictPrefix64) continue;
            tx64SessionRows.push(cur64);
          }
        }
      }
    }

    // Merge any sovereign distilled SFT/DPO `.jsonl` files (`sft_distilled.jsonl`, `dpo_distilled.jsonl`)
    // automatically when present in `outDir` or passed via `distilledFiles`!
    const autoDistilledSft = outDir ? path.join(outDir, 'sft_distilled.jsonl') : '';
    const autoDistilledDpo = outDir ? path.join(outDir, 'dpo_distilled.jsonl') : '';
    const sftExtraFiles = [
      ...distilledFiles,
      ...(autoDistilledSft && fs.existsSync(autoDistilledSft) ? [autoDistilledSft] : []),
    ];
    const streamJsonl = (fp, cb) => {
      const CHUNK = 4 * 1024 * 1024;
      const fd = fs.openSync(fp, 'r');
      const buf = Buffer.allocUnsafe(CHUNK);
      let carry = Buffer.alloc(0);
      try {
        while (true) {
          const n = fs.readSync(fd, buf, 0, CHUNK, null);
          if (n <= 0) break;
          const sl = n === CHUNK ? buf : buf.subarray(0, n);
          const comb = carry.length > 0 ? Buffer.concat([carry, sl]) : sl;
          let st = 0;
          while (true) {
            const nl = comb.indexOf(0x0a, st);
            if (nl === -1) break;
            const en = nl > st && comb[nl - 1] === 0x0d ? nl - 1 : nl;
            if (en > st) cb(comb.toString('utf8', st, en));
            st = nl + 1;
          }
          carry = st < comb.length ? Buffer.from(comb.subarray(st)) : Buffer.alloc(0);
        }
        if (carry.length > 0) {
          const tail = carry.toString('utf8').replace(/\r$/, '');
          if (tail.trim()) cb(tail);
        }
      } finally {
        fs.closeSync(fd);
      }
    };

    const resolvedDistilledFiles = [...new Set(sftExtraFiles.filter(Boolean).map((p) => path.resolve(p)))].filter((p) =>
      fs.existsSync(p),
    );

    // When distilled corpora exist alongside `outDir`, also build `sft_instruct.jsonl` (~3.2k surgical rows
    // tailored for already-aligned Instruct/RL checkpoints like `ricursiveAI/Ripple-65B-Preview` & `BAAI/AREX-2`:
    // 100% sovereign multi-harness `bf_ops` + distilled `bf_ops` + ~850 `BAFFLE_SYSTEM_PROMPT`-grounded direct-prose
    // `has-cot` rows + ~200 general `has-cot` replay rows, with 0 `alfworld` / `policy-roleplay` off-policy dilution!).
    const instructPath = outDir && resolvedDistilledFiles.length > 0 ? path.join(outDir, 'sft_instruct.jsonl') : '';
    const emitInstructRow = (row) => {
      if (!instructFd) return;
      const tagged = Array.isArray(row.tags) ? row : { ...row, tags: computeRowTags(row, row.messages) };
      const line = JSON.stringify(tagged) + '\n';
      instructSftBytes += Buffer.byteLength(line, 'utf8');
      instructSftCount++;
      fs.writeSync(instructFd, line);
    };

    if (instructPath) {
      instructFd = fs.openSync(instructPath, 'w');
      // Copy already-emitted clean sovereign multi-harness rows from `sft_trajectories.jsonl`
      if (outDir) {
        fs.fsyncSync(sftFd);
        streamJsonl(path.join(outDir, 'sft_trajectories.jsonl'), (ln) => {
          if (!ln.trim()) return;
          try {
            emitInstructRow(JSON.parse(ln));
          } catch {
            /* ignore */
          }
        });
      }
    }

    // Emit sovereign protocol seeds, Code-Mode (`tx`) flows, and Engineer (`Next Steps`) flows BEFORE
    // streaming the 3,000+ general distilled rows so they sit at the head of `sft_instruct.jsonl`,
    // `sft_trajectories.jsonl`, and `dpo_pairs.jsonl` rather than getting starved at the tail!
    if (includeSeeds) {
      for (const seed of buildSeedPositiveExamples()) {
        const seedDialect = seed.dialect || 'bf_ops';
        const isChatSeed = seed.requireOps === false;
        const seedTplKw = {
          enable_ops: true,
          enable_tx: false,
          enable_engineer: !isChatSeed,
        };
        const seedRow = {
          source: seed.id,
          harness: 'seed',
          dialect: seedDialect,
          chat_template_kwargs: seedTplKw,
          messages: [...seed.messages, { role: 'assistant', content: seed.chosen }],
        };
        if (emitSft(seedRow)) {
          if (instructFd) emitInstructRow(seedRow);
          emitTx64Row(seedRow);
        }
        if (seed.requireOps === false && seed.rejectedUnnecessaryOps) {
          emitDpo({
            source: seed.id,
            harness: 'seed',
            chat_template_kwargs: seedTplKw,
            failureMode: 'unnecessary-ops-on-chat',
            prompt: seed.messages,
            chosen: seed.chosen,
            rejected: seed.rejectedUnnecessaryOps,
          });
        } else {
          for (const mode of FAILURE_MODES) {
            emitDpo({
              source: seed.id,
              harness: 'seed',
              chat_template_kwargs: seedTplKw,
              failureMode: mode,
              prompt: seed.messages,
              chosen: seed.chosen,
              rejected: synthesizeNegativeVariant(seed.chosen, mode),
            });
          }
        }
      }

      const nextStepsFlows = buildOperatorNextStepsFlows();
      const codeModeFlows = buildCodeModeFlows();
      const walkingJournalFlows = buildWalkingJournalFlows();
      for (const flowRow of [
        ...codeModeFlows.sftRows,
        ...nextStepsFlows.sftRows,
        ...walkingJournalFlows.sftRows,
      ]) {
        if (emitSft(flowRow)) {
          byHarness[flowRow.harness || 'seed'] = (byHarness[flowRow.harness || 'seed'] || 0) + 1;
          if (instructFd) emitInstructRow(flowRow);
          emitTx64Row(flowRow);
          const zeroCotClone = makeZeroCotProjection(flowRow);
          if (zeroCotClone) {
            if (instructFd) emitInstructRow(zeroCotClone);
            emitTx64Row(zeroCotClone);
            for (const zt of computeRowTags(zeroCotClone, zeroCotClone.messages)) {
              byTag[zt] = (byTag[zt] || 0) + 1;
            }
          }
        }
      }
      for (const flowPair of [
        ...codeModeFlows.dpoPairs,
        ...nextStepsFlows.dpoPairs,
        ...walkingJournalFlows.dpoPairs,
      ]) {
        emitDpo(flowPair);
      }
    }

    // Emit curated `64k`-bounded real multi-harness trajectories (`davai`, `baffle`, `davag`, `blenderbot`),
    // keeping 100% of real `tx`/`code-mode`/`baffle` trajectories + top stratified `16k-64k` multi-turn sessions
    // capped to `maxTx64HarvestRows` (~950) so `sft_tx_64ctx.jsonl` stays a balanced ~1,500-1,600 row corpus!
    if (tx64Fd !== null && tx64SessionRows.length > 0) {
      const scored64 = tx64SessionRows.map((r, idx) => {
        const msgs = r.messages || [];
        const chars = msgs.reduce((s, m) => s + String(m?.content || '').length, 0);
        const asstTurns = msgs.filter((m) => m?.role === 'assistant').length;
        const tags = r.tags || [];
        // Reward `tx` compression + genuine multi-turn depth (`>=3` assistant turns in 25k-165k char window)
        // rather than 1-2 turn raw 400KB `read`-flood transcripts!
        const depthBonus = Math.min(20, asstTurns * 4);
        const windowBonus =
          chars >= 35_000 && chars <= 165_000 && asstTurns >= 3
            ? 18
            : chars >= 25_000 && chars <= 165_000
              ? 10
              : chars > 165_000 && asstTurns >= 4
                ? 8
                : 0;
        const prio =
          (tags.includes('tx') ? 45 : 0) +
          (tags.includes('code-mode') ? 20 : 0) +
          (r.harness === 'baffle' ? 18 : 0) +
          depthBonus +
          windowBonus;
        return { r, prio, idx };
      });
      scored64.sort((a, b) => b.prio - a.prio || a.idx - b.idx);
      const cap64 = maxTx64HarvestRows > 0 ? Math.min(scored64.length, maxTx64HarvestRows) : scored64.length;
      for (let i = 0; i < cap64; i++) {
        emitTx64Row(scored64[i].r);
      }
    }

    const GROUNDED_WORKSPACES = [
      '# Project Grounding\nWorking directory: /workspace/service\nPlatform: linux (x64)\nEntries:\n  src/\n  test/\n  package.json\n  README.md',
      '# Project Grounding\nWorking directory: G:\\repo\\engine\nPlatform: win32 (x64)\nEntries:\n  src/\n  scripts/\n  pyproject.toml\n  README.md',
      '# Project Grounding\nWorking directory: /workspace/gateway\nPlatform: darwin (arm64)\nEntries:\n  cmd/\n  internal/\n  go.mod',
    ];
    let instructGroundedAdded = 0;
    let tx64GroundedAdded = 0;
    let instructGeneralReplayAdded = 0;
    let tx64GeneralReplayAdded = 0;
    let groundedChatDpoAdded = 0;

    for (const df of resolvedDistilledFiles) {
      streamJsonl(df, (ln) => {
        if (!ln.trim()) return;
        try {
          const row = JSON.parse(ln);
          if (!Array.isArray(row?.messages) || row.messages.length < 2) return;
          const hTag = row.harness || 'distilled';
          const rTags = Array.isArray(row.tags) ? row.tags : [];
          const hasOps =
            row.dialect === 'bf_ops' ||
            row.dialect === 'da_ops' ||
            rTags.includes('mode:bf_ops') ||
            rTags.includes('code-mode') ||
            row.messages.some((m) => m.role === 'assistant' && /```(?:bf_ops|da_ops|dr_ops|bl_ops)\b/.test(m.content || ''));
          const isEngineerNextStepsRow =
            rTags.includes('next-steps-runargs') || rTags.includes('engineer-mode');
          const isCleanChatForBaffleSys =
            !hasOps &&
            !isEngineerNextStepsRow &&
            !rTags.includes('alfworld') &&
            !rTags.includes('react-textgame') &&
            !rTags.includes('policy-roleplay') &&
            !rTags.includes('mcp') &&
            !rTags.includes('tool-schema');

          let rowToEmit = row;
          if (isCleanChatForBaffleSys) {
            const sigBuf = crypto.createHash('sha256').update(String(row.source || ln.slice(0, 120))).digest();
            // Deterministically re-anchor ~15% of clean coding/math/QA/multi-turn chat rows under `BAFFLE_SYSTEM_PROMPT`
            // or `davai` (`codeMode: true/false`) system prompts with `enable_engineer: false` (unless Next Steps present)
            // so conceptual/Q&A queries under either harness answer cleanly in prose with 0 unrequested ops!
            if (sigBuf[0] < 39) {
              const gPick = GROUNDED_WORKSPACES[sigBuf[1] % GROUNDED_WORKSPACES.length];
              const useDavaiGrounded = sigBuf[2] < 110;
              const useDavaiCodeMode = useDavaiGrounded && sigBuf[3] < 140;
              const groundedSys = useDavaiGrounded
                ? buildDavaiForgeSystemPrompt({
                    grounding: gPick.replace('# Project Grounding', '# Project grounding'),
                    codeMode: useDavaiCodeMode,
                  })
                : buildBaffleSystemPrompt({ grounding: gPick });
              const nonSysMsgs = row.messages.filter((m) => m.role !== 'system');
              const lastAsst = nonSysMsgs[nonSysMsgs.length - 1];
              const hasNextStepsInReply = Boolean(lastAsst?.content && hasOperatorNextStepsBlock(lastAsst.content));
              const groundedTplKw = {
                enable_ops: true,
                enable_tx: Boolean(useDavaiCodeMode),
                enable_engineer: hasNextStepsInReply,
              };
              rowToEmit = {
                ...row,
                tags: [
                  ...new Set([
                    ...rTags,
                    'baffle-chat-grounded',
                    ...(useDavaiGrounded ? ['davai-chat-grounded'] : []),
                    ...(hasNextStepsInReply ? ['next-steps-runargs', 'engineer-mode'] : []),
                  ]),
                ],
                chat_template_kwargs: groundedTplKw,
                messages: [{ role: 'system', content: groundedSys }, ...nonSysMsgs],
              };
              baffleGroundedChatCount++;

              // Pair ~250 grounded chat turns with an `unnecessary-ops-on-chat` DPO negative to penalize
              // compulsive file reading when the prompt asks a self-contained conceptual/chat question!
              if (groundedChatDpoAdded < 250 && lastAsst?.role === 'assistant' && nonSysMsgs.length >= 2) {
                const promptMsgs = [{ role: 'system', content: groundedSys }, ...nonSysMsgs.slice(0, -1)];
                const rejFence = useDavaiGrounded ? 'da_ops' : 'bf_ops';
                emitDpo({
                  source: row.source || 'distill:chat',
                  harness: 'distilled',
                  tags: rowToEmit.tags,
                  chat_template_kwargs: groundedTplKw,
                  failureMode: 'unnecessary-ops-on-chat',
                  prompt: promptMsgs,
                  chosen: lastAsst.content,
                  ...(lastAsst.reasoning_content ? { chosenReasoning: lastAsst.reasoning_content } : {}),
                  rejected:
                    `\`\`\`${rejFence}\n{"ops": [\n  {"op": "list", "path": "."},` +
                    '\n  {"op": "read", "path": "README.md", "lines": [1, 120]}\n]}\n```',
                });
                groundedChatDpoAdded++;
              }
            }
          }

          if (emitSft(rowToEmit)) {
            byHarness[hTag] = (byHarness[hTag] || 0) + 1;
            const outTags = rowToEmit.tags || [];
            if (hasOps || outTags.includes('code-mode') || outTags.includes('next-steps-runargs') || outTags.includes('engineer-mode')) {
              if (instructFd) emitInstructRow(rowToEmit);
              emitTx64Row(rowToEmit);
              const zeroCotDist = makeZeroCotProjection(rowToEmit);
              if (zeroCotDist) {
                if (instructFd) emitInstructRow(zeroCotDist);
                emitTx64Row(zeroCotDist);
              }
            } else if (outTags.includes('baffle-chat-grounded') && instructGroundedAdded < 850) {
              if (instructFd) emitInstructRow(rowToEmit);
              if (tx64GroundedAdded < 260) {
                emitTx64Row(rowToEmit);
                tx64GroundedAdded++;
              }
              instructGroundedAdded++;
            } else if (isCleanChatForBaffleSys && instructGeneralReplayAdded < 200) {
              if (instructFd) emitInstructRow(rowToEmit);
              if (tx64GeneralReplayAdded < 110) {
                emitTx64Row(rowToEmit);
                tx64GeneralReplayAdded++;
              }
              instructGeneralReplayAdded++;
            }
          }
        } catch {
          /* skip malformed line */
        }
      });
    }
    if (autoDistilledDpo && fs.existsSync(autoDistilledDpo)) {
      streamJsonl(autoDistilledDpo, (ln) => {
        if (!ln.trim()) return;
        try {
          const pair = JSON.parse(ln);
          if (Array.isArray(pair?.prompt) && pair.chosen && pair.rejected) {
            emitDpo(pair);
          }
        } catch {
          /* skip malformed line */
        }
      });
    }

  } finally {
    if (sftFd !== null) fs.closeSync(sftFd);
    if (dpoFd !== null) fs.closeSync(dpoFd);
    if (instructFd !== null) fs.closeSync(instructFd);
    if (tx64Fd !== null) fs.closeSync(tx64Fd);
  }

  return {
    scannedSessions,
    skippedOversizedSessions,
    skippedRawSecretTurns,
    dedupedPrefixTurns,
    dedupedDuplicateRows,
    byHarness,
    byTag,
    dpoByMode,
    sftCount,
    dpoCount,
    sftBytes,
    dpoBytes,
    instructSftCount,
    instructSftBytes,
    tx64SftCount,
    tx64SftBytes,
    tx64LongCount,
    baffleGroundedChatCount,
    sftRows,
    dpoPairs,
  };
}