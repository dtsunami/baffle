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
import { stripResidualThinkTags } from '../harness/loop.js';
import { extractBfOps } from '../harness/parser.js';
import { SentinelSanitizer } from '../baffle/sanitizer.js';
import { scanForRawSecrets } from '../baffle/leak_guard.js';
import { scoreCompletion } from './verifier.js';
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
  'base-runon-user-turn',
];

/**
 * Rewrite an assistant turn that stuffed multi-line strings inline inside JSON (`"text": "a\\nb\\nc..."`)
 * into canonical `--baffle:p1-- ... --baffle:end--` payload blocks!
 * Lets `buildForgeDataset` rescue real-world inline-escaped sessions (`be670670`!) by turning the
 * rewritten `@p1` form into `chosen` and the raw inline-escaped turn into a real DPO `rejected` pair!
 */
export function canonicalizeMultilinePayloads(assistantText) {
  const ex = extractBfOps(assistantText);
  if (ex.parseError || !Array.isArray(ex.ops) || ex.ops.length === 0) return null;

  const payloads = [];
  let pIdx = 1;
  const liftField = (val) => {
    if (typeof val !== 'string') return val;
    if ((val.match(/\n/g) || []).length < 2) return val;
    const id = `p${pIdx++}`;
    payloads.push({ id, body: val });
    return `@${id}`;
  };

  const rewrittenOps = ex.ops.map((op) => {
    const copy = { ...op };
    for (const k of ['text', 'old', 'new', 'payload', 'cmd']) {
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
  const blockLines = [
    '```bf_ops',
    JSON.stringify({ ops: rewrittenOps }, null, 2),
    ...payloads.flatMap((p) => [`--baffle:${p.id}--`, p.body.replace(/\n$/, ''), '--baffle:end--']),
    '```',
  ];
  return prose ? `${prose}\n\n${blockLines.join('\n')}` : blockLines.join('\n');
}

/**
 * Corrupt a valid `bf_ops` assistant turn into a specific failure mode for 8-way DPO/cDPO.
 */
export function synthesizeNegativeVariant(chosenText, mode) {
  switch (mode) {
    case 'native-tool-bleed':
      return (
        'Let me call the tool directly:\n' +
        '<tool_call>\n{"name": "replace_file", "arguments": {"path": "src/auth.js", "old_str": "...", "new_str": "..."}}\n</tool_call>'
      );

    case 'inline-json-escaping':
      return [
        '```bf_ops',
        '{"ops": [{"op": "replace", "path": "src/auth.js", "old": "line1\\nline2\\nline3", "new": "lineA\\nlineB\\nlineC\\nlineD"}]}',
        '```',
      ].join('\n');

    case 'inline-json-mega-write':
      return [
        '```bf_ops',
        '{"ops": [{"op": "write", "path": "src/module.js", "text": "import fs from \\"node:fs\\";\\nexport function run() {\\n  const a = 1;\\n  const b = 2;\\n  return a + b;\\n}\\n"}]}',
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

    case 'hallucinated-field':
      return [
        '```bf_ops',
        '{"ops": [{"op": "replace", "file_path": "src/auth.js", "old_string": "foo", "new_string": "bar"}]}',
        '```',
      ].join('\n');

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
  // Ensure the kept tail starts cleanly on a `user` turn after `[first]` if `first` is `user`
  while (startIdx < history.length - 1 && history[startIdx].role === 'user' && first.role === 'user') {
    // Insert a compact ellipsis assistant bridge so roles strictly alternate user/assistant!
    return [
      first,
      { role: 'assistant', content: '[…earlier turns omitted for context window…]' },
      ...history.slice(startIdx),
    ];
  }
  if (startIdx <= 1) return history;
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
  dedupePrefixes = true,
  dedupeContent = true,
  outDir = null,
  includeSeeds = true,
  returnRows = true,
  maxSessionBytes = 6_000_000,
  maxPromptChars = 56_000,
  maxSingleTurnChars = 32_000,
  maxTurnsPerSession = 40,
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
  let sftBytes = 0;
  let dpoBytes = 0;

  if (outDir) {
    fs.mkdirSync(outDir, { recursive: true });
    sftFd = fs.openSync(path.join(outDir, 'sft_trajectories.jsonl'), 'w');
    dpoFd = fs.openSync(path.join(outDir, 'dpo_pairs.jsonl'), 'w');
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
    const blob = nonSys.map((m) => String(m.content || '')).join('\n');
    if (/@(?:sym|vault):/.test(blob)) add('sentinel');
    if (rec?.harness && ['baffle', 'davai', 'davag', 'blenderbot', 'seed'].includes(rec.harness)) {
      add('sovereign');
    }
    return tags;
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

    for (const { harness, sessionsDir: rootDir } of rootsToScan) {
      if (!fs.existsSync(rootDir)) continue;
      for (const dirName of fs.readdirSync(rootDir)) {
        // Deduplicate if the same session exists in both `~/.davai/sessions/<dir>` and `~/.baffle/imported_sessions/davai/<dir>`!
        const dedupeKey = `${harness}:${dirName}`;
        if (seenSessionIds.has(dedupeKey)) continue;

        const tf = path.join(rootDir, dirName, 'transcript.jsonl');
        if (!fs.existsSync(tf)) continue;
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
        const turns = parseAnyHarnessTranscript(rawText);
        const history = [];
        let sessionCandidates = [];
        let sessionAdded = 0;

        for (const turn of turns) {
          const clippedRaw =
            maxSingleTurnChars > 0 && turn.content.length > maxSingleTurnChars && turn.isOpResult
              ? turn.content.slice(0, maxSingleTurnChars) + '\n…[truncated op output]…\n```'
              : turn.content;
          const scrubbedContent = sanitizer.scrub(clippedRaw);
          if (!scanForRawSecrets(scrubbedContent).clean) {
            skippedRawSecretTurns++;
            continue;
          }

          const pushHistory = (role, content) => {
            if (!content || !content.trim()) return;
            const prev = history[history.length - 1];
            if (prev && prev.role === role) {
              prev.content = `${prev.content}\n\n${content}`;
            } else {
              history.push({ role, content });
            }
          };

          if (turn.role === 'user') {
            pushHistory('user', scrubbedContent);
            continue;
          }

          // Strip any leaked `<think>...</think>` or prompt-prefilled `...\n</think>\n` prefixes
          // from historical sessions (`be670670`!) so SFT & DPO `chosen` targets NEVER contain leaked CoT!
          const thinkCleaned = stripResidualThinkTags(scrubbedContent);
          const cleanAssistant = thinkCleaned.cleanText;
          if (!cleanAssistant.trim()) {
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
          if (!multiCheck.valid || history.length < 1 || history[history.length - 1].role !== 'user') {
            pushHistory('assistant', cleanAssistant);
            continue;
          }

          if (maxTurnsPerSession > 0 && sessionAdded >= maxTurnsPerSession) {
            pushHistory('assistant', cleanAssistant);
            continue;
          }

          const convertToBfOps =
            unifyCoreOpsToBaffle &&
            (multiCheck.dialect === 'bf_ops' || !multiCheck.hasOps || multiCheck.allCoreOps);

          const targetDialect = convertToBfOps ? 'bf_ops' : multiCheck.dialect;
          const sysPrompt = buildSystemPromptForDialect(targetDialect, baffleSys);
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

          // Strict SFT gate: NEVER admit turns with inline `\n`-escaped multi-line JSON, unflagged grep `|`,
          // or leaked CoT into `sft_trajectories.jsonl`! If a turn failed ONLY `payloadDiscipline` (like
          // `be670670` writing multi-line files inline), auto-lift its strings into `--baffle:p1--` payloads
          // AND emit the original inline-escaped turn as a real-world DPO negative!
          if (convertToBfOps) {
            let strict = scoreCompletion(finalAssistant, { requireOps: multiCheck.hasOps });
            if (strict.validProtocol && strict.breakdown.payloadDiscipline === 0 && multiCheck.hasOps) {
              const lifted = canonicalizeMultilinePayloads(finalAssistant);
              if (lifted) {
                const recheck = scoreCompletion(lifted, { requireOps: true });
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

          if (!sessionCandidates) sessionCandidates = [];
          sessionCandidates.push({
            source: `${harness}:${dirName}`,
            harness,
            dialect: targetDialect || 'prose',
            messages: [...normHistory, { role: 'assistant', content: finalAssistant }],
            userAnchor: normHistory[1]?.content || '',
          });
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

    for (const df of new Set(sftExtraFiles.filter(Boolean).map((p) => path.resolve(p)))) {
      if (!fs.existsSync(df)) continue;
      streamJsonl(df, (ln) => {
        if (!ln.trim()) return;
        try {
          const row = JSON.parse(ln);
          if (Array.isArray(row?.messages) && row.messages.length >= 2) {
            const hTag = row.harness || 'distilled';
            if (emitSft(row)) byHarness[hTag] = (byHarness[hTag] || 0) + 1;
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

    if (includeSeeds) {
      for (const seed of buildSeedPositiveExamples()) {
        emitSft({
          source: seed.id,
          harness: 'seed',
          dialect: 'bf_ops',
          messages: [...seed.messages, { role: 'assistant', content: seed.chosen }],
        });
        for (const mode of FAILURE_MODES) {
          emitDpo({
            source: seed.id,
            harness: 'seed',
            failureMode: mode,
            prompt: seed.messages,
            chosen: seed.chosen,
            rejected: synthesizeNegativeVariant(seed.chosen, mode),
          });
        }
      }
    }
  } finally {
    if (sftFd !== null) fs.closeSync(sftFd);
    if (dpoFd !== null) fs.closeSync(dpoFd);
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
    sftRows,
    dpoPairs,
  };
}