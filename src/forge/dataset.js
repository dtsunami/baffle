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
import fs from 'node:fs';
import path from 'node:path';
import { buildBaffleSystemPrompt } from '../harness/prompt.js';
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

const FAILURE_MODES = [
  'native-tool-bleed',
  'inline-json-escaping',
  'unclosed-payload',
  'hallucinated-field',
  'hesitant-prose-no-op',
];

/**
 * Corrupt a valid `bf_ops` assistant turn into a specific small-model failure mode for DPO/ORPO.
 *
 * @param {string} chosenText
 * @param {'native-tool-bleed'|'inline-json-escaping'|'unclosed-payload'|'hallucinated-field'|'hesitant-prose-no-op'} mode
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

export function buildForgeDataset({
  sessionsDir = null,
  importedRootDir = null,
  includeSiblingHarnesses = false,
  homeRoot = undefined,
  extraRoots = [],
  unifyCoreOpsToBaffle = true,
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
  let sftCount = 0;
  let dpoCount = 0;
  const byHarness = {};
  const dpoByMode = {};

  let sftFd = null;
  let dpoFd = null;
  let sftBytes = 0;
  let dpoBytes = 0;

  if (outDir) {
    fs.mkdirSync(outDir, { recursive: true });
    sftFd = fs.openSync(path.join(outDir, 'sft_trajectories.jsonl'), 'w');
    dpoFd = fs.openSync(path.join(outDir, 'dpo_pairs.jsonl'), 'w');
  }

  const emitSft = (row) => {
    sftCount++;
    if (sftFd !== null) {
      const line = JSON.stringify(row) + '\n';
      sftBytes += Buffer.byteLength(line, 'utf8');
      fs.writeSync(sftFd, line);
    }
    if (returnRows) sftRows.push(row);
  };

  const emitDpo = (pair) => {
    dpoCount++;
    dpoByMode[pair.failureMode] = (dpoByMode[pair.failureMode] || 0) + 1;
    if (dpoFd !== null) {
      const line = JSON.stringify(pair) + '\n';
      dpoBytes += Buffer.byteLength(line, 'utf8');
      fs.writeSync(dpoFd, line);
    }
    if (returnRows) dpoPairs.push(pair);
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

          if (turn.role === 'user') {
            history.push({ role: 'user', content: scrubbedContent });
            continue;
          }

          if (maxSingleTurnChars > 0 && scrubbedContent.length > maxSingleTurnChars) {
            history.push({ role: 'assistant', content: scrubbedContent.slice(0, maxSingleTurnChars) });
            continue;
          }

          // Assistant turn: inspect across all 4 harness dialects (`bf_ops`, `da_ops`, `dr_ops`, `bl_ops`)
          const multiCheck = inspectMultiHarnessTurn(scrubbedContent);
          if (!multiCheck.valid || history.length < 1 || history[history.length - 1].role !== 'user') {
            history.push({ role: 'assistant', content: scrubbedContent });
            continue;
          }

          if (maxTurnsPerSession > 0 && sessionAdded >= maxTurnsPerSession) {
            history.push({ role: 'assistant', content: scrubbedContent });
            continue;
          }

          // Core file/shell/search turns (`read`, `replace`, `grep`, `glob`, `write`, `shell`, etc.)
          // from `davai`/`davag`/`blenderbot` translate 1:1 into `bf_ops` + `--baffle:ID--`!
          // Domain-specific turns (e.g. Blender `bpy.tx`, `splat.*`, `mesh.*`) keep their native dialect
          // (`bl_ops` / `dr_ops`) so the model ALSO learns domain-specialized in-band ops without schema collision!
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
          const finalAssistant = convertToBfOps
            ? translateOpsFenceDialect(scrubbedContent, 'bf_ops')
            : scrubbedContent;

          // If converted to `bf_ops`, also run strict `scoreCompletion` verifier check!
          if (convertToBfOps) {
            const strict = scoreCompletion(finalAssistant, { requireOps: multiCheck.hasOps });
            if (!strict.validProtocol) {
              history.push({ role: 'assistant', content: scrubbedContent });
              continue;
            }
          }

          emitSft({
            source: `${harness}:${dirName}`,
            harness,
            dialect: targetDialect || 'prose',
            messages: [...normHistory, { role: 'assistant', content: finalAssistant }],
          });
          sessionAdded++;

          if (multiCheck.hasOps) {
            const mode = FAILURE_MODES[dpoCount % FAILURE_MODES.length];
            const chosenForDpo = translateOpsFenceDialect(finalAssistant, 'bf_ops');
            emitDpo({
              source: `${harness}:${dirName}`,
              harness,
              failureMode: mode,
              prompt: normHistory,
              chosen: chosenForDpo,
              rejected: synthesizeNegativeVariant(chosenForDpo, mode),
            });
          }

          history.push({ role: 'assistant', content: scrubbedContent });
        }

        if (sessionAdded > 0) {
          byHarness[harness] = (byHarness[harness] || 0) + sessionAdded;
        }
      }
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
    byHarness,
    dpoByMode,
    sftCount,
    dpoCount,
    sftBytes,
    dpoBytes,
    sftRows,
    dpoPairs,
  };
}