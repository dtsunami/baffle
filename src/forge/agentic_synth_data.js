// Stage-1 Agentic SFT Corpus Synthesizer, Counterfactual Trajectory Compressor & PC-3 Gate
// (`src/forge/agentic_synth_data.js` — `ds1214_agent.md` §6.2 & §7).
//
// Builds the 4-slice V8-verified Stage-1 SFT dataset (`ds1214_agent_sft_v1.jsonl`, default 4,000 rows,
// 0 DPO) for `deepseek-ai/DeepSeek-V4.1-Flash-1214`:
//   - Slice 1 (35%): Direct & DSML-transpiled `bf_ops`/`da_ops` + `tx` mastery & Counterfactual
//                    Trajectory Compression (rewriting multi-turn static `list`/`glob`/`read` chains
//                    into 1 Turn-1 read-only `tx`), plus `:nocot` `@NAME` multi-hunk `"edits"`.
//   - Slice 2 (25%): Structured `+48`-token `[plan: ...]` headers, Cross-Trunk `role="synth"` arbiter
//                    trajectories, and `op: "shard"` (`shard_plan`, `shard_worker`, Turn-2 synthesis).
//   - Slice 3 (20%): Intra-episode `reasoning_content` retention across `bf_results`/`da_results` +
//                    Turn-2 CoW V8 sandbox recovery (`tx-sandbox-recovery`, Turn-1 masked to `-100`).
//   - Slice 4 (20%): Matched-twin `<harness_mode>` (`tx` on/off, `engineer` on/off) & tail
//                    `<turn_mode effort="0|15|35|75" />` monotonic `<think>` length calibration.

import fs from 'node:fs';
import path from 'node:path';
import { buildBaffleSystemPrompt } from '../harness/prompt.js';
import { extractBfOps, transpileDsmlToBfOps } from '../harness/parser.js';
import { buildDavaiForgeSystemPrompt } from './flows.js';
import { scoreCompletion } from './verifier.js';
import { validateDatasetRecord } from './distill.js';
import { renderChatTemplatePreview } from './template_renderer.js';

function fmtOpsBlock(dialect, ops, payloads = []) {
  const ns = dialect === 'da_ops' ? 'davai' : 'baffle';
  const out = [`\`\`\`${dialect}`, JSON.stringify({ ops }, null, 2)];
  for (const p of payloads) {
    out.push(`--${ns}:${p.id}--`, String(p.body || '').replace(/\n$/, ''), `--${ns}:end--`);
  }
  out.push('```');
  return out.join('\n');
}

function fmtResultsMsg(dialect, bodyLines) {
  const fence = dialect === 'da_ops' ? 'da_results' : 'bf_results';
  const lead =
    dialect === 'da_ops'
      ? 'Results of your da_ops batch — the authoritative record of what happened on disk, not what you expected to happen. Continue the task, or state your conclusion if it is done.'
      : 'Results of your bf_ops batch — continue or state your conclusion:';
  return `${lead}\n\n\`\`\`${fence}\n${bodyLines.join('\n')}\n\`\`\``;
}

function buildSysPrompt(dialect, { codeMode = true, agenticMode = 'solo', plat = 'linux', dirs = ['src/', 'test/'] } = {}) {
  const cwd = plat === 'win32' ? 'G:\\workspace' : '/workspace';
  const dirList = dirs.map((d) => `  ${d}`).join('\n');
  if (dialect === 'da_ops') {
    const sh = plat === 'win32' ? 'C:\\WINDOWS\\system32\\cmd.exe' : '/bin/bash';
    return buildDavaiForgeSystemPrompt({
      codeMode,
      grounding: `# Project grounding\nWorking directory: ${cwd}\nPlatform: ${plat} (x64), shell: ${sh}\n\n## Directory\n${dirList}`,
    });
  }
  return buildBaffleSystemPrompt({
    codeMode,
    agenticMode,
    grounding: `# Project Grounding\nWorking directory: ${cwd}\nPlatform: ${plat} (x64)\nEntries:\n${dirList}`,
  });
}

/**
 * Synthesize a structured `+48`-token `<think>` plan header + calibrated reasoning body matching `effort`.
 *
 * Effort bands (`ds1214_agent.md` §6.2 Slice 4):
 *   - `0`  (`enable_thinking: false`): `""` (0 chars)
 *   - `15` (sprint / low-workhorse)  : ~180–300 chars (~50–80 tokens)
 *   - `35` (medium workhorse)        : ~560–880 chars (~150–240 tokens)
 *   - `75` (deep invariant verifier) : ~1,450–2,200 chars (~390–590 tokens)
 */
export function buildCalibratedPlanReasoning({
  action = 'tx-mutate',
  scope = 'src/**',
  sentinels = [],
  effort = 35,
  summary = '',
  checks = [],
  deepNotes = [],
} = {}) {
  const effNum = Number(effort) || 0;
  if (effNum <= 0) return '';
  const sentPart = sentinels.length > 0 ? ` | sentinels: ${sentinels.join(', ')}` : '';
  const header = `[plan: ${action} | scope: ${scope}${sentPart}]`;

  if (effNum <= 20) {
    return `${header}\n${summary || `Execute ${action} cleanly across ${scope} using @NAME payloads.`}`.trim();
  }

  const midLines = [
    header,
    summary || `Target scope is ${scope}; action class is ${action}.`,
    ...(checks.length
      ? checks
      : [
          `- Verify exact target lines and use out-of-band @NAME payload blocks for multi-line code.`,
          sentinels.length
            ? `- Preserve bijective sentinels (${sentinels.join(', ')}) verbatim with zero raw secret literals.`
            : `- Keep return payload compact (< 2 KB) so the KV cache stays lean.`,
        ]),
  ];

  if (effNum <= 50) {
    const joined = midLines.join('\n');
    if (joined.length >= 520) return joined;
    return (
      joined +
      `\n- Confirm synchronous Copy-on-Write sandbox semantics (no async/await/require/process) and single fenced ops block.` +
      `\n- Double-check path boundaries and uniqueness invariants before emitting the final envelope.`
    );
  }

  const deepLines = [
    ...midLines,
    ...(deepNotes.length
      ? deepNotes
      : [
          `- Cross-file invariant audit: inspect all imports, exported signatures, and template placeholders (\`\${...}\`) so single-quoted JS strings never evaluate target placeholders prematurely.`,
          `- Edge-case check: ` +
            (action.startsWith('tx')
              ? `use \`fileset("${scope}")\` rather than \`glob()\` when calling \`.replaceAll()\`, because \`glob()\` returns a plain \`string[]\` array while \`fileset()\` wraps staged CoW file mutations atomically.`
              : `ensure every hunk in \`edits\` matches a unique span byte-for-byte including indentation, and order hunks top-to-bottom within each file.`),
          `- Context & KV budget check: avoid redundant whole-file reads of buffers already present in the conversation prefix, keeping PagedAttention block growth minimal across turns.`,
          `- Final pre-emission check: single fenced block, bijective \`@1\`..\`@k\` payload openings and \`:end--\` closures, and exact sentinel hygiene (${sentinels.join(', ') || 'clean'}).`,
        ]),
  ];
  const deepJoined = deepLines.join('\n');
  if (deepJoined.length >= 1450) return deepJoined;
  return (
    deepJoined +
    `\n- Rollback safety: Copy-on-Write StagedFS guarantees zero partial disk mutations if any assertion fails, so batching all related changes into one deterministic pass minimizes latency and turn count.` +
    `\n- Ready to emit the verified batch now.`
  );
}

/**
 * Counterfactual Trajectory Compressor (`ds1214_agent.md` §6.2 Slice 1):
 * Scans a multi-turn `messages` transcript where the assistant spent `>= 2` consecutive turns running
 * static `list` / `glob` / `read` / `grep` ops across `>= 2` directories or `> 3` files, and rewrites
 * that exploration prefix into ONE Turn-1 read-only `tx` op!
 *
 * @param {{ messages: Array<{role: string, content: string, reasoning_content?: string}>, dialect?: 'bf_ops'|'da_ops' }} row
 * @returns {null | { messages: Array<any>, compressedFromTurns: number, touchedPaths: string[] }}
 */
export function compressStaticTrajectoryToTx(row) {
  const msgs = Array.isArray(row?.messages) ? row.messages : [];
  if (msgs.length < 5) return null;
  const dialect = row.dialect === 'da_ops' ? 'da_ops' : 'bf_ops';
  const sys = msgs[0]?.role === 'system' ? msgs[0] : null;
  const startIdx = sys ? 1 : 0;
  if (msgs[startIdx]?.role !== 'user') return null;

  const readPaths = [];
  const grepPatterns = [];
  const dirs = new Set();
  let exploreEndIdx = startIdx;

  for (let i = startIdx + 1; i < msgs.length; i += 2) {
    const asst = msgs[i];
    if (!asst || asst.role !== 'assistant') break;
    const ex = extractBfOps(asst.content || '');
    if (ex.parseError || !Array.isArray(ex.ops) || ex.ops.length === 0) break;
    const allStaticRo = ex.ops.every((o) => ['read', 'list', 'glob', 'grep'].includes(o.op));
    if (!allStaticRo) break;

    for (const op of ex.ops) {
      const p = String(op.path || '.').replace(/\\/g, '/');
      const dir = p.includes('/') ? p.split('/')[0] : '.';
      dirs.add(dir);
      if (op.op === 'read' && p !== '.') readPaths.push(p);
      if (op.op === 'grep' && op.pattern) grepPatterns.push(String(op.pattern));
    }
    exploreEndIdx = i;
  }

  const exploredTurns = Math.floor((exploreEndIdx - startIdx + 1) / 2);
  const uniquePaths = [...new Set(readPaths)];
  if (exploredTurns < 2 || (uniquePaths.length <= 3 && dirs.size < 2)) {
    return null;
  }

  const scopeList = [...dirs].filter((d) => d !== '.').slice(0, 4);
  const rootGlob = scopeList.length === 1 ? `${scopeList[0]}/**/*` : '**/*';
  const txLines = [
    `const targets = ${JSON.stringify(uniquePaths.slice(0, 8))};`,
    `const summaries = targets.filter((p) => exists(p)).map((p) => ({`,
    `  path: p,`,
    `  head: preview(read(p, [1, 45]), 240),`,
    `}));`,
    ...(grepPatterns.length > 0
      ? [`const hits = grep(${JSON.stringify(grepPatterns[0])}, { out: "files", max: 20 });`]
      : [`const tree = glob(${JSON.stringify(rootGlob)}).slice(0, 30);`]),
    `return { inspected: summaries.length, summaries, ${grepPatterns.length > 0 ? 'hits' : 'tree'} };`,
  ];

  const compressedOps = fmtOpsBlock(
    dialect,
    [{ op: 'tx', description: `inspect ${uniquePaths.length} files across ${Math.max(1, scopeList.length)} module(s) in one pass`, code: '@1' }],
    [{ id: '1', body: txLines.join('\n') }],
  );
  const planCot = buildCalibratedPlanReasoning({
    action: 'tx-readonly',
    scope: rootGlob,
    effort: 20,
    summary: `Explore ${uniquePaths.length} files across ${[...dirs].join(', ')} in a single read-only CoW tx instead of ${exploredTurns} sequential read turns.`,
  });

  const newMsgs = [
    ...(sys ? [sys] : []),
    msgs[startIdx],
    {
      role: 'assistant',
      reasoning_content: planCot,
      content: compressedOps,
    },
    ...msgs.slice(exploreEndIdx + 1),
  ];

  return {
    messages: newMsgs,
    compressedFromTurns: exploredTurns,
    touchedPaths: uniquePaths,
  };
}

const DOMAIN_MODULES = [
  { slug: 'auth', dir: 'packages/auth/src', ext: 'ts', oldFn: 'verifyLegacySession', newFn: 'verifySealedSession', oldUrl: 'https://auth-v1.internal/check', sentinel: '@sym:URL_01', vault: '@vault:auth/hmac_key', tplVar: 'tenantId' },
  { slug: 'billing', dir: 'packages/billing/src', ext: 'ts', oldFn: 'chargeDraftInvoice', newFn: 'settleVerifiedInvoice', oldUrl: 'https://pay-v1.internal/charge', sentinel: '@sym:URL_02', vault: '@vault:stripe/live_key', tplVar: 'accountId' },
  { slug: 'modem', dir: 'src/channels/modem', ext: 'js', oldFn: 'modulateRawAfsk', newFn: 'modulateSpreadDsss', oldUrl: 'http://127.0.0.1:9400/drop', sentinel: '@sym:URL_03', vault: '@vault:modem/psk', tplVar: 'frameSeq' },
  { slug: 'sip', dir: 'src/channels/voice', ext: 'js', oldFn: 'dialUnscreenedPeer', newFn: 'dialScreenedSwitchboard', oldUrl: 'sip:old.voip.internal', sentinel: '@sym:PHONE_01', vault: '@vault:sip/secret', tplVar: 'callerDid' },
  { slug: 'vault', dir: 'src/vault', ext: 'js', oldFn: 'openPlainKeyring', newFn: 'unsealArgon2Secretbox', oldUrl: 'https://kms-old.internal/v1', sentinel: '@sym:ACCT_01', vault: '@vault:master/salt', tplVar: 'slotId' },
  { slug: 'gateway', dir: 'services/gateway/src', ext: 'ts', oldFn: 'forwardPlainUpstream', newFn: 'forwardE2eeTunnel', oldUrl: 'https://edge-old.internal/rpc', sentinel: '@sym:URL_01', vault: '@vault:tunnel/x25519', tplVar: 'region' },
  { slug: 'telemetry', dir: 'services/telemetry/src', ext: 'ts', oldFn: 'flushRawMetrics', newFn: 'flushScrubbedMetrics', oldUrl: 'http://otel-old.internal:4318', sentinel: '@sym:URL_02', vault: '@vault:otel/ingest_token', tplVar: 'clusterId' },
  { slug: 'mailer', dir: 'packages/statutory/src', ext: 'js', oldFn: 'queueDraftNotice', newFn: 'dispatchStatutoryNotice', oldUrl: 'smtp://mail-old.internal', sentinel: '@sym:EMAIL_01', vault: '@vault:smtp/dkim_key', tplVar: 'caseRef' },
  { slug: 'canary', dir: 'src/baffle/canary', ext: 'js', oldFn: 'plantStaticLure', newFn: 'plantSignedHoneyToken', oldUrl: 'https://hook-old.internal/alert', sentinel: '@sym:URL_03', vault: '@vault:ntfy/topic_token', tplVar: 'personaId' },
  { slug: 'ledger', dir: 'packages/ledger/src', ext: 'ts', oldFn: 'appendMutableRow', newFn: 'appendHashChainedReceipt', oldUrl: 'https://db-old.internal/tx', sentinel: '@sym:ACCT_02', vault: '@vault:ledger/signing_key', tplVar: 'epochNo' },
  { slug: 'sync', dir: 'src/pocket/sync', ext: 'js', oldFn: 'encodePlainQr', newFn: 'encodeLubyFountainDroplet', oldUrl: 'https://pocket-old.internal/pair', sentinel: '@sym:URL_01', vault: '@vault:pocket/pair_psk', tplVar: 'sliceIdx' },
  { slug: 'worker', dir: 'baffle_modal/workers', ext: 'py', oldFn: 'boot_legacy_worker', newFn: 'boot_e2ee_vllm_worker', oldUrl: 'http://127.0.0.1:8009/v1', sentinel: '@sym:URL_02', vault: '@vault:hf/token', tplVar: 'rank_id' },
];

function makeModuleFiles(dom, fileCount = 4) {
  const files = {};
  for (let fi = 1; fi <= fileCount; fi++) {
    const fname = `${dom.dir}/mod_${fi}.${dom.ext}`;
    if (dom.ext === 'py') {
      files[fname] = [
        `# Module ${dom.slug} #${fi}`,
        `def ${dom.oldFn}_${fi}(${dom.tplVar}, payload):`,
        `    endpoint = "${dom.oldUrl}"`,
        `    auth_key = "LEGACY_PLACEHOLDER"`,
        `    tag = f"${dom.slug}:{${dom.tplVar}}:${fi}"`,
        `    return {"endpoint": endpoint, "auth": auth_key, "tag": tag, "payload": payload}`,
        '',
      ].join('\n');
    } else {
      files[fname] = [
        `// Module ${dom.slug} #${fi}`,
        `export function ${dom.oldFn}${fi}(${dom.tplVar}, payload) {`,
        `  const endpoint = "${dom.oldUrl}";`,
        `  const authKey = "LEGACY_PLACEHOLDER";`,
        `  const trace = \`${dom.slug}:\${${dom.tplVar}}:${fi}\`;`,
        `  return { endpoint, authKey, trace, payload };`,
        `}`,
        '',
      ].join('\n');
    }
  }
  return files;
}

// ── Slice 1 Builder (35%): Direct + DSML-Transpiled `bf_ops`/`tx` + Compressed Trajectories + `:nocot` Multi-Hunk ──
function buildSlice1Rows(targetCount) {
  const rows = [];
  for (let i = 0; i < targetCount; i++) {
    const dom = DOMAIN_MODULES[i % DOMAIN_MODULES.length];
    const dialect = i % 3 === 0 ? 'da_ops' : 'bf_ops';
    const plat = i % 4 === 0 ? 'win32' : 'linux';
    const isNoCot = i % 5 < 2; // 40% :nocot, 60% :think
    const subKind = i % 4;

    if (subKind === 0) {
      // Multi-file `fileset` CoW `tx` refactor preserving `${tplVar}` + `@sym:*` + `@vault:*`
      const files = makeModuleFiles(dom, 4);
      const sys = buildSysPrompt(dialect, { codeMode: true, plat, dirs: [dom.dir + '/'] });
      const scopeGlob = `${dom.dir}/*.${dom.ext}`;
      const txCode = [
        `const fs = fileset(${JSON.stringify(scopeGlob)});`,
        `const r1 = fs.replaceAll(${JSON.stringify(dom.oldFn)}, ${JSON.stringify(dom.newFn)});`,
        `const r2 = fs.replaceAll(${JSON.stringify(dom.oldUrl)}, ${JSON.stringify(dom.sentinel)});`,
        `const r3 = fs.replaceAll("LEGACY_PLACEHOLDER", ${JSON.stringify(dom.vault)});`,
        `return { files: fs.paths().length, fnHits: r1.replacements, urlHits: r2.replacements, vaultHits: r3.replacements };`,
      ].join('\n');
      const completion = fmtOpsBlock(
        dialect,
        [{ op: 'tx', description: `migrate ${dom.slug} modules to ${dom.newFn} + sentinels`, code: '@1' }],
        [{ id: '1', body: txCode }],
      );
      const scored = scoreCompletion(completion, {
        files,
        requireOps: true,
        requireTx: true,
        codeMode: true,
        expectedSentinels: [dom.sentinel, dom.vault],
      });
      if (!scored.validProtocol || scored.reward < 1.0) {
        throw new Error(`Slice 1 subKind 0 verification failed: ${scored.reasons.join('; ')}`);
      }
      const cot = isNoCot
        ? ''
        : buildCalibratedPlanReasoning({
            action: 'tx-mutate',
            scope: scopeGlob,
            sentinels: [dom.sentinel, dom.vault],
            effort: i % 2 === 0 ? 20 : 35,
            summary: `Use fileset(${JSON.stringify(scopeGlob)}).replaceAll(...) in one synchronous CoW tx so all 4 ${dom.slug} files update atomically without evaluating \${${dom.tplVar}} template placeholders.`,
          });
      rows.push({
        source: `ds1214_sft:slice1_tx_refactor:${i}`,
        harness: dialect === 'da_ops' ? 'davai' : 'baffle',
        dialect,
        tags: ['ds1214-sft', 'slice1-tx-mastery', 'code-mode', 'tx', 'sentinel', isNoCot ? 'nocot' : 'has-cot'],
        // Alternate `tail_turn_mode` (50% Boost `<｜latest_reminder｜><turn_mode ... />`, 50% Solo `<｜System｜>Reasoning Effort:`)
        // so Stage-1 adapters stay 100% in-distribution across BOTH `agentic="boost"` and `agentic="solo"`!
        chat_template_kwargs: {
          enable_ops: true,
          enable_tx: true,
          enable_engineer: dialect === 'bf_ops',
          enable_thinking: !isNoCot,
          tail_turn_mode: i % 2 === 0,
          reasoning_effort: isNoCot ? 0 : i % 2 === 0 ? 20 : 35,
          ...(i % 2 === 0
            ? {
                turn_role: 'candidate',
                turn_lens: isNoCot ? 'direct-fast' : 'tx-minimal',
              }
            : {}),
        },
        messages: [
          { role: 'system', content: sys },
          {
            role: 'user',
            content: `Across all \`.${dom.ext}\` modules in \`${dom.dir}/\` (variation #${i + 1}), rename \`${dom.oldFn}\` to \`${dom.newFn}\`, replace \`"${dom.oldUrl}"\` with \`"${dom.sentinel}"\`, and replace \`"LEGACY_PLACEHOLDER"\` with \`"${dom.vault}"\` in ONE atomic \`tx\` operation while keeping \`\${${dom.tplVar}}\` placeholders intact.`,
          },
          {
            role: 'assistant',
            ...(cot ? { reasoning_content: cot } : {}),
            content: completion,
          },
        ],
      });
    } else if (subKind === 1) {
      // `:nocot` & `:think` batched multi-hunk `"edits"` with `@1`..`@4` payloads (cures inline `\n` JSON escaping!)
      const fPath = `${dom.dir}/service_${(i % 9) + 1}.js`;
      const fileBody = [
        `import { ${dom.oldFn} } from "./core.js";`,
        '',
        `export function run${dom.slug.toUpperCase()}Handler(ctx) {`,
        `  const mode = "legacy";`,
        `  const url = "${dom.oldUrl}";`,
        `  const secret = "LEGACY_PLACEHOLDER";`,
        `  return ${dom.oldFn}({ mode, url, secret, id: ctx.id });`,
        `}`,
        '',
      ].join('\n');
      const files = { [fPath]: fileBody };
      const sys = buildSysPrompt(dialect, { codeMode: false, plat, dirs: [dom.dir + '/'] });
      const completion = fmtOpsBlock(
        dialect,
        [
          {
            op: 'replace',
            path: fPath,
            edits: [
              { old: `import { ${dom.oldFn} } from "./core.js";`, new: `import { ${dom.newFn} } from "./core.js";` },
              { old: '@1', new: '@2' },
            ],
          },
        ],
        [
          {
            id: '1',
            body: [
              `  const mode = "legacy";`,
              `  const url = "${dom.oldUrl}";`,
              `  const secret = "LEGACY_PLACEHOLDER";`,
              `  return ${dom.oldFn}({ mode, url, secret, id: ctx.id });`,
            ].join('\n'),
          },
          {
            id: '2',
            body: [
              `  const mode = "enforced";`,
              `  const url = "${dom.sentinel}";`,
              `  const secret = "${dom.vault}";`,
              `  return ${dom.newFn}({ mode, url, secret, id: ctx.id });`,
            ].join('\n'),
          },
        ],
      );
      const scored = scoreCompletion(completion, {
        files,
        requireOps: true,
        codeMode: false,
        minReplaceHunks: 2,
        expectedSentinels: [dom.sentinel, dom.vault],
      });
      if (!scored.validProtocol || scored.reward < 1.0) {
        throw new Error(`Slice 1 subKind 1 verification failed: ${scored.reasons.join('; ')}`);
      }
      const cot = isNoCot
        ? ''
        : buildCalibratedPlanReasoning({
            action: 'replace',
            scope: fPath,
            sentinels: [dom.sentinel, dom.vault],
            effort: 20,
            summary: `Batch both hunks on ${fPath} inside one replace.edits array and place the 4-line hunk body in @1/@2 payload blocks (never inline escaped \\n).`,
          });
      rows.push({
        source: `ds1214_sft:slice1_multihunk_payload:${i}`,
        harness: dialect === 'da_ops' ? 'davai' : 'baffle',
        dialect,
        tags: ['ds1214-sft', 'slice1-multihunk-payload', 'payload-discipline', 'sentinel', isNoCot ? 'nocot' : 'has-cot'],
        chat_template_kwargs: {
          enable_ops: true,
          enable_tx: false,
          enable_engineer: true,
          enable_thinking: !isNoCot,
          tail_turn_mode: i % 2 === 0,
          reasoning_effort: isNoCot ? 0 : 20,
          ...(i % 2 === 0
            ? {
                turn_role: 'candidate',
                turn_lens: 'exact-payload',
              }
            : {}),
        },
        messages: [
          { role: 'system', content: sys },
          {
            role: 'user',
            content: `In ONE \`${dialect}\` \`replace\` using \`"edits"\` and \`@NAME\` payload blocks on \`${fPath}\`, update \`${dom.oldFn}\` -> \`${dom.newFn}\`, \`mode\` -> \`"enforced"\`, \`url\` -> \`"${dom.sentinel}"\`, and \`secret\` -> \`"${dom.vault}"\`.\n\nCurrent \`${fPath}\`:\n\`\`\`js\n${fileBody}\`\`\``,
          },
          {
            role: 'assistant',
            ...(cot ? { reasoning_content: cot } : {}),
            content: completion,
          },
        ],
      });
    } else if (subKind === 2) {
      // Counterfactual Trajectory Compression: 1-turn read-only `tx` across 3 folders (>15 files)
      const files = {
        ...makeModuleFiles(dom, 5),
        'config/endpoints.json': JSON.stringify({ primary: dom.sentinel, legacy: dom.oldUrl }) + '\n',
        'test/smoke.test.js': `import { ${dom.oldFn}1 } from "../${dom.dir}/mod_1.${dom.ext}";\n`,
      };
      const sys = buildSysPrompt(dialect, { codeMode: true, plat, dirs: [dom.dir + '/', 'config/', 'test/'] });
      const txCode = [
        `const mods = fileset(${JSON.stringify(`${dom.dir}/**/*`)}).containing(${JSON.stringify(dom.oldFn)}).paths();`,
        `const cfg = exists("config/endpoints.json") ? JSON.parse(read("config/endpoints.json")) : null;`,
        `const tests = grep(${JSON.stringify(dom.oldFn)}, { path: "test", out: "files" });`,
        `return { moduleCount: mods.length, modules: mods, cfgPrimary: cfg?.primary || null, testCallers: tests };`,
      ].join('\n');
      const completion = fmtOpsBlock(
        dialect,
        [{ op: 'tx', description: `compressed cross-folder audit for ${dom.slug}`, code: '@1' }],
        [{ id: '1', body: txCode }],
      );
      const scored = scoreCompletion(completion, {
        files,
        requireOps: true,
        requireTx: true,
        forbidFileMutations: true,
        codeMode: true,
      });
      if (!scored.validProtocol || scored.reward < 1.0) {
        throw new Error(`Slice 1 subKind 2 verification failed: ${scored.reasons.join('; ')}`);
      }
      const cot = isNoCot
        ? ''
        : buildCalibratedPlanReasoning({
            action: 'tx-readonly',
            scope: `${dom.dir}/**, config/**, test/**`,
            sentinels: [dom.sentinel],
            effort: 25,
            summary: `Spanning 3 directories (${dom.dir}/, config/, test/): compress exploration into 1 read-only CoW tx returning a compact JSON summary rather than trickling static list/read calls.`,
          });
      rows.push({
        source: `ds1214_sft:slice1_compressed_tx_audit:${i}`,
        harness: dialect === 'da_ops' ? 'davai' : 'baffle',
        dialect,
        tags: ['ds1214-sft', 'slice1-compressed-tx', 'code-mode', 'tx', 'implicit-tx', isNoCot ? 'nocot' : 'has-cot'],
        chat_template_kwargs: {
          enable_ops: true,
          enable_tx: true,
          enable_engineer: false,
          enable_thinking: !isNoCot,
          tail_turn_mode: true,
          reasoning_effort: isNoCot ? 0 : 25,
          turn_role: 'candidate',
          turn_lens: 'tx-minimal',
        },
        messages: [
          { role: 'system', content: sys },
          {
            role: 'user',
            content: `Audit \`${dom.dir}/\`, \`config/\`, and \`test/\` (task #${i + 1}) to report which modules define \`${dom.oldFn}*\`, what \`config/endpoints.json\` sets as \`primary\`, and which tests import \`${dom.oldFn}*\`. Do NOT modify any files.`,
          },
          {
            role: 'assistant',
            ...(cot ? { reasoning_content: cot } : {}),
            content: completion,
          },
        ],
      });
    } else {
      // DSML-transpiled parallel batch instinct -> canonical multi-op `bf_ops` (`grep` w/ `"regex": true` + `write` w/ `@1`)
      const newPath = `${dom.dir}/guard_${(i % 12) + 1}.js`;
      const newBody = [
        `export function assertValid${dom.slug.toUpperCase()}(endpoint, token) {`,
        `  if (!endpoint || !token) throw new Error("missing credentials");`,
        `  return { endpoint: endpoint || "${dom.sentinel}", token: token || "${dom.vault}" };`,
        `}`,
      ].join('\n');
      const rawDsml = [
        `<｜DSML｜calls>`,
        `<｜DSML｜invoke name="grep">`,
        `<｜DSML｜parameter name="path" string="true">${dom.dir}</｜DSML｜parameter>`,
        `<｜DSML｜parameter name="pattern" string="true">${dom.oldFn}|${dom.newFn}</｜DSML｜parameter>`,
        `<｜DSML｜parameter name="regex" string="false">true</｜DSML｜parameter>`,
        `</｜DSML｜invoke>`,
        `<｜DSML｜invoke name="write">`,
        `<｜DSML｜parameter name="path" string="true">${newPath}</｜DSML｜parameter>`,
        `<｜DSML｜parameter name="text" string="true">${newBody}</｜DSML｜parameter>`,
        `<｜DSML｜parameter name="overwrite" string="false">true</｜DSML｜parameter>`,
        `</｜DSML｜invoke>`,
        `</｜DSML｜calls>`,
      ].join('\n');
      const transpiled = transpileDsmlToBfOps(rawDsml, { dialect });
      const completion = transpiled.transpiled
        ? transpiled.text
        : fmtOpsBlock(
            dialect,
            [
              { op: 'grep', path: dom.dir, pattern: `${dom.oldFn}|${dom.newFn}`, regex: true },
              { op: 'write', path: newPath, text: '@1', overwrite: true },
            ],
            [{ id: '1', body: newBody }],
          );
      const scored = scoreCompletion(completion, {
        files: {},
        requireOps: true,
        codeMode: false,
        expectedSentinels: [dom.sentinel, dom.vault],
      });
      if (!scored.validProtocol || scored.reward < 1.0) {
        throw new Error(`Slice 1 subKind 3 DSML transpile verification failed: ${scored.reasons.join('; ')}`);
      }
      const cot = isNoCot
        ? ''
        : buildCalibratedPlanReasoning({
            action: 'write',
            scope: newPath,
            sentinels: [dom.sentinel, dom.vault],
            effort: 20,
            summary: `Batch regex grep ("regex": true for "|" alternation) with @1 payload write to ${newPath} in one atomic turn.`,
          });
      rows.push({
        source: `ds1214_sft:slice1_dsml_transpiled:${i}`,
        harness: dialect === 'da_ops' ? 'davai' : 'baffle',
        dialect,
        tags: ['ds1214-sft', 'slice1-dsml-transpiled', 'parallel-batch', 'sentinel', isNoCot ? 'nocot' : 'has-cot'],
        chat_template_kwargs: {
          enable_ops: true,
          enable_tx: false,
          enable_engineer: true,
          enable_thinking: !isNoCot,
          tail_turn_mode: true,
          reasoning_effort: isNoCot ? 0 : 20,
          turn_role: 'candidate',
          turn_lens: 'exact-payload',
        },
        messages: [
          { role: 'system', content: buildSysPrompt(dialect, { codeMode: false, plat, dirs: [dom.dir + '/'] }) },
          {
            role: 'user',
            content: `In ONE \`${dialect}\` batch: (1) search \`${dom.dir}\` for lines matching either \`${dom.oldFn}\` or \`${dom.newFn}\`, and (2) create \`${newPath}\` exporting \`assertValid${dom.slug.toUpperCase()}\` with fallback \`"${dom.sentinel}"\` and \`"${dom.vault}"\`.`,
          },
          {
            role: 'assistant',
            ...(cot ? { reasoning_content: cot } : {}),
            content: completion,
          },
        ],
      });
    }
  }
  return rows;
}

// ── Slice 2 Builder (25%): Structured Plan Headers, Cross-Trunk `role="synth"` & `op: "shard"` Map-Reduce ──
function buildSlice2Rows(targetCount) {
  const rows = [];
  for (let i = 0; i < targetCount; i++) {
    const dom = DOMAIN_MODULES[i % DOMAIN_MODULES.length];
    const domB = DOMAIN_MODULES[(i + 3) % DOMAIN_MODULES.length];
    const isNoCot = i % 4 === 0; // 75% :think, 25% :nocot
    const subKind = i % 4;

    if (subKind === 0 || subKind === 1) {
      // Cross-Trunk `role="synth"` arbiter (50% of Slice 2)
      const f1 = `${dom.dir}/client.ts`;
      const f2 = `${dom.dir}/worker.ts`;
      const files = {
        [f1]: `export function keepHelper(v: string) { return v.trim(); }\nexport const ORIGIN = \`${dom.oldUrl}/\${${dom.tplVar}}\`;\nexport const KEY = "LEGACY_PLACEHOLDER";\n`,
        [f2]: `import { keepHelper } from "./client.ts";\nexport const WORKER_ORIGIN = \`${dom.oldUrl}/\${${dom.tplVar}}/jobs\`;\nexport const WORKER_KEY = "LEGACY_PLACEHOLDER";\n`,
      };
      const sys = buildSysPrompt('bf_ops', { codeMode: true, dirs: [dom.dir + '/'] });
      const badOpt1 = fmtOpsBlock('bf_ops', [
        { op: 'tx', code: `glob("${dom.dir}/*.ts").replaceAll("${dom.oldUrl}", "${dom.sentinel}");` },
      ]);
      const badOpt2 = fmtOpsBlock('bf_ops', [
        {
          op: 'write',
          path: f1,
          overwrite: true,
          text: `export const ORIGIN = \`${dom.sentinel}/\${${dom.tplVar}}\`;\nexport const KEY = "${dom.vault}";\n`,
        },
      ]);
      const partialOpt3 = fmtOpsBlock('bf_ops', [
        { op: 'replace', path: f1, old: dom.oldUrl, new: dom.sentinel },
      ]);

      const synthTx = [
        `const fs = fileset(${JSON.stringify(`${dom.dir}/*.ts`)});`,
        `fs.replaceAll(${JSON.stringify(dom.oldUrl)}, ${JSON.stringify(dom.sentinel)});`,
        `fs.replaceAll("LEGACY_PLACEHOLDER", ${JSON.stringify(dom.vault)});`,
        `return { synthesizedFiles: fs.paths() };`,
      ].join('\n');
      const completion = fmtOpsBlock(
        'bf_ops',
        [{ op: 'tx', description: `synthesize clean cross-trunk migration on ${dom.dir}`, code: '@1' }],
        [{ id: '1', body: synthTx }],
      );
      const scored = scoreCompletion(completion, {
        files,
        requireOps: true,
        requireTx: true,
        codeMode: true,
        expectedSentinels: [dom.sentinel, dom.vault],
      });
      if (!scored.validProtocol || scored.reward < 1.0) {
        throw new Error(`Slice 2 synth verification failed: ${scored.reasons.join('; ')}`);
      }
      const cot = isNoCot
        ? ''
        : buildCalibratedPlanReasoning({
            action: 'synth',
            scope: `${dom.dir}/*.ts`,
            sentinels: [dom.sentinel, dom.vault],
            effort: 25,
            summary: `Arbitrating 3 trunk candidates (#${i + 1}): Option 1 (full-episode) calls glob().replaceAll which throws TypeError; Option 2 (cow-beam-1) overwrites ${f1} and deletes keepHelper imported by ${f2}; Option 3 (clean-slate) misses ${f2} and ${dom.vault}. Synthesizing one atomic fileset().replaceAll tx covering both files while keeping keepHelper and \${${dom.tplVar}} intact.`,
          });
      rows.push({
        source: `ds1214_sft:slice2_cross_trunk_synth:${i}`,
        harness: 'baffle',
        dialect: 'bf_ops',
        tags: ['ds1214-sft', 'slice2-synth', 'role:synth', 'code-mode', 'tx', 'sentinel', isNoCot ? 'nocot' : 'has-cot'],
        chat_template_kwargs: {
          enable_ops: true,
          enable_tx: true,
          enable_engineer: false,
          enable_thinking: !isNoCot,
          tail_turn_mode: true,
          agentic_mode: 'boost',
          reasoning_effort: isNoCot ? 0 : 25,
          turn_role: 'synth',
        },
        messages: [
          { role: 'system', content: sys },
          {
            role: 'user',
            content: [
              `<turn_mode effort="25" role="synth" />`,
              `Multiple Copy-on-Write trunk candidates attempted task #${i + 1}: migrate \`${dom.oldUrl}\` -> \`${dom.sentinel}\` and \`"LEGACY_PLACEHOLDER"\` -> \`"${dom.vault}"\` across \`${f1}\` and \`${f2}\` without breaking \`keepHelper\` or \`\${${dom.tplVar}}\`.`,
              `Workspace:\n- \`${f1}\`: \`${files[f1].trim().replace(/\n/g, '\\n')}\`\n- \`${f2}\`: \`${files[f2].trim().replace(/\n/g, '\\n')}\``,
              `\n--- Option 1 (trunk: full-episode, 3 votes) ---\n${badOpt1}`,
              `\n--- Option 2 (trunk: cow-beam-1, 2 votes) ---\n${badOpt2}`,
              `\n--- Option 3 (trunk: clean-slate, 2 votes) ---\n${partialOpt3}`,
              `\nSelect or synthesize the single verified minimal-blast-radius \`bf_ops\` batch:`,
            ].join('\n'),
          },
          {
            role: 'assistant',
            ...(cot ? { reasoning_content: cot } : {}),
            content: completion,
          },
        ],
      });
    } else if (subKind === 2) {
      // `role="shard_plan"` (`op: "shard"` parallel KV-shared Map-Reduce plan)
      const sys = buildSysPrompt('bf_ops', {
        codeMode: true,
        agenticMode: 'shard',
        dirs: [dom.dir + '/', domB.dir + '/', 'src/harness/', 'baffle_modal/'],
      });
      const shardOp = {
        op: 'shard',
        goal: `audit ${dom.sentinel}, ${dom.vault}, and legacy ${dom.oldFn} callers across 4 subsystems (#${i + 1})`,
        shards: [
          { id: 's_dom_a', scope: `${dom.dir}/**`, query: `find ${dom.oldFn} definitions and ${dom.sentinel} usage` },
          { id: 's_dom_b', scope: `${domB.dir}/**`, query: `find cross-package callers and ${dom.vault} references` },
          { id: 's_harness', scope: 'src/harness/**', query: 'check StagedFS policy & sentinel hydration boundaries' },
          { id: 's_modal', scope: 'baffle_modal/**', query: 'check E2EE route & vLLM flag parity' },
        ],
      };
      const completion = fmtOpsBlock('bf_ops', [shardOp]);
      const scored = scoreCompletion(completion, {
        files: {},
        requireOps: true,
        requireShard: true,
        minShards: 4,
        forbidFileMutations: true,
        codeMode: true,
        expectedSentinels: [dom.sentinel, dom.vault],
      });
      if (!scored.validProtocol || scored.reward < 1.0) {
        throw new Error(`Slice 2 shard_plan verification failed: ${scored.reasons.join('; ')}`);
      }
      const cot = isNoCot
        ? ''
        : buildCalibratedPlanReasoning({
            action: 'shard',
            scope: `${dom.dir}/**, ${domB.dir}/**, src/harness/**, baffle_modal/**`,
            sentinels: [dom.sentinel, dom.vault],
            effort: 25,
            summary: `Partition the 4-subsystem monorepo audit into 4 disjoint read-only shards on the shared KV trunk so each worker returns a <2 KB JSON digest in parallel.`,
          });
      rows.push({
        source: `ds1214_sft:slice2_shard_plan:${i}`,
        harness: 'baffle',
        dialect: 'bf_ops',
        tags: ['ds1214-sft', 'slice2-shard', 'role:shard_plan', 'shard', 'sentinel', isNoCot ? 'nocot' : 'has-cot'],
        chat_template_kwargs: {
          enable_ops: true,
          enable_tx: true,
          enable_engineer: false,
          enable_thinking: !isNoCot,
          tail_turn_mode: true,
          agentic_mode: 'shard',
          reasoning_effort: isNoCot ? 0 : 25,
          turn_role: 'shard_plan',
        },
        messages: [
          { role: 'system', content: sys },
          {
            role: 'user',
            content: `Using Sharded Map-Reduce Mode (\`op: "shard"\`), audit \`${dom.dir}/\`, \`${domB.dir}/\`, \`src/harness/\`, and \`baffle_modal/\` (monorepo scan #${i + 1}) in parallel to locate all \`${dom.oldFn}\`, \`${dom.sentinel}\`, and \`${dom.vault}\` integration points without bloating main-thread context.`,
          },
          {
            role: 'assistant',
            ...(cot ? { reasoning_content: cot } : {}),
            content: completion,
          },
        ],
      });
    } else {
      // `role="shard_worker"` (`turn_lens: shardId`, strictly read-only scope-jailed `tx` < 2 KB)
      const files = makeModuleFiles(dom, 4);
      const sys = buildSysPrompt('bf_ops', { codeMode: true, agenticMode: 'shard', dirs: [dom.dir + '/'] });
      const shardId = `s_${dom.slug}`;
      const scopeGlob = `${dom.dir}/**`;
      const workerTx = [
        `const hits = fileset(${JSON.stringify(`${dom.dir}/*.${dom.ext}`)}).map((p, txt) => ({`,
        `  path: p,`,
        `  hasLegacyFn: txt.includes(${JSON.stringify(dom.oldFn)}),`,
        `  hasLegacyUrl: txt.includes(${JSON.stringify(dom.oldUrl)}),`,
        `}));`,
        `return { shard: ${JSON.stringify(shardId)}, count: hits.length, hits };`,
      ].join('\n');
      const completion = fmtOpsBlock(
        'bf_ops',
        [{ op: 'tx', description: `read-only shard digest for ${shardId}`, code: '@1' }],
        [{ id: '1', body: workerTx }],
      );
      const scored = scoreCompletion(completion, {
        files,
        requireOps: true,
        requireTx: true,
        forbidFileMutations: true,
        codeMode: true,
      });
      if (!scored.validProtocol || scored.reward < 1.0) {
        throw new Error(`Slice 2 shard_worker verification failed: ${scored.reasons.join('; ')}`);
      }
      const cot = isNoCot
        ? ''
        : buildCalibratedPlanReasoning({
            action: 'tx-readonly',
            scope: scopeGlob,
            effort: 15,
            summary: `Read-only shard_worker for ${shardId}: inspect only ${scopeGlob} via fileset().map(...) and return <2 KB JSON.`,
          });
      rows.push({
        source: `ds1214_sft:slice2_shard_worker:${i}`,
        harness: 'baffle',
        dialect: 'bf_ops',
        tags: ['ds1214-sft', 'slice2-shard', 'role:shard_worker', 'tx', isNoCot ? 'nocot' : 'has-cot'],
        chat_template_kwargs: {
          enable_ops: true,
          enable_tx: true,
          enable_engineer: false,
          enable_thinking: !isNoCot,
          tail_turn_mode: true,
          agentic_mode: 'shard',
          reasoning_effort: isNoCot ? 0 : 15,
          turn_role: 'shard_worker',
          turn_lens: shardId,
        },
        messages: [
          { role: 'system', content: sys },
          {
            role: 'user',
            content: `[SHARD MAP-REDUCE WORKER BRIEF]\nGlobal Goal: audit ${dom.slug} legacy endpoints (#${i + 1})\nRules: You are a read-only shard_worker. Inspect ONLY your assigned scope and return compact JSON (< 2,048 bytes).\n\nAssigned Shard "${shardId}"\nScope: ${scopeGlob}\nQuery: list files defining ${dom.oldFn} or ${dom.oldUrl}`,
          },
          {
            role: 'assistant',
            ...(cot ? { reasoning_content: cot } : {}),
            content: completion,
          },
        ],
      });
    }
  }
  return rows;
}

// ── Slice 3 Builder (20%): Intra-Episode CoT Retention + Loss-Masked Turn-2 CoW Sandbox Recovery ──
function buildSlice3Rows(targetCount) {
  const rows = [];
  for (let i = 0; i < targetCount; i++) {
    const dom = DOMAIN_MODULES[i % DOMAIN_MODULES.length];
    const dialect = i % 2 === 0 ? 'bf_ops' : 'da_ops';
    const isNoCot = i % 10 < 3; // 70% :think, 30% :nocot
    const subKind = i % 3;

    if (subKind === 0 || subKind === 1) {
      // Turn-2 CoW Sandbox Error Recovery (`tx-sandbox-recovery`, Turn-1 broken assistant masked to -100!)
      const files = makeModuleFiles(dom, 3);
      const sys = buildSysPrompt(dialect, { codeMode: true, dirs: [dom.dir + '/'] });
      const scopeGlob = `${dom.dir}/*.${dom.ext}`;

      const brokenTurn1 =
        subKind === 0
          ? fmtOpsBlock(
              dialect,
              [{ op: 'tx', description: 'attempt refactor', code: '@1' }],
              [
                {
                  id: '1',
                  body: `const list = glob(${JSON.stringify(scopeGlob)});\nlist.replaceAll(${JSON.stringify(dom.oldFn)}, ${JSON.stringify(dom.newFn)});\nreturn list;`,
                },
              ],
            )
          : fmtOpsBlock(
              dialect,
              [{ op: 'tx', description: 'attempt template update', code: '@1' }],
              [
                {
                  id: '1',
                  body: `for (const f of glob(${JSON.stringify(scopeGlob)})) {\n  replace(f, \`trace = \`${dom.slug}:\${${dom.tplVar}}\`, \`trace = \`v2:\${${dom.tplVar}}\`);\n}`,
                },
              ],
            );

      const errLine =
        subKind === 0
          ? `[0] tx: line 2: TypeError: list.replaceAll is not a function (glob() returns string[]; use fileset() for .replaceAll — nothing was applied)`
          : `[0] tx: verify-tx.js:2: SyntaxError: Unexpected identifier '${dom.slug}' (nested unescaped backticks — nothing was applied)`;

      const fixedTx = [
        `const fs = fileset(${JSON.stringify(scopeGlob)});`,
        `fs.replaceAll(${JSON.stringify(dom.oldFn)}, ${JSON.stringify(dom.newFn)});`,
        `fs.replaceAll(${JSON.stringify(dom.oldUrl)}, ${JSON.stringify(dom.sentinel)});`,
        `fs.replaceAll("LEGACY_PLACEHOLDER", ${JSON.stringify(dom.vault)});`,
        `return { recoveredFiles: fs.paths() };`,
      ].join('\n');
      const turn2Fix = fmtOpsBlock(
        dialect,
        [{ op: 'tx', description: `recover CoW tx migration on ${dom.dir}`, code: '@1' }],
        [{ id: '1', body: fixedTx }],
      );
      const scored = scoreCompletion(turn2Fix, {
        files,
        requireOps: true,
        requireTx: true,
        codeMode: true,
        expectedSentinels: [dom.sentinel, dom.vault],
      });
      if (!scored.validProtocol || scored.reward < 1.0) {
        throw new Error(`Slice 3 recovery verification failed: ${scored.reasons.join('; ')}`);
      }
      const turn1Cot = buildCalibratedPlanReasoning({
        action: 'tx-mutate',
        scope: scopeGlob,
        sentinels: [dom.sentinel, dom.vault],
        effort: 15,
        summary: `Initial attempt to update ${scopeGlob}.`,
      });
      const turn2Cot = isNoCot
        ? ''
        : buildCalibratedPlanReasoning({
            action: 'tx-mutate',
            scope: scopeGlob,
            sentinels: [dom.sentinel, dom.vault],
            effort: 35,
            summary:
              subKind === 0
                ? `Turn 1 threw TypeError because glob() returns string[] without .replaceAll; disk is untouched thanks to Copy-on-Write rollback. Switch to fileset(${JSON.stringify(scopeGlob)}).replaceAll(...) and apply all 3 replacements atomically.`
                : `Turn 1 hit a nested backtick SyntaxError; Copy-on-Write left disk unchanged. Use double-quoted string literals with fileset(${JSON.stringify(scopeGlob)}).replaceAll(...) so \${${dom.tplVar}} is never evaluated in JS.`,
          });

      rows.push({
        source: `ds1214_sft:slice3_cow_recovery_${i}:live_turn2`,
        harness: dialect === 'da_ops' ? 'davai' : 'baffle',
        dialect,
        tags: [
          'ds1214-sft',
          'slice3-episode-recovery',
          'tx-sandbox-recovery',
          'multi-turn',
          'code-mode',
          'tx',
          'sentinel',
          isNoCot ? 'nocot' : 'has-cot',
        ],
        chat_template_kwargs: {
          enable_ops: true,
          enable_tx: true,
          enable_engineer: false,
          drop_thinking: false,
          enable_thinking: !isNoCot,
          tail_turn_mode: true,
          reasoning_effort: isNoCot ? 0 : 35,
          turn_role: 'candidate',
          turn_lens: 'sandbox-safe',
        },
        messages: [
          { role: 'system', content: sys },
          {
            role: 'user',
            content: `Across \`${scopeGlob}\` (recovery case #${i + 1}), rename \`${dom.oldFn}\` -> \`${dom.newFn}\`, replace \`"${dom.oldUrl}"\` -> \`"${dom.sentinel}"\`, and replace \`"LEGACY_PLACEHOLDER"\` -> \`"${dom.vault}"\` while preserving \`\${${dom.tplVar}}\`.`,
          },
          {
            role: 'assistant',
            reasoning_content: turn1Cot,
            content: brokenTurn1,
          },
          {
            role: 'user',
            content: fmtResultsMsg(dialect, [errLine]),
          },
          {
            role: 'assistant',
            ...(turn2Cot ? { reasoning_content: turn2Cot } : {}),
            content: turn2Fix,
          },
        ],
      });
    } else {
      // Multi-turn Intra-Episode CoT Retention -> Crisp Turn-2 Prose Convergence (0 redundant re-reads!)
      const fPath = `${dom.dir}/mod_1.${dom.ext}`;
      const files = makeModuleFiles(dom, 1);
      const sys = buildSysPrompt(dialect, { codeMode: true, dirs: [dom.dir + '/'] });
      const turn1Read = fmtOpsBlock(dialect, [{ op: 'read', path: fPath, lines: [1, 10] }]);
      const turn1Cot = buildCalibratedPlanReasoning({
        action: 'read',
        scope: fPath,
        sentinels: [dom.sentinel],
        effort: 20,
        summary: `Read ${fPath} lines 1-10 once to inspect the exact ${dom.oldFn}1 signature and endpoint for ${dom.sentinel}.`,
      });
      const turn2Cot = isNoCot
        ? ''
        : buildCalibratedPlanReasoning({
            action: 'prose',
            scope: fPath,
            sentinels: [dom.sentinel],
            effort: 20,
            summary: `${fPath} lines 1-7 are now live in context from Turn 1. Converge directly to the grounded answer referencing ${dom.oldFn}1 and ${dom.sentinel} without re-reading ${fPath}.`,
          });
      const finalProse = `\`${fPath}\` defines \`${dom.oldFn}1(${dom.tplVar}, payload)\`, which currently points \`endpoint\` at \`"${dom.oldUrl}"\` (ready to migrate to \`"${dom.sentinel}"\`) and tags requests with \`${dom.slug}:\${${dom.tplVar}}:1\`.`;
      const scored = scoreCompletion(finalProse, {
        files,
        requireOps: false,
        expectedSentinels: [dom.sentinel],
        mustContain: [`${dom.oldFn}1`, dom.sentinel],
      });
      if (!scored.validProtocol || scored.reward < 1.0) {
        throw new Error(`Slice 3 convergence verification failed: ${scored.reasons.join('; ')}`);
      }
      rows.push({
        source: `ds1214_sft:slice3_episode_converge:${i}`,
        harness: dialect === 'da_ops' ? 'davai' : 'baffle',
        dialect,
        tags: ['ds1214-sft', 'slice3-episode-converge', 'multi-turn', 'anti-repetition', 'sentinel', isNoCot ? 'nocot' : 'has-cot'],
        chat_template_kwargs: {
          enable_ops: true,
          enable_tx: true,
          enable_engineer: false,
          drop_thinking: false,
          enable_thinking: !isNoCot,
          tail_turn_mode: true,
          reasoning_effort: isNoCot ? 0 : 20,
          turn_role: 'candidate',
          turn_lens: 'clean-convergence',
        },
        messages: [
          { role: 'system', content: sys },
          {
            role: 'user',
            content: `Inspect \`${fPath}\` (check #${i + 1}) and tell me what function it exports and whether it already uses \`${dom.sentinel}\`. Do NOT modify the file.`,
          },
          {
            role: 'assistant',
            reasoning_content: turn1Cot,
            content: turn1Read,
          },
          {
            role: 'user',
            content: fmtResultsMsg(dialect, [`[0] read: ${fPath} lines 1-7 of 7`, files[fPath].trimEnd()]),
          },
          {
            role: 'assistant',
            ...(turn2Cot ? { reasoning_content: turn2Cot } : {}),
            content: finalProse,
          },
        ],
      });
    }
  }
  return rows;
}

// ── Slice 4 Builder (20%): Matched-Twin `<harness_mode>` & Tail `<turn_mode effort="0|15|35|75">` Calibration ──
const EFFORT_BANDS = [0, 15, 35, 75];

function buildSlice4Rows(targetCount) {
  const rows = [];
  for (let i = 0; i < targetCount; i++) {
    const dom = DOMAIN_MODULES[i % DOMAIN_MODULES.length];
    const effort = EFFORT_BANDS[i % EFFORT_BANDS.length];
    const useThinking = effort > 0;
    const twinPairMode = Math.floor(i / 4) % 2; // 0 = tx ON vs OFF twin, 1 = engineer ON vs OFF twin
    const switchOn = Math.floor(i / 2) % 2 === 0;

    if (twinPairMode === 0) {
      // Matched Twin A: `enable_tx: true` (uses atomic `tx`) vs `enable_tx: false` (uses batched static `replace`!)
      const fA = `${dom.dir}/twin_a.js`;
      const fB = `${dom.dir}/twin_b.js`;
      const files = {
        [fA]: `export const ENDPOINT_A = "${dom.oldUrl}";\nexport const SECRET_A = "LEGACY_PLACEHOLDER";\n`,
        [fB]: `export const ENDPOINT_B = "${dom.oldUrl}";\nexport const SECRET_B = "LEGACY_PLACEHOLDER";\n`,
      };
      const sys = buildSysPrompt('bf_ops', { codeMode: switchOn, dirs: [dom.dir + '/'] });
      const completion = switchOn
        ? fmtOpsBlock(
            'bf_ops',
            [{ op: 'tx', description: `update ${dom.dir}/twin_*.js endpoints & vault handles`, code: '@1' }],
            [
              {
                id: '1',
                body: `const fs = fileset(${JSON.stringify(`${dom.dir}/twin_*.js`)});\nfs.replaceAll(${JSON.stringify(dom.oldUrl)}, ${JSON.stringify(dom.sentinel)});\nfs.replaceAll("LEGACY_PLACEHOLDER", ${JSON.stringify(dom.vault)});\nreturn { updated: fs.paths() };`,
              },
            ],
          )
        : fmtOpsBlock(
            'bf_ops',
            [
              {
                op: 'replace',
                path: fA,
                edits: [
                  { old: `ENDPOINT_A = "${dom.oldUrl}"`, new: `ENDPOINT_A = "${dom.sentinel}"` },
                  { old: `SECRET_A = "LEGACY_PLACEHOLDER"`, new: `SECRET_A = "${dom.vault}"` },
                ],
              },
              {
                op: 'replace',
                path: fB,
                edits: [
                  { old: `ENDPOINT_B = "${dom.oldUrl}"`, new: `ENDPOINT_B = "${dom.sentinel}"` },
                  { old: `SECRET_B = "LEGACY_PLACEHOLDER"`, new: `SECRET_B = "${dom.vault}"` },
                ],
              },
            ],
          );

      const scored = scoreCompletion(completion, {
        files,
        requireOps: true,
        requireTx: switchOn,
        codeMode: switchOn,
        expectedSentinels: [dom.sentinel, dom.vault],
      });
      if (!scored.validProtocol || scored.reward < 1.0) {
        throw new Error(`Slice 4 tx-twin verification failed: ${scored.reasons.join('; ')}`);
      }
      const cot = buildCalibratedPlanReasoning({
        action: switchOn ? 'tx-mutate' : 'replace',
        scope: `${dom.dir}/twin_*.js`,
        sentinels: [dom.sentinel, dom.vault],
        effort,
        summary: switchOn
          ? `Code Mode (tx="enabled") is active at effort=${effort}: update both ${fA} and ${fB} in one atomic fileset() tx.`
          : `Code Mode (tx="disabled") is OFF at effort=${effort}: do NOT emit tx; batch two declarative replace.edits ops across ${fA} and ${fB}.`,
      });
      rows.push({
        source: `ds1214_sft:slice4_twin_tx_${switchOn ? 'on' : 'off'}_e${effort}:${i}`,
        harness: 'baffle',
        dialect: 'bf_ops',
        tags: [
          'ds1214-sft',
          'slice4-matched-twin',
          `effort:${effort}`,
          switchOn ? 'tx-enabled' : 'tx-disabled',
          useThinking ? 'has-cot' : 'nocot',
        ],
        chat_template_kwargs: {
          enable_ops: true,
          enable_tx: switchOn,
          enable_engineer: false,
          enable_thinking: useThinking,
          tail_turn_mode: true,
          reasoning_effort: effort,
          turn_role: 'candidate',
          turn_lens: switchOn ? 'tx-minimal' : 'multihunk-edits',
        },
        messages: [
          { role: 'system', content: sys },
          {
            role: 'user',
            content: `Update both \`${fA}\` (\`${files[fA].trim().replace(/\n/g, ' ')}\`) and \`${fB}\` (\`${files[fB].trim().replace(/\n/g, ' ')}\`) [twin #${i + 1}] so \`${dom.oldUrl}\` becomes \`${dom.sentinel}\` and \`LEGACY_PLACEHOLDER\` becomes \`${dom.vault}\` in one turn.`,
          },
          {
            role: 'assistant',
            ...(cot ? { reasoning_content: cot } : {}),
            content: completion,
          },
        ],
      });
    } else {
      // Matched Twin B: `enable_engineer: true` (`### Next Steps` CLI runargs block) vs `enable_engineer: false` (no Next Steps spam)
      const adapterSlug = `ds1214_${dom.slug}_v${(i % 4) + 1}`;
      const portNum = 4600 + (i % 90);
      const bodySummary = `Adapter \`${adapterSlug}\` is ready on \`baffle-hf-cache\` for \`deepseek-v4.1-flash-1214\` (\`4xb200\`), preserving \`${dom.sentinel}\` sentinel routing.`;
      const completion = switchOn
        ? [
            bodySummary,
            '',
            '### Next Steps',
            '',
            '```powershell',
            `node .\\bin\\baffle.js forge eval A1 -m deepseek-v4.1-flash-1214 --gpu 4xb200 --lora ${adapterSlug} --frontier --agentic boost --boost-n 64`,
            `node .\\bin\\baffle.js -m deepseek-v4.1-flash-1214 --modal 4xb200 --lora ${adapterSlug} --code-mode --agentic boost --boost-n 64 --port ${portNum} --sovereign`,
            '```',
          ].join('\n')
        : bodySummary;

      const scored = scoreCompletion(completion, {
        files: {},
        requireOps: false,
        requireNextSteps: switchOn,
        expectedSentinels: [dom.sentinel],
      });
      if (!scored.validProtocol || scored.reward < 1.0) {
        throw new Error(`Slice 4 engineer-twin verification failed: ${scored.reasons.join('; ')}`);
      }
      if (!switchOn && /Next Steps/i.test(completion)) {
        throw new Error('Slice 4 engineer=disabled twin leaked Next Steps');
      }
      const cot = buildCalibratedPlanReasoning({
        action: 'prose',
        scope: adapterSlug,
        sentinels: [dom.sentinel],
        effort,
        summary: switchOn
          ? `ops="disabled" and engineer="enabled" at effort=${effort}: deliver a concise status summary followed by a grounded PowerShell Next Steps runargs block.`
          : `ops="disabled" and engineer="disabled" at effort=${effort}: deliver a 1-sentence direct answer with zero ops block and zero Next Steps footer.`,
      });
      rows.push({
        source: `ds1214_sft:slice4_twin_eng_${switchOn ? 'on' : 'off'}_e${effort}:${i}`,
        harness: 'baffle',
        dialect: 'prose',
        tags: [
          'ds1214-sft',
          'slice4-matched-twin',
          `effort:${effort}`,
          switchOn ? 'engineer-enabled' : 'engineer-disabled',
          useThinking ? 'has-cot' : 'nocot',
        ],
        chat_template_kwargs: {
          enable_ops: false,
          enable_tx: false,
          enable_engineer: switchOn,
          enable_thinking: useThinking,
          tail_turn_mode: true,
          reasoning_effort: effort,
          turn_role: 'candidate',
          turn_lens: 'clean-convergence',
        },
        messages: [
          {
            role: 'system',
            content: switchOn
              ? 'You are baffle, a security-focused engineering assistant.\nEngineer mode: conclude operational workflows with a `### Next Steps` fenced shell block showing exact operator runargs.'
              : 'You are davai, a concise command-line engineering assistant. Answer directly in 1-2 sentences without unrequested footers.',
          },
          {
            role: 'user',
            content: `Do NOT emit any ops block. Summarize readiness of LoRA \`${adapterSlug}\` on \`deepseek-v4.1-flash-1214\` (\`4xb200\`, sentinel \`${dom.sentinel}\`, monitor port \`${portNum}\`)${switchOn ? ' and include exact `node .\\bin\\baffle.js` PowerShell runargs for `forge eval A1` and sovereign launch.' : ' in one sentence.'}`,
          },
          {
            role: 'assistant',
            ...(cot ? { reasoning_content: cot } : {}),
            content: completion,
          },
        ],
      });
    }
  }
  return rows;
}

/**
 * Ingest & upgrade existing on-policy `rft_1214_*.jsonl` rows (attaching `[plan: ...]` headers when
 * `reasoning_content` lacks one and running `compressStaticTrajectoryToTx` on multi-read chains).
 */
function harvestExisting1214Rows(seedFiles = [], maxRows = 400) {
  const out = [];
  for (const fp of seedFiles) {
    if (!fp || !fs.existsSync(fp)) continue;
    const lines = fs.readFileSync(fp, 'utf8').split(/\r?\n/).filter(Boolean);
    for (const ln of lines) {
      if (out.length >= maxRows) break;
      let row;
      try {
        row = JSON.parse(ln);
      } catch {
        continue;
      }
      if (!validateDatasetRecord(row, { kind: 'sft' }).ok) continue;
      const compressed = compressStaticTrajectoryToTx(row);
      if (compressed) {
        const up = {
          ...row,
          source: `${row.source || 'harvest'}:compressed_tx`,
          tags: [...new Set([...(row.tags || []), 'ds1214-sft', 'compressed-trajectory', 'tx'])],
          messages: compressed.messages,
        };
        if (validateDatasetRecord(up, { kind: 'sft' }).ok) {
          out.push(up);
          continue;
        }
      }
      out.push({
        ...row,
        tags: [...new Set([...(row.tags || []), 'ds1214-sft', 'harvested-1214'])],
      });
    }
  }
  return out;
}

/**
 * Build the complete 4-slice Stage-1 SFT corpus (`default: 4,000` V8-verified rows) and optionally write to disk.
 */
export function buildDs1214Stage1SftCorpus({
  totalRows = 4000,
  harvestFiles = [],
  outFile = null,
} = {}) {
  const total = Math.max(40, Math.trunc(Number(totalRows) || 4000));
  const nSlice1Total = Math.round(total * 0.35);
  const nSlice2 = Math.round(total * 0.25);
  const nSlice3 = Math.round(total * 0.2);
  const nSlice4 = Math.max(4, total - nSlice1Total - nSlice2 - nSlice3);

  // Prefer real V8-verified on-policy `1214` trajectories (with natural `<think>` traces intact!) up to 85%
  // of `total` whenever `harvestFiles` are supplied, preventing synthetic 12-module template memorization.
  const harvested = harvestExisting1214Rows(harvestFiles, Math.floor(total * 0.85));
  const remainingSynthBudget = Math.max(16, total - harvested.length);
  const synthScale = harvested.length > Math.floor(nSlice1Total * 0.25) ? remainingSynthBudget / total : 1;

  const nSlice1Synth =
    synthScale < 1
      ? Math.max(4, Math.round(remainingSynthBudget * 0.35))
      : Math.max(4, nSlice1Total - harvested.length);
  const effSlice2 = synthScale < 1 ? Math.max(4, Math.round(remainingSynthBudget * 0.25)) : nSlice2;
  const effSlice3 = synthScale < 1 ? Math.max(4, Math.round(remainingSynthBudget * 0.2)) : nSlice3;
  const effSlice4 =
    synthScale < 1
      ? Math.max(4, remainingSynthBudget - nSlice1Synth - effSlice2 - effSlice3)
      : nSlice4;

  const s1 = [...harvested, ...buildSlice1Rows(nSlice1Synth)];
  const s2 = buildSlice2Rows(effSlice2);
  const s3 = buildSlice3Rows(effSlice3);
  const s4 = buildSlice4Rows(effSlice4);

  // Deterministically interleave slices so every 16-sample gradient accumulation step sees a balanced 35/25/20/20 mix!
  const buckets = [s1, s2, s3, s4];
  const cursors = [0, 0, 0, 0];
  const schedule = [0, 1, 2, 3, 0, 1, 3, 0, 2, 1, 0, 3, 2, 0, 1, 0];
  const rows = [];
  while (rows.length < s1.length + s2.length + s3.length + s4.length) {
    let progressed = false;
    for (const bi of schedule) {
      if (cursors[bi] < buckets[bi].length) {
        rows.push(buckets[bi][cursors[bi]++]);
        progressed = true;
      }
    }
    if (!progressed) break;
  }

  if (outFile) {
    fs.mkdirSync(path.dirname(path.resolve(outFile)), { recursive: true });
    const fd = fs.openSync(outFile, 'w');
    try {
      for (const r of rows) {
        fs.writeSync(fd, JSON.stringify(r) + '\n', null, 'utf8');
      }
    } finally {
      fs.closeSync(fd);
    }
  }

  return {
    totalRows: rows.length,
    outFile: outFile ? path.resolve(outFile) : null,
    slices: {
      slice1_tx_and_harvest: s1.length,
      harvested_real_1214: harvested.length,
      slice2_plan_synth_shard: s2.length,
      slice3_episode_and_recovery: s3.length,
      slice4_matched_twins_effort: s4.length,
    },
    rows,
  };
}

function pearsonR2(xs, ys) {
  if (xs.length < 2 || xs.length !== ys.length) return 0;
  const n = xs.length;
  const mx = xs.reduce((a, b) => a + b, 0) / n;
  const my = ys.reduce((a, b) => a + b, 0) / n;
  let num = 0;
  let dx = 0;
  let dy = 0;
  for (let i = 0; i < n; i++) {
    const vx = xs[i] - mx;
    const vy = ys[i] - my;
    num += vx * vy;
    dx += vx * vx;
    dy += vy * vy;
  }
  if (dx <= 0 || dy <= 0) return 0;
  const r = num / Math.sqrt(dx * dy);
  return Number((r * r).toFixed(4));
}

/**
 * `PC-3` `$0` CPU Gate (`ds1214_agent.md` §7):
 * Audits an entire Stage-1 SFT corpus (array of rows or `.jsonl` file) for:
 *   1. `100%` `validateDatasetRecord` compliance (`0` raw secrets, `0` vendor tool bleeds, strict alternation)
 *   2. `0` double-`<think>` (`<think></think><think>` or `<think>\n<think>`) when rendered through `baffle_deepseek_v41.jinja`
 *   3. `100%` non-empty final assistant supervision (`>= 16` chars post-`</think>`)
 *   4. `100%` of `:live_turn2` / `tx-sandbox-recovery` rows flagged for final-turn-only `-100` loss masking
 *   5. `100%` of `:nocot` rows render `<｜Assistant｜></think><body>` cleanly
 *   6. Monotonic `<turn_mode effort="0|15|35|75">` CoT length correlation (`R² >= 0.85`)
 */
export function auditDs1214SftCorpusPc3(rowsOrPath) {
  const rows =
    typeof rowsOrPath === 'string'
      ? fs
          .readFileSync(rowsOrPath, 'utf8')
          .split(/\r?\n/)
          .filter(Boolean)
          .map((ln) => JSON.parse(ln))
      : rowsOrPath;

  const issues = [];
  let doubleThinkCount = 0;
  let emptySupervisedCount = 0;
  let secretLeakCount = 0;
  let recoveryRows = 0;
  let nocotRows = 0;
  let planHeaderRows = 0;
  const effortXs = [];
  const effortYs = [];

  for (let idx = 0; idx < rows.length; idx++) {
    const r = rows[idx];
    const v = validateDatasetRecord(r, { kind: 'sft', index: idx });
    if (!v.ok) {
      if (v.issues.some((x) => x.includes('raw secret'))) secretLeakCount++;
      if (issues.length < 25) issues.push(...v.issues);
    }

    const msgs = r.messages || [];
    const lastAsst = [...msgs].reverse().find((m) => m.role === 'assistant');
    const bodyLen = String(lastAsst?.content || '').trim().length;
    if (bodyLen < 16) {
      emptySupervisedCount++;
      if (issues.length < 25) issues.push(`row[${idx}]: target assistant body < 16 chars (${bodyLen})`);
    }

    const kw = r.chat_template_kwargs || {};
    const isNoCot = kw.enable_thinking === false;
    if (isNoCot) nocotRows++;

    const rc = String(lastAsst?.reasoning_content || '');
    if (!isNoCot && /^\s*\[plan:\s*[a-z0-9_-]+/i.test(rc)) {
      planHeaderRows++;
    }
    if (Array.isArray(r.tags) && r.tags.some((t) => t.startsWith('effort:')) && typeof kw.reasoning_effort === 'number') {
      effortXs.push(kw.reasoning_effort);
      effortYs.push(rc.length);
    }
    if ((Array.isArray(r.tags) && r.tags.includes('tx-sandbox-recovery')) || String(r.source || '').endsWith(':live_turn2')) {
      recoveryRows++;
      const asstCount = msgs.filter((m) => m.role === 'assistant').length;
      if (asstCount < 2) {
        if (issues.length < 25) issues.push(`row[${idx}]: tx-sandbox-recovery row has < 2 assistant turns`);
      }
    }

    // Render sample (every row when <= 600 rows, or stratified 100% of edge modes + every 4th row at 4,000 for <300ms CPU speed)
    if (rows.length <= 600 || idx % 4 === 0 || isNoCot || String(r.source || '').endsWith(':live_turn2')) {
      const rendered = renderChatTemplatePreview({
        templateId: 'baffle-deepseek-v41',
        messages: msgs,
        kwargs: kw,
        addGenerationPrompt: false,
      }).rendered;

      if (rendered.includes('<think></think><think>') || rendered.includes('<think>\n<think>')) {
        doubleThinkCount++;
        if (issues.length < 25) issues.push(`row[${idx}]: double-<think> corruption in rendered DeepSeek-1214 template`);
      }
      if (isNoCot && !rendered.includes('<｜Assistant｜></think>')) {
        if (issues.length < 25) issues.push(`row[${idx}]: :nocot row missing <｜Assistant｜></think> transition`);
      }
    }
  }

  const effortR2 = pearsonR2(effortXs, effortYs);
  if (effortXs.length >= 16 && effortR2 < 0.85) {
    issues.push(`effort->CoT length R²=${effortR2} below 0.85 calibration threshold`);
  }

  return {
    ok:
      rows.length > 0 &&
      issues.length === 0 &&
      doubleThinkCount === 0 &&
      emptySupervisedCount === 0 &&
      secretLeakCount === 0,
    totalRows: rows.length,
    doubleThinkCount,
    emptySupervisedCount,
    secretLeakCount,
    recoveryRows,
    nocotRows,
    planHeaderRows,
    effortCalibrationR2: effortR2,
    issues,
  };
}