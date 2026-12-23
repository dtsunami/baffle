import { describe, it, expect } from 'vitest';
import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { extractBfOps } from '../src/harness/parser.js';
import {
  scoreCompletion,
  extractPriorReadContext,
  buildCodeModeFlows,
  buildForgeDataset,
  synthesizeNegativeVariant,
  computeDpoPairWeight,
  buildRolloutTasks,
  evaluateRolloutCandidate,
  selectBestRolloutForTask,
  CONTEXT_DISCIPLINE_BENCHMARK_TASKS,
  EXTENDED_BENCHMARK_TASKS,
  runForgeEval,
  collectPathclearTargets,
  parsePathclearArgs,
  computeOneMillionContextReadiness,
  formatOneMillionReadinessReport,
  parseForgeDflashArgs,
  formatForgeDflashDryRun,
  ForgeDflashController,
} from '../src/forge/index.js';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(HERE, '..');

function resolveTestPython() {
  const venvPy =
    process.platform === 'win32'
      ? path.join(REPO_ROOT, '.venv', 'Scripts', 'python.exe')
      : path.join(REPO_ROOT, '.venv', 'bin', 'python');
  return fs.existsSync(venvPy) ? venvPy : process.platform === 'win32' ? 'python' : 'python3';
}

describe('1. Anti-repetition & context-budget verifier + parser gates', () => {
  it('flags consecutive duplicate ops, alternating A-B-A-B ops, duplicate op blocks, and cross-turn redundant re-reads', () => {
    // 1A. Consecutive duplicate read-only ops are deduped at runtime for safety, AND flagged in `recovered`
    //     so `scoreCompletion` never awards `1.10` to duplicate-op completions!
    const consecText = [
      '```bf_ops',
      '{"ops": [{"op": "read", "path": "src/a.js"}, {"op": "read", "path": "src/a.js"}]}',
      '```',
    ].join('\n');
    const exConsec = extractBfOps(consecText);
    expect(exConsec.ops).toHaveLength(1);
    expect(exConsec.recovered).toContain('deduped 1 duplicate read-only op(s)');
    const scConsec = scoreCompletion(consecText, {
      files: { 'src/a.js': 'export const a = 1;\n' },
      requireOps: true,
    });
    expect(scConsec.reward).toBeLessThan(1.0);
    expect(scConsec.reasons.join('; ')).toContain('duplicate read-only op in batch');

    // 1B. Alternating non-adjacent duplicate ops (`A, B, A, B` — exact session 6e826bd7 Turn 4 failure!)
    const altText = [
      '```bf_ops',
      '{"ops": [',
      '  {"op": "read", "path": "src/voipms_sms.js"},',
      '  {"op": "read", "path": "src/voipms.js"},',
      '  {"op": "read", "path": "src/voipms_sms.js"},',
      '  {"op": "read", "path": "src/voipms.js"}',
      ']}',
      '```',
    ].join('\n');
    const scAlt = scoreCompletion(altText, {
      files: {
        'src/voipms_sms.js': 'export const sms = 1;\n',
        'src/voipms.js': 'export const sip = 2;\n',
      },
      requireOps: true,
    });
    expect(scAlt.reward).toBeLessThan(1.0);
    expect(scAlt.reasons.join('; ')).toContain('duplicate read-only op in batch');

    // 1C. Duplicate fenced op blocks (`block\nblock`) get hard `-1.0` penalty in verifier
    const dupBlock = `${consecText.replace(', {"op": "read", "path": "src/a.js"}', '')}\n${consecText.replace(', {"op": "read", "path": "src/a.js"}', '')}`;
    const exDupBlock = extractBfOps(dupBlock);
    expect(exDupBlock.recovered).toContain('deduped 1 duplicate bf_ops block(s)');
    const scDupBlock = scoreCompletion(dupBlock, { requireOps: true });
    expect(scDupBlock.validProtocol).toBe(false);
    expect(scDupBlock.reward).toBe(-1);

    // 1D. Cross-turn redundant full-file re-read when file is already live in `priorMessages`
    const priorMessages = [
      { role: 'user', content: 'Check totp.js' },
      { role: 'assistant', content: '```bf_ops\n{"ops":[{"op":"read","path":"src/totp.js"}]}\n```' },
      {
        role: 'user',
        content: '```bf_results\n[0] read: src/totp.js lines 1-12 of 12\nexport const period = 30;\n```',
      },
    ];
    const priorInfo = extractPriorReadContext(priorMessages);
    expect(priorInfo.liveFullReads.has('src/totp.js')).toBe(true);

    const redundantTurn = '```bf_ops\n{"ops":[{"op":"read","path":"src/totp.js"}]}\n```';
    const scRedundant = scoreCompletion(redundantTurn, {
      files: { 'src/totp.js': 'export const period = 30;\n' },
      priorMessages,
      requireOps: true,
    });
    expect(scRedundant.reward).toBeLessThan(1.0);
    expect(scRedundant.reasons.join('; ')).toContain('redundant re-read of "src/totp.js" already in context');

    // Once `src/totp.js` is mutated by `replace`, re-reading it is valid again!
    const afterMutateMsgs = [
      ...priorMessages,
      {
        role: 'assistant',
        content:
          '```bf_ops\n{"ops":[{"op":"replace","path":"src/totp.js","old":"period = 30","new":"period = 60"}]}\n```',
      },
      { role: 'user', content: '```bf_results\n[0] replace: src/totp.js replaced (1x)\n```' },
    ];
    const scAfterMutate = scoreCompletion(redundantTurn, {
      files: { 'src/totp.js': 'export const period = 60;\n' },
      priorMessages: afterMutateMsgs,
      requireOps: true,
    });
    expect(scAfterMutate.reward).toBe(1.1);
  });

  it('enforces Code-Mode unsliced read ceilings, byte budgets, tx return caps, and post-compaction slice discipline', () => {
    const bigFiles = Object.fromEntries(
      Array.from({ length: 8 }, (_, i) => [
        `pkg/m${i + 1}.py`,
        `def fn_${i + 1}():\n${'    x = 1234567890\n'.repeat(550)}`,
      ]),
    );

    // 7 unsliced reads under `codeMode: true` (> 5 ceiling AND > 48 KB) -> rejected!
    const floodTurn = [
      '```da_ops',
      JSON.stringify({
        ops: Object.keys(bigFiles)
          .slice(0, 7)
          .map((p) => ({ op: 'read', path: p })),
      }),
      '```',
    ].join('\n');
    const scFlood = scoreCompletion(floodTurn, {
      files: bigFiles,
      codeMode: true,
      requireOps: true,
    });
    expect(scFlood.reward).toBeLessThan(1.0);
    expect(scFlood.reasons.join('; ')).toContain('context-budget exceeded: batched 7 unsliced read ops');
    expect(scFlood.reasons.join('; ')).toContain('projected read payload');

    // Targeted `[1, 40]` line-range slices across 4 files stay well under budget (`reward === 1.10`)
    const slicedTurn = [
      '```da_ops',
      JSON.stringify({
        ops: Object.keys(bigFiles)
          .slice(0, 4)
          .map((p) => ({ op: 'read', path: p, lines: [1, 40] })),
      }),
      '```',
    ].join('\n');
    const scSliced = scoreCompletion(slicedTurn, {
      files: bigFiles,
      codeMode: true,
      requireOps: true,
    });
    expect(scSliced.reward).toBe(1.1);

    // Post-compaction whole-file re-read flood (> 2 compacted files re-read unsliced) -> rejected!
    const compactedMsgs = [
      {
        role: 'user',
        content: [
          '[earlier bf_results compacted to free context (~310 KB); re-read specific line ranges if needed]',
          '  [0] read: pkg/m1.py lines 1-551 of 551',
          '  [1] read: pkg/m2.py lines 1-551 of 551',
          '  [2] read: pkg/m3.py lines 1-551 of 551',
          '  [3] read: pkg/m4.py lines 1-551 of 551',
        ].join('\n'),
      },
    ];
    const wholeReRead = [
      '```bf_ops',
      JSON.stringify({
        ops: ['pkg/m1.py', 'pkg/m2.py', 'pkg/m3.py'].map((p) => ({ op: 'read', path: p })),
      }),
      '```',
    ].join('\n');
    const scPostCompactFlood = scoreCompletion(wholeReRead, {
      files: bigFiles,
      priorMessages: compactedMsgs,
      codeMode: false,
      requireOps: true,
    });
    expect(scPostCompactFlood.reward).toBeLessThan(1.0);
    expect(scPostCompactFlood.reasons.join('; ')).toContain('post-compaction context flood');
  });

  it('filters read-flood turns during dataset harvesting and emits new anti-rep / read-flood DPO modes', () => {
    const sampleChosen = '```bf_ops\n{"ops":[{"op":"read","path":"src/totp.js","lines":[1,50]}]}\n```';
    const dupNeg = synthesizeNegativeVariant(sampleChosen, 'duplicate-ops-or-double-block');
    const floodNeg = synthesizeNegativeVariant(sampleChosen, 'unbounded-read-flood');
    expect(scoreCompletion(dupNeg, { requireOps: true }).validProtocol).toBe(false);
    expect(scoreCompletion(floodNeg, { codeMode: true, requireOps: true }).reward).toBeLessThan(1.0);
    expect(computeDpoPairWeight({ failureMode: 'duplicate-ops-or-double-block' })).toBe(0.9);
    expect(computeDpoPairWeight({ failureMode: 'unbounded-read-flood' })).toBe(0.85);

    const cmFlows = buildCodeModeFlows();
    expect(cmFlows.sftRows.some((r) => (r.tags || []).includes('implicit-tx'))).toBe(true);
    expect(cmFlows.sftRows.some((r) => (r.tags || []).includes('anti-repetition'))).toBe(true);

    // Harvest test: a session with `tx` that also has a 12-file unsliced `read` flood skips the flood turn!
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'bf-harvest-budget-'));
    try {
      const sessDir = path.join(tmp, '.baffle', 'sessions', '2026-12-14-flood');
      fs.mkdirSync(sessDir, { recursive: true });
      const floodOps = Array.from({ length: 12 }, (_, i) => ({ op: 'read', path: `pkg/f${i}.py` }));
      fs.writeFileSync(
        path.join(sessDir, 'transcript.jsonl'),
        [
          JSON.stringify({ type: 'user', text: 'Scan pkg/ patterns' }),
          JSON.stringify({
            type: 'assistant',
            text: `\`\`\`bf_ops\n${JSON.stringify({ ops: floodOps })}\n\`\`\``,
          }),
          JSON.stringify({ type: 'ops-result', status: 'ok', results: [{ index: 0, op: 'list', ok: true, result: {} }] }),
          JSON.stringify({
            type: 'assistant',
            text: [
              '```bf_ops',
              '{"ops":[{"op":"tx","description":"compact scan","code":"@1"}]}',
              '--baffle:1--',
              'return { count: glob("pkg/**/*.py").length };',
              '--baffle:end--',
              '```',
            ].join('\n'),
          }),
        ].join('\n') + '\n',
      );
      const ds = buildForgeDataset({
        homeRoot: tmp,
        includeSiblingHarnesses: true,
        includeSeeds: false,
        dedupePrefixes: false,
        returnRows: true,
      });
      // Only the compact `tx` turn passes SFT filtering; the 12-read flood turn is dropped!
      expect(ds.sftRows).toHaveLength(1);
      expect(ds.sftRows[0].messages[ds.sftRows[0].messages.length - 1].content).toMatch(/"op"\s*:\s*"tx"/);
    } finally {
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  });
});

describe('2. Implicit-tx large-tree & anti-repetition rollout + benchmark tasks', () => {
  it('scores implicit-tx large-tree rollouts and synthesizes Turn-2 recovery on static read floods', async () => {
    const allTasks = buildRolloutTasks({ count: 0 });
    const impTask = allTasks.find((t) => t.id === 'ro-implicit-tx-cross-repo-2fa-broker-bf_ops-win32');
    expect(impTask).toBeTruthy();
    expect(impTask.messages[1].content.toLowerCase()).not.toContain('tx');
    expect(Object.keys(impTask.files).length).toBeGreaterThanOrEqual(20);

    // Candidate 1: static 12-file `read` flood -> rejected with recoverableError!
    const floodCand = {
      finishReason: 'stop',
      thinking: 'Read all python files directly.',
      text: [
        '```bf_ops',
        JSON.stringify({
          ops: Object.keys(impTask.files)
            .slice(0, 12)
            .map((p) => ({ op: 'read', path: p })),
        }),
        '```',
      ].join('\n'),
    };
    const evFlood = evaluateRolloutCandidate(impTask, floodCand);
    expect(evFlood.perfect).toBe(false);
    expect(evFlood.recoverableError).toBeTruthy();

    // Candidate 2: compact read-only `tx` scan -> `perfect === true` (`1.10`)!
    const txCand = {
      finishReason: 'stop',
      thinking: 'Workspace has 22 files and Code Mode is enabled; scan in tx and return compact digest.',
      text: [
        '```bf_ops',
        '{"ops":[{"op":"tx","description":"scan 2fa and privacy_broker patterns","code":"@1"}]}',
        '--baffle:1--',
        'const twoFa = glob("baffle/**/*.js");',
        'const hits = [];',
        'for (const f of glob("privacy_broker/**/*.py")) {',
        '  const s = read(f);',
        '  if (/pwnedpasswords|readonly|--remote-debugging-pipe/.test(s)) hits.push(f);',
        '}',
        'return { twoFa, hits };',
        '--baffle:end--',
        '```',
      ].join('\n'),
    };
    const sel = selectBestRolloutForTask(impTask, [floodCand, txCand]);
    expect(sel.accepted).toBe(true);
    expect(sel.passCount).toBe(1);
    expect(sel.recoveryTask).toBeTruthy();

    // Anti-rep convergence task rejects redundant `read` ops and accepts grounded prose!
    const convTask = allTasks.find((t) => t.id === 'ro-antirep-converge-2fa-bf_ops');
    expect(convTask).toBeTruthy();
    const badReRead = evaluateRolloutCandidate(convTask, {
      finishReason: 'stop',
      thinking: 'Read totp.js again.',
      text: '```bf_ops\n{"ops":[{"op":"read","path":"baffle/src/baffle/totp.js"}]}\n```',
    });
    expect(badReRead.perfect).toBe(false);

    const goodConverge = evaluateRolloutCandidate(convTask, {
      finishReason: 'stop',
      thinking: 'Both files are already in bf_results; synthesize directly.',
      text: '`verifyTotp` enforces replay protection for `@sym:ACCT_01` by rejecting any TOTP window `step <= lastAcceptedStep`, while `commands.py` uses HIBP k-anonymity (sending only the 5-hex SHA-1 prefix).',
    });
    expect(goodConverge.perfect).toBe(true);

    // v6 RFT blind-spot closure checks:
    // 1) `:nocot` projection now covers `requireOps: false` prose-convergence (`ro-antirep-converge-*:nocot`)
    const nocotConv = allTasks.find((t) => t.id === 'ro-antirep-converge-2fa-da_ops:nocot');
    expect(nocotConv).toBeTruthy();
    expect(nocotConv.chat_template_kwargs.enable_thinking).toBe(false);

    // 2) Spot-check representative `canonicalFallback` tasks across every slice (`implicit-tx`, `multihunk`,
    //    `grounded-spec`, `regex-grep`, `tx-sandbox-recovery`, `anti-rep-convergence` in BOTH `:think` & `:nocot`)
    //    and verify `selectBestRolloutForTask(..., { allowCanonicalFallback: true })` rescues `0/K` misses!
    const fallbackTasks = allTasks.filter((t) => t.canonicalFallback);
    expect(fallbackTasks.length).toBeGreaterThanOrEqual(110);
    const seenCats = new Set();
    for (const ft of fallbackTasks) {
      const key = `${ft.category}:${ft.chat_template_kwargs?.enable_thinking === false ? 'nocot' : 'think'}`;
      if (seenCats.has(key)) continue;
      seenCats.add(key);
      const wantZero = ft.chat_template_kwargs?.enable_thinking === false;
      const evCanon = evaluateRolloutCandidate(ft, {
        finishReason: 'stop',
        thinking: wantZero ? '' : ft.canonicalFallback.thinking,
        text: ft.canonicalFallback.text,
      });
      expect(evCanon.perfect, `${ft.id}: ${JSON.stringify(evCanon.reasons)}`).toBe(true);
    }
    const rescuedSel = selectBestRolloutForTask(impTask, [floodCand], { allowCanonicalFallback: true });
    expect(rescuedSel.accepted).toBe(true);
    expect(rescuedSel.rescuedByCanonical).toBe(true);
    expect(rescuedSel.sftRow.tags).toContain('canonical-rescue');
    expect(rescuedSel.dpoPair).toBeTruthy();
    expect(rescuedSel.recoveryTask).toBeTruthy();

    // 3) Verify `BAFFLE_PROTOCOL` documents `"regex": true` on `grep`, `buildSwaSyntaxAnchor` never leaks `"tx"`
    //    when `codeMode: false`, and `codeMode: true` steers multi-folder scans & `${...}` quoting cleanly!
    const { BAFFLE_PROTOCOL, BAFFLE_CODE_MODE_PROTOCOL, buildSwaSyntaxAnchor } = await import(
      '../src/harness/prompt.js'
    );
    expect(BAFFLE_PROTOCOL).toContain('literal unless `"regex": true`');
    expect(BAFFLE_CODE_MODE_PROTOCOL).toContain('never wrap target');
    const anchorOff = buildSwaSyntaxAnchor({ codeMode: false, dialect: 'bf_ops' });
    const anchorOnDa = buildSwaSyntaxAnchor({ codeMode: true, dialect: 'da_ops' });
    expect(anchorOff).not.toContain('`tx`');
    expect(anchorOff).toContain('"regex": true');
    expect(anchorOnDa).toContain('```da_ops');
    expect(anchorOnDa).toContain('use one `tx` op for multi-folder or >3-file scans/edits');
    expect(anchorOnDa).toContain('quote `${...}` target text');
  });

  it('includes CONTEXT_DISCIPLINE_BENCHMARK_TASKS in EXTENDED_BENCHMARK_TASKS and evaluates cleanly', async () => {
    expect(CONTEXT_DISCIPLINE_BENCHMARK_TASKS).toHaveLength(2);
    expect(EXTENDED_BENCHMARK_TASKS.length).toBeGreaterThanOrEqual(15);

    const mockAdapter = {
      name: 'modal-e2ee(1xb300)',
      model: 'ricursiveAI/Ripple-65B-Preview',
      async *send({ messages }) {
        const prompt = messages[messages.length - 1].content[0].text;
        if (prompt.includes('broker/**')) {
          yield {
            t: 'text',
            delta: [
              '```bf_ops',
              '{"ops":[{"op":"tx","description":"scan baffle and broker","code":"@1"}]}',
              '--baffle:1--',
              'const totp = glob("baffle/**/*totp*.js");',
              'const matched = glob("broker/**/*.py").filter((f) => /pwnedpasswords|readonly/.test(read(f)));',
              'return { totp, matched };',
              '--baffle:end--',
              '```',
            ].join('\n'),
          };
        } else {
          yield {
            t: 'text',
            delta:
              '`src/totp.js` prevents TOTP replay for `@sym:ACCT_01` by tracking `lastAcceptedStep` and rejecting `step <= lastAcceptedStep`.',
          };
        }
        yield { t: 'stop', reason: 'end_turn' };
      },
    };

    const rep = await runForgeEval({
      adapter: mockAdapter,
      arm: 'A1',
      tasks: CONTEXT_DISCIPLINE_BENCHMARK_TASKS,
      evalBothCot: true,
    });
    expect(rep.taskCount).toBe(4);
    expect(rep.protocolPassAt1).toBe(100);
  });
});

describe('3. DFlash2 (k=16) fine-tune staging & 1,048,576-token (1M) context path-clear', () => {
  it('computes 1xB300 1M + DFlash2 HBM3e budget and wires pathclear --1m + forge dflash CLI specs', () => {
    const ready = computeOneMillionContextReadiness({
      model: 'ripple-65b-preview',
      gpu: '1xb300',
      ctxLen: 1048576,
      lora: 'ripple65b_instruct_tx_64k_v4',
    });
    expect(ready.ok).toBe(true);
    expect(ready.defaultCtxForGpu).toBe(1048576);
    expect(ready.vramBudget.gpuVramGiB).toBe(267.7);
    expect(ready.vramBudget.total1SeqGiB).toBeLessThan(210);
    expect(ready.vramBudget.freeHeadroomGiB).toBeGreaterThan(60);
    expect(formatOneMillionReadinessReport(ready)).toContain('1,048,576');

    // `collectPathclearTargets` now automatically probes speculative drafter repos alongside target profiles!
    const targets = collectPathclearTargets({ teachers: 'ripple-65b-preview', includeProfiles: false });
    const modelIds = targets.models.map((m) => m.repo);
    expect(modelIds).toContain('ricursiveAI/Ripple-65B-Preview');
    expect(modelIds).toContain('ricursiveAI/Ripple-65B-Preview-DFlash2');

    const pcArgs = parsePathclearArgs(['--1m', '--lora', 'ripple65b_instruct_tx_64k_v4']);
    expect(pcArgs.check1M).toBe(true);
    expect(pcArgs.ctxLen).toBe(1048576);
    expect(pcArgs.gpu).toBe('1xb300');

    const dfTrainCfg = parseForgeDflashArgs([
      'train',
      '--lora',
      'ripple65b_instruct_tx_64k_v4',
      '--steps',
      '180',
      '--lr',
      '2e-5',
      '--ctx',
      '1m',
    ]);
    expect(dfTrainCfg.mode).toBe('train');
    expect(dfTrainCfg.steps).toBe(180);
    expect(dfTrainCfg.ctxLen).toBe(1048576);
    expect(dfTrainCfg.outName).toBe('ripple65b_instruct_tx_64k_v4');
    expect(formatForgeDflashDryRun(dfTrainCfg)).toContain('/cache/dflash/ripple65b_instruct_tx_64k_v4');

    const ctl = new ForgeDflashController({
      ...dfTrainCfg,
      modalRunnerOverride: { cmd: 'python', prefixArgs: ['-m', 'modal', 'run', 'ephemeral_vllm.py'] },
    });
    const spec = ctl.buildModalSpawnSpec();
    expect(spec.args.some((a) => a.endsWith('forge_dflash.py'))).toBe(true);
    expect(spec.args).toContain('--mode');
    expect(spec.args).toContain('train');
    expect(spec.args).toContain('1048576');

    // Muse-Glimmer-1.5-30B + Muse-Glimmer-1.5-30B-assistant (DFlash2 k=15) auto-resolves on 1xB200 (262k) and 1xB300 (1M)
    const museCfg = parseForgeDflashArgs(['train', '-m', 'muse-glimmer-1.5-30b', '--lora', 'muse_glimmer_30b_bf_ops_v1']);
    expect(museCfg.model).toBe('meta-models/Muse-Glimmer-1.5-30B');
    expect(museCfg.draftRepo).toBe('meta-models/Muse-Glimmer-1.5-30B-assistant');
    expect(museCfg.gpu).toBe('1xb200');
    expect(museCfg.ctxLen).toBe(262144);
    expect(museCfg.outName).toBe('muse_glimmer_30b_bf_ops_v1');

    const museReadyB200 = computeOneMillionContextReadiness({
      model: 'muse-glimmer-1.5-30b',
      gpu: '1xb200',
      ctxLen: 262144,
      lora: 'muse_glimmer_30b_bf_ops_v1',
    });
    expect(museReadyB200.ok).toBe(true);
    expect(museReadyB200.vramBudget.freeHeadroomGiB).toBeGreaterThan(100);
  });

  it('validates Python DFlash2 1M max_position_embeddings NVMe patching, /cache/dflash resolution, and forge_dflash AST', () => {
    const fdSrc = fs.readFileSync(path.join(REPO_ROOT, 'baffle_modal', 'forge_dflash.py'), 'utf8');
    expect(fdSrc).not.toContain('device_map=');
    const pyBin = resolveTestPython();
    const pyCheck = spawnSync(
      pyBin,
      [
        '-c',
        [
          'import ast, json, pathlib, sys, tempfile',
          'sys.path.insert(0, ".")',
          'ast.parse(pathlib.Path("baffle_modal/forge_dflash.py").read_text(encoding="utf-8"))',
          'from baffle_modal.model_specs import get_model_family_spec',
          'from baffle_modal.vllm_runtime import (',
          '    align_draft_config_max_position_embeddings,',
          '    prepare_vllm_env,',
          '    compute_effective_ctx_and_offload,',
          ')',
          'import baffle_modal.forge_dflash as _fd',
          'from baffle_modal.forge_dflash import compute_b300_1m_vram_budget',
          '# Guard against cross-App unhydrated Modal Function imports:',
          'reg_fns = set(_fd.app.registered_functions.keys())',
          'for req_fn in ("ensure_dflash_repo_cached", "inspect_dflash_and_1m_cpu", "probe_dflash_1m_vllm_gpu", "train_dflash2_drafter_gpu"):',
          '    assert req_fn in reg_fns, f"{req_fn} missing from forge_dflash.app.registered_functions ({reg_fns})"',
          'for k, obj in vars(_fd).items():',
          '    if type(obj).__name__ == "Function":',
          '        assert k in reg_fns, f"Cross-App unhydrated Modal Function imported into forge_dflash: {k}"',
          'sp = get_model_family_spec("ripple-65b-preview")',
          'assert sp.default_ctx_140g == 1048576, sp.default_ctx_140g',
          'assert sp.allow_long_max_model_len is True',
          'env = prepare_vllm_env(sp, None, base_env={}, sm_tag="sm103")',
          'assert env.get("VLLM_ALLOW_LONG_MAX_MODEL_LEN") == "1"',
          'eff_ctx, _ = compute_effective_ctx_and_offload("ricursiveAI/Ripple-65B-Preview", sp, 267, requested_ctx=0)',
          'assert eff_ctx == 1048576, eff_ctx',
          'b = compute_b300_1m_vram_budget(ctx_len=1048576)',
          'assert b["fitsSingleB300"] is True and b["freeHeadroomGiB"] > 60.0, b',
          'with tempfile.TemporaryDirectory() as td:',
          '    dp = pathlib.Path(td)',
          '    (dp / "config.json").write_text(json.dumps({',
          '        "architectures": ["DFlash2DraftModel"],',
          '        "max_position_embeddings": 131072,',
          '        "no_rope_layers": [4],',
          '        "sliding_window": 4096,',
          '        "use_sliding_window": True,',
          '    }), encoding="utf-8")',
          '    import os',
          '    os.environ["BAFFLE_PATCH_DRAFT_CTX_INPLACE"] = "1"',
          '    res = align_draft_config_max_position_embeddings(dp, 1048576)',
          '    assert res["patched"] is True and res["maxPositionEmbeddings"] == 1048576, res',
          '    patched_cfg = json.loads((dp / "config.json").read_text(encoding="utf-8"))',
          '    assert patched_cfg["max_position_embeddings"] == 1048576',
          'import struct',
          'from baffle_modal.vllm_runtime import repair_merged_vocab_tail_from_base, _read_safetensors_header',
          'def _write_sf(path, tensors):',
          '    hdr = {}; blobs = []; off = 0',
          '    for k, (dt, shp, raw) in tensors.items():',
          '        hdr[k] = {"dtype": dt, "shape": shp, "data_offsets": [off, off + len(raw)]}',
          '        blobs.append(raw); off += len(raw)',
          '    hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")',
          '    path.write_bytes(struct.pack("<Q", len(hb)) + hb + b"".join(blobs))',
          'def _read_sf_tensor(path, key):',
          '    h, ds = _read_safetensors_header(path)',
          '    s, e = h[key]["data_offsets"]',
          '    return h[key]["shape"], path.read_bytes()[ds + s : ds + e]',
          'with tempfile.TemporaryDirectory() as td2:',
          '    bp = pathlib.Path(td2) / "base"',
          '    mp = pathlib.Path(td2) / "merged"',
          '    bp.mkdir(); mp.mkdir()',
          '    (bp / "config.json").write_text(json.dumps({"vocab_size": 136}), encoding="utf-8")',
          '    (mp / "config.json").write_text(json.dumps({"vocab_size": 128}), encoding="utf-8")',
          '    b_emb_raw = bytes((i % 251) for i in range(136 * 4 * 2))',
          '    b_lm_raw = bytes(((i + 17) % 251) for i in range(136 * 4 * 2))',
          '    other_raw = b"\\x01\\x02" * 4',
          '    _write_sf(bp / "model-00001-of-00002.safetensors", {"model.embed_tokens.weight": ("BF16", [136, 4], b_emb_raw), "other": ("BF16", [2, 2], other_raw)})',
          '    _write_sf(bp / "model-00002-of-00002.safetensors", {"lm_head.weight": ("BF16", [136, 4], b_lm_raw)})',
          '    idx_json = json.dumps({"metadata": {"total_size": len(b_emb_raw) + len(b_lm_raw) + len(other_raw)}, "weight_map": {"model.embed_tokens.weight": "model-00001-of-00002.safetensors", "other": "model-00001-of-00002.safetensors", "lm_head.weight": "model-00002-of-00002.safetensors"}})',
          '    (bp / "model.safetensors.index.json").write_text(idx_json, encoding="utf-8")',
          '    _write_sf(mp / "model-00001-of-00002.safetensors", {"model.embed_tokens.weight": ("BF16", [128, 4], b_emb_raw[:128 * 8]), "other": ("BF16", [2, 2], other_raw)})',
          '    _write_sf(mp / "model-00002-of-00002.safetensors", {"lm_head.weight": ("BF16", [128, 4], b_lm_raw[:128 * 8])})',
          '    (mp / "model.safetensors.index.json").write_text(idx_json, encoding="utf-8")',
          '    rep_v = repair_merged_vocab_tail_from_base(mp, bp, hf_vol=None)',
          '    assert rep_v["repaired"] is True and rep_v["newVocabSize"] == 136, rep_v',
          '    assert json.loads((mp / "config.json").read_text(encoding="utf-8"))["vocab_size"] == 136',
          '    assert _read_sf_tensor(mp / "model-00001-of-00002.safetensors", "model.embed_tokens.weight") == ([136, 4], b_emb_raw)',
          '    assert _read_sf_tensor(mp / "model-00001-of-00002.safetensors", "other") == ([2, 2], other_raw)',
          '    assert _read_sf_tensor(mp / "model-00002-of-00002.safetensors", "lm_head.weight") == ([136, 4], b_lm_raw)',
          'print("DFLASH_1M_PY_OK")',
        ].join('\n'),
      ],
      { cwd: REPO_ROOT, encoding: 'utf8', windowsHide: true },
    );
    expect(pyCheck.status, pyCheck.stderr || pyCheck.stdout).toBe(0);
    expect(pyCheck.stdout).toContain('DFLASH_1M_PY_OK');
  });
});