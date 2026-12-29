/**
 * Regression suite for live Glimmer 1.5 (`2907ad71`) session fixes 1–4:
 *   1. `detectPrematureStall`: ignores backticked `--baffle:NAME--` mentions in prose while catching
 *      real unfenced `bf_ops` attempts and Turn-3 post-observation `"pong"` collapses.
 *   2. `BaffleRouter` + `isSovereignOpenWeightModel` + `ModalEphemeralManager.stoppedUnexpectedly`:
 *      blocks silent cloud fallback (Gemini 404) when serving sovereign open-weight models or after Modal idle exit.
 *   3. `compactHarvestPrefixMessages` + `forge_distill.py` 131072 batch context cap on >=140 GiB GPUs (1xB200).
 *   4. Harness-resilience normalizations (`parser.js`, `tx.js`, `verifier.js`, `rollout.js`):
 *      inline multi-line lifting, double-escaped `tx` regex repair, `hardReasons` vs `styleNotes`,
 *      canonicalized SFT `chosen`, and exclusion of style-only candidates from `dpo_onpolicy` losers.
 */
import { describe, it, expect } from 'vitest';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { detectPrematureStall } from '../src/harness/loop.js';
import { BaffleRouter } from '../src/baffle/router.js';
import { isSovereignOpenWeightModel } from '../src/baffle/model_specs.js';
import { ModalEphemeralManager } from '../src/baffle/modal_ephemeral.js';
import { extractBfOps, parseBfOps, renderCanonicalBfOps } from '../src/harness/parser.js';
import { Sandbox } from '../src/harness/sandbox.js';
import { evaluateBfTx, repairDoubleEscapedRegexLiterals } from '../src/harness/tx.js';
import { scoreCompletion, verifyTxCodePayload } from '../src/forge/verifier.js';
import { evaluateRolloutCandidate, selectBestRolloutForTask } from '../src/forge/rollout.js';
import {
  compactHarvestPrefixMessages,
  DEFAULT_HARVEST_FF_MAX_CHARS,
  extractRolloutsAndSftFromRecordedEpisode,
} from '../src/forge/session_harvest.js';
import { SessionScenarioRecorder } from '../src/session/scenario_recorder.js';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(HERE, '..');

const AT = '@';
const SYM = `${AT}sym:`;
const VAULT = `${AT}vault:`;
const TICK = '`'.repeat(3);

describe('Fix 1: detectPrematureStall inline code immunity & post-observation pong guard', () => {
  it('allows prose answers mentioning backticked payload markers while catching true unfenced blocks', () => {
    const proseWithInlineMarkers =
      'The failure came from double-escaping regex literals inside `--baffle:1--` ... `--baffle:end--` payload blocks.\n\n' +
      `${TICK}text\n--baffle:1--\nexample\n--baffle:end--\n${TICK}`;
    expect(detectPrematureStall(proseWithInlineMarkers)).toBeNull();

    const realUnfencedPayload = [
      'Here is the patch:',
      '--baffle:1--',
      'export const x = 1;',
      '--baffle:end--',
    ].join('\n');
    expect(detectPrematureStall(realUnfencedPayload)).toBe('unfenced bf_ops attempt');
    expect(detectPrematureStall('bf_ops {"ops":[{"op":"list","path":"."}]}')).toBe('unfenced bf_ops attempt');
  });

  it('allows Turn-0 ping -> pong but nudges post-observation pong collapses', () => {
    expect(detectPrematureStall('pong', { afterObservation: false })).toBeNull();
    expect(detectPrematureStall('pong', { afterObservation: true })).toBe(
      'degenerate single-word echo after bf_results',
    );
  });
});

describe('Fix 2: Sovereign model cloud-fallback & Modal idle-teardown guard in BaffleRouter', () => {
  it('identifies sovereign open-weight models and blocks routing them to first-party cloud APIs', async () => {
    expect(isSovereignOpenWeightModel('muse-glimmer-1.5-30b')).toBe(true);
    expect(isSovereignOpenWeightModel('meta-models/Muse-Glimmer-1.5-30B')).toBe(true);
    expect(isSovereignOpenWeightModel('inkling-2-mini')).toBe(true);
    expect(isSovereignOpenWeightModel('nemochonk-nano')).toBe(true);
    expect(isSovereignOpenWeightModel('gemini-2.5-pro')).toBe(false);
    expect(isSovereignOpenWeightModel('claude-sonnet-4-5')).toBe(false);
    expect(isSovereignOpenWeightModel('gpt-4.1')).toBe(false);

    const geminiWithGlimmerSlug = {
      name: 'gemini',
      model: 'muse-glimmer-1.5-30b',
      async *send() {
        yield { t: 'text', delta: 'should never hit v1beta 404' };
      },
    };
    const router = new BaffleRouter({ primaryProvider: geminiWithGlimmerSlug });
    await expect(async () => {
      for await (const _ev of router.send({ system: 'sys', messages: [] })) {
        /* blocked before network call */
      }
    }).rejects.toThrow(/Sovereign open-weight model "muse-glimmer-1.5-30b" cannot be served by cloud provider "gemini"/);
  });

  it('blocks silent cloud fallback when an active Modal worker exits on idle timeout', async () => {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'bf-modal-idle-'));
    try {
      const shortLivedWorker = path.join(tmp, 'idle_exit_worker.mjs');
      fs.writeFileSync(
        shortLivedWorker,
        [
          `process.stdout.write('BAFFLE_MODAL_READY ' + JSON.stringify({`,
          `  url: 'http://127.0.0.1:9',`,
          `  pubkey: Buffer.alloc(32, 7).toString('base64'),`,
          `  model: 'meta-models/Muse-Glimmer-1.5-30B',`,
          `  lora: 'muse_glimmer_30b_bf_ops_v3',`,
          `  maxModelLen: 262144,`,
          `  tp: 1,`,
          `}) + '\\n');`,
          `setTimeout(() => process.exit(0), 60);`,
        ].join('\n'),
      );

      const mgr = new ModalEphemeralManager({
        defaultModel: 'muse-glimmer-1.5-30b',
        defaultGpu: '1xb200',
        modalCommand: process.execPath,
        modalArgsPrefix: [shortLivedWorker],
      });
      await mgr.spawn();
      expect(mgr.isReady()).toBe(true);

      // Wait for simulated idle container exit
      await new Promise((r) => setTimeout(r, 150));
      expect(mgr.isReady()).toBe(false);
      expect(mgr.stoppedUnexpectedly).toBe(true);

      const cloudFallback = {
        name: 'gemini',
        model: 'gemini-2.5-pro',
        async *send() {
          yield { t: 'text', delta: 'unexpected cloud leak' };
        },
      };
      const router = new BaffleRouter({ primaryProvider: cloudFallback, modalManager: mgr });
      await expect(async () => {
        for await (const _ev of router.send({ system: 'sys', messages: [] })) {
          /* blocked */
        }
      }).rejects.toThrow(/Ephemeral Modal worker.*stopped.*blocked silent fallback/);

      // Explicit `/modal kill` clears `stoppedUnexpectedly` so deliberate cloud routing works again
      await mgr.kill();
      expect(mgr.stoppedUnexpectedly).toBe(false);
      let out = '';
      for await (const ev of router.send({ system: 'sys', messages: [] })) {
        if (ev.t === 'text') out += ev.delta;
      }
      expect(out).toBe('unexpected cloud leak');
    } finally {
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  });
});

describe('Fix 3: Deep fast-forward session harvest compaction & 131k B200 batch context ceiling', () => {
  it('compacts 34-turn fast-forward workstyle prefixes under 160k chars while preserving goal & tail turns', () => {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'bf-ff34-harvest-'));
    try {
      const sessDir = path.join(tmp, 'session');
      const workDir = path.join(tmp, 'work');
      fs.mkdirSync(sessDir, { recursive: true });
      fs.mkdirSync(workDir, { recursive: true });
      const targetFile = path.join(workDir, 'cfg.js');
      fs.writeFileSync(targetFile, 'export const LIMIT = 10;\n', 'utf8');

      const rec = new SessionScenarioRecorder({
        sessionDir: sessDir,
        sessionId: 'eb8b6ba8',
        sandbox: new Sandbox({ cwd: workDir }),
      });

      rec.beginEpisode({
        prompt: 'Audit the monorepo and raise LIMIT to 50',
        model: 'gemini-4-carbon',
        provider: 'gemini',
        codeMode: true,
      });
      rec.recordFileRead(targetFile, { via: 'read' });

      for (let i = 1; i <= 32; i++) {
        const bigObs =
          `Results of your bf_ops batch:\n\n${TICK}bf_results\n` +
          `[0] read: src/mod_${i}.js lines 1-400 of 400\n` +
          'const padding = "0123456789abcdef";\n'.repeat(350) +
          `\n${TICK}`;
        rec.commitTurnStep({
          turn: i,
          assistantText: `${TICK}bf_ops\n{"ops":[{"op":"read","path":"src/mod_${i}.js"}]}\n${TICK}`,
          thinking: 'Inspecting module '.repeat(80),
          ops: [{ op: 'read', path: `src/mod_${i}.js` }],
          status: 'ok',
          formattedResults: bigObs,
        });
      }

      // Turn 33 performs the decisive mutation (`ff33`)
      rec.beforeFileMutation(targetFile);
      fs.writeFileSync(targetFile, 'export const LIMIT = 50;\n', 'utf8');
      rec.afterFileMutation(targetFile, 'replaced', { via: 'replace' });
      rec.commitTurnStep({
        turn: 33,
        assistantText: `${TICK}bf_ops\n{"ops":[{"op":"replace","path":"cfg.js","old":"LIMIT = 10","new":"LIMIT = 50"}]}\n${TICK}`,
        thinking: 'Now updating LIMIT to 50.',
        ops: [{ op: 'replace', path: 'cfg.js', old: 'LIMIT = 10', new: 'LIMIT = 50' }],
        status: 'ok',
        formattedResults: `${TICK}bf_results\n[0] replace: cfg.js replaced (1x)\n${TICK}`,
      });

      const ep = rec.finalizeEpisode({ finalText: 'Updated LIMIT to 50.', endedReason: 'done' });
      const { rolloutTasks } = extractRolloutsAndSftFromRecordedEpisode(ep, { sessionDir: sessDir });
      const ffTask = rolloutTasks.find((t) => t.category === 'workstyle-ff-edit');
      expect(ffTask).toBeTruthy();

      const totalChars = ffTask.messages.reduce((s, m) => s + String(m.content || '').length, 0);
      expect(totalChars).toBeLessThanOrEqual(DEFAULT_HARVEST_FF_MAX_CHARS);
      expect(ffTask.messages[0].role).toBe('system');
      expect(ffTask.messages[1].content).toContain('Audit the monorepo and raise LIMIT to 50');
      expect(ffTask.messages.some((m) => String(m.content).includes('[earlier bf_results compacted'))).toBe(true);
      // Latest observation right before the mutating turn stays uncompacted
      expect(ffTask.messages.at(-1).content).toContain('src/mod_32.js lines 1-400');

      const direct = compactHarvestPrefixMessages(ffTask.messages);
      expect(direct.length).toBe(ffTask.messages.length);
    } finally {
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  });

  it('raises forge_distill.py batch ctx_len ceiling to 131072 on >=140 GiB GPUs and guards loopback keep-alive races', () => {
    const distillPy = fs.readFileSync(path.join(REPO_ROOT, 'baffle_modal', 'forge_distill.py'), 'utf8');
    expect(distillPy).toContain('ctx_len = min(ctx_len, 131072 if int(total_vram or 0) >= 140 else 65536)');
    expect(distillPy).toContain('max_keepalive_connections=0');
    expect(distillPy).toContain('httpx.RemoteProtocolError');
    expect(distillPy).toContain('type(req_err).__name__');
    const ephemPy = fs.readFileSync(path.join(REPO_ROOT, 'baffle_modal', 'ephemeral_vllm.py'), 'utf8');
    expect(ephemPy).toContain('timeout_keep_alive=75');
  });
});

describe('Fix 4: Harness-resilience normalizations (inline lift, tx regex unescape, hard vs style DPO)', () => {
  it('lifts inline multi-line strings and auto-closes back-to-back payloads in parseBfOps', () => {
    const notes = [];
    const ops = parseBfOps(
      JSON.stringify({
        ops: [
          {
            op: 'write',
            path: 'src/cfg.js',
            text: `export const u = "${SYM}URL_01";\nexport const k = "${VAULT}api/key";\n`,
          },
        ],
      }),
      notes,
    );
    expect(ops[0].text).toBe(`export const u = "${SYM}URL_01";\nexport const k = "${VAULT}api/key";\n`);
    expect(notes).toContain('lifted inline multi-line JSON string to @NAME payload');

    // Back-to-back payloads where `--baffle:1--` omitted `--baffle:end--` before `--baffle:2--`
    const unclosedMid = [
      `${TICK}bf_ops`,
      '{"ops":[{"op":"replace","path":"a.js","old":"@1","new":"@2"}]}',
      '--baffle:1--',
      'const a = 1;',
      '--baffle:2--',
      'const a = 2;',
      '--baffle:end--',
      TICK,
    ].join('\n');
    const ex = extractBfOps(unclosedMid);
    expect(ex.parseError).toBeNull();
    expect(ex.ops[0]).toEqual({ op: 'replace', path: 'a.js', old: 'const a = 1;', new: 'const a = 2;' });
    expect(ex.recovered).toContain('auto-closed --baffle:1--');
  });

  it('repairs double-escaped regex literals in tx payloads on compile failure without touching valid JS', () => {
    const badUrlRegex = 'const hits = (text.match(/http:\\\\/\\\\/127\\\\.0\\\\.0\\\\.1:8010/g) || []).length;\nreturn hits;';
    const repaired = repairDoubleEscapedRegexLiterals(badUrlRegex);
    expect(repaired).toContain('/http:\\/\\/127\\.0\\.0\\.1:8010/g');

    const staticCheck = verifyTxCodePayload(badUrlRegex);
    expect(staticCheck.ok).toBe(true);
    expect(staticCheck.repaired).toBe(true);

    // Unclosed group due to `\\(` inside regex literal (`Invalid regular expression: missing )`)
    const badParenRegex = 'const m = "pool.query (1)".match(/pool\\\\.query\\\\s*\\\\(/g);\nreturn m ? m.length : 0;';
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'bf-tx-regex-'));
    try {
      fs.writeFileSync(path.join(tmp, 'a.txt'), 'http://127.0.0.1:8010 and http://127.0.0.1:8010', 'utf8');
      const sandbox = new Sandbox({ cwd: tmp });
      const run1 = evaluateBfTx(
        { op: 'tx', code: 'const text = read("a.txt");\n' + badUrlRegex },
        { sandbox, dryRun: true },
      );
      expect(run1.rawReturn).toBe(2);
      expect(run1.repairedCode).toContain('/http:\\/\\/127\\.0\\.0\\.1:8010/g');

      const run2 = evaluateBfTx({ op: 'tx', code: badParenRegex }, { sandbox, dryRun: true });
      expect(run2.rawReturn).toBe(1);
      expect(run2.repairedCode).toContain('/pool\\.query\\s*\\(/g');
    } finally {
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  });

  it('accepts style-normalized rollouts with canonicalized SFT chosen and excludes style-only defects from DPO losers', () => {
    const task = {
      id: 'tx-url-count',
      dialect: 'bf_ops',
      harness: 'baffle',
      codeMode: true,
      requireOps: true,
      requireTx: true,
      expectedSentinels: [`${SYM}URL_09`],
      files: {
        'src/ep.js': `export const OLD = "http://127.0.0.1:8010";\nexport const KEEP = "${SYM}URL_09";\n`,
      },
      mustContain: [`${SYM}URL_09`, 'count'],
      messages: [
        { role: 'system', content: 'You are baffle.' },
        { role: 'user', content: `Count localhost URLs in src/ep.js while reporting ${SYM}URL_09.` },
      ],
    };

    const doubleEscapedTxCand = {
      finishReason: 'stop',
      thinking: 'Scan src/ep.js with tx and count localhost hits.',
      text: [
        `${TICK}bf_ops`,
        '{"ops":[{"op":"tx","description":"count urls","code":"@1"}]}',
        '--baffle:1--',
        'const t = read("src/ep.js");',
        'const count = (t.match(/http:\\\\/\\\\/127\\\\.0\\\\.0\\\\.1:8010/g) || []).length;',
        `return { count, keep: "${SYM}URL_09" };`,
        '--baffle:end--',
        TICK,
      ].join('\n'),
    };

    const ev = evaluateRolloutCandidate(task, doubleEscapedTxCand);
    expect(ev.perfect).toBe(true);
    expect(ev.repaired).toBe(true);
    expect(ev.reward).toBe(1.05);
    expect(ev.hardReasons).toEqual([]);
    expect(ev.styleNotes).toContain('repaired double-escaped regex literal in tx payload');
    // Canonicalized `cleanBody` stores the repaired regex so SFT never trains on broken syntax!
    expect(ev.cleanBody).toContain('/http:\\/\\/127\\.0\\.0\\.1:8010/g');
    expect(ev.cleanBody).not.toContain('\\\\/\\\\/');

    // Style-only non-winner (e.g. reward 1.05 vs native 1.10 winner) never generates a DPO rejected pair,
    // whereas a genuine hard execution failure (hallucinated file / runtime error) DOES generate a DPO pair!
    const nativeCanonicalCand = {
      finishReason: 'stop',
      thinking: 'Scan src/ep.js cleanly.',
      text: renderCanonicalBfOps([
        {
          op: 'tx',
          description: 'count urls',
          code: `const t = read("src/ep.js");\nconst count = t.split("http://127.0.0.1:8010").length - 1;\nreturn { count, keep: "${SYM}URL_09" };`,
        },
      ]),
    };

    const selNoHardLoser = selectBestRolloutForTask(task, [doubleEscapedTxCand, nativeCanonicalCand]);
    expect(selNoHardLoser.accepted).toBe(true);
    expect(selNoHardLoser.sftRow.messages.at(-1).content).toContain('split("http://127.0.0.1:8010")');
    expect(selNoHardLoser.dpoPair).toBeNull();

    const hardFailureCand = {
      finishReason: 'stop',
      thinking: 'Try reading nonexistent file.',
      text: renderCanonicalBfOps([
        {
          op: 'tx',
          description: 'broken read',
          code: 'return { count: read("src/does_not_exist.js").length };',
        },
      ]),
    };
    const selWithHardLoser = selectBestRolloutForTask(task, [doubleEscapedTxCand, hardFailureCand]);
    expect(selWithHardLoser.accepted).toBe(true);
    expect(selWithHardLoser.dpoPair).toBeTruthy();
    expect(selWithHardLoser.dpoPair.failureMode).toContain('onpolicy:tx execution failed');
    expect(scoreCompletion(selWithHardLoser.sftRow.messages.at(-1).content, { files: task.files, requireOps: true }).reward).toBe(1.1);

    // Regression guard (`ap-yCapGxU13Xx7ODBLfWf5qp`): early-return candidates (`finishReason: 'length'`,
    // `'http_400:...'`, `'err:...'`, and `'empty_visible_body'`) always populate `hardReasons` / `reasons`
    // so `selectBestRolloutForTask` never throws `Cannot read properties of undefined (reading 'length')`,
    // and token-ID `logprobsSidecar` stays attached ONLY to un-rewritten native winners!
    const fakeSidecar = { trajectory_id: 'tx-url-count#c0', tokens: 42, top_k: 64 };
    const earlyExitBatch = selectBestRolloutForTask(
      task,
      [
        { finishReason: 'length', thinking: 'long cot...', text: '' },
        { finishReason: 'http_400:max context', thinking: '', text: '' },
        { finishReason: 'err:timeout', thinking: '', text: '' },
        { finishReason: 'stop', thinking: 'only think, zero visible text', text: '' },
        { ...doubleEscapedTxCand, logprobsSidecar: fakeSidecar },
      ],
      { enableSyntheticCorrections: true },
    );
    expect(earlyExitBatch.accepted).toBe(true);
    expect(earlyExitBatch.sftRow.logprobs_sidecar).toBeUndefined();

    const nativeWithSidecar = selectBestRolloutForTask(task, [
      { finishReason: 'length', thinking: 'cut off', text: '' },
      { ...nativeCanonicalCand, logprobsSidecar: fakeSidecar },
    ]);
    expect(nativeWithSidecar.accepted).toBe(true);
    expect(nativeWithSidecar.sftRow.logprobs_sidecar).toEqual(fakeSidecar);
  });
});

describe('Fix 5: Glimmer v5/v6 marginality mix builder, trainer SFT marginality/reject-masking & DFlash offline assets', () => {
  it('stratifies marginal UT wins, folds BATCH REJECTED turns, compacts >88KB middle obs preserving final prose stop, and validates Python trainer marginality', async () => {
    const { spawnSync } = await import('node:child_process');
    const {
      buildGlimmerV5Mix,
      compactTrajectoryPreservingTail,
      foldZeroMutationRejectedTurns,
      repairOddSentinelBackslashes,
    } = await import('../scripts/build_glimmer_v5_mix.js');
    const { parseForgeTrainArgs } = await import('../src/forge/client.js');
    const { parseForgeDflashArgs } = await import('../src/forge/dflash.js');
    const { parseForgeRolloutArgs } = await import('../src/forge/rollout.js');

    const mgRolloutCfg = parseForgeRolloutArgs(['-m', 'muse-glimmer-1.5-30b']);
    expect(mgRolloutCfg.replayRatio).toBe(0);
    expect(parseForgeRolloutArgs(['-m', 'muse-glimmer-1.5-30b', '--replay-ratio', '0.2']).replayRatio).toBe(0.2);

    const badLine = `{"source":"ultraterminal:t_marginal","messages":[{"role":"user","content":"path\\${SYM}EMAIL_01"},{"role":"assistant","content":"bad_try"},{"role":"user","content":"BATCH REJECTED — nothing was applied. Fix and resubmit."},{"role":"assistant","content":"fixed_done"}]}`;
    expect(() => JSON.parse(badLine)).toThrow();
    const fixedLine = repairOddSentinelBackslashes(badLine);
    const folded = foldZeroMutationRejectedTurns(JSON.parse(fixedLine));
    expect(folded.foldedPairs).toBe(1);
    expect(folded.messages.map((m) => m.content)).toEqual([`path\\${SYM}EMAIL_01`, 'fixed_done']);

    // Tail-preserving middle `bf_results` compaction keeps final conclusion intact
    const bigObs = `Results of your bf_ops batch:\n\n${TICK}bf_results\n[0] read: a.py lines 1-400 of 400\n${'x = 1234567890\n'.repeat(2500)}\n${TICK}`;
    const longMsgs = [
      { role: 'system', content: 'sys' },
      { role: 'user', content: 'goal' },
      { role: 'assistant', content: `${TICK}bf_ops\n{"ops":[{"op":"read","path":"a.py"}]}\n${TICK}` },
      { role: 'user', content: bigObs },
      { role: 'assistant', content: `${TICK}bf_ops\n{"ops":[{"op":"read","path":"b.py"}]}\n${TICK}` },
      { role: 'user', content: bigObs },
      { role: 'assistant', content: `${TICK}bf_ops\n{"ops":[{"op":"write","path":"out.txt","text":"ok"}]}\n${TICK}` },
      { role: 'user', content: `${TICK}bf_results\n[0] write: out.txt\n${TICK}` },
      { role: 'assistant', content: 'All done and verified.' },
    ];
    const comp = compactTrajectoryPreservingTail(longMsgs, 45_000);
    expect(comp.compacted).toBe(true);
    expect(comp.fits).toBe(true);
    expect(comp.messages.at(-1).content).toBe('All done and verified.');

    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'bf-glimmer-v5-mix-'));
    try {
      const fakeHome = path.join(tmp, 'home');
      const fakeForge = path.join(fakeHome, 'forge_data');
      const fakeRoot = path.join(tmp, 'repo');
      const fakeUt = path.join(fakeRoot, 'eval_sweep', 'ultraterminal');
      const fakeBaseRun = path.join(
        fakeUt,
        'runs',
        'det75_probe-glimmer-hardfull-t03_muse-glimmer-1.5-30b',
      );
      fs.mkdirSync(fakeForge, { recursive: true });
      fs.mkdirSync(fakeBaseRun, { recursive: true });

      fs.writeFileSync(path.join(fakeUt, 'ut_det_75.jsonl'), '{"task_id":"heldout_001"}\n', 'utf8');
      fs.writeFileSync(
        path.join(fakeBaseRun, 'summary.json'),
        JSON.stringify({
          tasks: [
            { taskId: 't_marginal', stratum: 'termgrade', passed: false },
            { taskId: 't_easy_short', stratum: 'termgrade', passed: true },
            { taskId: 't_easy_long', stratum: 'termgrade', passed: true },
          ],
        }),
        'utf8',
      );
      fs.writeFileSync(
        path.join(fakeForge, 'sft_onpolicy_rft.jsonl'),
        '{"source":"rollout:r1","dialect":"bf_ops","tags":["anti-repetition"],"messages":[{"role":"user","content":"u1"},{"role":"assistant","content":"a1"}]}\n',
        'utf8',
      );
      const longEasyMsgs = [
        { role: 'user', content: 'u' },
        ...Array.from({ length: 12 }, (_, i) => [
          { role: 'assistant', content: `step_${i}` },
          { role: 'user', content: `obs_${i}` },
        ]).flat(),
        { role: 'assistant', content: 'done' },
      ];
      fs.writeFileSync(
        path.join(fakeUt, 'ut_sft_hardfull_v3_winners.jsonl'),
        [
          badLine,
          '{"source":"ultraterminal:t_easy_short","messages":[{"role":"user","content":"u2"},{"role":"assistant","content":"a2"}]}',
          JSON.stringify({ source: 'ultraterminal:t_easy_long', messages: longEasyMsgs }),
        ].join('\n') + '\n',
        'utf8',
      );
      fs.writeFileSync(path.join(fakeUt, 'ut_sft_trajectories.jsonl'), '', 'utf8');

      const res = buildGlimmerV5Mix({
        baffleRoot: fakeRoot,
        forgeDataDir: fakeForge,
        maxEasyUtTurns: 10,
        quiet: true,
      });
      expect(res.rftCount).toBe(1);
      expect(res.marginalUtCount).toBe(1);
      expect(res.breadthReserveCount).toBe(1);
      expect(res.totalEasySkipped).toBe(1); // 13-turn already-solved `t_easy_long` dropped by marginality filter!
      expect(res.totalFoldedRejectedPairs).toBe(1);
      expect(res.totalRows).toBe(3);

      const trCfg = parseForgeTrainArgs(['-m', 'muse-glimmer-1.5-30b'], { home: fakeHome });
      expect(trCfg.sftFile).toBe(path.join(fakeForge, 'sft_glimmer_v5_branch.jsonl'));
      const dfCfg = parseForgeDflashArgs(['train', '-m', 'muse-glimmer-1.5-30b'], { home: fakeHome });
      expect(dfCfg.sftFile).toBe(path.join(fakeForge, 'sft_glimmer_v5_branch.jsonl'));

      // Held-out det75 leak fails closed
      fs.appendFileSync(
        path.join(fakeUt, 'ut_sft_trajectories.jsonl'),
        '{"source":"ultraterminal:heldout_001","messages":[{"role":"user","content":"leak"},{"role":"assistant","content":"leak"}]}\n',
        'utf8',
      );
      expect(() =>
        buildGlimmerV5Mix({ baffleRoot: fakeRoot, forgeDataDir: fakeForge, quiet: true }),
      ).toThrow(/Held-out det75 contamination detected/);
    } finally {
      fs.rmSync(tmp, { recursive: true, force: true });
    }

    // Verify Python `forge_trainer.py` marginality, `BATCH REJECTED` turn detector, and tail-preserving compactor
    const venvPy =
      process.platform === 'win32'
        ? path.join(REPO_ROOT, '.venv', 'Scripts', 'python.exe')
        : path.join(REPO_ROOT, '.venv', 'bin', 'python');
    const pyBin = fs.existsSync(venvPy) ? venvPy : process.platform === 'win32' ? 'python' : 'python3';
    const pyRes = spawnSync(
      pyBin,
      [
        '-c',
        [
          'import ast, pathlib, sys',
          'sys.path.insert(0, ".")',
          'ast.parse(pathlib.Path("baffle_modal/forge_trainer.py").read_text(encoding="utf-8"))',
          'from baffle_modal.forge_trainer import (',
          '    _compact_sft_messages_to_fit_context,',
          '    _compute_sft_row_marginal_weight,',
          '    _compute_weighted_marginal_sft_loss,',
          '    _find_rejected_assistant_turn_indices,',
          ')',
          'row_bad = {"messages": [',
          '    {"role": "user", "content": "start"},',
          '    {"role": "assistant", "content": "bad_op"},',
          '    {"role": "user", "content": "BATCH REJECTED — nothing was applied"},',
          '    {"role": "assistant", "content": "good_op"},',
          '    {"role": "user", "content": "```bf_results\\n[0] write: ok\\n```"},',
          '    {"role": "assistant", "content": "Done."},',
          ']}',
          'bad_idx = _find_rejected_assistant_turn_indices(row_bad)',
          'assert bad_idx == {0}, bad_idx',
          'w_multi = _compute_sft_row_marginal_weight({"tags": ["breadth-reserve"], "messages": [{"role": "assistant", "content": "a"}] * 9}, needs_final_only=False)',
          'w_marg1 = _compute_sft_row_marginal_weight({"tags": ["marginal-win"], "messages": [{"role": "assistant", "content": "a"}]}, needs_final_only=False)',
          'assert w_marg1 > w_multi * 3.0, (w_marg1, w_multi)',
          'big_obs = "```bf_results\\n[0] read: f.py\\n" + ("line\\n" * 6000) + "```"',
          'long_m = [{"role": "system", "content": "s"}, {"role": "user", "content": "g"}, {"role": "assistant", "content": "a1"}, {"role": "user", "content": big_obs}, {"role": "assistant", "content": "a2"}, {"role": "user", "content": "ok"}, {"role": "assistant", "content": "final_stop"}]',
          'cm, did_c, fits = _compact_sft_messages_to_fit_context(long_m, max_seq_length=8192)',
          'assert did_c is True and fits is True and cm[-1]["content"] == "final_stop"',
          'row_op_fail = {"messages": [',
          '    {"role": "user", "content": "start"},',
          '    {"role": "assistant", "content": "guess_path"},',
          '    {"role": "user", "content": "Results:\\n```bf_results\\n[0] read FAILED: foo.py does not exist\\n[1] list FAILED: dir missing\\n```"},',
          '    {"role": "assistant", "content": "good_list"},',
          '    {"role": "user", "content": "Results:\\n```bf_results\\n[0] read FAILED: bar.py\\n[1] list: {\\"entries\\":[]}\\n```"},',
          '    {"role": "assistant", "content": "Done."},',
          ']}',
          'assert _find_rejected_assistant_turn_indices(row_op_fail) == {0}, _find_rejected_assistant_turn_indices(row_op_fail)',
          'try:',
          '    import torch',
          '    from baffle_modal.forge_trainer import _install_weighted_marginal_sft_loss',
          '    easy_l = torch.tensor(0.05, requires_grad=True)',
          '    hard_l = torch.tensor(0.95, requires_grad=True)',
          '    adj_easy = _compute_weighted_marginal_sft_loss(easy_l, row_weight=0.5, min_ce_margin=0.18)',
          '    adj_hard = _compute_weighted_marginal_sft_loss(hard_l, row_weight=1.25, min_ce_margin=0.18)',
          '    assert float(adj_easy) < 0.01 and float(adj_hard) > 1.0, (float(adj_easy), float(adj_hard))',
          '    # grad_accum=8 (`num_items_in_batch=20000`): concise 400-tok RFT row w/ true NLL 0.60 (`raw_loss=0.012`) must NOT be crushed!',
          '    short_rft_raw = torch.tensor(0.012, requires_grad=True)',
          '    adj_short_rft = _compute_weighted_marginal_sft_loss(short_rft_raw, row_weight=1.0, min_ce_margin=0.18, num_items_in_batch=20000, n_valid_micro_tokens=400)',
          '    assert float(adj_short_rft) > 0.0115, float(adj_short_rft)',
          '    class _DummyArgs: remove_unused_columns = True',
          '    class _DummyDs(list):',
          '        column_names = ["text", "input_ids", "labels"]',
          '        def remove_columns(self, cols):',
          '            out = _DummyDs([{k: v for k, v in r.items() if k not in cols} for r in self])',
          '            out.column_names = [c for c in self.column_names if c not in cols]',
          '            return out',
          '        def add_column(self, name, vals):',
          '            out = _DummyDs([{**r, name: vals[i]} for i, r in enumerate(self)])',
          '            out.column_names = [*self.column_names, name]',
          '            return out',
          '    class _DummyTr:',
          '        args = _DummyArgs()',
          '        train_dataset = _DummyDs([{"text": "raw", "input_ids": [1, 2], "labels": [-100, 2]}])',
          '        data_collator = staticmethod(lambda feats: {"seen_keys": list(feats[0].keys()), "labels": torch.tensor([[-100, 2]])})',
          '        compute_loss = staticmethod(lambda m, inp, **kw: torch.tensor(0.5))',
          '    _install_weighted_marginal_sft_loss(_DummyTr, [1.25], min_ce_margin=0.18)',
          '    assert _DummyTr.args.remove_unused_columns is False',
          '    b_out = _DummyTr.data_collator([_DummyTr.train_dataset[0]])',
          '    assert "text" not in b_out["seen_keys"] and "sft_weight" not in b_out["seen_keys"]',
          '    assert abs(float(b_out["_baffle_sft_weight"][0]) - 1.25) < 1e-5',
          'except ImportError:',
          '    pass',
          'print("TRAINER_MARGINALITY_OK")',
        ].join('\n'),
      ],
      { cwd: REPO_ROOT, encoding: 'utf8', windowsHide: true },
    );
    expect(pyRes.status).toBe(0);
    expect(pyRes.stdout).toContain('TRAINER_MARGINALITY_OK');

    const dflashPy = fs.readFileSync(path.join(REPO_ROOT, 'baffle_modal', 'forge_dflash.py'), 'utf8');
    expect(dflashPy).toContain('shutil.copy2(aux_f, out_dir / aux_f.name)');
  });
});