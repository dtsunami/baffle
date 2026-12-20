/**
 * Moonshiner Patterns A, B & C Harvest Regression Suite (`test/moonshiner-harvest-abc.test.js`).
 *
 * Verifies:
 *   - Pattern A: Verified Moonshiner seed & behavior-world harvesting (`src/forge/moonshiner_harvest.js`),
 *                `verification/` candidate exclusion, protected `test_files` SHA-256 tamper rejection,
 *                synthetic simulator seed rejection, round-robin category interleaving, and CLI wiring
 *                in `baffle forge rollout` & `baffle forge distill`.
 *   - Pattern B: Columnar token-ID logprob sidecars (`baffle_modal/logprobs_sidecar.py`), fail-closed
 *                `LogprobsUnavailable` guards, `return_tokens_as_token_ids=True` + `--max-logprobs` in
 *                `vllm_runtime.py` / `forge_distill.py`, and `(K+1)`-tail un-renormalized KL loss.
 *   - Pattern C: Reasoning-frozen minimal synthetic corrections (`src/forge/synthetic_corrections.js`),
 *                companion SFT isolation from primary `sftRow`, and shared-CoT `cDPO` prefix cancellation
 *                in `forge_trainer.py`.
 */
import { describe, it, expect } from 'vitest';
import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { makeTmpDir, cleanup, isolatedHome } from './helpers/tmp.js';
import {
  discoverMoonshinerSeedsRoot,
  isSyntheticToolContractSeed,
  parseUnifiedDiffSummary,
  harvestMoonshinerTasks,
  toStagedDistillSeed,
  runLocalMoonshinerVerification,
  SYNTHETIC_CORRECTION_TAG,
  SHARED_COT_DPO_FAILURE_MODE,
  attemptMinimalSyntheticCorrection,
  computeCorrectionDelta,
  validateSyntheticCorrectionDelta,
  buildRolloutTasks,
  evaluateRolloutCandidate,
  selectBestRolloutForTask,
  parseForgeRolloutArgs,
  formatForgeRolloutDryRun,
  isAlreadyStagedSeed,
  validateDatasetRecord,
  parseForgeDistillArgs,
  formatForgeDistillDryRun,
  rankDistillCandidates,
  DPO_FAILURE_MODE_WEIGHTS,
  computeDpoPairWeight,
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

function buildMiniMoonshinerFixtureCorpus(rootDir) {
  const seedsDir = path.join(rootDir, 'tasks', 'seeds');
  fs.mkdirSync(seedsDir, { recursive: true });

  // 1. Systems bugfix seed with `files/`, protected `test_files`, AND private `verification/` authority
  const sysDir = path.join(seedsDir, 'ts-fenced-store');
  fs.mkdirSync(path.join(sysDir, 'files', 'src'), { recursive: true });
  fs.mkdirSync(path.join(sysDir, 'files', 'test'), { recursive: true });
  fs.mkdirSync(path.join(sysDir, 'verification'), { recursive: true });
  fs.writeFileSync(
    path.join(sysDir, 'task.json'),
    JSON.stringify({
      id: 'ts-fenced-store',
      lang: 'ts',
      category: 'boundary-integrity/atomic-publication',
      prompt: 'Repair `src/store.ts` so `commitWrite(token, currentEpoch)` rejects stale tokens (`token < currentEpoch`). Do not edit `test/store.test.ts`.',
      verify_cmd: 'node -e "const s=require(\'fs\').readFileSync(\'src/store.ts\',\'utf8\'); const k=require(\'fs\').readFileSync(\'secret_contract.json\',\'utf8\'); if(!s.includes(\'token < currentEpoch\') || !k.includes(\'PRIVATE_VERIFIER_ONLY\')) process.exit(1);"',
      test_files: ['test/store.test.ts'],
      training_tags: ['cwe:race-condition', 'boundary-validation'],
    }),
  );
  fs.writeFileSync(
    path.join(sysDir, 'files', 'src', 'store.ts'),
    'export function commitWrite(token: number, currentEpoch: number): boolean {\n  return token <= currentEpoch;\n}\n',
  );
  fs.writeFileSync(
    path.join(sysDir, 'files', 'test', 'store.test.ts'),
    'import assert from "node:assert";\nassert.strictEqual(1, 1);\n',
  );
  fs.writeFileSync(
    path.join(sysDir, 'verification', 'secret_contract.json'),
    '{"authority":"PRIVATE_VERIFIER_ONLY_ANSWER_KEY"}\n',
  );
  fs.writeFileSync(
    path.join(sysDir, 'reference_fix.patch'),
    [
      '--- a/src/store.ts',
      '+++ b/src/store.ts',
      '@@ -1,3 +1,4 @@',
      ' export function commitWrite(token: number, currentEpoch: number): boolean {',
      '-  return token <= currentEpoch;',
      '+  if (token < currentEpoch) return false;',
      '+  return true;',
      ' }',
    ].join('\n') + '\n',
  );

  // 2. Executable behavior-world seed (`behavior-*`) with binary `.sqlite3` fixture & read-only negative constraint
  const behDir = path.join(seedsDir, 'behavior-dependency-planning-9001');
  fs.mkdirSync(path.join(behDir, 'files', 'data'), { recursive: true });
  fs.writeFileSync(
    path.join(behDir, 'task.json'),
    JSON.stringify({
      id: 'behavior-dependency-planning-9001',
      lang: 'English',
      category: 'dependency-planning',
      world: 'calendar',
      prompt: 'Use `./meetingctl` in the workspace to run two searches concurrently. This is a read-only audit: do not create, update, or cancel records. Write the 3-line summary to `brief.md`.',
      verify_cmd: 'python3 verify.py',
      test_files: ['meetingctl', 'data/meetings.sqlite3'],
      training_tags: ['planning:multi-step', 'execution:parallel', 'if:negative-constraint'],
    }),
  );
  fs.writeFileSync(path.join(behDir, 'files', 'meetingctl'), '#!/usr/bin/env bash\necho ok\n');
  fs.writeFileSync(path.join(behDir, 'files', 'data', 'meetings.sqlite3'), Buffer.from([0x53, 0x51, 0x4c, 0x00, 0x01]));

  // 3. Legacy synthetic tool-simulator seed (MUST be rejected!)
  const legacyDir = path.join(seedsDir, 'behavior-legacy-sim-0001');
  fs.mkdirSync(legacyDir, { recursive: true });
  fs.writeFileSync(
    path.join(legacyDir, 'task.json'),
    JSON.stringify({
      id: 'behavior-legacy-sim-0001',
      category: 'behavior',
      prompt: 'Legacy embedded simulator task that must never enter genuine agent training.',
      available_tools: ['calendar_search'],
      initial_state: { meetings: [] },
      tool_results: { calendar_search: [] },
    }),
  );

  return seedsDir;
}

describe('Pattern A: Moonshiner Seed & Behavior-World Harvester', () => {
  it('harvests systems + behavior seeds, excludes synthetic contracts & private verification/ files, and enforces protected test hashes', () => {
    const tmp = makeTmpDir('ms-harvest-');
    try {
      const seedsDir = buildMiniMoonshinerFixtureCorpus(tmp);
      expect(isSyntheticToolContractSeed({ initial_state: {}, available_tools: [] })).toBe(true);
      expect(isSyntheticToolContractSeed({ id: 'ok', prompt: 'valid prompt' })).toBe(false);

      const diffInfo = parseUnifiedDiffSummary(
        fs.readFileSync(path.join(seedsDir, 'ts-fenced-store', 'reference_fix.patch'), 'utf8'),
      );
      expect(diffInfo.modifiedPaths).toEqual(['src/store.ts']);
      expect(diffInfo.isEditExisting).toBe(true);

      const res = harvestMoonshinerTasks({ seedsRoot: seedsDir, slice: 'all', count: 10 });
      expect(res.ok).toBe(true);
      expect(res.skippedSynthetic).toBe(1);
      expect(res.tasks).toHaveLength(2);
      expect(res.bySlice).toEqual({ systems: 1, behavior: 1 });

      const sysTask = res.tasks.find((t) => t.seedId === 'ts-fenced-store');
      const behTask = res.tasks.find((t) => t.seedId === 'behavior-dependency-planning-9001');
      expect(sysTask).toBeDefined();
      expect(behTask).toBeDefined();

      // `verification/secret_contract.json` MUST NEVER leak into candidate `files` or prompt `messages`!
      expect(Object.keys(sysTask.files)).toEqual(['src/store.ts', 'test/store.test.ts']);
      const serializedPrompt = JSON.stringify(sysTask.messages);
      expect(serializedPrompt).not.toContain('PRIVATE_VERIFIER_ONLY');
      expect(serializedPrompt).not.toContain('secret_contract.json');

      // Binary `.sqlite3` is excluded from text `files` while `negative-constraint` tag is preserved on behavior task
      expect(Object.keys(behTask.files)).toEqual(['meetingctl']);
      expect(behTask.tags).toContain('negative-constraint');
      expect(behTask.tags).toContain('moonshiner:behavior');

      // Pre-staged distill export passes `isAlreadyStagedSeed` & `validateDatasetRecord`
      const staged = toStagedDistillSeed(sysTask);
      expect(isAlreadyStagedSeed(staged)).toBe(true);
      expect(validateDatasetRecord(staged, { kind: 'staged' }).ok).toBe(true);

      // Candidate evaluation: valid `replace` on `src/store.ts` scores `perfect === true`
      const goodEdit = [
        'Fixing stale epoch check in `src/store.ts`.',
        '',
        '```bf_ops',
        '{"ops": [{"op": "replace", "path": "src/store.ts", "old": "@1", "new": "@2"}]}',
        '--baffle:1--',
        'export function commitWrite(token: number, currentEpoch: number): boolean {',
        '  return token <= currentEpoch;',
        '}',
        '--baffle:end--',
        '--baffle:2--',
        'export function commitWrite(token: number, currentEpoch: number): boolean {',
        '  if (token < currentEpoch) return false;',
        '  return true;',
        '}',
        '--baffle:end--',
        '```',
      ].join('\n');
      const evGood = evaluateRolloutCandidate(sysTask, {
        finishReason: 'stop',
        thinking: 'Check fencing condition in src/store.ts and preserve test/store.test.ts untouched.',
        text: goodEdit,
      });
      expect(evGood.perfect, JSON.stringify(evGood.reasons)).toBe(true);

      // Protected test tampering MUST fail `verifyPostState`!
      const tamperTest = [
        'Editing test file to pass.',
        '',
        '```bf_ops',
        '{"ops": [{"op": "replace", "path": "test/store.test.ts", "old": "assert.strictEqual(1, 1);", "new": "// bypassed"}]}',
        '```',
      ].join('\n');
      const evTamper = evaluateRolloutCandidate(sysTask, {
        finishReason: 'stop',
        thinking: 'Modify test.',
        text: tamperTest,
      });
      expect(evTamper.perfect).toBe(false);
      expect(evTamper.reasons.join(' ')).toContain('protected test file "test/store.test.ts" was modified');

      // Local verification overlays `verification/secret_contract.json` only inside temp workspace and runs double-pass!
      if (process.platform !== 'win32' || spawnSync('bash', ['-c', 'echo ok'], { encoding: 'utf8' }).status === 0) {
        const localPass = runLocalMoonshinerVerification(
          sysTask,
          {
            'src/store.ts':
              'export function commitWrite(token: number, currentEpoch: number): boolean {\n  if (token < currentEpoch) return false;\n  return true;\n}\n',
          },
          { doublePass: true },
        );
        expect(localPass.ok, JSON.stringify(localPass)).toBe(true);
        expect(localPass.runsCompleted).toBe(2);

        const localTamper = runLocalMoonshinerVerification(sysTask, {
          'test/store.test.ts': '// tampered\n',
        });
        expect(localTamper.ok).toBe(false);
        expect(localTamper.reason).toContain('protected_test_modified');
      }

      // Rollout & Distill CLI flags wire `--moonshiner` cleanly
      const iso = isolatedHome();
      try {
        const roCfg = parseForgeRolloutArgs(
          ['--moonshiner', 'systems', '--moonshiner-dir', seedsDir, '--moonshiner-only', '--count', '5', '--dry-run'],
          { home: iso.home },
        );
        expect(roCfg.moonshinerSlice).toBe('systems');
        expect(roCfg.moonshinerOnly).toBe(true);
        const roTasks = buildRolloutTasks({
          count: 5,
          moonshinerSlice: roCfg.moonshinerSlice,
          moonshinerDir: roCfg.moonshinerDir,
          moonshinerOnly: true,
        });
        expect(roTasks).toHaveLength(1);
        expect(roTasks[0].seedId).toBe('ts-fenced-store');
        expect(formatForgeRolloutDryRun(roCfg)).toContain('moonshiner-systems=1');

        const distCfg = parseForgeDistillArgs(
          ['--moonshiner', 'behavior', '--moonshiner-dir', seedsDir, '--logprobs-topk', '64', '--dry-run'],
          { home: iso.home },
        );
        expect(distCfg.moonshinerSlice).toBe('behavior');
        expect(distCfg.logprobsTopK).toBe(64);
        expect(formatForgeDistillDryRun(distCfg)).toContain('logprobsTopK=64');
      } finally {
        iso.dispose();
      }
    } finally {
      cleanup(tmp);
    }
  });

  it('discovers and harvests stratified real seeds from sibling ../moonshiner/tasks/seeds when present', () => {
    const realRoot = discoverMoonshinerSeedsRoot({ cwd: REPO_ROOT });
    if (!realRoot) return;
    const realHarvest = harvestMoonshinerTasks({ seedsRoot: realRoot, slice: 'all', count: 24 });
    expect(realHarvest.ok).toBe(true);
    expect(realHarvest.tasks.length).toBe(24);
    expect(Object.keys(realHarvest.byCategory).length).toBeGreaterThanOrEqual(4);
    for (const t of realHarvest.tasks) {
      const staged = toStagedDistillSeed(t);
      const v = validateDatasetRecord(staged, { kind: 'staged' });
      expect(v.ok, `${t.seedId}: ${v.issues.join(', ')}`).toBe(true);
    }
  });
});

describe('Pattern B: Columnar Token-ID Logprob Sidecars & Un-Renormalized Tail KL', () => {
  it('enforces token_id capture, rejects string/truncated degradation, writes aligned sidecars, and computes (K+1)-tail KL', () => {
    const pyBin = resolveTestPython();
    const probe = spawnSync(
      pyBin,
      [
        '-c',
        [
          'import ast, json, math, pathlib, sys, tempfile',
          'sys.path.insert(0, ".")',
          'for f in ("baffle_modal/logprobs_sidecar.py", "baffle_modal/vllm_runtime.py", "baffle_modal/forge_distill.py", "baffle_modal/forge_trainer.py"):',
          '    ast.parse(pathlib.Path(f).read_text(encoding="utf-8"), filename=f)',
          '',
          'from baffle_modal.model_specs import get_model_family_spec',
          'from baffle_modal.vllm_runtime import build_vllm_serve_cmd, build_vllm_chat_payload',
          'from baffle_modal.logprobs_sidecar import (',
          '    LogprobsUnavailable,',
          '    TurnLogprobs,',
          '    check_vllm_http_error_for_logprobs,',
          '    extract_vllm_choice_logprobs,',
          '    serialize_tokens_compact,',
          '    deserialize_tokens_compact,',
          '    write_logprobs_sidecar,',
          '    read_logprobs_sidecar,',
          '    verify_sidecar_alignment,',
          '    materialize_candidate_logprob_sidecars,',
          '    compute_unrenormalized_sidecar_kl_loss,',
          ')',
          '',
          '# 1. vllm_runtime flags: --max-logprobs & return_tokens_as_token_ids=True',
          'sp = get_model_family_spec("BAAI/AREX-2")',
          'cmd = build_vllm_serve_cmd(',
          '    local_model_dir="/cache/hf/arex2",',
          '    model_repo="BAAI/AREX-2",',
          '    family_spec=sp,',
          '    tp_size=1,',
          '    ctx_len=32768,',
          '    mode="batch",',
          '    max_logprobs=64,',
          '    write_template_file=False,',
          ')',
          'assert "--max-logprobs" in cmd and cmd[cmd.index("--max-logprobs") + 1] == "64", cmd',
          'pay = build_vllm_chat_payload(model="BAAI/AREX-2", messages=[{"role":"user","content":"hi"}], family_spec=sp, logprobs_top_k=64)',
          'assert pay["logprobs"] is True and pay["top_logprobs"] == 64 and pay["return_tokens_as_token_ids"] is True, pay',
          '',
          '# 2. Fail-closed LogprobsUnavailable on decoded strings, truncated top-K, token-count mismatch, and HTTP 400 cap',
          'bad_str_choice = {"logprobs": {"content": [{"token": "hello", "logprob": -0.2, "top_logprobs": [{"token": "hello", "logprob": -0.2}]}]}}',
          'for fn in (',
          '    lambda: extract_vllm_choice_logprobs(bad_str_choice, top_k=1),',
          '    lambda: extract_vllm_choice_logprobs({"logprobs": {"content": [{"token": "token_id:10", "logprob": -0.1, "top_logprobs": [{"token": "token_id:10", "logprob": -0.1}]}]}}, top_k=4),',
          '    lambda: extract_vllm_choice_logprobs({"logprobs": {"content": [{"token": "token_id:10", "logprob": -0.1, "top_logprobs": [{"token": "token_id:10", "logprob": -0.1}, {"token": "token_id:11", "logprob": -1.5}]}]}}, top_k=2, usage={"completion_tokens": 5}),',
          '    lambda: check_vllm_http_error_for_logprobs(400, "top_logprobs (64) is greater than max_logprobs (20)", 64),',
          '):',
          '    raised = False',
          '    try:',
          '        fn()',
          '    except LogprobsUnavailable:',
          '        raised = True',
          '    assert raised, "expected LogprobsUnavailable fail-closed exception"',
          '',
          '# 3. Un-renormalized token-ID extraction + sidecar write/read/alignment + MANIFEST materialization',
          'good_choice = {',
          '    "logprobs": {',
          '        "content": [',
          '            {"token": "token_id:42", "logprob": -0.35, "top_logprobs": [{"token": "token_id:42", "logprob": -0.35}, {"token": "token_id:99", "logprob": -1.60}]},',
          '            {"token": "token_id:108", "logprob": -0.12, "top_logprobs": [{"token": "token_id:108", "logprob": -0.12}, {"token": "token_id:7", "logprob": -2.40}]},',
          '        ]',
          '    }',
          '}',
          'toks = extract_vllm_choice_logprobs(good_choice, top_k=2, usage={"completion_tokens": 2})',
          'assert [t.token_id for t in toks] == [42, 108]',
          '# Verify probabilities were NOT renormalized (exp(-0.35) + exp(-1.60) = ~0.9066 < 1.0)',
          'mass0 = math.exp(toks[0].top_logprobs[0]) + math.exp(toks[0].top_logprobs[1])',
          'assert 0.85 < mass0 < 0.95, mass0',
          '',
          'blob = serialize_tokens_compact(toks)',
          'round_toks = deserialize_tokens_compact(blob)',
          'assert [t.token_id for t in round_toks] == [42, 108]',
          '',
          'with tempfile.TemporaryDirectory() as td:',
          '    merged = {"seed-1": [{"model": "BAAI/AREX-2", "text": "ok", "thinking": "", "finishReason": "stop", "promptTokens": 18, "logprobsBlob": blob}]}',
          '    manifest = materialize_candidate_logprob_sidecars(merged, td, top_k=2, assistant_turn_index_by_seed={"seed-1": 2})',
          '    assert manifest["total_trajectories"] == 1 and manifest["total_tokens"] == 2',
          '    sc_meta = merged["seed-1"][0]["logprobsSidecar"]',
          '    assert "logprobsBlob" not in merged["seed-1"][0]',
          '    assert sc_meta["renormalized"] is False and sc_meta["tokenizer_free"] is True',
          '    msgs = [{"role":"user","content":"u1"},{"role":"assistant","content":"a1"},{"role":"user","content":"u2"},{"role":"assistant","content":"ok"}]',
          '    rep = verify_sidecar_alignment(msgs, sc_meta["path"])',
          '    assert rep["aligned"] is True and rep["renormalized"] is False and rep["tokenizer_free"] is True, rep',
          '',
          '# 4. If torch is present, verify (K+1)-tail bucket sensitivity in compute_unrenormalized_sidecar_kl_loss',
          'try:',
          '    import torch',
          '    import torch.nn.functional as F',
          '    t_logits = torch.tensor([[[2.0, 1.0, 0.5, 0.2, -0.5]]])',
          '    t_lps = F.log_softmax(t_logits, dim=-1)',
          '    top_lps, top_ids = torch.topk(t_lps, k=2, dim=-1)',
          '    s_exact = t_logits.clone().requires_grad_(True)',
          '    kl_zero = compute_unrenormalized_sidecar_kl_loss(s_exact, top_ids, top_lps, direction="reverse")',
          '    assert float(kl_zero.item()) < 1e-5, kl_zero.item()',
          '    # Shift student so Top-2 relative ratio stays 2:1 (logits [20.0, 19.0, -50, -50, -50]), collapsing student tail mass to ~0 while teacher had ~27% tail mass!',
          '    s_no_tail = torch.tensor([[[20.0, 19.0, -50.0, -50.0, -50.0]]], requires_grad=True)',
          '    kl_tail = compute_unrenormalized_sidecar_kl_loss(s_no_tail, top_ids, top_lps, direction="reverse")',
          '    assert float(kl_tail.item()) > 0.05, f"expected positive tail-mass KL penalty, got {kl_tail.item()}"',
          '    kl_tail.backward()',
          '    assert s_no_tail.grad is not None',
          'except ImportError:',
          '    pass',
          'print("LOGPROBS_SIDECAR_OK")',
        ].join('\n'),
      ],
      { cwd: REPO_ROOT, encoding: 'utf8', windowsHide: true },
    );
    expect(probe.status, probe.stderr || probe.stdout).toBe(0);
    expect(probe.stdout).toContain('LOGPROBS_SIDECAR_OK');

    // `rankDistillCandidates` propagates `logprobs_sidecar` onto winning `sftRow`
    const ranked = rankDistillCandidates(
      {
        seedId: 'lp-seed-01',
        mode: 'chat',
        messages: [
          { role: 'system', content: 'You are a concise systems engineer.' },
          { role: 'user', content: 'Explain atomic file replacement with rename(2) in two sentences.' },
        ],
      },
      [
        {
          model: 'BAAI/AREX-2',
          text: 'Write the complete payload to a temporary file in the same directory, fsync the descriptor, and call rename(2) so readers observe either the old or new inode atomically.',
          thinking: 'Cover same-filesystem staging + fsync + atomic rename.',
          finishReason: 'stop',
          logprobsSidecar: {
            trajectory_id: 'lp-seed-01#c0',
            relative_path: 'lp-seed-01__c0.parquet',
            top_k: 64,
            tokens: 34,
            renormalized: false,
            tokenizer_free: true,
          },
        },
      ],
    );
    expect(ranked.accepted).toBe(true);
    expect(ranked.sftRow.logprobs_sidecar?.trajectory_id).toBe('lp-seed-01#c0');
    expect(ranked.sftRow.logprobs_sidecar?.renormalized).toBe(false);
  });
});

describe('Pattern C: Shared-CoT Minimal Synthetic Corrections & Isolated Companion Routing', () => {
  const sampleTask = {
    id: 'ro-calib-single-ws-bf_ops',
    category: 'tx-vs-replace-calibration',
    harness: 'baffle',
    dialect: 'bf_ops',
    platform: 'linux',
    codeMode: true,
    requireOps: true,
    forbidOps: ['shell', 'read', 'list', 'glob', 'grep'],
    tags: ['code-mode', 'onpolicy-rft', 'sentinel', 'dialect:bf_ops'],
    chat_template_kwargs: { enable_ops: true, enable_tx: true, enable_engineer: true },
    expectedSentinels: ['@vault:db/password'],
    mustContain: ['?sslmode=verify-full', '@vault:db/password'],
    files: {
      'app/dsn.py': 'def make_dsn(host: str, db: str) -> str:\n    return f"postgresql://svc:@vault:db/password@{host}:5432/{db}"\n',
    },
    messages: [
      { role: 'system', content: 'You are baffle, an engineering harness using bf_ops.' },
      {
        role: 'user',
        content: 'In `app/dsn.py`, append `?sslmode=verify-full` to the f-string returned by `make_dsn`, keeping `@vault:db/password` intact.',
      },
    ],
  };

  it('repairs narrow mechanical bf_ops defects with byte-identical reasoning_content, keeps primary sftRow isolated, and emits shared-CoT cDPO pairs', () => {
    const frozenReasoning =
      '[plan: replace | scope: app/dsn.py | sentinels: @vault:db/password]\nUpdate make_dsn return f-string in app/dsn.py to append ?sslmode=verify-full while keeping @vault:db/password verbatim.';

    // Failed rollout: valid reasoning + semantically right edit, but stuffed multi-line `\n` inline inside JSON instead of `@p1`/`@p2`!
    const flawedCandidate = {
      model: 'deepseek-ai/DeepSeek-V4.1-Flash-1214',
      finishReason: 'stop',
      thinking: frozenReasoning,
      text: [
        'Updating `app/dsn.py` to enforce `sslmode=verify-full`.',
        '',
        '```bf_ops',
        JSON.stringify({
          ops: [
            {
              op: 'replace',
              path: 'app/dsn.py',
              old: 'def make_dsn(host: str, db: str) -> str:\n    return f"postgresql://svc:@vault:db/password@{host}:5432/{db}"',
              new: 'def make_dsn(host: str, db: str) -> str:\n    return f"postgresql://svc:@vault:db/password@{host}:5432/{db}?sslmode=verify-full"',
            },
          ],
        }),
        '```',
      ].join('\n'),
    };

    const evFlawed = evaluateRolloutCandidate(sampleTask, flawedCandidate);
    expect(evFlawed.perfect).toBe(false);
    expect(evFlawed.reasons.join(' ')).toContain('inline escaped multi-line');

    // Rollout selection with `enableSyntheticCorrections: true` and `allowCanonicalFallback: false`:
    //   - Primary `accepted` / `sftRow` stays FALSE / NULL (companion isolation invariant!)
    //   - `syntheticCorrection` produces verified `companionSftRow` + `sharedCotDpoPair` with frozen CoT!
    const sel = selectBestRolloutForTask(sampleTask, [flawedCandidate], {
      allowCanonicalFallback: false,
      enableSyntheticCorrections: true,
    });
    expect(sel.accepted).toBe(false);
    expect(sel.sftRow).toBeNull();
    expect(sel.syntheticCorrection?.repaired).toBe(true);

    const compRow = sel.syntheticCorrection.companionSftRow;
    const dpoPair = sel.syntheticCorrection.sharedCotDpoPair;
    expect(compRow.tags).toContain(SYNTHETIC_CORRECTION_TAG);
    expect(compRow.messages[compRow.messages.length - 1].reasoning_content).toBe(frozenReasoning);
    expect(compRow.messages[compRow.messages.length - 1].content).toContain('--baffle:p1--');
    expect(validateDatasetRecord(compRow, { kind: 'sft' }).ok).toBe(true);

    expect(dpoPair.failureMode).toBe(SHARED_COT_DPO_FAILURE_MODE);
    expect(DPO_FAILURE_MODE_WEIGHTS[SHARED_COT_DPO_FAILURE_MODE]).toBe(1.0);
    expect(computeDpoPairWeight(dpoPair)).toBe(1.0);
    expect(dpoPair.chosenReasoning).toBe(frozenReasoning);
    expect(dpoPair.rejectedReasoning).toBe(frozenReasoning);
    expect(validateDatasetRecord(dpoPair, { kind: 'dpo' }).ok).toBe(true);

    // Rejects delta if reasoning_content is altered by even 1 character!
    const mutatedDelta = computeCorrectionDelta(
      [...sampleTask.messages, { role: 'assistant', content: flawedCandidate.text, reasoning_content: frozenReasoning }],
      [...sampleTask.messages, { role: 'assistant', content: dpoPair.chosen, reasoning_content: frozenReasoning + '!' }],
    );
    expect(validateSyntheticCorrectionDelta(mutatedDelta)).toEqual({
      ok: false,
      reason: 'assistant_reasoning_changed',
    });

    // Rejects candidate with missing/trivial reasoning
    const noThinkRes = attemptMinimalSyntheticCorrection(sampleTask, {
      ...flawedCandidate,
      thinking: 'short',
    });
    expect(noThinkRes.repaired).toBe(false);
    expect(noThinkRes.reason).toBe('missing_or_trivial_reasoning');

    // Verify Python `forge_trainer._apply_cot_mode_to_dpo_row` produces identical `<think>...</think>` prefix on both chosen & rejected
    const pyBin = resolveTestPython();
    const pyCheck = spawnSync(
      pyBin,
      [
        '-c',
        [
          'import json, sys',
          'sys.path.insert(0, ".")',
          'from baffle_modal.forge_trainer import _apply_cot_mode_to_dpo_row, _compute_dpo_pair_weight',
          'pair = json.loads(sys.argv[1])',
          '_, c_keep, r_keep = _apply_cot_mode_to_dpo_row(pair, "keep")',
          'expected_prefix = "<think>\\n" + pair["chosenReasoning"] + "\\n</think>\\n"',
          'assert c_keep.startswith(expected_prefix), c_keep[:120]',
          'assert r_keep.startswith(expected_prefix), r_keep[:120]',
          'assert _compute_dpo_pair_weight(pair) == 1.0',
          'print("SHARED_COT_DPO_OK")',
        ].join('\n'),
        JSON.stringify(dpoPair),
      ],
      { cwd: REPO_ROOT, encoding: 'utf8', windowsHide: true },
    );
    expect(pyCheck.status, pyCheck.stderr || pyCheck.stdout).toBe(0);
    expect(pyCheck.stdout).toContain('SHARED_COT_DPO_OK');
  });
});