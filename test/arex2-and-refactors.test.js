/**
 * Regression suite covering:
 *   1. Refactor #1: Declarative Model-Family Registry (`model_specs.js` + `model_specs.py`) & `BAAI/AREX-2` path-clearing
 *   2. Refactor #2: Unified `parseForgeTrainArgs` across CLI (`bin/baffle.js`) and REPL (`/forge train|inspect|cache`)
 *                   + modular slash-command dispatch (`commands/{vault_posture,model_forge,voice_modem}.js` + `coupler_workflow.js`)
 *   3. Refactor #4: `--resume` full transcript fidelity (`ops-result` + `steered` reconstruction & strict role alternation)
 */
import { describe, it, expect } from 'vitest';
import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  resolveHfModelId,
  getModelSpec,
  defaultForgeAdapterName,
  defaultGpuForModel,
  defaultMaxModelLenForConfig,
  SOVEREIGN_MODEL_PROFILES,
} from '../src/baffle/model_specs.js';
import {
  ForgeTrainController,
  parseForgeTrainArgs,
  formatForgeDryRunSummary,
  formatForgeEvalCard,
  scoreCompletion,
  buildForgeDataset,
  synthesizeNegativeVariant,
  computeDpoPairWeight,
  DPO_FAILURE_MODE_WEIGHTS,
  validateDatasetRecord,
} from '../src/forge/index.js';
import { ThinkTagStreamSplitter, discoverLocalHfToken } from '../src/baffle/modal_ephemeral.js';
import { stripResidualThinkTags } from '../src/harness/loop.js';
import { handleSlashCommand } from '../src/ui/commands.js';
import { createBaffleSession } from '../src/session/bootstrap.js';
import { isolatedHome } from './helpers/tmp.js';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(HERE, '..');

describe('Refactor #1: Declarative Model Registry & BAAI/AREX-2 Path-Clearing', () => {
  it('resolves BAAI/AREX-2 aliases, default adapter slugs, GPU presets, and anti-loop Qwen3.8 sampling', () => {
    expect(resolveHfModelId('arex-2')).toBe('BAAI/AREX-2');
    expect(resolveHfModelId('arex2')).toBe('BAAI/AREX-2');
    expect(resolveHfModelId('arex-2-27b')).toBe('BAAI/AREX-2');
    expect(resolveHfModelId('BAAI/AREX-2')).toBe('BAAI/AREX-2');

    const spec = getModelSpec('arex-2');
    expect(spec.id).toBe('BAAI/AREX-2');
    expect(spec.family).toBe('qwen3_hybrid_27b');
    expect(spec.baseModel).toBe('Qwen/Qwen3.8-27B');
    expect(spec.supportsReasoningEffort).toBe(false);
    expect(spec.promptPrefillsThink).toBe(true);
    expect(spec.defaultTemperature).toBe(0.6);
    expect(spec.defaultPresencePenalty).toBe(0.6);
    expect(SOVEREIGN_MODEL_PROFILES['arex-2']).toBeTruthy();

    expect(defaultForgeAdapterName('arex-2')).toBe('arex2_27b_bf_ops_v1');
    expect(defaultForgeAdapterName('inkling-2-mini')).toBe('inkling2_26b_bf_ops_v1');
    expect(defaultForgeAdapterName('qwen3.8-27b')).toBe('qwen38_27b_bf_ops_v1');

    expect(defaultGpuForModel('arex-2')).toBe('1xb200');
    expect(defaultMaxModelLenForConfig('arex-2', '1xb200')).toBe(131072);
    expect(defaultMaxModelLenForConfig('arex-2', '1xh200')).toBe(131072);
    expect(defaultMaxModelLenForConfig('arex-2', 'rtx-pro-6000')).toBe(65536);
    expect(defaultMaxModelLenForConfig('arex-2', '1xh100')).toBe(32768);

    // Ripple-65B-Base-Preview sovereign registry & sizing checks
    expect(resolveHfModelId('ripple-65b')).toBe('ricursiveAI/Ripple-65B-Base-Preview');
    expect(resolveHfModelId('ripple65b')).toBe('ricursiveAI/Ripple-65B-Base-Preview');
    expect(defaultForgeAdapterName('ripple-65b')).toBe('ripple65b_bf_ops_v1');
    expect(defaultGpuForModel('ripple-65b')).toBe('2xb200');
    expect(defaultMaxModelLenForConfig('ripple-65b', '2xb200')).toBe(131072);
    expect(defaultMaxModelLenForConfig('ripple-65b', '1xb200')).toBe(65536);
    expect(getModelSpec('ripple-65b').defaultTrainGpu).toBe('B200');
  });

  it('validates Python model_specs.py + forge_trainer.py + ephemeral_vllm.py syntax & ChatML response-mask detection', () => {
    const venvPy =
      process.platform === 'win32'
        ? path.join(REPO_ROOT, '.venv', 'Scripts', 'python.exe')
        : path.join(REPO_ROOT, '.venv', 'bin', 'python');
    const pyBin = fs.existsSync(venvPy) ? venvPy : process.platform === 'win32' ? 'python' : 'python3';

    const probe = spawnSync(
      pyBin,
      [
        '-c',
        [
          'import ast, pathlib, sys',
          'sys.path.insert(0, ".")',
          'for f in ("baffle_modal/model_specs.py", "baffle_modal/forge_trainer.py", "baffle_modal/ephemeral_vllm.py"):',
          '    ast.parse(pathlib.Path(f).read_text(encoding="utf-8"), filename=f)',
          'from baffle_modal.model_specs import resolve_model_repo, get_model_family_spec, detect_response_delimiters, SOVEREIGN_CHATML_TEMPLATE',
          'assert resolve_model_repo("arex-2") == "BAAI/AREX-2"',
          'assert resolve_model_repo("ripple-65b") == "ricursiveAI/Ripple-65B-Base-Preview"',
          'rip_sp = get_model_family_spec("ripple-65b")',
          'assert rip_sp.family == "ripple_dense"',
          'assert rip_sp.trust_remote_code is True',
          'assert rip_sp.inject_sovereign_chatml is True',
          'assert rip_sp.save_embed_and_lm_head is True',
          'assert "<tool_call>" not in SOVEREIGN_CHATML_TEMPLATE',
          'sp = get_model_family_spec("arex-2")',
          'assert sp.family == "qwen3_hybrid_27b"',
          'assert sp.default_load_in_4bit is False',
          'assert sp.use_nightly_vllm is True',
          'assert "in_proj_qkvz" in sp.lora_target_modules',
          'assert "qwen3" in sp.reasoning_parser_candidates',
          'chatml = "<|im_start|>system\\nsys<|im_end|>\\n<|im_start|>user\\nhi<|im_end|>\\n<|im_start|>assistant\\n<think>\\n</think>\\nok<|im_end|>"',
          'assert detect_response_delimiters(chatml, sp) == ("<|im_start|>user\\n", "<|im_start|>assistant\\n")',
          'assert detect_response_delimiters(chatml, rip_sp) == ("<|im_start|>user\\n", "<|im_start|>assistant\\n")',
          'ink_sp = get_model_family_spec("inkling-2-mini")',
          'assert ink_sp.post_merge_quant == "inkling2_nvfp4_mxfp8"',
          '# Guard Modal >=1.0 container mount invariant: every file importing baffle_modal.* MUST mount baffle_modal on all Images!',
          'from baffle_modal import forge_trainer, ephemeral_vllm',
          'for mod_name, imgs in [("forge_trainer", [forge_trainer.cache_image, forge_trainer.train_image, forge_trainer.train_b300_image]), ("ephemeral_vllm", [ephemeral_vllm.cache_image, ephemeral_vllm.vllm_nightly_image, ephemeral_vllm.image])]:',
          '    for img in imgs:',
          '        assert "local files" in repr(img), f"{mod_name} image missing add_local_python_source: {img!r}"',
          'print("PY_SPECS_OK")',
        ].join('\n'),
      ],
      { cwd: REPO_ROOT, encoding: 'utf8', windowsHide: true },
    );

    if (probe.error && probe.error.code === 'ENOENT') {
      // Skip only on environments with zero Python binary installed
      return;
    }
    expect(probe.status).toBe(0);
    expect(probe.stdout).toContain('PY_SPECS_OK');
  });
});

describe('Refactor #2: Unified Forge CLI & REPL Arg Parser + Modular Slash Router', () => {
  it('parses identical SFT/cDPO/branching/16bit/inspect/cache flags for CLI and REPL /forge', async () => {
    const iso = isolatedHome();
    try {
      const parsed = parseForgeTrainArgs(
        [
          '-m',
          'arex-2',
          '--from-adapter',
          'arex2_seed_v0',
          '--beta',
          '0.3',
          '--dpo-lr',
          '3e-6',
          '--max-margin',
          '3.5',
          '--no-hesitant-dpo',
          '--16bit',
          '--ctx',
          '16k',
          '--steps',
          '20',
          '--merge',
          '--dry-run',
        ],
        { sub: 'train', home: iso.home },
      );

      expect(parsed.baseModel).toBe('BAAI/AREX-2');
      expect(parsed.adapterName).toBe('arex2_27b_bf_ops_v1');
      expect(parsed.fromAdapter).toBe('arex2_seed_v0');
      expect(parsed.dpoBeta).toBe(0.3);
      expect(parsed.dpoLr).toBe(3e-6);
      expect(parsed.dpoMaxMargin).toBe(3.5);
      expect(parsed.noHesitantDpo).toBe(true);
      expect(parsed.loadIn4bitMode).toBe('false');
      expect(parsed.maxSeqLength).toBe(16384);
      expect(parsed.smokeSteps).toBe(20);
      expect(parsed.resumeAdapter).toBe(true);
      expect(parsed.merge16bit).toBe(true);
      expect(parsed.dryRun).toBe(true);

      const ctl = new ForgeTrainController(parsed);
      const spec = ctl.buildModalSpawnSpec({ includeJobId: false });
      expect(spec.args).toContain('BAAI/AREX-2');
      expect(spec.args).toContain('arex2_27b_bf_ops_v1');
      expect(spec.args).toContain('--from-adapter');
      expect(spec.args).toContain('arex2_seed_v0');
      expect(spec.args).toContain('--load-in-4bit-mode');
      expect(spec.args).toContain('false');
      expect(spec.args).toContain('--no-hesitant-dpo');

      // Drive the exact same flags through REPL `/forge train --dry-run` AND `/forge inspect --dry-run`!
      const session = await createBaffleSession({
        cwd: iso.work,
        fastForTests: true,
        providerOverride: { name: 'ollama', model: 'mock', async *send() {} },
      });
      const logs = [];
      const push = (m) => logs.push(m.text);

      await handleSlashCommand(
        '/forge train -m arex-2 --from-adapter arex2_seed_v0 --beta 0.3 --max-margin 3.5 --16bit --dry-run',
        { session, push, exit: () => {} },
      );
      expect(logs[logs.length - 1]).toContain('Base Model : BAAI/AREX-2 (family=qwen3_hybrid_27b, 4bit=false)');
      expect(logs[logs.length - 1]).toContain('branched from /cache/loras/arex2_seed_v0/sft_final_backup!');

      await handleSlashCommand('/forge inspect -m arex-2 --gpu rtx-pro-6000 --dry-run', {
        session,
        push,
        exit: () => {},
      });
      expect(logs[logs.length - 1]).toContain('[PREFLIGHT ARCH + LoRA + TEMPLATE INSPECT ONLY — 0 STEPS]');
      expect(formatForgeDryRunSummary(new ForgeTrainController(parseForgeTrainArgs(['-m', 'arex-2'], { sub: 'cache', home: iso.home })))).toContain(
        '[CPU WEIGHT CACHE PRE-STAGE ONLY — $0 GPU]',
      );

      await session.teardown('test');
    } finally {
      iso.dispose();
    }
  });
});

describe('Refactor #4: --resume Full Transcript & ops-result Reconstruction', () => {
  it('restores bf_results blocks and maintains strict user/assistant role alternation across --resume', async () => {
    const iso = isolatedHome();
    try {
      fs.writeFileSync(path.join(iso.work, 'config.txt'), 'endpoint=https://secret.internal.example/v1\n');

      let step = 0;
      const recordingProvider = {
        name: 'ollama',
        model: 'arex-2',
        async *send() {
          step++;
          if (step === 1) {
            yield { t: 'text', delta: 'Reading config.\n```bf_ops\n{"ops":[{"op":"read","path":"config.txt"}]}\n```' };
          } else {
            yield { t: 'text', delta: 'Config inspected: endpoint is @sym:URL_01.' };
          }
          yield { t: 'stop', reason: 'end_turn' };
        },
      };

      const s1 = await createBaffleSession({
        cwd: iso.work,
        vaultPassphrase: 'pw',
        fastForTests: true,
        providerOverride: recordingProvider,
      });
      await s1.agent.run('Check config.txt');
      const s1Id = s1.id;
      await s1.teardown('done-1');

      // Resume session `s1Id` -> verify `ops-result` was reconstructed between the two assistant turns!
      const s2 = await createBaffleSession({
        cwd: iso.work,
        resume: s1Id,
        vaultPassphrase: 'pw',
        fastForTests: true,
        providerOverride: recordingProvider,
      });

      expect(s2.resumed.turns).toBe(1);
      expect(s2.resumed.opsResults).toBe(1);
      // Expected exact sequence: [0] user -> [1] assistant (bf_ops) -> [2] user (bf_results) -> [3] assistant (conclusion)
      expect(s2.agent.messages.map((m) => m.role)).toEqual(['user', 'assistant', 'user', 'assistant']);
      expect(s2.agent.messages[2].content[0].text).toContain('```bf_results');
      expect(s2.agent.messages[2].content[0].text).toContain('read: config.txt lines 1-2 of 2');
      expect(s2.agent.messages[2].content[0].text).toContain('@sym:URL_01');
      expect(s2.sanitizer.hydrate('@sym:URL_01')).toBe('https://secret.internal.example/v1');

      await s2.teardown('done-2');
    } finally {
      iso.dispose();
    }
  });

  it('appends cwd, transcripts, pastes, full thoughts, and tool results across indefinite multi-hop --resume chains (while pruning dropped tool calls and skipping temp test sessions)', async () => {
    const { findBaffleSession } = await import('../src/session/bootstrap.js');
    const { readSessionThinkingStream } = await import('../src/session/perf_context.js');
    const iso = isolatedHome();
    try {
      const dirA = path.join(iso.work, 'projA');
      const dirB = path.join(iso.work, 'projB');
      const dirC = path.join(iso.work, 'projC');
      fs.mkdirSync(dirA, { recursive: true });
      fs.mkdirSync(dirB, { recursive: true });
      fs.mkdirSync(dirC, { recursive: true });
      fs.writeFileSync(path.join(dirA, 'a.txt'), 'alpha-data for ops@corp.example\n');
      fs.writeFileSync(path.join(dirB, 'b.txt'), 'beta-data\n');

      // Session 1 in dirA: paste #1 + full <think> + read tool result
      let s1Call = 0;
      const prov1 = {
        name: 'mock',
        model: 'm1',
        async *send() {
          s1Call++;
          if (s1Call === 1) {
            yield { t: 'thinking', delta: 'S1_THOUGHT_TURN_1: reading a.txt in projA' };
            yield { t: 'text', delta: '```bf_ops\n{"ops":[{"op":"read","path":"a.txt"}]}\n```' };
          } else {
            yield { t: 'thinking', delta: 'S1_THOUGHT_TURN_2: summarizing a.txt' };
            yield { t: 'text', delta: 'Read a.txt (@sym:EMAIL_01).' };
          }
          yield { t: 'stop', reason: 'end_turn' };
        },
      };

      const s1 = await createBaffleSession({
        cwd: dirA,
        vaultPassphrase: 'chain-pass',
        fastForTests: true,
        providerOverride: prov1,
      });
      const cap1 = s1.pastes.capture('Paste line 1 from projA\nPaste line 2 with bob@corp.example', {
        sanitizer: s1.sanitizer,
      });
      await s1.agent.run(`Inspect a.txt and ${cap1.placeholder}`);
      const s1Id = s1.id;
      await s1.teardown('user-exit');

      // Simulate a leaked ephemeral test session written more recently with a deleted os.tmpdir() cwd:
      const ghostSessionDir = path.join(iso.home, 'sessions', '9999-12-31T23-59-59-999Z-deadbeef');
      fs.mkdirSync(ghostSessionDir, { recursive: true });
      fs.writeFileSync(
        path.join(ghostSessionDir, 'meta.json'),
        JSON.stringify({
          id: 'deadbeef',
          startedAt: '9999-12-31T23-59-59-999Z',
          endedReason: 'test-done',
          cwd: path.join(path.dirname(iso.root), 'nonexistent-bf-shard-work-xyz'),
        }),
      );
      // Bare `--resume` (`resume: true`) must skip the dead temp test session and pick `s1Id`!
      expect(findBaffleSession(iso.home, true)?.id).toBe(s1Id);
      fs.rmSync(ghostSessionDir, { recursive: true, force: true });

      // Session 2 resumed in dirB: active writeRoot is dirB, dirA is appended as writable!
      // Also emits a broken bf_ops turn first (dropped by protocol-repair) before writing to BOTH dirB and dirA.
      let s2Call = 0;
      const prov2 = {
        name: 'mock',
        model: 'm1',
        async *send() {
          s2Call++;
          if (s2Call === 1) {
            yield { t: 'thinking', delta: 'S2_DROPPED_THOUGHT' };
            yield { t: 'text', delta: '```bf_ops\n{"ops": [BROKEN_JSON\n```' };
          } else if (s2Call === 2) {
            yield { t: 'thinking', delta: 'S2_THOUGHT_VALID: writing to both dirB and prior dirA' };
            yield {
              t: 'text',
              delta:
                '```bf_ops\n' +
                JSON.stringify({
                  ops: [
                    { op: 'write', path: 'out-b.txt', text: 'written in dirB\n', overwrite: true },
                    {
                      op: 'write',
                      path: path.join(dirA, 'from-s2.txt'),
                      text: 'written back to prior dirA\n',
                      overwrite: true,
                    },
                  ],
                }) +
                '\n```',
            };
          } else {
            yield { t: 'thinking', delta: 'S2_THOUGHT_DONE' };
            yield { t: 'text', delta: 'Wrote both files across dirB and dirA.' };
          }
          yield { t: 'stop', reason: 'end_turn' };
        },
      };

      const s2 = await createBaffleSession({
        cwd: dirB,
        resume: s1Id,
        vaultPassphrase: 'chain-pass',
        fastForTests: true,
        providerOverride: prov2,
      });
      expect(s2.sandbox.writeRoot).toBe(fs.realpathSync(dirB));
      expect(s2.sandbox.extraWriteRoots).toContain(fs.realpathSync(dirA));

      const cap2 = s2.pastes.capture('Second session multiline paste\nLine two in dirB', {
        sanitizer: s2.sanitizer,
      });
      expect(cap2.n).toBe(2); // monotonic paste numbering across resume!
      await s2.agent.run(`Now write files using ${cap2.placeholder}`);
      expect(fs.existsSync(path.join(dirB, 'out-b.txt'))).toBe(true);
      expect(fs.existsSync(path.join(dirA, 'from-s2.txt'))).toBe(true);
      const s2Id = s2.id;
      await s2.teardown('user-exit');

      // Session 3 resumed in dirC: must have cumulative cwds [dirA, dirB, dirC], both pastes,
      // all valid turns + tool results from S1 & S2, all full thoughts via /stream, and NO dropped broken turn!
      const s3 = await createBaffleSession({
        cwd: dirC,
        resume: s2Id,
        vaultPassphrase: 'chain-pass',
        fastForTests: true,
        providerOverride: { name: 'mock', model: 'm1', async *send() {} },
      });

      expect(s3.sandbox.writeRoot).toBe(fs.realpathSync(dirC));
      expect(s3.sandbox.extraWriteRoots).toEqual(
        expect.arrayContaining([fs.realpathSync(dirA), fs.realpathSync(dirB)]),
      );
      expect(s3.resumed.cwds).toHaveLength(3);

      // Both pastes from S1 and S2 survived intact:
      expect(s3.pastes.get(1)?.text).toContain('Paste line 1 from projA');
      expect(s3.pastes.get(2)?.text).toContain('Second session multiline paste');

      // Bijective @sym hydration from S1 survived across S1 -> S2 -> S3:
      expect(s3.sanitizer.hydrate('@sym:EMAIL_01')).toBe('bob@corp.example');
      expect(s3.sanitizer.hydrate('@sym:EMAIL_02')).toBe('ops@corp.example');

      // Full message context preserves S1 read result, S2 write result, cwd change notices, and drops BROKEN_JSON:
      const allMsgText = s3.agent.messages.map((m) => m.content[0].text).join('\n');
      expect(allMsgText).toContain('alpha-data for @sym:EMAIL_02');
      expect(allMsgText).toContain('out-b.txt');
      expect(allMsgText).toContain('Session resumed in working directory');
      expect(allMsgText).not.toContain('BROKEN_JSON');

      // Full `<think>` streams from S1 and S2 are readable via `readSessionThinkingStream`:
      const st1 = readSessionThinkingStream(s3, 1);
      expect(st1.found).toBe(true);
      expect(st1.text).toContain('S1_THOUGHT_TURN_1: reading a.txt in projA');
      const stLast = readSessionThinkingStream(s3);
      expect(stLast.found).toBe(true);
      expect(stLast.text).toContain('S2_THOUGHT_DONE');

      await s3.teardown('done-3');
    } finally {
      iso.dispose();
    }
  });

  it('renders a clear terminal Results Card for baffle forge eval reports', () => {
    const card = formatForgeEvalCard(
      {
        arm: 'A1',
        suite: 'full',
        model: 'BAAI/AREX-2',
        provider: 'modal-e2ee(1xb200)',
        taskCount: 3,
        protocolPassAt1: 100,
        actionEagerness: 100,
        payloadDisciplineRate: 100,
        uniqueReplaceHitRate: 100,
        sentinelPreservationRate: 100,
        cotLeakCount: 0,
        meanReward: 1.1,
        avgThinkingChars: 0,
        rows: [
          { id: 'edit-sentinel-config', bucketTokens: 4096, reward: 1.1, validProtocol: true, emittedOps: true, retried: false, ttftMs: 1197, tokPerSec: 100.6, reasons: [] },
          { id: 'multiline-payload-fn', bucketTokens: 16384, reward: 1.1, validProtocol: true, emittedOps: true, retried: false, ttftMs: 926, tokPerSec: 101.8, reasons: [] },
          { id: 'long-ctx-swa-edit', bucketTokens: 32768, reward: 1.1, validProtocol: true, emittedOps: true, retried: false, ttftMs: 963, tokPerSec: 101.8, reasons: [] },
        ],
      },
      { spinupSec: 635.0, lora: 'base', color: false },
    );
    expect(card).toContain('BAFFLE FORGE EVAL [A1/full] — BAAI/AREX-2');
    expect(card).toContain('PASS · PERFECT PROTOCOL, PAYLOAD & TOOL FIDELITY');
    expect(card).toContain('1.100 / 1.100');
    expect(card).toContain('101.4 tok/s');
    expect(card).toContain('long-ctx-swa-edit');
  });
});

describe('Post-be670670 Hardening: Prompt-Prefilled </think>, Verifier Traps & Dataset Auto-Rescue', () => {
  it('routes prompt-prefilled CoT + double </think> into thinking and strips them from context history', () => {
    // 1. Stream splitter when chat_template prefilled `<think>\n` (no `<think>` in output stream!)
    const sp = new ThinkTagStreamSplitter({ startsInThink: true });
    const evs = [
      ...sp.push('The user wants me to check baffle.\n</th'),
      ...sp.push('ink>\n```bf_ops\n{"ops":[{"op":"list","path":"."}]}\n```'),
      ...sp.flush(),
    ];
    expect(evs.filter((e) => e.t === 'thinking').map((e) => e.delta).join('')).toBe(
      'The user wants me to check baffle.\n',
    );
    expect(evs.filter((e) => e.t === 'text').map((e) => e.delta).join('')).toBe(
      '```bf_ops\n{"ops":[{"op":"list","path":"."}]}\n```',
    );

    // 2. `stripResidualThinkTags` cleans double `</think>` monologues (`be670670` Turn 14+)
    const res = stripResidualThinkTags(
      'Let me write the files now.\n</think>\nNow I have everything I need.\n</think>\n```bf_ops\n{"ops":[]}\n```',
    );
    expect(res.cleanText).toBe('```bf_ops\n{"ops":[]}\n```');
    expect(res.extractedThink).toContain('Let me write the files now.');
  });

  it('catches leaked </think>, grep "|" without regex:true, win32 "| tail", and hallucinated commands in scoreCompletion', () => {
    // 1. Leaked `</think>` in visible completion -> invalidProtocol + cotLeak!
    const leak = scoreCompletion('Thinking...\n</think>\n```bf_ops\n{"ops":[{"op":"list","path":"."}]}\n```');
    expect(leak.cotLeak).toBe(true);
    expect(leak.validProtocol).toBe(false);

    // 2. Grep alternation `paste|history` without `"regex": true` -> loses tool semantics reward!
    const badGrep = scoreCompletion(
      '```bf_ops\n{"ops":[{"op":"grep","path":"src","pattern":"paste|history|Pastes"}]}\n```',
    );
    expect(badGrep.breakdown.replaceExact).toBe(0);
    expect(badGrep.reasons.some((r) => r.includes('"regex": true'))).toBe(true);

    // 3. Windows `cd ... && npm test | tail -50` -> loses tool semantics reward!
    const badWinShell = scoreCompletion(
      '```bf_ops\n{"ops":[{"op":"shell","cmd":"cd G:\\\\dfstar\\\\baffle && npm test 2>&1 | tail -50"}]}\n```',
      { platform: 'win32' },
    );
    expect(badWinShell.breakdown.replaceExact).toBe(0);

    // 4. Hallucinated `/voice` vs grounded `/sip`
    const hallucinated = scoreCompletion(
      '```bf_ops\n{"ops":[{"op":"replace","path":"src/c.js","old":"[]","new":"[\\"/voice\\", \\"/sip\\"]"}]}\n```',
      { files: { 'src/c.js': 'export const CMDS = [];\n' }, mustContain: ['/sip'], mustNotContain: ['/voice'] },
    );
    expect(hallucinated.breakdown.replaceExact).toBe(0);
  });

  it('rescues real-session inline-JSON file writes into @p1 SFT chosen + real-world DPO negative pairs', () => {
    const iso = isolatedHome();
    try {
      const sessDir = path.join(iso.home, 'sessions', '2026-12-01T18-03-11Z-mockbe67');
      fs.mkdirSync(sessDir, { recursive: true });
      fs.writeFileSync(
        path.join(sessDir, 'transcript.jsonl'),
        [
          JSON.stringify({ type: 'user', text: 'Create src/pastes.js' }),
          JSON.stringify({
            type: 'assistant',
            text:
              'Let me write pastes.js.\n</think>\n```bf_ops\n' +
              '{"ops":[{"op":"write","path":"src/pastes.js","text":"export class Pastes {\\n  constructor() {\\n    this.n = 0;\\n  }\\n}\\n"}]}\n```',
          }),
        ].join('\n') + '\n',
      );

      const ds = buildForgeDataset({
        sessionsDir: path.join(iso.home, 'sessions'),
        includeSeeds: false,
      });

      expect(ds.sftCount).toBe(1);
      const sftAssistant = ds.sftRows[0].messages.at(-1).content;
      // Leaked `</think>` stripped AND inline `\n` lifted into `--baffle:p1--`!
      expect(sftAssistant).not.toContain('</think>');
      expect(sftAssistant).toContain('--baffle:p1--');
      expect(sftAssistant).toContain('"text": "@p1"');

      // Original inline-escaped turn paired as a real-session DPO negative!
      expect(ds.dpoPairs.some((p) => p.failureMode === 'real-session-inline-json')).toBe(true);
    } finally {
      iso.dispose();
    }
  });

  it('discovers HF_TOKEN from ~/.baffle/.env (and tolerates HT_TOKEN=hf_... typo) in headless forge commands', () => {
    const iso = isolatedHome();
    try {
      fs.mkdirSync(iso.home, { recursive: true });
      fs.writeFileSync(path.join(iso.home, '.env'), 'HF_TOKEN="hf_test_valid_token_12345"\n', 'utf8');
      expect(discoverLocalHfToken({ home: iso.home, env: {}, cwd: iso.work })).toBe('hf_test_valid_token_12345');

      // Also catches common HT_TOKEN=hf_... typo in ~/.baffle/.env
      fs.writeFileSync(path.join(iso.home, '.env'), 'HT_TOKEN=hf_typo_token_67890\n', 'utf8');
      expect(discoverLocalHfToken({ home: iso.home, env: {}, cwd: iso.work })).toBe('hf_typo_token_67890');
    } finally {
      iso.dispose();
    }
  });

  it('calibrates Robust DPO defaults, failure-mode weights, context-matched negatives & Python marginality gating', () => {
    const iso = isolatedHome();
    try {
      // 1. Calibrated Robust DPO defaults (`loss=robust`, `beta=0.35`, `lr=2e-6`, `maxMargin=1.5`, `rpo=0.1`)
      const defParsed = parseForgeTrainArgs(['-m', 'ripple-65b-preview', '--dpo-only'], {
        sub: 'train',
        home: iso.home,
      });
      expect(defParsed.dpoLossType).toBe('robust');
      expect(defParsed.dpoLabelSmoothing).toBe(0.1);
      expect(defParsed.dpoRpoAlpha).toBe(0.1);
      expect(defParsed.dpoBeta).toBe(0.35);
      expect(defParsed.dpoLr).toBe(2e-6);
      expect(defParsed.dpoMaxMargin).toBe(1.5);

      const customParsed = parseForgeTrainArgs(
        [
          '-m',
          'ripple-65b-preview',
          '--dpo-loss',
          'ipo',
          '--label-smoothing',
          '0.15',
          '--rpo-alpha',
          '0.2',
          '--dpo-steps',
          '18',
        ],
        { sub: 'train', home: iso.home },
      );
      const ctl = new ForgeTrainController(customParsed);
      const spawnArgs = ctl.buildModalSpawnSpec({ includeJobId: false }).args;
      expect(spawnArgs).toContain('--dpo-loss-type');
      expect(spawnArgs).toContain('ipo');
      expect(spawnArgs).toContain('--dpo-label-smoothing');
      expect(spawnArgs).toContain('0.15');
      expect(spawnArgs).toContain('--dpo-rpo-alpha');
      expect(spawnArgs).toContain('0.2');
      expect(spawnArgs).toContain('--dpo-steps');
      expect(spawnArgs).toContain('18');

      // 2. Per-failure-mode weights & context-matched synthetic negatives
      expect(DPO_FAILURE_MODE_WEIGHTS['real-session-inline-json']).toBe(1.0);
      expect(DPO_FAILURE_MODE_WEIGHTS['native-tool-bleed']).toBe(1.0);
      expect(DPO_FAILURE_MODE_WEIGHTS['hesitant-prose-no-op']).toBe(0.25);
      expect(DPO_FAILURE_MODE_WEIGHTS['unnecessary-ops-on-chat']).toBe(0.3);
      expect(computeDpoPairWeight({ failureMode: 'distill-ok', scoreGap: 0.25 })).toBeCloseTo(0.275, 3);

      const realChosen = [
        'Inspecting target module.',
        '',
        '```bf_ops',
        '{"ops":[{"op":"replace","path":"baffle/src/router.js","old":"@1","new":"@2"}]}',
        '--baffle:1--',
        'const retries = 1;\nexport default retries;',
        '--baffle:end--',
        '--baffle:2--',
        'const retries = 3;\nconst backoff = 250;\nexport { retries, backoff };',
        '--baffle:end--',
        '```',
      ].join('\n');

      const badSchema = synthesizeNegativeVariant(realChosen, 'hallucinated-field');
      expect(badSchema).toContain('baffle/src/router.js');
      expect(badSchema).toContain('"file_path"');
      expect(badSchema).toContain('"old_string"');
      expect(badSchema).not.toContain('src/auth.js');

      const badInline = synthesizeNegativeVariant(realChosen, 'inline-json-escaping');
      expect(badInline).toContain('baffle/src/router.js');
      expect(badInline).not.toContain('--baffle:1--');
      expect(badInline).toContain('\\n');

      const badBleed = synthesizeNegativeVariant(realChosen, 'native-tool-bleed');
      expect(badBleed).toContain('<tool_call>');
      expect(badBleed).toContain('baffle/src/router.js');

      const valOk = validateDatasetRecord({
        prompt: [{ role: 'user', content: 'Update router.js' }],
        chosen: realChosen,
        rejected: badSchema,
        weight: 0.75,
        tags: ['sovereign', 'single-turn'],
      });
      expect(valOk.ok).toBe(true);

      // 3. Python helpers: `_compute_dpo_pair_weight`, `_order_and_weight_dpo_rows`, `_apply_cot_mode_to_dpo_row`,
      //    and `_compute_weighted_marginal_dpo_losses`
      const venvPy =
        process.platform === 'win32'
          ? path.join(REPO_ROOT, '.venv', 'Scripts', 'python.exe')
          : path.join(REPO_ROOT, '.venv', 'bin', 'python');
      const pyBin = fs.existsSync(venvPy) ? venvPy : process.platform === 'win32' ? 'python' : 'python3';
      const pyCheck = spawnSync(
        pyBin,
        [
          '-c',
          [
            'import sys',
            'sys.path.insert(0, ".")',
            'from baffle_modal.model_specs import get_model_family_spec',
            'from baffle_modal.forge_trainer import (',
            '    _apply_cot_mode_to_dpo_row,',
            '    _apply_cot_mode_to_messages,',
            '    _compute_dpo_pair_weight,',
            '    _order_and_weight_dpo_rows,',
            '    _compute_weighted_marginal_dpo_losses,',
            '    _row_requires_final_turn_only_loss_mask,',
            '    _sanitize_cot_text,',
            ')',
            'base_sp = get_model_family_spec("ripple-65b")',
            'inst_sp = get_model_family_spec("ripple-65b-preview")',
            'assert _compute_dpo_pair_weight({"failureMode": "base-runon-user-turn"}, base_sp) == 0.85',
            'assert _compute_dpo_pair_weight({"failureMode": "base-runon-user-turn"}, inst_sp) == 0.35',
            'assert _compute_dpo_pair_weight({"failureMode": "hesitant-prose-no-op"}, inst_sp) == 0.25',
            'assert _compute_dpo_pair_weight({"failureMode": "native-tool-bleed"}, inst_sp) == 1.0',
            'assert _compute_dpo_pair_weight({"failureMode": "onpolicy:tx execution failed: line 10: b.match"}, inst_sp) == 0.95',
            'assert _compute_dpo_pair_weight({"failureMode": "onpolicy:missing required grounded token \\"foo\\""}, inst_sp) == 0.2',
            '# Verify _sanitize_cot_text trims double-closed </think> + aborted <da_ops while preserving `<think>` in backticks',
            'dirty_rc = "Let me explore first.</think>\\n\\n<da_ops\\n{\\"ops\\":[]}\\n--davai:1--\\nx\\n--davai:end--"',
            'assert _sanitize_cot_text(dirty_rc) == "Let me explore first."',
            'quoted_rc = "Mask `<think>` and `</think>` prefix tokens to -100."',
            'assert _sanitize_cot_text(quoted_rc) == quoted_rc',
            'proj_dirty = _apply_cot_mode_to_messages([{"role": "user", "content": "q"}, {"role": "assistant", "content": "ok", "reasoning_content": dirty_rc}], "keep")',
            'assert proj_dirty[-1]["content"] == "<think>\\nLet me explore first.\\n</think>\\nok"',
            '# Verify Turn-2 CoW sandbox recovery masks Turn 1 to -100 in BOTH keep AND strip modes!',
            'rec_row = {"source": "rollout:ro-tx-refactor-a:live_turn2", "tags": ["tx-sandbox-recovery"], "messages": [{"role": "user", "content": "u1"}, {"role": "assistant", "content": "bad1"}, {"role": "user", "content": "err"}, {"role": "assistant", "content": "good2"}]}',
            'assert _row_requires_final_turn_only_loss_mask(rec_row, "strip") == (True, 2)',
            'assert _row_requires_final_turn_only_loss_mask(rec_row, "keep") == (True, 2)',
            '# Verify round-robin source interleaving + priority ordering',
            'rows = [',
            '    {"source": "sessA", "failureMode": "hesitant-prose-no-op"},',
            '    {"source": "sessA", "failureMode": "native-tool-bleed"},',
            '    {"source": "sessB", "failureMode": "unclosed-payload"},',
            ']',
            'ord_rows, ord_w, summ = _order_and_weight_dpo_rows(rows, inst_sp)',
            'assert [r["source"] for r in ord_rows[:2]] == ["sessA", "sessB"]',
            'assert ord_w[0] == 1.0 and ord_w[1] == 0.95 and ord_w[2] == 0.25',
            '# Verify --cot keep shares identical <think> prefix on CoT-less rejected so CoT log-ratio cancels!',
            '_, c_keep, r_keep = _apply_cot_mode_to_dpo_row({',
            '    "prompt": [{"role": "user", "content": "hi"}],',
            '    "chosen": "```bf_ops\\n{\\"ops\\":[]}\\n```",',
            '    "chosenReasoning": "check path first",',
            '    "rejected": "<tool_call>{}</tool_call>",',
            '    "failureMode": "native-tool-bleed",',
            '}, "keep")',
            'assert c_keep.startswith("<think>\\ncheck path first\\n</think>\\n")',
            'assert r_keep.startswith("<think>\\ncheck path first\\n</think>\\n")',
            '# Verify leaked-cot-think-tag does NOT get masked with clean <think>',
            '_, _, r_leak = _apply_cot_mode_to_dpo_row({',
            '    "prompt": [{"role": "user", "content": "hi"}],',
            '    "chosen": "ok",',
            '    "chosenReasoning": "step 1",',
            '    "rejected": "bad\\n</think>\\nok",',
            '    "failureMode": "leaked-cot-think-tag",',
            '}, "keep")',
            'assert r_leak == "bad\\n</think>\\nok"',
            'try:',
            '    import torch',
            '    raw = torch.tensor([1.0, 1.0], dtype=torch.float32)',
            '    c_r = torch.tensor([0.1, 2.5], dtype=torch.float32)',
            '    r_r = torch.tensor([0.0, -1.5], dtype=torch.float32)',
            '    live_c = torch.tensor([-0.4, 0.2], dtype=torch.float32, requires_grad=True)',
            '    pw = torch.tensor([1.0, 0.25], dtype=torch.float32)',
            '    adj = _compute_weighted_marginal_dpo_losses(raw, c_r, r_r, live_chosen_rewards=live_c, pair_weights=pw, max_margin=1.5)',
            '    # Pair 1 (margin=4.0 >> 1.5, weight=0.25) must be heavily attenuated vs Pair 0 (margin=0.1, squeezed chosen)',
            '    assert float(adj[1]) < 0.01 and float(adj[0]) > 0.9',
            '    adj.sum().backward()',
            '    assert live_c.grad is not None and float(live_c.grad[0]) < 0.0',
            'except ImportError:',
            '    pass',
            'print("ROBUST_DPO_OK")',
          ].join('\n'),
        ],
        { cwd: REPO_ROOT, encoding: 'utf8', windowsHide: true },
      );
      if (!pyCheck.error || pyCheck.error.code !== 'ENOENT') {
        expect(pyCheck.status).toBe(0);
        expect(pyCheck.stdout).toContain('ROBUST_DPO_OK');
      }
    } finally {
      iso.dispose();
    }
  });
});