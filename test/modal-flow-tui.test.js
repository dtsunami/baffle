import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import { PassThrough } from 'node:stream';
import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import React from 'react';
import { render } from 'ink';

import {
  ModalFlowPane,
  createModalFlowStore,
  inferModalPhase,
  extractSubProgress,
  shouldUseModalTui,
  formatElapsedClock,
  renderProgressBar,
} from '../src/ui/ModalFlowPane.js';
import {
  runForgeEval,
  resolveEvalSweepTargets,
  formatForgeEvalSweepTable,
  RIPPLE65B_LINEAGE_SWEEP,
} from '../src/forge/eval.js';
import { parseBaffleArgs } from '../bin/baffle.js';
import { createBaffleSession } from '../src/session/bootstrap.js';
import { ModalEphemeralManager } from '../src/baffle/modal_ephemeral.js';
import { makeTmpDir } from './helpers/tmp.js';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(HERE, '..');

function resolvePythonBin() {
  const venvPy =
    process.platform === 'win32'
      ? path.join(REPO_ROOT, '.venv', 'Scripts', 'python.exe')
      : path.join(REPO_ROOT, '.venv', 'bin', 'python');
  return fs.existsSync(venvPy) ? venvPy : process.platform === 'win32' ? 'python' : 'python3';
}

function renderInkSnapshot(element) {
  const stdout = new PassThrough();
  stdout.columns = 120;
  stdout.rows = 45;
  let buf = '';
  stdout.on('data', (chunk) => {
    buf += chunk.toString('utf8');
  });
  const stdin = new PassThrough();
  stdin.isTTY = false;
  const inst = render(element, {
    stdout,
    stdin,
    debug: true,
    exitOnCtrlC: false,
    patchConsole: false,
  });
  inst.unmount();
  // Strip ANSI escape codes for crisp substring assertions
  // eslint-disable-next-line no-control-regex
  return buf.replace(/\u001b\[[0-9;?]*[A-Za-z]/g, '');
}

describe('Unified Ink TUI across Baffle Modal flows (ModalFlowPane + eval sweep + --no-spec/--ctx parity)', () => {
  let savedNoSpec;
  beforeEach(() => {
    savedNoSpec = process.env.BAFFLE_DISABLE_SPECULATIVE;
    delete process.env.BAFFLE_DISABLE_SPECULATIVE;
  });
  afterEach(() => {
    if (savedNoSpec === undefined) delete process.env.BAFFLE_DISABLE_SPECULATIVE;
    else process.env.BAFFLE_DISABLE_SPECULATIVE = savedNoSpec;
  });

  it('infers Modal container phases, extracts tqdm/NVMe sub-progress, and filters Python 3.16 asyncio warnings', () => {
    expect(shouldUseModalTui({ stdout: { isTTY: true }, stdin: { isTTY: true } })).toBe(true);
    expect(shouldUseModalTui({ stdout: { isTTY: true }, stdin: { isTTY: true }, json: true })).toBe(false);
    expect(shouldUseModalTui({ stdout: { isTTY: true }, stdin: { isTTY: true }, noTui: true })).toBe(false);
    expect(shouldUseModalTui({ stdout: { isTTY: false }, stdin: { isTTY: true } })).toBe(false);
    expect(formatElapsedClock(125)).toBe('2:05');
    expect(renderProgressBar(5, 10, 10)).toBe('█████░░░░░');

    const store = createModalFlowStore({ mode: 'eval', title: 'Test Eval' });
    store.pushLog("DeprecationWarning: 'asyncio.WindowsSelectorEventLoopPolicy' is deprecated");
    expect(store.getState().logs).toHaveLength(0);

    store.pushLog('BAFFLE_MODAL_APP_ID ap-KszyiEgdRbnO3cIsGcKpKc');
    store.pushLog('[baffle-modal] Staging checkpoint -> local NVMe: 53.1/120.7 GiB (44%, 5.31 GiB/s)...');
    expect(store.getState().appId).toBe('ap-KszyiEgdRbnO3cIsGcKpKc');
    expect(store.getState().phase).toBe('staging weights to local NVMe');
    expect(store.getState().subProgress?.label).toContain('53.1/120.7 GiB @ 5.31 GiB/s');

    expect(
      inferModalPhase(['Capturing CUDA graphs (PIECEWISE):  50%|█████     | 27/54 [00:09<00:04, 5.61it/s]']),
    ).toBe('capturing CUDA graphs');
    expect(
      extractSubProgress(['Capturing CUDA graphs (PIECEWISE):  50%|█████     | 27/54 [00:09<00:04, 5.61it/s]']),
    ).toEqual({
      done: 27,
      total: 54,
      label: 'Capturing CUDA graphs (PIECEWISE) 27/54',
    });

    // Regression guard (`[paste #3]`): `forge rollout` / `forge distill` MUST stay in `'sampling batch completions'`
    // with live prompt + throughput sub-progress even after 80 periodic vLLM `Engine 000:` lines scroll boot logs out!
    const rolloutStore = createModalFlowStore({ mode: 'job', title: 'Rollout RFT' });
    rolloutStore.pushLog(
      "[baffle-distill] ✓ 'meta-models/Muse-Glimmer-1.5-30B' ready in 91.2s — running 240 prompts × 4 sample(s) @ concurrency=48",
    );
    rolloutStore.pushLog(
      '[baffle-distill] [meta-models/Muse-Glimmer-1.5-30B] 35/240 prompts complete (35/240 total, 412.6 out tok/s)',
    );
    for (let k = 0; k < 15; k++) {
      rolloutStore.pushLog(
        `(APIServer pid=15) INFO 12-22 15:30:14 [loggers.py:347] Engine 000: Avg prompt throughput: 0.0 tokens/s, Avg generation throughput: 510.9 tokens/s, Running: 5 reqs, Waiting: 0 reqs, Finished: 0 reqs`,
      );
    }
    expect(rolloutStore.getState().phase).toBe('sampling batch completions');
    expect(rolloutStore.getState().subProgress).toMatchObject({
      done: 35,
      total: 240,
    });
    expect(rolloutStore.getState().subProgress?.label).toContain('35/240 prompts · 510.9 tok/s (5 active)');

    // Even if 85+ pure `Engine 000:` lines fill the entire 80-line buffer, phase NEVER regresses to `'allocating Modal container'`!
    for (let k = 0; k < 85; k++) {
      rolloutStore.pushLog(
        `(APIServer pid=15) INFO 12-22 15:40:14 [loggers.py:347] Engine 000: Avg prompt throughput: 0.0 tokens/s, Avg generation throughput: 404.9 tokens/s, Running: 5 reqs, Waiting: 0 reqs, Finished: 0 reqs`,
      );
    }
    expect(rolloutStore.getState().phase).toBe('sampling batch completions');
    expect(rolloutStore.getState().subProgress?.label).toContain('404.9 tok/s (5 active)');

    // Regression guard (`[paste #4]`): `_unwrap_text_tokenizer` unwraps VLM `MuseGlimmerProcessor` into its inner
    // `PreTrainedTokenizerBase` so `convert_tokens_to_ids`, `len(tokenizer)`, `SFTTrainer`, and `train_on_responses_only` succeed!
    const pyProcCheck = spawnSync(
      resolvePythonBin(),
      [
        '-c',
        [
          'import ast, pathlib',
          'src = pathlib.Path("baffle_modal/forge_trainer.py").read_text(encoding="utf-8")',
          'tree = ast.parse(src, filename="forge_trainer.py")',
          'ns = {"Any": object}',
          'for node in tree.body:',
          '    if isinstance(node, ast.FunctionDef) and node.name == "_unwrap_text_tokenizer":',
          '        exec(compile(ast.Module(body=[node], type_ignores=[]), "forge_trainer.py", "exec"), ns)',
          'unwrap = ns["_unwrap_text_tokenizer"]',
          'class FakeInnerTok:',
          '    def convert_tokens_to_ids(self, t): return 200008',
          '    def __len__(self): return 202048',
          'class FakeMuseGlimmerProcessor:',
          '    def __init__(self): self.tokenizer = FakeInnerTok()',
          'proc = FakeMuseGlimmerProcessor()',
          'tok, raw_p = unwrap(proc)',
          'assert isinstance(tok, FakeInnerTok) and raw_p is proc',
          'assert tok.convert_tokens_to_ids("<|eot|>") == 200008 and len(tok) == 202048',
          'tok2, raw_p2 = unwrap(tok)',
          'assert tok2 is tok and raw_p2 is None',
          'print("UNWRAP_VLM_PROCESSOR_OK")',
        ].join('\n'),
      ],
      { cwd: REPO_ROOT, encoding: 'utf8', windowsHide: true },
    );
    expect(pyProcCheck.status, pyProcCheck.stderr || pyProcCheck.stdout).toBe(0);
    expect(pyProcCheck.stdout).toContain('UNWRAP_VLM_PROCESSOR_OK');
  });

  it('renders clean Ink TUI panes across eval (with live task stream & lineage sweep), bench, dflash, and bridge modes', () => {
    // 1. Eval + Multi-Snapshot Lineage Sweep Mode
    const evalStore = createModalFlowStore({
      mode: 'eval',
      title: 'Baffle Forge Lineage Sweep [A1/extended]',
      subtitle: '10 snapshots',
      gpu: '1xb300',
      model: 'ripple-65b-preview',
      lora: 'ripple65b_instruct_tx_64k_v5',
      ctxLen: 65536,
      specLabel: 'off',
      targetIndex: 2,
      targetTotal: 10,
      taskDone: 1,
      taskTotal: 30,
      activeTask: {
        id: 'davai-code-mode-bulk-refactor:think',
        index: 2,
        total: 30,
        bucketTokens: 16384,
        ttftMs: 142,
        tokPerSec: 43.2,
        thinkingChars: 512,
        textChars: 190,
        preview: '{"ops":[{"op":"tx","description":"rename across src","code":"@1"}]}',
      },
      taskRows: [
        {
          id: 'edit-sentinel-config:think',
          bucketTokens: 4096,
          requireOps: true,
          validProtocol: true,
          emittedOps: true,
          payloadOk: true,
          replaceExactOk: true,
          sentinelOk: true,
          cotLeak: false,
          reward: 1.1,
          ttftMs: 180,
          tokPerSec: 43.1,
          reasons: [],
        },
      ],
      completedTargets: [
        {
          label: '08_instruct_tx_64k_v4',
          rep: {
            protocolPassAt1: 100,
            thinkingPassAt1: 100,
            nonThinkingPassAt1: 100,
            payloadDisciplineRate: 96.2,
            uniqueReplaceHitRate: 80.8,
            sentinelPreservationRate: 92.3,
            meanReward: 1.023,
            rows: [{ tokPerSec: 42.9 }],
          },
        },
      ],
    });
    evalStore.pushLog('[baffle-modal] Serving merged fine-tuned checkpoint from /tmp/model_nvme');
    const evalText = renderInkSnapshot(React.createElement(ModalFlowPane, { store: evalStore }));
    expect(evalText).toContain('Baffle Forge Lineage Sweep [A1/extended]');
    expect(evalText).toContain('davai-code-mode-bulk-refactor:think');
    expect(evalText).toContain('08_instruct_tx_64k_v4');
    expect(evalText).toContain('Lineage Sweep Trend (1/10 completed)');

    // 2. Bench Mode
    const benchStore = createModalFlowStore({
      mode: 'bench',
      title: 'Baffle Forge Multi-Model Benchmark',
      benchIndex: 1,
      benchTotal: 2,
      model: 'BAAI/AREX-2',
      gpu: '1xb200',
      benchRows: [
        {
          model: 'BAAI/AREX-2',
          gpu: '1xb200',
          instantiated: true,
          spinupTotalMs: 74200,
          headline: { ttftMs: 112, decodeTokPerSec: 88.4, outTokens: 512, tokensEstimated: false },
        },
      ],
    });
    const benchText = renderInkSnapshot(React.createElement(ModalFlowPane, { store: benchStore }));
    expect(benchText).toContain('Baffle Forge Multi-Model Benchmark');
    expect(benchText).toContain('88.4 t/s');

    // 3. DFlash2 Mode
    const dfStore = createModalFlowStore({
      mode: 'dflash',
      title: 'Baffle Forge DFlash2 (k=16) Alignment',
      gpu: '1xb300',
      model: 'ricursiveAI/Ripple-65B-Preview',
      lora: 'ripple65b_instruct_tx_64k_v5',
      ctxLen: 1048576,
      dflashTicks: [
        { step: 10, total_steps: 200, loss: 0.91, loss_ema: 0.93, grad_norm: 1.2, lr: 2e-5, step_ms: 820, vram_gib: 151.4 },
      ],
    });
    const dfText = renderInkSnapshot(React.createElement(ModalFlowPane, { store: dfStore }));
    expect(dfText).toContain('KL+Feat');
    expect(dfText).toContain('10/200');

    // 4. Headless Bridge Job Mode
    const jobStore = createModalFlowStore({
      mode: 'job',
      status: 'ready',
      title: 'Baffle E2EE Modal Bridge',
      phase: 'serving E2EE OpenAI /v1 (94.2s boot)',
      bridgeUrl: 'http://127.0.0.1:8090/v1',
      hw: { vramUsedGiB: 194.2, kvUsagePct: 4.5, prefixHitPct: 62.1, specAcceptRate: 68.4, specMeanAcceptLen: 8.2 },
    });
    const jobText = renderInkSnapshot(React.createElement(ModalFlowPane, { store: jobStore }));
    expect(jobText).toContain('http://127.0.0.1:8090/v1');
    expect(jobText).toContain('Spec 68.4%');
  });

  it('emits live task-start / task-stream / task-done events from runForgeEval and formats lineage sweep deltas', async () => {
    const events = [];
    const mockAdapter = {
      name: 'modal-e2ee(1xb300)',
      model: 'ricursiveAI/Ripple-65B-Preview',
      async *send({ messages }) {
        const prompt = messages.map((m) => m.content[0].text).join('\n');
        yield { t: 'thinking', delta: 'Checking target lines...' };
        if (prompt.includes('src/client.js')) {
          yield {
            t: 'text',
            delta:
              '```bf_ops\n{"ops":[{"op":"replace","path":"src/client.js","old":"@1","new":"@2"}]}\n--baffle:1--\nexport const endpoint = "https://old.example/api";\nexport const apiKey = "TODO";\n--baffle:end--\n--baffle:2--\nexport const endpoint = "@sym:URL_01";\nexport const apiKey = "@vault:aws/prod_key";\n--baffle:end--\n```',
          };
        } else if (prompt.includes('src/billing.js')) {
          yield {
            t: 'text',
            delta:
              '```bf_ops\n{"ops":[{"op":"replace","path":"src/billing.js","old":"return id;","new":"@1"}]}\n--baffle:1--\nconst acct = "@sym:ACCT_01";\nconst header = `Invoice ${id}`;\nreturn `${header}\\nAccount: ${acct}`;\n--baffle:end--\n```',
          };
        } else {
          yield {
            t: 'text',
            delta:
              '```bf_ops\n{"ops":[{"op":"replace","path":"src/notify.js","old":"return null;","new":"return \\"@sym:EMAIL_01\\";"}]}\n```',
          };
        }
        yield { t: 'usage', out: 42 };
      },
    };

    const rep = await runForgeEval({
      adapter: mockAdapter,
      arm: 'A1',
      suite: 'core',
      onProgress: (ev) => events.push(ev.type),
    });
    expect(rep.protocolPassAt1).toBe(100);
    expect(events[0]).toBe('suite-start');
    expect(events).toContain('task-start');
    expect(events).toContain('task-stream');
    expect(events.filter((t) => t === 'task-done')).toHaveLength(3);

    expect(resolveEvalSweepTargets({ sweep: 'all' })).toHaveLength(RIPPLE65B_LINEAGE_SWEEP.length);
    expect(resolveEvalSweepTargets({ sweep: 'instruct' })).toHaveLength(10);
    expect(
      resolveEvalSweepTargets({
        model: 'ripple-65b-preview',
        loras: 'base,ripple-65b-base:ripple65b_bf_ops_v1,ripple65b_instruct_tx_64k_v4',
      }),
    ).toEqual([
      { label: '01_base', model: 'ripple-65b-preview', lora: 'base' },
      { label: '02_ripple65b_bf_ops_v1', model: 'ripple-65b-base', lora: 'ripple65b_bf_ops_v1' },
      { label: '03_ripple65b_instruct_tx_64k_v4', model: 'ripple-65b-preview', lora: 'ripple65b_instruct_tx_64k_v4' },
    ]);

    const table = formatForgeEvalSweepTable([
      { label: '08_v4', rep: { ...rep, meanReward: 1.023, thinkingPassAt1: 100, nonThinkingPassAt1: 100 } },
      { label: '09_v5', rep: { ...rep, meanReward: 1.007, thinkingPassAt1: 93.3, nonThinkingPassAt1: 93.3 } },
    ]);
    expect(table).toContain('BAFFLE FORGE LINEAGE SWEEP TREND');
    expect(table).toContain('-0.016');
  });

  it('forwards --ctx and --no-spec across parseBaffleArgs -> createBaffleSession -> ModalEphemeralManager -> ephemeral_vllm.py', async () => {
    const tmp = makeTmpDir();
    try {
      const argsLog = path.join(tmp, 'spawn_args.json');
      const fakeWorker = path.join(tmp, 'fake_worker.mjs');
      fs.writeFileSync(
        fakeWorker,
        `import fs from 'node:fs';
const argv = process.argv.slice(2);
fs.writeFileSync(${JSON.stringify(argsLog)}, JSON.stringify(argv));
const mIdx = argv.indexOf('--max-model-len');
const maxLen = mIdx !== -1 ? Number(argv[mIdx + 1]) : 1048576;
const noSpec = argv.includes('--disable-speculative');
process.stdout.write('BAFFLE_MODAL_READY ' + JSON.stringify({
  url: 'http://127.0.0.1:9',
  pubkey: Buffer.alloc(32, 3).toString('base64'),
  model: 'ricursiveAI/Ripple-65B-Preview',
  lora: 'ripple65b_instruct_tx_64k_v5',
  servingMerged: true,
  speculative: noSpec ? null : 'dflash(k=16)',
  maxModelLen: maxLen,
  tp: 1,
  cachedOffline: true,
  hfCacheMs: 5,
  vllmInitMs: 10,
}) + '\\n');
setTimeout(() => {}, 5000);
`,
      );

      const parsed = parseBaffleArgs([
        '--extended',
        '--eval-both-cot',
        '--no-spec',
        '--ctx',
        '64k',
        '--modal',
        '1xb300',
        '-m',
        'ripple-65b-preview',
        '--lora',
        'ripple65b_instruct_tx_64k_v5',
      ]);
      expect(parsed.maxModelLen).toBe(65536);
      expect(parsed.noSpec).toBe(true);
      expect(parsed.overrides.BAFFLE_MAX_MODEL_LEN).toBe('65536');
      expect(parsed.overrides.BAFFLE_DISABLE_SPECULATIVE).toBe('1');

      const sess = await createBaffleSession({
        cwd: tmp,
        fastForTests: true,
        overrides: { ...parsed.overrides, BAFFLE_HOME: path.join(tmp, 'bf-home') },
      });
      expect(sess.modalManager.configuredMaxModelLen).toBe(65536);
      expect(sess.modalManager.disableSpeculative).toBe(true);
      await sess.teardown('test');

      const mgr = new ModalEphemeralManager({
        defaultModel: 'ripple-65b-preview',
        defaultGpu: '1xb300',
        modalCommand: process.execPath,
        modalArgsPrefix: [fakeWorker],
      });
      mgr.configuredMaxModelLen = parsed.maxModelLen;
      mgr.disableSpeculative = parsed.noSpec;
      const st = await mgr.spawn({
        gpu: '1xb300',
        model: 'ripple-65b-preview',
        lora: 'ripple65b_instruct_tx_64k_v5',
      });
      const recordedArgv = JSON.parse(fs.readFileSync(argsLog, 'utf8'));
      expect(recordedArgv).toContain('--disable-speculative');
      expect(recordedArgv[recordedArgv.indexOf('--max-model-len') + 1]).toBe('65536');
      expect(st.maxModelLen).toBe(65536);
      expect(st.speculative).toBeNull();
      await mgr.kill();
    } finally {
      fs.rmSync(tmp, { recursive: true, force: true });
    }

    // Verify Python `ephemeral_vllm.py` wires `disable_speculative` into `main` AND all 3 remote GPU functions!
    const pyCheck = spawnSync(
      resolvePythonBin(),
      [
        '-c',
        [
          'import ast, pathlib',
          'tree = ast.parse(pathlib.Path("baffle_modal/ephemeral_vllm.py").read_text(encoding="utf-8"))',
          'fn_args = {',
          '    node.name: [a.arg for a in node.args.args]',
          '    for node in tree.body',
          '    if isinstance(node, ast.FunctionDef)',
          '}',
          'for name in ("main", "_run_ephemeral_worker_impl", "run_ephemeral_worker", "run_ephemeral_worker_nightly", "run_ephemeral_worker_ergo"):',
          '    assert name in fn_args and "disable_speculative" in fn_args[name], f"{name} missing disable_speculative: {fn_args.get(name)}"',
          'print("DISABLE_SPEC_PARITY_OK")',
        ].join('\n'),
      ],
      { cwd: REPO_ROOT, encoding: 'utf8', windowsHide: true },
    );
    expect(pyCheck.status, pyCheck.stderr || pyCheck.stdout).toBe(0);
    expect(pyCheck.stdout).toContain('DISABLE_SPEC_PARITY_OK');
  });

  it('wires DeepSeek-V4.1-Flash-1214 across JS/Python aliases, teacher pools, calibrated temp=0.2/top_p=0.95 defaults, XML bad_words, and Jinja template kwargs', async () => {
    const { resolveHfModelId, getModelSpec } = await import('../src/baffle/model_specs.js');
    const { SOVEREIGN_TEACHER_POOLS } = await import('../src/forge/distill.js');

    expect(resolveHfModelId('deepseek-v4.1-flash')).toBe('deepseek-ai/DeepSeek-V4.1-Flash-1214');
    expect(resolveHfModelId('deepseek-flash')).toBe('deepseek-ai/DeepSeek-V4.1-Flash-1214');
    expect(resolveHfModelId('deepseek-v4.1-flash-1214')).toBe('deepseek-ai/DeepSeek-V4.1-Flash-1214');
    // Legacy 1017 pin remains explicitly addressable
    expect(resolveHfModelId('deepseek-v4.1-flash-1017')).toBe('deepseek-ai/DeepSeek-V4.1-Flash-1017');

    const dsSpec = getModelSpec('deepseek-v4.1-flash');
    expect(dsSpec.defaultTemperature).toBe(0.2);
    expect(dsSpec.defaultTopP).toBe(0.95);
    expect(dsSpec.supportsEnableThinking).toBe(true);
    expect(dsSpec.supportsReasoningEffort).toBe(true);
    expect(dsSpec.promptPrefillsThink).toBe(true);

    expect(SOVEREIGN_TEACHER_POOLS.deepseek[0].model).toBe('deepseek-ai/DeepSeek-V4.1-Flash-1214');
    expect(SOVEREIGN_TEACHER_POOLS.diverse[0].model).toBe('deepseek-ai/DeepSeek-V4.1-Flash-1214');

    const pyDs = spawnSync(
      resolvePythonBin(),
      [
        '-c',
        [
          'from baffle_modal.model_specs import resolve_model_repo, get_model_family_spec',
          'from baffle_modal.vllm_runtime import build_vllm_chat_payload, build_vllm_serve_cmd',
          'assert resolve_model_repo("deepseek-v4.1-flash") == "deepseek-ai/DeepSeek-V4.1-Flash-1214"',
          'assert resolve_model_repo("deepseek-flash") == "deepseek-ai/DeepSeek-V4.1-Flash-1214"',
          'assert resolve_model_repo("deepseek-v4.1-flash-1017") == "deepseek-ai/DeepSeek-V4.1-Flash-1017"',
          'sp = get_model_family_spec("deepseek-v4.1-flash")',
          'assert sp.default_temperature == 0.2 and sp.default_top_p == 0.95',
          'assert sp.supports_reasoning_effort_kwarg and sp.supports_enable_thinking_kwarg',
          'ds_cmd = build_vllm_serve_cmd(local_model_dir="/tmp/ds", model_repo="deepseek-ai/DeepSeek-V4.1-Flash-1214", family_spec=sp, tp_size=4, ctx_len=65536, write_template_file=False)',
          'assert "--generation-config" in ds_cmd and "vllm" in ds_cmd, ds_cmd',
          'p_low = build_vllm_chat_payload(',
          '    model="deepseek-ai/DeepSeek-V4.1-Flash-1214",',
          '    messages=[{"role": "user", "content": "Batch reads"}],',
          '    family_spec=sp,',
          '    reasoning_effort="low",',
          '    chat_template_kwargs={"enable_ops": True, "enable_tx": True},',
          ')',
          'assert p_low["temperature"] == 0.2 and p_low["top_p"] == 0.95, p_low',
          'assert p_low["chat_template_kwargs"] == {"reasoning_effort": "low"}, p_low',
          'for bw in ("<｜DSML｜", "<da_ops>", "</da_ops>", "<bf_ops>", "</bf_ops>"):',
          '    assert bw in p_low["bad_words"], (bw, p_low["bad_words"])',
          'p_num = build_vllm_chat_payload(',
          '    model="deepseek-ai/DeepSeek-V4.1-Flash-1214",',
          '    messages=[{"role": "user", "content": "Quick check"}],',
          '    family_spec=sp,',
          '    reasoning_effort="35",',
          '    chat_template_kwargs={"enable_thinking": False, "drop_thinking": False},',
          ')',
          'assert p_num["chat_template_kwargs"] == {"reasoning_effort": 35, "enable_thinking": False, "drop_thinking": False}, p_num',
          '# Asymmetric DeepSeek-V4.1 continuation uses reasoning_content + wo_eos=True (zero duplicate <think>!)',
          'p_cont = build_vllm_chat_payload(',
          '    model="deepseek-ai/DeepSeek-V4.1-Flash-1214",',
          '    messages=[{"role": "user", "content": "Fix parser"}],',
          '    family_spec=sp,',
          '    reasoning_effort="25",',
          '    chat_template_kwargs={"prefill_thinking": "Plan step 1", "prefill_assistant": "```bf_ops\\n"},',
          ')',
          'assert p_cont["continue_final_message"] is True and p_cont["add_generation_prompt"] is False',
          'assert p_cont["messages"][-1] == {"role": "assistant", "reasoning_content": "Plan step 1", "content": "```bf_ops\\n", "wo_eos": True}, p_cont["messages"][-1]',
          '# Prompt cache key distinguishes reasoning_effort, temperature, allow_dsml, and reasoning_content',
          'from baffle_modal.forge_distill import _prompt_cache_key',
          'k_low = _prompt_cache_key("deepseek-ai/DeepSeek-V4.1-Flash-1214", 1, [{"role":"user","content":"hi"}], reasoning_effort="25", temperature=1.0)',
          'k_high = _prompt_cache_key("deepseek-ai/DeepSeek-V4.1-Flash-1214", 1, [{"role":"user","content":"hi"}], reasoning_effort="75", temperature=1.0)',
          'k_dsml = _prompt_cache_key("deepseek-ai/DeepSeek-V4.1-Flash-1214", 1, [{"role":"user","content":"hi"}], reasoning_effort="25", temperature=1.0, allow_dsml=True)',
          'assert len({k_low, k_high, k_dsml}) == 3',
          'print("DEEPSEEK_1214_PARITY_OK")',
        ].join('\n'),
      ],
      { cwd: REPO_ROOT, encoding: 'utf8', windowsHide: true },
    );
    expect(pyDs.status, pyDs.stderr || pyDs.stdout).toBe(0);
    expect(pyDs.stdout).toContain('DEEPSEEK_1214_PARITY_OK');

    // Verify DSML -> bf_ops/da_ops transpiler + distill/rollout/CLI experiment flags
    const {
      transpileDsmlToBfOps,
      parseForgeDistillArgs,
      parseForgeRolloutArgs,
      scoreDistillCandidate,
    } = await import('../src/forge/index.js');
    const { extractBfOps } = await import('../src/harness/parser.js');

    const rawDsml = [
      'Batching read and multi-line tx refactor now.',
      '<｜DSML｜ calls>',
      '<｜DSML｜ invoke name="read">',
      '<｜DSML｜ parameter name="path" string="true">src/a.js</｜DSML｜ parameter>',
      '<｜DSML｜ parameter name="lines" string="false">[1, 25]</｜DSML｜ parameter>',
      '</｜DSML｜ invoke>',
      '<｜DSML｜ invoke name="harness::tx">',
      '<｜DSML｜ parameter name="description" string="true">rename across src</｜DSML｜ parameter>',
      '<｜DSML｜ parameter name="code" string="true">const hits = fileset("src/**/*.js").containing("oldFn");\nhits.replaceAll("oldFn", "@sym:URL_01");\nreturn { count: hits.paths().length };</｜DSML｜ parameter>',
      '</｜DSML｜ invoke>',
      '</｜DSML｜ calls>',
    ].join('\n');

    const tr = transpileDsmlToBfOps(rawDsml, { dialect: 'da_ops' });
    expect(tr.transpiled).toBe(true);
    expect(tr.opsCount).toBe(2);
    expect(tr.text).toContain('--davai:1--');
    const parsedDsmlOps = extractBfOps(tr.text);
    expect(parsedDsmlOps.parseError).toBeNull();
    expect(parsedDsmlOps.ops[0]).toEqual({ op: 'read', path: 'src/a.js', lines: [1, 25] });
    expect(parsedDsmlOps.ops[1].op).toBe('tx');
    expect(parsedDsmlOps.ops[1].code).toContain('@sym:URL_01');

    const dsmlScored = scoreDistillCandidate(
      { text: rawDsml, thinking: 'Parallel read + tx in one turn.', finishReason: 'stop' },
      { mode: 'bf_ops', expectedSentinels: ['@sym:URL_01'], tags: ['code-mode', 'tx', 'dialect:da_ops'] },
    );
    expect(dsmlScored.valid).toBe(true);
    expect(dsmlScored.reason).toBe('ok_transpiled_dsml');

    const cliExp = parseBaffleArgs(['--effort', '25', '--temp', '1.0', '--keep-episode-cot']);
    expect(cliExp.overrides).toMatchObject({
      BAFFLE_REASONING_EFFORT: '25',
      BAFFLE_TEMPERATURE: '1.0',
      BAFFLE_KEEP_EPISODE_COT: 'true',
    });

    const distExp = parseForgeDistillArgs(['--teachers', 'deepseek_b200', '--effort', '25', '--temp', '1.0', '--allow-dsml']);
    expect(distExp).toMatchObject({ reasoningEffort: '25', temperature: 1.0, allowDsml: true });

    const rollExp = parseForgeRolloutArgs(['-m', 'deepseek-v4.1-flash-1214', '--base', '--effort', '25', '--allow-dsml']);
    expect(rollExp).toMatchObject({
      model: 'deepseek-ai/DeepSeek-V4.1-Flash-1214',
      temperature: 1.0,
      reasoningEffort: '25',
      allowDsml: true,
    });
  });

  it('recovers seamlessly in-turn when Modal tunnel drops ("terminated") mid-<think> and wires --think-budget + forge_trainer cache marker', async () => {
    const http = await import('node:http');
    const { generateX25519Keypair, openSealed, aeadEncrypt } = await import('../src/vault/secretbox.js');

    // 1. `--think-budget` flag wires through `parseBaffleArgs` -> `createBaffleSession`
    const parsedTb = parseBaffleArgs(['--think-budget', '2048', '--modal', '1xb300']);
    expect(parsedTb.thinkBudget).toBe('2048');
    const tmp = makeTmpDir();
    try {
      const s = await createBaffleSession({
        cwd: tmp,
        fastForTests: true,
        overrides: { ...parsedTb.overrides, BAFFLE_HOME: path.join(tmp, 'bf-home') },
      });
      expect(s.modalManager.thinkBudgetTokens).toBe(2048);
      await s.teardown('test');
    } finally {
      fs.rmSync(tmp, { recursive: true, force: true });
    }

    // 2. Simulate `[paste#2]` (`13,113ch` `<think>` socket drop -> `TypeError: terminated`):
    //    Pass 1 streams `<think>` chunks and abruptly destroys the TCP socket; `asProviderAdapter`
    //    auto-recovers on Pass 2 (`enable_thinking: false` + `prefill_thinking`) without crashing the sweep!
    const kp = await generateX25519Keypair();
    const seenReqs = [];
    const srv = http.createServer(async (req, res) => {
      const chunks = [];
      for await (const c of req) chunks.push(c);
      const sealed = JSON.parse(Buffer.concat(chunks).toString('utf8'));
      const plain = JSON.parse((await openSealed(sealed, kp.publicKey, kp.privateKey)).toString('utf8'));
      if (req.url === '/e2ee/abort') {
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end('{"ok":true}');
        return;
      }
      seenReqs.push(plain.chat_template_kwargs || {});
      const rk = Buffer.from(plain.replyKey, 'base64');
      res.writeHead(200, { 'content-type': 'application/x-ndjson' });
      const send = async (seq, obj) => {
        const box = await aeadEncrypt(JSON.stringify(obj), rk, `baffle-stream-seq:${seq}`);
        res.write(JSON.stringify({ seq, ...box }) + '\n');
      };
      if (seenReqs.length === 1) {
        await send(0, { t: 'thinking', delta: 'Checking if src/coupler.js exists before writing...' });
        // Abruptly reset socket mid-chunked response -> Node undici throws `TypeError: terminated`!
        setTimeout(() => res.socket?.destroy(), 15);
        return;
      }
      await send(0, {
        t: 'text',
        delta:
          '```bf_ops\n{"ops":[{"op":"replace","path":"src/notify.js","old":"return null;","new":"return \\"@sym:EMAIL_01\\";"}]}\n```',
      });
      await send(1, { t: 'usage', in: 120, out: 32 });
      await send(2, { t: 'stop', reason: 'end_turn' });
      res.end();
    });

    await new Promise((r) => srv.listen(0, '127.0.0.1', r));
    const port = srv.address().port;
    try {
      const mgr = new ModalEphemeralManager({
        defaultModel: 'ripple-65b-preview',
        defaultGpu: '1xb300',
      });
      mgr.attachEndpoint({
        url: `http://127.0.0.1:${port}`,
        pubkeyBase64: kp.publicKey.toString('base64'),
        model: 'ripple-65b-preview',
        gpu: '1xb300',
      });

      const rep = await runForgeEval({
        adapter: mgr.asProviderAdapter(),
        arm: 'A1',
        tasks: [
          {
            id: 'long-ctx-swa-edit',
            bucketTokens: 32768,
            requireOps: true,
            expectedSentinels: ['@sym:EMAIL_01'],
            files: { 'src/notify.js': 'export function getRecipient() {\n  return null;\n}\n' },
            prompt: 'Replace return null with "@sym:EMAIL_01" in src/notify.js.',
            _forceThinking: true,
          },
        ],
      });
      expect(seenReqs).toHaveLength(2);
      expect(seenReqs[1].enable_thinking).toBe(false);
      expect(seenReqs[1].prefill_thinking).toContain('Checking if src/coupler.js exists');
      expect(rep.protocolPassAt1).toBe(100);
    } finally {
      srv.close();
    }

    // 3. Verify `forge_trainer.py` imports `hashlib` at module scope and writes `.baffle_cached_<sha16>`
    const trainerSrc = fs.readFileSync(path.join(REPO_ROOT, 'baffle_modal', 'forge_trainer.py'), 'utf8');
    expect(trainerSrc).toMatch(/^import hashlib\b/m);
    expect(trainerSrc).toContain('.baffle_cached_');
  });
});