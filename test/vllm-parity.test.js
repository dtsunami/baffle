/**
 * Serve / Bench / Teacher vLLM Parity Regression Suite (`test/vllm-parity.test.js`).
 *
 * Guards all 8 parity invariants across `baffle_modal/vllm_runtime.py`, `ephemeral_vllm.py`,
 * `forge_distill.py`, `src/baffle/model_specs.js`, `src/baffle/modal_ephemeral.js`,
 * `src/forge/modelbench.js`, and `src/forge/distill.js` on CPU ($0 GPU spend).
 */
import { describe, it, expect } from 'vitest';
import { spawnSync } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { getModelSpec, resolveHfModelId } from '../src/baffle/model_specs.js';
import { ModalEphemeralManager } from '../src/baffle/modal_ephemeral.js';
import { generateX25519Keypair, openSealed, aeadEncrypt } from '../src/vault/secretbox.js';
import { measureDecode, parseBenchArgs, BENCH_PROMPTS } from '../src/forge/modelbench.js';
import {
  isAlreadyStagedSeed,
  selectSeedsFromFileSync,
  perturbSeedPrompt,
  scoreDistillCandidate,
  rankDistillCandidates,
  validateDatasetRecord,
  parseForgeDistillArgs,
  formatForgeDistillDryRun,
  ForgeDistillController,
} from '../src/forge/distill.js';
import { parseForgeTrainArgs } from '../src/forge/client.js';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(HERE, '..');

function resolveTestPython() {
  const venvPy =
    process.platform === 'win32'
      ? path.join(REPO_ROOT, '.venv', 'Scripts', 'python.exe')
      : path.join(REPO_ROOT, '.venv', 'bin', 'python');
  return fs.existsSync(venvPy) ? venvPy : process.platform === 'win32' ? 'python' : 'python3';
}

describe('Python vllm_runtime.py + ephemeral_vllm.py + forge_distill.py parity', () => {
  it('routes worker variants, builds Ergo/Ripple/Inkling/AREX commands, prepares CUDA env safely, and clamps HTTP 400', () => {
    const pyBin = resolveTestPython();
    const probe = spawnSync(
      pyBin,
      [
        '-c',
        [
          'import ast, pathlib, sys, tempfile',
          'sys.path.insert(0, ".")',
          'for f in ("baffle_modal/vllm_runtime.py", "baffle_modal/ephemeral_vllm.py", "baffle_modal/forge_distill.py", "baffle_modal/model_specs.py"):',
          '    src = pathlib.Path(f).read_text(encoding="utf-8")',
          '    ast.parse(src, filename=f)',
          '',
          '# AST invariant: both ephemeral_vllm.py and forge_distill.py import & call select_worker_variant + build_vllm_serve_cmd',
          'for f in ("baffle_modal/ephemeral_vllm.py", "baffle_modal/forge_distill.py"):',
          '    txt = pathlib.Path(f).read_text(encoding="utf-8")',
          '    assert "select_worker_variant(" in txt, f"{f} must dispatch via select_worker_variant"',
          '    assert "build_vllm_serve_cmd(" in txt, f"{f} must build vLLM args via build_vllm_serve_cmd"',
          '    assert "boot_vllm_and_wait_healthy(" in txt, f"{f} must boot vLLM via boot_vllm_and_wait_healthy"',
          '    assert "build_vllm_chat_payload(" in txt, f"{f} must construct payloads via build_vllm_chat_payload"',
          '',
          'from baffle_modal.model_specs import resolve_model_repo, get_model_family_spec',
          'from baffle_modal.vllm_runtime import (',
          '    select_worker_variant,',
          '    prepare_vllm_env,',
          '    compute_effective_ctx_and_offload,',
          '    build_vllm_serve_cmd,',
          '    build_vllm_chat_payload,',
          '    clamp_max_tokens_from_400,',
          ')',
          '',
          '# 1. Alias + worker variant routing parity across all 5 canonical families',
          'assert resolve_model_repo("ergo") == "Amazon-FMR/Ergo"',
          'assert select_worker_variant(get_model_family_spec("ergo")) == "ergo"',
          'assert select_worker_variant(get_model_family_spec("arex-2")) == "nightly"',
          'assert select_worker_variant(get_model_family_spec("inkling-2-mini")) == "nightly"',
          'assert select_worker_variant(get_model_family_spec("ripple-65b")) == "nightly"',
          'assert select_worker_variant(get_model_family_spec("deepseek-v4.1-flash")) == "stable"',
          '',
          '# 2. Modal >=1.0 container mount + 3-variant exposure on both ephemeral_vllm and forge_distill',
          'from baffle_modal import ephemeral_vllm, forge_distill, forge_trainer',
          'for fn_name in ("run_vllm_batch_teacher", "run_vllm_batch_teacher_nightly", "run_vllm_batch_teacher_ergo"):',
          '    assert hasattr(forge_distill, fn_name), f"forge_distill missing {fn_name}"',
          'for fn_name in ("run_ephemeral_worker", "run_ephemeral_worker_nightly", "run_ephemeral_worker_ergo"):',
          '    assert hasattr(ephemeral_vllm, fn_name), f"ephemeral_vllm missing {fn_name}"',
          'all_imgs = [',
          '    ("ephemeral_vllm.cache_image", ephemeral_vllm.cache_image),',
          '    ("ephemeral_vllm.image", ephemeral_vllm.image),',
          '    ("ephemeral_vllm.vllm_nightly_image", ephemeral_vllm.vllm_nightly_image),',
          '    ("ephemeral_vllm.ergo_image", ephemeral_vllm.ergo_image),',
          '    ("forge_distill.seed_image", forge_distill.seed_image),',
          '    ("forge_trainer.cache_image", forge_trainer.cache_image),',
          '    ("forge_trainer.train_image", forge_trainer.train_image),',
          ']',
          'for label, img in all_imgs:',
          '    assert "local files" in repr(img), f"{label} missing add_local_python_source(\'baffle_modal\'): {img!r}"',
          '',
          '# 3. CUDA env prep: NEVER calls setup_cuda_fn on ergo or nightly variants!',
          'calls = []',
          'def fake_cuda():',
          '    calls.append(1)',
          '    return (pathlib.Path("/usr/local/cuda-13.0"), ["/usr/local/cuda-13.0/lib64"], ["/usr/local/cuda-13.0/bin"])',
          'missing_nvcc = pathlib.Path("/nonexistent/nvcc_test_bin")',
          'env_ergo = prepare_vllm_env(get_model_family_spec("ergo"), fake_cuda, base_env={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}, nvcc_path=missing_nvcc)',
          'assert calls == [] and "PYTORCH_CUDA_ALLOC_CONF" not in env_ergo and env_ergo.get("VLLM_USE_RUST_FRONTEND") == "1"',
          'env_nightly = prepare_vllm_env(get_model_family_spec("arex-2"), fake_cuda, base_env={}, nvcc_path=missing_nvcc)',
          'assert calls == []',
          'env_stable = prepare_vllm_env(get_model_family_spec("deepseek-v4.1-flash"), fake_cuda, base_env={}, nvcc_path=missing_nvcc)',
          'assert len(calls) == 1 and env_stable.get("CUDA_HOME") == str(pathlib.Path("/usr/local/cuda-13.0"))',
          '',
          '# 4. Ergo serve command parity (TP=4, both interactive & batch modes)',
          'from baffle_modal.vllm_runtime import resolve_reasoning_parser',
          'ergo_sp = get_model_family_spec("Amazon-FMR/Ergo")',
          'assert resolve_reasoning_parser(ergo_sp) == "ergo", "Ergo MUST pass --reasoning-parser ergo so <ctrl1>...<ctrl2> CoT is split into reasoning_content!"',
          'ctx_ergo, offload_ergo = compute_effective_ctx_and_offload("Amazon-FMR/Ergo", ergo_sp, 720, requested_ctx=0)',
          'assert ctx_ergo == 65536 and offload_ergo == 0',
          'for mode in ("interactive", "batch"):',
          '    cmd = build_vllm_serve_cmd(',
          '        local_model_dir="/cache/hf/ergo",',
          '        model_repo="Amazon-FMR/Ergo",',
          '        family_spec=ergo_sp,',
          '        tp_size=4,',
          '        ctx_len=ctx_ergo,',
          '        mode=mode,',
          '        chosen_reasoning_parser=resolve_reasoning_parser(ergo_sp),',
          '        write_template_file=False,',
          '    )',
          '    assert "--enable-expert-parallel" in cmd, f"missing --enable-expert-parallel in {mode}"',
          '    assert "--generation-config" in cmd, f"missing --generation-config vllm in {mode}"',
          '    assert "--reasoning-parser" in cmd and cmd[cmd.index("--reasoning-parser") + 1] == "ergo", f"missing --reasoning-parser ergo in {mode}"',
          '    assert "--enable-auto-tool-choice" in cmd, f"vllm-rs unified ergo parser requires --enable-auto-tool-choice in {mode}"',
          '    assert "--tool-call-parser" in cmd and cmd[cmd.index("--tool-call-parser") + 1] == "ergo", f"vllm-rs unified ergo parser requires --tool-call-parser ergo in {mode}"',
          '    assert "--gpu-memory-utilization" not in cmd, f"--gpu-memory-utilization must be omitted for Ergo in {mode}"',
          '    assert "--chat-template" not in cmd, f"Sovereign ChatML must NOT be injected on Ergo in {mode}"',
          '',
          '# 4b. Train-time CoT projection (_apply_cot_mode_to_messages) & Volume reply-cache rules',
          'from baffle_modal.forge_trainer import _apply_cot_mode_to_messages, _apply_cot_mode_to_dpo_row',
          'from baffle_modal.forge_distill import _prompt_cache_key, _is_cacheable_candidates',
          'sample_msgs = [',
          '    {"role": "user", "content": "q1"},',
          '    {"role": "assistant", "content": "a1", "reasoning_content": "old cot"},',
          '    {"role": "user", "content": "q2"},',
          '    {"role": "assistant", "content": "final answer", "reasoning_content": "step-by-step CoT"},',
          ']',
          'stripped_msgs = _apply_cot_mode_to_messages(sample_msgs, "strip")',
          'assert stripped_msgs[-1]["content"] == "final answer" and "reasoning_content" not in stripped_msgs[-1]',
          'kept_msgs = _apply_cot_mode_to_messages(sample_msgs, "keep")',
          'assert kept_msgs[1]["content"] == "a1", "historical CoT must stay stripped for KV hygiene"',
          'assert kept_msgs[-1]["content"] == "<think>\\nstep-by-step CoT\\n</think>\\nfinal answer"',
          'p_dpo, c_keep, _ = _apply_cot_mode_to_dpo_row({"prompt": sample_msgs[:3], "chosen": "ok", "chosenReasoning": "cot!", "rejected": "bad"}, "keep")',
          'assert c_keep == "<think>\\ncot!\\n</think>\\nok"',
          '_, c_strip, _ = _apply_cot_mode_to_dpo_row({"prompt": sample_msgs[:3], "chosen": "<think>\\ncot!\\n</think>\\nok", "rejected": "bad"}, "strip")',
          'assert c_strip == "ok"',
          'assert _is_cacheable_candidates([{"model": "ergo", "text": "hi", "thinking": "cot", "finishReason": "stop"}], 1) is True',
          'assert _is_cacheable_candidates([{"model": "ergo", "text": "", "thinking": "", "finishReason": "http_500:err"}], 1) is False',
          'assert _prompt_cache_key("Amazon-FMR/Ergo", 1, [{"role": "user", "content": "x"}]) == _prompt_cache_key("Amazon-FMR/Ergo", 1, [{"role": "user", "content": "x"}])',
          '# Guard against Python str.splitlines() splitting JSONL on U+2028 / U+2029 / U+0085 inside JS JSON.stringify strings!',
          'import gzip',
          'from baffle_modal.forge_trainer import _unpack_jsonl_arg',
          'tricky_jsonl = \'{"seedId":"u1","messages":[{"role":"user","content":"a\' + chr(0x2028) + \'b\' + chr(0x2029) + \'c\' + chr(0x85) + \'d"}]}\\n\'',
          'assert len(_unpack_jsonl_arg(gzip.compress(tricky_jsonl.encode("utf-8")))) == 1',
          'for jf in ("baffle_modal/forge_distill.py", "baffle_modal/forge_trainer.py"):',
          '    tree = ast.parse(pathlib.Path(jf).read_text(encoding="utf-8"), filename=jf)',
          '    bad_calls = [n for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr == "splitlines"]',
          '    assert not bad_calls, f"{jf} must use .split(\'\\\\n\') not .splitlines() on JSONL!"',
          '',
          '# Ripple-65B Base MUST inject Sovereign ChatML + --trust-remote-code + long-ctx overrides in BOTH modes',
          'from baffle_modal.vllm_runtime import summarize_vllm_fatal_tail, resolve_cached_model_dir',
          'rip_sp = get_model_family_spec("ripple-65b")',
          'rip_env = prepare_vllm_env(rip_sp, fake_cuda, base_env={}, nvcc_path=missing_nvcc)',
          'assert rip_env.get("VLLM_ALLOW_LONG_MAX_MODEL_LEN") == "1"',
          'assert rip_sp.direct_reasoning_parser is None, "Ripple must use in-band ThinkTagStreamSplitter (base vocab lacks <think>)"',
          'for mode in ("interactive", "batch"):',
          '    rcmd = build_vllm_serve_cmd(',
          '        local_model_dir="/cache/hf/ripple",',
          '        model_repo="ricursiveAI/Ripple-65B-Base-Preview",',
          '        family_spec=rip_sp,',
          '        tp_size=2,',
          '        ctx_len=65536,',
          '        mode=mode,',
          '        write_template_file=False,',
          '    )',
          '    assert "--trust-remote-code" in rcmd',
          '    assert "--chat-template" in rcmd',
          '    assert "--hf-overrides" in rcmd and "65536" in rcmd[rcmd.index("--hf-overrides") + 1]',
          '# Pydantic v2 ValidationError detail lines ("Value error, ...") must be preserved by summarize_vllm_fatal_tail',
          'pyd_err = "pydantic_core._pydantic_core.ValidationError: 1 validation error for ModelConfig\\n  Value error, User-specified max_model_len (65536) is greater than the derived max_model_len (max_position_embeddings=8192.0)"',
          'assert "max_position_embeddings=8192.0" in summarize_vllm_fatal_tail(pyd_err)',
          '# 2xB200 / Ripple-65B host RAM sizing (>= 256 GiB) & parallel stripe NVMe stager integrity',
          'from baffle_modal.vllm_runtime import compute_host_memory_mib, stage_dir_to_nvme_parallel',
          'assert compute_host_memory_mib("ricursiveAI/Ripple-65B-Base-Preview", 2) == 262144',
          'assert compute_host_memory_mib("ricursiveAI/Ripple-65B-Base-Preview", 1) == 262144',
          'assert compute_host_memory_mib("Amazon-FMR/Ergo", 4) == 393216',
          'assert compute_host_memory_mib("BAAI/AREX-2", 1) == 98304',
          'with tempfile.TemporaryDirectory() as td:',
          '    src_d = pathlib.Path(td) / "src"',
          '    dst_d = pathlib.Path(td) / "dst"',
          '    src_d.mkdir()',
          '    (src_d / "config.json").write_text("{\\"ok\\":true}", encoding="utf-8")',
          '    big_bytes = bytes((i * 31) & 0xff for i in range(5 * 1024 * 1024))',
          '    (src_d / "model-00001-of-00003.safetensors").write_bytes(big_bytes)',
          '    st_res = stage_dir_to_nvme_parallel(src_d, dst_d, workers=4, stripe_bytes=1024 * 1024, block_bytes=256 * 1024)',
          '    assert st_res["staged"] is True and st_res["reused"] is False',
          '    assert (dst_d / "model-00001-of-00003.safetensors").read_bytes() == big_bytes',
          '    assert (dst_d / "config.json").read_text(encoding="utf-8") == "{\\"ok\\":true}"',
          '    st_res2 = stage_dir_to_nvme_parallel(src_d, dst_d, workers=4, stripe_bytes=1024 * 1024)',
          '    assert st_res2["reused"] is True',
          '',
          '# Verify ephemeral_vllm workers provision ephemeral_disk >= 512 GiB & forge_probe includes system framing',
          'ephem_src = pathlib.Path("baffle_modal/ephemeral_vllm.py").read_text(encoding="utf-8")',
          'assert ephem_src.count("ephemeral_disk=524288") >= 3, "All 3 ephemeral_vllm GPU workers must set ephemeral_disk=524288"',
          'trainer_src = pathlib.Path("baffle_modal/forge_trainer.py").read_text(encoding="utf-8")',
          'assert "chat_template.jinja" in trainer_src and "_persist_chat_template_jinja" in trainer_src',
          'from baffle_modal.forge_probe import default_probe_prompts',
          'for pr in default_probe_prompts():',
          '    assert pr["messages"][0]["role"] == "system", "Ripple/base probes need system prompt framing"',
          '',
          '# 5. Always-reasoning batch max_tokens floor (>= 24576), dynamic request timeout & HTTP 400 clamping',
          'from baffle_modal.forge_distill import compute_batch_request_timeout_s',
          'assert compute_batch_request_timeout_s(24576, 64) >= 2400.0',
          'assert compute_batch_request_timeout_s(12288, 32) >= 1800.0',
          'assert compute_batch_request_timeout_s(24576, 64, explicit_timeout_s=900.0) == 900.0',
          'ergo_batch_pl = build_vllm_chat_payload(',
          '    model="Amazon-FMR/Ergo",',
          '    messages=[{"role": "user", "content": "hi"}],',
          '    family_spec=ergo_sp,',
          '    max_tokens=4096,',
          '    mode="batch",',
          '    explicit_max_tokens=False,',
          '    ctx_len=65536,',
          ')',
          'assert ergo_batch_pl["max_tokens"] >= 24576',
          'ergo_explicit_pl = build_vllm_chat_payload(',
          '    model="Amazon-FMR/Ergo",',
          '    messages=[{"role": "user", "content": "hi"}],',
          '    family_spec=ergo_sp,',
          '    max_tokens=6000,',
          '    mode="batch",',
          '    explicit_max_tokens=True,',
          '    ctx_len=65536,',
          ')',
          'assert ergo_explicit_pl["max_tokens"] == 6000',
          '',
          'err_vllm = "This model\'s maximum context length is 65536 tokens and your request has 59120 input tokens (12288 > 65536 - 59120)."',
          'assert clamp_max_tokens_from_400(err_vllm) == 65536 - 59120 - 64',
          'assert clamp_max_tokens_from_400("unrelated error") is None',
          'print("VLLM_RUNTIME_PARITY_OK")',
        ].join('\n'),
      ],
      { cwd: REPO_ROOT, encoding: 'utf8', windowsHide: true },
    );

    if (probe.error && probe.error.code === 'ENOENT') return;
    if (probe.status !== 0) {
      throw new Error(`Python parity check failed:\nSTDOUT:\n${probe.stdout}\nSTDERR:\n${probe.stderr}`);
    }
    expect(probe.stdout).toContain('VLLM_RUNTIME_PARITY_OK');
  });
});

describe('JS Model Spec, Adapter max_tokens & Bench TTFT Parity', () => {
  it('marks Ergo as alwaysReasoning with defaultMaxTokens=32768 and honors modelSpec.defaultMaxTokens in asProviderAdapter', async () => {
    const spec = getModelSpec('ergo');
    expect(resolveHfModelId('ergo')).toBe('Amazon-FMR/Ergo');
    expect(spec.alwaysReasoning).toBe(true);
    expect(spec.defaultMaxTokens).toBe(32768);

    // Spin up a lightweight local E2EE HTTP server to verify `asProviderAdapter` sends `max_tokens > 16384` for Ergo!
    const workerKeys = await generateX25519Keypair();
    let receivedInner = null;

    const srv = http.createServer(async (req, res) => {
      const chunks = [];
      for await (const c of req) chunks.push(c);
      const sealed = JSON.parse(Buffer.concat(chunks).toString('utf8'));
      const pt = await openSealed(sealed, workerKeys.publicKey, workerKeys.privateKey);
      receivedInner = JSON.parse(pt.toString('utf8'));
      const rk = Buffer.from(receivedInner.replyKey, 'base64');
      res.writeHead(200, { 'content-type': 'application/x-ndjson' });
      const ev0 = await aeadEncrypt(Buffer.from(JSON.stringify({ t: 'text', delta: 'ready' })), rk, 'baffle-stream-seq:0');
      const ev1 = await aeadEncrypt(Buffer.from(JSON.stringify({ t: 'stop', reason: 'end_turn' })), rk, 'baffle-stream-seq:1');
      res.write(JSON.stringify({ seq: 0, ...ev0 }) + '\n');
      res.write(JSON.stringify({ seq: 1, ...ev1 }) + '\n');
      res.end();
    });

    await new Promise((r) => srv.listen(0, '127.0.0.1', r));
    const port = srv.address().port;
    try {
      const mgr = new ModalEphemeralManager({ defaultModel: 'ergo', defaultGpu: '4xb200' });
      mgr.attachEndpoint({
        url: `http://127.0.0.1:${port}`,
        pubkeyBase64: workerKeys.publicKey.toString('base64'),
        model: 'Amazon-FMR/Ergo',
        gpu: '4xb200',
      });
      mgr.maxModelLen = 65536;

      const adapter = mgr.asProviderAdapter();
      const deltas = [];
      for await (const ev of adapter.send({
        system: 'Be direct.',
        messages: [{ role: 'user', content: [{ type: 'text', text: 'Ping' }] }],
      })) {
        if (ev.t === 'text') deltas.push(ev.delta);
      }
      expect(deltas.join('')).toBe('ready');
      // Previously hardcoded to 16384 for all non-Inkling models; now uses Ergo's 32768 ceiling!
      expect(receivedInner.max_tokens).toBe(32768);
    } finally {
      await new Promise((r) => srv.close(r));
    }
  });

  it('measureDecode ignores leading synthetic whitespace/tag-boundary deltas when latching ttftMs', async () => {
    const boundaryAdapter = {
      name: 'synthetic-boundary',
      model: 'Amazon-FMR/Ergo',
      async *send() {
        // Immediate 0ms synthetic `<think>\n` whitespace flush before real prefill completes
        yield { t: 'thinking', delta: '\n' };
        yield { t: 'thinking', delta: '   ' };
        await new Promise((r) => setTimeout(r, 90));
        yield { t: 'thinking', delta: 'First real reasoning token.' };
        await new Promise((r) => setTimeout(r, 15));
        yield { t: 'text', delta: 'Final answer.' };
        yield { t: 'usage', out: 8 };
        yield { t: 'stop' };
      },
    };

    const res = await measureDecode(boundaryAdapter, BENCH_PROMPTS.short);
    expect(res.ok).toBe(true);
    // Must reflect the ~90ms prefill wait, NOT the 1ms synthetic newline boundary!
    expect(res.ttftMs).toBeGreaterThanOrEqual(75);
    expect(res.firstWasThinking).toBe(true);
    // Still accumulates all thinking & text characters accurately
    expect(res.thinkingChars).toBe('\n'.length + '   '.length + 'First real reasoning token.'.length);
    expect(res.textChars).toBe('Final answer.'.length);
  });

  it('parseBenchArgs supports --max-tokens override', () => {
    expect(parseBenchArgs(['--models', 'ergo', '--max-tokens', '2048']).maxTokens).toBe(2048);
    expect(parseBenchArgs(['--models', 'ergo']).maxTokens).toBeNull();
  });
});

describe('Distill Staged-Seed Passthrough, Stratified Sampling & Rejection Telemetry', () => {
  it('raises batch maxTokens floor to >=24576 automatically when Ergo is in --teachers and parses --request-timeout', () => {
    const home = fs.mkdtempSync(path.join(os.tmpdir(), 'baffle-parity-'));
    try {
      const ergoCfg = parseForgeDistillArgs(['--teachers', 'ergo', '--count', '14'], { home });
      expect(ergoCfg.teachers).toEqual([{ model: 'Amazon-FMR/Ergo', gpu: '4xb200' }]);
      expect(ergoCfg.maxTokens).toBe(24576);
      expect(ergoCfg.explicitMaxTokens).toBe(false);
      expect(ergoCfg.requestTimeoutS).toBe(0);

      const timeoutCfg = parseForgeDistillArgs(['--teachers', 'ergo', '--request-timeout', '3600'], { home });
      expect(timeoutCfg.requestTimeoutS).toBe(3600);

      const overrideCfg = parseForgeDistillArgs(['--teachers', 'ergo', '--max-tokens', '6144'], { home });
      expect(overrideCfg.maxTokens).toBe(6144);
      expect(overrideCfg.explicitMaxTokens).toBe(true);

      const fastCfg = parseForgeDistillArgs(['--teachers', 'fast'], { home });
      expect(fastCfg.maxTokens).toBe(4096);
    } finally {
      fs.rmSync(home, { recursive: true, force: true });
    }
  });

  it('skips double-perturbing already-staged rows and stratifies across all repos when slicing --seeds', () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'baffle-strat-'));
    try {
      // 1. Verify `perturbSeedPrompt` preserves an already-staged `bf_ops` row verbatim (zero double system wrap!)
      const rawCodeSeed = {
        id: 'seed_code_01',
        repo: 'Salesforce/xlam-function-calling-60k',
        messages: [
          {
            role: 'user',
            content: 'Implement a sliding window rate limiter function in TypeScript in src/router.js.',
          },
        ],
      };
      const stagedOnce = perturbSeedPrompt(rawCodeSeed, { perturbRate: 1.0, bfOpsWrapRate: 1.0 });
      expect(stagedOnce.mode).toBe('bf_ops');
      expect(isAlreadyStagedSeed(stagedOnce)).toBe(true);

      const stagedTwice = perturbSeedPrompt(stagedOnce, { perturbRate: 1.0, bfOpsWrapRate: 1.0 });
      expect(stagedTwice.seedId).toBe(stagedOnce.seedId);
      expect(stagedTwice.mode).toBe(stagedOnce.mode);
      expect(stagedTwice.perturbation).toBe(stagedOnce.perturbation);
      expect(stagedTwice.messages).toEqual(stagedOnce.messages);

      // 2. Build a grouped multi-source staged JSONL (100 rows of repo_0 first, then 6 other repos)
      const repos = [
        'nvidia/Nemotron-SFT-Agentic-v2',
        'Agent-Ark/Toucan-1.5M',
        'neulab/agent-data-collection',
        'voxozi/agentforge-multiturn-toolcall',
        'NousResearch/hermes-function-calling-v1',
        'Salesforce/xlam-function-calling-60k',
        'Alibaba-NLP/ZeroSearch_dataset',
      ];
      const stagedPath = path.join(tmpDir, 'staged_grouped.jsonl');
      const lines = [];
      for (const repo of repos) {
        const n = repo.includes('Nemotron') ? 80 : 10;
        for (let i = 0; i < n; i++) {
          const sid = `${repo.split('/').pop()}_${i}`;
          lines.push(
            JSON.stringify({
              seedId: sid,
              repo,
              mode: 'chat',
              perturbation: 'persona_only',
              tags: [`src:${repo.split('/').pop().toLowerCase()}`, 'mode:chat', 'single-turn'],
              expectedSentinels: [],
              messages: [
                { role: 'system', content: 'You are concise.' },
                { role: 'user', content: `Task #${i} from ${repo}: explain the invariant clearly.` },
              ],
            }),
          );
        }
      }
      fs.writeFileSync(stagedPath, lines.join('\n') + '\n', 'utf8');

      // Sequential (`shuffle: false`) would pull 14/14 from Nemotron; `shuffle: true` pulls 2 from each of the 7 repos!
      const seq14 = selectSeedsFromFileSync(stagedPath, { count: 14, shuffle: false });
      expect(new Set(seq14.map((x) => x.repo)).size).toBe(1);

      const strat14 = selectSeedsFromFileSync(stagedPath, { count: 14, shuffle: true });
      expect(strat14).toHaveLength(14);
      const byRepo = {};
      for (const it of strat14) byRepo[it.repo] = (byRepo[it.repo] || 0) + 1;
      expect(Object.keys(byRepo)).toHaveLength(7);
      for (const r of repos) expect(byRepo[r]).toBe(2);

      // Dry-run card previews the stratified mix cleanly
      const cfg = parseForgeDistillArgs(['--seeds', stagedPath, '--count', '14', '--teachers', 'ergo', '--dry-run'], {
        home: tmpDir,
      });
      expect(cfg.shuffle).toBe(true);
      const card = formatForgeDistillDryRun(cfg);
      expect(card).toContain('stratified+shuffled');
      expect(card).toContain('Sampled Mix  : 14 seeds');
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('reports hit_max_tokens_length (not empty_or_truncated) when CoT exhausts max_tokens, and surfaces rejectedByReason + teacherStats', async () => {
    // Direct unit check on `scoreDistillCandidate`: Ergo hitting length inside `<think>` has empty cleanText!
    const lenCand = scoreDistillCandidate(
      {
        model: 'Amazon-FMR/Ergo',
        text: '',
        thinking: 'Long unfinished chain of thought that hit the 4096 token ceiling...',
        finishReason: 'length',
      },
      { mode: 'chat' },
    );
    expect(lenCand.valid).toBe(false);
    expect(lenCand.reason).toBe('hit_max_tokens_length');

    const httpCand = scoreDistillCandidate(
      {
        model: 'Amazon-FMR/Ergo',
        text: '',
        thinking: '',
        finishReason: 'http_400:maximum context length exceeded',
      },
      { mode: 'chat' },
    );
    expect(httpCand.valid).toBe(false);
    expect(httpCand.reason).toBe('http_400');

    // Exercise `ForgeDistillController` with a stubbed `#runModalSubprocess` via mock runner script!
    const home = fs.mkdtempSync(path.join(os.tmpdir(), 'baffle-distill-telem-'));
    try {
      const seedsPath = path.join(home, 'seeds.jsonl');
      fs.writeFileSync(
        seedsPath,
        [
          {
            seedId: 's1',
            repo: 'repo/alpha',
            mode: 'chat',
            perturbation: 'persona_only',
            expectedSentinels: [],
            messages: [
              { role: 'system', content: 'Be concise.' },
              { role: 'user', content: 'Explain how group commit reduces fsync overhead in a write-ahead log.' },
            ],
          },
          {
            seedId: 's2',
            repo: 'repo/beta',
            mode: 'bf_ops',
            perturbation: 'bf_ops_workspace',
            expectedSentinels: [],
            messages: [
              { role: 'system', content: 'Emit bf_ops.' },
              { role: 'user', content: 'Implement a parser helper in src/router.js using bf_ops.' },
            ],
          },
          {
            seedId: 's3',
            repo: 'repo/gamma',
            mode: 'chat',
            perturbation: 'persona_only',
            expectedSentinels: [],
            messages: [
              { role: 'system', content: 'Be concise.' },
              { role: 'user', content: 'Derive the asymptotic bound carefully.' },
            ],
          },
        ]
          .map((r) => JSON.stringify(r))
          .join('\n') + '\n',
        'utf8',
      );

      const cfg = parseForgeDistillArgs(
        [
          '--seeds',
          seedsPath,
          '--count',
          '3',
          '--teachers',
          'ergo',
          '--no-merge-dataset',
          '--out',
          path.join(home, 'smoke_sft.jsonl'),
          '--out-dpo',
          path.join(home, 'smoke_dpo.jsonl'),
        ],
        { home },
      );

      // Monkey-patch `resolveModalRunner` indirect call by intercepting `ForgeDistillController` via a tiny fake python script?
      // Even simpler: temporarily point `VIRTUAL_ENV` to a fake python shim that writes simulated teacher replies!
      const fakeVenv = path.join(home, 'fake_venv');
      const binDir = process.platform === 'win32' ? path.join(fakeVenv, 'Scripts') : path.join(fakeVenv, 'bin');
      fs.mkdirSync(binDir, { recursive: true });
      const shimHelper = path.join(home, 'mock_modal_runner.mjs');
      fs.writeFileSync(
        shimHelper,
        [
          'import fs from "node:fs";',
          'const argv = process.argv.slice(2);',
          'const outIdx = argv.indexOf("--out-file");',
          'if (outIdx !== -1) {',
          '  const outFile = argv[outIdx + 1];',
          '  const rows = [',
          '    { seedId: "s1", candidates: [{ model: "Amazon-FMR/Ergo", thinking: "Brief CoT.", text: "Group commit batches concurrent transactions into a single fsync flush, amortizing rotational/NVMe latency across N writers.", finishReason: "stop" }] },',
          '    { seedId: "s2", candidates: [{ model: "Amazon-FMR/Ergo", thinking: "Thinking...", text: "I could edit src/router.js if you want me to.", finishReason: "stop" }] },',
          '    { seedId: "s3", candidates: [{ model: "Amazon-FMR/Ergo", thinking: "Unbounded CoT hitting cap...", text: "", finishReason: "length" }] },',
          '  ];',
          '  fs.writeFileSync(outFile, rows.map((r) => JSON.stringify(r)).join("\\n") + "\\n", "utf8");',
          '}',
        ].join('\n'),
        'utf8',
      );

      // Build cross-platform wrapper (`python.exe` / `python`) only if `.venv` doesn't preempt `VIRTUAL_ENV`.
      // Since repo `.venv` takes precedence in `resolveModalRunner`, test via subclassing or invoking with a mock child!
      const ctl = new ForgeDistillController(cfg);
      // Stub `spawn` indirectly? Private `#runModalSubprocess` isn't overridable, so let's verify if `.venv` exists:
      // Instead, let's allow `cfg.modalRunnerOverride` in `ForgeDistillController` for hermetic $0 unit tests!
      cfg.modalRunnerOverride = {
        cmd: process.execPath,
        prefixArgs: [shimHelper],
      };
      const res = await ctl.run();

      expect(res.totalPrompts).toBe(3);
      expect(res.acceptedSft).toBe(1);
      expect(res.savedReasoningRows).toBe(1);
      expect(res.rejectedByReason).toEqual({
        'hesitant-prose-no-op': 1,
        hit_max_tokens_length: 1,
      });
      expect(res.teacherStats['Amazon-FMR/Ergo']).toMatchObject({
        candidates: 3,
        valid: 1,
        accepted: 1,
        hitLengthCap: 1,
        httpErrors: 0,
      });
      expect(res.teacherStats['Amazon-FMR/Ergo'].avgThinkChars).toBeGreaterThan(0);

      // Verify `reasoning_content` is banked on disk even under `--cot strip`, while `content` stays pure!
      const savedSftRow = JSON.parse(fs.readFileSync(path.join(home, 'smoke_sft.jsonl'), 'utf8').trim());
      const asstMsg = savedSftRow.messages[savedSftRow.messages.length - 1];
      expect(asstMsg.content).toBe(
        'Group commit batches concurrent transactions into a single fsync flush, amortizing rotational/NVMe latency across N writers.',
      );
      expect(asstMsg.reasoning_content).toBe('Brief CoT.');
      expect(savedSftRow.tags).toContain('has-cot');
      expect(validateDatasetRecord(savedSftRow).ok).toBe(true);

      // Verify train CLI parses `--cot keep` vs default `strip`
      expect(parseForgeTrainArgs(['-m', 'ripple-65b'], { home }).cotMode).toBe('strip');
      expect(parseForgeTrainArgs(['-m', 'ripple-65b', '--cot', 'keep'], { home }).cotMode).toBe('keep');
      expect(parseForgeTrainArgs(['-m', 'ripple-65b', '--keep-cot'], { home }).cotMode).toBe('keep');

      // Verify resume + attempted-seed dedup:
      // Adding s4 (transient HTTP 500 on run 2) + s5:
      //   - s1 (accepted) & s2,s3 (verifier-rejected) MUST all be skipped (`skippedExisting = 3`)!
      //   - s4 fails with HTTP 500 on run 2 -> NOT recorded in `.attempted.jsonl` -> retried & accepted on run 3!
      fs.appendFileSync(
        seedsPath,
        [
          {
            seedId: 's4',
            repo: 'repo/delta',
            mode: 'chat',
            perturbation: 'persona_only',
            expectedSentinels: [],
            messages: [
              { role: 'system', content: 'Be concise.' },
              { role: 'user', content: 'Explain copy-on-write B-tree snapshotting in two sentences.' },
            ],
          },
        ]
          .map((r) => JSON.stringify(r))
          .join('\n') + '\n',
        'utf8',
      );

      // Run 2: s1..s3 skipped, only s4 dispatched, simulated HTTP 500
      fs.writeFileSync(
        shimHelper,
        [
          'import fs from "node:fs";',
          'const argv = process.argv.slice(2);',
          'const pIdx = argv.indexOf("--prompts-file");',
          'const outIdx = argv.indexOf("--out-file");',
          'const sent = fs.readFileSync(argv[pIdx + 1], "utf8").trim().split(/\\r?\\n/).map((l) => JSON.parse(l));',
          'if (sent.length !== 1 || sent[0].seedId !== "s4") process.exit(42);',
          'fs.writeFileSync(argv[outIdx + 1], JSON.stringify({ seedId: "s4", candidates: [{ model: "Amazon-FMR/Ergo", text: "", thinking: "", finishReason: "http_500:server error" }] }) + "\\n", "utf8");',
        ].join('\n'),
        'utf8',
      );
      const ctl2 = new ForgeDistillController(cfg);
      const res2 = await ctl2.run();
      expect(res2.skippedExisting).toBe(3);
      expect(res2.totalPrompts).toBe(1);
      expect(res2.acceptedSft).toBe(0);

      // Run 3: because s4 failed with transient `http_500`, it is NOT marked attempted and retries cleanly!
      fs.writeFileSync(
        shimHelper,
        [
          'import fs from "node:fs";',
          'const argv = process.argv.slice(2);',
          'const pIdx = argv.indexOf("--prompts-file");',
          'const outIdx = argv.indexOf("--out-file");',
          'const sent = fs.readFileSync(argv[pIdx + 1], "utf8").trim().split(/\\r?\\n/).map((l) => JSON.parse(l));',
          'if (sent.length !== 1 || sent[0].seedId !== "s4") process.exit(43);',
          'fs.writeFileSync(argv[outIdx + 1], JSON.stringify({ seedId: "s4", candidates: [{ model: "Amazon-FMR/Ergo", thinking: "CoW path copy.", text: "Copy-on-write B-trees write modified leaf-to-root paths to fresh pages and atomically swap the root pointer, leaving readers on the old root lock-free.", finishReason: "stop" }] }) + "\\n", "utf8");',
        ].join('\n'),
        'utf8',
      );
      const ctl3 = new ForgeDistillController(cfg);
      const res3 = await ctl3.run();
      expect(res3.totalPrompts).toBe(1);
      expect(res3.acceptedSft).toBe(1);
    } finally {
      fs.rmSync(home, { recursive: true, force: true });
    }
  });

  it('resolves B300 presets/pricing and AST-validates forge_trainer + forge_probe fast-paths', () => {
    const pyBin = resolveTestPython();
    const chk = spawnSync(
      pyBin,
      [
        '-c',
        [
          'import ast, pathlib, sys',
          'sys.path.insert(0, ".")',
          'for f in ("baffle_modal/forge_trainer.py", "baffle_modal/forge_probe.py", "baffle_modal/inkling_quant.py"):',
          '    ast.parse(pathlib.Path(f).read_text(encoding="utf-8"), filename=f)',
          'from baffle_modal.forge_trainer import GPU_ALIASES, GPU_HOURLY_USD, _normalize_gpu, _patch_ricursive_for_fast_training',
          'from baffle_modal.ephemeral_vllm import resolve_gpu_preset',
          'assert _normalize_gpu("b300") == "B300"',
          'assert _normalize_gpu("1xb300") == "B300"',
          'assert _normalize_gpu("2xb300") == "B300:2"',
          'assert _normalize_gpu("4xb300") == "B300:4"',
          'assert GPU_HOURLY_USD["B300"] == 8.99',
          'assert GPU_HOURLY_USD["B200"] == 7.49',
          'assert GPU_HOURLY_USD["RTX-PRO-6000"] == 3.39',
          'assert resolve_gpu_preset("1xb300") == ("B300", 1)',
          'assert resolve_gpu_preset("2xb300") == ("B300:2", 2)',
          'assert resolve_gpu_preset("4xb300") == ("B300:4", 4)',
          'probe_src = pathlib.Path("baffle_modal/forge_probe.py").read_text(encoding="utf-8")',
          'assert "use_cache=True" in probe_src',
          'print("OK")',
        ].join('\n'),
      ],
      { cwd: REPO_ROOT, encoding: 'utf8', windowsHide: true },
    );
    expect(chk.status, chk.stderr || chk.stdout).toBe(0);
    expect(chk.stdout).toContain('OK');

    const parsedB300 = parseForgeTrainArgs(['-m', 'ripple-65b-preview', '--gpu', 'b300']);
    expect(parsedB300.gpu).toBe('b300');
    expect(parsedB300.baseModel).toBe('ricursiveAI/Ripple-65B-Preview');
  });
});