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
import { fileURLToPath, pathToFileURL } from 'node:url';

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
          '    ("forge_trainer.train_b300_image", forge_trainer.train_b300_image),',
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
          '    assert "--chat-template" not in cmd, f"vllm-rs ErgoChatRenderer forbids --chat-template on CLI in {mode}: {cmd}"',
          '    assert "--tokenizer-mode" not in cmd, f"vllm-rs ErgoChatRenderer forbids --tokenizer-mode hf on CLI in {mode}: {cmd}"',
          'from baffle_modal.vllm_runtime import summarize_vllm_fatal_tail',
          'ergo_pl = build_vllm_chat_payload(',
          '    model="Amazon-FMR/Ergo",',
          '    messages=[',
          '        {"role": "system", "content": "You are baffle."},',
          '        {"role": "user", "content": "Old question"},',
          '        {"role": "assistant", "reasoning_content": "OLD_COT", "content": "Old answer"},',
          '        {"role": "user", "content": "Fix bug"},',
          '        {"role": "assistant", "reasoning_content": "ACTIVE_COT", "content": "```bf_ops\\n{\\"ops\\":[]}\\n```"},',
          '        {"role": "user", "content": "Results of your bf_ops batch — continue:\\n\\n```bf_results\\n[0] list: ok\\n```"},',
          '    ],',
          '    family_spec=ergo_sp,',
          '    chat_template_kwargs={"enable_ops": True, "enable_tx": True, "drop_thinking": True, "tail_turn_mode": True, "turn_lens": "tx-minimal"},',
          ')',
          'assert "chat_template_kwargs" not in ergo_pl, f"ErgoChatRenderer takes projected messages, not Jinja kwargs: {ergo_pl}"',
          'assert "<harness_mode ops=\\"enabled\\" tx=\\"enabled\\"" in ergo_pl["messages"][0]["content"]',
          'assert "reasoning_content" not in ergo_pl["messages"][2], "Ergo payload must strip completed prior-episode CoT"',
          'assert ergo_pl["messages"][4].get("reasoning_content") == "ACTIVE_COT", "Ergo payload must retain active-episode CoT across bf_results"',
          'assert ergo_pl["messages"][-1]["content"].endswith("\\n<turn_mode role=\\"candidate\\" lens=\\"tx-minimal\\" />")',
          'rust_err = "(RustFrontend pid=4) ERROR [main.rs:115] process failed with error: failed to create chat/text backends\\n\\nCaused by:\\n  --chat-template is not supported by the `ergo` renderer"',
          'assert "--chat-template is not supported by the `ergo` renderer" in summarize_vllm_fatal_tail(rust_err)',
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
          'assert _is_cacheable_candidates([{"model": "ergo", "text": "cut", "thinking": "cot", "finishReason": "length"}], 1) is False',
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
          '# Ripple-65B-Preview (ripple_instruct) native DFlash2 16-token speculative decoding in interactive mode ONLY',
          'import json',
          'rip_inst_sp = get_model_family_spec("ripple-65b-preview")',
          'assert rip_inst_sp.speculative_draft_repo == "ricursiveAI/Ripple-65B-Preview-DFlash2"',
          'assert rip_inst_sp.speculative_method == "dflash" and rip_inst_sp.speculative_num_tokens == 16',
          'icmd_df = build_vllm_serve_cmd(local_model_dir="/tmp/model_nvme", model_repo="ricursiveAI/Ripple-65B-Preview", family_spec=rip_inst_sp, tp_size=1, ctx_len=131072, mode="interactive", serving_merged=True, draft_model_dir="/tmp/draft_model_nvme", write_template_file=False)',
          'assert "--speculative-config" in icmd_df',
          'spec_json = json.loads(icmd_df[icmd_df.index("--speculative-config") + 1])',
          'assert spec_json == {"method": "dflash", "model": "/tmp/draft_model_nvme", "num_speculative_tokens": 16}, spec_json',
          'bcmd_df = build_vllm_serve_cmd(local_model_dir="/tmp/model_nvme", model_repo="ricursiveAI/Ripple-65B-Preview", family_spec=rip_inst_sp, tp_size=1, ctx_len=65536, mode="batch", serving_merged=True, draft_model_dir="/tmp/draft_model_nvme", write_template_file=False)',
          'assert "--speculative-config" not in bcmd_df, "batch rollouts keep speculative off unless enable_batch_speculative=True"',
          'bcmd_df_on = build_vllm_serve_cmd(local_model_dir="/tmp/model_nvme", model_repo="ricursiveAI/Ripple-65B-Preview", family_spec=rip_inst_sp, tp_size=1, ctx_len=65536, mode="batch", serving_merged=True, draft_model_dir="/tmp/draft_model_nvme", enable_batch_speculative=True, write_template_file=False)',
          'assert "--speculative-config" in bcmd_df_on, "enable_batch_speculative=True must unlock DFlash2 in batch sweeps"',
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
          '# 6. Live-staged vLLM engine params flow through build_vllm_serve_cmd (boot-time flags)',
          'ds_sp = get_model_family_spec("deepseek-v4.1-flash")',
          'eng_cmd = build_vllm_serve_cmd(',
          '    local_model_dir=\"/cache/hf/deepseek\",',
          '    model_repo=\"deepseek-ai/DeepSeek-V4.1-Flash-1214\",',
          '    family_spec=ds_sp,',
          '    tp_size=4,',
          '    ctx_len=65536,',
          '    mode=\"interactive\",',
          '    chosen_reasoning_parser=\"ergo\",',
          '    write_template_file=False,',
          '    gpu_memory_utilization=\"0.95\",',
          '    max_num_seqs=32,',
          '    max_num_batched_tokens=2048,',
          '    kv_cache_dtype=\"fp8\",',
          '    enable_prefix_caching=False,',
          '    enforce_eager=True,',
          ')',
          'assert eng_cmd[eng_cmd.index(\"--gpu-memory-utilization\") + 1] == \"0.95\"',
          'assert eng_cmd[eng_cmd.index(\"--max-num-seqs\") + 1] == \"32\"',
          'assert eng_cmd[eng_cmd.index(\"--max-num-batched-tokens\") + 1] == \"2048\"',
          'assert eng_cmd[eng_cmd.index(\"--kv-cache-dtype\") + 1] == \"fp8\"',
          'assert \"--enable-prefix-caching\" not in eng_cmd',
          'assert \"--enforce-eager\" in eng_cmd',
          'plain_cmd = build_vllm_serve_cmd(',
          '    local_model_dir=\"/cache/hf/deepseek\",',
          '    model_repo=\"deepseek-ai/DeepSeek-V4.1-Flash-1214\",',
          '    family_spec=ds_sp,',
          '    tp_size=4,',
          '    ctx_len=65536,',
          '    mode=\"interactive\",',
          '    chosen_reasoning_parser=\"ergo\",',
          '    write_template_file=False,',
          ')',
          'assert \"--enable-prefix-caching\" in plain_cmd and \"--enforce-eager\" not in plain_cmd',
          'assert \"--max-num-batched-tokens\" not in plain_cmd',
          'ephem_src2 = pathlib.Path(\"baffle_modal/ephemeral_vllm.py\").read_text(encoding=\"utf-8\")',
          'assert \"/e2ee/spec_control\" in ephem_src2 and \"promptWindowTokPerSec\" in ephem_src2',
          'assert ephem_src2.count(\"gpu_memory_utilization=gpu_memory_utilization\") >= 5',
          'print(\"VLLM_RUNTIME_PARITY_OK\")',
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

describe('Live vLLM Monitor: engine params, telemetry & log ring', () => {
  it('stages engine params, clamps values, and reports pending while a worker is ready', () => {
    const mgr = new ModalEphemeralManager({ defaultModel: 'muse-glimmer-1.5-30b', defaultGpu: '1xb200' });
    expect(mgr.getEngineParams()).toEqual({
      gpuMemoryUtilization: null,
      maxNumSeqs: null,
      maxNumBatchedTokens: null,
      kvCacheDtype: null,
      enablePrefixCaching: true,
      enforceEager: false,
    });
    const r1 = mgr.updateEngineParams({ gpuMemoryUtilization: 1.5, maxNumSeqs: 32, kvCacheDtype: 'fp8', maxModelLen: 131072 });
    expect(r1.ok).toBe(true);
    expect(r1.applied).toBe(true);
    expect(r1.pending).toBe(false);
    expect(mgr.getEngineParams().gpuMemoryUtilization).toBe(0.99);
    expect(mgr.getEngineParams().maxNumSeqs).toBe(32);
    expect(mgr.getEngineParams().kvCacheDtype).toBe('fp8');
    expect(mgr.configuredMaxModelLen).toBe(131072);
    mgr.attachEndpoint({
      url: 'http://127.0.0.1:9',
      pubkeyBase64: Buffer.alloc(32, 7).toString('base64'),
      model: 'meta-models/Muse-Glimmer-1.5-30B',
      gpu: '1xb200',
    });
    const r2 = mgr.updateEngineParams({ maxNumSeqs: 64 });
    expect(r2.pending).toBe(true);
    expect(r2.applied).toBe(false);
    expect(mgr.status().engineParams.maxNumSeqs).toBe(64);
    expect(mgr.status().recentLogs).toEqual([]);
  });

  it('sampleHardwareTelemetry decrypts /e2ee/telemetry, caches lastHw, and emits hw_telemetry', async () => {
    const workerKeys = await generateX25519Keypair();
    const hwSnap = {
      ts: 123.5,
      model: 'meta-models/Muse-Glimmer-1.5-30B',
      tp: 1,
      kvUsagePct: 42.5,
      prefixHitPct: 71.2,
      runningReqs: 1,
      waitingReqs: 0,
      preemptions: 0,
      specDraftSteps: 120,
      specDraftTokens: 1800,
      specAcceptedTokens: 1350,
      specAcceptRate: 0.75,
      specMeanAcceptLen: 12.25,
      specWindowAcceptRate: 0.8,
      specWindowAcceptLen: 13.0,
      specRegimeAcceptRate: 0.78,
      specRegimeAcceptLen: 12.6,
      genWindowTokPerSec: 640.5,
      promptWindowTokPerSec: 1200.0,
      smUtilPct: 88.0,
      hbmBwUtilPct: 61.0,
      vramUsedGiB: 61.2,
      vramTotalGiB: 178.4,
      powerW: 812.0,
      specOverrides: { seq: 3, temperature: 0.3 },
    };
    const srv = http.createServer(async (req, res) => {
      const chunks = [];
      for await (const c of req) chunks.push(c);
      const sealed = JSON.parse(Buffer.concat(chunks).toString('utf8'));
      const pt = await openSealed(sealed, workerKeys.publicKey, workerKeys.privateKey);
      const inner = JSON.parse(pt.toString('utf8'));
      const rk = Buffer.from(inner.replyKey, 'base64');
      const box = await aeadEncrypt(JSON.stringify(hwSnap), rk, 'baffle-telemetry:0');
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({ seq: 0, ...box }));
    });
    await new Promise((r) => srv.listen(0, '127.0.0.1', r));
    const port = srv.address().port;
    try {
      const mgr = new ModalEphemeralManager({ defaultModel: 'muse-glimmer-1.5-30b', defaultGpu: '1xb200' });
      mgr.attachEndpoint({
        url: `http://127.0.0.1:${port}`,
        pubkeyBase64: workerKeys.publicKey.toString('base64'),
        model: 'meta-models/Muse-Glimmer-1.5-30B',
        gpu: '1xb200',
      });
      const seen = [];
      mgr.onTelemetry((ev) => seen.push(ev));
      const snap = await mgr.sampleHardwareTelemetry();
      expect(snap).toMatchObject({ event: 'hw_telemetry', kvUsagePct: 42.5, specAcceptRate: 0.75, genWindowTokPerSec: 640.5 });
      expect(mgr.lastHw).toMatchObject({ specWindowAcceptLen: 13.0, promptWindowTokPerSec: 1200.0 });
      expect(seen.some((e) => e.event === 'hw_telemetry')).toBe(true);
    } finally {
      await new Promise((r) => srv.close(r));
    }
  });

  it('updateSpecControl posts sealed /e2ee/spec_control and adopts the ack hw snapshot', async () => {
    const workerKeys = await generateX25519Keypair();
    let received = null;
    const srv = http.createServer(async (req, res) => {
      const chunks = [];
      for await (const c of req) chunks.push(c);
      const sealed = JSON.parse(Buffer.concat(chunks).toString('utf8'));
      const pt = await openSealed(sealed, workerKeys.publicKey, workerKeys.privateKey);
      received = JSON.parse(pt.toString('utf8'));
      const rk = Buffer.from(received.replyKey, 'base64');
      const ack = {
        ok: true,
        specOverrides: { seq: 4, temperature: 0.3, top_k: 64 },
        hw: { ts: 124.0, specAcceptRate: 0.76, genWindowTokPerSec: 655.0 },
      };
      const box = await aeadEncrypt(JSON.stringify(ack), rk, 'baffle-spec-ctl:0');
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({ seq: 0, ...box }));
    });
    await new Promise((r) => srv.listen(0, '127.0.0.1', r));
    const port = srv.address().port;
    try {
      const mgr = new ModalEphemeralManager({ defaultModel: 'muse-glimmer-1.5-30b', defaultGpu: '1xb200' });
      mgr.attachEndpoint({
        url: `http://127.0.0.1:${port}`,
        pubkeyBase64: workerKeys.publicKey.toString('base64'),
        model: 'meta-models/Muse-Glimmer-1.5-30B',
        gpu: '1xb200',
      });
      const ack = await mgr.updateSpecControl({ temperature: 0.3, topK: 64 });
      expect(received.op).toBe('spec_control');
      expect(received.updates).toMatchObject({ temperature: 0.3, topK: 64 });
      expect(ack.remoteApplied).toBe(true);
      expect(ack.specParams.effective.temperature).toBe(0.3);
      expect(ack.specParams.effective.topK).toBe(64);
      expect(mgr.lastHw).toMatchObject({ specAcceptRate: 0.76 });
    } finally {
      await new Promise((r) => srv.close(r));
    }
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
          'from baffle_modal.forge_trainer import GPU_ALIASES, GPU_HOURLY_USD, _is_b300_gpu_spec, _normalize_gpu, _patch_ricursive_for_fast_training, resolve_train_jit_tar_path, run_lora_training, run_lora_training_b300',
          'from baffle_modal.ephemeral_vllm import resolve_gpu_preset',
          'assert _normalize_gpu("b300") == "B300"',
          'assert _normalize_gpu("1xb300") == "B300"',
          'assert _normalize_gpu("2xb300") == "B300:2"',
          'assert _normalize_gpu("4xb300") == "B300:4"',
          'assert _is_b300_gpu_spec("B300") is True and _is_b300_gpu_spec("B300:4") is True and _is_b300_gpu_spec("B200") is False',
          'assert str(resolve_train_jit_tar_path("12.8", "sm100")) == str(pathlib.Path("/cache/unsloth_jit_cu128_sm100.tar"))',
          'assert str(resolve_train_jit_tar_path("13.0", "sm103")) == str(pathlib.Path("/cache/unsloth_jit_cu130_sm103.tar"))',
          'assert resolve_train_jit_tar_path("12.8", "sm100") != resolve_train_jit_tar_path("13.0", "sm103")',
          'assert run_lora_training is not None and run_lora_training_b300 is not None',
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

  it('hardens Ripple loop: atomic stop_token_ids (never string stop), finish_reason=length, quoted </think>, and empty-thinking recovery', async () => {
    const pyBin = resolveTestPython();
    const chk = spawnSync(
      pyBin,
      [
        '-c',
        [
          'import json, pathlib, sys, tempfile',
          'sys.path.insert(0, ".")',
          'from baffle_modal.model_specs import get_model_family_spec',
          'from baffle_modal.vllm_runtime import build_vllm_chat_payload, build_vllm_serve_cmd, resolve_chatml_stop_token_ids',
          '',
          'rip_inst = get_model_family_spec("ripple-65b-preview")',
          'assert rip_inst.default_max_tokens == 65536',
          '',
          '# 1. ChatML payloads MUST NEVER set string `stop` (which false-stops on `<|im_end|>` inside <think>!)',
          'with tempfile.TemporaryDirectory() as td:',
          '    d = pathlib.Path(td)',
          '    (d / "tokenizer_config.json").write_text(json.dumps({',
          '        "added_tokens_decoder": {',
          '            "100257": {"content": "<|endoftext|>", "special": True},',
          '            "100264": {"content": "<|im_start|>", "special": True},',
          '            "100265": {"content": "<|im_end|>", "special": True},',
          '            "500": {"content": "<|im_end|>", "special": False},',
          '        }',
          '    }), encoding="utf-8")',
          '    (d / "config.json").write_text(json.dumps({"eos_token_id": [100265, 100257]}), encoding="utf-8")',
          '    stop_ids = resolve_chatml_stop_token_ids(d, rip_inst)',
          '    assert stop_ids == [100265, 100264, 100257], stop_ids',
          '    pl = build_vllm_chat_payload(',
          '        model="ricursiveAI/Ripple-65B-Preview",',
          '        messages=[{"role": "user", "content": "check ripple65b.md"}],',
          '        family_spec=rip_inst,',
          '        stop_token_ids=stop_ids,',
          '    )',
          '    assert "stop" not in pl, f"string stop must never be set: {pl}"',
          '    assert pl["stop_token_ids"] == [100265, 100264, 100257]',
          '',
          '# 2. Base ripple-65b-preview (without --lora) also receives Sovereign ChatML template at serve time',
          'cmd_inst = build_vllm_serve_cmd(',
          '    local_model_dir="/cache/hf/ripple_preview",',
          '    model_repo="ricursiveAI/Ripple-65B-Preview",',
          '    family_spec=rip_inst,',
          '    tp_size=1,',
          '    ctx_len=1048576,',
          '    mode="interactive",',
          '    write_template_file=False,',
          ')',
          'assert "--chat-template" in cmd_inst',
          '',
          '# 3. ephemeral_vllm propagates vllm_finish_reason == "length" -> "max_tokens"',
          'ephem_txt = pathlib.Path("baffle_modal/ephemeral_vllm.py").read_text(encoding="utf-8")',
          'assert "vllm_finish_reason == \\"length\\"" in ephem_txt',
          'assert "resolve_chatml_stop_token_ids(" in ephem_txt',
          'print("RIPPLE_PY_HARDENING_OK")',
        ].join('\n'),
      ],
      { cwd: REPO_ROOT, encoding: 'utf8', windowsHide: true },
    );
    expect(chk.status, chk.stderr || chk.stdout).toBe(0);
    expect(chk.stdout).toContain('RIPPLE_PY_HARDENING_OK');

    // 4. ThinkTagStreamSplitter ignores inline quoted `</think>` inside CoT AND preserves literal
    //    `<think>` / `</think>` inside post-CoT visible `da_ops` payloads across chunk boundaries!
    const { ThinkTagStreamSplitter } = await import('../src/baffle/modal_ephemeral.js');
    const sp = new ThinkTagStreamSplitter({ startsInThink: true });
    const chunks = [
      'Let me check how `</th',
      'ink>` and "</think>" behave with `<|im_end|>`.\n</th',
      'ink>\n```da_ops\n{"ops":[{"op":"write","path":"a.js","text":"@1"}]}\n--davai:1--\nconst t = "<think>x</think>";\n--davai:end--\n```',
    ];
    const events = [];
    for (const c of chunks) events.push(...sp.push(c));
    events.push(...sp.flush());
    const thinkOut = events.filter((e) => e.t === 'thinking').map((e) => e.delta).join('');
    const textOut = events.filter((e) => e.t === 'text').map((e) => e.delta).join('');
    expect(thinkOut).toBe('Let me check how `</think>` and "</think>" behave with `<|im_end|>`.\n');
    expect(textOut).toBe(
      '```da_ops\n{"ops":[{"op":"write","path":"a.js","text":"@1"}]}\n--davai:1--\nconst t = "<think>x</think>";\n--davai:end--\n```',
    );

    // 5. OpenAI bridge auto-disables `<think>` prefill (`enable_thinking: false`) on immediate empty-thinking recovery turns!
    const { startOpenAiBridge, isEmptyThinkingRecovery } = await import('../src/server/openai_bridge.js');
    expect(
      isEmptyThinkingRecovery([
        { role: 'user', content: [{ type: 'text', text: 'what are next steps?' }] },
        { role: 'assistant', content: [{ type: 'text', text: '(no output)' }] },
        {
          role: 'user',
          content: [
            {
              type: 'text',
              text: 'Your previous turn ended (end_turn) after streaming internal thinking only, with zero visible text in the reply channel.',
            },
          ],
        },
      ]),
    ).toBe(true);

    const seenKwargs = [];
    const bridge = await startOpenAiBridge({
      port: 0,
      modelAlias: 'ripple-65b-preview',
      modalManager: {
        startedAt: Date.now(),
        model: 'ricursiveAI/Ripple-65B-Preview',
        isReady: () => true,
        status: () => ({
          state: 'ready',
          model: 'ricursiveAI/Ripple-65B-Preview',
          lora: 'ripple65b_instruct_tx_v1',
          gpu: '1xb300',
          maxModelLen: 1048576,
        }),
        asProviderAdapter: () => ({
          name: 'modal-e2ee(1xb300)',
          model: 'ricursiveAI/Ripple-65B-Preview',
          async *send(opts) {
            seenKwargs.push(opts.chatTemplateKwargs);
            yield { t: 'text', delta: 'Recovered cleanly.' };
            yield { t: 'stop', reason: 'end_turn' };
          },
        }),
      },
    });
    try {
      const resp = await fetch(`${bridge.baseURL}/chat/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json', authorization: `Bearer ${bridge.apiKey}` },
        body: JSON.stringify({
          model: 'ripple-65b-preview',
          reasoning_effort: 'high',
          messages: [
            { role: 'system', content: '# The da_ops protocol' },
            { role: 'user', content: 'what are next steps?' },
            { role: 'assistant', content: '(no output)' },
            {
              role: 'user',
              content:
                'Your previous turn ended (end_turn) after streaming internal thinking only, with zero visible text in the reply channel.',
            },
          ],
        }),
      });
      expect(resp.status).toBe(200);
      expect(seenKwargs[0]).toEqual({
        enable_ops: true,
        enable_tx: false,
        enable_engineer: false,
        enable_thinking: false,
      });
    } finally {
      await bridge.close();
    }

    // 6. BaffleAgent auto-recovers from thinking-only empty turns with `enable_thinking: false` and strips transient nudges
    const { BaffleAgent } = await import('../src/harness/loop.js');
    const { SentinelSanitizer } = await import('../src/baffle/sanitizer.js');
    const { Sandbox } = await import('../src/harness/sandbox.js');
    const { Journal } = await import('../src/harness/journal.js');
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'bf-ripple-loop-'));
    try {
      const routerCalls = [];
      let callIdx = 0;
      const fakeRouter = {
        name: 'modal-e2ee(1xb300)',
        model: 'ricursiveAI/Ripple-65B-Preview',
        async *send({ messages, chatTemplateKwargs }) {
          routerCalls.push({
            messages: JSON.parse(JSON.stringify(messages)),
            chatTemplateKwargs: { ...chatTemplateKwargs },
          });
          if (callIdx++ === 0) {
            yield { t: 'thinking', delta: 'Long CoT hitting max_tokens without closing tag...' };
            yield { t: 'stop', reason: 'max_tokens' };
          } else {
            yield { t: 'text', delta: 'Ripple path is viable with staged SFT.' };
            yield { t: 'stop', reason: 'end_turn' };
          }
        },
      };
      const agent = new BaffleAgent({
        cfg: { cwd: tmpDir, codeMode: true },
        router: fakeRouter,
        sanitizer: new SentinelSanitizer(),
        sandbox: new Sandbox({ cwd: tmpDir }),
        journal: new Journal({ dir: path.join(tmpDir, '.j') }),
        systemPrompt: '# The bf_ops protocol',
      });
      await agent.run('is ripple viable?');
      expect(routerCalls).toHaveLength(2);
      expect(routerCalls[0].chatTemplateKwargs.enable_thinking).toBeUndefined();
      expect(routerCalls[1].chatTemplateKwargs.enable_thinking).toBe(false);
      // Transient `(no output)` + `[EMPTY_THINKING_TURN]` pair must be spliced out once recovery succeeds!
      expect(agent.messages).toHaveLength(2);
      expect(agent.messages[0].role).toBe('user');
      expect(agent.messages[1]).toEqual({
        role: 'assistant',
        content: [{ type: 'text', text: 'Ripple path is viable with staged SFT.' }],
      });
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('chains transparent in-stream zero-CoT continuation on <think> cutoff, hints read().filter, unwraps v1 SFT ckpt, and nerfs DPO via --gentle-dpo', async () => {
    // 1. ModalEphemeralManager.asProviderAdapter() seamlessly chains Pass 2 (`enable_thinking: false`)
    //    inside the SAME turn when Pass 1 hits premature `<|im_end|>` (`100265`) inside `<think>`!
    const workerKp = await generateX25519Keypair();
    const seenPasses = [];
    const srv = http.createServer(async (req, res) => {
      const chunks = [];
      for await (const c of req) chunks.push(c);
      const body = JSON.parse(Buffer.concat(chunks).toString('utf8'));
      const plain = JSON.parse((await openSealed(body, workerKp.publicKey, workerKp.privateKey)).toString('utf8'));
      seenPasses.push({
        reasoning_effort: plain.reasoning_effort,
        chat_template_kwargs: plain.chat_template_kwargs,
      });
      const rk = Buffer.from(plain.replyKey, 'base64');
      res.writeHead(200, { 'content-type': 'application/x-ndjson' });
      const sendEv = async (seq, obj) => {
        const box = await aeadEncrypt(JSON.stringify(obj), rk, `baffle-stream-seq:${seq}`);
        res.write(JSON.stringify({ seq, ...box }) + '\n');
      };
      if (seenPasses.length === 1) {
        // Simulate `[paste#3]` Turn 5: stream stops inside `<think>` before `</think>` (`end_turn`, 0 visible text)
        await sendEv(0, { t: 'text', delta: 'Checking ephemeral_vllm.py `--stop "' });
        await sendEv(1, { t: 'usage', in: 4000, out: 95 });
        await sendEv(2, { t: 'stop', reason: 'end_turn' });
      } else {
        // Pass 2 runs with `enable_thinking: false` (`<think>\n\n</think>\n`) and emits `da_ops` directly!
        await sendEv(0, { t: 'text', delta: '```da_ops\n{"ops":[{"op":"list","path":"src"}]}\n```' });
        await sendEv(1, { t: 'usage', in: 4002, out: 28 });
        await sendEv(2, { t: 'stop', reason: 'end_turn' });
      }
      res.end();
    });
    await new Promise((r) => srv.listen(0, '127.0.0.1', r));
    try {
      const port = srv.address().port;
      const mgr = new ModalEphemeralManager({ defaultModel: 'ripple-65b-preview', defaultGpu: '1xb300' });
      mgr.attachEndpoint({
        url: `http://127.0.0.1:${port}`,
        pubkeyBase64: workerKp.publicKey.toString('base64'),
        model: 'ricursiveAI/Ripple-65B-Preview',
        gpu: '1xb300',
      });
      let combThink = '';
      let combText = '';
      let combUsage = null;
      let stopCount = 0;
      for await (const ev of mgr.asProviderAdapter().send({
        system: '# The da_ops protocol',
        messages: [{ role: 'user', content: [{ type: 'text', text: 'check progress' }] }],
        reasoningEffort: 'high',
        chatTemplateKwargs: { enable_ops: true, enable_tx: true, enable_engineer: true, enable_thinking: true },
      })) {
        if (ev.t === 'thinking') combThink += ev.delta;
        else if (ev.t === 'text') combText += ev.delta;
        else if (ev.t === 'usage') combUsage = ev;
        else if (ev.t === 'stop') stopCount++;
      }
      expect(seenPasses).toHaveLength(2);
      expect(seenPasses[0].chat_template_kwargs.enable_thinking).toBe(true);
      expect(seenPasses[1].chat_template_kwargs.enable_thinking).toBe(false);
      expect(seenPasses[1].chat_template_kwargs.prefill_thinking).toBe('Checking ephemeral_vllm.py `--stop "');
      expect(combThink).toBe('Checking ephemeral_vllm.py `--stop "');
      expect(combText).toBe('```da_ops\n{"ops":[{"op":"list","path":"src"}]}\n```');
      expect(combUsage).toMatchObject({ in: 4002, out: 123 });
      expect(stopCount).toBe(1);
    } finally {
      await new Promise((r) => srv.close(r));
    }

    // 2. `tx` `readLines()` + actionable hint when calling `read(f).filter(...)`
    const { evaluateBfTx } = await import('../src/harness/tx.js');
    const { Sandbox } = await import('../src/harness/sandbox.js');
    const txDir = fs.mkdtempSync(path.join(os.tmpdir(), 'bf-tx-hint-'));
    try {
      fs.writeFileSync(path.join(txDir, 'rows.jsonl'), '{"a":1}\n{"a":2}\n', 'utf8');
      const sb = new Sandbox({ cwd: txDir });
      expect(() =>
        evaluateBfTx(
          { op: 'tx', code: 'return read("rows.jsonl").filter(Boolean);' },
          { sandbox: sb, txState: {} },
        ),
      ).toThrow(/hint: read\(path\) returns a single string/);

      const okRes = evaluateBfTx(
        { op: 'tx', code: 'return readLines("rows.jsonl").filter(Boolean).map(JSON.parse).length;' },
        { sandbox: sb, txState: {} },
      );
      expect(okRes.rawReturn).toBe(2);
    } finally {
      fs.rmSync(txDir, { recursive: true, force: true });
    }

    // 3. `--gentle-dpo` / `--nerf-dpo` + auto `--replay-ratio 0.35` on `--from-adapter` + `--include-tags`
    const gentleCfg = parseForgeTrainArgs([
      '-m',
      'ripple-65b-preview',
      '--from-adapter',
      'ripple65b_instruct_bf_ops_v1',
      '--adapter',
      'ripple65b_instruct_tx_v1_hardened',
      '--include-tags',
      'code-mode,engineer-mode,template-switch',
      '--gentle-dpo',
    ]);
    expect(gentleCfg.dpoLr).toBe(4e-7);
    expect(gentleCfg.dpoBeta).toBe(0.5);
    expect(gentleCfg.dpoMaxMargin).toBe(0.85);
    expect(gentleCfg.dpoRpoAlpha).toBe(0.35);
    expect(gentleCfg.dpoLabelSmoothing).toBe(0.15);
    expect(gentleCfg.dpoSteps).toBe(8);
    expect(gentleCfg.noHesitantDpo).toBe(true);
    expect(gentleCfg.replayRatio).toBe(0.35);

    // 4. Verify Ripple omits `--gpu-memory-utilization` on nightly vLLM + new JSONL `tx` flows & DPO negative exist
    const { buildCodeModeFlows } = await import('../src/forge/flows.js');
    const cmFlows = buildCodeModeFlows();
    expect(cmFlows.sftRows.some((r) => r.source === 'cm-tx-davai-jsonl-telemetry-rollup')).toBe(true);
    expect(cmFlows.dpoPairs.some((p) => p.failureMode === 'code-mode-read-string-not-array')).toBe(true);

    const pyBin = resolveTestPython();
    const pyRes = spawnSync(
      pyBin,
      [
        '-c',
        [
          'import sys',
          'sys.path.insert(0, ".")',
          'from baffle_modal.model_specs import get_model_family_spec',
          'from baffle_modal.vllm_runtime import build_vllm_serve_cmd',
          'rip_inst = get_model_family_spec("ripple-65b-preview")',
          'assert rip_inst.omit_gpu_memory_utilization is True',
          'cmd = build_vllm_serve_cmd(',
          '    local_model_dir="/tmp/model_nvme",',
          '    model_repo="ricursiveAI/Ripple-65B-Preview",',
          '    family_spec=rip_inst,',
          '    tp_size=1,',
          '    ctx_len=1048576,',
          '    mode="interactive",',
          '    write_template_file=False,',
          ')',
          'assert "--gpu-memory-utilization" not in cmd',
          'print("RIPPLE_NERF_OK")',
        ].join('\n'),
      ],
      { cwd: REPO_ROOT, encoding: 'utf8', windowsHide: true },
    );
    expect(pyRes.status, pyRes.stderr || pyRes.stdout).toBe(0);
    expect(pyRes.stdout).toContain('RIPPLE_NERF_OK');

    // Verify `_sanitize_checkpoint_hub_metadata` scrubs TRL/PEFT `/tmp/local_model_nvme` out of `README.md` & `adapter_config.json`
    // and excludes `sft_final_backup` duplicate shards!
    const sanRes = spawnSync(
      pyBin,
      [
        '-c',
        [
          'import json, pathlib, sys, tempfile',
          'sys.path.insert(0, ".")',
          'from baffle_modal.forge_trainer import _sanitize_checkpoint_hub_metadata, HUB_UPLOAD_IGNORE_DIRS, HUB_UPLOAD_IGNORE_PATTERNS',
          'assert "sft_final_backup" in HUB_UPLOAD_IGNORE_DIRS',
          'assert "sft_final_backup/**" in HUB_UPLOAD_IGNORE_PATTERNS',
          'with tempfile.TemporaryDirectory() as td:',
          '    d = pathlib.Path(td)',
          '    (d / "baffle_forge_meta.json").write_text(json.dumps({"baseModel": "ricursiveAI/Ripple-65B-Preview"}), encoding="utf-8")',
          '    (d / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "/tmp/local_model_nvme", "r": 32}), encoding="utf-8")',
          '    (d / "tokenizer_config.json").write_text(json.dumps({"name_or_path": "/tmp/local_model_nvme"}), encoding="utf-8")',
          '    (d / "README.md").write_text("---\\nbase_model:\\n- /tmp/local_model_nvme\\nlibrary_name: peft\\nmodel_name: /cache/loras/v3\\ntags:\\n- base_model:adapter:/tmp/local_model_nvme\\n- trl\\n---\\n# TRL auto card\\n", encoding="utf-8")',
          '    rep = _sanitize_checkpoint_hub_metadata(d, canonical_base_repo="", chosen_kind="lora", adapter_slug="ripple65b_instruct_tx_64k_v3", repo_target="dfstar/Ripple-65B-Preview-Baffle-tx64k-v3-lora")',
          '    assert rep["resolvedBase"] == "ricursiveAI/Ripple-65B-Preview", rep',
          '    md = (d / "README.md").read_text(encoding="utf-8")',
          '    assert "/tmp/local_model_nvme" not in md and "/cache/" not in md, md',
          '    assert "base_model: ricursiveAI/Ripple-65B-Preview" in md, md',
          '    assert "library_name: peft" in md, md',
          '    assert "## Chat Template Switches" in md and "--tokenizer dfstar/Ripple-65B-Preview-Baffle-tx64k-v3-lora" in md, md',
          '    ac = json.loads((d / "adapter_config.json").read_text(encoding="utf-8"))',
          '    assert ac["base_model_name_or_path"] == "ricursiveAI/Ripple-65B-Preview", ac',
          '    assert (d / "chat_template.jinja").is_file() and "<harness_mode " in (d / "chat_template.jinja").read_text(encoding="utf-8")',
          '    tc = json.loads((d / "tokenizer_config.json").read_text(encoding="utf-8"))',
          '    assert "<harness_mode " in tc.get("chat_template", ""), tc',
          '    assert tc.get("name_or_path") == "ricursiveAI/Ripple-65B-Preview", tc',
          'print("HUB_SANITIZE_OK")',
        ].join('\n'),
      ],
      { cwd: REPO_ROOT, encoding: 'utf8', windowsHide: true },
    );
    expect(sanRes.status, sanRes.stderr || sanRes.stdout).toBe(0);
    expect(sanRes.stdout).toContain('HUB_SANITIZE_OK');
  });

  it('guards 64k Ricursive SFT against MLP/SWA/CE OOM spikes and host torch deserialization failures', () => {
    const parsed64k = parseForgeTrainArgs([
      '-m',
      'ripple-65b-preview',
      '--from-adapter',
      'ripple65b_instruct_tx_v1',
      '--adapter',
      'ripple65b_instruct_tx_64k_v1',
      '--ctx',
      '64k',
      '--steps',
      '140',
      '--lr',
      '2e-5',
      '--no-dpo',
      '--gpu',
      '1xb300',
      '--16bit',
      '--merge',
    ]);
    expect(parsed64k.maxSeqLength).toBe(65536);
    expect(parsed64k.loadIn4bitMode).toBe('false');
    expect(parsed64k.merge16bit).toBe(true);
    expect(parsed64k.noDpo).toBe(true);

    const pyBin = resolveTestPython();
    const chk = spawnSync(
      pyBin,
      [
        '-c',
        [
          'import ast, pathlib, sys',
          'sys.path.insert(0, ".")',
          'src = pathlib.Path("baffle_modal/forge_trainer.py").read_text(encoding="utf-8")',
          'ast.parse(src, filename="baffle_modal/forge_trainer.py")',
          'from baffle_modal import forge_trainer',
          'patch_src = pathlib.Path("baffle_modal/forge_model_patches.py").read_text(encoding="utf-8")',
          'assert "_fast_mlp_rows_inner" in patch_src and "mlpGradSubCkpt" in patch_src',
          'assert "_gated_o_proj_rows" in patch_src',
          'assert "_SDPBackend.EFFICIENT_ATTENTION" in patch_src and "eff_bias_gqa" in patch_src',
          'assert "except torch.cuda.OutOfMemoryError:" in src',
          'assert "emergency_oom_save" in src',
          'assert "raise RuntimeError(f\\"CUDA OutOfMemoryError after step" in src',
          'print("RICURSIVE_64K_GUARD_OK")',
        ].join('\n'),
      ],
      { cwd: REPO_ROOT, encoding: 'utf8', windowsHide: true },
    );
    expect(chk.status, chk.stderr || chk.stdout).toBe(0);
    expect(chk.stdout).toContain('RICURSIVE_64K_GUARD_OK');
  });

  it('injects configurable self-correction into the autoregressive stream on repeated ops inside da_ops/bf_ops', async () => {
    const {
      detectOpenOpsEnvelopeRepeat,
      resolveOpRepeatInjectConfig,
      stripAbortedOpRescueSpans,
    } = await import('../src/baffle/modal_ephemeral.js');
    const { extractBfOps } = await import('../src/harness/parser.js');
    const davaiParserPath = path.resolve(REPO_ROOT, '..', 'davai', 'src', 'agent', 'parser.js');
    const extractDavaiOps = fs.existsSync(davaiParserPath)
      ? (await import(/* @vite-ignore */ pathToFileURL(davaiParserPath).href)).extract
      : null;

    // 1. Env var parsing (`DAVAI_OP_REPEAT_INJECT` / `BAFFLE_OP_REPEAT_INJECT` custom string, on/off, threshold)
    expect(resolveOpRepeatInjectConfig({}).enabled).toBe(true);
    expect(resolveOpRepeatInjectConfig({ DAVAI_OP_REPEAT_INJECT: 'off' }).enabled).toBe(false);
    const customCfg = resolveOpRepeatInjectConfig({
      DAVAI_OP_REPEAT_INJECT: 'Wait I just repeated an op in {fence}! Restarting cleanly:',
      DAVAI_OP_REPEAT_THRESHOLD: '1',
    });
    expect(customCfg).toMatchObject({
      enabled: true,
      promptTemplate: 'Wait I just repeated an op in {fence}! Restarting cleanly:',
      threshold: 1,
    });

    // 2. Detector triggers inside open JSON envelope, NEVER inside `--davai:1--` code payloads
    const repeatedEnv = [
      '```da_ops',
      '{"ops": [',
      '  {"op": "read", "path": "src/a.js"},',
      '  {"op": "read", "path": "src/stop.js"},',
      '  {"op": "read", "path": "src/stop.js"},',
      '  {"op": "read", "path": "src/stop.js"},',
    ].join('\n');
    const hit = detectOpenOpsEnvelopeRepeat(repeatedEnv, { threshold: 2 });
    expect(hit).not.toBeNull();
    expect(hit.fenceLang).toBe('da_ops');
    expect(hit.repeats).toBe(2);

    const payloadWithRepeats = [
      '```da_ops',
      '{"ops": [{"op": "write", "path": "src/x.js", "text": "@1"}]}',
      '--davai:1--',
      '{"op": "read", "path": "src/stop.js"}',
      '{"op": "read", "path": "src/stop.js"}',
      '{"op": "read", "path": "src/stop.js"}',
      '{"op": "read", "path": "src/stop.js"}',
    ].join('\n');
    expect(detectOpenOpsEnvelopeRepeat(payloadWithRepeats, { threshold: 2 })).toBeNull();

    // 3. End-to-end E2EE streaming rescue: aborts repeated `stop.js` loop, injects custom env prompt +
    //    `prefill_assistant` + `prefill_thinking`, and cleanly extracts the restarted `da_ops` block!
    const workerKp = await generateX25519Keypair();
    const seenCalls = [];
    const srv = http.createServer(async (req, res) => {
      const chunks = [];
      for await (const c of req) chunks.push(c);
      const body = JSON.parse(Buffer.concat(chunks).toString('utf8'));
      const plain = JSON.parse((await openSealed(body, workerKp.publicKey, workerKp.privateKey)).toString('utf8'));
      seenCalls.push(plain);
      const rk = Buffer.from(plain.replyKey, 'base64');
      res.writeHead(200, { 'content-type': 'application/x-ndjson' });
      const sendEv = async (seq, obj) => {
        const box = await aeadEncrypt(JSON.stringify(obj), rk, `baffle-stream-seq:${seq}`);
        res.write(JSON.stringify({ seq, ...box }) + '\n');
      };
      if (seenCalls.length === 1) {
        await sendEv(0, { t: 'thinking', delta: 'Inspecting dataset.js and client.js first.' });
        await sendEv(1, {
          t: 'text',
          delta:
            '```da_ops\n{"ops": [\n  {"op": "read", "path": "src/forge/dataset.js"},\n' +
            '  {"op": "read", "path": "src/harness/stop.js"},\n' +
            '  {"op": "read", "path": "src/harness/stop.js"},\n' +
            '  {"op": "read", "path": "src/harness/stop.js"},\n',
        });
        // Would continue repeating forever if not aborted:
        await sendEv(2, { t: 'text', delta: '  {"op": "read", "path": "src/harness/stop.js"},\n' });
        await sendEv(3, { t: 'stop', reason: 'end_turn' });
      } else {
        // Continuation pass receives `prefill_assistant` with closed fence + injected prompt and restarts cleanly!
        await sendEv(0, {
          t: 'text',
          delta:
            '```da_ops\n{"ops": [\n  {"op": "read", "path": "src/forge/dataset.js"},\n  {"op": "read", "path": "src/forge/client.js"}\n]}\n```',
        });
        await sendEv(1, { t: 'usage', in: 80800, out: 64 });
        await sendEv(2, { t: 'stop', reason: 'end_turn' });
      }
      res.end();
    });

    const prevEnv = process.env.DAVAI_OP_REPEAT_INJECT;
    process.env.DAVAI_OP_REPEAT_INJECT =
      'Wait, I just repeated an op! I need to end properly and restart the {fence} block correctly:';
    await new Promise((r) => srv.listen(0, '127.0.0.1', r));
    try {
      const port = srv.address().port;
      const mgr = new ModalEphemeralManager({ defaultModel: 'ripple-65b-preview', defaultGpu: '1xb300' });
      mgr.attachEndpoint({
        url: `http://127.0.0.1:${port}`,
        pubkeyBase64: workerKp.publicKey.toString('base64'),
        model: 'ricursiveAI/Ripple-65B-Preview',
        gpu: '1xb300',
      });

      let fullText = '';
      for await (const ev of mgr.asProviderAdapter().send({
        system: '# The da_ops protocol',
        messages: [{ role: 'user', content: [{ type: 'text', text: 'check SFT status' }] }],
        reasoningEffort: 'high',
        chatTemplateKwargs: { enable_ops: true, enable_tx: true, enable_engineer: true, enable_thinking: true },
      })) {
        if (ev.t === 'text') fullText += ev.delta;
      }

      expect(seenCalls).toHaveLength(2);
      expect(seenCalls[1].chat_template_kwargs.prefill_thinking).toBe('Inspecting dataset.js and client.js first.');
      expect(seenCalls[1].chat_template_kwargs.prefill_assistant).toContain('// [aborted: repeated op]\n```');
      expect(seenCalls[1].chat_template_kwargs.prefill_assistant).toContain(
        'Wait, I just repeated an op! I need to end properly and restart the da_ops block correctly:',
      );

      // Baffle parser (and sibling davai parser when checked out locally) ignores the aborted first block
      // and executes the clean restarted batch!
      const expectedOps = [
        { op: 'read', path: 'src/forge/dataset.js' },
        { op: 'read', path: 'src/forge/client.js' },
      ];
      const baffleParsed = extractBfOps(fullText);
      expect(baffleParsed.parseError).toBeNull();
      expect(baffleParsed.ops).toEqual(expectedOps);
      expect(baffleParsed.recovered).toContain('restarted after aborted repeated-op block');

      // Direct-prose fallback (when model decides no ops are needed after injection) also parses with 0 error!
      const proseOnlyAfterAbort =
        fullText.split('correctly:\n')[0] + 'correctly:\nYes — run a targeted long-context SFT stage.';
      const baffleProseParsed = extractBfOps(proseOnlyAfterAbort);
      expect(baffleProseParsed.parseError).toBeNull();
      expect(baffleProseParsed.ops).toBeNull();
      expect(baffleProseParsed.prose).toContain('Yes — run a targeted long-context SFT stage.');
      expect(baffleProseParsed.recovered).toBe('aborted repeated-op block');

      if (extractDavaiOps) {
        const davaiParsed = extractDavaiOps(fullText);
        expect(davaiParsed.parseError).toBeNull();
        expect(davaiParsed.ops).toEqual(expectedOps);
        expect(davaiParsed.recovered).toContain('restarted after aborted repeated-op block');

        const proseParsed = extractDavaiOps(proseOnlyAfterAbort);
        expect(proseParsed.parseError).toBeNull();
        expect(proseParsed.ops).toBeNull();
        expect(proseParsed.prose).toContain('Yes — run a targeted long-context SFT stage.');
      }

      // Multi-turn history scrubber removes the aborted block + injection line cleanly
      const scrubbedHistory = stripAbortedOpRescueSpans(fullText);
      expect(scrubbedHistory).not.toContain('// [aborted: repeated op]');
      expect(scrubbedHistory).toContain('"src/forge/client.js"');
    } finally {
      if (prevEnv === undefined) delete process.env.DAVAI_OP_REPEAT_INJECT;
      else process.env.DAVAI_OP_REPEAT_INJECT = prevEnv;
      await new Promise((r) => srv.close(r));
    }
  });

  it('supports live mid-<think> Act Now + preemptive steer + dynamic wheel thinkBudget via /v1/control', async () => {
    const workerKp = await generateX25519Keypair();
    const seenCalls = [];
    let releaseSlowThink;
    const slowThinkHold = new Promise((r) => {
      releaseSlowThink = r;
    });
    const seenAborts = [];

    const srv = http.createServer(async (req, res) => {
      const chunks = [];
      for await (const c of req) chunks.push(c);
      const body = JSON.parse(Buffer.concat(chunks).toString('utf8'));
      const plain = JSON.parse((await openSealed(body, workerKp.publicKey, workerKp.privateKey)).toString('utf8'));
      if (req.url === '/e2ee/abort') {
        seenAborts.push(plain);
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ ok: true, cancelled: 1 }));
        return;
      }
      seenCalls.push(plain);
      const rk = Buffer.from(plain.replyKey, 'base64');
      res.writeHead(200, { 'content-type': 'application/x-ndjson' });
      const sendEv = async (seq, obj) => {
        const box = await aeadEncrypt(JSON.stringify(obj), rk, `baffle-stream-seq:${seq}`);
        res.write(JSON.stringify({ seq, ...box }) + '\n');
      };

      if (seenCalls.length === 1) {
        await sendEv(0, { t: 'thinking', delta: 'Deliberating over five possible refactor plans...' });
        await slowThinkHold;
        if (!res.writableEnded) {
          await sendEv(1, { t: 'thinking', delta: 'More slow deliberation that got cut...' });
          res.end();
        }
      } else {
        await sendEv(0, {
          t: 'text',
          delta: '\x60\x60\x60da_ops\n{"ops":[{"op":"read","path":"src/ui/App.jsx"}]}\n\x60\x60\x60',
        });
        await sendEv(1, { t: 'usage', in: 12000, out: 35 });
        await sendEv(2, { t: 'stop', reason: 'end_turn' });
        res.end();
      }
    });

    await new Promise((r) => srv.listen(0, '127.0.0.1', r));
    try {
      const port = srv.address().port;
      const mgr = new ModalEphemeralManager({ defaultModel: 'ripple-65b-preview', defaultGpu: '1xb300' });
      mgr.attachEndpoint({
        url: `http://127.0.0.1:${port}`,
        pubkeyBase64: workerKp.publicKey.toString('base64'),
        model: 'ricursiveAI/Ripple-65B-Preview',
        gpu: '1xb300',
      });

      let gotFirstThink;
      const firstThinkP = new Promise((r) => {
        gotFirstThink = r;
      });
      let textOut = '';

      const streamTask = (async () => {
        for await (const ev of mgr.asProviderAdapter().send({
          system: '# The da_ops protocol',
          messages: [{ role: 'user', content: [{ type: 'text', text: 'refactor UI' }] }],
          reasoningEffort: 'high',
          chatTemplateKwargs: { enable_ops: true, enable_thinking: true },
        })) {
          if (ev.t === 'thinking') gotFirstThink();
          else if (ev.t === 'text') textOut += ev.delta;
        }
      })();

      await firstThinkP;
      const ctrlRes = mgr.control({ action: 'act_now', steerNote: 'just read src/ui/App.jsx first' });
      expect(ctrlRes.handledInStream).toBe(true);
      // Rapid multi-tick mouse-wheel shrink down to 0 (`512 -> 256 -> 0`) arriving during Pass 2's
      // TTFT window MUST stay idempotent (`handledInStream: true`) so davai never aborts Pass 2!
      for (const tb of [512, 256, 0]) {
        const wheelRes = mgr.control({ action: 'set_budgets', thinkBudget: tb });
        expect(wheelRes.handledInStream).toBe(true);
        expect(wheelRes.thinkBudgetTokens).toBe(tb);
      }
      releaseSlowThink();
      await streamTask;

      expect(seenCalls).toHaveLength(2);
      expect(seenCalls[0].cancelPrior).toBe(true);
      expect(seenCalls[1].cancelPrior).toBe(true);
      expect(seenCalls[1].streamId).not.toBe(seenCalls[0].streamId);
      expect(seenCalls[1].chat_template_kwargs.enable_thinking).toBe(false);
      expect(seenCalls[1].chat_template_kwargs.prefill_thinking).toContain(
        'Deliberating over five possible refactor plans...',
      );
      expect(seenCalls[1].chat_template_kwargs.prefill_thinking).toContain(
        '[Operator live steer — pivot immediately]: just read src/ui/App.jsx first',
      );
      expect(textOut).toContain('"src/ui/App.jsx"');
      expect(mgr.activeStreamCtrl).toBeNull();

      // Verify outer AbortSignal (`Esc` cancel) dispatches `/e2ee/abort` to free vLLM sequence slots immediately:
      const cancelAc = new AbortController();
      seenCalls.length = 0;
      const cancelTask = (async () => {
        for await (const ev of mgr.asProviderAdapter().send({
          system: 'sys',
          messages: [{ role: 'user', content: [{ type: 'text', text: 'long task' }] }],
          signal: cancelAc.signal,
        })) {
          if (ev.t === 'thinking' || ev.t === 'text') {
            cancelAc.abort();
          }
        }
      })().catch(() => {});
      await cancelTask;
      await new Promise((r) => setTimeout(r, 40));
      expect(seenAborts.length).toBeGreaterThanOrEqual(1);
      expect(seenAborts[0].op).toBe('abort');
      expect(seenAborts[0].streamId).toMatch(/^bf-/);
    } finally {
      releaseSlowThink?.();
      await new Promise((r) => srv.close(r));
    }
  });
});