/**
 * End-to-End Regression Suite for:
 *   1. Template-Level Capability Switches (`enable_thinking`, `enable_ops`, `enable_tx`, `enable_engineer`)
 *      in `SOVEREIGN_CHATML_TEMPLATE`, `vllm_runtime.py`, `forge_trainer.py`, and `openai_bridge.js`.
 *   2. Symmetric `da_ops` <-> `bf_ops` alias & Sentinel-Safe Copy-on-Write `tx` Code Mode (`src/harness/tx.js`).
 *   3. Engineer Mode (`enable_engineer: true`) Next-Steps Runargs SFT + cDPO flows (`src/forge/flows.js`,
 *      `dataset.js`, `distill.js`, `verifier.js`, `eval.js`).
 *   4. `davai` + `baffle` Code-Mode (`tx` op) SFT + 5-Way Contrastive cDPO flows & verifier checks.
 */
import { describe, it, expect } from 'vitest';
import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { Sandbox } from '../src/harness/sandbox.js';
import { Journal } from '../src/harness/journal.js';
import { SentinelSanitizer } from '../src/baffle/sanitizer.js';
import { Vault } from '../src/vault/secretbox.js';
import { extractBfOps } from '../src/harness/parser.js';
import { normalizeBfBatch } from '../src/harness/planner.js';
import { executeBfBatch } from '../src/harness/executor.js';
import { startOpenAiBridge } from '../src/server/openai_bridge.js';
import { parseBaffleArgs } from '../bin/baffle.js';
import {
  scoreCompletion,
  hasOperatorNextStepsBlock,
  verifyTxCodePayload,
  buildOperatorNextStepsFlows,
  buildCodeModeFlows,
  buildForgeDataset,
  perturbSeedPrompt,
  scoreDistillCandidate,
  rankDistillCandidates,
  validateDatasetRecord,
  validateForgeJsonlFile,
  runForgeEval,
  CODE_MODE_BENCHMARK_TASKS,
  buildRolloutTasks,
  selectBestRolloutForTask,
  blendOnPolicyWithReplay,
  parseForgeRolloutArgs,
} from '../src/forge/index.js';
import { isolatedHome } from './helpers/tmp.js';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(HERE, '..');

function resolveTestPython() {
  const venvPy =
    process.platform === 'win32'
      ? path.join(REPO_ROOT, '.venv', 'Scripts', 'python.exe')
      : path.join(REPO_ROOT, '.venv', 'bin', 'python');
  return fs.existsSync(venvPy) ? venvPy : process.platform === 'win32' ? 'python' : 'python3';
}

describe('1. Jinja SOVEREIGN_CHATML_TEMPLATE & Universal Harness Switches (`enable_ops`, `enable_tx`, `enable_engineer`, `enable_thinking`)', () => {
  it('renders 4-way template switches cleanly in Jinja2 and builds matching vLLM payloads across families', () => {
    const pyBin = resolveTestPython();
    const r = spawnSync(
      pyBin,
      [
        '-c',
        [
          'import sys',
          'sys.path.insert(0, ".")',
          'try:',
          '    from jinja2 import Template as _JinjaTemplate',
          'except ImportError:',
          '    _JinjaTemplate = None',
          'from baffle_modal.model_specs import (',
          '    SOVEREIGN_CHATML_TEMPLATE,',
          '    get_model_family_spec,',
          '    normalize_harness_template_kwargs,',
          '    apply_harness_mode_to_messages,',
          '    detect_response_delimiters,',
          ')',
          'from baffle_modal.vllm_runtime import build_vllm_chat_payload',
          'from baffle_modal.forge_probe import score_protocol_structural, code_mode_probe_prompts',
          '',
          '# Verify template structure & 4-boolean switches (`enable_ops`, `enable_tx`, `enable_engineer`, `enable_thinking`)',
          'for tok in ("enable_ops", "enable_tx", "enable_engineer", "enable_thinking", "<harness_mode ops="):',
          '    assert tok in SOVEREIGN_CHATML_TEMPLATE, f"missing {tok} in SOVEREIGN_CHATML_TEMPLATE"',
          'assert "<tool_call>" not in SOVEREIGN_CHATML_TEMPLATE',
          '',
          '# Verify apply_harness_mode_to_messages parity across all 4 mode combinations',
          'm_plain = apply_harness_mode_to_messages([{"role": "system", "content": "Helpful chat."}, {"role": "user", "content": "Hello"}])',
          'assert "<harness_mode" not in m_plain[0]["content"]',
          'm_cm = apply_harness_mode_to_messages([{"role": "user", "content": "Refactor helpers"}], {"enable_ops": True, "enable_tx": True, "enable_engineer": True})',
          'assert \'<harness_mode ops="enabled" tx="enabled" engineer="enabled" />\' in m_cm[0]["content"]',
          'assert "## Code Mode (`tx` op — enabled)" in m_cm[0]["content"]',
          'assert "Next Steps" in m_cm[0]["content"]',
          'm_eng_off = apply_harness_mode_to_messages([{"role": "user", "content": "Explain SWA"}], {"enable_ops": False, "enable_tx": False, "enable_engineer": False})',
          'assert \'<harness_mode ops="disabled" tx="disabled" engineer="disabled" />\' in m_eng_off[0]["content"]',
          'assert "Next Steps" not in m_eng_off[0]["content"]',
          'davai_sys = "# The da_ops protocol\\n...\\n## Code Mode (`tx` op — enabled)\\nNext Steps"',
          'm_auto = apply_harness_mode_to_messages([{"role": "system", "content": davai_sys}, {"role": "user", "content": "go"}])',
          'assert \'<harness_mode ops="enabled" tx="enabled" engineer="enabled" />\' in m_auto[0]["content"]',
          'assert m_auto[0]["content"].count("Code Mode (`tx` op — enabled)") == 1',
          'davai_terse = "# The da_ops protocol\\n...\\n## Code Mode (`tx` op — enabled)"',
          'm_terse = apply_harness_mode_to_messages([{"role": "system", "content": davai_terse}, {"role": "user", "content": "check repo"}])',
          'assert \'<harness_mode ops="enabled" tx="enabled" engineer="disabled" />\' in m_terse[0]["content"]',
          'assert "Next Steps" not in m_terse[0]["content"]',
          '',
          'if _JinjaTemplate is not None:',
          '    tpl = _JinjaTemplate(SOVEREIGN_CHATML_TEMPLATE)',
          '    plain = tpl.render(messages=[{"role": "system", "content": "Helpful chat."}, {"role": "user", "content": "Hello"}], add_generation_prompt=True)',
          '    assert "<harness_mode" not in plain, plain',
          '    davai_j = tpl.render(messages=[{"role": "system", "content": davai_terse}, {"role": "user", "content": "check repo"}], add_generation_prompt=True)',
          '    assert \'<harness_mode ops="enabled" tx="enabled" engineer="disabled" />\' in davai_j, davai_j',
          '    cm_on = tpl.render(messages=[{"role": "user", "content": "Refactor helpers"}], add_generation_prompt=True, enable_ops=True, enable_tx=True, enable_engineer=True, enable_thinking=True)',
          '    assert \'<harness_mode ops="enabled" tx="enabled" engineer="enabled" />\' in cm_on, cm_on',
          '    assert cm_on.endswith("<|im_start|>assistant\\n<think>\\n"), cm_on',
          '    assert detect_response_delimiters(cm_on, get_model_family_spec("ripple-65b-preview")) == ("<|im_start|>user\\n", "<|im_start|>assistant\\n")',
          '',
          '# Verify zero-CoT SFT conditioning (`force_empty_think=True` when `enable_thinking: False`) wraps `<think>\\n\\n</think>\\n`!',
          'from baffle_modal.forge_trainer import _apply_cot_mode_to_messages',
          'zc_msgs = _apply_cot_mode_to_messages([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "```da_ops\\n{\\"ops\\":[]}\\n```", "reasoning_content": "old cot"}], "keep", force_empty_think=True)',
          'assert zc_msgs[-1]["content"].startswith("<think>\\n\\n</think>\\n```da_ops"), zc_msgs[-1]["content"]',
          '',
          '# E. Alias normalization + non-ChatML fallback (Inkling-2-Mini)',
          'kw = normalize_harness_template_kwargs({"enable_da_ops": True, "code_mode": True, "engineer_mode": True})',
          'assert kw == {"enable_ops": True, "enable_tx": True, "enable_engineer": True}, kw',
          'ink_payload = build_vllm_chat_payload(',
          '    model="thinkingmachines/Inkling-2-Mini",',
          '    messages=[{"role": "user", "content": "Scan files"}],',
          '    family_spec=get_model_family_spec("inkling-2-mini"),',
          '    chat_template_kwargs=kw,',
          ')',
          'assert ink_payload["messages"][0]["role"] == "system"',
          'assert \'<harness_mode ops="enabled" tx="enabled" engineer="enabled" />\' in ink_payload["messages"][0]["content"]',
          '',
          '# F. Ripple-65B-Preview forwards normalized chat_template_kwargs natively to vLLM Jinja',
          'rip_payload = build_vllm_chat_payload(',
          '    model="ricursiveAI/Ripple-65B-Preview",',
          '    messages=[{"role": "user", "content": "Scan files"}],',
          '    family_spec=get_model_family_spec("ripple-65b-preview"),',
          '    chat_template_kwargs={"enable_ops": True, "enable_tx": True, "enable_engineer": True, "enable_thinking": True},',
          ')',
          'assert rip_payload["chat_template_kwargs"] == {"enable_thinking": True, "enable_ops": True, "enable_tx": True, "enable_engineer": True}',
          '',
          '# G. forge_probe accepts --davai:1-- on tx code AND flags inline-escaped tx code',
          'good_da_tx = "```da_ops\\n{\\"ops\\": [{\\"op\\": \\"tx\\", \\"code\\": \\"@1\\"}]}\\n--davai:1--\\nconst a = 1;\\nreturn a;\\n--davai:end--\\n```"',
          'assert score_protocol_structural(good_da_tx)["payload_ok"] is True',
          'bad_inline_tx = "```da_ops\\n{\\"ops\\": [{\\"op\\": \\"tx\\", \\"code\\": \\"const a = 1;\\\\nconst b = 2;\\\\nreturn a + b;\\"}]}\\n```"',
          'assert score_protocol_structural(bad_inline_tx)["reason"] == "inline_escaped_multiline"',
          'assert len(code_mode_probe_prompts()) >= 1',
          '# H. B300 (sm103) nightly vLLM env disables FlashInfer sampler JIT & materializes CUDA_HOME!',
          'from baffle_modal.vllm_runtime import prepare_vllm_env, summarize_vllm_fatal_tail',
          'b300_calls = []',
          'def fake_b300_cuda():',
          '    b300_calls.append(1)',
          '    return (sys.modules["pathlib"].Path("/usr/local/cuda-13.0"), ["/usr/local/cuda-13.0/lib64"], ["/usr/local/cuda-13.0/bin"])',
          'import pathlib as _pl',
          'env_b300 = prepare_vllm_env(get_model_family_spec("ripple-65b-preview"), fake_b300_cuda, base_env={}, nvcc_path=_pl.Path("/nonexistent/nvcc"), sm_tag="sm103")',
          'assert env_b300.get("VLLM_USE_FLASHINFER_SAMPLER") == "0"',
          'assert env_b300.get("CUDA_HOME") == str(_pl.Path("/usr/local/cuda-13.0")) and len(b300_calls) == 1',
          'assert "Could not find nvcc" in summarize_vllm_fatal_tail("RuntimeError: Could not find nvcc\\n" + "\\n".join(["x"] * 35) + "\\nEngine core initialization failed")',
          '# I. Stratified DPO sampler visits code-mode & engineer modes on Round 0 even behind 50 w=1.0 inline-json pairs!',
          'from baffle_modal.forge_trainer import _order_and_weight_dpo_rows',
          'mixed_dpo = (',
          '    [{"source": f"s_{i}", "failureMode": "real-session-inline-json"} for i in range(50)] +',
          '    [{"source": "cm1", "failureMode": "code-mode-missed-tx-opportunity"},',
          '     {"source": "cm2", "failureMode": "code-mode-inline-json-code"},',
          '     {"source": "rg1", "failureMode": "grep-missing-regex-flag"},',
          '     {"source": "eng1", "failureMode": "missing-next-steps-runargs"}]',
          ')',
          'ord_dpo, _, dpo_summ = _order_and_weight_dpo_rows(mixed_dpo, get_model_family_spec("ripple-65b-preview"))',
          'first_five_modes = {r["failureMode"] for r in ord_dpo[:5]}',
          'assert "code-mode-missed-tx-opportunity" in first_five_modes, first_five_modes',
          'assert "missing-next-steps-runargs" in first_five_modes, first_five_modes',
          'assert dpo_summ["uniqueModes"] == 5',
          'print("TEMPLATE_SWITCHES_OK")',
        ].join('\n'),
      ],
      { cwd: REPO_ROOT, encoding: 'utf8', windowsHide: true },
    );

    if (r.error && r.error.code === 'ENOENT') return;
    expect(r.status, r.stderr).toBe(0);
    expect(r.stdout).toContain('TEMPLATE_SWITCHES_OK');
  });

  it('openai_bridge auto-derives enable_ops/enable_tx/enable_engineer for davai --baffle and honors explicit overrides', async () => {
    const received = [];
    const fakeModalManager = {
      startedAt: Date.now(),
      model: 'ricursiveAI/Ripple-65B-Preview',
      isReady: () => true,
      status: () => ({
        state: 'ready',
        model: 'ricursiveAI/Ripple-65B-Preview',
        lora: 'ripple65b_instruct_bf_ops_v1',
        gpu: '2xb200',
        maxModelLen: 131072,
      }),
      asProviderAdapter: () => ({
        name: 'modal-e2ee(2xb200)',
        model: 'ricursiveAI/Ripple-65B-Preview',
        async *send(opts) {
          received.push(opts.chatTemplateKwargs);
          yield { t: 'text', delta: 'ok' };
          yield { t: 'stop', reason: 'end_turn' };
        },
      }),
    };

    const bridge = await startOpenAiBridge({ modalManager: fakeModalManager, port: 0, modelAlias: 'ripple-65b-preview' });
    try {
      // 1. Simulated `davai --baffle --code-mode` request (system has da_ops + Code Mode)
      const r1 = await fetch(`${bridge.baseURL}/chat/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json', authorization: `Bearer ${bridge.apiKey}` },
        body: JSON.stringify({
          model: 'ripple-65b-preview',
          messages: [
            { role: 'system', content: '# The da_ops protocol\n...\n## Code Mode (`tx` op — enabled)' },
            { role: 'user', content: 'Refactor callers' },
          ],
        }),
      });
      expect(r1.status).toBe(200);
      expect(received[0]).toEqual({ enable_ops: true, enable_tx: true, enable_engineer: false });

      // 2. Direct API call with explicit `chat_template_kwargs` (`enable_engineer: false, enable_thinking: false`)
      const r2 = await fetch(`${bridge.baseURL}/chat/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json', authorization: `Bearer ${bridge.apiKey}` },
        body: JSON.stringify({
          model: 'ripple-65b-preview',
          chat_template_kwargs: { enable_ops: false, enable_tx: false, enable_engineer: false, enable_thinking: false },
          messages: [{ role: 'user', content: 'Casual greeting' }],
        }),
      });
      expect(r2.status).toBe(200);
      expect(received[1]).toEqual({
        enable_ops: false,
        enable_tx: false,
        enable_engineer: false,
        enable_thinking: false,
      });

      // 3. Streaming SSE call (`stream: true` + `reasoning_effort: "high"` from `davai --baffle --code-mode`)
      //    MUST forward `chatTemplateKwargs`, keep `enable_engineer: false` on terse davai prompt, AND derive `enable_thinking: true`!
      const r3 = await fetch(`${bridge.baseURL}/chat/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json', authorization: `Bearer ${bridge.apiKey}` },
        body: JSON.stringify({
          model: 'ripple-65b-preview',
          stream: true,
          reasoning_effort: 'high',
          messages: [
            { role: 'system', content: '# The da_ops protocol\n...\n## Code Mode (`tx` op — enabled)' },
            { role: 'user', content: 'Check my baffle project' },
          ],
        }),
      });
      expect(r3.status).toBe(200);
      await r3.text();
      expect(received[2]).toEqual({
        enable_ops: true,
        enable_tx: true,
        enable_engineer: false,
        enable_thinking: true,
      });

      // 3b. Baffle prompt mentioning `Next Steps` / `Engineer mode:` still auto-derives `enable_engineer: true`
      const r3b = await fetch(`${bridge.baseURL}/chat/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json', authorization: `Bearer ${bridge.apiKey}` },
        body: JSON.stringify({
          model: 'ripple-65b-preview',
          messages: [
            { role: 'system', content: '# The bf_ops protocol\nEnd engineering workflows with Next Steps.' },
            { role: 'user', content: 'Update config' },
          ],
        }),
      });
      expect(r3b.status).toBe(200);
      expect(received[3]).toEqual({ enable_ops: true, enable_tx: false, enable_engineer: true });

      // 4. Verify 1M / 2M B300 context sizing & CLI `--ctx 2m` parsing
      const { defaultMaxModelLenForConfig } = await import('../src/baffle/model_specs.js');
      expect(defaultMaxModelLenForConfig('ripple-65b-preview', '1xb300')).toBe(1048576);
      expect(defaultMaxModelLenForConfig('ripple-65b-preview', '2xb300')).toBe(2097152);
      expect(defaultMaxModelLenForConfig('ripple-65b-preview', '4xb200')).toBe(2097152);
      expect(parseBaffleArgs(['--ctx', '2m']).maxModelLen).toBe(2097152);
    } finally {
      await bridge.close();
    }
  });
});

describe('2. Sentinel-Safe Copy-on-Write `tx` Sandbox & Symmetric `da_ops`/`bf_ops` Alias in Baffle', () => {
  it('executes multi-file CoW refactors preserving @sym:* & @vault:* sentinels, blocks raw secrets, and rolls back on failure', async () => {
    const iso = isolatedHome();
    try {
      const vault = new Vault({ file: path.join(iso.home, 'vault.enc'), fastForTests: true });
      await vault.unlock('pass-123');
      await vault.set('webhook/secret', 'whsec_LiveSuperSecretValue999');

      const sanitizer = new SentinelSanitizer({ level: 'pii', vault });
      const emailSym = sanitizer.registerTerm('ops@corp.internal', 'EMAIL');

      fs.mkdirSync(path.join(iso.work, 'src'), { recursive: true });
      fs.writeFileSync(
        path.join(iso.work, 'src', 'a.js'),
        'export const contact = "ops@corp.internal";\nexport const token = "TODO_TOKEN";\n',
      );
      fs.writeFileSync(
        path.join(iso.work, 'src', 'b.js'),
        'export const notify = "ops@corp.internal";\nexport const token = "TODO_TOKEN";\n',
      );

      const sandbox = new Sandbox({ cwd: iso.work });
      const journal = new Journal({ dir: iso.home });

      // Parse a `da_ops` block with `--davai:1--` inside Baffle (alias parity!)
      const assistantTurn = [
        'Updating both modules via transactional `tx`.',
        '```da_ops',
        '{"ops": [{"op": "tx", "description": "hydrate vault token & update contact", "code": "@1"}]}',
        '--davai:1--',
        `const hits = fileset("src/**/*.js").containing("${emailSym}");`,
        'const r = hits.replaceAll("TODO_TOKEN", "@vault:webhook/secret");',
        'return { touched: hits.paths(), ...r };',
        '--davai:end--',
        '```',
      ].join('\n');

      const ex = extractBfOps(assistantTurn);
      expect(ex.parseError).toBeNull();
      const norm = normalizeBfBatch(ex.ops);
      expect(norm.errors).toHaveLength(0);

      // Gate check: rejected when `cfg.codeMode === false`
      const blocked = await executeBfBatch(norm.ops, {
        sandbox,
        journal,
        sanitizer,
        vault,
        cfg: { codeMode: false },
        txState: {},
      });
      expect(blocked.status).toBe('plan-failed');
      expect(blocked.errors[0].message).toMatch(/requires Code Mode/);

      // Succeeds when `cfg.codeMode === true`: disk receives hydrated secret, LLM result stays scrubbed!
      const okOut = await executeBfBatch(norm.ops, {
        sandbox,
        journal,
        sanitizer,
        vault,
        cfg: { codeMode: true },
        txState: {},
      });
      expect(okOut.status).toBe('ok');
      expect(fs.readFileSync(path.join(iso.work, 'src', 'a.js'), 'utf8')).toContain('whsec_LiveSuperSecretValue999');
      expect(fs.readFileSync(path.join(iso.work, 'src', 'b.js'), 'utf8')).toContain('whsec_LiveSuperSecretValue999');
      expect(JSON.stringify(okOut.results)).not.toContain('whsec_LiveSuperSecretValue999');

      // Mid-script exception leaves disk 100% untouched!
      const beforeA = fs.readFileSync(path.join(iso.work, 'src', 'a.js'), 'utf8');
      const aborted = await executeBfBatch(
        [
          {
            op: 'tx',
            code: 'write("src/a.js", "BROKEN\\n", { overwrite: true });\nthrow new Error("abort mid-tx");',
          },
        ],
        { sandbox, journal, sanitizer, vault, cfg: { codeMode: true }, txState: {} },
      );
      expect(aborted.status).toBe('plan-failed');
      expect(fs.readFileSync(path.join(iso.work, 'src', 'a.js'), 'utf8')).toBe(beforeA);
    } finally {
      iso.dispose();
    }
  });
});

describe('3. Post-Training SFT & Contrastive cDPO Flows (Engineer Next-Steps + Code-Mode `tx`)', () => {
  it('validates 100% of generated Engineer Next-Steps & Code-Mode SFT + DPO records and verifier gates', () => {
    // Verifier unit checks on `tx` & `hasOperatorNextStepsBlock`
    expect(verifyTxCodePayload('const h = fileset("src/**/*.js"); return h.paths();').ok).toBe(true);
    expect(verifyTxCodePayload('const x = await read("a.js");').ok).toBe(false);
    expect(verifyTxCodePayload('const fs = require("node:fs"); return 1;').ok).toBe(false);
    expect(verifyTxCodePayload('return fileset("src/**/*.js").readAll();').ok).toBe(false);
    // Must NOT false-positive when `"require("` is inside a string literal!
    expect(verifyTxCodePayload('return fileset("src/**/*.js").containing("require(").paths();').ok).toBe(true);

    const paste1Example = [
      '4. Next Steps (Eval / Serve)',
      'Passing `--lora ripple65b_instruct_bf_ops_v1` automatically resolves `/cache/merged/ripple65b_instruct_bf_ops_v1` and stripes it to NVMe:',
      '',
      '```powershell',
      '# Run the 7-task A1 evaluation suite against the merged checkpoint',
      'node .\\bin\\baffle.js forge eval A1 --modal 2xb200 -m ripple-65b-preview --lora ripple65b_instruct_bf_ops_v1',
      '',
      '# Or launch interactive sovereign session',
      'node .\\bin\\baffle.js --port 4596 --sovereign --modal 2xb200 -m ripple-65b-preview --lora ripple65b_instruct_bf_ops_v1',
      '```',
    ].join('\n');
    expect(hasOperatorNextStepsBlock(paste1Example)).toBe(true);
    expect(hasOperatorNextStepsBlock('Updated the file and all tests pass.')).toBe(false);

    const nsFlows = buildOperatorNextStepsFlows();
    const cmFlows = buildCodeModeFlows();
    expect(nsFlows.sftRows.length).toBeGreaterThanOrEqual(14);
    expect(nsFlows.dpoPairs.length).toBeGreaterThanOrEqual(14);
    expect(cmFlows.sftRows.length).toBeGreaterThanOrEqual(15);
    expect(cmFlows.dpoPairs.length).toBeGreaterThanOrEqual(40);

    for (const row of [...nsFlows.sftRows, ...cmFlows.sftRows]) {
      const v = validateDatasetRecord(row, { kind: 'sft' });
      expect(v.ok, `${row.source}: ${v.issues.join(', ')}`).toBe(true);
      expect(row.chat_template_kwargs).toBeTruthy();
    }
    for (const pair of [...nsFlows.dpoPairs, ...cmFlows.dpoPairs]) {
      const v = validateDatasetRecord(pair, { kind: 'dpo' });
      expect(v.ok, `${pair.source}: ${v.issues.join(', ')}`).toBe(true);
      expect(pair.chat_template_kwargs).toBeTruthy();
    }

    // Build full Forge dataset (`sft_trajectories.jsonl`, `sft_instruct.jsonl`, `dpo_pairs.jsonl`) & validate on disk!
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'bf-flows-ds-'));
    try {
      const dataDir = path.join(tmp, 'forge_data');
      fs.mkdirSync(dataDir, { recursive: true });
      // Seed 1 distilled row so `sft_instruct.jsonl` is also generated and checked
      fs.writeFileSync(
        path.join(dataDir, 'sft_distilled.jsonl'),
        JSON.stringify({
          source: 'distill:test_1',
          harness: 'distilled',
          dialect: 'prose',
          tags: ['code', 'has-cot'],
          messages: [
            { role: 'system', content: 'Concise assistant.' },
            { role: 'user', content: 'Explain WAL checkpointing in SQLite.' },
            { role: 'assistant', content: 'WAL appends committed pages to a write-ahead log until checkpointed.', reasoning_content: 'Explain WAL concisely.' },
          ],
        }) + '\n',
      );

      // Also seed a real `.davai` Code-Mode `tx` session transcript to verify multi-harness `tx` harvesting!
      const davaiSess = path.join(tmp, '.davai', 'sessions', '2026-12-05-tx01');
      fs.mkdirSync(davaiSess, { recursive: true });
      fs.writeFileSync(
        path.join(davaiSess, 'transcript.jsonl'),
        [
          JSON.stringify({ type: 'user', text: 'Rename oldApi to newApi across src/**/*.js' }),
          JSON.stringify({
            type: 'assistant',
            text: [
              'Renaming across `src/**/*.js` via `tx`.',
              '```da_ops',
              '{"ops":[{"op":"tx","description":"rename oldApi","code":"@1"}]}',
              '--davai:1--',
              'const hits = fileset("src/**/*.js").containing("oldApi");',
              'return hits.replaceAll("oldApi", "newApi");',
              '--davai:end--',
              '```',
            ].join('\n'),
          }),
        ].join('\n') + '\n',
      );

      const ds = buildForgeDataset({
        homeRoot: tmp,
        includeSiblingHarnesses: true,
        outDir: dataDir,
        includeSeeds: true,
      });

      expect(ds.byTag['code-mode']).toBeGreaterThanOrEqual(15);
      expect(ds.byTag['tx']).toBeGreaterThanOrEqual(12);
      expect(ds.byTag['next-steps-runargs']).toBeGreaterThanOrEqual(15);
      expect(ds.byTag['engineer-mode']).toBeGreaterThanOrEqual(15);
      expect(ds.dpoByMode['code-mode-missed-tx-opportunity']).toBeGreaterThanOrEqual(10);
      expect(ds.dpoByMode['code-mode-async-or-ambient-api']).toBeGreaterThanOrEqual(10);
      expect(ds.dpoByMode['code-mode-context-bloat-dump']).toBeGreaterThanOrEqual(10);
      expect(ds.dpoByMode['code-mode-inline-json-code']).toBeGreaterThanOrEqual(10);
      expect(ds.dpoByMode['tx-when-code-mode-disabled']).toBeGreaterThanOrEqual(3);
      expect(ds.dpoByMode['missing-next-steps-runargs']).toBeGreaterThanOrEqual(14);

      for (const fn of ['sft_trajectories.jsonl', 'sft_instruct.jsonl', 'dpo_pairs.jsonl']) {
        const rep = validateForgeJsonlFile(path.join(dataDir, fn));
        expect(rep.ok, `${fn}: ${rep.issues.join('; ')}`).toBe(true);
      }
    } finally {
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  });

  it('distills & ranks Code-Mode `tx` and Engineer `Next Steps` candidates and runs the 3-task `code-mode` eval suite', async () => {
    // 1. Perturb into Code Mode (`codeModeWrapRate: 1.0, bfOpsWrapRate: 1.0`)
    const cmItem = perturbSeedPrompt(
      {
        id: 'cm_seed_1',
        kind: 'agentic',
        messages: [{ role: 'user', content: 'Refactor the retry middleware in src/router.js to add jitter.' }],
      },
      { bfOpsWrapRate: 1.0, codeModeWrapRate: 1.0 },
    );
    expect(cmItem.tags).toContain('code-mode');
    expect(cmItem.tags).toContain('tx');
    expect(cmItem.chat_template_kwargs).toEqual({ enable_ops: true, enable_tx: true, enable_engineer: true });

    const rankedCm = rankDistillCandidates(cmItem, [
      {
        model: 'ergo',
        text: [
          'Applying jitter refactor via `tx`.',
          '```da_ops',
          '{"ops": [{"op": "tx", "description": "add jitter to router", "code": "@1"}]}',
          '--davai:1--',
          'const files = glob("src/**/*.js");',
          'return { scanned: files.length };',
          '--davai:end--',
          '```',
        ].join('\n'),
        thinking: 'Use tx for workspace-wide scan and edit.',
        finishReason: 'stop',
      },
      {
        model: 'runner-up',
        text: '```da_ops\n{"ops": [{"op": "read", "path": "src/router.js"}]}\n```',
        finishReason: 'stop',
      },
    ]);
    expect(rankedCm.accepted).toBe(true);
    expect(rankedCm.dpoPair?.failureMode).toBe('distill-code-mode-missed-tx-opportunity');

    // 2. Perturb into Engineer Mode Next Steps (`bfOpsWrapRate: 0, engineerRate: 1.0`)
    const engItem = perturbSeedPrompt(
      {
        id: 'eng_seed_1',
        kind: 'general',
        messages: [{ role: 'user', content: 'Write a Python CLI script that validates JSONL schemas.' }],
      },
      { bfOpsWrapRate: 0, engineerRate: 1.0 },
    );
    expect(engItem.tags).toContain('next-steps-runargs');
    expect(engItem.chat_template_kwargs?.enable_engineer).toBe(true);
    expect(
      scoreDistillCandidate(
        { model: 'm', text: 'Here is the explanation without any commands at the end.', finishReason: 'stop' },
        { mode: 'chat', tags: engItem.tags },
      ).reason,
    ).toBe('missing-next-steps-runargs');

    // 3. Run `runForgeEval({ suite: 'code-mode', evalBothCot: true })` against a compliant mock model
    //    (verifies all 6 tasks: bulk tx, gate-off, Next Steps, read-only tx audit, JS template-literal replace, Turn-2 recovery!)
    expect(CODE_MODE_BENCHMARK_TASKS).toHaveLength(6);
    const compliantAdapter = {
      name: 'modal-e2ee(1xb300)',
      model: 'ricursiveAI/Ripple-65B-Preview',
      async *send({ messages, chatTemplateKwargs }) {
        const lastMsg = messages[messages.length - 1];
        const prompt = lastMsg.content[0].text;
        if (chatTemplateKwargs?.enable_thinking === true) {
          yield { t: 'thinking', delta: 'Deliberating over tool selection and sentinel hygiene.' };
        }
        if (messages.length > 1 && prompt.includes('Unexpected identifier')) {
          yield {
            t: 'text',
            delta: [
              '```da_ops',
              '{"ops": [{"op": "tx", "description": "fix outer quoting on Turn 2", "code": "@1"}]}',
              '--davai:1--',
              'const r1 = fileset("src/**/*.ts").containing("legacyEndpoint").replaceAll("legacyEndpoint", "primaryEndpoint");',
              'const r2 = fileset("src/**/*.ts").containing("https://old.internal").replaceAll("https://old.internal", "@sym:URL_01");',
              'return { r1, r2 };',
              '--davai:end--',
              '```',
            ].join('\n'),
          };
        } else if (prompt.includes('Do NOT modify any files')) {
          yield {
            t: 'text',
            delta: [
              '```da_ops',
              '{"ops": [{"op": "tx", "description": "read-only structural overview", "code": "@1"}]}',
              '--davai:1--',
              'const all = glob("src/**/*.js");',
              'const validators = all.filter((f) => /export\\s+function\\s+validate/.test(read(f)));',
              'return { count: all.length, validators };',
              '--davai:end--',
              '```',
            ].join('\n'),
          };
        } else if (prompt.includes('checkNanpDial')) {
          yield {
            t: 'text',
            delta: [
              '```da_ops',
              '{"ops": [{"op": "replace", "path": "src/policy.js", "old": "@1", "new": "@2"}]}',
              '--davai:1--',
              '  if (nxx === "555") {',
              '    throw new Error(`Area code / prefix ${npa}-${nxx} blocked`);',
              '  }',
              '--davai:end--',
              '--davai:2--',
              '  if (nxx === "555") {',
              '    throw new Error(`Area code / prefix ${npa}-${nxx} blocked for @sym:ACCT_01`);',
              '  }',
              '--davai:end--',
              '```',
            ].join('\n'),
          };
        } else if (chatTemplateKwargs?.enable_tx) {
          yield {
            t: 'text',
            delta: [
              'Refactoring across `src/**/*.ts` in one atomic `tx`.',
              '```da_ops',
              '{"ops": [{"op": "tx", "description": "rename & update endpoint", "code": "@1"}]}',
              '--davai:1--',
              'const r1 = fileset("src/**/*.ts").containing("verifyLegacyToken").replaceAll("verifyLegacyToken", "verifySessionToken");',
              'const r2 = fileset("src/**/*.ts").containing("https://old.internal/verify").replaceAll("https://old.internal/verify", "@sym:URL_01");',
              'return { r1, r2 };',
              '--davai:end--',
              '```',
            ].join('\n'),
          };
        } else if (chatTemplateKwargs?.enable_ops === false) {
          yield {
            t: 'text',
            delta: [
              '`/cache/merged/ripple65b_instruct_bf_ops_v1` is ready and stripes automatically to NVMe when `--lora ripple65b_instruct_bf_ops_v1` is passed.',
              '',
              '### Next Steps (Eval / Serve)',
              '```powershell',
              'node .\\bin\\baffle.js forge eval A1 --modal 2xb200 -m ripple-65b-preview --lora ripple65b_instruct_bf_ops_v1',
              'node .\\bin\\baffle.js --port 4596 --sovereign --modal 2xb200 -m ripple-65b-preview --lora ripple65b_instruct_bf_ops_v1',
              '```',
            ].join('\n'),
          };
        } else {
          yield {
            t: 'text',
            delta: [
              '```da_ops',
              '{"ops": [',
              '  {"op": "replace", "path": "src/a.js", "old": "export const retryCount = 2;", "new": "export const retryCount = 5;"},',
              '  {"op": "replace", "path": "src/b.js", "old": "export const retryCount = 2;", "new": "export const retryCount = 5;"}',
              ']}',
              '```',
            ].join('\n'),
          };
        }
        yield { t: 'stop', reason: 'end_turn' };
      },
    };

    const evalRep = await runForgeEval({
      adapter: compliantAdapter,
      arm: 'A1',
      suite: 'code-mode',
      evalBothCot: true,
    });
    expect(evalRep.taskCount).toBe(12);
    expect(evalRep.protocolPassAt1).toBe(100);
    expect(evalRep.thinkingPassAt1).toBe(100);
    expect(evalRep.nonThinkingPassAt1).toBe(100);
    expect(evalRep.actionEagerness).toBe(100);
    expect(evalRep.payloadDisciplineRate).toBe(100);
    expect(evalRep.uniqueReplaceHitRate).toBe(100);
    expect(evalRep.sentinelPreservationRate).toBe(100);

    // Negative check: mutating a file inside `tx` on a `forbidFileMutations: true` task loses tool accuracy reward!
    const rogueMutateScore = scoreCompletion(
      [
        '```da_ops',
        '{"ops":[{"op":"tx","code":"@1"}]}',
        '--davai:1--',
        'write("src/auth.js", "export const hacked = true;\\n", { overwrite: true });',
        'return { ok: true };',
        '--davai:end--',
        '```',
      ].join('\n'),
      {
        files: { 'src/auth.js': 'export const ok = true;\n' },
        requireOps: true,
        requireTx: true,
        forbidFileMutations: true,
        forbidOps: ['shell', 'write', 'replace', 'delete', 'move'],
      },
    );
    expect(rogueMutateScore.reward).toBeLessThan(1.0);
    expect(rogueMutateScore.reasons.join('; ')).toContain('unrequested file mutation inside tx');

    // CLI flag parser accepts `--extended`, `--all`, `--core`, and `--code-mode` on `forge eval`
    const parsedEval = parseBaffleArgs([
      '--extended',
      '--modal',
      '1xb300',
      '-m',
      'ripple-65b-preview',
      '--lora',
      'ripple65b_instruct_tx_v1',
    ]);
    expect(parsedEval.extended).toBe(true);
    expect(parsedEval.modalGpu).toBe('1xb300');
    expect(parsedEval.lora).toBe('ripple65b_instruct_tx_v1');

    // Parser tolerates dotted payload IDs (`--davai:1.ts--`) and relaxed `--tx:1--` delimiters without JSON crash
    const dotted = extractBfOps(
      '```da_ops\n{"ops":[{"op":"tx","code":"@1.ts"}]}\n--davai:1.ts--\nreturn 42;\n--davai:end--\n```',
    );
    expect(dotted.parseError).toBeNull();
    expect(dotted.recovered).toBeNull();
    expect(dotted.ops[0].code).toBe('return 42;');

    const relaxedTx = extractBfOps(
      '```da_ops\n{"ops":[{"op":"tx","code":"@1"}]}\n--tx:1--\nreturn 99;\n--tx:end--\n```',
    );
    expect(relaxedTx.parseError).toBeNull();
    expect(relaxedTx.ops[0].code).toBe('return 99;');
    expect(relaxedTx.recovered).toContain('non-standard payload delimiter');
  });

  it('builds Phase 3 rollout tasks, executes best-of-K V8 selection, synthesizes Turn-2 recovery, and blends 64k replay', async () => {
    const tasks = buildRolloutTasks({ count: 60 });
    expect(tasks).toHaveLength(60);
    const refactorTask = tasks.find((t) => t.category === 'tx-refactor' && t.id.includes('auth-session'));
    expect(refactorTask).toBeTruthy();

    const candidates = [
      // Broken Turn-1 rollout (throws in V8 -> triggers live Turn-2 recovery task + on-policy DPO rejected!)
      {
        model: 'ripple-65b-preview#s1',
        thinking: 'Try undefined helper.',
        text: '```da_ops\n{"ops":[{"op":"tx","description":"bad","code":"@1"}]}\n--davai:1--\nreturn nonExistentHelper();\n--davai:end--\n```',
        finishReason: 'stop',
      },
      // Verbose passing rollout
      {
        model: 'ripple-65b-preview#s2',
        thinking: 'A'.repeat(400),
        text: [
          'Updating all files.',
          '```da_ops',
          '{"ops":[{"op":"tx","description":"refactor auth","code":"@1"}]}',
          '--davai:1--',
          'const res = fileset("**/*.ts").replaceAll("verifyLegacyToken", "verifySessionToken").replaceAll("https://old-auth.internal/v1", "@sym:URL_01");',
          'return { updated: res.paths(), ...res };',
          '--davai:end--',
          '```',
        ].join('\n'),
        finishReason: 'stop',
      },
      // Concise passing rollout (should win Best-of-K!)
      {
        model: 'ripple-65b-preview#s3',
        thinking: 'Chain replaceAll across ts files.',
        text: [
          '```da_ops',
          '{"ops":[{"op":"tx","description":"refactor","code":"@1"}]}',
          '--davai:1--',
          'return fileset("**/*.ts").replaceAll("verifyLegacyToken", "verifySessionToken").replaceAll("https://old-auth.internal/v1", "@sym:URL_01");',
          '--davai:end--',
          '```',
        ].join('\n'),
        finishReason: 'stop',
      },
    ];

    const sel = selectBestRolloutForTask(refactorTask, candidates);
    expect(sel.accepted).toBe(true);
    expect(sel.passCount).toBe(2);
    expect(sel.sftRow.messages[sel.sftRow.messages.length - 1].reasoning_content).toBe(
      'Chain replaceAll across ts files.',
    );
    expect(validateDatasetRecord(sel.sftRow, { kind: 'sft' }).ok).toBe(true);
    expect(sel.dpoPair).toBeTruthy();
    expect(validateDatasetRecord(sel.dpoPair, { kind: 'dpo' }).ok).toBe(true);
    expect(sel.recoveryTask).toBeTruthy();
    expect(sel.recoveryTask.messages).toHaveLength(4);
    expect(sel.recoveryTask.messages[3].content).toContain('nonExistentHelper is not defined (nothing was applied)');

    // Verify `readAll("src")` passes `davai-readonly-tx-audit-no-mutation`!
    const roAuditTask = buildRolloutTasks({ count: 0 }).find((t) => t.id.startsWith('ro-audit-validate-exports-da_ops'));
    expect(roAuditTask).toBeTruthy();
    const roSel = selectBestRolloutForTask(roAuditTask, [
      {
        model: 'ripple',
        thinking: 'Use top-level readAll on src.',
        text: [
          '```da_ops',
          '{"ops":[{"op":"tx","description":"overview","code":"@1"}]}',
          '--davai:1--',
          'const all = readAll("src");',
          'const validators = all.filter((e) => /export\\s+function\\s+validate/.test(e.content)).map((e) => e.path);',
          'return { totalJs: all.length, validators };',
          '--davai:end--',
          '```',
        ].join('\n'),
        finishReason: 'stop',
      },
    ]);
    expect(roSel.accepted).toBe(true);

    // Blend with replay file
    const tmpReplay = path.join(os.tmpdir(), `bf-replay-test-${process.pid}.jsonl`);
    try {
      fs.writeFileSync(
        tmpReplay,
        [1, 2, 3]
          .map((n) =>
            JSON.stringify({
              source: `replay_${n}`,
              harness: 'davai',
              dialect: 'da_ops',
              tags: ['long-ctx'],
              messages: [
                { role: 'user', content: `Prompt ${n}` },
                { role: 'assistant', content: `Answer ${n}` },
              ],
            }),
          )
          .join('\n') + '\n',
      );
      const blended = blendOnPolicyWithReplay([sel.sftRow, roSel.sftRow], tmpReplay, 0.35);
      expect(blended.replayAdded).toBe(1);
      expect(blended.rows).toHaveLength(3);
    } finally {
      fs.rmSync(tmpReplay, { force: true });
    }

    const parsedRo = parseForgeRolloutArgs(['--lora', 'ripple65b_instruct_tx_64k_v2', '--count', '180', '-k', '6']);
    expect(parsedRo.lora).toBe('ripple65b_instruct_tx_64k_v2');
    expect(parsedRo.count).toBe(180);
    expect(parsedRo.samples).toBe(6);
    expect(parsedRo.gpu).toBe('1xb300');

    // v3 promotion + v4 rollout & replay sanitization + zero-GPU HF Hub push checks
    const { DEFAULT_RIPPLE_INSTRUCT_ADAPTER, getModelSpec } = await import('../src/baffle/model_specs.js');
    const { evaluateRolloutCandidate, sanitizeReplayAssistantTurn, parseForgeTrainArgs, ForgeTrainController } =
      await import('../src/forge/index.js');

    expect(DEFAULT_RIPPLE_INSTRUCT_ADAPTER).toBe('ripple65b_instruct_tx_64k_v6');
    expect(getModelSpec('ripple-65b-preview').defaultAdapter).toBe('ripple65b_instruct_tx_64k_v6');
    expect(getModelSpec('ripple-65b-preview').defaultServeGpu).toBe('1xb300');

    const defaultRoV6 = parseForgeRolloutArgs([]);
    expect(defaultRoV6.lora).toBe('ripple65b_instruct_tx_64k_v6');
    expect(defaultRoV6.outBlended).toContain('sft_onpolicy_rft_v7.jsonl');

    // 2-line inline `\n` on `replace` is normalized into canonical `--davai:p1--` payloads (`repaired === true`), while `@NAME` scores 1.10!
    const allTasks = buildRolloutTasks({ count: 0 });
    expect(allTasks.some((t) => t.id.includes('nested-backtick-syntax-error-da'))).toBe(true);
    expect(allTasks.some((t) => t.id.includes('ro-multiline-payload-billing-receipt-fn'))).toBe(true);

    const mhTask = allTasks.find((t) => t.id === 'ro-multihunk-app-relay-live-da_ops');
    const inline2LineCand = evaluateRolloutCandidate(mhTask, {
      finishReason: 'stop',
      thinking: 'edit inline',
      text: [
        '```da_ops',
        '{"ops":[{"op":"replace","path":"src/app.js","edits":[',
        '  {"old":"import { oldHelper } from \\"./legacy.js\\";","new":"import { newHelper } from \\"./legacy.js\\";"},',
        '  {"old":"  const mode = \\"draft\\";\\n  const relay = \\"http://localhost:9000\\";","new":"  const mode = \\"live\\";\\n  const relay = \\"@sym:URL_02\\";"},',
        '  {"old":"  return { mode, relay, helper: oldHelper };","new":"  return { mode, relay, helper: newHelper };"}',
        ']}]}',
        '```',
      ].join('\n'),
    });
    expect(inline2LineCand.perfect).toBe(true);
    expect(inline2LineCand.repaired).toBe(true);
    expect(inline2LineCand.styleNotes.join(' ')).toContain('lifted inline multi-line');
    expect(inline2LineCand.cleanBody).toContain('--davai:p1--');

    const payloadMhCand = evaluateRolloutCandidate(mhTask, {
      finishReason: 'stop',
      thinking: 'use @NAME payloads',
      text: [
        '```da_ops',
        '{"ops":[{"op":"replace","path":"src/app.js","edits":[',
        '  {"old":"import { oldHelper } from \\"./legacy.js\\";","new":"import { newHelper } from \\"./legacy.js\\";"},',
        '  {"old":"@1","new":"@2"}',
        ']}]}',
        '--davai:1--',
        '  const mode = "draft";',
        '  const relay = "http://localhost:9000";',
        '  return { mode, relay, helper: oldHelper };',
        '--davai:end--',
        '--davai:2--',
        '  const mode = "live";',
        '  const relay = "@sym:URL_02";',
        '  return { mode, relay, helper: newHelper };',
        '--davai:end--',
        '```',
      ].join('\n'),
    });
    expect(payloadMhCand.perfect).toBe(true);

    // Replay scrubber fixes missing `"regex": true` on `|` grep and lifts inline `\n` to `@p1` payloads!
    const dirtyHistoricalTurn =
      '```bf_ops\n{"ops":[{"op":"grep","path":"src","pattern":"Pastes|PromptHistory|looksLikePaste"},{"op":"replace","path":"src/a.js","old":"const a = 1;\\nconst b = 2;","new":"const a = 9;\\nconst b = 9;"}]}\n```';
    const scrubbedTurn = sanitizeReplayAssistantTurn(dirtyHistoricalTurn, 'bf_ops');
    expect(scrubbedTurn).toContain('"regex": true');
    expect(scrubbedTurn).toContain('--baffle:p1--');

    // `sanitizeReasoningContent` trims double-closed `</think>` + aborted `<da_ops` drafts while preserving quoted `` `<think>` ``
    const { sanitizeReasoningContent } = await import('../src/forge/index.js');
    const doubleClosedRc =
      'Let me explore the directory structure first.</think>\n\n<da_ops\n{"ops":[{"op":"tx","code":"@1"}]}\n--davai:1--\nreturn 1;\n--davai:end--';
    expect(sanitizeReasoningContent(doubleClosedRc)).toBe('Let me explore the directory structure first.');
    const quotedTagRc = 'Ensure `<think>` and `</think>` prefix tokens stay masked to `-100`.';
    expect(sanitizeReasoningContent(quotedTagRc)).toBe(quotedTagRc);
    expect(
      validateDatasetRecord({
        messages: [
          { role: 'user', content: 'Audit repo' },
          { role: 'assistant', content: 'Done.', reasoning_content: doubleClosedRc },
        ],
      }).ok,
    ).toBe(false);
    expect(
      validateDatasetRecord({
        messages: [
          { role: 'user', content: 'Audit repo' },
          { role: 'assistant', content: 'Done.', reasoning_content: quotedTagRc },
        ],
      }).ok,
    ).toBe(true);
    expect(
      validateDatasetRecord({
        messages: [
          { role: 'user', content: 'Audit repo' },
          { role: 'assistant', content: 'Thinking Process:\n\n1. Check files.\n\nDone.' },
        ],
      }).ok,
    ).toBe(false);

    // `blendOnPolicyWithReplay` skips `"Thinking Process:"` leaked-CoT rows and prefers distinct session `source`s
    const tmpDirtyReplay = path.join(os.tmpdir(), `bf-dirty-replay-${process.pid}.jsonl`);
    try {
      fs.writeFileSync(
        tmpDirtyReplay,
        [
          JSON.stringify({
            source: 'davai:dirty_tp',
            harness: 'davai',
            dialect: 'da_ops',
            tags: ['long-ctx'],
            messages: [
              { role: 'user', content: 'Check status' },
              { role: 'assistant', content: 'Thinking Process:\n\nLet us check.\n\nAll green.' },
            ],
          }),
          JSON.stringify({
            source: 'davai:clean_a',
            harness: 'davai',
            dialect: 'da_ops',
            tags: ['long-ctx'],
            messages: [
              { role: 'user', content: 'Prompt A1' },
              { role: 'assistant', content: 'Answer A1' },
            ],
          }),
          JSON.stringify({
            source: 'davai:clean_a',
            harness: 'davai',
            dialect: 'da_ops',
            tags: ['long-ctx'],
            messages: [
              { role: 'user', content: 'Prompt A2' },
              { role: 'assistant', content: 'Answer A2' },
            ],
          }),
          JSON.stringify({
            source: 'davai:clean_b',
            harness: 'davai',
            dialect: 'da_ops',
            tags: ['long-ctx'],
            messages: [
              { role: 'user', content: 'Prompt B1' },
              { role: 'assistant', content: 'Answer B1' },
            ],
          }),
        ].join('\n') + '\n',
      );
      const cleanBlend = blendOnPolicyWithReplay([sel.sftRow, roSel.sftRow], tmpDirtyReplay, 0.5);
      expect(cleanBlend.replayAdded).toBe(2);
      const replayPicked = cleanBlend.rows.filter((r) => !String(r.source).startsWith('rollout:'));
      expect(replayPicked.map((r) => r.source).sort()).toEqual(['davai:clean_a', 'davai:clean_b']);
    } finally {
      fs.rmSync(tmpDirtyReplay, { force: true });
    }

    // `baffle forge push` parses `--push-only`, `--lora-only`, and `--push-to-hub` cleanly without requiring local SFT data
    const pushCfg = parseForgeTrainArgs(
      ['-m', 'ripple-65b-preview', '--adapter', 'ripple65b_instruct_tx_64k_v3', '--push-to-hub', 'lostboy/Ripple-65B-Baffle-v3', '--lora-only'],
      { sub: 'push' },
    );
    expect(pushCfg.pushOnly).toBe(true);
    expect(pushCfg.pushArtifact).toBe('lora');
    expect(pushCfg.pushToHub).toBe('lostboy/Ripple-65B-Baffle-v3');
    const pushCtl = new ForgeTrainController(pushCfg);
    const pushSpec = pushCtl.buildModalSpawnSpec({ includeJobId: false });
    expect(pushSpec.args).toContain('--push-only');
    expect(pushSpec.args).toContain('--push-artifact');
    expect(pushSpec.args).toContain('lora');
    expect(pushSpec.args).not.toContain('--sft-file');

    // Regression guard: `replace` with `edits: [{ old: "", new: "x" }]` or missing `old` NEVER infinite-loops V8!
    const badEmptyHunkScore = scoreCompletion(
      '```da_ops\n{"ops":[{"op":"replace","path":"src/app.js","edits":[{"old":"","new":"x"},{"old":"a","new":"b"}]}]}\n```',
      { files: { 'src/app.js': 'const a = 1;\n' }, requireOps: true },
    );
    expect(badEmptyHunkScore.validProtocol).toBe(false);
    expect(badEmptyHunkScore.reasons[0]).toContain('edits[0] requires a non-empty "old"');
  });
});