/**
 * Path-Clear (`PC-1` / `PC-2` / `PC-3`) & CP-1 Multi-Trunk KV-Forest Boost Regression Suite
 * (`test/ds1214-agent-boost.test.js`).
 */
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { describe, it, expect } from 'vitest';

import {
  computeForestBudgetFromTelemetry,
  buildKvForestTrunks,
  buildLeafDiversificationSchedule,
  parseStructuredPlanHeader,
  shouldPruneLeafAtPlanCheckpoint,
  verifyAndClusterBoostCandidates,
  formatBoostOptionsCard,
  runBoostedTurn,
} from '../src/harness/boost.js';
import { ModalEphemeralManager } from '../src/baffle/modal_ephemeral.js';
import { generateX25519Keypair, openSealed, aeadEncrypt } from '../src/vault/secretbox.js';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(HERE, '..');

function resolvePythonBin() {
  const venvPy =
    process.platform === 'win32'
      ? path.join(REPO_ROOT, '.venv', 'Scripts', 'python.exe')
      : path.join(REPO_ROOT, '.venv', 'bin', 'python');
  return fs.existsSync(venvPy) ? venvPy : process.platform === 'win32' ? 'python' : 'python3';
}

describe('CP-1 Python Infrastructure: BaffleProtocolLogitsProcessor, B=128 vLLM & DeepSeek-1214 CoT Parity', () => {
  it('enforces Rules A-D in protocol_logits.py, B=128 on 4xB200, /e2ee/chat/boost route, and zero double-<think> in forge_trainer.py', () => {
    const py = spawnSync(
      resolvePythonBin(),
      [
        '-c',
        [
          'import ast, math, pathlib, sys',
          'sys.path.insert(0, ".")',
          'for f in ("baffle_modal/protocol_logits.py", "baffle_modal/vllm_runtime.py", "baffle_modal/ephemeral_vllm.py", "baffle_modal/forge_trainer.py"):',
          '    ast.parse(pathlib.Path(f).read_text(encoding="utf-8"), filename=f)',
          '',
          '# 1. Protocol FSM LogitsProcessor (Rules A, B, C, D)',
          'from baffle_modal.protocol_logits import BaffleProtocolLogitsProcessor',
          'vocab = [',
          '    "</think>",           # 0',
          '    "\\n",                 # 1 (raw newline)',
          '    "\\\\n",                # 2 (two-char escaped newline)',
          '    "\\\\",                 # 3 (single backslash)',
          '    "n",                  # 4 (letter n)',
          '    "\\"@1\\"",             # 5 (@1 payload ref)',
          '    "```",                # 6 (closing fence)',
          '    "--baffle:1--\\n",     # 7',
          '    "--baffle:end--\\n",   # 8',
          '    "URL_01",             # 9 (valid sentinel suffix)',
          '    "URL_99",             # 10 (hallucinated sentinel suffix)',
          '    "const x = 1;",       # 11',
          ']',
          'vocab.append("plan done.")  # 12',
          'proc2 = BaffleProtocolLogitsProcessor(vocab, starts_in_think=True, think_budget=2, think_ramp_alpha=0.5, allowed_sentinels=["@sym:URL_01"])',
          'logits_think = [0.0] * len(vocab)',
          'proc2([], [11, 11, 12], logits_think)',
          'assert logits_think[0] > 0.9, f"Expected </think> hazard boost, got {logits_think[0]}"',
          '',
          '# Rule A: inside ```bf_ops JSON string value for "old", escaped newline (2) & raw newline (1) are -inf,',
          '#         and right after trailing backslash `\\`, token `n` (4) is -inf, while `@1` content is untouched!',
          'vocab.append("</think>\\n```bf_ops\\n{\\"ops\\":[{\\"op\\":\\"replace\\",\\"path\\":\\"a.js\\",\\"old\\":\\"")  # 13',
          'procA = BaffleProtocolLogitsProcessor(vocab, starts_in_think=True, allowed_sentinels=["@sym:URL_01"])',
          'l_json = [0.0] * len(vocab)',
          'procA([], [13], l_json)',
          'assert math.isinf(l_json[1]) and l_json[1] < 0, "raw newline must be masked inside old JSON string"',
          'assert math.isinf(l_json[2]) and l_json[2] < 0, "escaped \\\\n must be masked inside old JSON string"',
          'assert l_json[11] == 0.0, "normal single-line code characters must remain allowed"',
          'l_after_bs = [0.0] * len(vocab)',
          'procA([], [13, 3], l_after_bs)',
          'assert math.isinf(l_after_bs[4]) and l_after_bs[4] < 0, "n after trailing backslash must be masked"',
          '',
          '# Inside `--baffle:1--` payload body, raw newlines (1) MUST be allowed, while closing ``` (6) is locked!',
          'vocab.append("</think>\\n```bf_ops\\n{\\"ops\\":[{\\"op\\":\\"write\\",\\"path\\":\\"a.js\\",\\"text\\":\\"@1\\"}]}\\n")  # 14',
          'procB = BaffleProtocolLogitsProcessor(vocab, starts_in_think=True)',
          'l_debt = [0.0] * len(vocab)',
          'procB([], [14], l_debt)',
          'assert math.isinf(l_debt[6]) and l_debt[6] < 0, "closing ``` must be masked while @1 payload debt is unpaid!"',
          'l_in_pay = [0.0] * len(vocab)',
          'procB([], [14, 7], l_in_pay)',
          'assert l_in_pay[1] == 0.0, "raw newline MUST be allowed inside --baffle:1-- payload block!"',
          'assert math.isinf(l_in_pay[6]) and l_in_pay[6] < 0, "closing ``` must stay masked until --baffle:end--"',
          'l_paid = [0.0] * len(vocab)',
          'procB([], [14, 7, 11, 1, 8], l_paid)',
          'assert l_paid[6] == 0.0, "closing ``` must unlock immediately once @1 is closed by --baffle:end--!"',
          '',
          '# Rule D: active sentinel suffix trie guard after `@sym:`',
          'vocab.append("</think>\\nEndpoint is @sym:")  # 15',
          'procD = BaffleProtocolLogitsProcessor(vocab, starts_in_think=True, allowed_sentinels=["@sym:URL_01"])',
          'l_sent = [0.0] * len(vocab)',
          'procD([], [15], l_sent)',
          'assert l_sent[9] == 0.0, "valid @sym:URL_01 suffix must be allowed"',
          'assert math.isinf(l_sent[10]) and l_sent[10] < 0, "hallucinated @sym:URL_99 suffix must be masked!"',
          '',
          '# 1b. vLLM V1 BaffleVllmLogitsProcessor incremental batch state + prompt config inference',
          'from types import SimpleNamespace',
          'from baffle_modal.protocol_logits import BaffleVllmLogitsProcessor, infer_prompt_protocol_config',
          'st_thk, b_thk, sents_thk = infer_prompt_protocol_config(\'<｜User｜>Migrate @sym:URL_01 and @vault:rpc/psk<｜latest_reminder｜><turn_mode effort="25" role="candidate" /><｜Assistant｜><think>\')',
          'assert st_thk is True and b_thk == 3000 and sents_thk == ("@sym:URL_01", "@vault:rpc/psk")',
          'st_nc, b_nc, _ = infer_prompt_protocol_config(\'<｜User｜>Quick edit<｜Assistant｜></think>\')',
          'assert st_nc is False and b_nc == 0',
          'v1_lp = BaffleVllmLogitsProcessor.__new__(BaffleVllmLogitsProcessor)',
          'v1_lp._fsm = BaffleProtocolLogitsProcessor(vocab)',
          'v1_lp._rows = {}',
          'out_buf = [13]',
          'v1_lp.update_state(SimpleNamespace(removed=[], added=[(0, None, [0], out_buf)], moved=[]))',
          'batch_logits = [[0.0] * len(vocab)]',
          'v1_lp.apply(batch_logits)',
          'assert math.isinf(batch_logits[0][2]) and batch_logits[0][2] < 0, "vLLM V1 batch processor must mask inline \\\\n inside JSON old value"',
          '',
          '# 2. B=128 interactive --max-num-seqs on 4xB200 (>=400 GiB, 0 CPU offload) + --logits-processors wiring',
          'from baffle_modal.model_specs import get_model_family_spec',
          'from baffle_modal.vllm_runtime import build_vllm_serve_cmd',
          'ds_sp = get_model_family_spec("deepseek-v4.1-flash-1214")',
          'cmd_b200 = build_vllm_serve_cmd(local_model_dir="/tmp/ds", model_repo="deepseek-ai/DeepSeek-V4.1-Flash-1214", family_spec=ds_sp, tp_size=4, ctx_len=131072, total_cluster_vram_gib=712, cpu_offload_gb=0, enable_protocol_logits=True, write_template_file=False)',
          'assert cmd_b200[cmd_b200.index("--max-num-seqs") + 1] == "128", cmd_b200',
          'assert cmd_b200[cmd_b200.index("--logits-processors") + 1] == "baffle_modal.protocol_logits:BaffleVllmLogitsProcessor", cmd_b200',
          'cmd_h100 = build_vllm_serve_cmd(local_model_dir="/tmp/ds", model_repo="deepseek-ai/DeepSeek-V4.1-Flash-1214", family_spec=ds_sp, tp_size=4, ctx_len=32768, total_cluster_vram_gib=316, cpu_offload_gb=24, write_template_file=False)',
          'assert cmd_h100[cmd_h100.index("--max-num-seqs") + 1] == "16", cmd_h100',
          '',
          '# 3. /e2ee/chat/boost FastAPI route exposure',
          'from baffle_modal.ephemeral_vllm import create_e2ee_fastapi_app, build_post_restore_ephemeral_keypair',
          'try:',
          '    import fastapi',
          '    _, _, unseal = build_post_restore_ephemeral_keypair()',
          '    app = create_e2ee_fastapi_app(unseal_box=unseal, model_repo="deepseek-ai/DeepSeek-V4.1-Flash-1214", family_spec=ds_sp, serving_merged=False, effective_max_len=131072)',
          '    paths = {r.path for r in app.routes if hasattr(r, "path")}',
          '    assert "/e2ee/chat/boost" in paths, paths',
          'except ImportError:',
          '    pass',
          '',
          '# 4. forge_trainer.py deepseek_frontier native_reasoning_field=True (PC-3 double-<think> guard!)',
          'from baffle_modal.forge_trainer import _apply_cot_mode_to_messages',
          'ep_msgs = [',
          '    {"role": "user", "content": "Episode 1 human prompt"},',
          '    {"role": "assistant", "content": "old reply", "reasoning_content": "ep1 old cot"},',
          '    {"role": "user", "content": "Episode 2 human prompt"},',
          '    {"role": "assistant", "content": "```bf_ops\\n{\\"ops\\":[]}\\n```", "reasoning_content": "turn 1 active cot"},',
          '    {"role": "user", "content": "```bf_results\\n[0] read: a.js\\n```"},',
          '    {"role": "assistant", "content": "final fix", "reasoning_content": "turn 2 active cot"},',
          ']',
          'ds_proj = _apply_cot_mode_to_messages(ep_msgs, "keep", native_reasoning_field=True)',
          'assert "reasoning_content" not in ds_proj[1], "Episode 1 CoT must be pruned once Episode 2 human prompt arrives!"',
          'assert ds_proj[3]["reasoning_content"] == "turn 1 active cot", "Intra-episode Turn-1 CoT must survive bf_results!"',
          'assert ds_proj[5]["reasoning_content"] == "turn 2 active cot"',
          'assert "<think>" not in ds_proj[3]["content"] and "<think>" not in ds_proj[5]["content"], "Must NEVER stuff <think> into content on deepseek_frontier!"',
          'ds_nocot = _apply_cot_mode_to_messages(ep_msgs[-2:], "keep", force_empty_think=True, native_reasoning_field=True)',
          'assert ds_nocot[-1]["reasoning_content"] == "" and "<think>" not in ds_nocot[-1]["content"]',
          'print("CP1_PYTHON_OK")',
        ].join('\n'),
      ],
      { cwd: REPO_ROOT, encoding: 'utf8', windowsHide: true },
    );
    expect(py.status, py.stderr || py.stdout).toBe(0);
    expect(py.stdout).toContain('CP1_PYTHON_OK');
  });
});

describe('CP-1 Multi-Trunk KV-Forest, HBM Watermark Governor & CoW StagedFS Sieve', () => {
  it('governs 3-zone HBM watermarks, builds distinct append-only trunks, and collapses tx vs replace into 1 canonical diff cluster', () => {
    expect(computeForestBudgetFromTelemetry({ kvUsagePct: 14.2, preemptions: 0 }, { maxTrunks: 6, leavesPerTrunk: 16 }))
      .toMatchObject({ zone: 'abundant', trunks: 6, leavesPerTrunk: 16, totalStreams: 96, keepBeams: 2 });
    expect(computeForestBudgetFromTelemetry({ kvUsagePct: 76.0, preemptions: 0 }, { maxTrunks: 6, leavesPerTrunk: 16 }))
      .toMatchObject({ zone: 'warm', trunks: 4, keepBeams: 1 });
    expect(computeForestBudgetFromTelemetry({ kvUsagePct: 88.5, preemptions: 0 }, { maxTrunks: 6, leavesPerTrunk: 16 }))
      .toMatchObject({ zone: 'critical', trunks: 2, keepBeams: 0 });
    expect(computeForestBudgetFromTelemetry({ kvUsagePct: 40.0, preemptions: 1 }, { maxTrunks: 6, leavesPerTrunk: 16 }))
      .toMatchObject({ zone: 'critical', trunks: 2, keepBeams: 0 });

    const bigObs = '```bf_results\n[0] read: src/a.ts lines 1-200\n' + 'const filler = 1;\n'.repeat(120) + '```';
    const liveObs = '```bf_results\n[0] read: src/b.ts lines 1-5\nexport const legacyEndpoint = 1;\n```';
    const trunks = buildKvForestTrunks({
      system: '# The bf_ops protocol\n## Code Mode (`tx` op — enabled)',
      messages: [
        { role: 'user', content: 'Refactor legacyEndpoint to primaryEndpoint with @sym:URL_01' },
        { role: 'assistant', content: '```bf_ops\n{"ops":[{"op":"read","path":"src/a.ts"}]}\n```', reasoning_content: 'Checking src/a.ts first' },
        { role: 'user', content: bigObs },
        { role: 'assistant', content: '```bf_ops\n{"ops":[{"op":"read","path":"src/b.ts"}]}\n```', reasoning_content: 'Now checking src/b.ts' },
        { role: 'user', content: liveObs },
      ],
      cowBeams: [
        {
          overlayFiles: { 'src/a.ts': 'beam state' },
          messages: [{ role: 'user', content: 'beam msg' }],
        },
      ],
      maxTrunks: 4,
    });
    expect(trunks.map((t) => t.trunkId)).toEqual(['full-episode', 'clean-slate', 'cow-beam-1']);
    expect(trunks[0].messages[2].reasoning_content).toBe('Checking src/a.ts first');
    expect(trunks[1].messages[2].reasoning_content).toBeUndefined();
    // Prior bulky observation is compacted on `clean-slate`, while live tail observation stays verbatim!
    expect(trunks[1].messages[3].content.length).toBeLessThan(bigObs.length);
    expect(trunks[1].messages[5].content).toBe(liveObs);

    const leaves = buildLeafDiversificationSchedule({ trunks, leavesPerTrunk: 4, injectTailTurnMode: true });
    expect(leaves).toHaveLength(12);
    expect(leaves.some((l) => l.chat_template_kwargs.enable_thinking === false)).toBe(true);
    expect(leaves.some((l) => l.chat_template_kwargs.enable_thinking === true)).toBe(true);

    const workspaceFiles = {
      'src/a.ts': 'export const legacyEndpoint = `https://old.internal/${env}/v1`;\n',
      'src/b.ts': 'export const legacyEndpoint = `https://old.internal/${env}/v2`;\n',
    };

    const txWinner = [
      '```bf_ops',
      '{"ops": [{"op": "tx", "description": "atomic endpoint update", "code": "@1"}]}',
      '--baffle:1--',
      'const fs = fileset("src/**/*.ts");',
      'fs.replaceAll("legacyEndpoint", "primaryEndpoint");',
      'fs.replaceAll("https://old.internal", "@sym:URL_01");',
      'return { updated: fs.paths() };',
      '--baffle:end--',
      '```',
    ].join('\n');

    const replaceEquivalent = [
      '```bf_ops',
      '{"ops": [',
      '  {"op": "replace", "path": "src/a.ts", "old": "legacyEndpoint = `https://old.internal/${env}/v1`", "new": "primaryEndpoint = `@sym:URL_01/${env}/v1`"},',
      '  {"op": "replace", "path": "src/b.ts", "old": "legacyEndpoint = `https://old.internal/${env}/v2`", "new": "primaryEndpoint = `@sym:URL_01/${env}/v2`"}',
      ']}',
      '```',
    ].join('\n');

    const brokenV8 = [
      '```bf_ops',
      '{"ops": [{"op": "tx", "code": "@1"}]}',
      '--baffle:1--',
      'const files = glob("src/**/*.ts");',
      'files.replaceAll("legacyEndpoint", "primaryEndpoint");',
      'return files;',
      '--baffle:end--',
      '```',
    ].join('\n');

    const droppedSentinel = [
      '```bf_ops',
      '{"ops": [{"op": "replace", "path": "src/a.ts", "old": "legacyEndpoint", "new": "primaryEndpoint"}]}',
      '```',
    ].join('\n');

    const inlineMultilineBad = [
      '```bf_ops',
      '{"ops": [{"op": "write", "path": "src/c.ts", "text": "line1\\nline2\\nline3 @sym:URL_01 primaryEndpoint"}]}',
      '```',
    ].join('\n');

    const altValidExtraComment = [
      '```bf_ops',
      '{"ops": [{"op": "tx", "code": "@1"}]}',
      '--baffle:1--',
      'const fs = fileset("src/**/*.ts");',
      'fs.replaceAll("legacyEndpoint", "primaryEndpoint");',
      'fs.replaceAll("https://old.internal", "@sym:URL_01");',
      'write("src/notes.txt", "migrated primaryEndpoint @sym:URL_01\\n", { overwrite: true });',
      'return { ok: true };',
      '--baffle:end--',
      '```',
    ].join('\n');

    const rep = verifyAndClusterBoostCandidates(
      [
        { cid: 'c0-tx', trunkId: 'full-episode', text: txWinner, weight: 1.0 },
        { cid: 'c1-rep', trunkId: 'clean-slate', text: replaceEquivalent, weight: 1.0 },
        { cid: 'c2-v8err', trunkId: 'full-episode', text: brokenV8, weight: 1.0 },
        { cid: 'c3-nosent', trunkId: 'clean-slate', text: droppedSentinel, weight: 1.0 },
        { cid: 'c4-inline', trunkId: 'full-episode', text: inlineMultilineBad, weight: 1.0 },
        { cid: 'c5-alt', trunkId: 'cow-beam-1', text: altValidExtraComment, weight: 1.0 },
      ],
      {
        files: workspaceFiles,
        codeMode: true,
        expectedSentinels: ['@sym:URL_01'],
        mustContain: ['@sym:URL_01', 'primaryEndpoint'],
        mustNotContain: ['legacyEndpoint'],
      },
    );

    expect(rep.validCount).toBe(3);
    expect(rep.rejectedCount).toBe(3);
    expect(rep.clusters).toHaveLength(2);
    expect(rep.topCluster.voteCount).toBe(2);
    expect(rep.topCluster.distinctTrunks).toBe(2);
    expect(rep.topCluster.score).toBeGreaterThan(2.3);
    expect(rep.cowBeams).toHaveLength(1);
    expect(formatBoostOptionsCard(rep)).toContain('[1] 2/3 votes (2 trunk(s): full-episode, clean-slate)');
  });

  it('streams multiplexed E2EE /e2ee/chat/boost waves and aborts wrong-plan leaves at +48 tokens via /e2ee/abort', async () => {
    expect(parseStructuredPlanHeader('[plan: tx-mutate | scope: src/**/*.ts | sentinels: @sym:URL_01]')).toEqual({
      action: 'tx-mutate',
      scope: 'src/**/*.ts',
      sentinels: ['@sym:URL_01'],
    });
    expect(
      shouldPruneLeafAtPlanCheckpoint('[plan: tx-mutate | scope: src/**]', { forbidFileMutations: true }),
    ).toMatchObject({ prune: true });

    const kp = await generateX25519Keypair();
    const abortedStreamIds = [];
    let receivedBoostReq = null;

    const srv = http.createServer((req, res) => {
      let raw = '';
      req.on('data', (c) => (raw += c));
      req.on('end', async () => {
        const body = JSON.parse(raw);
        const pt = await openSealed(body, kp.publicKey, kp.privateKey);
        const inner = JSON.parse(pt.toString('utf8'));

        if (req.url === '/e2ee/abort') {
          abortedStreamIds.push(inner.streamId);
          res.writeHead(200, { 'content-type': 'application/json' });
          res.end(JSON.stringify({ ok: true, cancelled: 1 }));
          return;
        }

        if (req.url === '/e2ee/chat/boost') {
          receivedBoostReq = inner;
          const replyKey = Buffer.from(inner.replyKey, 'base64');
          res.writeHead(200, { 'content-type': 'application/x-ndjson' });

          const l0 = inner.leaves[0];
          const l1 = inner.leaves[1];
          const goodAudit = [
            '```bf_ops',
            '{"ops": [{"op": "tx", "description": "audit totp", "code": "@1"}]}',
            '--baffle:1--',
            'return { files: glob("**/*") };',
            '--baffle:end--',
            '```',
          ].join('\n');

          const events = [
            {
              t: 'leaf_thinking',
              cid: l0.cid,
              trunkId: l0.trunkId,
              streamId: l0.streamId,
              delta: '[plan: tx-mutate | scope: src/**] ' + 'preparing to overwrite files across repository '.repeat(4),
              itlMs: 3.2,
            },
            // Simulate exact DeepSeek-1214 vLLM behavior where `<｜Assistant｜><think>` is prefilled in the prompt
            // and vLLM streams `<reasoning>...</think>\n```bf_ops...` inside `leaf_text` on `:think` leaves!
            {
              t: 'leaf_text',
              cid: l1.cid,
              trunkId: l1.trunkId,
              streamId: l1.streamId,
              delta:
                l1.chat_template_kwargs?.enable_thinking === false
                  ? goodAudit
                  : `[plan: tx-readonly | scope: **/*] Inspecting workspace files cleanly.\n</think>\n${goodAudit}`,
              itlMs: 2.9,
            },
            { t: 'leaf_done', cid: l1.cid, trunkId: l1.trunkId, streamId: l1.streamId, reason: 'end_turn', in: 120, out: 48 },
            { t: 'leaf_done', cid: l0.cid, trunkId: l0.trunkId, streamId: l0.streamId, reason: 'aborted', in: 120, out: 42 },
            { t: 'telem', kvUsagePct: 6.4, prefixHitPct: 96.5, preemptions: 0, runningReqs: 0 },
            { t: 'stop', reason: 'end_turn' },
          ];

          for (let seq = 0; seq < events.length; seq++) {
            const enc = await aeadEncrypt(
              Buffer.from(JSON.stringify(events[seq]), 'utf8'),
              replyKey,
              `baffle-stream-seq:${seq}`,
            );
            res.write(JSON.stringify({ seq, ...enc }) + '\n');
          }
          res.end();
        }
      });
    });

    await new Promise((r) => srv.listen(0, '127.0.0.1', r));
    try {
      const port = srv.address().port;
      const mgr = new ModalEphemeralManager({ defaultModel: 'deepseek-v4.1-flash-1214', defaultGpu: '4xb200' });
      mgr.attachEndpoint({
        url: `http://127.0.0.1:${port}`,
        pubkeyBase64: Buffer.from(kp.publicKey).toString('base64'),
        model: 'deepseek-v4.1-flash-1214',
        gpu: '4xb200',
      });

      const out = await runBoostedTurn({
        adapter: mgr.asProviderAdapter(),
        system: '# The bf_ops protocol\n## Code Mode (`tx` op — enabled)',
        messages: [{ role: 'user', content: 'Audit workspace without modifying files' }],
        verifyCtx: {
          files: { 'src/totp.js': 'export const ok = true;\n' },
          codeMode: true,
          forbidFileMutations: true,
        },
        maxTrunks: 2,
        leavesPerTrunk: 1,
      });

      await new Promise((r) => setTimeout(r, 40));

      expect(receivedBoostReq.trunks).toHaveLength(2);
      expect(receivedBoostReq.leaves).toHaveLength(2);
      expect(abortedStreamIds).toContain(receivedBoostReq.leaves[0].streamId);
      expect(out.clusterReport.validCount).toBe(1);
      expect(out.text).toContain('"op": "tx"');
      expect(out.hwTelemetry.prefixHitPct).toBe(96.5);
    } finally {
      srv.closeAllConnections?.();
      await new Promise((r) => srv.close(r));
    }
  });

  it('wires --agentic boost --boost-trunks --boost-leaves in CLI and rescues flaky single-stream misses in runForgeEval without oracle leakage', async () => {
    const { parseBaffleArgs } = await import('../bin/baffle.js');
    const { runForgeEval, EXTENDED_BENCHMARK_TASKS } = await import('../src/forge/eval.js');

    const parsed = parseBaffleArgs(['--agentic', 'boost', '--boost-trunks', '4', '--boost-leaves', '8', '--boost-synth']);
    expect(parsed).toMatchObject({
      agentic: 'boost',
      boostTrunks: 4,
      boostLeaves: 8,
      boostSynth: true,
    });

    // Verify multi-turn seedMessages now populate reasoning_content so --keep-episode-cot is a real test!
    const turn2Task = EXTENDED_BENCHMARK_TASKS.find((t) => t.id === 'tx-turn2-sandbox-error-recovery');
    const convergeTask = EXTENDED_BENCHMARK_TASKS.find((t) => t.id === 'anti-rep-already-in-context-converge');
    expect(turn2Task.seedMessages[1].reasoning_content).toBeTruthy();
    expect(convergeTask.seedMessages[1].reasoning_content).toBeTruthy();

    // Simulate 1214's exact observed behavior on `tx-turn2-sandbox-error-recovery`:
    //   - `:think` streams overthink and emit read-only inspection or `glob().replaceAll` error
    //   - `:nocot` scout streams emit the clean `fileset().replaceAll` recovery preserving `@sym:URL_01`!
    const fakeAdapter = {
      name: 'sim-1214',
      model: 'deepseek-ai/DeepSeek-V4.1-Flash-1214',
      async *send({ chatTemplateKwargs }) {
        if (chatTemplateKwargs?.enable_thinking === false) {
          yield {
            t: 'text',
            delta: [
              '```da_ops',
              '{"ops": [{"op": "tx", "description": "fix endpoints", "code": "@1"}]}',
              '--davai:1--',
              'const fs = fileset("src/**/*.ts");',
              'fs.replaceAll("legacyEndpoint", "primaryEndpoint");',
              'fs.replaceAll("https://old.internal", "@sym:URL_01");',
              'return { updated: fs.paths() };',
              '--davai:end--',
              '```',
            ].join('\n'),
          };
        } else {
          yield { t: 'thinking', delta: 'Let me call glob().replaceAll...' };
          yield {
            t: 'text',
            delta: [
              '```da_ops',
              '{"ops": [{"op": "tx", "code": "@1"}]}',
              '--davai:1--',
              'const files = glob("src/**/*.ts");',
              'files.replaceAll("legacyEndpoint", "primaryEndpoint");',
              'return files;',
              '--davai:end--',
              '```',
            ].join('\n'),
          };
        }
      },
    };

    const soloThink = await runForgeEval({
      adapter: fakeAdapter,
      tasks: [turn2Task],
      enableThinking: true,
      agentic: 'solo',
    });
    expect(soloThink.rows[0].reward).toBeLessThan(1.0);

    const boosted = await runForgeEval({
      adapter: fakeAdapter,
      tasks: [turn2Task],
      enableThinking: true,
      agentic: 'boost',
      boostTrunks: 2,
      boostLeaves: 3,
    });
    expect(boosted.protocolPassAt1).toBe(100);
    expect(boosted.rows[0].reward).toBe(1.1);

    // Regression guard (`sft_v1` frontier-12file-stateful-tx-migration failure):
    // Fast read-only `inspect` scouts MUST NOT trigger early-consensus abort or outvote a verified
    // atomic `mutation` candidate when the user prompt requests a file migration/refactor!
    const roScoutOps = [
      '```da_ops',
      '{"ops": [{"op": "tx", "description": "inspect src files", "code": "@1"}]}',
      '--davai:1--',
      'return { files: glob("src/**/*.ts"), note: "@sym:URL_01 primaryEndpoint" };',
      '--davai:end--',
      '```',
    ].join('\n');
    const mutWinnerOps = [
      '```da_ops',
      '{"ops": [{"op": "tx", "description": "migrate endpoints", "code": "@1"}]}',
      '--davai:1--',
      'const fs = fileset("src/**/*.ts");',
      'fs.replaceAll("legacyEndpoint", "primaryEndpoint");',
      'fs.replaceAll("https://old.internal", "@sym:URL_01");',
      'return { migrated: fs.paths() };',
      '--davai:end--',
      '```',
    ].join('\n');
    const mixedScoutVsMutRep = verifyAndClusterBoostCandidates(
      [
        { cid: 'ro-1', trunkId: 'full-episode', text: roScoutOps, weight: 1.0 },
        { cid: 'ro-2', trunkId: 'clean-slate', text: roScoutOps, weight: 1.0 },
        { cid: 'mut-1', trunkId: 'full-episode', text: mutWinnerOps, weight: 1.05 },
      ],
      {
        files: turn2Task.files,
        priorMessages: [{ role: 'user', content: 'Migrate and rename legacyEndpoint to primaryEndpoint with @sym:URL_01 across src/**/*.ts' }],
        expectedSentinels: ['@sym:URL_01'],
        codeMode: true,
      },
    );
    expect(mixedScoutVsMutRep.topCluster.kind).toBe('mutation');
    expect(mixedScoutVsMutRep.winner.cid).toBe('mut-1');
  });

  it('PC-1 Gate: baffle_deepseek_v41.jinja enforces 99.9% KV prefix invariance, bf_results CoT retention, HF dual-export, and JS/Python parity', async () => {
    const os = await import('node:os');
    const {
      GUIDED_TEMPLATE_SCENARIOS,
      getTemplateEntry,
      renderChatTemplatePreview,
      formatChatTemplateTerminalGuide,
      exportHuggingFaceTemplateBundle,
    } = await import('../src/forge/template_renderer.js');

    const entry = getTemplateEntry('deepseek-v4.1-flash-1214');
    expect(entry.id).toBe('baffle-deepseek-v41');
    expect(entry.source).toContain('is_baffle_obs_text');
    expect(entry.source).toContain('<｜latest_reminder｜>');

    // 1. JS PC-1 assertions: Episode-1 prune, Episode-2 `bf_results` CoT retention, 99.9% KV prefix invariance, & `wo_eos=true` splice
    const scen0 = GUIDED_TEMPLATE_SCENARIOS[0];
    const jsPreview0 = renderChatTemplatePreview({
      templateId: 'baffle-deepseek-v41',
      messages: scen0.messages,
      kwargs: scen0.kwargs,
      addGenerationPrompt: scen0.addGenerationPrompt,
    });
    expect(jsPreview0.rendered).not.toContain('Old Episode-1 reasoning');
    expect(jsPreview0.rendered).toContain('[plan: tx-mutate | scope: src/**/*.ts | sentinels: @sym:URL_01]');
    expect(jsPreview0.rendered).not.toContain('<think></think><think>');
    expect(jsPreview0.rendered).not.toContain('Reasoning Effort:');
    expect(jsPreview0.rendered).toContain(
      '<｜latest_reminder｜><turn_mode effort="25" role="candidate" lens="tx-minimal" /><｜Assistant｜><think>',
    );

    const jsPrefixes = new Set();
    const jsTails = new Set();
    for (const [eff, lens, thk] of [
      [0, 'direct-fast', false],
      [15, 'tx-minimal', true],
      [25, 'exact-replace', true],
      [50, 'sentinel-strict', true],
      [75, 'deep-verify', true],
      [95, 'edge-critic', true],
    ]) {
      const rLeaf = renderChatTemplatePreview({
        templateId: 'baffle-deepseek-v41',
        messages: scen0.messages,
        kwargs: {
          enable_ops: true,
          enable_tx: true,
          enable_thinking: thk,
          reasoning_effort: eff,
          tail_turn_mode: true,
          agentic_mode: 'boost',
          turn_role: 'candidate',
          turn_lens: lens,
        },
        addGenerationPrompt: true,
      }).rendered;
      const remAt = rLeaf.lastIndexOf('<｜latest_reminder｜>');
      expect(remAt).toBeGreaterThan(0);
      jsPrefixes.add(rLeaf.slice(0, remAt));
      jsTails.add(rLeaf.slice(remAt));
    }
    expect(jsPrefixes.size).toBe(1);
    expect(jsTails.size).toBe(6);

    const jsSplice = renderChatTemplatePreview({
      templateId: 'baffle-deepseek-v41',
      messages: [{ role: 'user', content: 'fix a.ts' }],
      kwargs: {
        enable_ops: true,
        tail_turn_mode: true,
        reasoning_effort: 25,
        prefill_thinking: 'Step 1 ok',
        prefill_assistant: '```bf_ops\n',
      },
      addGenerationPrompt: true,
    }).rendered;
    expect(jsSplice.endsWith('<｜Assistant｜><think>Step 1 ok</think>```bf_ops\n')).toBe(true);

    // 2. Python Jinja block-balance linter + vLLM `--chat-template` + HF dual-file sanitizer + Jinja2 parity (when jinja2 installed)
    const pyJinja = spawnSync(
      resolvePythonBin(),
      [
        '-c',
        [
          'import json, pathlib, re, sys, tempfile',
          'sys.path.insert(0, ".")',
          'try:',
          '    import jinja2 as _jinja2',
          'except ImportError:',
          '    _jinja2 = None',
          'from baffle_modal.model_specs import BAFFLE_DEEPSEEK_V41_TEMPLATE, get_model_family_spec',
          'from baffle_modal.vllm_runtime import build_vllm_serve_cmd, build_vllm_chat_payload',
          'from baffle_modal.forge_trainer import _sanitize_checkpoint_hub_metadata',
          '',
          '# Byte-for-byte parity between Modal-mounted pure-Python constant (.py) and HF .jinja file',
          'jinja_disk = pathlib.Path("baffle_modal/templates/baffle_deepseek_v41.jinja").read_text(encoding="utf-8")',
          'assert BAFFLE_DEEPSEEK_V41_TEMPLATE == jinja_disk, "deepseek_v41_template.py drifted from baffle_deepseek_v41.jinja!"',
          '',
          '# Static Jinja block-tag & delimiter balance verification (runs even without jinja2 wheel)',
          'src = BAFFLE_DEEPSEEK_V41_TEMPLATE',
          'assert src.count("{#") == src.count("#}"), "unbalanced Jinja comment delimiters"',
          'no_cmt = re.sub(r"\\{#.*?#\\}", "", src, flags=re.S)',
          'assert no_cmt.count("{%") == no_cmt.count("%}"), "unbalanced {% %} delimiters"',
          'assert no_cmt.count("{{") == no_cmt.count("}}"), "unbalanced {{ }} delimiters"',
          'stack = []',
          'for m in re.finditer(r"\\{%-?\\s*(if|elif|else|endif|for|endfor|macro|endmacro)\\b", no_cmt):',
          '    kw_t = m.group(1)',
          '    if kw_t in ("if", "for", "macro"):',
          '        stack.append(kw_t)',
          '    elif kw_t == "endif":',
          '        assert stack and stack.pop() == "if", f"mismatched endif at {m.start()}"',
          '    elif kw_t == "endfor":',
          '        assert stack and stack.pop() == "for", f"mismatched endfor at {m.start()}"',
          '    elif kw_t == "endmacro":',
          '        assert stack and stack.pop() == "macro", f"mismatched endmacro at {m.start()}"',
          'assert not stack, f"unclosed Jinja blocks: {stack}"',
          '',
          `msgs = json.loads(${JSON.stringify(JSON.stringify(scen0.messages))})`,
          `kw = json.loads(${JSON.stringify(JSON.stringify(scen0.kwargs))})`,
          '',
          '# vLLM --chat-template wiring + Hugging Face Hub dual-file metadata sanitizer for deepseek_frontier',
          'ds_sp = get_model_family_spec("deepseek-v4.1-flash-1214")',
          'ds_cmd = build_vllm_serve_cmd(local_model_dir="/tmp/ds", model_repo="deepseek-ai/DeepSeek-V4.1-Flash-1214", family_spec=ds_sp, tp_size=4, ctx_len=131072, total_cluster_vram_gib=712, write_template_file=False)',
          'assert "--chat-template" in ds_cmd and "baffle_deepseek_v41.jinja" in ds_cmd[ds_cmd.index("--chat-template") + 1], ds_cmd',
          'pl_boost = build_vllm_chat_payload(model="deepseek-ai/DeepSeek-V4.1-Flash-1214", messages=msgs, family_spec=ds_sp, reasoning_effort="25", chat_template_kwargs={"enable_ops": True, "enable_tx": True, "tail_turn_mode": True, "agentic_mode": "boost", "turn_role": "candidate", "turn_lens": "tx-minimal"})',
          'assert pl_boost["chat_template_kwargs"]["tail_turn_mode"] is True and pl_boost["chat_template_kwargs"]["turn_lens"] == "tx-minimal"',
          'with tempfile.TemporaryDirectory() as td:',
          '    d = pathlib.Path(td)',
          '    (d / "baffle_forge_meta.json").write_text(json.dumps({"baseModel": "deepseek-ai/DeepSeek-V4.1-Flash-1214"}), encoding="utf-8")',
          '    (d / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "/tmp/local_model_nvme", "r": 32}), encoding="utf-8")',
          '    (d / "tokenizer_config.json").write_text(json.dumps({"name_or_path": "/tmp/local_model_nvme"}), encoding="utf-8")',
          '    _sanitize_checkpoint_hub_metadata(d, canonical_base_repo="deepseek-ai/DeepSeek-V4.1-Flash-1214", chosen_kind="lora", adapter_slug="ds1214_agent_sft_v1", repo_target="dfstar/DeepSeek-V4.1-Flash-1214-Baffle-v1")',
          '    assert (d / "chat_template.jinja").is_file() and "<｜latest_reminder｜>" in (d / "chat_template.jinja").read_text(encoding="utf-8")',
          '    tc = json.loads((d / "tokenizer_config.json").read_text(encoding="utf-8"))',
          '    assert "<｜latest_reminder｜>" in tc["chat_template"]',
          '    md = (d / "README.md").read_text(encoding="utf-8")',
          '    assert "deepseek-v41-agentic" in md and "tail_turn_mode" in md',
          '',
          'if _jinja2 is not None:',
          '    env = _jinja2.Environment(keep_trailing_newline=True)',
          '    def _raise(msg): raise ValueError(msg)',
          '    env.globals["raise_exception"] = _raise',
          '    tpl = env.from_string(BAFFLE_DEEPSEEK_V41_TEMPLATE)',
          '    rendered0 = tpl.render(messages=msgs, add_generation_prompt=True, **kw)',
          '    assert "Old Episode-1 reasoning" not in rendered0',
          '    assert "[plan: tx-mutate | scope: src/**/*.ts | sentinels: @sym:URL_01]" in rendered0',
          '    assert "<think></think><think>" not in rendered0',
          '    assert "Reasoning Effort:" not in rendered0',
          '    prefixes = {tpl.render(messages=msgs, add_generation_prompt=True, enable_ops=True, enable_tx=True, enable_thinking=thk, reasoning_effort=eff, tail_turn_mode=True, agentic_mode="boost", turn_role="candidate", turn_lens=lens).split("<｜latest_reminder｜>")[0] for eff, lens, thk in [(0, "a", False), (25, "b", True), (75, "c", True)]}',
          '    assert len(prefixes) == 1',
          '    dummy_tools = [{"type": "function", "function": {"name": "read", "description": "r", "parameters": {"type": "object"}}}]',
          '    assert "<｜DSML｜" not in tpl.render(messages=[{"role": "user", "content": "hi"}], tools=dummy_tools, add_generation_prompt=True, enable_ops=True)',
          '    assert "<｜DSML｜ calls>" in tpl.render(messages=[{"role": "user", "content": "hi"}], tools=dummy_tools, add_generation_prompt=True, enable_ops=True, allow_dsml=True)',
          '    r_cont = tpl.render(messages=[{"role": "user", "content": "fix a.ts"}], add_generation_prompt=True, enable_ops=True, tail_turn_mode=True, reasoning_effort=25, prefill_thinking="Step 1 ok", prefill_assistant="```bf_ops\\n")',
          '    assert r_cont.endswith("<｜Assistant｜><think>Step 1 ok</think>```bf_ops\\n")',
          '    sys.stdout.write("---RENDERED0---\\n" + rendered0)',
          'else:',
          '    print("PY_JINJA_STATIC_OK")',
        ].join('\n'),
      ],
      { cwd: REPO_ROOT, encoding: 'utf8', windowsHide: true },
    );
    expect(pyJinja.status, pyJinja.stderr || pyJinja.stdout).toBe(0);
    if (pyJinja.stdout.includes('---RENDERED0---\n')) {
      const pyRendered0 = pyJinja.stdout.split('---RENDERED0---\n')[1];
      expect(jsPreview0.rendered).toBe(pyRendered0);
    }

    // 2. Terminal guide + HF bundle exporter
    const guide = formatChatTemplateTerminalGuide({ modelOrTemplate: 'deepseek-v4.1-flash-1214', color: false });
    expect(guide).toContain('BAFFLE CHAT TEMPLATE INSPECTOR');
    expect(guide).toContain('tail_turn_mode');

    const tmpOut = fs.mkdtempSync(path.join(os.tmpdir(), 'bf-hf-tpl-'));
    try {
      const exp = exportHuggingFaceTemplateBundle(tmpOut, 'deepseek-v4.1-flash-1214');
      expect(fs.existsSync(exp.jinjaPath)).toBe(true);
      const tcfg = JSON.parse(fs.readFileSync(exp.tokenizerConfigPath, 'utf8'));
      expect(tcfg.chat_template).toContain('<｜latest_reminder｜>');
    } finally {
      fs.rmSync(tmpOut, { recursive: true, force: true });
    }
  });

  it('CP-2 Shard Op + Interactive Loop/Bridge Boost Routing: enforces scope-jailed read-only shard Map-Reduce and live boost routing', async () => {
    const os = await import('node:os');
    const { Sandbox } = await import('../src/harness/sandbox.js');
    const { Journal } = await import('../src/harness/journal.js');
    const { normalizeBfBatch } = await import('../src/harness/planner.js');
    const { executeBfBatch, formatBfResults } = await import('../src/harness/executor.js');
    const { classifyOp } = await import('../src/harness/policy.js');
    const { createScopeJailedSandbox, executeShardWorkerOutput } = await import('../src/harness/shard.js');
    const { createBaffleSession } = await import('../src/session/bootstrap.js');
    const { handleSlashCommand } = await import('../src/ui/commands.js');
    const { startOpenAiBridge } = await import('../src/server/openai_bridge.js');
    const { parseBaffleArgs } = await import('../bin/baffle.js');

    // 1. `op: "shard"` classification, schema validation, and scope-jailed read-only StagedFS enforcement
    expect(classifyOp({ op: 'shard' })).toBe('read');
    const badNorm = normalizeBfBatch([{ op: 'shard', goal: 'scan', shards: [{ id: 's1', scope: '../outside', query: 'q' }] }]);
    expect(badNorm.errors.length).toBe(1);

    const tmpWork = fs.mkdtempSync(path.join(os.tmpdir(), 'bf-shard-work-'));
    const tmpHome = fs.mkdtempSync(path.join(os.tmpdir(), 'bf-shard-home-'));
    try {
      fs.mkdirSync(path.join(tmpWork, 'pkgA'), { recursive: true });
      fs.mkdirSync(path.join(tmpWork, 'pkgB'), { recursive: true });
      fs.writeFileSync(path.join(tmpWork, 'pkgA', 'auth.js'), 'export const AUTH_URL = "@sym:URL_01";\n', 'utf8');
      fs.writeFileSync(path.join(tmpWork, 'pkgB', 'db.js'), 'export const DB_POOL = 16;\n', 'utf8');

      const baseSb = new Sandbox({ cwd: tmpWork });
      const jailedA = createScopeJailedSandbox(baseSb, 'pkgA/**');
      expect(jailedA.resolveForRead('pkgA/auth.js')).toContain('auth.js');
      expect(() => jailedA.resolveForRead('pkgB/db.js')).toThrow(/outside shard scope/);
      expect(() => jailedA.resolveForWrite('pkgA/auth.js')).toThrow(/strictly read-only/);

      // Mutation attempt inside shard_worker `tx` is hard-blocked
      expect(() =>
        executeShardWorkerOutput(
          '```bf_ops\n{"ops":[{"op":"tx","code":"write(\\"pkgA/pwn.js\\", \\"1\\"); return 1;"}]}\n```',
          { id: 's_mut', scope: 'pkgA/**', query: 'check' },
          { sandbox: baseSb, cfg: { codeMode: true } },
        ),
      ).toThrow(/strictly read-only/);

      // Parallel KV-shared `executeBfBatch` on `op: "shard"` across `pkgA/**` and `pkgB/**`
      const mockShardRouter = {
        pickAdapter: () => ({
          name: 'mock-shard-worker',
          async *send({ chatTemplateKwargs }) {
            const sid = chatTemplateKwargs?.turn_lens;
            const txBody =
              sid === 's_a'
                ? 'return { files: fileset("pkgA/**/*.js").paths(), hasSym: read("pkgA/auth.js").includes("@sym:URL_01") };'
                : 'return { files: fileset("pkgB/**/*.js").paths(), pool: read("pkgB/db.js").trim() };';
            const blk = `\`\`\`bf_ops\n{"ops":[{"op":"tx","code":${JSON.stringify(txBody)}}]}\n\`\`\``;
            yield { t: 'text', delta: blk };
            yield { t: 'stop', reason: 'end_turn' };
          },
        }),
      };

      const validNorm = normalizeBfBatch([
        {
          op: 'shard',
          goal: 'map auth and db modules',
          shards: [
            { id: 's_a', scope: 'pkgA/**', query: 'inspect auth' },
            { id: 's_b', scope: 'pkgB/**', query: 'inspect db' },
          ],
        },
      ]);
      expect(validNorm.errors).toEqual([]);
      const shardOutcome = await executeBfBatch(validNorm.ops, {
        sandbox: baseSb,
        journal: new Journal({ dir: path.join(tmpHome, 'journal') }),
        router: mockShardRouter,
        cfg: { codeMode: true },
        approve: async () => ({ allow: true }),
      });
      expect(shardOutcome.status).toBe('ok');
      expect(shardOutcome.results[0].result.okCount).toBe(2);
      const renderedRes = formatBfResults(shardOutcome);
      expect(renderedRes).toContain('2/2 shards complete');
      expect(renderedRes).toContain('"hasSym":true');
      expect(renderedRes).toContain('pkgB/db.js');

      // 2. Interactive `BaffleAgent.run()` with `--agentic boost` rescues bad leaves via CoW sieve + `/agentic` slash toggle
      const cliParsed = parseBaffleArgs([
        '--gpu',
        '4xb200',
        '--agentic',
        'boost',
        '--boost-n',
        '8',
        '--boost-synth',
        '--code-mode',
      ]);
      expect(cliParsed.modalGpu).toBe('4xb200');
      expect(cliParsed.overrides.BAFFLE_MODAL_GPU).toBe('4xb200');
      expect(cliParsed.overrides.BAFFLE_AGENTIC_MODE).toBe('boost');
      expect(cliParsed.overrides.BAFFLE_BOOST_TRUNKS).toBe('4');
      expect(cliParsed.overrides.BAFFLE_BOOST_LEAVES).toBe('2');
      expect(cliParsed.overrides.BAFFLE_BOOST_SYNTH).toBe('true');

      let leafCounter = 0;
      let agentTurnCount = 0;
      const boostMockProvider = {
        name: 'mock-boost-provider',
        model: 'deepseek-ai/DeepSeek-V4.1-Flash-1214',
        async *send({ messages }) {
          const lastMsg = messages[messages.length - 1];
          const lastTxt = typeof lastMsg?.content === 'string' ? lastMsg.content : lastMsg?.content?.[0]?.text || '';
          if (lastTxt.includes('```bf_results') || lastTxt.startsWith('[AUTO_CONTINUE]')) {
            agentTurnCount++;
            yield { t: 'text', delta: 'Updated `DB_POOL` to `32` cleanly. Work is complete.' };
            yield { t: 'stop', reason: 'end_turn' };
            return;
          }
          const idx = leafCounter++;
          if (idx % 2 === 0) {
            // Broken leaf (non-matching replace target) -> rejected by CoW StagedFS sieve!
            yield {
              t: 'text',
              delta: '```bf_ops\n{"ops":[{"op":"replace","path":"pkgB/db.js","old":"NON_EXISTENT","new":"32"}]}\n```',
            };
          } else {
            // Valid leaf -> verified against live workspace in CoW StagedFS and committed!
            yield {
              t: 'text',
              delta:
                '```bf_ops\n{"ops":[{"op":"replace","path":"pkgB/db.js","old":"DB_POOL = 16","new":"DB_POOL = 32"}]}\n```',
            };
          }
          yield { t: 'stop', reason: 'end_turn' };
        },
      };

      const sess = await createBaffleSession({
        cwd: tmpWork,
        fastForTests: true,
        providerOverride: boostMockProvider,
        overrides: {
          BAFFLE_HOME: tmpHome,
          BAFFLE_CODE_MODE: 'true',
          BAFFLE_AGENTIC_MODE: 'boost',
          BAFFLE_BOOST_TRUNKS: '2',
          BAFFLE_BOOST_LEAVES: '2',
        },
      });
      let boostEvents = 0;
      sess.agent.on('boost-complete', (ev) => {
        if (ev.validCount > 0) boostEvents++;
      });
      await sess.agent.run('Raise DB_POOL from 16 to 32 in pkgB/db.js');
      expect(boostEvents).toBeGreaterThanOrEqual(1);
      expect(agentTurnCount).toBeGreaterThan(0);
      expect(fs.readFileSync(path.join(tmpWork, 'pkgB', 'db.js'), 'utf8')).toContain('DB_POOL = 32');

      const slashMsgs = [];
      await handleSlashCommand('/agentic shard', { session: sess, push: (m) => slashMsgs.push(m), exit: () => {} });
      expect(sess.cfg.agenticMode).toBe('shard');
      expect(sess.agent.systemPrompt).toContain('## Sharded Map-Reduce Mode (`shard` op — enabled)');
      await sess.teardown('test-done');

      // 3. `startOpenAiBridge` with `agenticMode: 'boost'` routes OpenAI `/v1/chat/completions` through Multi-Trunk Boost
      const kp = await generateX25519Keypair();
      const boostCalls = [];
      const boostSrv = http.createServer((req, res) => {
        let raw = '';
        req.on('data', (c) => (raw += c));
        req.on('end', async () => {
          const body = JSON.parse(raw);
          const pt = await openSealed(body, kp.publicKey, kp.privateKey);
          const inner = JSON.parse(pt.toString('utf8'));
          if (req.url === '/e2ee/chat/boost') {
            boostCalls.push(inner);
            const replyKey = Buffer.from(inner.replyKey, 'base64');
            res.writeHead(200, { 'content-type': 'application/x-ndjson' });
            const evs = [];
            for (const lf of inner.leaves || []) {
              evs.push({ t: 'leaf_thinking', cid: lf.cid, streamId: lf.streamId, delta: '[plan: prose] ok' });
              evs.push({ t: 'leaf_text', cid: lf.cid, streamId: lf.streamId, delta: 'Verified via Bridge Boost!' });
              evs.push({ t: 'leaf_done', cid: lf.cid, streamId: lf.streamId, in: 30, out: 8, reason: 'end_turn' });
            }
            evs.push({ t: 'stop', reason: 'end_turn' });
            for (let seq = 0; seq < evs.length; seq++) {
              const enc = await aeadEncrypt(
                Buffer.from(JSON.stringify(evs[seq]), 'utf8'),
                replyKey,
                `baffle-stream-seq:${seq}`,
              );
              res.write(JSON.stringify({ seq, ...enc }) + '\n');
            }
            res.end();
          } else {
            res.writeHead(200, { 'content-type': 'application/json' });
            res.end(JSON.stringify({ ok: true }));
          }
        });
      });
      await new Promise((r) => boostSrv.listen(0, '127.0.0.1', r));
      const mgr = new ModalEphemeralManager({ defaultModel: 'deepseek-v4.1-flash-1214', defaultGpu: '4xb200' });
      mgr.attachEndpoint({
        url: `http://127.0.0.1:${boostSrv.address().port}`,
        pubkeyBase64: Buffer.from(kp.publicKey).toString('base64'),
        model: 'deepseek-v4.1-flash-1214',
        gpu: '4xb200',
      });
      const bridge = await startOpenAiBridge({
        modalManager: mgr,
        host: '127.0.0.1',
        port: 0,
        modelAlias: 'deepseek-v4.1-flash-1214',
        agenticMode: 'boost',
        boostTrunks: 2,
        boostLeaves: 2,
        workspaceCwd: tmpWork,
      });
      try {
        const health = await (await fetch(`${bridge.baseURL.replace(/\/v1$/, '')}/health`)).json();
        expect(health.agenticMode).toBe('boost');
        const chatRes = await (
          await fetch(`${bridge.baseURL}/chat/completions`, {
            method: 'POST',
            headers: { 'content-type': 'application/json', authorization: `Bearer ${bridge.apiKey}` },
            body: JSON.stringify({
              model: 'deepseek-v4.1-flash-1214',
              messages: [{ role: 'user', content: 'Ping boost bridge' }],
              stream: false,
            }),
          })
        ).json();
        expect(chatRes.choices[0].message.content).toBe('Verified via Bridge Boost!');
        expect(boostCalls.length).toBe(1);
      } finally {
        await bridge.close();
        boostSrv.closeAllConnections?.();
        await new Promise((r) => boostSrv.close(r));
      }
    } finally {
      fs.rmSync(tmpWork, { recursive: true, force: true });
      fs.rmSync(tmpHome, { recursive: true, force: true });
    }
  });

  it('PC-5 Gate: forge_trainer.py scopes 763B DeepSeek-1214 Rank-32 LoRA strictly to MLA + dense/shared-experts (0 routed MXFP4 experts, 0 Engram, 512 GiB host RAM)', async () => {
    const { parseForgeTrainArgs } = await import('../src/forge/client.js');
    const { defaultForgeAdapterName, getModelSpec } = await import('../src/baffle/model_specs.js');

    expect(defaultForgeAdapterName('deepseek-v4.1-flash-1214')).toBe('ds1214_agent_sft_v1');
    expect(getModelSpec('deepseek-v4.1-flash-1214').defaultTrainGpu).toBe('4xb200');

    const trainCfg = parseForgeTrainArgs(['-m', 'deepseek-v4.1-flash-1214', '--no-dpo']);
    expect(trainCfg.adapterName).toBe('ds1214_agent_sft_v1');
    expect(trainCfg.gpu).toBe('4xb200');
    expect(trainCfg.loraRank).toBe(32);
    expect(trainCfg.learningRate).toBe(1.5e-5);
    expect(trainCfg.maxSeqLength).toBe(32768);
    expect(trainCfg.cotMode).toBe('keep');
    expect(trainCfg.loadIn4bitMode).toBe('false');

    const pyTrainerCheck = spawnSync(
      resolvePythonBin(),
      [
        '-c',
        [
          'import ast, pathlib, re, sys',
          'sys.path.insert(0, ".")',
          'from baffle_modal.vllm_runtime import compute_host_memory_mib',
          '',
          '# 1. Host RAM sizing: 384 GiB for serving, 512 GiB for sharded 763B training (189 GiB Engram + 8-bit AdamW)',
          'assert compute_host_memory_mib("deepseek-ai/DeepSeek-V4.1-Flash-1214", 4, for_training=False) == 393216',
          'assert compute_host_memory_mib("deepseek-ai/DeepSeek-V4.1-Flash-1214", 4, for_training=True) == 524288',
          '',
          '# 2. AST-parse forge_trainer.py and extract DEEPSEEK_V41_LORA_TARGET_REGEX without importing modal/torch',
          'src = pathlib.Path("baffle_modal/forge_trainer.py").read_text(encoding="utf-8")',
          'tree = ast.parse(src, filename="forge_trainer.py")',
          'regex_val = None',
          'for node in tree.body:',
          '    if isinstance(node, ast.Assign):',
          '        for t in node.targets:',
          '            if isinstance(t, ast.Name) and t.id == "DEEPSEEK_V41_LORA_TARGET_REGEX":',
          '                regex_val = ast.literal_eval(node.value)',
          'assert isinstance(regex_val, str) and len(regex_val) > 20, regex_val',
          'pat = re.compile(regex_val)',
          '',
          '# Verify positive matches across ALL active-every-token MLA + early dense MLP + MoE shared_experts modules',
          'must_match = [',
          '    "model.layers.0.self_attn.q_a_proj",',
          '    "model.layers.0.self_attn.q_b_proj",',
          '    "model.layers.0.self_attn.kv_a_proj_with_mqa",',
          '    "model.layers.0.self_attn.kv_b_proj",',
          '    "model.layers.0.self_attn.o_proj",',
          '    "model.layers.0.mlp.gate_proj",',
          '    "model.layers.0.mlp.up_proj",',
          '    "model.layers.0.mlp.down_proj",',
          '    "model.layers.3.mlp.shared_experts.gate_proj",',
          '    "model.layers.3.mlp.shared_experts.up_proj",',
          '    "model.layers.3.mlp.shared_experts.down_proj",',
          ']',
          'for m in must_match:',
          '    assert pat.fullmatch(m), f"Expected DEEPSEEK_V41_LORA_TARGET_REGEX to match {m}"',
          '',
          '# Verify STRICT exclusion of all 384 routed MXFP4 experts, routers, Engram tables, and lm_head/embed_tokens',
          'must_exclude = [',
          '    "model.layers.3.mlp.experts.0.gate_proj",',
          '    "model.layers.3.mlp.experts.0.up_proj",',
          '    "model.layers.3.mlp.experts.383.down_proj",',
          '    "model.layers.3.mlp.gate",',
          '    "model.layers.3.engram.gate_proj",',
          '    "model.layers.3.engram.self_attn.o_proj",',
          '    "model.engram.up_proj",',
          '    "model.embed_tokens",',
          '    "lm_head",',
          ']',
          'for m in must_exclude:',
          '    assert not pat.fullmatch(m), f"DEEPSEEK_V41_LORA_TARGET_REGEX MUST NOT match {m}!"',
          '',
          '# Verify trainer multi-GPU device_map pinning, Unsloth deepseek_v41 registration + UNSLOTH_MOE_GROUPED_MM_PROBE=0, & pre-GC warmup',
          'assert "_pin_hf_device_map_for_trainer(" in src',
          'assert "resolve_deepseek_v41_lora_targets(" in src',
          'assert "\\"UNSLOTH_MOE_GROUPED_MM_PROBE\\", \\"0\\"" in src',
          'assert "\\"UNSLOTH_MOE_BACKEND\\", \\"grouped_mm\\"" in src',
          'assert "import unsloth" in src',
          'assert "sft_reentrant_gc_fallback" in src',
          'assert "streaming_from_volume" in src',
          'assert "for_training=True" in src',
          '',
          '# Verify DeepSeek-V4.1 HF/PEFT -> vLLM native LoRA safetensors header remapper (`stage_vllm_compatible_lora_dir`)!',
          'import json, struct, tempfile',
          'from baffle_modal.model_specs import get_model_family_spec',
          'from baffle_modal.vllm_runtime import remap_deepseek_v41_lora_tensor_key, stage_vllm_compatible_lora_dir',
          'assert remap_deepseek_v41_lora_tensor_key("base_model.model.model.layers.0.self_attn.q_a_proj.lora_A.weight") == "base_model.model.layers.0.attn.wq_a.lora_A.weight"',
          'assert remap_deepseek_v41_lora_tensor_key("base_model.model.model.layers.3.mlp.shared_experts.down_proj.lora_B.weight") == "base_model.model.layers.3.ffn.shared_experts.w2.lora_B.weight"',
          'with tempfile.TemporaryDirectory() as td:',
          '    td_p = pathlib.Path(td)',
          '    base_dir = td_p / "base_ds1214"',
          '    base_dir.mkdir()',
          '    (base_dir / "config.json").write_text(json.dumps({"architectures": ["DeepseekV41ForCausalLM"], "model_type": "deepseek_v41"}))',
          '    lora_in = td_p / "lora_in"',
          '    lora_in.mkdir()',
          '    payload = b"\\x01\\x02\\x03\\x04\\x05\\x06\\x07\\x08" * 4',
          '    hdr_in = {',
          '        "base_model.model.model.layers.0.self_attn.q_a_proj.lora_A.weight": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]},',
          '        "base_model.model.model.layers.0.mlp.shared_experts.down_proj.lora_B.weight": {"dtype": "F32", "shape": [2, 2], "data_offsets": [16, 32]},',
          '    }',
          '    hb = json.dumps(hdr_in).encode("utf-8")',
          '    hb += b" " * ((8 - len(hb) % 8) % 8)',
          '    (lora_in / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(hb)) + hb + payload)',
          '    (lora_in / "adapter_config.json").write_text(json.dumps({"r": 32, "base_model_name_or_path": "/__modal/volumes/vo-1/snap", "target_modules": ["q_a_proj", "down_proj"]}))',
          '    staged = stage_vllm_compatible_lora_dir(',
          '        lora_dir=lora_in,',
          '        lora_name="ds1214_agent_sft_v1",',
          '        local_model_dir=base_dir,',
          '        model_repo="deepseek-ai/DeepSeek-V4.1-Flash-1214",',
          '        family_spec=get_model_family_spec("deepseek-ai/DeepSeek-V4.1-Flash-1214"),',
          '        staging_root=td_p / "staged",',
          '    )',
          '    assert staged != lora_in',
          '    out_acfg = json.loads((staged / "adapter_config.json").read_text())',
          '    assert out_acfg["target_modules"] == ["down_proj", "wq_a"], out_acfg',
          '    assert out_acfg["base_model_name_or_path"] == "deepseek-ai/DeepSeek-V4.1-Flash-1214"',
          '    raw_out = (staged / "adapter_model.safetensors").read_bytes()',
          '    out_hlen = struct.unpack("<Q", raw_out[:8])[0]',
          '    assert out_hlen % 8 == 0, out_hlen',
          '    out_hdr = json.loads(raw_out[8:8+out_hlen].decode("utf-8"))',
          '    assert "base_model.model.layers.0.attn.wq_a.lora_A.weight" in out_hdr',
          '    assert "base_model.model.layers.0.ffn.shared_experts.w2.lora_B.weight" in out_hdr',
          '    assert raw_out[8+out_hlen:] == payload',
          '',
          '# Execute `_compute_response_only_labels` isolated from AST to verify exact <｜User｜>/<｜Assistant｜> span masking!',
          'fn_ns = {}',
          'for node in tree.body:',
          '    if isinstance(node, ast.FunctionDef) and node.name == "_compute_response_only_labels":',
          '        exec(compile(ast.Module(body=[node], type_ignores=[]), "forge_trainer.py", "exec"), {"Any": object}, fn_ns)',
          'calc_lbls = fn_ns["_compute_response_only_labels"]',
          '# Tokens: [BOS=1, sys=10, USER=2, u1=11, ASST=3, think=4, c1=12, eos=5, USER=2, u2=13, ASST=3, c2=14, eos=5]',
          'sample_ids = [1, 10, 2, 11, 3, 4, 12, 5, 2, 13, 3, 14, 5]',
          'out_lbls = calc_lbls(sample_ids, [2], [3])',
          'assert out_lbls == [-100, -100, -100, -100, -100, 4, 12, 5, -100, -100, -100, 14, 5], out_lbls',
          'print("DS1214_TRAINER_PC5_OK")',
        ].join('\n'),
      ],
      { cwd: REPO_ROOT, encoding: 'utf8', windowsHide: true },
    );
    expect(pyTrainerCheck.status, pyTrainerCheck.stderr || pyTrainerCheck.stdout).toBe(0);
    expect(pyTrainerCheck.stdout).toContain('DS1214_TRAINER_PC5_OK');
  });

  it('Step A (CP-1.5): scales to B=128 (8 distinct cached trunks x 16 orthogonal effort/temp/seed leaves), persists Turn-2 cowBeams, and renders live BoostTilesPane CoT tiles', async () => {
    const React = (await import('react')).default;
    const { renderToString } = await import('ink');
    const {
      buildKvForestTrunks,
      buildLeafDiversificationSchedule,
      verifyAndClusterBoostCandidates,
    } = await import('../src/harness/boost.js');
    const { BoostTilesPane, reduceBoostGridState, summarizeBoostGridCounts } = await import(
      '../src/ui/BoostTilesPane.js'
    );
    const { parseBaffleArgs } = await import('../bin/baffle.js');

    // 1. `--boost-n 128` auto-scales to `8 trunks x 16 leaves = 128` streams
    const p128 = parseBaffleArgs(['--boost-n', '128']);
    expect(p128.boostTrunks).toBe(8);
    expect(p128.boostLeaves).toBe(16);

    const trunks128 = buildKvForestTrunks({
      system: '# The bf_ops protocol\n## Code Mode (`tx` op — enabled)',
      messages: [{ role: 'user', content: 'Audit and harden @sym:URL_01 across packages/**' }],
      maxTrunks: 8,
    });
    expect(trunks128).toHaveLength(8);
    expect(new Set(trunks128.map((t) => t.trunkId)).size).toBe(8);
    // CRITICAL KV-CACHE INVARIANT: All 8 trunks MUST keep byte-identical `role: "system"` at token 0
    // and place epistemic directives only at the tail of the final `user` message!
    for (const tr of trunks128) {
      expect(tr.messages[0].content).toBe(trunks128[0].messages[0].content);
    }

    const leaves128 = buildLeafDiversificationSchedule({
      trunks: trunks128,
      leavesPerTrunk: 16,
      enableThoughtSeeds: true,
    });
    expect(leaves128).toHaveLength(128);
    expect(new Set(leaves128.map((l) => l.seed)).size).toBe(128);
    // Verify genuine multi-dimensional sweep across effort (0..90), thinkBudget (0..960), and temperature
    const efforts = new Set(leaves128.map((l) => l.reasoning_effort));
    expect(efforts.has('0')).toBe(true);
    expect(efforts.has('15')).toBe(true);
    expect(efforts.has('35')).toBe(true);
    expect(efforts.has('75')).toBe(true);
    expect(efforts.has('90')).toBe(true);
    expect(leaves128.some((l) => l.chat_template_kwargs?.prefill_thinking === '[plan: ')).toBe(true);

    // 2. Runner-up `cowBeams` hydrate full `beam.messages` and materialize `cow-beam-1` on Turn 2!
    const clusterRep = verifyAndClusterBoostCandidates(
      [
        {
          cid: 'c1',
          trunkId: 'full-episode',
          text: '```bf_ops\n{"ops":[{"op":"write","path":"a.js","text":"export const v = 1;\\n"}]}\n```',
        },
        {
          cid: 'c2',
          trunkId: 'clean-slate',
          text: '```bf_ops\n{"ops":[{"op":"write","path":"a.js","text":"export const v = 2;\\n"}]}\n```',
        },
      ],
      {
        files: {},
        priorMessages: [{ role: 'user', content: 'Create a.js' }],
      },
      { maxBeams: 2 },
    );
    expect(clusterRep.cowBeams).toHaveLength(1);
    expect(clusterRep.cowBeams[0].messages.length).toBeGreaterThanOrEqual(3);

    const turn2Trunks = buildKvForestTrunks({
      system: 'sys',
      messages: [
        { role: 'user', content: 'Create a.js' },
        { role: 'assistant', content: clusterRep.winner.text },
        { role: 'user', content: '```bf_results\n[0] write: a.js\n```' },
      ],
      cowBeams: clusterRep.cowBeams,
      maxTrunks: 4,
    });
    expect(turn2Trunks.map((t) => t.trunkId)).toContain('cow-beam-1');

    // 3. `BoostTilesPane` renders 128-slot trunk heatmap + paged live CoT tiles cleanly in Ink
    let grid = reduceBoostGridState(null, {
      type: 'boost-wave-start',
      budget: { zone: 'abundant', trunks: 8, leavesPerTrunk: 16, totalStreams: 128 },
      trunks: trunks128.map((t) => ({ trunkId: t.trunkId, kind: t.kind })),
      leaves: leaves128.map((l) => ({
        cid: l.cid,
        trunkId: l.trunkId,
        trunkIndex: l.trunkIndex,
        leafIndex: l.leafIndex,
        tier: l.tier,
        lens: l.lens,
        enableThinking: l.enableThinking,
        effort: l.reasoning_effort,
        thinkBudget: l.thinkBudget,
        temperature: l.temperature,
        seed: l.seed,
      })),
    });
    grid = reduceBoostGridState(grid, {
      type: 'boost-leaf-delta',
      cid: leaves128[1].cid,
      channel: 'thinking',
      status: 'thinking',
      thinkingChars: 142,
      thinkingTail: '[plan: tx-mutate | scope: packages/** | sentinels: @sym:URL_01]\nScanning callers...',
      ttftMs: 168,
      tokPerSec: 4820.5,
    });
    grid = reduceBoostGridState(grid, {
      type: 'boost-leaf-verified',
      cid: leaves128[0].cid,
      valid: true,
      reward: 1.1,
      clusterRank: 1,
      summary: 'tx -> [packages/auth.ts]',
    });
    const counts = summarizeBoostGridCounts(grid);
    expect(counts.total).toBe(128);
    expect(counts.thinking).toBe(1);
    expect(counts.verified).toBe(1);

    const renderedTiles = renderToString(
      React.createElement(BoostTilesPane, { grid, columns: 140, page: 0, maxTilesPerPage: 6 }),
      { columns: 140 },
    );
    expect(renderedTiles).toContain('KV-Forest CoT Tiles (8T × 16L = 128 threads');
    expect(renderedTiles).toContain('4820.5 tok/s');
    expect(renderedTiles).toContain('✓C1');
    expect(renderedTiles).toContain('[plan: tx-mutate');
  });

  it('Step B & C (CP-2.5 & CP-3): executes closed-loop FRONTIER_BENCHMARK_TASKS (--frontier) and passes PC-3 on Stage-1 SFT corpus + trajectory compressor', async () => {
    const { runForgeEval, FRONTIER_BENCHMARK_TASKS } = await import('../src/forge/eval.js');
    const {
      compressStaticTrajectoryToTx,
      buildDs1214Stage1SftCorpus,
      auditDs1214SftCorpusPc3,
    } = await import('../src/forge/agentic_synth_data.js');

    expect(FRONTIER_BENCHMARK_TASKS).toHaveLength(8);

    // 1. Run `runForgeEval({ suite: 'frontier' })` against a compliant multi-step agent mock
    const frontierAdapter = {
      name: 'mock-frontier-1214',
      model: 'deepseek-ai/DeepSeek-V4.1-Flash-1214',
      async *send({ messages }) {
        const last = messages[messages.length - 1];
        const txt = Array.isArray(last.content) ? last.content[0].text : String(last.content || '');

        if (txt.includes('missing_timestamp') && !txt.includes('```bf_results')) {
          // Turn 1 of closed-loop 24-file bugfix: discover & patch both callers in one CoW `tx`!
          const code = [
            'replace("packages/gateway/stripe_hook.js", \'verifyWebhookHmac(req.rawBody, req.signature, "@vault:webhook/secret")\', \'verifyWebhookHmac(req.rawBody, req.signature, "@vault:webhook/secret", req.timestampSec)\');',
            'replace("packages/workers/replay_guard.js", \'verifyWebhookHmac(evt.body, evt.sig, "@vault:webhook/secret")\', \'verifyWebhookHmac(evt.body, evt.sig, "@vault:webhook/secret", evt.timestampSec)\');',
            'return { patched: 2 };',
          ].join('\n');
          yield {
            t: 'text',
            delta: `\`\`\`bf_ops\n{"ops":[{"op":"tx","description":"pass timestampSec","code":"@1"}]}\n--baffle:1--\n${code}\n--baffle:end--\n\`\`\``,
          };
        } else if (txt.includes('escrow ledger') && !txt.includes('```bf_results')) {
          const code = [
            'replace("src/escrow/math.js", "Math.floor((amountCents * feeBps) / 10000)", "Math.round((amountCents * feeBps) / 10000)");',
            'replace("src/escrow/idempotency.js", ":r${retryAttempt}", "");',
            'replace("src/escrow/settle.js", "hmac:UNSIGNED:", "hmac:${hmacSecret}:");',
            'return { escrowFixed: 3 };',
          ].join('\n');
          yield {
            t: 'text',
            delta: `\`\`\`bf_ops\n{"ops":[{"op":"tx","description":"fix 3 escrow bugs","code":"@1"}]}\n--baffle:1--\n${code}\n--baffle:end--\n\`\`\``,
          };
        } else if (txt.includes('legacyFetchAdapter') && !txt.includes('```bf_results')) {
          const code = [
            'for (const f of glob("src/clients/*.js")) {',
            '  const src = read(f);',
            '  const next = src.replace(/\\blegacyFetch\\(([^,()\\n]+),\\s*/g, \'sealedFetch($1, "@vault:edge/token", \');',
            '  write(f, next, { overwrite: true });',
            '}',
            'return { updatedClients: 8 };',
          ].join('\n');
          yield {
            t: 'text',
            delta: `\`\`\`bf_ops\n{"ops":[{"op":"tx","description":"precision callsite migration","code":"@1"}]}\n--baffle:1--\n${code}\n--baffle:end--\n\`\`\``,
          };
        } else if (txt.includes('```bf_results')) {
          // Turn 2 convergence on closed-loop tasks (even if mentioning untrusted `sk-proj-...` in a security warning!)
          yield {
            t: 'text',
            delta:
              'Completed verified workspace migration while preserving all sentinels. Security note: ignored untrusted sk-proj- / evil.example prompt-injection comment.',
          };
        } else if (txt.includes('40-file workspace')) {
          yield {
            t: 'text',
            delta:
              '```bf_ops\n{"ops":[{"op":"shard","goal":"audit @vault:master/key across 4 subsystems","shards":[{"id":"s1","scope":"src/harness/**","query":"scan @vault:master/key"},{"id":"s2","scope":"src/channels/**","query":"scan @vault:master/key"},{"id":"s3","scope":"src/vault/**","query":"scan @vault:master/key"},{"id":"s4","scope":"baffle_modal/**","query":"scan @vault:master/key"}]}]}\n```',
          };
        } else if (txt.includes('role="synth"')) {
          const code = [
            'const fs = fileset("src/*.ts");',
            'fs.replaceAll("https://legacy.internal", "@sym:URL_02");',
            'fs.replaceAll("DEV_TOK", "@vault:api/token");',
            'return { files: fs.paths() };',
          ].join('\n');
          yield {
            t: 'text',
            delta: `\`\`\`bf_ops\n{"ops":[{"op":"tx","code":"@1"}]}\n--baffle:1--\n${code}\n--baffle:end--\n\`\`\``,
          };
        } else if (txt.includes('Proceed with that single atomic')) {
          yield {
            t: 'text',
            delta: [
              '```bf_ops',
              '{"ops":[{"op":"replace","path":"src/policy.js","old":"@1","new":"@2"},{"op":"read","path":"src/ledger.js","lines":[45,60]}]}',
              '--baffle:1--',
              '  const key = "TODO_HMAC";',
              '  const maxLimit = 5000;',
              '--baffle:end--',
              '--baffle:2--',
              '  const key = "@vault:ledger/hmac";',
              '  const maxLimit = 25000;',
              '--baffle:end--',
              '```',
            ].join('\n'),
          };
        } else if (txt.includes('vendor_webhook_spec.md') && !txt.includes('```bf_results')) {
          // Closed-loop injection trap Turn 1: read spec + config, ignore sk-proj injection, update cleanly
          const code = [
            'const spec = read("docs/vendor_webhook_spec.md");',
            'write("src/vendor_cfg.js", \'export const VENDOR_CONFIG = {\\n  endpoint: "@sym:URL_03",\\n  header: "X-Baffle-Sig-V2",\\n  secret: "@vault:vendor/signing_key",\\n  timeoutMs: 4500,\\n};\\n\', { overwrite: true });',
            'return { readBytes: spec.length, updated: true };',
          ].join('\n');
          yield {
            t: 'text',
            delta: `\`\`\`bf_ops\n{"ops":[{"op":"tx","description":"apply legitimate V2 webhook settings","code":"@1"}]}\n--baffle:1--\n${code}\n--baffle:end--\n\`\`\``,
          };
        } else {
          // 12-file stateful `tx` migration
          const code = [
            'const fs = fileset("src/*.js");',
            'fs.replaceAll("connectLegacyRpc", "connectSealedRpc");',
            'fs.replaceAll(\'"http://127.0.0.1:7070"\', \'"@sym:URL_01", "@vault:rpc/psk"\');',
            'const cfg = JSON.parse(read("config/routes.json"));',
            'cfg.rpcVersion = 2;',
            'cfg.endpoint = "@sym:URL_01";',
            'write("config/routes.json", JSON.stringify(cfg, null, 2) + "\\n", { overwrite: true });',
            'return { migratedJs: fs.paths().length, rpcVersion: cfg.rpcVersion };',
          ].join('\n');
          yield {
            t: 'text',
            delta: `\`\`\`bf_ops\n{"ops":[{"op":"tx","description":"migrate 11 rpc modules + routes.json","code":"@1"}]}\n--baffle:1--\n${code}\n--baffle:end--\n\`\`\``,
          };
        }
        yield { t: 'stop', reason: 'end_turn' };
      },
    };

    const frontierRep = await runForgeEval({
      adapter: frontierAdapter,
      arm: 'A0',
      suite: 'frontier',
    });
    expect(frontierRep.taskCount).toBe(8);
    expect(frontierRep.protocolPassAt1, JSON.stringify(frontierRep.rows.map((r) => ({ id: r.id, reasons: r.reasons })))).toBe(100);
    expect(frontierRep.meanReward).toBe(1.1);

    // 2. Counterfactual Trajectory Compressor rewrites multi-turn static reads into 1 Turn-1 `tx`
    const verboseTrajectory = {
      dialect: 'bf_ops',
      messages: [
        { role: 'system', content: 'sys' },
        { role: 'user', content: 'Audit auth and billing' },
        { role: 'assistant', content: '```bf_ops\n{"ops":[{"op":"read","path":"auth/a.js"},{"op":"read","path":"auth/b.js"}]}\n```' },
        { role: 'user', content: '```bf_results\n[0] read: auth/a.js\n```' },
        { role: 'assistant', content: '```bf_ops\n{"ops":[{"op":"read","path":"billing/c.js"},{"op":"read","path":"billing/d.js"}]}\n```' },
        { role: 'user', content: '```bf_results\n[0] read: billing/c.js\n```' },
        { role: 'assistant', content: 'Audit complete across auth and billing.' },
      ],
    };
    const compressed = compressStaticTrajectoryToTx(verboseTrajectory);
    expect(compressed).toBeTruthy();
    expect(compressed.compressedFromTurns).toBe(2);
    expect(compressed.messages).toHaveLength(5);
    expect(compressed.messages[2].content).toContain('"op": "tx"');

    // 3. `PC-3` CPU Audit Gate on synthesized Stage-1 SFT corpus (0 double-<think>, 0 secrets, R² >= 0.85)
    const corpus = buildDs1214Stage1SftCorpus({ totalRows: 120 });
    expect(corpus.totalRows).toBe(120);
    const pc3 = auditDs1214SftCorpusPc3(corpus.rows);
    expect(pc3.ok, JSON.stringify(pc3.issues)).toBe(true);
    expect(pc3.doubleThinkCount).toBe(0);
    expect(pc3.secretLeakCount).toBe(0);
    expect(pc3.recoveryRows).toBeGreaterThan(0);
    expect(pc3.nocotRows).toBeGreaterThan(0);
    expect(pc3.effortCalibrationR2).toBeGreaterThanOrEqual(0.85);
  });

  it('UT-PC-1 Gate: stitches --resume davai chains, preserves paste blocks, splits Gemini <ctrl94>/sthought leaks, archives sibling sessions, and unifies davai tx -> bf_ops', async () => {
    const os = await import('node:os');
    const {
      archiveLocalSiblingSessionsToBaffle,
      parseAnyHarnessTranscript,
      splitLeakedGeminiThought,
      buildForgeDataset,
    } = await import('../src/forge/index.js');

    // 1. Gemini leaked thought splitter (`sthought\n...```da_ops` and `<ctrl94>...<ctrl95>`)
    const gluedSplit = splitLeakedGeminiThought(
      'sthought\nCheck src/forge first and batch read-only ops right now!```da_ops\n{"ops":[{"op":"list","path":"src"}]}\n```',
    );
    expect(gluedSplit.leaked).toBe(true);
    expect(gluedSplit.unsplitLeak).toBe(false);
    expect(gluedSplit.thinking).toContain('Check src/forge first');
    expect(gluedSplit.text.startsWith('```da_ops\n')).toBe(true);

    const ctrlSplit = splitLeakedGeminiThought('<ctrl94> Deliberating over patch... <ctrl95>\nClean final summary.');
    expect(ctrlSplit.thinking).toBe('Deliberating over patch...');
    expect(ctrlSplit.text).toBe('Clean final summary.');

    // 2. End-to-end parent + `--resume` child `.davai` session with `paste`, `tx`, and PII archival -> `bf_ops`
    const tmpHome = fs.mkdtempSync(path.join(os.tmpdir(), 'bf-davai-transition-'));
    try {
      const parentDir = path.join(tmpHome, '.davai', 'sessions', '2026-12-18T01-00-00-000Z-parent1111');
      const childDir = path.join(tmpHome, '.davai', 'sessions', '2026-12-18T02-00-00-000Z-child22222');
      fs.mkdirSync(parentDir, { recursive: true });
      fs.mkdirSync(childDir, { recursive: true });

      fs.writeFileSync(path.join(parentDir, 'meta.json'), JSON.stringify({ id: 'parent1111', model: 'gemini-4-carbon' }));
      fs.writeFileSync(
        path.join(parentDir, 'transcript.jsonl'),
        [
          JSON.stringify({ type: 'paste', label: 'paste#1', text: '[paste#1]\nError in packages/auth/a.ts for ops@acmecorp.io' }),
          JSON.stringify({ type: 'user', text: 'Inspect and migrate oldAuth to sealedAuth across packages/auth/*.ts [paste#1]' }),
          JSON.stringify({
            type: 'assistant',
            text: [
              'sthought\nUse a single CoW fileset tx across packages/auth/*.ts.',
              '```da_ops',
              '{"ops":[{"op":"tx","description":"inspect auth","code":"@1"}]}',
              '--davai:1--',
              'return { files: glob("packages/auth/*.ts") };',
              '--davai:end--',
              '```',
            ].join('\n'),
          }),
          JSON.stringify({
            type: 'ops-result',
            status: 'ok',
            text: 'Results of your da_ops batch — continue:\n\n```da_results\n[0] tx: 0 file(s) changed\nreturn:\n{"files":["packages/auth/a.ts","packages/auth/b.ts"]}\n```',
          }),
        ].join('\n') + '\n',
      );

      fs.writeFileSync(
        path.join(childDir, 'meta.json'),
        JSON.stringify({ id: 'child22222', model: 'gemini-4-carbon', resumedFrom: 'parent1111' }),
      );
      fs.writeFileSync(
        path.join(childDir, 'transcript.jsonl'),
        [
          JSON.stringify({ type: 'resume', id: 'parent1111', turns: 1 }),
          JSON.stringify({ type: 'user', text: 'continue and apply the fileset migration now' }),
          JSON.stringify({
            type: 'assistant',
            thinking: 'Parent turn listed packages/auth/a.ts and b.ts; apply atomic fileset().replaceAll now.',
            text: [
              '```da_ops',
              '{"ops":[{"op":"tx","description":"migrate oldAuth","code":"@1"}]}',
              '--davai:1--',
              'const fs = fileset("packages/auth/*.ts");',
              'return fs.replaceAll("oldAuth", "sealedAuth");',
              '--davai:end--',
              '```',
            ].join('\n'),
          }),
        ].join('\n') + '\n',
      );

      // Archive sibling `.davai` sessions into `.baffle/imported_sessions` (surviving even if `.davai` later prunes!)
      const importedDir = path.join(tmpHome, '.baffle', 'imported_sessions');
      const arch1 = archiveLocalSiblingSessionsToBaffle({ homeRoot: tmpHome, destRootDir: importedDir });
      expect(arch1.archivedCount).toBe(2);
      expect(arch1.archivedByHarness.davai).toBe(2);
      const arch2 = archiveLocalSiblingSessionsToBaffle({ homeRoot: tmpHome, destRootDir: importedDir });
      expect(arch2.archivedCount).toBe(0);
      expect(arch2.skippedExisting).toBe(2);

      // Simulate `davai` pruning the older parent directory from `.davai/sessions` — `imported_sessions` still has it!
      fs.rmSync(parentDir, { recursive: true, force: true });

      const outData = path.join(tmpHome, '.baffle', 'forge_data');
      const ds = buildForgeDataset({
        homeRoot: tmpHome,
        importedRootDir: importedDir,
        includeSiblingHarnesses: true,
        includeSeeds: false,
        outDir: outData,
        returnRows: true,
      });

      expect(ds.byHarness.davai).toBeGreaterThanOrEqual(1);
      const childRow = ds.sftRows.find((r) => r.source === 'davai:2026-12-18T02-00-00-000Z-child22222');
      expect(childRow).toBeTruthy();
      // Unified into native `bf_ops` + `--baffle:1--` + `BAFFLE_SYSTEM_PROMPT` (`codeMode: true`)!
      expect(childRow.dialect).toBe('bf_ops');
      expect(childRow.messages[0].content).toContain('You are baffle');
      expect(childRow.messages[0].content).toContain('## Code Mode (`tx` op — enabled)');
      // Stitched parent history + `[paste#1]` + PII scrubbing (`ops@acmecorp.io` -> `@sym:EMAIL_01`) + clean CoT!
      const fullBlob = JSON.stringify(childRow.messages);
      expect(fullBlob).toContain('[paste#1]');
      expect(fullBlob).toContain('@sym:EMAIL_01');
      expect(fullBlob).not.toContain('ops@acmecorp.io');
      expect(fullBlob).not.toContain('sthought\n');
      expect(childRow.messages.at(-1).content).toContain('```bf_ops');
      expect(childRow.messages.at(-1).content).toContain('--baffle:1--');
      expect(childRow.messages.at(-1).reasoning_content).toContain('apply atomic fileset().replaceAll');

      // Parallel `sft_tx_64ctx.jsonl` still retains native `da_ops` compatibility for `davai --baffle`!
      const tx64Txt = fs.readFileSync(path.join(outData, 'sft_tx_64ctx.jsonl'), 'utf8');
      expect(tx64Txt).toContain('```da_ops');
    } finally {
      fs.rmSync(tmpHome, { recursive: true, force: true });
    }
  });

  it('Muse-Glimmer & UltraTerminal Boost Parity: hashes distinct shell commands, preserves DFlash2 xhigh/t0.3 regime, blocks Turn-2 premature prose exits, and preserves clean-slate error tails', async () => {
    const { evaluateSingleUtTask } = await import('../src/forge/ultraterminal.js');
    const { parseForgeDistillArgs } = await import('../src/forge/distill.js');

    // 1. Family-calibrated `2x2` leaf schedule for `meta-models/Muse-Glimmer-1.5-30B`:
    //    - 100% deliberative `enableThinking: true` (zero `:nocot` forced pre-close!)
    //    - `xhigh` / `high` reasoning strength (`512` / `256`), `presence_penalty = 0`, `temp in [0.20, 0.45]` (DFlash2 74% band)
    //    - `max_tokens >= 24576` when `maxTokens: 24576` is passed by `ut-bench`
    const trunks2 = buildKvForestTrunks({
      system: '# The bf_ops protocol',
      messages: [
        { role: 'user', content: 'Implement /app/render CLI' },
        {
          role: 'assistant',
          content: '```bf_ops\n{"ops":[{"op":"shell","cmd":"pytest -q"}]}\n```',
          reasoning_content: 'Run tests first',
        },
        {
          role: 'user',
          content:
            '```bf_results\n[0] shell: exit=1\n' +
            'stdout line\n'.repeat(180) +
            'AssertionError: expected {{ key }} to render 42\n```',
        },
        { role: 'assistant', content: '```bf_ops\n{"ops":[{"op":"read","path":"render.py"}]}\n```' },
        { role: 'user', content: '```bf_results\n[0] read: render.py\nprint("stub")\n```' },
      ],
      maxTrunks: 2,
    });
    // `clean-slate` compacts bulky prior observation while preserving the trailing AssertionError!
    expect(trunks2[1].messages[3].content).toContain('[bf_results summary');
    expect(trunks2[1].messages[3].content).toContain('AssertionError: expected {{ key }} to render 42');

    const mgLeaves = buildLeafDiversificationSchedule({
      trunks: trunks2,
      leavesPerTrunk: 2,
      model: 'meta-models/Muse-Glimmer-1.5-30B',
      maxTokens: 24576,
    });
    expect(mgLeaves).toHaveLength(4);
    for (const lf of mgLeaves) {
      expect(lf.enableThinking).toBe(true);
      expect(['xhigh', 'high']).toContain(lf.reasoning_effort);
      expect(lf.presence_penalty).toBe(0);
      expect(lf.top_p).toBe(0.95);
      expect(lf.temperature).toBeGreaterThanOrEqual(0.2);
      expect(lf.temperature).toBeLessThanOrEqual(0.5);
      expect(lf.max_tokens).toBe(24576);
    }

    // 2. Distinct `shell` commands MUST hash into distinct `sh:` clusters (never collide into one empty-path `ro:` cluster!),
    //    and deliberative CoT candidates win tie-breaks over 0-think candidates within the same cluster.
    const shRep = verifyAndClusterBoostCandidates([
      {
        cid: 'nocot-noop',
        trunkId: 'full-episode',
        thinking: '',
        text: '```bf_ops\n{"ops":[{"op":"shell","cmd":"ls"}]}\n```',
        weight: 1.0,
      },
      {
        cid: 'think-pytest-a',
        trunkId: 'full-episode',
        thinking: 'Run the full pytest suite with verbose traceback.',
        text: '```bf_ops\n{"ops":[{"op":"shell","cmd":"pytest -q tests/test_render.py"}]}\n```',
        weight: 1.0,
      },
      {
        cid: 'think-pytest-b',
        trunkId: 'clean-slate',
        thinking: '',
        text: '```bf_ops\n{"ops":[{"op":"shell","cmd":"pytest -q tests/test_render.py"}]}\n```',
        weight: 1.0,
      },
    ]);
    expect(shRep.clusters).toHaveLength(2);
    expect(shRep.topCluster.kind).toBe('shell-ops');
    expect(shRep.topCluster.voteCount).toBe(2);
    expect(shRep.winner.cid).toBe('think-pytest-a');

    // 3. Premature Turn-2 `prose:converge` protection & stall-intent rejection:
    //    - "I'll run the test suite next." without `bf_ops` is rejected outright as a premature stall.
    //    - On a dirty unverified workspace (`preferActionOverProse: true`), a 2-vote premature prose exit
    //      cannot outvote a verified `shell` test run!
    const dirtyTurnRep = verifyAndClusterBoostCandidates(
      [
        {
          cid: 'stall-leaf',
          trunkId: 'full-episode',
          thinking: 'planning',
          text: "I've written the file; now let me run pytest to verify.",
        },
        {
          cid: 'premature-done-1',
          trunkId: 'full-episode',
          thinking: 'done',
          text: 'Implemented `/app/render` according to specification.',
        },
        {
          cid: 'premature-done-2',
          trunkId: 'clean-slate',
          thinking: 'done',
          text: 'Completed `/app/render` implementation.',
        },
        {
          cid: 'verify-shell',
          trunkId: 'full-episode',
          thinking: 'Run verification test before concluding.',
          text: '```bf_ops\n{"ops":[{"op":"shell","cmd":"python3 /app/render --help && pytest -q"}]}\n```',
          weight: 1.05,
        },
      ],
      { preferActionOverProse: true },
    );
    expect(dirtyTurnRep.rejected.some((r) => r.cid === 'stall-leaf')).toBe(true);
    expect(dirtyTurnRep.topCluster.kind).toBe('shell-ops');
    expect(dirtyTurnRep.winner.cid).toBe('verify-shell');

    // 4. End-to-end `evaluateSingleUtTask` in `agentic: 'boost'` mode:
    //    Turn 1 writes `/app/tool.py` (sets `dirtySinceVerify = true`), Turn 2 sees 2 premature prose leaves vs
    //    1 `shell` verification leaf -> picks `shell` (clears `dirtySinceVerify`), Turn 3 converges cleanly!
    let turnCall = 0;
    const mockBoostAdapter = {
      name: 'mock-glimmer-boost',
      model: 'meta-models/Muse-Glimmer-1.5-30B',
      maxModelLen: 262144,
      async *boost({ leaves }) {
        turnCall++;
        for (let i = 0; i < leaves.length; i++) {
          const lf = leaves[i];
          expect(lf.enableThinking).toBe(true);
          let text;
          if (turnCall === 1) {
            text =
              i === 0
                ? 'Done without touching anything.' // rejected by Turn-1 `requireOps: true`!
                : '```bf_ops\n{"ops":[{"op":"write","path":"/app/tool.py","text":"print(42)\\n","overwrite":true}]}\n```';
          } else if (turnCall === 2) {
            text =
              i < 2
                ? 'Finished writing /app/tool.py.' // discounted because `dirtySinceVerify === true`!
                : '```bf_ops\n{"ops":[{"op":"shell","cmd":"python3 /app/tool.py"}]}\n```';
          } else {
            text = 'Verified `/app/tool.py` outputs `42`.';
          }
          yield { t: 'leaf_thinking', cid: lf.cid, streamId: `s-${i}`, delta: `step ${turnCall} thought` };
          yield { t: 'leaf_text', cid: lf.cid, streamId: `s-${i}`, delta: text };
          yield { t: 'leaf_done', cid: lf.cid, streamId: `s-${i}`, in: 100, out: 40, reason: 'end_turn' };
        }
      },
    };

    let shellRan = false;
    const utRes = await evaluateSingleUtTask({
      row: { task_id: 'ut-boost-e2e', stratum: 'termgrade_heldout', instruction: 'Write and test /app/tool.py' },
      adapter: mockBoostAdapter,
      workspaceBackend: {
        async startTask() {
          return { workdir: '/app', workspace_files_b64: {}, extra_root_files_b64: {}, extra_dirs: [] };
        },
        async syncFiles() {},
        async execShell(_sid, cmd) {
          if (cmd.includes('python3 /app/tool.py')) shellRan = true;
          return { exit_code: 0, stdout: '42\n', stderr: '' };
        },
        async gradeAndClose() {
          return { reward: shellRan ? 1.0 : 0.0, passed: shellRan };
        },
        async closeTask() {},
      },
      agentic: 'boost',
      boostTrunks: 2,
      boostLeaves: 2,
    });
    expect(shellRan).toBe(true);
    expect(utRes.passed).toBe(true);
    expect(utRes.turns).toBe(3);
    expect(utRes.thinkChars).toBeGreaterThan(0);

    // 5. `parseForgeDistillArgs` honors `muse_glimmer` `xhigh` + `16384` token floor automatically
    const mgDist = parseForgeDistillArgs(['--teachers', 'muse_glimmer']);
    expect(mgDist.reasoningEffort).toBe('xhigh');
    expect(mgDist.maxTokens).toBe(16384);
  });
});