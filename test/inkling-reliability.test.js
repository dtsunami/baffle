/**
 * Inkling-2-Mini task-completion & reliability regression tests:
 *   1. `--lora` preservation + automatic `inkling2_26b_bf_ops_v1` checkpoint selection on `Inkling-2-Mini`
 *      (with `'none'`/`'base'` opt-out) + `reasoning_effort = 'low'`, `temperature = 0.25`, `max_tokens = 8192`.
 *   2. Premature-stall detection & automatic `[STALL_NUDGE]` recovery in `BaffleAgent` when a fast small model
 *      announces intent ("I'll inspect the diff.") without emitting a `bf_ops` block.
 *   3. `BaffleRouter` Architect -> Executor pairing when Modal E2EE is active (`isModalRef`).
 */
import { describe, it, expect } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import { createBaffleSession } from '../src/session/bootstrap.js';
import { detectPrematureStall, compactMessagesInPlace } from '../src/harness/loop.js';
import {
  ModalEphemeralManager,
  DEFAULT_INKLING_ADAPTER,
  defaultMaxModelLenForConfig,
} from '../src/baffle/modal_ephemeral.js';
import { parseBaffleArgs } from '../bin/baffle.js';
import { BaffleRouter } from '../src/baffle/router.js';
import { isolatedHome } from './helpers/tmp.js';

describe('Inkling-2-Mini task completion & checkpoint wiring', () => {
  it('detects premature intent-only stalls while allowing genuine final conclusions', () => {
    expect(detectPrematureStall('')).toBe('empty turn');
    expect(detectPrematureStall("Fair point — let me inspect the diff right now.")).toBe('announced intent without ops');
    expect(detectPrematureStall("I'll read src/a.js and run the tests.")).toBe('announced intent without ops');
    // Genuine final summary (even if earlier sentences say "I checked" or end with a real conclusion)
    expect(detectPrematureStall('All 113 tests pass across 11 suites and no regressions remain.')).toBeNull();
  });

  it('auto-nudges a stalled turn so the agent completes the task without needing a manual "so" prompt', async () => {
    const iso = isolatedHome();
    try {
      fs.writeFileSync(path.join(iso.work, 'hello.txt'), 'world\n');

      let callNum = 0;
      const stalledThenActingModel = {
        name: 'modal-e2ee(1xb200)',
        model: 'thinkingmachines/Inkling-2-Mini',
        async *send() {
          callNum++;
          if (callNum === 1) {
            // Turn 1: announces intent without emitting bf_ops!
            yield { t: 'text', delta: "I'll read hello.txt now to verify its contents." };
          } else if (callNum === 2) {
            // Turn 2 (after automatic [STALL_NUDGE]): emits valid bf_ops!
            yield { t: 'text', delta: '```bf_ops\n{"ops":[{"op":"read","path":"hello.txt"}]}\n```' };
          } else {
            // Turn 3: states concrete conclusion!
            yield { t: 'text', delta: 'Verified hello.txt contains "world".' };
          }
          yield { t: 'stop', reason: 'end_turn' };
        },
      };

      const session = await createBaffleSession({
        cwd: iso.work,
        fastForTests: true,
        providerOverride: stalledThenActingModel,
      });

      const nudges = [];
      session.agent.on('nudge', (n) => nudges.push(n));

      await session.agent.run('Verify hello.txt');

      expect(nudges).toHaveLength(1);
      expect(nudges[0].reason).toBe('announced intent without ops');
      expect(callNum).toBe(3);
      expect(session.agent.stats.ops).toBe(1);
      // Verify transient [STALL_NUDGE] was pruned from conversation history after recovery
      expect(session.agent.messages.some((m) => m.content?.[0]?.text?.startsWith('[STALL_NUDGE]'))).toBe(false);

      await session.teardown('test');
    } finally {
      iso.dispose();
    }
  });

  it('defaults Inkling-2-Mini Modal spawns to inkling2_26b_bf_ops_v1 while honoring --lora overrides and "base"', async () => {
    const fakeWorker = path.join(isolatedHome().work, 'fake_inkling_worker.mjs');
    fs.writeFileSync(
      fakeWorker,
      `const args = process.argv.slice(2);
const loraIdx = args.indexOf('--lora');
const lora = loraIdx !== -1 ? args[loraIdx + 1] : '';
process.stdout.write('BAFFLE_MODAL_READY ' + JSON.stringify({
  url: 'http://127.0.0.1:9',
  pubkey: Buffer.alloc(32, 7).toString('base64'),
  model: 'thinkingmachines/Inkling-2-Mini',
  lora,
  servingMerged: Boolean(lora),
  dspark: true,
  tp: 1,
  cachedOffline: true,
  hfCacheMs: 10,
  vllmInitMs: 20,
}) + '\\n');
setTimeout(() => {}, 5000);
`,
    );

    // 1. Bare `spawn({ model: 'inkling-2-mini', gpu: '1xb200' })` -> auto-selects `inkling2_26b_bf_ops_v1`!
    const mgr1 = new ModalEphemeralManager({
      modalCommand: process.execPath,
      modalArgsPrefix: [fakeWorker],
    });
    const st1 = await mgr1.spawn({ model: 'inkling-2-mini', gpu: '1xb200' });
    expect(st1.lora).toBe(DEFAULT_INKLING_ADAPTER);
    expect(st1.servingMerged).toBe(true);
    await mgr1.kill();

    // 2. Pre-set `mgr.activeLora = 'custom_v2'` (like CLI `--lora custom_v2`) survives `spawn({ gpu: '1xb200' })`!
    const mgr2 = new ModalEphemeralManager({
      defaultModel: 'inkling-2-mini',
      modalCommand: process.execPath,
      modalArgsPrefix: [fakeWorker],
    });
    mgr2.activeLora = 'custom_v2';
    const st2 = await mgr2.spawn({ gpu: '1xb200' });
    expect(st2.lora).toBe('custom_v2');
    await mgr2.kill();

    // 3. Explicit `lora: 'base'` opts out cleanly to raw base weights
    const mgr3 = new ModalEphemeralManager({
      modalCommand: process.execPath,
      modalArgsPrefix: [fakeWorker],
    });
    const st3 = await mgr3.spawn({ model: 'inkling-2-mini', gpu: '1xb200', lora: 'base' });
    expect(st3.lora).toBeNull();
    await mgr3.kill();
  });

  it('honors Architect -> Executor pairing even when Modal E2EE is live', () => {
    const fakeModalMgr = {
      gpuConfig: { gpu: '1xb200' },
      model: 'thinkingmachines/Inkling-2-Mini',
      activeLora: 'inkling2_26b_bf_ops_v1',
      isReady: () => true,
      asProviderAdapter: () => ({ name: 'modal-e2ee(1xb200)', model: 'thinkingmachines/Inkling-2-Mini' }),
    };
    const frontierArch = { name: 'anthropic', model: 'claude-opus-4-6' };
    const modalExec = { name: 'modal-e2ee(1xb200)', model: 'thinkingmachines/Inkling-2-Mini', isModalRef: true };

    const router = new BaffleRouter({
      primaryProvider: frontierArch,
      executorProvider: modalExec,
      modalManager: fakeModalMgr,
    });

    expect(router.pickAdapter({ isFollowUpStep: false }).name).toBe('anthropic');
    expect(router.pickAdapter({ isFollowUpStep: true }).name).toBe('modal-e2ee(1xb200)');
    expect(router.name).toBe('pair(anthropic->modal-e2ee(1xb200))');
  });

  it('auto-compacts older multi-file bf_results payloads before exceeding Modal vLLM 65k context ceiling', () => {
    const bigRead = (file) =>
      `Results of your bf_ops batch:\n\n\`\`\`bf_results\n[0] read: ${file} lines 1-1200 of 1200\n${'x'.repeat(65_000)}\n\`\`\``;

    const messages = [
      { role: 'user', content: [{ type: 'text', text: 'Prepare DeepSeek V4.1 plan' }] },
      { role: 'assistant', content: [{ type: 'text', text: '```bf_ops\n{"ops":[{"op":"read","path":"baffle.md"}]}\n```' }] },
      { role: 'user', content: [{ type: 'text', text: bigRead('baffle/baffle.md') }] },
      { role: 'assistant', content: [{ type: 'text', text: '```bf_ops\n{"ops":[{"op":"read","path":"forge_trainer.py"}]}\n```' }] },
      { role: 'user', content: [{ type: 'text', text: bigRead('baffle/baffle_modal/forge_trainer.py') }] },
      { role: 'assistant', content: [{ type: 'text', text: '```bf_ops\n{"ops":[{"op":"read","path":"client.js"}]}\n```' }] },
      { role: 'user', content: [{ type: 'text', text: bigRead('baffle/src/forge/client.js') }] },
    ];

    const res = compactMessagesInPlace(messages, 160_000);
    expect(res.compacted).toBe(true);
    expect(res.evictedCount).toBeGreaterThanOrEqual(1);
    expect(res.freedChars).toBeGreaterThan(50_000);
    // Original user goal and latest bf_results stay 100% intact!
    expect(messages[0].content[0].text).toBe('Prepare DeepSeek V4.1 plan');
    expect(messages[2].content[0].text).toContain('[earlier bf_results compacted');
    expect(messages[2].content[0].text).toContain('baffle/baffle.md');
    expect(messages[6].content[0].text.length).toBeGreaterThan(60_000);
  });

  it('defaults Inkling-2-Mini to 262,144 tokens on 1xB200 (131,072 on RTX-PRO-6000) and supports --ctx 1m up to 1,048,576', () => {
    expect(defaultMaxModelLenForConfig('thinkingmachines/Inkling-2-Mini', '1xb200')).toBe(262144);
    expect(defaultMaxModelLenForConfig('thinkingmachines/Inkling-2-Mini', 'rtx-pro-6000')).toBe(131072);
    expect(defaultMaxModelLenForConfig('thinkingmachines/Inkling-2-Mini', '1xh100')).toBe(131072);

    expect(parseBaffleArgs(['--ctx', '256k']).maxModelLen).toBe(262144);
    expect(parseBaffleArgs(['--ctx', '1m']).maxModelLen).toBe(1048576);
    expect(parseBaffleArgs(['--ctx', '1048576']).maxModelLen).toBe(1048576);
  });

  it('breaks infinite DPO read-looping via [CONVERGENCE_REQUIRED] before hitting MAX_STEPS silently', async () => {
    const iso = isolatedHome();
    try {
      fs.writeFileSync(path.join(iso.work, 'doc.md'), 'line 1\nline 2\nline 3\n');

      let turnIdx = 0;
      const overEagerReader = {
        name: 'modal-e2ee(1xb200)',
        model: 'thinkingmachines/Inkling-2-Mini',
        async *send({ messages }) {
          turnIdx++;
          const lastUser = messages[messages.length - 1].content[0].text;
          if (lastUser.includes('[CONVERGENCE_REQUIRED]')) {
            yield { t: 'text', delta: 'Here is the synthesized DeepSeek V4.1 SFT/DPO plan based on all inspected files.' };
          } else {
            // Simulates DPO over-eagerness: keeps reading slices/duplicates every turn unless told to converge!
            yield { t: 'text', delta: '```bf_ops\n{"ops":[{"op":"read","path":"doc.md"}]}\n```' };
          }
          yield { t: 'stop', reason: 'end_turn' };
        },
      };

      const session = await createBaffleSession({
        cwd: iso.work,
        fastForTests: true,
        providerOverride: overEagerReader,
      });

      let finalAssistant = '';
      session.agent.on('turn-end', ({ text }) => {
        finalAssistant = text;
      });

      await session.agent.run('Prepare the plan');

      // Duplicate read triggers convergence at turn 6 -> synthesized prose answer on turn 7 (well before 40)!
      expect(turnIdx).toBe(7);
      expect(finalAssistant).toContain('Here is the synthesized DeepSeek V4.1 SFT/DPO plan');

      await session.teardown('test-converge');
    } finally {
      iso.dispose();
    }
  });
});