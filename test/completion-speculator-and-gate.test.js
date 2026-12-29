/**
 * Regression suite for:
 *   - Model Solution A: 6-Slot DFlash-Style Discrete-Diffusion `CompletionSpeculator` +
 *     `harvestCompletionSpeculatorDataset` across `baffle` & `davai` transcripts.
 *   - Harness Solution B: `evaluateTurnCompletionGate` auto re-prompt (`[AUTO_CONTINUE]`) when a turn
 *     does not end in `"work is complete"`, engineer artifacts (`Next Steps` / deliverable fence), or
 *     `bf_ops`, with `scenarios/auto_continues.jsonl` scenario capture and `agent.stats` counters.
 */
import { describe, it, expect } from 'vitest';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

import {
  CompletionSpeculator,
  detectTerminalSignals,
  harvestCompletionSpeculatorDataset,
  trainCompletionSpeculator,
  evaluateTurnCompletionGate,
} from '../src/forge/index.js';
import { createBaffleSession } from '../src/session/bootstrap.js';
import { isolatedHome } from './helpers/tmp.js';

const TICK = '`'.repeat(3);

describe('Model Solution A: 6-Slot Discrete-Diffusion CompletionSpeculator & Multi-Harness Harvester', () => {
  it('denoises 6 coupled slots across 3 parallel steps and separates incomplete stops from verified closures', () => {
    const spec = new CompletionSpeculator();

    // 1. Unverified file mutation without terminal closure -> CONTINUE
    const dirtyStop = spec.speculate({
      userGoal: 'Fix the boundary bug in src/limiter.js and run tests.',
      assistantText: 'Updated `src/limiter.js` to adjust the counter increment.',
      stepTurns: 2,
      mutatedFileCount: 1,
      dirtySinceVerify: true,
      verifiedByShell: false,
      unresolvedError: false,
    });
    expect(dirtyStop.trajectory).toHaveLength(3);
    expect(dirtyStop.verdict).toBe('CONTINUE');
    expect(dirtyStop.pContinue).toBeGreaterThan(0.65);
    expect(dirtyStop.slots.mutations_verified).toBeLessThan(0.35);

    // 2. Deferred handoff ("Would you like me to run the tests?") -> CONTINUE
    const deferredStop = spec.speculate({
      userGoal: 'Audit src/auth.js and patch any leak.',
      assistantText: 'Found the leak on line 18 of `src/auth.js`. Would you like me to patch it and run the test suite?',
      stepTurns: 1,
      mutatedFileCount: 0,
      dirtySinceVerify: false,
    });
    expect(deferredStop.verdict).toBe('CONTINUE');
    expect(deferredStop.slots.no_deferred_handoff).toBeLessThan(0.3);

    // 3. Verified completion with explicit "Work is complete" + Next Steps engineer artifact -> DONE
    const cleanDone = spec.speculate({
      userGoal: 'Fix the boundary bug in src/limiter.js and run tests.',
      assistantText:
        'Patched `src/limiter.js` and verified all 18 tests pass. Work is complete.\n\n' +
        `### Next Steps\n${TICK}powershell\nnpx vitest run test/limiter.test.js\n${TICK}`,
      stepTurns: 3,
      mutatedFileCount: 1,
      dirtySinceVerify: false,
      verifiedByShell: true,
      unresolvedError: false,
    });
    expect(cleanDone.verdict).toBe('DONE');
    expect(cleanDone.pComplete).toBeGreaterThan(0.85);
    expect(cleanDone.slots.has_terminal_closure).toBeGreaterThan(0.85);

    // 4. Legitimate destructive git-commit confirmation question -> DONE (never auto-loops past safety ask!)
    const confirmAsk = detectTerminalSignals('Ready to stage all edits — confirm before I delete legacy/ and git commit?');
    expect(confirmAsk.hasDestructiveConfirmationAsk).toBe(true);
    expect(confirmAsk.hasDeferredHandoff).toBe(false);
  });

  it('harvests premature-stop pushbacks & unverified-edit counterfactuals from davai + baffle transcripts and trains weights', () => {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'bf-spec-harvest-'));
    try {
      const davaiSess = path.join(tmp, '.davai', 'sessions', '2026-12-20-s1');
      const baffleSess = path.join(tmp, '.baffle', 'sessions', '2026-12-21-s2');
      const outDir = path.join(tmp, '.baffle', 'forge_data');
      fs.mkdirSync(davaiSess, { recursive: true });
      fs.mkdirSync(baffleSess, { recursive: true });

      // Davai session with operator pushback ("continue and run the tests") -> recovery `da_ops` -> verified done
      const davaiEvents = [
        { type: 'user', text: 'Fix off-by-one in src/calc.js and verify with tests.' },
        {
          type: 'assistant',
          text: `${TICK}da_ops\n{"ops":[{"op":"replace","path":"src/calc.js","old":"a < b","new":"a <= b"}]}\n${TICK}`,
        },
        { type: 'ops-result', text: `${TICK}da_results\n[0] replace: src/calc.js replaced (1x)\n${TICK}` },
        { type: 'assistant', text: 'Updated `src/calc.js` to use `<=`.' },
        { type: 'user', text: 'continue and run the tests' },
        {
          type: 'assistant',
          thinking: 'Need to run vitest now.',
          text: `${TICK}da_ops\n{"ops":[{"op":"shell","cmd":"npx vitest run"}]}\n${TICK}`,
        },
        { type: 'ops-result', text: `${TICK}da_results\n[0] shell: $ npx vitest run (exit 0, 420ms)\n12 passed\n${TICK}` },
        { type: 'assistant', text: 'All 12 tests pass. Work is complete.' },
      ];
      fs.writeFileSync(
        path.join(davaiSess, 'transcript.jsonl'),
        davaiEvents.map((e) => JSON.stringify(e)).join('\n') + '\n',
        'utf8',
      );

      // Baffle session with recorded live auto_continues.jsonl
      fs.mkdirSync(path.join(baffleSess, 'scenarios'), { recursive: true });
      fs.writeFileSync(
        path.join(baffleSess, 'transcript.jsonl'),
        [
          JSON.stringify({ type: 'user', text: 'Explain how SWA works?' }),
          JSON.stringify({ type: 'assistant', text: 'Sliding Window Attention bounds KV cache per layer.' }),
        ].join('\n') + '\n',
        'utf8',
      );
      fs.writeFileSync(
        path.join(baffleSess, 'scenarios', 'auto_continues.jsonl'),
        JSON.stringify({
          reason: 'unverified_mutation',
          userGoal: 'Patch parser.js and run vitest',
          rejectedStopText: 'Patched parser.js.',
          recoveredOpsText: `${TICK}bf_ops\n{"ops":[{"op":"shell","cmd":"npx vitest run"}]}\n${TICK}`,
          promptMessages: [{ role: 'user', content: 'Patch parser.js and run vitest' }],
          stepTurns: 1,
          mutatedFileCount: 1,
          dirtySinceVerify: true,
        }) + '\n',
        'utf8',
      );

      const rep = harvestCompletionSpeculatorDataset({
        homeRoot: tmp,
        baffleHome: path.join(tmp, '.baffle'),
        baffleRepoRoot: path.join(tmp, 'empty_repo'),
        outDir,
      });

      expect(rep.scannedSessions).toBe(2);
      expect(rep.operatorPushbacksFound).toBe(1);
      expect(rep.bySource.auto_continues).toBe(1);
      expect(rep.dpoContinuationPairs).toBeGreaterThanOrEqual(2);
      expect(fs.existsSync(rep.writtenFiles.weightsPath)).toBe(true);
      expect(fs.existsSync(rep.writtenFiles.datasetPath)).toBe(true);
      expect(fs.existsSync(rep.writtenFiles.dpoPath)).toBe(true);

      const loaded = CompletionSpeculator.loadFromDisk(rep.writtenFiles.weightsPath);
      const pred = loaded.speculate({
        userGoal: 'Patch parser.js and run vitest',
        assistantText: 'Patched parser.js.',
        stepTurns: 1,
        mutatedFileCount: 1,
        dirtySinceVerify: true,
      });
      expect(pred.verdict).toBe('CONTINUE');
    } finally {
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  });
});

describe('Harness Solution B: Auto Re-Prompt Gate, Scenario Capture & Counter Stats', () => {
  it('auto re-prompts on unverified file edit lacking terminal closure, records scenarios/auto_continues.jsonl, and increments stats', async () => {
    const iso = isolatedHome();
    try {
      fs.writeFileSync(path.join(iso.work, 'math.js'), 'export const add = (a, b) => a - b;\n', 'utf8');

      let turnCalls = 0;
      const prematureStoppingModel = {
        name: 'modal-e2ee(1xb200)',
        model: 'meta-models/Muse-Glimmer-1.5-30B',
        async *send() {
          turnCalls++;
          if (turnCalls === 1) {
            // Turn 1: mutates `math.js` via `replace`
            yield {
              t: 'text',
              delta: `${TICK}bf_ops\n{"ops":[{"op":"replace","path":"math.js","old":"a - b","new":"a + b"}]}\n${TICK}`,
            };
          } else if (turnCalls === 2) {
            // Turn 2: PREMATURE STOP! No bf_ops, no "work is complete", no Next Steps artifact, dirtySinceVerify=true!
            yield {
              t: 'text',
              delta: 'Updated `math.js` to use `+` instead of `-`.',
            };
          } else if (turnCalls === 3) {
            // Turn 3 (after automatic `[AUTO_CONTINUE]`): runs verification shell check!
            yield {
              t: 'text',
              delta: `${TICK}bf_ops\n{"ops":[{"op":"shell","cmd":"node -e \\"import('./math.js').then(m => { if (m.add(2,3)!==5) process.exit(1); })\\""}]}\n${TICK}`,
            };
          } else {
            // Turn 4: finishes with explicit "Work is complete." + Next Steps engineer artifact!
            yield {
              t: 'text',
              delta:
                'Fixed `add` in `math.js` and verified `add(2, 3) === 5`. Work is complete.\n\n' +
                `### Next Steps\n${TICK}powershell\nnode -e "import('./math.js').then(m => console.log(m.add(2, 3)))"\n${TICK}`,
            };
          }
          yield { t: 'stop', reason: 'end_turn' };
        },
      };

      const session = await createBaffleSession({
        cwd: iso.work,
        fastForTests: true,
        overrides: { BAFFLE_YOLO: 'true' },
        providerOverride: prematureStoppingModel,
      });

      const nudges = [];
      session.agent.on('nudge', (ev) => nudges.push(ev));

      await session.agent.run('Fix the bug in math.js and verify it works.');

      // Caught Turn 2 premature stop, re-prompted automatically, ran Turn 3 verification shell, closed on Turn 4!
      expect(turnCalls).toBe(4);
      expect(nudges).toHaveLength(1);
      expect(nudges[0].reason).toBe('unverified_mutation');
      expect(session.agent.stats.autoContinues).toBe(1);
      expect(session.agent.stats.prematureStopsCaught).toBe(1);
      expect(session.agent.stats.speculatorChecks).toBe(2);
      expect(session.agent.stats.autoContinueReasons.unverified_mutation).toBe(1);

      // Transient `[AUTO_CONTINUE]` prompt was pruned from clean conversation history once Turn 3 succeeded
      expect(
        session.agent.messages.some((m) => String(m.content?.[0]?.text || '').startsWith('[AUTO_CONTINUE]')),
      ).toBe(false);

      // Paired `(rejectedStopText -> recoveredOpsText)` scenario was captured to `scenarios/auto_continues.jsonl`!
      const sessDir = session.scenarioRecorder.sessionDir;
      const autoContPath = path.join(sessDir, 'scenarios', 'auto_continues.jsonl');
      expect(fs.existsSync(autoContPath)).toBe(true);
      const captured = JSON.parse(fs.readFileSync(autoContPath, 'utf8').trim().split('\n')[0]);
      expect(captured.reason).toBe('unverified_mutation');
      expect(captured.dirtySinceVerify).toBe(true);
      expect(captured.rejectedStopText).toContain('Updated `math.js`');
      expect(captured.recoveredOpsText).toContain('"op":"shell"');

      // Episode summary also records `autoContinuesCount: 1`
      const epPath = path.join(sessDir, 'scenarios', 'episodes.jsonl');
      const ep = JSON.parse(fs.readFileSync(epPath, 'utf8').trim().split('\n')[0]);
      expect(ep.stats.autoContinuesCount).toBe(1);

      await session.teardown('test');
    } finally {
      iso.dispose();
    }
  });

  it('does NOT auto re-prompt when a dirty turn explicitly closes with "Work is complete" + Next Steps artifact (unless user mandated tests)', () => {
    const gate = evaluateTurnCompletionGate({
      userGoal: 'Update default timeout in config.js to 5000.',
      assistantText:
        'Updated `DEFAULT_TIMEOUT_MS` in `config.js` to `5000`. Work is complete.\n\n' +
        `### Next Steps\n${TICK}powershell\nnode ./bin/baffle.js doctor\n${TICK}`,
      stepTurns: 2,
      mutatedFileCount: 1,
      dirtySinceVerify: true,
      verifiedByShell: false,
      unresolvedError: false,
    });
    expect(gate.shouldContinue).toBe(false);
    expect(gate.signals.hasExplicitWorkComplete).toBe(true);
    expect(gate.signals.hasNextStepsArtifact).toBe(true);
    void trainCompletionSpeculator;
  });
});