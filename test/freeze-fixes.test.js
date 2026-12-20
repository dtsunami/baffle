/**
 * Regression Tests for Baffle Stream-Freeze, Instant Abort, Dynamic `maxTokens`,
 * Gemini Thought Sanitizer, and Viewport-Bounded Live Streaming (`test/freeze-fixes.test.js`).
 */
import { describe, it, expect } from 'vitest';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {
  iterateWithIdleTimeout,
  raceWithAbort,
  isTransientStreamError,
} from '../src/providers/watchdog.js';
import {
  createProviderAdapter,
  GeminiThoughtSanitizer,
  splitLeakedGeminiText,
} from '../src/providers/index.js';
import { loadBaffleConfig, createBaffleSession } from '../src/session/bootstrap.js';
import { formatLiveWindow } from '../src/ui/App.js';

describe('1. Stream Idle Watchdog & Instant Cancellation Race (`src/providers/watchdog.js`)', () => {
  it('aborts a hung async iterator immediately when AbortSignal fires (even if SDK next() never settles)', async () => {
    const ac = new AbortController();
    const hungIterable = {
      [Symbol.asyncIterator]() {
        return {
          next() {
            // Simulates a half-open socket where `iter.next()` never settles even after abort
            return new Promise(() => {});
          },
        };
      },
    };

    const t0 = Date.now();
    setTimeout(() => ac.abort(), 30);

    await expect(async () => {
      for await (const _chunk of iterateWithIdleTimeout(hungIterable, {
        signal: ac.signal,
        firstChunkMs: 60_000,
        idleMs: 60_000,
      })) {
        /* unreachable */
      }
    }).rejects.toMatchObject({ name: 'AbortError' });

    expect(Date.now() - t0).toBeLessThan(500);
  });

  it('rejects a stalled mid-response stream with a retryable 408 StreamTimeoutError', async () => {
    let emitted = 0;
    const stallingIterable = {
      [Symbol.asyncIterator]() {
        return {
          next() {
            if (emitted === 0) {
              emitted++;
              return Promise.resolve({ value: 'chunk-1', done: false });
            }
            return new Promise(() => {});
          },
        };
      },
    };

    const seen = [];
    let caught = null;
    try {
      for await (const c of iterateWithIdleTimeout(stallingIterable, {
        firstChunkMs: 200,
        idleMs: 40,
      })) {
        seen.push(c);
      }
    } catch (err) {
      caught = err;
    }

    expect(seen).toEqual(['chunk-1']);
    expect(caught).toBeTruthy();
    expect(caught.status).toBe(408);
    expect(isTransientStreamError(caught)).toBe(true);
    expect(caught.message).toMatch(/stream stalled with no data/);
  });

  it('raceWithAbort unblocks stalled initial TTFT request immediately on abort or timeout', async () => {
    const ac = new AbortController();
    const never = new Promise(() => {});
    setTimeout(() => ac.abort(), 20);
    await expect(raceWithAbort(never, ac.signal, 5000)).rejects.toMatchObject({ name: 'AbortError' });

    await expect(raceWithAbort(never, undefined, 35)).rejects.toMatchObject({ status: 408 });
  });
});

describe('2. Provider Adapter Dynamic `maxTokens`, `includeThoughts`, and Leaked Thought Splitting', () => {
  it('forwards per-turn maxTokens, requests includeThoughts, propagates MAX_TOKENS, and recovers stalled streams', async () => {
    const calls = [];
    const mockGeminiClient = {
      models: {
        async generateContentStream(req) {
          calls.push(req);
          return (async function* () {
            yield {
              candidates: [
                {
                  content: {
                    parts: [{ thought: true, text: 'Inspecting files first.\n' }],
                  },
                },
              ],
            };
            yield {
              candidates: [
                {
                  finishReason: 'MAX_TOKENS',
                  content: {
                    parts: [{ text: '```bf_ops\n{"ops":[{"op":"list","path":"."}]}\n```' }],
                  },
                },
              ],
              usageMetadata: {
                promptTokenCount: 12000,
                cachedContentTokenCount: 8000,
                candidatesTokenCount: 40,
                thoughtsTokenCount: 120,
              },
            };
          })();
        },
      },
    };

    const liveCfg = { maxTokens: 32768, thinkBudget: 4096 };
    const adapter = createProviderAdapter({
      provider: 'gemini',
      model: 'gemini-2.5-pro',
      apiKey: 'test-key',
      liveCfg,
      clientOverride: mockGeminiClient,
    });

    const events = [];
    for await (const ev of adapter.send({
      system: 'sys',
      messages: [{ role: 'user', content: [{ type: 'text', text: 'hi' }] }],
      maxTokens: 49152,
    })) {
      events.push(ev);
    }

    expect(calls).toHaveLength(1);
    expect(calls[0].config.maxOutputTokens).toBe(49152);
    expect(calls[0].config.thinkingConfig).toEqual({
      includeThoughts: true,
      thinkingBudget: 4096,
    });

    expect(events.filter((e) => e.t === 'thinking').map((e) => e.delta).join('')).toContain(
      'Inspecting files first.',
    );
    expect(events.filter((e) => e.t === 'text').map((e) => e.delta).join('')).toContain('bf_ops');
    const usage = events.find((e) => e.t === 'usage');
    expect(usage).toMatchObject({ in: 4000, out: 160, contextIn: 12000 });
    const stop = events.find((e) => e.t === 'stop');
    expect(stop).toEqual({ t: 'stop', reason: 'max_tokens' });
  });

  it('splits unflagged Gemini <ctrl94> / sthought leaks cleanly from bf_ops fences', () => {
    const san = new GeminiThoughtSanitizer();
    const out = [
      ...san.feed('sthought\nLet me check src/ui/App.js before writing.\n'),
      ...san.feed('```bf_ops\n{"ops":[{"op":"read","path":"src/ui/App.js"}]}\n```'),
      ...san.flush(),
    ];
    const think = out.filter((e) => e.t === 'thinking').map((e) => e.delta).join('');
    const text = out.filter((e) => e.t === 'text').map((e) => e.delta).join('');
    expect(think).toContain('Let me check src/ui/App.js');
    expect(text).toBe('```bf_ops\n{"ops":[{"op":"read","path":"src/ui/App.js"}]}\n```');

    const ctrlSplit = splitLeakedGeminiText('<ctrl94>Internal plan<ctrl95>\nFinal answer.');
    expect(ctrlSplit).toEqual({
      leaked: true,
      thinking: 'Internal plan',
      text: 'Final answer.',
    });
  });

  it('defaults loadBaffleConfig maxTokens to 32768 and honors BAFFLE_MAX_TOKENS / DAVAI_MAX_TOKENS', () => {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'bf-cfg-freeze-'));
    const savedHome = process.env.BAFFLE_HOME;
    process.env.BAFFLE_HOME = tmp;
    try {
      const defCfg = loadBaffleConfig({
        cwd: tmp,
        overrides: { BAFFLE_MAX_TOKENS: '', DAVAI_MAX_TOKENS: '' },
      });
      expect(defCfg.maxTokens).toBe(32768);

      const kCfg = loadBaffleConfig({
        cwd: tmp,
        overrides: { BAFFLE_MAX_TOKENS: '64k' },
      });
      expect(kCfg.maxTokens).toBe(65536);
    } finally {
      if (savedHome === undefined) delete process.env.BAFFLE_HOME;
      else process.env.BAFFLE_HOME = savedHome;
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  });

  it('honors BAFFLE_MAX_MODEL_LEN from .env/env/overrides for cloud & Modal routes and defaults Gemini to 1M instead of 153k', async () => {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'bf-ctx-len-'));
    const savedHome = process.env.BAFFLE_HOME;
    const savedMaxLen = process.env.BAFFLE_MAX_MODEL_LEN;
    process.env.BAFFLE_HOME = path.join(tmp, 'home');
    delete process.env.BAFFLE_MAX_MODEL_LEN;
    try {
      const { analyzeSessionContext } = await import('../src/session/perf_context.js');
      const { formatTokens } = await import('../src/ui/theme.js');
      const { resolveMaxContextChars } = await import('../src/baffle/model_specs.js');

      // 1) `.env` with `BAFFLE_MAX_MODEL_LEN=1000000` on Gemini (or any cloud route)
      fs.mkdirSync(process.env.BAFFLE_HOME, { recursive: true });
      fs.writeFileSync(
        path.join(process.env.BAFFLE_HOME, '.env'),
        'BAFFLE_PROVIDER=gemini\nBAFFLE_MODEL=gemini-2.5-pro\nGEMINI_API_KEY=dummy\nBAFFLE_MAX_MODEL_LEN=1000000\n',
      );
      const envSession = await createBaffleSession({ cwd: tmp, fastForTests: true });
      expect(envSession.cfg.maxModelLen).toBe(1_000_000);
      expect(envSession.modalManager.configuredMaxModelLen).toBe(1_000_000);
      const envCtx = analyzeSessionContext(envSession);
      expect(envCtx.windowTokens).toBe(1_000_000);
      expect(formatTokens(envCtx.windowTokens)).toBe('1M');
      expect(resolveMaxContextChars(envSession)).toBeGreaterThan(2_500_000);
      await envSession.teardown('test');

      // 2) Even without `BAFFLE_MAX_MODEL_LEN`, Gemini defaults to 1M tokens (not 550_000 / 3.6 ≈ 153k)
      fs.writeFileSync(
        path.join(process.env.BAFFLE_HOME, '.env'),
        'BAFFLE_PROVIDER=gemini\nBAFFLE_MODEL=gemini-2.5-pro\nGEMINI_API_KEY=dummy\n',
      );
      const gemDefaultSession = await createBaffleSession({ cwd: tmp, fastForTests: true });
      expect(analyzeSessionContext(gemDefaultSession).windowTokens).toBe(1_000_000);
      await gemDefaultSession.teardown('test');

      // 3) Custom `BAFFLE_MAX_MODEL_LEN` with `k`/`m` suffix overrides non-Modal provider window too
      const customSession = await createBaffleSession({
        cwd: tmp,
        fastForTests: true,
        overrides: { BAFFLE_PROVIDER: 'anthropic', ANTHROPIC_API_KEY: 'dummy', BAFFLE_MAX_MODEL_LEN: '500000' },
      });
      expect(analyzeSessionContext(customSession).windowTokens).toBe(500_000);
      expect(formatTokens(500_000)).toBe('500k');
      await customSession.teardown('test');
    } finally {
      if (savedHome === undefined) delete process.env.BAFFLE_HOME;
      else process.env.BAFFLE_HOME = savedHome;
      if (savedMaxLen === undefined) delete process.env.BAFFLE_MAX_MODEL_LEN;
      else process.env.BAFFLE_MAX_MODEL_LEN = savedMaxLen;
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  });
});

describe('3. Loop Pre-Token Stall Retry, Approval Abort Unblock, and Viewport Live Window', () => {
  it('retries once automatically when a stream stalls before emitting any tokens', async () => {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'bf-loop-stall-'));
    const savedHome = process.env.BAFFLE_HOME;
    process.env.BAFFLE_HOME = path.join(tmp, 'home');
    let calls = 0;

    const flakyAdapter = {
      name: 'gemini',
      model: 'gemini-4-carbon',
      async *send() {
        calls++;
        if (calls === 1) {
          const err = new Error('stream timeout: no response bytes received after 1s');
          err.status = 408;
          err.retryable = true;
          throw err;
        }
        yield { t: 'text', delta: 'Recovered cleanly after transient stall.' };
        yield { t: 'stop', reason: 'end_turn' };
      },
    };

    try {
      const session = await createBaffleSession({
        cwd: tmp,
        fastForTests: true,
        providerOverride: flakyAdapter,
      });
      const nudges = [];
      session.agent.on('nudge', (n) => nudges.push(n));
      await session.agent.run('hello');
      expect(calls).toBe(2);
      expect(nudges).toHaveLength(1);
      expect(nudges[0].reason).toMatch(/transient stream stall/);
      await session.teardown('test');
    } finally {
      if (savedHome === undefined) delete process.env.BAFFLE_HOME;
      else process.env.BAFFLE_HOME = savedHome;
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  });

  it('unblocks a pending irreversible approval gate immediately when agent.cancel() is called', async () => {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'bf-appr-abort-'));
    const savedHome = process.env.BAFFLE_HOME;
    process.env.BAFFLE_HOME = path.join(tmp, 'home');

    const shellAdapter = {
      name: 'openai',
      model: 'gpt-4.1',
      async *send() {
        yield {
          t: 'text',
          delta: '```bf_ops\n{"ops":[{"op":"shell","cmd":"echo hi"}]}\n```',
        };
        yield { t: 'stop', reason: 'end_turn' };
      },
    };

    try {
      const session = await createBaffleSession({
        cwd: tmp,
        fastForTests: true,
        providerOverride: shellAdapter,
        overrides: { BAFFLE_YOLO: 'false' },
      });
      session.agent.on('approval-request', () => {
        // Operator presses Esc / Ctrl+C while approval prompt is open instead of y/n
        setTimeout(() => session.agent.cancel(), 15);
      });

      const t0 = Date.now();
      await session.agent.run('run shell');
      expect(Date.now() - t0).toBeLessThan(1000);
      await session.teardown('test');
    } finally {
      if (savedHome === undefined) delete process.env.BAFFLE_HOME;
      else process.env.BAFFLE_HOME = savedHome;
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  });

  it('caps 50KB multi-file live streaming payloads to viewport height so Ink never freezes', () => {
    const bigLines = Array.from({ length: 1200 }, (_, i) => `const line_${i} = "payload_${i}";\r`);
    const raw = bigLines.join('\n');
    const win = formatLiveWindow(raw, { width: 100, rows: 30 });
    const renderedLines = win.text.split('\n');
    expect(renderedLines.length).toBeLessThanOrEqual(20);
    expect(win.hiddenLines).toBeGreaterThan(1150);
    expect(win.text).not.toContain('\r');
    expect(win.text).toContain('line_1199');
  });
});

describe('4. Session 531c536d Hang & Scrollback Fixes (1M Calibration, Emergency Overflow Compact, Payload Fence Stripping, O(1) Meter & FlightRecorder)', () => {
  it('calibrates charsPerToken from live provider usage so 2.8 chars/tok code sessions compact at ~80% of 1M instead of hitting 1,000,000 uncompacted', async () => {
    const { resolveMaxContextChars } = await import('../src/baffle/model_specs.js');
    const { summarizeSessionContextMeter, analyzeSessionContext } = await import(
      '../src/session/perf_context.js'
    );
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'bf-cal-1m-'));
    const savedHome = process.env.BAFFLE_HOME;
    process.env.BAFFLE_HOME = path.join(tmp, 'home');

    try {
      const session = await createBaffleSession({
        cwd: tmp,
        fastForTests: true,
        overrides: {
          BAFFLE_PROVIDER: 'gemini',
          BAFFLE_MODEL: 'gemini-4-carbon',
          GEMINI_API_KEY: 'dummy',
          BAFFLE_MAX_MODEL_LEN: '1000000',
        },
      });

      // Populate ~2.45 MB of dense code/bf_results messages (~875k tokens at 2.8 chars/tok, which previously
      // sat BELOW the uncalibrated 2.99M-char threshold and never compacted!)
      session.agent.messages.push({
        role: 'user',
        content: [{ type: 'text', text: 'Audit full monorepo' }],
      });
      for (let i = 0; i < 30; i++) {
        session.agent.messages.push({
          role: 'assistant',
          content: [{ type: 'text', text: `\`\`\`bf_ops\n{"ops":[{"op":"read","path":"f_${i}.js"}]}\n\`\`\`` }],
        });
        session.agent.messages.push({
          role: 'user',
          content: [
            {
              type: 'text',
              text: `Results of your bf_ops batch:\n\n\`\`\`bf_results\n[0] read: f_${i}.js lines 1-900 of 900\n${'const x = { a: 1, b: [2, 3] };\n'.repeat(2600)}\n\`\`\``,
            },
          ],
        });
      }

      const totalPromptChars = session.agent.totalPromptChars();
      // Simulate Gemini reporting 880,000 prompt tokens (~2.8 chars/tok)
      session.agent.notePromptTokenUsage(880_000);
      expect(session.agent.tokenCalibration.charsPerToken).toBeLessThan(3.0);

      const calibratedBudget = resolveMaxContextChars({
        cfg: session.cfg,
        router: session.router,
        modalManager: session.modalManager,
        charsPerToken: session.agent.tokenCalibration.charsPerToken,
      });
      // Calibrated 80% ceiling (~800k * ~2.8 ≈ 2.22M) is strictly below current 2.45M prompt chars!
      expect(calibratedBudget).toBeLessThan(totalPromptChars);

      // O(1) StatusBar meter & O(1)-preview analyzeSessionContext reflect the calibrated ~880k token count rapidly
      const t0 = performance.now();
      const meter = summarizeSessionContextMeter(session);
      const meterMs = performance.now() - t0;
      expect(meter.totalTokens).toBeGreaterThanOrEqual(870_000);
      expect(meterMs).toBeLessThan(25);

      const fullRep = analyzeSessionContext(session);
      expect(fullRep.totalTokens).toBeGreaterThanOrEqual(870_000);
      expect(fullRep.buckets.bf_results.count).toBe(30);

      await session.teardown('test');
    } finally {
      if (savedHome === undefined) delete process.env.BAFFLE_HOME;
      else process.env.BAFFLE_HOME = savedHome;
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  });

  it('does not double-upload 1M-token prompts on Gemini context-limit 400s and recovers via emergency in-place compaction', async () => {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'bf-em-compact-'));
    const savedHome = process.env.BAFFLE_HOME;
    process.env.BAFFLE_HOME = path.join(tmp, 'home');

    // 1) Verify Gemini provider adapter immediately surfaces context-limit 400s without retrying baseConfig
    let sdkCalls = 0;
    const overflowGeminiClient = {
      models: {
        async generateContentStream() {
          sdkCalls++;
          const err = new Error('The input token count (1000412) exceeds the maximum number of tokens allowed (1000000).');
          err.status = 400;
          throw err;
        },
      },
    };
    const gemAdapter = createProviderAdapter({
      provider: 'gemini',
      model: 'gemini-4-carbon',
      apiKey: 'test-key',
      clientOverride: overflowGeminiClient,
    });
    await expect(async () => {
      for await (const _ev of gemAdapter.send({
        system: 'sys',
        messages: [{ role: 'user', content: [{ type: 'text', text: 'hi' }] }],
      })) {
        /* throw expected */
      }
    }).rejects.toThrow(/exceeds the maximum number of tokens/);
    expect(sdkCalls).toBe(1);

    // 2) Verify BaffleAgent catches context-overflow 400, runs emergency auto-compact, and completes the turn!
    let turnCalls = 0;
    const recoveringAdapter = {
      name: 'gemini',
      model: 'gemini-4-carbon',
      async *send({ messages }) {
        turnCalls++;
        const totalChars = messages.reduce((s, m) => s + (m.content?.[0]?.text?.length || 0), 0);
        if (totalChars > 100_000) {
          const err = new Error('The input token count (1000412) exceeds the maximum number of tokens allowed (1000000).');
          err.status = 400;
          throw err;
        }
        yield { t: 'text', delta: 'Recovered cleanly after emergency compaction.' };
        yield { t: 'stop', reason: 'end_turn' };
      },
    };

    try {
      const session = await createBaffleSession({
        cwd: tmp,
        fastForTests: true,
        providerOverride: recoveringAdapter,
      });
      session.agent.messages.push(
        { role: 'user', content: [{ type: 'text', text: 'Initial goal' }] },
        { role: 'assistant', content: [{ type: 'text', text: '```bf_ops\n{"ops":[{"op":"read","path":"a.js"}]}\n```' }] },
        {
          role: 'user',
          content: [{ type: 'text', text: `\`\`\`bf_results\n[0] read: a.js\n${'a'.repeat(85_000)}\n\`\`\`` }],
        },
        { role: 'assistant', content: [{ type: 'text', text: '```bf_ops\n{"ops":[{"op":"read","path":"b.js"}]}\n```' }] },
        {
          role: 'user',
          content: [{ type: 'text', text: `\`\`\`bf_results\n[0] read: b.js\n${'b'.repeat(85_000)}\n\`\`\`` }],
        },
        { role: 'assistant', content: [{ type: 'text', text: 'Done step 2.' }] },
      );

      const compactions = [];
      session.agent.on('compact', (c) => compactions.push(c));
      await session.agent.run('Summarize findings');
      expect(turnCalls).toBe(2);
      expect(compactions.length).toBeGreaterThanOrEqual(1);
      await session.teardown('test');
    } finally {
      if (savedHome === undefined) delete process.env.BAFFLE_HOME;
      else process.env.BAFFLE_HOME = savedHome;
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  });

  it('strips bf_ops blocks containing inner ``` code fences inside --baffle:ID-- payloads without leaking payload code into scrollback', async () => {
    const { stripBfOpsForDisplay } = await import('../src/harness/parser.js');
    const turnWithNestedFences = [
      'Brief intro before patching test.',
      '```bf_ops',
      '{"ops": [{"op": "write", "path": "test/sample.test.js", "overwrite": true, "text": "@1"}]}',
      '--baffle:1--',
      "const sample = '```bf_ops\\n{\"ops\":[{\"op\":\"list\",\"path\":\".\"}]}\\n```';",
      'const md = [',
      "  '```js',",
      "  'console.log(42);',",
      "  '```',",
      '].join("\\n");',
      '--baffle:end--',
      '```',
      '',
      'And here is a real prose artifact to keep:',
      '```js',
      'export const ok = true;',
      '```',
    ].join('\n');

    const display = stripBfOpsForDisplay(turnWithNestedFences);
    expect(display).toContain('Brief intro before patching test.');
    expect(display).toContain('And here is a real prose artifact to keep:');
    expect(display).toContain('```js\nexport const ok = true;\n```');
    expect(display).not.toContain('sample.test.js');
    expect(display).not.toContain('console.log(42)');
    expect(display).not.toContain('--baffle:1--');
  });

  it('records sentinel-scrubbed flight breadcrumbs, stall heartbeats, and /breadcrumbs inspection', async () => {
    const { FlightRecorder, readBreadcrumbs } = await import('../src/session/flight.js');
    const { SentinelSanitizer } = await import('../src/baffle/sanitizer.js');
    const { handleSlashCommand } = await import('../src/ui/commands.js');
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'bf-flight-'));
    const savedHome = process.env.BAFFLE_HOME;
    process.env.BAFFLE_HOME = path.join(tmp, 'home');

    try {
      let clock = 100_000;
      const sanitizer = new SentinelSanitizer({ level: 'pii' });
      const rawEmail = ['ops.lead', 'example.org'].join('@');
      const flight = new FlightRecorder({
        dir: tmp,
        sanitizer,
        checkMs: 2000,
        lagThresholdMs: 1500,
        stallMs: 15_000,
        now: () => clock,
      });

      flight.mark('llm:await-first-byte', {
        turn: 170,
        apiKey: 'AIzaSySecretKeyValue1234567890',
        note: `Contact ${rawEmail}`,
      });
      clock += 18_000;
      flight.tick(); // 16s event-loop jump + 18s idle in non-human-wait phase -> both lag & stall-heartbeat!
      flight.mark('approval-wait', { turn: 170, op: 'shell' });
      clock += 20_000;
      flight.tick(); // human-wait phase -> no stall-heartbeat
      flight.close('test-done');

      const rawDisk = fs.readFileSync(path.join(tmp, 'breadcrumbs.jsonl'), 'utf8');
      expect(rawDisk).not.toContain('AIzaSySecretKeyValue1234567890');
      expect(rawDisk).not.toContain(rawEmail);

      const rows = readBreadcrumbs(tmp);
      expect(rows.some((r) => r.kind === 'phase' && r.phase === 'llm:await-first-byte' && r.apiKey === '<redacted>')).toBe(true);
      expect(rows.filter((r) => r.kind === 'stall-heartbeat')).toHaveLength(1);
      expect(rows.some((r) => r.kind === 'event-loop-lag')).toBe(true);
      expect(rows.at(-1)).toMatchObject({ kind: 'close', reason: 'test-done' });

      const sess = await createBaffleSession({ cwd: tmp, fastForTests: true });
      sess.flight.mark('llm:await-first-byte', { turn: 1 });
      const printed = [];
      await handleSlashCommand('/breadcrumbs 10', {
        session: sess,
        push: (m) => printed.push(m.text),
        exit: () => {},
      });
      expect(printed.join('\n')).toContain('Flight Recorder Breadcrumbs');
      expect(printed.join('\n')).toContain('llm:await-first-byte');
      await sess.teardown('test');
    } finally {
      if (savedHome === undefined) delete process.env.BAFFLE_HOME;
      else process.env.BAFFLE_HOME = savedHome;
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  });
});