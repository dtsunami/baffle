/**
 * Model benchmark sweep — target resolution, decode-stat math, and report rendering.
 *
 * `measureDecode` is exercised against a FAKE adapter so the arithmetic (ttft exclusion,
 * estimated-vs-measured tokens, ms/token) is verified without spending GPU time.
 */
import { describe, it, expect } from 'vitest';
import {
  measureDecode,
  resolveBenchTargets,
  formatBenchReport,
  parseBenchArgs,
  BENCH_PROMPTS,
} from '../src/forge/modelbench.js';

/** Adapter that emits `n` text deltas, pausing `gapMs` between them after an initial `ttftMs` wait. */
function fakeAdapter({ nDeltas = 10, ttftMs = 50, gapMs = 10, usageOut = null, thinking = 0 } = {}) {
  return {
    name: 'fake',
    model: 'fake/model',
    async *send() {
      await new Promise((r) => setTimeout(r, ttftMs));
      for (let i = 0; i < thinking; i++) {
        yield { t: 'thinking', delta: 'xxxx' };
        await new Promise((r) => setTimeout(r, gapMs));
      }
      for (let i = 0; i < nDeltas; i++) {
        yield { t: 'text', delta: 'hello ' };
        await new Promise((r) => setTimeout(r, gapMs));
      }
      if (usageOut !== null) yield { t: 'usage', out: usageOut };
      yield { t: 'stop' };
    },
  };
}

describe('measureDecode', () => {
  it('reports ok and excludes ttft from the decode rate', async () => {
    const r = await measureDecode(fakeAdapter({ nDeltas: 10, ttftMs: 120, gapMs: 5, usageOut: 10 }), BENCH_PROMPTS.short);
    expect(r.ok).toBe(true);
    expect(r.outTokens).toBe(10);
    expect(r.tokensEstimated).toBe(false);
    expect(r.ttftMs).toBeGreaterThanOrEqual(100);
    // decodeMs must be the post-ttft window, strictly less than total
    expect(r.decodeMs).toBeLessThan(r.totalMs);
    expect(r.decodeTokPerSec).toBeGreaterThan(0);
    // end-to-end includes ttft so it must be slower than steady-state decode
    expect(r.endToEndTokPerSec).toBeLessThan(r.decodeTokPerSec);
  });

  it('flags estimated token counts when the worker sends no usage event', async () => {
    const r = await measureDecode(fakeAdapter({ nDeltas: 8, usageOut: null }), BENCH_PROMPTS.short);
    expect(r.tokensEstimated).toBe(true);
    expect(r.outTokens).toBeGreaterThan(0);
  });

  it('prefers the measured usage count over the char estimate', async () => {
    const r = await measureDecode(fakeAdapter({ nDeltas: 8, usageOut: 999 }), BENCH_PROMPTS.short);
    expect(r.outTokens).toBe(999);
    expect(r.tokensEstimated).toBe(false);
  });

  it('counts thinking deltas and records that CoT came first', async () => {
    const r = await measureDecode(fakeAdapter({ nDeltas: 4, thinking: 3, usageOut: 7 }), BENCH_PROMPTS.short);
    expect(r.firstWasThinking).toBe(true);
    expect(r.thinkingChars).toBe(12);
    expect(r.textChars).toBe(24);
  });

  it('marks ok=false when the model streams nothing', async () => {
    const silent = {
      name: 'silent',
      model: 'x',
      async *send() {
        yield { t: 'stop' };
      },
    };
    const r = await measureDecode(silent, BENCH_PROMPTS.short);
    expect(r.ok).toBe(false);
  });

  // REGRESSION: `measureDecode` must forward the prompt's `maxTokens` to the adapter. The Modal
  // adapter previously hardcoded its family ceiling (16384) and ignored the caller, so the bench
  // advertised "512 max tokens" while Ergo generated 5720.
  it('forwards the prompt maxTokens to the adapter', async () => {
    let seen;
    const spy = {
      name: 'spy',
      model: 'x',
      async *send(opts) {
        seen = opts.maxTokens;
        yield { t: 'text', delta: 'hi' };
        yield { t: 'usage', out: 1 };
      },
    };
    await measureDecode(spy, BENCH_PROMPTS.long);
    expect(seen).toBe(BENCH_PROMPTS.long.maxTokens);
    expect(seen).toBe(512);
  });

  it('flags when a generation hit the requested token cap', async () => {
    const capped = await measureDecode(fakeAdapter({ nDeltas: 4, usageOut: 512 }), BENCH_PROMPTS.long);
    expect(capped.maxTokensRequested).toBe(512);
    expect(capped.hitTokenCap).toBe(true);

    const under = await measureDecode(fakeAdapter({ nDeltas: 4, usageOut: 100 }), BENCH_PROMPTS.long);
    expect(under.hitTokenCap).toBe(false);
  });

  it('computes ms/token consistent with the decode rate', async () => {
    const r = await measureDecode(fakeAdapter({ nDeltas: 20, gapMs: 5, usageOut: 20 }), BENCH_PROMPTS.short);
    const impliedRate = 1000 / r.msPerToken;
    expect(Math.abs(impliedRate - r.decodeTokPerSec)).toBeLessThan(1.0);
  });
});

describe('resolveBenchTargets', () => {
  it('resolves an explicit model list with per-entry gpu overrides', () => {
    const t = resolveBenchTargets({ models: 'arex-2@1xb200,inkling-2-mini' });
    expect(t.length).toBe(2);
    expect(t[0]).toEqual({ model: 'BAAI/AREX-2', gpu: '1xb200' });
    expect(t[1].model).toBe('thinkingmachines/Inkling-2-Mini');
    expect(t[1].gpu).toBeTruthy();
  });

  it('expands a teacher pool name', () => {
    const t = resolveBenchTargets({ pool: 'fast' });
    expect(t.length).toBeGreaterThan(0);
    for (const x of t) expect(x.model).toContain('/');
  });

  it('throws a helpful error on an unknown pool', () => {
    expect(() => resolveBenchTargets({ pool: 'nope' })).toThrow(/Unknown pool/);
  });
});

describe('parseBenchArgs', () => {
  it('defaults to the fast pool', () => {
    expect(parseBenchArgs([]).pool).toBe('fast');
  });
  it('parses models, json, short and cooldown', () => {
    const o = parseBenchArgs(['-m', 'a,b', '--json', '--short', '--cooldown', '0']);
    expect(o.models).toBe('a,b');
    expect(o.json).toBe(true);
    expect(o.shortOnly).toBe(true);
    expect(o.cooldownMs).toBe(0);
  });
});

describe('formatBenchReport', () => {
  it('separates instantiated models from failures and surfaces the error', () => {
    const out = formatBenchReport([
      {
        model: 'good/model',
        gpu: '1xb200',
        instantiated: true,
        spinupTotalMs: 42000,
        runs: [
          { promptId: 'short-ack', ttftMs: 300, decodeTokPerSec: 50, endToEndTokPerSec: 40, outTokens: 20, tokensEstimated: false, thinkingChars: 0 },
          { promptId: 'long-decode', ttftMs: 280, decodeTokPerSec: 61.5, endToEndTokPerSec: 55, outTokens: 400, tokensEstimated: false, thinkingChars: 0 },
        ],
        headline: { ttftMs: 280, decodeTokPerSec: 61.5, msPerToken: 16.26, outTokens: 400, tokensEstimated: false },
      },
      { model: 'bad/model', gpu: '4xh100', instantiated: false, error: 'vLLM exited early with code 1', runs: [] },
    ]);
    expect(out).toContain('good/model');
    expect(out).toContain('61.5 tok/s');
    expect(out).toContain('FAILED TO INSTANTIATE');
    expect(out).toContain('vLLM exited early with code 1');
    expect(out).toContain('1/2 models instantiated');
  });

  it('warns when any token count was estimated', () => {
    const out = formatBenchReport([
      {
        model: 'm/x',
        gpu: '1xb200',
        instantiated: true,
        spinupTotalMs: 1000,
        runs: [{ promptId: 'long-decode', ttftMs: 10, decodeTokPerSec: 5, endToEndTokPerSec: 4, outTokens: 9, tokensEstimated: true, thinkingChars: 0 }],
        headline: { ttftMs: 10, decodeTokPerSec: 5, msPerToken: 200, outTokens: 9, tokensEstimated: true },
      },
    ]);
    expect(out).toContain('estimated from chars');
  });
});