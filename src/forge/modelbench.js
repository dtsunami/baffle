/**
 * `baffle forge bench` — Multi-Model Instantiation & Decode Throughput Sweep (`src/forge/modelbench.js`).
 *
 * Answers two questions per model, one model at a time, on ephemeral Modal GPUs:
 *   1. CAN IT INSTANTIATE? Does the container allocate, does vLLM boot, does the model return a
 *      non-empty completion? Any failure is captured and the sweep CONTINUES to the next model.
 *   2. HOW FAST? Cold spin-up phases, TTFT (time to first streamed token), and sustained decode
 *      throughput measured over a real multi-hundred-token generation.
 *
 * MEASUREMENT NOTES — read before trusting the numbers:
 *   * `ttftMs` is wall-clock from request send to FIRST streamed delta. On a cold worker this
 *     includes prefill. It is NOT comparable across different prompt lengths, so every model is
 *     given the IDENTICAL prompt set.
 *   * `decodeTokPerSec` EXCLUDES ttft: `(tokens - 1) / (total - ttft)`. This is the steady-state
 *     decode rate. The older `benchmarkLifecycle` divided by `(total - ttft)` but counted ALL
 *     tokens including the first, slightly overstating throughput on short generations.
 *   * Token counts come from the worker `usage` event when present. When absent we fall back to a
 *     chars/3.8 estimate, which is rough — `tokensEstimated: true` marks those rows so you never
 *     silently compare a measured rate against an estimated one.
 *   * Reasoning models emit `thinking` deltas first. Those count as output tokens for throughput
 *     (they cost the same decode time) but are reported separately so you can see the CoT burn.
 *   * Each model runs in its OWN ephemeral container, torn down before the next spawns. Numbers are
 *     cold-start per model and include no cross-model cache warming beyond the shared HF Volume.
 */
import { EventEmitter } from 'node:events';
import { performance } from 'node:perf_hooks';

import { ModalEphemeralManager } from '../baffle/modal_ephemeral.js';
import { resolveHfModelId, defaultGpuForModel, getModelSpec } from '../baffle/model_specs.js';
import { SOVEREIGN_TEACHER_POOLS } from './distill.js';

/**
 * Fixed prompt set. Identical for every model so TTFT and throughput stay comparable.
 * `short` exercises prefill-light latency; `long` forces a sustained decode run.
 */
export const BENCH_PROMPTS = {
  short: {
    id: 'short-ack',
    system: 'Reply in one short sentence. No preamble.',
    user: 'Confirm the inference cluster is ready.',
    maxTokens: 64,
  },
  long: {
    id: 'long-decode',
    system: 'You are a concise senior systems engineer. Answer directly, no filler.',
    user:
      'Explain how a write-ahead log guarantees crash durability in a database. Cover: the ordering ' +
      'constraint between log flush and page write, what fsync actually guarantees, group commit, ' +
      'and how recovery replays the log. Be thorough but avoid filler.',
    maxTokens: 512,
  },
};

/**
 * Run the fixed prompt set against an already-spawned worker and collect timing stats.
 */
export async function measureDecode(adapter, prompt, { signal } = {}) {
  const t0 = performance.now();
  let ttftMs = null;
  let firstRawDeltaMs = null;
  let firstRawWasThinking = false;
  let usageOut = 0;
  let thinkingChars = 0;
  let textChars = 0;
  let firstWasThinking = false;
  let sawAnyDelta = false;

  for await (const ev of adapter.send({
    system: prompt.system,
    messages: [{ role: 'user', content: [{ type: 'text', text: prompt.user }] }],
    maxTokens: prompt.maxTokens,
    signal,
  })) {
    if (ev.t === 'thinking' || ev.t === 'text') {
      const nowDelta = Math.max(1, Math.round(performance.now() - t0));
      sawAnyDelta = true;
      if (firstRawDeltaMs === null) {
        firstRawDeltaMs = nowDelta;
        firstRawWasThinking = ev.t === 'thinking';
      }
      // Latch `ttftMs` on the first delta containing real non-whitespace content so synthetic
      // `<think>\n` tag-boundary flushes from `ThinkTagStreamSplitter` never under-report TTFT!
      if (ttftMs === null && /\S/.test(ev.delta || '')) {
        ttftMs = nowDelta;
        firstWasThinking = ev.t === 'thinking';
      }
    }
    if (ev.t === 'thinking') thinkingChars += ev.delta.length;
    else if (ev.t === 'text') textChars += ev.delta.length;
    else if (ev.t === 'usage') usageOut = ev.out || 0;
  }

  if (ttftMs === null && firstRawDeltaMs !== null) {
    ttftMs = firstRawDeltaMs;
    firstWasThinking = firstRawWasThinking;
  }

  const totalMs = Math.max(1, Math.round(performance.now() - t0));
  const tokensEstimated = !usageOut;
  const outTokens = usageOut || Math.max(1, Math.round((thinkingChars + textChars) / 3.8));

  // Steady-state decode excludes prefill/TTFT and the first token itself.
  const decodeMs = Math.max(1, totalMs - (ttftMs || 0));
  const decodeTokPerSec = outTokens > 1 ? Number((((outTokens - 1) / decodeMs) * 1000).toFixed(1)) : 0;
  const endToEndTokPerSec = Number(((outTokens / totalMs) * 1000).toFixed(1));

  return {
    promptId: prompt.id,
    maxTokensRequested: prompt.maxTokens ?? null,
    hitTokenCap: prompt.maxTokens ? outTokens >= prompt.maxTokens : false,
    ok: sawAnyDelta && textChars + thinkingChars > 0,
    ttftMs: ttftMs ?? totalMs,
    totalMs,
    decodeMs,
    outTokens,
    tokensEstimated,
    decodeTokPerSec,
    endToEndTokPerSec,
    thinkingChars,
    textChars,
    firstWasThinking,
    msPerToken: outTokens > 1 ? Number((decodeMs / (outTokens - 1)).toFixed(2)) : null,
  };
}

/**
 * Benchmark a single model end-to-end: spawn -> prompts -> teardown. Always tears down.
 */
export async function benchmarkModel({ model, gpu, vault = null, onLog = () => {}, prompts = null } = {}) {
  const resolved = resolveHfModelId(model);
  const effGpu = gpu || defaultGpuForModel(resolved);
  const spec = getModelSpec(resolved);
  const promptList = prompts || [BENCH_PROMPTS.short, BENCH_PROMPTS.long];

  const row = {
    model: resolved,
    gpu: effGpu,
    family: spec.family || null,
    instantiated: false,
    error: null,
    spinupTotalMs: null,
    containerAllocMs: null,
    hfCacheMs: null,
    vllmInitMs: null,
    cachedOffline: null,
    teardownTotalMs: null,
    runs: [],
  };

  const mgr = new ModalEphemeralManager({ defaultModel: resolved, defaultGpu: effGpu, vault });
  try {
    onLog(`[bench] Spawning ${resolved} on ${effGpu}…`);
    const st = await mgr.spawn({ gpu: effGpu, model: resolved, onLog: (l) => onLog(`  ${l}`) });
    row.spinupTotalMs = st.timings.spinupTotalMs;
    row.containerAllocMs = st.timings.containerAllocMs;
    row.hfCacheMs = st.timings.hfCacheMs;
    row.vllmInitMs = st.timings.vllmInitMs;
    row.cachedOffline = st.timings.cachedOffline;
    row.maxModelLen = mgr.maxModelLen;

    const adapter = mgr.asProviderAdapter();
    for (const p of promptList) {
      onLog(`[bench] ${resolved} · prompt="${p.id}"…`);
      const r = await measureDecode(adapter, p);
      row.runs.push(r);
      onLog(
        `  ttft=${r.ttftMs}ms decode=${r.decodeTokPerSec} tok/s tokens=${r.outTokens}${r.tokensEstimated ? '~' : ''}`,
      );
    }
    row.instantiated = row.runs.some((r) => r.ok);
    if (!row.instantiated) row.error = 'spawned but produced no output tokens';
  } catch (err) {
    row.error = String(err?.message || err).slice(0, 300);
    onLog(`[bench] ✗ ${resolved}: ${row.error}`);
  } finally {
    try {
      const td = await mgr.kill();
      row.teardownTotalMs = td?.teardownTotalMs ?? null;
    } catch {
      /* teardown failure must not mask the benchmark result */
    }
  }

  // Headline figures taken from the long-decode run when available (short runs are too noisy).
  const longRun = row.runs.find((r) => r.promptId === 'long-decode') || row.runs[0] || null;
  row.headline = longRun
    ? {
        ttftMs: longRun.ttftMs,
        decodeTokPerSec: longRun.decodeTokPerSec,
        msPerToken: longRun.msPerToken,
        outTokens: longRun.outTokens,
        tokensEstimated: longRun.tokensEstimated,
      }
    : null;
  return row;
}

/**
 * Resolve the model list for a sweep: explicit `--models`, a teacher pool name, or `all` profiles.
 */
export function resolveBenchTargets({ models = '', pool = '' } = {}) {
  if (models) {
    return models
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean)
      .map((entry) => {
        const [m, g] = entry.split('@');
        const resolved = resolveHfModelId(m);
        return { model: resolved, gpu: g || defaultGpuForModel(resolved) };
      });
  }
  const poolName = (pool || 'fast').toLowerCase();
  const chosen = SOVEREIGN_TEACHER_POOLS[poolName];
  if (!chosen) {
    throw new Error(
      `Unknown pool '${poolName}'. Known: ${Object.keys(SOVEREIGN_TEACHER_POOLS).join(', ')} (or use --models a,b)`,
    );
  }
  return chosen.map((t) => ({ model: resolveHfModelId(t.model), gpu: t.gpu }));
}

/**
 * Sequential multi-model sweep. One container at a time so GPU quota is never exceeded and
 * throughput numbers are never distorted by co-tenancy.
 */
export class ModelBenchSweep extends EventEmitter {
  constructor({ targets, vault = null, cooldownMs = 6000, prompts = null } = {}) {
    super();
    this.targets = targets;
    this.vault = vault;
    this.cooldownMs = cooldownMs;
    this.prompts = prompts;
    this.rows = [];
    this.aborted = false;
  }

  async run() {
    for (let i = 0; i < this.targets.length; i++) {
      if (this.aborted) break;
      const { model, gpu } = this.targets[i];
      if (i > 0 && this.cooldownMs > 0) {
        this.emit('log', `[bench] cooldown ${this.cooldownMs / 1000}s so Modal releases previous GPUs…`);
        await new Promise((r) => setTimeout(r, this.cooldownMs));
      }
      this.emit('target-start', { index: i + 1, total: this.targets.length, model, gpu });
      this.emit('log', `\n── [${i + 1}/${this.targets.length}] ${model} @ ${gpu} ──`);
      const row = await benchmarkModel({
        model,
        gpu,
        vault: this.vault,
        prompts: this.prompts,
        onLog: (l) => this.emit('log', l),
      });
      this.rows.push(row);
      this.emit('row', row);
    }
    return this.rows;
  }
}

export function formatBenchReport(rows) {
  const lines = [];
  lines.push('\nBaffle Forge Model Benchmark — Instantiation & Decode Throughput\n');

  const okRows = rows.filter((r) => r.instantiated);
  const badRows = rows.filter((r) => !r.instantiated);

  if (okRows.length) {
    lines.push(
      `  ${'MODEL'.padEnd(42)} ${'GPU'.padEnd(11)} ${'SPINUP'.padEnd(9)} ${'TTFT'.padEnd(9)} ${'DECODE'.padEnd(12)} ${'ms/tok'.padEnd(8)} TOKENS`,
    );
    lines.push(`  ${'─'.repeat(104)}`);
    for (const r of okRows) {
      const h = r.headline || {};
      const spin = r.spinupTotalMs != null ? `${(r.spinupTotalMs / 1000).toFixed(1)}s` : '—';
      const ttft = h.ttftMs != null ? `${h.ttftMs}ms` : '—';
      const dec = h.decodeTokPerSec != null ? `${h.decodeTokPerSec} tok/s` : '—';
      const mpt = h.msPerToken != null ? String(h.msPerToken) : '—';
      const tok = h.outTokens != null ? `${h.outTokens}${h.tokensEstimated ? '~' : ''}` : '—';
      lines.push(
        `  ${r.model.slice(0, 42).padEnd(42)} ${String(r.gpu).padEnd(11)} ${spin.padEnd(9)} ${ttft.padEnd(9)} ${dec.padEnd(12)} ${mpt.padEnd(8)} ${tok}`,
      );
    }
    lines.push('');
  }

  if (badRows.length) {
    lines.push('  FAILED TO INSTANTIATE:');
    for (const r of badRows) {
      lines.push(`    ✗ ${r.model} @ ${r.gpu}`);
      lines.push(`        ${r.error}`);
    }
    lines.push('');
  }

  // Per-prompt detail including the CoT split, which the headline table hides.
  for (const r of okRows) {
    if (r.runs.length < 2) continue;
    lines.push(`  ${r.model}:`);
    for (const run of r.runs) {
      const cot = run.thinkingChars > 0 ? ` · think=${run.thinkingChars}ch` : '';
      const cap = run.hitTokenCap ? ' [HIT CAP]' : '';
      lines.push(
        `    ${run.promptId.padEnd(14)} ttft=${String(run.ttftMs).padStart(6)}ms  ` +
          `decode=${String(run.decodeTokPerSec).padStart(7)} tok/s  ` +
          `e2e=${String(run.endToEndTokPerSec).padStart(7)} tok/s  ` +
          `out=${run.outTokens}${run.tokensEstimated ? '~' : ''}${cot}${cap}`,
      );
    }
    lines.push('');
  }

  lines.push(`  ${okRows.length}/${rows.length} models instantiated successfully.`);
  if (rows.some((r) => r.runs.some((x) => x.tokensEstimated))) {
    lines.push('  `~` = token count estimated from chars (worker sent no usage event); treat as approximate.');
  }
  lines.push('  decode tok/s excludes TTFT. Cold spin-up per model; shared HF Volume cache.');
  return lines.join('\n') + '\n';
}

export function parseBenchArgs(argv = []) {
  let models = '';
  let pool = '';
  let json = false;
  let noTui = false;
  let cooldownMs = 6000;
  let shortOnly = false;
  let maxTokens = null;
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--models' || a === '-m') models = argv[++i] || '';
    else if (a === '--pool' || a === '--teachers') pool = argv[++i] || '';
    else if (a === '--plain' || a === '--no-tui') noTui = true;
    else if (a === '--json') json = true;
    else if (a === '--cooldown') cooldownMs = Math.max(0, Number(argv[++i] || 6000));
    else if (a === '--short') shortOnly = true;
    else if (a === '--max-tokens') {
      const parsed = Number(argv[++i]);
      if (Number.isFinite(parsed) && parsed > 0) maxTokens = Math.max(16, Math.round(parsed));
    }
  }
  if (!models && !pool) pool = 'fast';
  return { models, pool, json, noTui, cooldownMs, shortOnly, maxTokens };
}