/**
 * Real-Time Per-Second Token Throughput Tracker, Session Phase Accumulator & Sparklines (`src/ui/throughput.js`).
 *
 * Ported from `davai/src/ui/throughput.js` so `baffle` renders:
 *   - Live `PerfHud` sparklines (`▁▂▃▄▅▆▇█`) during every turn
 *   - Interactive `ThroughputPane` (`Ctrl+T` / `/tps`) with per-second `thinking` vs `text` charts,
 *     slowdown trough highlighting, session phase breakdown (`model`, `ops`, `user-typing`, `user-idle`),
 *     and log-spaced context-vs-rate trends.
 */
import { estimateTokens } from '../session/perf_context.js';

const modernSpark = Boolean(
  process.env.WT_SESSION ||
    process.env.TERM_PROGRAM ||
    process.env.COLORTERM ||
    /utf-?8/i.test(process.env.LANG || process.env.LC_ALL || ''),
);

const SPARK_CHARS = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
const ASCII_SPARK = ['.', ':', '-', '=', '+', '*', '#', '@'];

export const DEFAULT_TYPING_TIMEOUT_MS = 10_000;
export const DEFAULT_MAX_PHASES = 2000;

function billedInput(usage) {
  if (!usage) return 0;
  return Number(usage.contextIn || usage.in || 0);
}

export class ThroughputTracker {
  constructor({
    bucketMs = 1000,
    maxBuckets = 600,
    typingTimeoutMs = DEFAULT_TYPING_TIMEOUT_MS,
    maxPhases = DEFAULT_MAX_PHASES,
    now = Date.now(),
  } = {}) {
    this.bucketMs = bucketMs;
    this.maxBuckets = maxBuckets;
    this.typingTimeoutMs = typingTimeoutMs;
    this.maxPhases = maxPhases;
    this.turns = [];
    this.active = null;
    this.startedAt = now;
    this.phases = [];
    this.phasesEvicted = 0;
    this.evictedTotals = { modelMs: 0, opsMs: 0, userTypingMs: 0, userIdleMs: 0 };
    this.activeOps = null;
    this.waitStartedAt = now;
    this.typingStartedAt = null;
    this.lastKeystrokeAt = null;
    this.keystrokes = 0;
  }

  #pushPhase(phase) {
    if (!phase || phase.endedAt <= phase.startedAt) return;
    const prev = this.phases.at(-1);
    if (
      prev &&
      prev.kind === phase.kind &&
      (phase.kind === 'user-idle' || phase.kind === 'user-typing') &&
      Math.abs(prev.endedAt - phase.startedAt) <= 50
    ) {
      prev.endedAt = phase.endedAt;
      return;
    }
    this.phases.push(phase);
    if (this.phases.length > this.maxPhases) {
      const drop = this.phases.length - this.maxPhases;
      const evicted = this.phases.splice(0, drop);
      this.phasesEvicted += drop;
      for (const p of evicted) {
        const dur = Math.max(0, p.endedAt - p.startedAt);
        if (p.kind === 'model') this.evictedTotals.modelMs += dur;
        else if (p.kind === 'ops') this.evictedTotals.opsMs += dur;
        else if (p.kind === 'user-typing') this.evictedTotals.userTypingMs += dur;
        else if (p.kind === 'user-idle') this.evictedTotals.userIdleMs += dur;
      }
    }
  }

  #closeUserWait(now) {
    const end = Math.max(this.waitStartedAt ?? this.startedAt, now);
    if (this.typingStartedAt != null && this.lastKeystrokeAt != null) {
      const typingEnd = Math.min(end, this.lastKeystrokeAt + this.typingTimeoutMs);
      if (typingEnd > this.typingStartedAt) {
        this.#pushPhase({ kind: 'user-typing', startedAt: this.typingStartedAt, endedAt: typingEnd });
      }
      if (end > typingEnd) {
        this.#pushPhase({ kind: 'user-idle', startedAt: typingEnd, endedAt: end });
      }
      this.typingStartedAt = null;
      this.lastKeystrokeAt = null;
    } else if (this.waitStartedAt != null && end > this.waitStartedAt) {
      this.#pushPhase({ kind: 'user-idle', startedAt: this.waitStartedAt, endedAt: end });
    }
    this.waitStartedAt = null;
  }

  recordKeystroke(now = Date.now()) {
    this.keystrokes++;
    if (this.active || this.activeOps) return;
    if (this.waitStartedAt == null) this.waitStartedAt = now;

    if (this.typingStartedAt == null) {
      if (now > this.waitStartedAt) {
        this.#pushPhase({ kind: 'user-idle', startedAt: this.waitStartedAt, endedAt: now });
      }
      this.typingStartedAt = now;
      this.lastKeystrokeAt = now;
      this.waitStartedAt = now;
      return;
    }

    if (now - this.lastKeystrokeAt > this.typingTimeoutMs) {
      const typingEnd = this.lastKeystrokeAt + this.typingTimeoutMs;
      this.#pushPhase({ kind: 'user-typing', startedAt: this.typingStartedAt, endedAt: typingEnd });
      if (now > typingEnd) {
        this.#pushPhase({ kind: 'user-idle', startedAt: typingEnd, endedAt: now });
      }
      this.typingStartedAt = now;
      this.lastKeystrokeAt = now;
      this.waitStartedAt = now;
      return;
    }

    this.lastKeystrokeAt = Math.max(this.lastKeystrokeAt, now);
  }

  startOps({ ops = 1, now = Date.now() } = {}) {
    if (this.active && !this.active.endedAt) this.endTurn(now);
    if (this.activeOps) this.endOps(now);
    this.#closeUserWait(now);
    this.activeOps = { kind: 'ops', startedAt: now, ops };
  }

  endOps(now = Date.now()) {
    if (!this.activeOps) return;
    const endedAt = Math.max(this.activeOps.startedAt, now);
    this.#pushPhase({
      kind: 'ops',
      startedAt: this.activeOps.startedAt,
      endedAt,
      ops: this.activeOps.ops,
    });
    this.activeOps = null;
    this.waitStartedAt = endedAt;
  }

  startTurn({
    turn = this.turns.length + 1,
    model = '',
    provider = '',
    effort = null,
    maxTokens = null,
    contextLimit = null,
    now = Date.now(),
  } = {}) {
    if (this.active && !this.active.endedAt) this.endTurn(now);
    if (this.activeOps) this.endOps(now);
    this.#closeUserWait(now);
    const entry = {
      turn,
      model,
      provider,
      effort,
      maxTokens,
      contextLimit,
      startedAt: now,
      firstTokenAt: null,
      endedAt: null,
      bucketOffset: 0,
      buckets: [],
      rawTokens: 0,
      actualTokens: null,
      scale: 1,
      contextTokens: null,
      ttftMs: null,
      durationMs: null,
    };
    this.turns.push(entry);
    this.active = entry;
    return entry;
  }

  record(kind, delta, now = Date.now()) {
    if (!delta) return;
    if (!this.active) this.startTurn({ now });
    const t = this.active;
    if (t.firstTokenAt == null) t.firstTokenAt = now;

    const tok = delta.length < 12 ? delta.length / 3.8 : estimateTokens(delta);
    t.rawTokens += tok;

    const idx = Math.max(0, Math.floor((now - t.startedAt) / this.bucketMs));
    this.#advanceBucketsTo(t, idx);
    const localIdx = Math.max(0, Math.min(idx - (t.bucketOffset || 0), t.buckets.length - 1));
    const b = t.buckets[localIdx];
    if (b) {
      b.tok += tok;
      if (kind === 'thinking') b.thinkTok += tok;
      else b.textTok += tok;
      b.chars += delta.length;
    }
  }

  #advanceBucketsTo(t, idx) {
    let curEnd = (t.bucketOffset || 0) + t.buckets.length;
    if (idx < curEnd) return;
    const gap = idx - curEnd + 1;
    if (gap > this.maxBuckets) {
      t.buckets.length = 0;
      t.bucketOffset = idx - this.maxBuckets + 1;
      curEnd = t.bucketOffset;
    }
    while (curEnd <= idx) {
      if (t.buckets.length >= this.maxBuckets) {
        t.buckets.shift();
        t.bucketOffset = (t.bucketOffset || 0) + 1;
      }
      t.buckets.push({
        t: t.startedAt + curEnd * this.bucketMs,
        tok: 0,
        thinkTok: 0,
        textTok: 0,
        chars: 0,
      });
      curEnd++;
    }
  }

  tick(now = Date.now()) {
    const t = this.active;
    if (!t || t.endedAt || t.firstTokenAt == null) return;
    const idx = Math.max(0, Math.floor((now - t.startedAt) / this.bucketMs));
    this.#advanceBucketsTo(t, idx);
  }

  reconcileUsage(usage) {
    const t = this.active || this.turns.at(-1);
    if (!t || !usage) return;
    const ctx = billedInput(usage);
    if (ctx) t.contextTokens = ctx;
    if (!usage.out) return;
    t.actualTokens = usage.out;
    if (t.rawTokens > 0) {
      const s = usage.out / t.rawTokens;
      if (Number.isFinite(s) && s > 0.1 && s < 10) t.scale = s;
    }
  }

  applyTiming({ ttftMs = null, durationMs = null, effort } = {}) {
    const t = this.active || this.turns.at(-1);
    if (!t) return;
    if (ttftMs != null) t.ttftMs = ttftMs;
    if (durationMs != null) t.durationMs = durationMs;
    if (effort !== undefined) t.effort = effort;
  }

  endTurn(now = Date.now()) {
    if (!this.active) return;
    this.tick(now);
    const t = this.active;
    const endedAt = Math.max(t.startedAt, now);
    t.endedAt = endedAt;
    this.#pushPhase({
      kind: 'model',
      startedAt: t.startedAt,
      endedAt,
      turn: t.turn,
      model: t.model,
      provider: t.provider,
      effort: t.effort ?? null,
    });
    this.active = null;
    this.waitStartedAt = endedAt;
  }

  sessionSummary(now = Date.now()) {
    const phases = [...this.phases];
    let state = 'user-idle';

    if (this.active) {
      state = 'model';
      if (now >= this.active.startedAt) {
        phases.push({
          kind: 'model',
          startedAt: this.active.startedAt,
          endedAt: now,
          turn: this.active.turn,
          model: this.active.model,
          provider: this.active.provider,
          effort: this.active.effort ?? null,
          active: true,
        });
      }
    } else if (this.activeOps) {
      state = 'ops';
      if (now >= this.activeOps.startedAt) {
        phases.push({
          kind: 'ops',
          startedAt: this.activeOps.startedAt,
          endedAt: now,
          ops: this.activeOps.ops,
          active: true,
        });
      }
    } else {
      let waitStart = this.waitStartedAt ?? this.startedAt;
      if (this.typingStartedAt != null && this.lastKeystrokeAt != null) {
        const typingEnd = Math.min(now, this.lastKeystrokeAt + this.typingTimeoutMs);
        if (typingEnd >= this.typingStartedAt) {
          const isTypingNow = now - this.lastKeystrokeAt <= this.typingTimeoutMs;
          phases.push({
            kind: 'user-typing',
            startedAt: this.typingStartedAt,
            endedAt: typingEnd,
            ...(isTypingNow ? { active: true } : {}),
          });
          if (isTypingNow) state = 'user-typing';
        }
        waitStart = typingEnd;
      }
      if (now > waitStart && state !== 'user-typing') {
        phases.push({
          kind: 'user-idle',
          startedAt: waitStart,
          endedAt: now,
          active: true,
        });
      }
    }

    const totals = { ...this.evictedTotals };
    for (const p of phases) {
      const dur = Math.max(0, (p.endedAt || now) - (p.startedAt || now));
      if (p.kind === 'model') totals.modelMs += dur;
      else if (p.kind === 'ops') totals.opsMs += dur;
      else if (p.kind === 'user-typing') totals.userTypingMs += dur;
      else if (p.kind === 'user-idle') totals.userIdleMs += dur;
    }

    const elapsedMs = Math.max(
      0,
      now - this.startedAt,
      totals.modelMs + totals.opsMs + totals.userTypingMs + totals.userIdleMs,
    );

    return {
      startedAt: this.startedAt,
      now,
      elapsedMs,
      state,
      keystrokes: this.keystrokes,
      totals,
      phases,
      phasesEvicted: this.phasesEvicted,
    };
  }

  snapshot(now = Date.now(), { seriesPoints = 24, turnIndex = -1 } = {}) {
    const t =
      turnIndex >= 0
        ? this.turns[turnIndex]
        : this.active || this.turns.at(-1) || null;
    if (!t) {
      return {
        turn: 0,
        model: '',
        provider: '',
        contextTokens: null,
        active: false,
        currentTps: 0,
        avgTps: 0,
        peakTps: 0,
        lowTps: 0,
        totalTokens: 0,
        ttftMs: null,
        durationMs: 0,
        series: [],
        buckets: [],
      };
    }

    if (t === this.active) this.tick(now);

    const endMs = t.endedAt || now;
    const durationMs = t.durationMs ?? Math.max(0, endMs - t.startedAt);
    const ttftMs =
      t.ttftMs ?? (t.firstTokenAt != null ? Math.max(0, t.firstTokenAt - t.startedAt) : null);
    const streamMs =
      t.firstTokenAt != null ? Math.max(250, endMs - t.firstTokenAt) : Math.max(250, durationMs);
    const scale = t.scale || 1;
    const perSecScale = (1000 / this.bucketMs) * scale;

    const rates = t.buckets.map((b) => ({
      t: b.t,
      tps: b.tok * perSecScale,
      thinkTps: b.thinkTok * perSecScale,
      textTps: b.textTok * perSecScale,
    }));

    const tail = rates.slice(-3);
    let currentTps = 0;
    if (tail.length) {
      const weights = tail.length === 3 ? [0.2, 0.3, 0.5] : tail.length === 2 ? [0.4, 0.6] : [1];
      currentTps = tail.reduce((acc, r, i) => acc + r.tps * weights[i], 0);
    }

    const totalTokens = Math.round(t.actualTokens ?? t.rawTokens * scale);
    const avgTps = totalTokens > 0 ? totalTokens / (streamMs / 1000) : 0;

    const rawFirstIdx =
      t.firstTokenAt != null
        ? Math.max(0, Math.floor((t.firstTokenAt - t.startedAt) / this.bucketMs))
        : 0;
    const firstIdx = Math.max(0, rawFirstIdx - (t.bucketOffset || 0));
    const activeRates = rates.slice(firstIdx).map((r) => r.tps);
    const peakTps = activeRates.length ? Math.max(...activeRates) : 0;
    const interior = activeRates.length > 2 ? activeRates.slice(1, -1) : activeRates;
    const lowTps = interior.length ? Math.min(...interior) : 0;
    const series = rates.slice(-seriesPoints).map((r) => r.tps);

    return {
      turn: t.turn,
      model: t.model,
      provider: t.provider || '',
      contextTokens: t.contextTokens,
      active: t === this.active && !t.endedAt,
      currentTps,
      avgTps,
      peakTps,
      lowTps,
      totalTokens,
      ttftMs,
      durationMs,
      series,
      buckets: rates,
    };
  }
}

export function renderSparkline(values, { width = 16, max = 0 } = {}) {
  if (!values || !values.length) return '';
  const slice = values.slice(-width);
  const ceiling = Math.max(max, ...slice, 1);
  const chars = modernSpark ? SPARK_CHARS : ASCII_SPARK;
  return slice
    .map((v) => {
      if (v <= 0) return modernSpark ? '·' : '.';
      const idx = Math.min(
        chars.length - 1,
        Math.max(0, Math.floor((v / ceiling) * (chars.length - 1))),
      );
      return chars[idx];
    })
    .join('');
}

function resampleBuckets(buckets, targetCols) {
  if (!buckets.length) return [];
  if (buckets.length <= targetCols) return buckets;
  const out = [];
  const step = buckets.length / targetCols;
  for (let i = 0; i < targetCols; i++) {
    const start = Math.floor(i * step);
    const end = Math.max(start + 1, Math.floor((i + 1) * step));
    const slice = buckets.slice(start, end);
    const avg = (fn) => slice.reduce((s, x) => s + fn(x), 0) / slice.length;
    out.push({
      tps: avg((x) => x.tps),
      thinkTps: avg((x) => x.thinkTps || 0),
      textTps: avg((x) => x.textTps || 0),
    });
  }
  return out;
}

export function buildThroughputChart(buckets, { width = 56, height = 8 } = {}) {
  const cols = Math.max(10, Math.min(width, buckets.length || 1));
  const resampled = resampleBuckets(buckets, cols);
  const maxTps = Math.max(10, ...resampled.map((b) => b.tps));
  const avgTps =
    resampled.length > 0
      ? resampled.reduce((s, b) => s + b.tps, 0) / resampled.length
      : 0;

  const lines = [];
  for (let row = height - 1; row >= 0; row--) {
    const rowBottom = (row / height) * maxTps;
    const rowTop = ((row + 1) / height) * maxTps;
    const label =
      row === height - 1
        ? `${Math.round(maxTps)}`
        : row === Math.floor(height / 2)
          ? `${Math.round(maxTps / 2)}`
          : row === 0
            ? '0'
            : '';

    const cells = resampled.map((b) => {
      if (b.tps <= rowBottom) return { ch: ' ', kind: 'empty' };
      const fill = Math.min(1, (b.tps - rowBottom) / Math.max(1e-6, rowTop - rowBottom));
      const chars = modernSpark ? SPARK_CHARS : ASCII_SPARK;
      const idx = Math.min(chars.length - 1, Math.max(0, Math.ceil(fill * (chars.length - 1))));
      const ch = fill >= 0.95 ? (modernSpark ? '█' : '#') : chars[idx];
      const isLow = avgTps > 15 && b.tps > 0 && b.tps < avgTps * 0.45;
      const kind = isLow ? 'low' : b.thinkTps > b.textTps ? 'think' : 'text';
      return { ch, kind };
    });

    lines.push({ label: label.padStart(5), cells });
  }

  return { lines, maxTps, spanSec: buckets.length };
}

export function byModel(turns) {
  const groups = new Map();
  for (const t of turns) {
    if (t.endedAt == null) continue;
    const key = `${t.provider || '?'}/${t.model || '?'}`;
    let g = groups.get(key);
    if (!g) {
      g = {
        key,
        provider: t.provider || '',
        model: t.model || '',
        turns: 0,
        outTokens: 0,
        streamMs: 0,
        peakTps: 0,
        ttftSum: 0,
        ttftN: 0,
        ctxLo: null,
        ctxHi: null,
      };
      groups.set(key, g);
    }
    const durationMs = t.durationMs ?? Math.max(0, t.endedAt - t.startedAt);
    const ttftMs = t.ttftMs ?? null;
    const streamMs = Math.max(1, durationMs - (ttftMs || 0));
    const out = t.actualTokens ?? (t.rawTokens > 0 ? Math.round(t.rawTokens * (t.scale || 1)) : null);

    g.turns++;
    if (out != null && out > 0) {
      g.outTokens += out;
      g.streamMs += streamMs;
      g.peakTps = Math.max(g.peakTps, out / (streamMs / 1000));
    }
    if (ttftMs != null) {
      g.ttftSum += ttftMs;
      g.ttftN++;
    }
    if (t.contextTokens) {
      g.ctxLo = g.ctxLo == null ? t.contextTokens : Math.min(g.ctxLo, t.contextTokens);
      g.ctxHi = g.ctxHi == null ? t.contextTokens : Math.max(g.ctxHi, t.contextTokens);
    }
  }
  return [...groups.values()]
    .map((g) => ({
      key: g.key,
      provider: g.provider,
      model: g.model,
      turns: g.turns,
      outTokens: g.outTokens,
      avgTps: g.streamMs > 0 ? g.outTokens / (g.streamMs / 1000) : 0,
      peakTps: g.peakTps,
      avgTtftMs: g.ttftN ? g.ttftSum / g.ttftN : null,
      contextRange: g.ctxLo != null ? [g.ctxLo, g.ctxHi] : null,
    }))
    .sort((a, b) => b.turns - a.turns || b.avgTps - a.avgTps);
}

export function byContextSeries(turns) {
  const out = [];
  for (const t of turns) {
    if (t.endedAt == null) continue;
    const actual = t.actualTokens ?? (t.rawTokens > 0 ? Math.round(t.rawTokens * (t.scale || 1)) : 0);
    if (!t.contextTokens || !actual) continue;
    const durationMs = t.durationMs ?? Math.max(0, t.endedAt - t.startedAt);
    const streamMs = Math.max(1, durationMs - (t.ttftMs || 0));
    out.push({
      ctx: t.contextTokens,
      tps: actual / (streamMs / 1000),
      model: t.model || '',
      provider: t.provider || '',
    });
  }
  return out;
}

export function buildContextTrend(points, { bins = 9 } = {}) {
  const live = points.filter((p) => p.ctx > 0 && p.tps > 0);
  if (!live.length) return [];

  const lo = Math.min(...live.map((p) => p.ctx));
  const hi = Math.max(...live.map((p) => p.ctx));
  if (hi - lo < lo * 0.1) {
    return [
      {
        lo,
        hi,
        avgTps: live.reduce((s, p) => s + p.tps, 0) / live.length,
        n: live.length,
        sparse: live.length < 3,
      },
    ];
  }

  const logLo = Math.log2(lo);
  const logHi = Math.log2(hi);
  const step = (logHi - logLo) / bins;
  const buckets = Array.from({ length: bins }, () => []);

  for (const p of live) {
    const i = Math.min(bins - 1, Math.max(0, Math.floor((Math.log2(p.ctx) - logLo) / step)));
    buckets[i].push(p);
  }

  return buckets
    .map((b, i) => {
      if (!b.length) return null;
      return {
        lo: 2 ** (logLo + i * step),
        hi: 2 ** (logLo + (i + 1) * step),
        avgTps: b.reduce((s, p) => s + p.tps, 0) / b.length,
        n: b.length,
        sparse: b.length < 3,
      };
    })
    .filter(Boolean);
}