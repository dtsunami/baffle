/**
 * Sentinel-Safe Session Flight Recorder (`src/session/flight.js` -> `sessions/<id>/breadcrumbs.jsonl`).
 *
 * Records lightweight, synchronous phase breadcrumbs and periodic watchdog heartbeats so if a
 * session ever stalls (half-open upstream SSE socket, 1M-token prefill stall, Windows QuickEdit
 * console pause, or synchronous CPU/fs event-loop block), `breadcrumbs.jsonl` shows the exact
 * in-flight phase, elapsed/idle ms, and V8 heap/RSS without waiting for `turn-end`.
 *
 * Uses `fs.appendFileSync` rather than a persistent open file descriptor so Windows never holds
 * an `EBUSY` directory lock across crashes or test cleanups, and scrubs every payload through
 * `SentinelSanitizer.scrubValue()` before touching disk.
 */
import fs from 'node:fs';
import path from 'node:path';

export const BREADCRUMB_FILE = 'breadcrumbs.jsonl';

const DEFAULT_CHECK_MS = 2000;
const DEFAULT_LAG_THRESHOLD_MS = 1500;
const DEFAULT_STALL_MS = 15_000;

/** Phases where waiting on the human operator is expected, never a hang. */
const HUMAN_WAIT_PHASES = new Set(['idle', 'approval-wait', 'boost-select-wait', 'closed']);

const SENSITIVE_KEY_RE = /(?:api[_-]?key|secret|password|passphrase|token|authorization|auth)/i;

function redactObjectKeys(val, sanitizer) {
  if (typeof val === 'string') {
    return sanitizer ? sanitizer.scrub(val) : val;
  }
  if (Array.isArray(val)) {
    return val.map((v) => redactObjectKeys(v, sanitizer));
  }
  if (val && typeof val === 'object') {
    const out = {};
    for (const [k, v] of Object.entries(val)) {
      if (SENSITIVE_KEY_RE.test(k) && typeof v === 'string' && v.length > 0) {
        out[k] = '<redacted>';
      } else {
        out[k] = redactObjectKeys(v, sanitizer);
      }
    }
    return out;
  }
  return val;
}

function memorySnap() {
  try {
    const mem = process.memoryUsage();
    return {
      rssMb: Math.round((mem.rss || 0) / (1024 * 1024)),
      heapMb: Math.round((mem.heapUsed || 0) / (1024 * 1024)),
    };
  } catch {
    return {};
  }
}

export class FlightRecorder {
  /**
   * @param {{
   *   dir: string,
   *   sanitizer?: import('../baffle/sanitizer.js').SentinelSanitizer|null,
   *   checkMs?: number,
   *   lagThresholdMs?: number,
   *   stallMs?: number,
   *   now?: () => number,
   * }} opts
   */
  constructor({
    dir,
    sanitizer = null,
    checkMs = DEFAULT_CHECK_MS,
    lagThresholdMs = DEFAULT_LAG_THRESHOLD_MS,
    stallMs = DEFAULT_STALL_MS,
    now = Date.now,
  }) {
    this.file = path.join(dir, BREADCRUMB_FILE);
    this.sanitizer = sanitizer;
    this.checkMs = checkMs;
    this.lagThresholdMs = lagThresholdMs;
    this.stallMs = stallMs;
    this.now = now;

    this.broken = false;
    this.closed = false;

    const t = this.now();
    this.phase = 'init';
    this.detail = {};
    this.phaseSince = t;
    this.lastActivityAt = t;
    this.lastStallReportAt = 0;
    this.lastTickAt = t;

    this.timer = setInterval(() => this.tick(), this.checkMs);
    this.timer.unref?.();

    this.onExit = (code) => {
      if (!this.closed) this.close('process-exit', { exitCode: code });
    };
    process.once('exit', this.onExit);
  }

  #write(record) {
    if (this.broken || this.closed || !this.file) return;
    try {
      const safe = redactObjectKeys(
        {
          ts: new Date(this.now()).toISOString(),
          pid: process.pid,
          ...record,
        },
        this.sanitizer,
      );
      fs.appendFileSync(this.file, JSON.stringify(safe) + '\n');
    } catch {
      this.broken = true;
    }
  }

  /**
   * Record a phase transition and reset phase/activity timers.
   * @param {string} phase
   * @param {Record<string, any>} [detail]
   */
  mark(phase, detail = {}) {
    if (this.closed) return;
    const t = this.now();
    const prev = this.phase;
    const prevMs = Math.max(0, t - this.phaseSince);
    this.phase = phase;
    this.detail = detail || {};
    this.phaseSince = t;
    this.lastActivityAt = t;
    this.lastStallReportAt = 0;
    this.lastTickAt = t;
    this.#write({
      kind: 'phase',
      phase,
      ...(prev && prev !== 'init' ? { prev, prevMs } : {}),
      ...this.detail,
    });
  }

  /**
   * Note streaming progress without writing to disk so `stall-heartbeat` measures true silence.
   */
  touch() {
    if (this.closed) return;
    this.lastActivityAt = this.now();
    this.lastStallReportAt = 0;
  }

  /**
   * Record a one-off diagnostic event without changing `this.phase`.
   * @param {string} event
   * @param {Record<string, any>} [detail]
   */
  note(event, detail = {}) {
    if (this.closed) return;
    const t = this.now();
    this.#write({
      kind: 'note',
      event,
      phase: this.phase,
      phaseElapsedMs: Math.max(0, t - this.phaseSince),
      ...detail,
    });
  }

  /** Periodic check for synchronous event-loop lag and long silent async stalls. */
  tick() {
    if (this.closed) return;
    const t = this.now();
    const dt = t - this.lastTickAt;
    this.lastTickAt = t;
    const lagMs = Math.max(0, dt - this.checkMs);

    if (lagMs >= this.lagThresholdMs) {
      this.#write({
        kind: 'event-loop-lag',
        lagMs,
        phase: this.phase,
        phaseElapsedMs: Math.max(0, t - this.phaseSince),
        ...memorySnap(),
        ...this.detail,
      });
    }

    if (!HUMAN_WAIT_PHASES.has(this.phase)) {
      const idleMs = Math.max(0, t - this.lastActivityAt);
      if (
        idleMs >= this.stallMs &&
        (this.lastStallReportAt === 0 || t - this.lastStallReportAt >= this.stallMs)
      ) {
        this.lastStallReportAt = t;
        this.#write({
          kind: 'stall-heartbeat',
          phase: this.phase,
          elapsedMs: Math.max(0, t - this.phaseSince),
          idleMs,
          ...memorySnap(),
          ...this.detail,
        });
      }
    }
  }

  close(reason = 'exit', detail = {}) {
    if (this.closed) return;
    const t = this.now();
    if (this.timer) {
      clearInterval(this.timer);
      this.timer = null;
    }
    process.off('exit', this.onExit);
    this.#write({
      kind: 'close',
      reason,
      lastPhase: this.phase,
      lastPhaseMs: Math.max(0, t - this.phaseSince),
      ...detail,
    });
    this.closed = true;
  }
}

/**
 * Read back the most recent `max` breadcrumb records from `sessions/<id>/breadcrumbs.jsonl`.
 * @param {string} dir
 * @param {{max?: number}} [opts]
 */
export function readBreadcrumbs(dir, { max = 50 } = {}) {
  if (!dir) return [];
  const f = path.join(dir, BREADCRUMB_FILE);
  if (!fs.existsSync(f)) return [];
  try {
    const lines = fs.readFileSync(f, 'utf8').split(/\r?\n/).filter(Boolean);
    const slice = max > 0 ? lines.slice(-max) : lines;
    const out = [];
    for (const ln of slice) {
      try {
        out.push(JSON.parse(ln));
      } catch {
        /* ignore partial line */
      }
    }
    return out;
  } catch {
    return [];
  }
}