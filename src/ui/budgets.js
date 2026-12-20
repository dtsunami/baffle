/**
 * Live Thinking & Output Token Budget Ladder + Modal E2EE Mid-Stream Control (`src/ui/budgets.js`).
 *
 * Mirrors `davai/src/ui/budgets.js`, wired directly to `session.modalManager.control(...)`
 * for KV-cached `<think>` cut (`act_now`) and live `thinkBudgetTokens` / `maxTokensOverride` tuning!
 */
export const THINK_BUDGET_LADDER = [0, 512, 1024, 2048, 4096, 8192, 16384, 32768, null];

export const OUT_BUDGET_LADDER = [1024, 2048, 4096, 8192, 16384, 32768, 65536];

export function formatThinkBudget(val) {
  if (val === null || val === undefined || val === 'auto') return 'auto';
  if (val === 0) return 'off';
  if (val >= 1024 && val % 1024 === 0) return `${val / 1024}k`;
  return String(val);
}

export function formatOutBudget(val) {
  if (!val || !Number.isFinite(val)) return '16k';
  if (val >= 1024 && val % 1024 === 0) return `${val / 1024}k`;
  return String(val);
}

export function parseThinkBudget(raw) {
  const s = String(raw ?? '').trim().toLowerCase();
  if (!s || s === 'auto' || s === 'max' || s === 'inf' || s === 'default') return null;
  if (s === '0' || s === 'off' || s === 'none' || s === 'false') return 0;
  const km = s.match(/^(\d+(?:\.\d+)?)k$/);
  if (km) return Math.max(64, Math.round(Number(km[1]) * 1024));
  const n = Number(s);
  if (Number.isFinite(n) && n >= 0) return n === 0 ? 0 : Math.max(64, Math.trunc(n));
  throw new Error(`invalid think budget "${raw}" — try off, 512, 1k, 2k, 4k, 8k, 16k, 32k, or auto`);
}

export function parseOutBudget(raw, ceiling = 131072) {
  const s = String(raw ?? '').trim().toLowerCase();
  if (!s || s === 'auto' || s === 'default') return 16384;
  if (s === 'max') return ceiling;
  const km = s.match(/^(\d+(?:\.\d+)?)k$/);
  const val = km ? Math.round(Number(km[1]) * 1024) : Number(s);
  if (!Number.isFinite(val) || val < 256) {
    throw new Error(`invalid output token budget "${raw}" — try 1k, 2k, 4k, 8k, 16k, 32k, 64k, or max`);
  }
  return Math.min(ceiling, Math.max(256, Math.trunc(val)));
}

export function stepThinkBudget(current, dir) {
  const cur = current === undefined ? null : current;
  let idx = THINK_BUDGET_LADDER.indexOf(cur);
  if (idx === -1) {
    if (cur === null) idx = THINK_BUDGET_LADDER.length - 1;
    else {
      idx = THINK_BUDGET_LADDER.findIndex((v) => v !== null && v >= cur);
      if (idx === -1) idx = THINK_BUDGET_LADDER.length - 2;
    }
  }
  const step = dir === 'up' || (typeof dir === 'number' && dir > 0) ? 1 : -1;
  const nextIdx = Math.max(0, Math.min(THINK_BUDGET_LADDER.length - 1, idx + step));
  return THINK_BUDGET_LADDER[nextIdx];
}

export function stepOutBudget(current, dir, ceiling = 131072) {
  const ladder = OUT_BUDGET_LADDER.filter((v) => v <= ceiling);
  if (!ladder.length || ladder[ladder.length - 1] < ceiling) ladder.push(ceiling);
  const cur = Math.min(ceiling, Math.max(256, Number(current) || 16384));
  let idx = ladder.findIndex((v) => v >= cur);
  if (idx === -1) idx = ladder.length - 1;
  const step = dir === 'up' || (typeof dir === 'number' && dir > 0) ? 1 : -1;
  const nextIdx = Math.max(0, Math.min(ladder.length - 1, idx + step));
  return ladder[nextIdx];
}

/**
 * Apply live budget / `act_now` control to `session.cfg` AND `session.modalManager` when active.
 */
export function applyBaffleBudgetControl(session, payload = {}) {
  if (!session) return { ok: false, handledInStream: false };
  if (payload.thinkBudget !== undefined && session.cfg) {
    session.cfg.thinkBudget = payload.thinkBudget;
  }
  if (payload.maxTokens !== undefined && session.cfg) {
    session.cfg.maxTokens = payload.maxTokens;
  }
  if (session.modalManager && typeof session.modalManager.control === 'function') {
    return session.modalManager.control(payload);
  }
  return {
    ok: true,
    handledInStream: false,
    thinkBudgetTokens: session.cfg?.thinkBudget ?? null,
    maxTokensOverride: session.cfg?.maxTokens ?? null,
  };
}