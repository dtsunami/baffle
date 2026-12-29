/**
 * Davai REPL UX Parity Helpers for `baffle` (`src/session/perf_context.js` — `parity.md`):
 *   - `/context`  : Segment-by-segment token breakdown (`system`, `user`, `assistant`, `bf_results`, `tx`, `pastes`)
 *   - `/compact`  : Manual context compaction trigger (`runManualCompact`)
 *   - `/tps`      : Live session + cross-session on-disk `TTFT` & `tok/s` throughput rollup
 *   - `/stream`   : Read back full sentinel-scrubbed `<think>` reasoning streams from `streams/turn-N.txt`
 *   - `/sessions` : Formatted recent session table with turn counts & active sentinels
 *   - `/keys`     : Provider API key presence & `~/.baffle/.env` writer
 *   - `/env`      : Named `.env.<profile>` switcher (`~/.baffle/.env.<name>`)
 *   - `/config`   : Resolved configuration & security posture inspector
 */
import fs from 'node:fs';
import path from 'node:path';
import dotenv from 'dotenv';
import { listBaffleSessions } from './bootstrap.js';
import { compactMessagesInPlace } from '../harness/loop.js';
import { createProviderAdapter, DEFAULT_MODELS } from '../providers/index.js';
import { parseMaxModelLen, resolveContextWindowTokens } from '../baffle/model_specs.js';

export function estimateTokens(text, charsPerToken = null) {
  const s = String(text || '');
  if (!s) return 0;
  const cpt =
    typeof charsPerToken === 'number' && Number.isFinite(charsPerToken) && charsPerToken >= 1.2 && charsPerToken <= 6.0
      ? charsPerToken
      : 3.6;
  return Math.ceil(s.length / cpt);
}

export function estimateTokensFromChars(charCount, charsPerToken = null) {
  const n = Math.max(0, Number(charCount) || 0);
  if (!n) return 0;
  const cpt =
    typeof charsPerToken === 'number' && Number.isFinite(charsPerToken) && charsPerToken >= 1.2 && charsPerToken <= 6.0
      ? charsPerToken
      : 3.6;
  return Math.ceil(n / cpt);
}

/**
 * Fast, zero-regex, allocation-free context meter for `StatusBar` (~0.01ms even on 3 MB / 350-turn histories).
 * Avoids scanning or copying multi-megabyte message bodies on every streaming TUI frame.
 */
export function summarizeSessionContextMeter(session) {
  const agent = session.agent;
  const cal = agent?.tokenCalibration || null;
  const cpt = cal?.charsPerToken || null;
  let totalChars = (agent?.systemPrompt || '').length;
  let mediaTokens = 0;
  const msgs = agent?.messages || [];
  for (let i = 0; i < msgs.length; i++) {
    const m = msgs[i];
    if (m?._kind === 'media') {
      mediaTokens += Number(m._mediaTokens) || 0;
    } else if (Array.isArray(m?.content)) {
      for (let j = 0; j < m.content.length; j++) {
        const p = m.content[j];
        if (typeof p?.text === 'string') totalChars += p.text.length;
        else if (p?.type === 'image' || p?.type === 'video') mediaTokens += Number(p.tokens) || 0;
      }
    }
  }
  let totalTokens;
  if (cal?.lastContextTokens && cal.lastMeasuredChars > 0) {
    const deltaChars = totalChars - cal.lastMeasuredChars;
    const deltaToks =
      deltaChars >= 0
        ? estimateTokensFromChars(deltaChars, cpt)
        : -estimateTokensFromChars(-deltaChars, cpt);
    totalTokens = Math.max(
      estimateTokensFromChars(totalChars, cpt) + mediaTokens,
      cal.lastContextTokens + deltaToks,
    );
  } else {
    totalTokens = estimateTokensFromChars(totalChars, cpt) + mediaTokens;
  }
  const windowTokens = resolveContextWindowTokens(session);
  const usagePct = windowTokens > 0 ? +((totalTokens / windowTokens) * 100).toFixed(1) : 0;
  return { totalChars, totalTokens, windowTokens, usagePct };
}

/**
 * Compute a granular token & character breakdown of the live session context for `/context`.
 * Slices prefix snippets (`slice(0, 240)`) BEFORE regex normalization so 65 KB `bf_results`
 * segments never trigger multi-megabyte regex string allocations.
 */
export function analyzeSessionContext(session) {
  const agent = session.agent;
  const cpt = agent?.tokenCalibration?.charsPerToken || null;
  const sysText = agent?.systemPrompt || '';
  const sysChars = sysText.length;
  const sysTokens = estimateTokensFromChars(sysChars, cpt);

  const buckets = {
    system: { count: 1, chars: sysChars, tokens: sysTokens },
    user: { count: 0, chars: 0, tokens: 0 },
    paste: { count: 0, chars: 0, tokens: 0 },
    media: { count: 0, chars: 0, tokens: 0 },
    assistant: { count: 0, chars: 0, tokens: 0 },
    bf_results: { count: 0, chars: 0, tokens: 0 },
    operator_tx: { count: 0, chars: 0, tokens: 0 },
  };

  const segments = [];
  (agent?.messages || []).forEach((m, idx) => {
    if (m._kind === 'media') {
      const mToks = Number(m._mediaTokens) || Number(m.content?.[0]?.tokens) || 0;
      const mLabel = String(m._mediaLabel || m.content?.[0]?.name || m._mediaKind || 'media attachment');
      buckets.media.count++;
      buckets.media.tokens += mToks;
      segments.push({
        index: idx + 1,
        role: m.role,
        kind: 'media',
        mediaKind: m._mediaKind || 'media',
        chars: 0,
        tokens: mToks,
        pinned: Boolean(m._pinned),
        preview: `[${mLabel}]`,
      });
      return;
    }
    const txt = Array.isArray(m.content)
      ? m.content.map((p) => (typeof p?.text === 'string' ? p.text : '')).filter(Boolean).join('\n')
      : '';
    const chars = txt.length;
    const extraMediaToks = Array.isArray(m.content)
      ? m.content.reduce(
          (acc, p) => acc + (p?.type === 'image' || p?.type === 'video' ? Number(p.tokens) || 0 : 0),
          0,
        )
      : 0;
    const tokens = estimateTokensFromChars(chars, cpt) + extraMediaToks;
    const head = chars > 240 ? txt.slice(0, 240) : txt;
    let kind = m.role === 'assistant' ? 'assistant' : 'user';
    if (m.role === 'user') {
      if (m._kind === 'paste' || /^\[paste\s*#\d+\]\r?\n/i.test(head)) {
        kind = 'paste';
      } else if (head.includes('```bf_results') || head.includes('[earlier bf_results compacted')) {
        kind = 'bf_results';
      } else if (head.includes('ran a `tx` script')) {
        kind = 'operator_tx';
      }
    }
    buckets[kind].count++;
    buckets[kind].chars += chars;
    buckets[kind].tokens += tokens;
    segments.push({
      index: idx + 1,
      role: m.role,
      kind,
      chars,
      tokens,
      pinned: Boolean(m._pinned),
      preview: head.replace(/\s+/g, ' ').trim().slice(0, 72),
    });
  });

  const totalChars = Object.values(buckets).reduce((s, b) => s + b.chars, 0);
  const rawBucketTokens = Object.values(buckets).reduce((s, b) => s + b.tokens, 0);
  const meter = summarizeSessionContextMeter(session);
  const totalTokens = Math.max(rawBucketTokens, meter.totalTokens);

  const windowTokens = meter.windowTokens;
  const usagePct = windowTokens > 0 ? +((totalTokens / windowTokens) * 100).toFixed(1) : 0;

  // Stored pastes (`Pastes` map if any)
  const pasteEntries = [];
  if (session.pastes?.items && session.pastes.items instanceof Map) {
    for (const [n, p] of session.pastes.items.entries()) {
      const txt = typeof p === 'string' ? p : p?.text || '';
      pasteEntries.push({
        id: n,
        lines: p?.lines || (txt ? txt.split(/\r?\n/).length : 0),
        tokens: estimateTokensFromChars(txt.length, cpt),
      });
    }
  }

  return {
    totalChars,
    totalTokens,
    windowTokens,
    usagePct,
    buckets,
    segments,
    largestSegments: [...segments].sort((a, b) => b.tokens - a.tokens).slice(0, 8),
    pastes: pasteEntries,
  };
}

export function formatContextBreakdown(session) {
  const rep = analyzeSessionContext(session);
  const barWidth = 24;
  const filled = Math.min(barWidth, Math.max(0, Math.round((rep.usagePct / 100) * barWidth)));
  const bar = '█'.repeat(filled) + '░'.repeat(barWidth - filled);

  const lines = [
    `Context Breakdown — [${bar}] ${rep.usagePct}% (~${rep.totalTokens.toLocaleString()} / ${rep.windowTokens.toLocaleString()} tok)`,
    '',
    '  Segment Type     Count      Tokens    Share',
    '  ───────────────  ─────  ──────────  ───────',
  ];

  for (const [name, b] of Object.entries(rep.buckets)) {
    const share = rep.totalTokens > 0 ? `${((b.tokens / rep.totalTokens) * 100).toFixed(1)}%` : '0.0%';
    lines.push(
      `  ${name.padEnd(15)}  ${String(b.count).padStart(5)}  ${b.tokens.toLocaleString().padStart(10)}  ${share.padStart(7)}`,
    );
  }

  if (rep.largestSegments.length > 0) {
    lines.push('', '  Largest Ledger Messages:');
    for (const s of rep.largestSegments.slice(0, 5)) {
      lines.push(
        `    #${String(s.index).padStart(2)} [${s.kind.padEnd(11)}] ${String(s.tokens).padStart(6)} tok  ${s.preview}`,
      );
    }
  }

  if (rep.pastes.length > 0) {
    lines.push(
      '',
      `  Stored Pastes (${rep.pastes.length} — run \`/context drop-pastes\` to clear paste buffer):`,
      ...rep.pastes.map((p) => `    paste#${p.id}: ${p.lines} lines (~${p.tokens} tok)`),
    );
  }

  lines.push('', '  Tip: run `/compact` to evict older `bf_results` payloads immediately.');
  return lines.join('\n');
}

/**
 * Pin or unpin a message segment (`1`-based index in `session.agent.messages`) so `compactMessagesInPlace`
 * protects it from eviction.
 */
export function pinContextSegment(session, indexOneBased, pinned = true) {
  const idx = Number(indexOneBased) - 1;
  const msgs = session?.agent?.messages;
  if (!Array.isArray(msgs) || idx < 0 || idx >= msgs.length) return false;
  msgs[idx]._pinned = Boolean(pinned);
  return true;
}

/**
 * Drop or compact a single message segment (`1`-based index in `session.agent.messages`) while
 * preserving strict user/assistant alternation (replaces content with a compact `[segment #N dropped]` stub
 * rather than leaving two consecutive same-role turns!).
 */
export function dropContextSegment(session, indexOneBased) {
  const idx = Number(indexOneBased) - 1;
  const msgs = session?.agent?.messages;
  if (!Array.isArray(msgs) || idx < 0 || idx >= msgs.length) return { ok: false, freedTokens: 0 };
  const m = msgs[idx];
  if (m._pinned) return { ok: false, reason: 'segment is pinned', freedTokens: 0 };
  const wasMedia = m._kind === 'media';
  const prevMediaTokens = wasMedia ? Number(m._mediaTokens) || 0 : 0;
  const oldTxt = m.content?.[0]?.text || '';
  const stub = `[segment #${idx + 1} (${wasMedia ? m._mediaKind || 'media' : m.role}) dropped by operator via /context]`;
  if (!wasMedia && oldTxt === stub) return { ok: false, reason: 'already dropped', freedTokens: 0 };
  const freedChars = Math.max(0, oldTxt.length - stub.length);
  if (wasMedia) {
    delete m._kind;
    delete m._mediaTokens;
    delete m._mediaBytes;
  }
  m.content = [{ type: 'text', text: stub }];
  session?.agent?.logEvent?.('segment-dropped', { index: idx, role: m.role });
  return {
    ok: true,
    freedChars,
    freedTokens: prevMediaTokens > 0 ? prevMediaTokens : estimateTokens('x'.repeat(freedChars)),
  };
}

/**
 * Trigger immediate manual compaction (`/compact [targetTokens]`), even below the 80% auto-compact ceiling!
 */
export function runManualCompact(session, targetCharsOverride = null) {
  const msgs = session.agent.messages;
  const sysChars = (session.agent.systemPrompt || '').length;
  const cpt = session.agent.tokenCalibration?.charsPerToken || null;
  const currentChars = sysChars + msgs.reduce((s, m) => s + (m.content?.[0]?.text?.length || 0), 0);
  if (msgs.length <= 4 || currentChars <= sysChars) {
    return { compacted: false, freedChars: 0, freedTokens: 0, evictedCount: 0, reason: 'fewer than 5 messages' };
  }
  const budget =
    targetCharsOverride && Number.isFinite(targetCharsOverride) && targetCharsOverride > 1000
      ? targetCharsOverride
      : Math.max(sysChars + 2000, Math.floor(currentChars * 0.55));
  const res = compactMessagesInPlace(msgs, budget, { systemChars: sysChars });
  return {
    ...res,
    freedTokens: estimateTokensFromChars(res.freedChars, cpt),
  };
}

/**
 * Walk recent session `transcript.jsonl` files on disk for per-turn `ttftMs`, `durationMs`, and `tok/s`.
 */
export function loadBafflePerfHistory(home, { sessions = 20, exceptDir = null } = {}) {
  const rows = [];
  for (const s of listBaffleSessions(home).slice(0, sessions)) {
    if (exceptDir && s.dir === exceptDir) continue;
    const tf = path.join(s.dir, 'transcript.jsonl');
    if (!fs.existsSync(tf)) continue;
    try {
      for (const line of fs.readFileSync(tf, 'utf8').split(/\r?\n/).filter(Boolean)) {
        const ev = JSON.parse(line);
        if (ev?.type !== 'assistant') continue;
        const usage = ev.usage || {};
        const out = typeof usage.out === 'number' ? usage.out : null;
        const ttftMs = typeof ev.ttftMs === 'number' ? ev.ttftMs : null;
        const durationMs = typeof ev.durationMs === 'number' ? ev.durationMs : null;
        const streamMs = durationMs != null ? Math.max(1, durationMs - (ttftMs || 0)) : null;
        const tps =
          typeof ev.tps === 'number'
            ? ev.tps
            : out != null && streamMs
              ? +(out / (streamMs / 1000)).toFixed(1)
              : null;
        rows.push({
          at: ev.ts || s.startedAt || '',
          provider: ev.provider || s.provider || 'unknown',
          model: ev.model || s.model || 'unknown',
          inTokens: usage.contextIn || usage.in || null,
          outTokens: out,
          ttftMs,
          durationMs,
          tps,
        });
      }
    } catch {
      /* skip corrupt transcript */
    }
  }
  return rows;
}

export function rollupBafflePerf(rows) {
  const groups = new Map();
  for (const r of rows) {
    const key = `${r.provider}/${r.model}`;
    let g = groups.get(key);
    if (!g) {
      g = {
        key,
        provider: r.provider,
        model: r.model,
        turns: 0,
        outTokens: 0,
        tpsValues: [],
        peakTps: 0,
        ttftSum: 0,
        ttftN: 0,
      };
      groups.set(key, g);
    }
    g.turns++;
    if (typeof r.outTokens === 'number') g.outTokens += r.outTokens;
    if (typeof r.tps === 'number' && r.tps > 0) {
      g.tpsValues.push(r.tps);
      if (r.tps > g.peakTps) g.peakTps = r.tps;
    }
    if (typeof r.ttftMs === 'number' && r.ttftMs >= 0) {
      g.ttftSum += r.ttftMs;
      g.ttftN++;
    }
  }
  return [...groups.values()]
    .map((g) => ({
      key: g.key,
      turns: g.turns,
      outTokens: g.outTokens,
      avgTps: g.tpsValues.length
        ? +(g.tpsValues.reduce((a, b) => a + b, 0) / g.tpsValues.length).toFixed(1)
        : 0,
      peakTps: +g.peakTps.toFixed(1),
      avgTtftMs: g.ttftN ? Math.round(g.ttftSum / g.ttftN) : null,
    }))
    .sort((a, b) => b.turns - a.turns || b.avgTps - a.avgTps);
}

export function formatTpsReport(session) {
  const liveTurns = session.agent?.perfTurns || [];
  const diskRows = loadBafflePerfHistory(session.cfg.home, { sessions: 20, exceptDir: session.dir });
  const allRollup = rollupBafflePerf([...liveTurns, ...diskRows]);

  const mSt = session.modalManager?.status?.() || null;
  const hw = mSt?.lastHw || null;
  const specLine =
    hw && hw.specAcceptRate != null
      ? `  Speculative Decode (${mSt.speculative || 'active'}): ` +
        `accept=${(hw.specAcceptRate * 100).toFixed(1)}% ` +
        `(${hw.specAcceptedTokens ?? 0}/${hw.specDraftTokens ?? 0} drafted across ${hw.specDraftSteps ?? 0} steps` +
        `${hw.specMeanAcceptLen != null ? ` · mean ${hw.specMeanAcceptLen} tok/target-pass` : ''}) · ` +
        `prefixHit=${hw.prefixHitPct ?? 0}% · kv=${hw.kvUsagePct ?? 0}%`
      : null;

  const lines = [
    `Throughput & Latency Telemetry (/tps) — Live Session (${liveTurns.length} turn${liveTurns.length === 1 ? '' : 's'})`,
    ...(specLine ? [specLine] : []),
  ];

  if (liveTurns.length > 0) {
    lines.push('', '  Turn  Model                               TTFT      Out Tok    tok/s');
    lines.push('  ────  ──────────────────────────────────  ────────  ─────────  ────────');
    for (const t of liveTurns.slice(-12)) {
      const mdl = `${t.provider}/${t.model}`.slice(0, 34).padEnd(34);
      const ttft = t.ttftMs != null ? `${t.ttftMs}ms` : '-';
      const out = t.outTokens != null ? String(t.outTokens) : '-';
      const tps = t.tps != null ? `${t.tps.toFixed(1)}` : '-';
      lines.push(
        `  ${String(t.turn).padStart(4)}  ${mdl}  ${ttft.padStart(8)}  ${out.padStart(9)}  ${tps.padStart(8)}`,
      );
    }
  } else {
    lines.push('  (no completed model turns in this session yet)');
  }

  if (allRollup.length > 0) {
    lines.push('', '  Historical Rollup Across Recent Sessions:');
    lines.push('  Provider / Model                        Turns   Avg TTFT   Avg tok/s   Peak tok/s');
    lines.push('  ──────────────────────────────────────  ─────   ────────   ─────────   ──────────');
    for (const g of allRollup.slice(0, 10)) {
      const k = g.key.slice(0, 38).padEnd(38);
      const ttft = g.avgTtftMs != null ? `${g.avgTtftMs}ms` : '-';
      lines.push(
        `  ${k}  ${String(g.turns).padStart(5)}   ${ttft.padStart(8)}   ${String(g.avgTps).padStart(9)}   ${String(g.peakTps).padStart(10)}`,
      );
    }
  }

  return lines.join('\n');
}

/**
 * Read back streamed `<think>` reasoning from `streams/turn-<N>.txt` (or `transcript.jsonl` fallback) for `/stream [n]`.
 */
export function readSessionThinkingStream(session, turnSpec = null) {
  const streamsDir = path.join(session.dir, 'streams');
  const totalTurns = session.agent?.stats?.turns || 0;
  let targetTurn = turnSpec ? Number(turnSpec) : totalTurns;
  if (!Number.isInteger(targetTurn) || targetTurn <= 0) targetTurn = totalTurns;

  if (targetTurn > 0 && fs.existsSync(streamsDir)) {
    const f = path.join(streamsDir, `turn-${targetTurn}.txt`);
    if (fs.existsSync(f)) {
      const raw = fs.readFileSync(f, 'utf8');
      const hydrated = session.sanitizer
        ? session.sanitizer.hydrate(raw, { includeVault: false })
        : raw;
      return { found: true, turn: targetTurn, source: 'streams', text: hydrated };
    }
  }

  // Fallback: scan `transcript.jsonl` for `thinkingTail`
  const tf = path.join(session.dir, 'transcript.jsonl');
  if (fs.existsSync(tf)) {
    const assistantTurns = fs
      .readFileSync(tf, 'utf8')
      .split(/\r?\n/)
      .filter(Boolean)
      .map((l) => {
        try {
          return JSON.parse(l);
        } catch {
          return null;
        }
      })
      .filter((e) => e?.type === 'assistant');

    const idx = targetTurn > 0 ? targetTurn - 1 : assistantTurns.length - 1;
    const picked = assistantTurns[idx];
    const storedThinking = picked?.thinking || picked?.thinkingTail || '';
    if (storedThinking) {
      const hydrated = session.sanitizer
        ? session.sanitizer.hydrate(storedThinking, { includeVault: false })
        : storedThinking;
      return {
        found: true,
        turn: idx + 1,
        source: picked?.thinking ? 'transcript' : 'transcript-tail',
        text: hydrated,
      };
    }
  }

  return { found: false, turn: targetTurn, text: '' };
}

export const PROVIDER_ENV_VARS = Object.freeze({
  anthropic: 'ANTHROPIC_API_KEY',
  openrouter: 'OPENROUTER_API_KEY',
  gemini: 'GEMINI_API_KEY',
  openai: 'OPENAI_API_KEY',
  grok: 'XAI_API_KEY',
});

/**
 * Save or update a provider API key in `~/.baffle/.env` (and live `session.cfg.keys`) for `/keys`.
 */
export function setProviderKeyInEnv(session, provider, apiKey) {
  const prov = String(provider || '').toLowerCase();
  const envVar = PROVIDER_ENV_VARS[prov];
  if (!envVar) {
    throw new Error(`Unknown provider "${provider}". Supported: ${Object.keys(PROVIDER_ENV_VARS).join(', ')}`);
  }
  const cleanKey = String(apiKey || '').trim();
  if (!cleanKey) throw new Error(`API key value required for ${prov}`);

  const envFile = path.join(session.cfg.home, '.env');
  fs.mkdirSync(session.cfg.home, { recursive: true });
  let lines = fs.existsSync(envFile) ? fs.readFileSync(envFile, 'utf8').split(/\r?\n/) : [];
  let replaced = false;
  lines = lines.map((ln) => {
    if (new RegExp(`^\\s*${envVar}\\s*=`).test(ln)) {
      replaced = true;
      return `${envVar}=${cleanKey}`;
    }
    return ln;
  });
  if (!replaced) lines.push(`${envVar}=${cleanKey}`);
  fs.writeFileSync(envFile, lines.filter((l, i, arr) => l !== '' || i < arr.length - 1).join('\n') + '\n', {
    mode: 0o600,
  });

  session.cfg.keys[prov] = cleanKey;
  return { provider: prov, envVar, envFile };
}

/**
 * List or switch named `.env.<profile>` configurations under `~/.baffle/` for `/env [name]`.
 */
export function listEnvProfiles(home) {
  if (!fs.existsSync(home)) return ['default'];
  const extra = fs
    .readdirSync(home)
    .filter((f) => f.startsWith('.env.') && f.length > 5)
    .map((f) => f.slice(5))
    .sort();
  return ['default', ...extra];
}

export function applyEnvProfile(session, profileName) {
  const clean = String(profileName || 'default').trim();
  const file =
    clean === 'default'
      ? path.join(session.cfg.home, '.env')
      : path.join(session.cfg.home, `.env.${clean}`);
  if (!fs.existsSync(file)) {
    throw new Error(
      `Env profile "${clean}" not found at ${file}. Available: ${listEnvProfiles(session.cfg.home).join(', ')}`,
    );
  }
  const parsed = dotenv.parse(fs.readFileSync(file, 'utf8'));
  for (const [prov, envVar] of Object.entries(PROVIDER_ENV_VARS)) {
    if (parsed[envVar]) session.cfg.keys[prov] = parsed[envVar];
  }
  const nextProv = (parsed.BAFFLE_PROVIDER || session.cfg.provider).toLowerCase();
  const nextModel = parsed.BAFFLE_MODEL || DEFAULT_MODELS[nextProv] || session.cfg.model;
  session.cfg.provider = nextProv;
  session.cfg.model = nextModel;
  session.cfg.envProfile = clean;
  if (
    parsed.BAFFLE_MAX_MODEL_LEN !== undefined ||
    parsed.BAFFLE_CONTEXT_LIMIT !== undefined ||
    parsed.DAVAI_CONTEXT_LIMIT !== undefined
  ) {
    const parsedMaxLen = parseMaxModelLen(
      parsed.BAFFLE_MAX_MODEL_LEN ?? parsed.BAFFLE_CONTEXT_LIMIT ?? parsed.DAVAI_CONTEXT_LIMIT,
    );
    session.cfg.maxModelLen = parsedMaxLen;
    if (parsedMaxLen && session.modalManager) {
      session.modalManager.configuredMaxModelLen = parsedMaxLen;
      if (!session.modalManager.isReady?.()) session.modalManager.maxModelLen = parsedMaxLen;
    }
  }
  if (parsed.BAFFLE_TX_TIMEOUT_MS !== undefined || parsed.DAVAI_TX_TIMEOUT_MS !== undefined) {
    const rawTxTimeout = Number(
      String(parsed.BAFFLE_TX_TIMEOUT_MS ?? parsed.DAVAI_TX_TIMEOUT_MS ?? 0)
        .trim()
        .replace(/_/g, ''),
    );
    if (Number.isFinite(rawTxTimeout) && rawTxTimeout > 0) {
      session.cfg.txTimeoutMs = Math.trunc(rawTxTimeout);
    }
  }

  const adapter = createProviderAdapter({
    provider: nextProv,
    model: nextModel,
    apiKey: session.cfg.keys[nextProv],
    baseURL: parsed.BAFFLE_BASE_URL || undefined,
    maxTokens: session.cfg?.maxTokens,
    streamTimeout: session.cfg?.streamTimeoutMs,
    liveCfg: session.cfg,
  });
  session.router.primary = adapter;
  return { profile: clean, file, provider: nextProv, model: nextModel };
}