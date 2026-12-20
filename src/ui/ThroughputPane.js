/**
 * Interactive Throughput, Per-Turn Tok/s Chart & Context-vs-Rate Trend Pane (`src/ui/ThroughputPane.js`).
 *
 * Pure ESM (`React.createElement`), ported from `davai/src/ui/ThroughputPane.jsx`:
 *   - View 1 (`Turn`): Multi-row Unicode chart distinguishing `<think>` vs visible `text` tok/s,
 *     slowdown troughs, `←/→` turn stepping, plus Modal Speculative Decode stats when present.
 *   - View 2 (`History` via `Tab`): Session phase accumulator (`model` / `ops` / `user-typing` / `user-idle`),
 *     per-model rollup (live + disk `transcript.jsonl`), and log-spaced context-vs-rate bars.
 */
import React, { useState, useEffect } from 'react';
import { Box, Text, useInput } from 'ink';
import { colors, formatTokens, glyphs } from './theme.js';
import {
  buildContextTrend,
  buildThroughputChart,
  byContextSeries,
  byModel,
} from './throughput.js';
import { loadBafflePerfHistory, rollupBafflePerf } from '../session/perf_context.js';

const h = React.createElement;

function fmtDur(ms) {
  const sec = Math.max(0, ms || 0) / 1000;
  if (sec < 60) return `${sec.toFixed(1)}s`;
  const m = Math.floor(sec / 60);
  const s = Math.round(sec % 60);
  return `${m}m ${String(s).padStart(2, '0')}s`;
}

function pad(s, n) {
  const t = String(s ?? '');
  return t.length > n ? t.slice(0, n - 1) + glyphs.ellipsis : t.padEnd(n);
}

function padStart(s, n) {
  return String(s ?? '').padStart(n);
}

function barStr(fraction, width) {
  const filled = Math.max(0, Math.min(width, Math.round((fraction || 0) * width)));
  return glyphs.barFull.repeat(filled) + glyphs.barEmpty.repeat(width - filled);
}

export function ThroughputPane({ session, width = 96, onClose }) {
  const tracker = session.throughput;
  const [tick, setTick] = useState(0);
  const [selectedIdx, setSelectedIdx] = useState(-1);
  const [view, setView] = useState('turn');
  const [disk, setDisk] = useState(null);

  useEffect(() => {
    const id = setInterval(() => setTick((n) => n + 1), 500);
    id.unref?.();
    return () => clearInterval(id);
  }, []);

  useEffect(() => {
    if (view !== 'history' || disk !== null) return;
    try {
      const rows = loadBafflePerfHistory(session.cfg.home, { sessions: 20, exceptDir: session.dir });
      setDisk(rows);
    } catch {
      setDisk([]);
    }
  }, [view, disk, session.cfg.home, session.dir]);

  useInput((input, key) => {
    if (key.escape || input === 'q' || (key.ctrl && input === 't')) {
      onClose();
      return;
    }
    if (key.tab || input === 'h') {
      setView((v) => (v === 'turn' ? 'history' : 'turn'));
      return;
    }
    if (view !== 'turn' || !tracker) return;
    const total = tracker.turns.length;
    if (!total) return;
    if (key.leftArrow) {
      setSelectedIdx((cur) => {
        const idx = cur < 0 ? total - 1 : cur;
        return Math.max(0, idx - 1);
      });
    } else if (key.rightArrow) {
      setSelectedIdx((cur) => {
        if (cur < 0) return -1;
        const next = cur + 1;
        return next >= total - 1 ? -1 : next;
      });
    }
  });

  void tick;

  if (view === 'history') {
    const live = tracker ? byModel(tracker.turns) : [];
    const past = disk ? rollupBafflePerf(disk) : [];
    const acc = tracker?.sessionSummary ? tracker.sessionSummary() : null;
    const modelWidth = Math.max(20, Math.min(36, width - 50));

    const rows = [
      ...live.map((g) => ({ ...g, source: 'now' })),
      ...past.map((g) => ({ ...g, peakTps: g.peakTps || 0, contextRange: null, source: 'disk' })),
    ];

    const ctxPoints = [
      ...(tracker ? byContextSeries(tracker.turns) : []),
      ...(disk || [])
        .filter((r) => r.inTokens && r.tps)
        .map((r) => ({ ctx: r.inTokens, tps: r.tps, model: r.model, provider: r.provider })),
    ];
    const trend = buildContextTrend(ctxPoints);
    const trendMax = Math.max(1, ...trend.map((b) => b.avgTps));

    return h(
      Box,
      {
        flexDirection: 'column',
        borderStyle: 'round',
        borderColor: colors.accent,
        paddingX: 1,
        marginTop: 1,
      },
      acc
        ? h(
            Box,
            { flexDirection: 'column', marginBottom: 1 },
            h(
              Box,
              { justifyContent: 'space-between' },
              h(Text, { bold: true, color: colors.accent }, 'Session Phase Accumulator'),
              h(Text, { color: colors.dim }, `${fmtDur(acc.elapsedMs)} total ${glyphs.bullet} state: ${acc.state}`),
            ),
            h(
              Box,
              {},
              h(Text, { color: colors.accent }, `model ${fmtDur(acc.totals.modelMs)}`),
              h(Text, { color: colors.dim }, ` ${glyphs.bullet} `),
              h(Text, { color: colors.op }, `ops ${fmtDur(acc.totals.opsMs)}`),
              h(Text, { color: colors.dim }, ` ${glyphs.bullet} `),
              h(Text, { color: colors.ok }, `user-typing ${fmtDur(acc.totals.userTypingMs)}`),
              h(Text, { color: colors.dim }, ` ${glyphs.bullet} `),
              h(Text, { color: colors.dim }, `user-idle ${fmtDur(acc.totals.userIdleMs)}`),
            ),
          )
        : null,
      h(
        Box,
        { justifyContent: 'space-between' },
        h(Text, { bold: true, color: colors.accent }, 'Throughput by Model (Live + Disk)'),
        h(
          Text,
          { color: colors.dim },
          `${live.reduce((n, g) => n + g.turns, 0)} turn(s) live ${glyphs.bullet} ${past.reduce((n, g) => n + g.turns, 0)} on disk`,
        ),
      ),
      h(
        Box,
        { marginTop: 1, flexDirection: 'column' },
        h(
          Box,
          {},
          h(Text, { color: colors.dim }, `${pad('provider/model', modelWidth)} `),
          h(Text, { color: colors.dim }, `${padStart('turns', 5)} `),
          h(Text, { color: colors.dim }, `${padStart('tok/s', 7)} `),
          h(Text, { color: colors.dim }, `${padStart('peak', 6)} `),
          h(Text, { color: colors.dim }, `${padStart('ttft', 7)} `),
          h(Text, { color: colors.dim }, padStart('src', 5)),
        ),
        rows.length === 0
          ? h(Text, { color: colors.dim }, 'No completed turns recorded yet.')
          : null,
        ...rows.slice(0, 12).map((g, i) =>
          h(
            Box,
            { key: `${g.key}-${g.source}-${i}` },
            h(Text, { color: g.source === 'now' ? colors.accent : undefined }, pad(g.key, modelWidth)),
            h(Text, { color: colors.dim }, ` ${padStart(g.turns, 5)} `),
            h(Text, { color: colors.ok }, ` ${padStart(Number(g.avgTps || 0).toFixed(1), 6)} `),
            h(Text, { color: colors.dim }, ` ${padStart(Number(g.peakTps || 0).toFixed(0), 5)} `),
            h(
              Text,
              { color: colors.dim },
              ` ${padStart(g.avgTtftMs != null ? `${Math.round(g.avgTtftMs)}ms` : '-', 6)} `,
            ),
            h(Text, { color: g.source === 'now' ? colors.ok : colors.dim }, padStart(g.source, 5)),
          ),
        ),
      ),
      h(
        Box,
        { marginTop: 1, flexDirection: 'column' },
        h(Text, { bold: true, color: colors.accent }, 'Throughput vs Context Window (Log-Spaced)'),
        trend.length === 0
          ? h(Text, { color: colors.dim }, 'Complete turns with billed usage to populate the context-vs-rate curve.')
          : h(
              Box,
              { flexDirection: 'column' },
              ...trend.map((b, i) =>
                h(
                  Box,
                  { key: i },
                  h(Text, { color: colors.dim }, pad(`${formatTokens(b.lo)}-${formatTokens(b.hi)}`, 12)),
                  h(Text, { color: b.sparse ? colors.warn : colors.ok }, barStr(b.avgTps / trendMax, 20)),
                  h(
                    Text,
                    { color: colors.dim },
                    ` ${b.avgTps.toFixed(1)} tok/s ${glyphs.bullet} n=${b.n}${b.sparse ? ' (thin)' : ''}`,
                  ),
                ),
              ),
            ),
      ),
      h(
        Box,
        { marginTop: 1 },
        h(Text, { color: colors.dim }, `Tab turn chart ${glyphs.bullet} Ctrl+T or Esc close`),
      ),
    );
  }

  const turns = tracker ? tracker.turns : [];
  const effIdx = selectedIdx < 0 ? turns.length - 1 : Math.min(selectedIdx, turns.length - 1);
  const snap = tracker ? tracker.snapshot(Date.now(), { turnIndex: effIdx }) : null;
  const chartWidth = Math.max(24, Math.min(72, width - 16));
  const chart = buildThroughputChart(snap?.buckets || [], { width: chartWidth, height: 8 });
  const hw = session.modalManager?.status?.()?.lastHw || null;

  return h(
    Box,
    {
      flexDirection: 'column',
      borderStyle: 'round',
      borderColor: colors.accent,
      paddingX: 1,
      marginTop: 1,
    },
    h(
      Box,
      { justifyContent: 'space-between' },
      h(
        Text,
        { bold: true, color: colors.accent },
        'Token Throughput ',
        snap?.turn
          ? h(
              Text,
              { color: colors.dim },
              `(turn #${snap.turn}${snap.model ? ` ${glyphs.bullet} ${snap.provider ? `${snap.provider}/` : ''}${snap.model}` : ''}${snap.active ? ' · LIVE' : ''})`,
            )
          : null,
      ),
      h(
        Text,
        { color: colors.dim },
        snap?.totalTokens
          ? `${snap.totalTokens} tok ${glyphs.bullet} ${(snap.durationMs / 1000).toFixed(1)}s` +
            (snap.ttftMs != null ? ` ${glyphs.bullet} ttft ${Math.round(snap.ttftMs)}ms` : '')
          : 'no turns yet',
      ),
    ),
    !snap || !snap.buckets.length
      ? h(
          Box,
          { marginY: 1 },
          h(Text, { color: colors.dim }, 'No streaming buckets recorded yet — send a prompt or press Tab for historical rollup.'),
        )
      : h(
          Box,
          { flexDirection: 'column', marginTop: 1 },
          h(
            Box,
            {},
            h(Text, { color: colors.dim }, 'now '),
            h(Text, { color: colors.ok, bold: true }, `${snap.currentTps.toFixed(1)} tok/s`),
            h(Text, { color: colors.dim }, `  ${glyphs.bullet}  avg `),
            h(Text, { color: colors.accent, bold: true }, `${snap.avgTps.toFixed(1)}`),
            h(Text, { color: colors.dim }, `  ${glyphs.bullet}  peak `),
            h(Text, { color: colors.ok }, `${snap.peakTps.toFixed(1)}`),
            h(Text, { color: colors.dim }, `  ${glyphs.bullet}  low `),
            h(
              Text,
              { color: snap.lowTps < snap.avgTps * 0.5 ? colors.warn : colors.dim },
              `${snap.lowTps.toFixed(1)}`,
            ),
          ),
          hw?.specAcceptRate != null
            ? h(
                Text,
                { color: colors.ok },
                `⚡ Modal Speculative Decode: accept ${(hw.specAcceptRate > 1 ? hw.specAcceptRate : hw.specAcceptRate * 100).toFixed(1)}% · mean ${hw.specMeanAcceptLen ?? '—'} tok/pass · prefix cache ${(hw.prefixHitPct ?? 0).toFixed(1)}%`,
              )
            : null,
          h(
            Box,
            { flexDirection: 'column', marginTop: 1 },
            ...chart.lines.map((row, rIdx) =>
              h(
                Box,
                { key: rIdx },
                h(Text, { color: colors.dim }, `${row.label} │`),
                h(
                  Text,
                  {},
                  ...row.cells.map((c, cIdx) => {
                    const color =
                      c.kind === 'low'
                        ? colors.warn
                        : c.kind === 'think'
                          ? colors.op
                          : c.kind === 'text'
                            ? colors.ok
                            : undefined;
                    return h(Text, { key: cIdx, color }, c.ch);
                  }),
                ),
              ),
            ),
            h(
              Box,
              {},
              h(Text, { color: colors.dim }, `      └${'─'.repeat(chart.lines[0]?.cells.length || 0)}`),
            ),
            h(
              Box,
              { justifyContent: 'space-between' },
              h(Text, { color: colors.dim }, '      0s'),
              h(
                Text,
                { color: colors.dim },
                h(Text, { color: colors.ok }, '█'),
                ' text  ',
                h(Text, { color: colors.op }, '█'),
                ' thinking  ',
                h(Text, { color: colors.warn }, '█'),
                ' slowdown',
              ),
              h(Text, { color: colors.dim }, `${chart.spanSec}s`),
            ),
          ),
        ),
    h(
      Box,
      { marginTop: 1 },
      h(
        Text,
        { color: colors.dim },
        turns.length > 1 ? `←/→ turn (${effIdx + 1}/${turns.length}) ${glyphs.bullet} ` : '',
        `Tab history & phase accumulator ${glyphs.bullet} Ctrl+T or Esc close`,
      ),
    ),
  );
}