/**
 * Live Streaming Throughput HUD (`src/ui/PerfHud.js`).
 *
 * Pure ESM (`React.createElement` — zero build step!), ported from `davai/src/ui/PerfHud.jsx`:
 *   - Animated spinner + active status (`thinking` / `streaming` / `running ops` / `compacting`)
 *   - Live `tok/s` (color-graded vs average), `avg`, `peak`, `TTFT`, and `▁▂▃▄▅▆▇█` sparkline
 *   - Elapsed wall-clock timer + active Modal speculative decoding badge
 *   - Context-aware hints (`Alt+A act now · Alt+↑/↓ think` during `<think>`, `Esc cancel` during text/ops)
 */
import React, { useState, useEffect } from 'react';
import { Box, Text } from 'ink';
import Spinner from 'ink-spinner';
import { colors, glyphs } from './theme.js';
import { renderSparkline } from './throughput.js';

const h = React.createElement;

export function PerfHud({
  tracker,
  busy,
  statusText = '',
  inThinking = false,
  specSnap = null,
}) {
  const [tick, setTick] = useState(0);

  useEffect(() => {
    if (!busy) return undefined;
    const id = setInterval(() => {
      tracker?.tick?.();
      setTick((n) => n + 1);
    }, 250);
    id.unref?.();
    return () => clearInterval(id);
  }, [busy, tracker]);

  void tick;
  const snap = tracker ? tracker.snapshot() : null;
  if (!busy && (!snap || !snap.totalTokens)) return null;

  const spark = snap ? renderSparkline(snap.series, { width: 16 }) : '';
  const elapsedSec = snap ? (snap.durationMs / 1000).toFixed(1) : '0.0';

  if (busy) {
    const hasStream = Boolean(snap && snap.totalTokens > 0);
    const rateColor =
      snap && snap.avgTps > 15 && snap.currentTps < snap.avgTps * 0.5
        ? colors.warn
        : colors.ok;

    return h(
      Box,
      { justifyContent: 'space-between', paddingX: 1, marginTop: 1 },
      h(
        Box,
        {},
        h(Text, { color: colors.accent }, h(Spinner, { type: 'dots' }), ' '),
        h(Text, { color: colors.dim }, statusText || 'working'),
        hasStream
          ? h(
              Text,
              {},
              h(Text, { color: colors.dim }, ` ${glyphs.bullet} `),
              h(Text, { color: rateColor, bold: true }, `${snap.currentTps.toFixed(1)} tok/s`),
              h(Text, { color: colors.dim }, ` avg ${snap.avgTps.toFixed(1)}`),
              snap.peakTps > 0
                ? h(Text, { color: colors.dim }, ` peak ${snap.peakTps.toFixed(0)}`)
                : null,
              snap.ttftMs != null
                ? h(Text, { color: colors.dim }, ` ${glyphs.bullet} ttft ${(snap.ttftMs / 1000).toFixed(2)}s`)
                : null,
              spark ? h(Text, { color: colors.accent }, `  ${spark}`) : null,
            )
          : null,
        specSnap?.specAcceptRate != null
          ? h(
              Text,
              { color: colors.ok },
              ` ${glyphs.bullet} ⚡spec ${(specSnap.specAcceptRate > 1 ? specSnap.specAcceptRate : specSnap.specAcceptRate * 100).toFixed(0)}%`,
            )
          : null,
      ),
      h(
        Text,
        { color: colors.dim },
        `${elapsedSec}s ${glyphs.bullet} `,
        inThinking ? `Alt+A act now ${glyphs.bullet} Alt+↑/↓ think ${glyphs.bullet} ` : '',
        'Esc cancel',
      ),
    );
  }

  return h(
    Box,
    { justifyContent: 'space-between', paddingX: 1 },
    h(
      Text,
      { color: colors.dim },
      `last turn #${snap.turn}: `,
      h(Text, { color: colors.ok }, `${snap.avgTps.toFixed(1)} tok/s`),
      snap.peakTps > 0 ? ` (peak ${snap.peakTps.toFixed(0)}` : '',
      snap.peakTps > 0 && snap.lowTps > 0 ? `, low ${snap.lowTps.toFixed(0)})` : snap.peakTps > 0 ? ')' : '',
      ` ${glyphs.bullet} ${snap.totalTokens} tok in ${elapsedSec}s`,
      snap.ttftMs != null ? ` ${glyphs.bullet} ttft ${(snap.ttftMs / 1000).toFixed(2)}s` : '',
      spark ? h(Text, { color: colors.dim }, `  ${spark}`) : null,
    ),
    h(Text, { color: colors.dim }, 'Ctrl+T or /tps plot'),
  );
}