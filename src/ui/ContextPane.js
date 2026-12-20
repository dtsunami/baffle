/**
 * Interactive Context Segment Manager (`src/ui/ContextPane.js`).
 *
 * Pure ESM (`React.createElement`), ported from `davai/src/ui/ContextPane.jsx`:
 *   - Visual context utilization bar & segment table (`system`, `user`, `assistant`, `bf_results`, `operator_tx`)
 *   - `↑/↓` select segment, `[p]` pin/unpin (protects from compaction!), `[d]` drop segment payload,
 *     `[c]` run manual compaction immediately, `[x]` drop stored multi-line paste buffer.
 */
import React, { useState } from 'react';
import { Box, Text, useInput } from 'ink';
import { bar, colors, formatTokens, glyphs, usageColor } from './theme.js';
import {
  analyzeSessionContext,
  dropContextSegment,
  pinContextSegment,
  runManualCompact,
} from '../session/perf_context.js';

const h = React.createElement;

export function ContextPane({ session, onClose, onNotice }) {
  const [cursor, setCursor] = useState(0);
  const [, bump] = useState(0);

  const rep = analyzeSessionContext(session);
  const rows = [
    {
      index: 0,
      kind: 'system',
      tokens: rep.buckets.system.tokens,
      pinned: true,
      preview: 'Baffle system prompt + bf_ops protocol + project grounding',
    },
    ...rep.segments.map((s) => ({
      ...s,
      preview: session.sanitizer
        ? session.sanitizer.hydrate(s.preview, { includeVault: false })
        : s.preview,
    })),
  ];

  const safeCursor = Math.max(0, Math.min(cursor, rows.length - 1));
  const curRow = rows[safeCursor];

  useInput((input, key) => {
    if (key.escape || input === 'q' || (key.ctrl && input === 'k')) {
      onClose();
      return;
    }
    if (key.upArrow) setCursor((c) => Math.max(0, c - 1));
    else if (key.downArrow) setCursor((c) => Math.min(rows.length - 1, c + 1));
    else if (input === 'p' && curRow && curRow.index > 0) {
      const nextPin = !curRow.pinned;
      pinContextSegment(session, curRow.index, nextPin);
      onNotice?.(`Segment #${curRow.index} ${nextPin ? 'pinned' : 'unpinned'}.`);
      bump((n) => n + 1);
    } else if (input === 'd' && curRow && curRow.index > 0) {
      const res = dropContextSegment(session, curRow.index);
      if (res.ok) {
        onNotice?.(`Dropped segment #${curRow.index} (freed ~${formatTokens(res.freedTokens)} tok).`);
      } else {
        onNotice?.(`Cannot drop segment #${curRow.index}: ${res.reason || 'protected'}`);
      }
      bump((n) => n + 1);
    } else if (input === 'c') {
      const res = runManualCompact(session);
      onNotice?.(
        res.compacted
          ? `Compacted ${res.evictedCount} segment(s), freed ~${formatTokens(res.freedTokens)} tok.`
          : `Nothing compacted (${res.reason || 'already lean'}).`,
      );
      bump((n) => n + 1);
    } else if (input === 'x' && session.pastes?.items?.size > 0) {
      const count = session.pastes.items.size;
      session.pastes.items.clear();
      onNotice?.(`Cleared ${count} stored paste(s) from paste buffer.`);
      bump((n) => n + 1);
    }
  });

  const pct = Math.min(100, Math.round(rep.usagePct || 0));
  const maxVisible = 14;
  const winStart = Math.max(0, Math.min(safeCursor - Math.floor(maxVisible / 2), Math.max(0, rows.length - maxVisible)));
  const visibleRows = rows.slice(winStart, winStart + maxVisible);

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
      h(Text, { bold: true, color: colors.accent }, 'Context Manager'),
      h(
        Text,
        {},
        h(Text, { color: usageColor(pct) }, bar(pct / 100, 18)),
        h(
          Text,
          { color: colors.dim },
          ` ${formatTokens(rep.totalTokens)} / ${formatTokens(rep.windowTokens)} tok (${pct}%)`,
        ),
      ),
    ),
    h(
      Box,
      { flexDirection: 'column', marginTop: 1 },
      ...visibleRows.map((r) => {
        const active = r.index === curRow?.index;
        return h(
          Box,
          { key: r.index },
          h(Text, { color: active ? colors.accent : colors.dim }, active ? `${glyphs.prompt} ` : '  '),
          h(Text, { color: colors.warn }, r.pinned ? `${glyphs.pin} ` : '  '),
          h(Text, { color: colors.dim }, `#${String(r.index).padEnd(3)} `),
          h(Text, { color: r.kind === 'bf_results' ? colors.op : colors.accent }, r.kind.padEnd(12)),
          h(Text, { color: colors.ok }, formatTokens(r.tokens).padStart(7)),
          h(Text, { color: colors.dim, wrap: 'truncate-end' }, `  ${r.preview}`),
        );
      }),
    ),
    rep.pastes.length > 0
      ? h(
          Box,
          { marginTop: 1 },
          h(
            Text,
            { color: colors.dim },
            `Stored pastes: ${rep.pastes.length} (${rep.pastes.map((p) => `#${p.id}:${p.lines}L`).join(', ')}) — press [x] to clear`,
          ),
        )
      : null,
    h(
      Box,
      { marginTop: 1 },
      h(
        Text,
        { color: colors.dim },
        `↑/↓ select ${glyphs.bullet} [p] pin/unpin ${glyphs.bullet} [d] drop payload ${glyphs.bullet} [c] compact ${glyphs.bullet} Ctrl+K or Esc close`,
      ),
    ),
  );
}