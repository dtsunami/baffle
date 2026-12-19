/**
 * Live Multi-Trunk KV-Forest CoT Tile Grid & 128-Thread Heatmap (`src/ui/BoostTilesPane.js`).
 *
 * Renders up to `B = 128` (`8 trunks × 16 leaves`) concurrent reasoning & CoW-verified streams in Ink:
 *   1. Compact 128-Thread Trunk-Grouped Heatmap Bar (`·` queued, `░` prefill, `◐` thinking, `▓` ops,
 *      `✓` CoW-verified, `✂` +48-tok plan-pruned, `✗` CoW-rejected) so all 128 slots fit in 1–2 lines.
 *   2. Responsive Multi-Column CoT Tile Matrix (`2..4` columns × `2..4` rows = `4..16` tiles/page) with
 *      `[` / `]` paging across all 128 leaves, showing each thread's trunk, `effort / temp / lens`,
 *      live `<think>` `[plan: ...]` tail, and live `StagedFS` verification cluster badge.
 *   3. Interactive `[1 / 2 / 3 / s]` Multi-Modal CoW Cluster Selector when distinct trunks split below
 *      the consensus threshold and operator arbitration (`--boost-select` / `/agentic boost ... --select`) is active.
 */
import React from 'react';
import { Box, Text, useInput } from 'ink';
import { sanitizeTerminalLine, truncateInline } from './TxPane.js';

const h = React.createElement;

const STATUS_META = {
  queued: { glyph: '·', color: 'gray', badge: 'WAIT' },
  prefill: { glyph: '░', color: 'yellow', badge: 'PREF' },
  thinking: { glyph: '◐', color: 'magenta', badge: '💭CoT' },
  ops: { glyph: '▓', color: 'cyan', badge: '⚡OPS' },
  verified: { glyph: '✓', color: 'green', badge: '✓CoW' },
  pruned: { glyph: '✂', color: 'yellow', badge: '✂CUT' },
  rejected: { glyph: '✗', color: 'red', badge: '✗REJ' },
};

/**
 * Create a fresh mutable/immutable state snapshot for a boost wave (`boost-wave-start`),
 * and apply incremental `boost-leaf-*` progress events cleanly.
 */
export function reduceBoostGridState(prev, ev) {
  if (!ev) return prev;
  if (ev.type === 'boost-wave-start') {
    const leaves = (ev.leaves || []).map((l, idx) => ({
      idx,
      cid: l.cid,
      trunkId: l.trunkId,
      trunkIndex: l.trunkIndex ?? 0,
      leafIndex: l.leafIndex ?? idx,
      tier: l.tier || '',
      lens: l.lens || '',
      enableThinking: Boolean(l.enableThinking),
      effort: String(l.effort ?? '0'),
      thinkBudget: Number(l.thinkBudget ?? 0),
      temperature: Number(l.temperature ?? 0.2),
      top_p: Number(l.top_p ?? 0.95),
      seed: l.seed ?? null,
      status: 'queued',
      thinkingChars: 0,
      textChars: 0,
      thinkingTail: '',
      textTail: '',
      reward: null,
      clusterRank: null,
      summary: '',
    }));
    return {
      active: true,
      budget: ev.budget || { zone: 'abundant', trunks: 1, leavesPerTrunk: leaves.length, totalStreams: leaves.length },
      trunks: ev.trunks || [],
      leaves,
      ttftMs: null,
      tokPerSec: 0,
      updatedAt: Date.now(),
    };
  }

  if (!prev || !Array.isArray(prev.leaves)) return prev;

  if (ev.type === 'boost-leaf-status') {
    const leaves = prev.leaves.map((l) => (l.cid === ev.cid ? { ...l, status: ev.status || l.status } : l));
    return { ...prev, leaves, updatedAt: Date.now() };
  }

  if (ev.type === 'boost-leaf-delta') {
    const leaves = prev.leaves.map((l) =>
      l.cid === ev.cid
        ? {
            ...l,
            status: ev.status || (ev.channel === 'thinking' ? 'thinking' : 'ops'),
            thinkingChars: ev.thinkingChars ?? l.thinkingChars,
            textChars: ev.textChars ?? l.textChars,
            thinkingTail: ev.thinkingTail ?? l.thinkingTail,
            textTail: ev.textTail ?? l.textTail,
          }
        : l,
    );
    return {
      ...prev,
      leaves,
      ttftMs: ev.ttftMs ?? prev.ttftMs,
      tokPerSec: ev.tokPerSec || prev.tokPerSec,
      updatedAt: Date.now(),
    };
  }

  if (ev.type === 'boost-leaf-pruned') {
    const leaves = prev.leaves.map((l) =>
      l.cid === ev.cid
        ? {
            ...l,
            status: 'pruned',
            summary: ev.reason || 'plan pruned',
          }
        : l,
    );
    return { ...prev, leaves, updatedAt: Date.now() };
  }

  if (ev.type === 'boost-leaf-verified') {
    const leaves = prev.leaves.map((l) =>
      l.cid === ev.cid
        ? {
            ...l,
            status: ev.valid ? 'verified' : 'rejected',
            reward: ev.reward ?? l.reward,
            clusterRank: ev.clusterRank ?? l.clusterRank,
            summary: ev.summary || l.summary,
            thinkingChars: ev.thinkingChars ?? l.thinkingChars,
            textChars: ev.textChars ?? l.textChars,
            thinkingTail: ev.thinkingTail ?? l.thinkingTail,
            textTail: ev.textTail ?? l.textTail,
          }
        : l,
    );
    return { ...prev, leaves, updatedAt: Date.now() };
  }

  if (ev.type === 'boost-stream') {
    return {
      ...prev,
      ttftMs: ev.ttftMs ?? prev.ttftMs,
      tokPerSec: ev.tokPerSec || prev.tokPerSec,
    };
  }

  return prev;
}

export function summarizeBoostGridCounts(grid) {
  const counts = { total: 0, queued: 0, prefill: 0, thinking: 0, ops: 0, verified: 0, pruned: 0, rejected: 0 };
  if (!grid?.leaves) return counts;
  counts.total = grid.leaves.length;
  for (const lf of grid.leaves) {
    const k = lf.status in counts ? lf.status : 'queued';
    counts[k]++;
  }
  return counts;
}

function shortTrunkTag(trunkId = '', idx = 0) {
  const map = {
    'full-episode': 'full',
    'clean-slate': 'clean',
    'epoch-window': 'epoch',
    'tx-architect': 'txArch',
    'surgical-minimal': 'surg',
    'adversarial-auditor': 'audit',
    'direct-executor': 'direct',
    'sentinel-guardian': 'sent',
    'schema-critic': 'schema',
  };
  if (trunkId.startsWith('cow-beam-')) return `beam${trunkId.slice(9)}`;
  return map[trunkId] || trunkId.slice(0, 6) || `T${idx}`;
}

function extractTileLines(leaf, maxWidth, maxLines = 3, hydrateFn = null) {
  const rawSrc =
    leaf.status === 'verified' || leaf.status === 'rejected' || leaf.status === 'pruned'
      ? [leaf.thinkingTail ? `💭 ${leaf.thinkingTail.split('\n').slice(-1)[0]}` : '', leaf.summary || leaf.textTail]
          .filter(Boolean)
          .join('\n')
      : leaf.status === 'ops' && leaf.textTail
        ? [leaf.thinkingTail ? `💭 ${leaf.thinkingTail.split('\n').slice(-1)[0]}` : '', leaf.textTail]
            .filter(Boolean)
            .join('\n')
        : leaf.thinkingTail || leaf.textTail || (leaf.enableThinking ? 'awaiting <think>…' : 'scout (:nocot)…');

  const hydrated = hydrateFn ? hydrateFn(rawSrc) : rawSrc;
  const lines = String(hydrated || '')
    .split(/\r?\n/)
    .map((ln) => sanitizeTerminalLine(ln).trim())
    .filter(Boolean)
    .slice(-maxLines);

  while (lines.length < maxLines) lines.push('');
  return lines.map((ln) => truncateInline(ln, Math.max(16, maxWidth)));
}

/**
 * Compact 128-slot trunk-grouped status strip (renders in both `App.js` and `ModalFlowPane.js`).
 */
export function BoostHeatmapBar({ grid }) {
  if (!grid?.leaves?.length) return null;
  const byTrunk = new Map();
  for (const lf of grid.leaves) {
    if (!byTrunk.has(lf.trunkId)) byTrunk.set(lf.trunkId, []);
    byTrunk.get(lf.trunkId).push(lf);
  }
  const groups = [...byTrunk.entries()];

  return h(
    Box,
    { flexWrap: 'wrap', columnGap: 1 },
    ...groups.map(([tid, list], tIdx) =>
      h(
        Text,
        { key: tid },
        h(Text, { color: 'gray' }, `${shortTrunkTag(tid, tIdx)}[`),
        ...list.map((lf) => {
          const meta = STATUS_META[lf.status] || STATUS_META.queued;
          return h(Text, { key: lf.cid, color: meta.color, bold: lf.status === 'verified' }, meta.glyph);
        }),
        h(Text, { color: 'gray' }, ']'),
      ),
    ),
  );
}

/**
 * Multi-Trunk CoT Tile Matrix (`BoostTilesPane`).
 */
export function BoostTilesPane({
  grid,
  columns = 120,
  page = 0,
  maxTilesPerPage = 8,
  compact = false,
  hydrateFn = null,
}) {
  if (!grid?.leaves?.length) return null;
  const counts = summarizeBoostGridCounts(grid);
  const colsCount = columns >= 156 ? 4 : columns >= 112 ? 3 : 2;
  const rowsPerPage = compact ? 1 : Math.max(1, Math.ceil(maxTilesPerPage / colsCount));
  const pageSize = colsCount * rowsPerPage;

  // Sort active/verified/thinking leaves first when `compact` (e.g. inside `ModalFlowPane`),
  // or keep deterministic trunk-interleaved order when paging interactively in `App.js`!
  let orderedLeaves = grid.leaves;
  if (compact) {
    const rank = { thinking: 0, ops: 1, verified: 2, prefill: 3, pruned: 4, rejected: 5, queued: 6 };
    orderedLeaves = [...grid.leaves].sort(
      (a, b) => (rank[a.status] ?? 9) - (rank[b.status] ?? 9) || b.thinkingChars + b.textChars - (a.thinkingChars + a.textChars),
    );
  }

  const totalPages = Math.max(1, Math.ceil(orderedLeaves.length / pageSize));
  const safePage = ((page % totalPages) + totalPages) % totalPages;
  const visible = orderedLeaves.slice(safePage * pageSize, safePage * pageSize + pageSize);
  const tileWidth = Math.max(28, Math.floor((columns - 4) / colsCount) - 1);
  const innerWidth = Math.max(18, tileWidth - 4);

  const tileRows = [];
  for (let i = 0; i < visible.length; i += colsCount) {
    tileRows.push(visible.slice(i, i + colsCount));
  }

  return h(
    Box,
    {
      flexDirection: 'column',
      borderStyle: 'round',
      borderColor: 'cyan',
      paddingX: 1,
      marginTop: compact ? 0 : 1,
    },
    h(
      Box,
      { justifyContent: 'space-between' },
      h(
        Text,
        { color: 'cyan', bold: true, wrap: 'truncate-end' },
        `🌲 KV-Forest CoT Tiles (${grid.trunks?.length || 1}T × ${Math.ceil(counts.total / Math.max(1, grid.trunks?.length || 1))}L = ${counts.total} threads · ${grid.budget?.zone || 'abundant'})`,
      ),
      h(
        Text,
        { color: 'white', wrap: 'truncate-end' },
        grid.ttftMs != null ? `TTFT ${grid.ttftMs}ms · ` : '',
        grid.tokPerSec > 0 ? h(Text, { color: 'cyan', bold: true }, `${grid.tokPerSec.toFixed(1)} tok/s · `) : '',
        h(Text, { color: 'green' }, `✓${counts.verified} `),
        h(Text, { color: 'magenta' }, `💭${counts.thinking} `),
        h(Text, { color: 'cyan' }, `⚡${counts.ops} `),
        counts.pruned > 0 ? h(Text, { color: 'yellow' }, `✂${counts.pruned} `) : null,
        counts.rejected > 0 ? h(Text, { color: 'red' }, `✗${counts.rejected} `) : null,
        !compact && totalPages > 1 ? h(Text, { color: 'gray' }, `pg ${safePage + 1}/${totalPages} ([ / ])`) : null,
      ),
    ),
    h(BoostHeatmapBar, { grid }),
    ...tileRows.map((rowLeaves, rIdx) =>
      h(
        Box,
        { key: `row-${rIdx}`, flexDirection: 'row', columnGap: 1 },
        ...rowLeaves.map((lf) => {
          const meta = STATUS_META[lf.status] || STATUS_META.queued;
          const badge =
            lf.status === 'verified' && lf.clusterRank
              ? `✓C${lf.clusterRank}`
              : meta.badge;
          const bodyLines = extractTileLines(lf, innerWidth, compact ? 2 : 3, hydrateFn);
          const headerLeft = `#${String(lf.idx + 1).padStart(2, '0')} ${shortTrunkTag(lf.trunkId, lf.trunkIndex)}`;
          const knobTag = `e${lf.effort} T${lf.temperature.toFixed(2)} ${lf.lens.slice(0, 9)}`;
          return h(
            Box,
            {
              key: lf.cid,
              width: tileWidth,
              flexDirection: 'column',
              borderStyle: 'single',
              borderColor: meta.color,
              paddingX: 1,
            },
            h(
              Box,
              { justifyContent: 'space-between' },
              h(Text, { bold: true, color: 'white', wrap: 'truncate-end' }, truncateInline(`${headerLeft} · ${knobTag}`, innerWidth - 6)),
              h(Text, { bold: true, color: meta.color }, badge),
            ),
            ...bodyLines.map((ln, li) =>
              h(
                Text,
                {
                  key: li,
                  color: ln.startsWith('💭') ? 'magenta' : lf.status === 'rejected' ? 'red' : lf.status === 'verified' ? 'green' : 'gray',
                  wrap: 'truncate-end',
                },
                ln || ' ',
              ),
            ),
          );
        }),
      ),
    ),
  );
}

/**
 * Interactive `[1 / 2 / 3 / s]` Operator Cluster Picker when verified CoW trunks disagree (`ds1214_agent.md` §5.1).
 */
export function BoostClusterChoiceGate({ request, onSelect }) {
  const clusters = request?.clusters || [];
  useInput((input, key) => {
    if (input === '1' && clusters[0]) onSelect({ clusterIndex: 0 });
    else if (input === '2' && clusters[1]) onSelect({ clusterIndex: 1 });
    else if (input === '3' && clusters[2]) onSelect({ clusterIndex: 2 });
    else if (input === 's' || input === 'S') onSelect({ action: 'synth' });
    else if (key.return && clusters[0]) onSelect({ clusterIndex: 0 });
  });

  return h(
    Box,
    { flexDirection: 'column', borderStyle: 'round', borderColor: 'cyan', paddingX: 1, marginTop: 1 },
    h(
      Text,
      { bold: true, color: 'cyan' },
      `🌲 Multi-Trunk CoW Split (${request.validCount}/${request.totalCount} verified · top consensus ${(Number(request.consensusRatio || 0) * 100).toFixed(0)}%)`,
    ),
    ...clusters.map((cl, idx) =>
      h(
        Text,
        { key: cl.diffHash, color: idx === 0 ? 'green' : 'white', wrap: 'truncate-end' },
        `  [${idx + 1}] ${cl.voteCount}/${request.validCount} votes (${cl.distinctTrunks} trunk(s): ${cl.trunks.join(', ')}) · score=${cl.score.toFixed(2)} — ${cl.summary}`,
      ),
    ),
    h(
      Text,
      { color: 'gray' },
      `Press [1..${clusters.length}] to commit verified CoW cluster · [s] run role="synth" arbiter · [Enter] commit #1`,
    ),
  );
}