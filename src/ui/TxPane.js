/**
 * Interactive Sentinel-Safe Code Mode (`tx`) REPL Pane (`src/ui/TxPane.js`).
 *
 * Mirrors `davai/src/ui/TxPane.jsx` using pure ESM `React.createElement` (no JSX build step)
 * while enforcing Baffle's local hydration rules (`@sym:*` hydrated for operator display;
 * `@vault:*` NEVER rendered in plaintext).
 */
import React, { useState, useEffect } from 'react';
import { Box, Text, useInput } from 'ink';
import { useLineEditor } from './editor.js';

const h = React.createElement;

// eslint-disable-next-line no-control-regex
const ANSI_SEQ = /\u001b(?:\[[0-?]*[ -/]*[@-~]|\][^\u0007\u001b]*(?:\u0007|\u001b\\)|[@-Z\\-_])/g;
// eslint-disable-next-line no-control-regex
const CTRL_CHARS = /[\u0000-\u0008\u000b-\u001f\u007f-\u009f]/g;
const LONE_SURROGATE = /(?<![\ud800-\udbff])[\udc00-\udfff]|[\ud800-\udbff](?![\udc00-\udfff])/g;

/** Slice a UTF-16 string without splitting a surrogate pair at `max`. */
export function safeSlice(s, max) {
  if (max <= 0) return '';
  if (s.length <= max) return s;
  const code = s.charCodeAt(max - 1);
  const end = code >= 0xd800 && code <= 0xdbff ? max - 1 : max;
  return s.slice(0, Math.max(0, end));
}

export function sanitizeTerminalLine(s) {
  return String(s ?? '')
    .replace(ANSI_SEQ, '')
    .replace(/\r/g, '')
    .replace(/\t/g, '  ')
    .replace(CTRL_CHARS, '')
    .replace(LONE_SURROGATE, '?');
}

export function truncateInline(s, maxCols = 80) {
  const flat = sanitizeTerminalLine(String(s ?? '').replace(/[\r\n]+/g, ' '))
    .replace(/\s+/g, ' ')
    .trim();
  if (flat.length <= maxCols) return flat;
  const keep = Math.max(1, maxCols - 1);
  return `${safeSlice(flat, keep)}…`;
}

export function formatCount(n) {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`;
  if (n >= 1000) return `${(n / 1000).toFixed(1)}k`;
  return String(n);
}

/**
 * Bound a multi-line `tx` code/output string in BOTH line count and columns so
 * single-line 64KB JSON strings never wrap into hundreds of rows past `stdout.rows`.
 */
export function formatPreviewBlock(raw, { maxLines = 8, maxCols = 80 } = {}) {
  const str = String(raw ?? '').replace(/\r\n?/g, '\n');
  const rawLines = str.split('\n');
  const cols = Math.max(16, maxCols);
  let clippedCols = false;
  const lines = rawLines.slice(0, maxLines).map((line) => {
    const clean = sanitizeTerminalLine(line);
    if (clean.length <= cols) return clean;
    clippedCols = true;
    return `${safeSlice(clean, Math.max(1, cols - 1))}…`;
  });
  const hiddenLines = Math.max(0, rawLines.length - maxLines);
  return {
    lines,
    totalLines: rawLines.length,
    totalChars: str.length,
    hiddenLines,
    clippedCols,
    truncated: hiddenLines > 0 || clippedCols,
  };
}

function firstLine(s) {
  return String(s || '').replace(/\r\n?/g, '\n').trim().split('\n')[0] || '';
}

function renderPromptBuffer(value, cursor, editing) {
  const lines = String(value || '').split('\n');
  let pos = 0;
  return h(
    Box,
    { flexDirection: 'column' },
    ...lines.map((ln, idx) => {
      const start = pos;
      const end = pos + ln.length;
      pos = end + 1;
      const curHere = editing && cursor >= start && cursor <= end ? cursor - start : -1;
      const prefixEl =
        idx === 0
          ? h(Text, { color: editing ? 'magenta' : 'gray', bold: true }, 'tx❯ ')
          : h(Text, { color: 'gray' }, '  · ');
      if (curHere === -1) {
        return h(Box, { key: idx }, prefixEl, h(Text, {}, ln));
      }
      const code = ln.charCodeAt(curHere);
      const step = code >= 0xd800 && code <= 0xdbff && curHere + 1 < ln.length ? 2 : 1;
      const before = ln.slice(0, curHere);
      const at = curHere < ln.length ? ln.slice(curHere, curHere + step) : ' ';
      const after = curHere < ln.length ? ln.slice(curHere + step) : '';
      return h(
        Box,
        { key: idx },
        prefixEl,
        h(
          Text,
          {},
          before,
          h(Text, { inverse: true }, at),
          after,
        ),
      );
    }),
  );
}

export function TxPane({ session, width = 80, rows = 30, onClose, onSubmit }) {
  const { agent, cfg, sanitizer } = session;
  const hydrateSafe = (val) =>
    sanitizer && typeof val === 'string' ? sanitizer.hydrate(val, { includeVault: false }) : String(val ?? '');

  const snap = agent?.txSnapshot
    ? agent.txSnapshot()
    : { entries: [], queued: [], stateKeys: [], statePreview: {} };
  const entries = snap.entries || [];

  const [sel, setSel] = useState(() => Math.max(0, entries.length - 1));
  const [editing, setEditing] = useState(true);
  const [expanded, setExpanded] = useState(true);

  useEffect(() => {
    setSel(Math.max(0, entries.length - 1));
  }, [entries.length]);

  useEffect(() => {
    session._paneEditing = editing;
    return () => {
      session._paneEditing = false;
    };
  }, [session, editing]);

  const editor = useLineEditor({
    initialValue: '',
    isActive: editing,
    multiline: true,
    enableHistory: true,
    onSubmit: (code) => {
      const trimmed = code.trim();
      if (!trimmed) return;
      editor.pushHistory(trimmed);
      editor.setBuffer('', 0);
      onSubmit(`tx ${trimmed}`);
    },
    onEscape: () => {
      if (editor.value.length) editor.setBuffer('', 0);
      else onClose();
    },
    onEffect: (effect) => {
      if (effect.type === 'ctrl' && effect.key === 'c') {
        if (editor.value.length) editor.setBuffer('', 0);
        else onClose();
      }
    },
  });

  useInput(
    (input, key) => {
      if (key.tab) {
        setEditing((e) => !e);
        return;
      }
      if (!editing) {
        if (key.escape || input === 'q') return onClose();
        if (key.upArrow || input === 'k') return setSel((s) => Math.max(0, s - 1));
        if (key.downArrow || input === 'j') return setSel((s) => Math.min(entries.length - 1, s + 1));
        if (input === 'v' || key.return) return setExpanded((x) => !x);
        if (input === 'i') return setEditing(true);
      }
    },
    { isActive: true },
  );

  const paneWidth = Math.max(40, (width || 80) - 2);
  const innerCols = Math.max(24, paneWidth - 8);
  const current = entries[sel];
  const stateKeys = snap.stateKeys || [];

  // Budget dynamic rows so <TxPane> + status bar stays strictly <= stdout.rows.
  const fixedChrome = 19 + (snap.queued?.length ? 1 : 0);
  const spareRows = Math.max(5, (rows || 30) - fixedChrome);
  const maxEntries = Math.min(8, Math.max(2, Math.floor(spareRows * 0.35)));
  const maxCode = Math.min(8, Math.max(2, Math.floor(spareRows * 0.35)));
  const maxOut = Math.min(6, Math.max(1, spareRows - maxEntries - maxCode));

  const codePreview =
    expanded && current?.code
      ? formatPreviewBlock(hydrateSafe(current.code), { maxLines: maxCode, maxCols: innerCols - 2 })
      : null;
  const outPreview =
    expanded && current?.output !== undefined
      ? formatPreviewBlock(hydrateSafe(current.output), { maxLines: maxOut, maxCols: innerCols - 4 })
      : null;

  return h(
    Box,
    {
      flexDirection: 'column',
      borderStyle: 'round',
      borderColor: 'magenta',
      paddingX: 1,
      marginLeft: 1,
      marginTop: 1,
      width: paneWidth,
    },
    h(
      Text,
      { wrap: 'truncate-end' },
      h(Text, { bold: true, color: 'magenta' }, 'Code Mode REPL (tx)'),
      h(
        Text,
        { color: 'gray' },
        '  ',
        cfg?.codeMode ? 'llm + operator enabled' : 'operator active · llm tx off (--code-mode or /tx on)',
        agent?.busy ? ' · turn running (inputs queue for next boundary)' : '',
      ),
    ),
    h(
      Box,
      { marginTop: 1, flexDirection: 'column' },
      h(
        Text,
        { color: 'gray', wrap: 'truncate-end' },
        `state (${stateKeys.length} key${stateKeys.length === 1 ? '' : 's'}): `,
        stateKeys.length
          ? stateKeys
              .slice(0, 6)
              .map((k) => `${truncateInline(k, 18)}=${truncateInline(hydrateSafe(snap.statePreview[k]), 24)}`)
              .join(' · ') + (stateKeys.length > 6 ? ' …' : '')
          : '(empty — assign properties on `state` to persist across turns)',
      ),
      snap.queued?.length
        ? h(
            Text,
            { color: 'yellow', wrap: 'truncate-end' },
            `▲ ${snap.queued.length} operator tx snippet${snap.queued.length > 1 ? 's' : ''} queued for next turn boundary`,
          )
        : null,
    ),
    h(
      Box,
      { marginTop: 1, flexDirection: 'column' },
      !entries.length
        ? h(
            Text,
            { color: 'gray', wrap: 'truncate-end' },
            'No tx runs yet. Globals: read, exists, list, glob, grep, write, replace, remove, move, fileset, state, log, preview',
          )
        : entries.slice(-maxEntries).map((e) => {
            const idx = entries.indexOf(e);
            const active = !editing && idx === sel;
            const badge = e.origin === 'operator' ? 'you' : `llm${e.turn ? `#${e.turn}` : ''}`;
            const statusGlyph = e.ok ? '✓' : '✗';
            const statusColor = e.ok ? 'green' : 'red';
            const summary = e.ok
              ? `${e.changes?.length || 0} changed, ${e.opsCount || 0} fs ops`
              : truncateInline(hydrateSafe(e.error || 'failed'), 36);
            const descBudget = Math.max(16, innerCols - summary.length - badge.length - 14);
            return h(
              Text,
              { key: e.seq, wrap: 'truncate-end' },
              h(Text, { color: active ? 'cyan' : 'gray' }, `${active ? '❯' : ' '} #${e.seq} [${badge}] `),
              h(Text, { color: statusColor }, `${statusGlyph} `),
              h(
                Text,
                { color: active ? 'cyan' : undefined },
                truncateInline(hydrateSafe(e.description || firstLine(e.code)), descBudget),
              ),
              h(Text, { color: 'gray' }, `  ${summary}`),
            );
          }),
    ),
    expanded && current
      ? h(
          Box,
          {
            marginTop: 1,
            flexDirection: 'column',
            borderStyle: 'single',
            borderColor: 'gray',
            paddingX: 1,
          },
          h(
            Text,
            { color: 'magenta', wrap: 'truncate-end' },
            `#${current.seq} (${current.origin}) · `,
            current.ok
              ? `${current.changes?.length || 0} file(s) changed (${current.opsCount || 0} fs ops)`
              : `error: ${truncateInline(hydrateSafe(current.error), innerCols - 16)}`,
          ),
          ...(codePreview
            ? codePreview.lines.map((line, i) =>
                h(Text, { key: `c-${i}`, color: 'gray', wrap: 'truncate-end' }, `  ${line}`),
              )
            : []),
          codePreview?.hiddenLines
            ? h(Text, { color: 'gray', wrap: 'truncate-end' }, `  … +${codePreview.hiddenLines} more line(s)`)
            : null,
          current.logs?.length
            ? h(
                Text,
                { color: 'cyan', wrap: 'truncate-end' },
                `logs: ${truncateInline(hydrateSafe(current.logs.join(' | ')), Math.max(20, innerCols - 8))}`,
              )
            : null,
          ...(outPreview
            ? outPreview.lines.map((line, i) =>
                h(
                  Text,
                  { key: `o-${i}`, color: 'green', wrap: 'truncate-end' },
                  i === 0 ? `→ ${line}` : `  ${line}`,
                ),
              )
            : []),
          outPreview?.truncated
            ? h(
                Text,
                { color: 'gray', wrap: 'truncate-end' },
                `  … (${formatCount(outPreview.totalChars)} chars, ${outPreview.totalLines} line${outPreview.totalLines === 1 ? '' : 's'})`,
              )
            : null,
        )
      : null,
    h(
      Box,
      { marginTop: 1, flexDirection: 'column' },
      renderPromptBuffer(editor.value, editor.cursor, editing),
      h(
        Text,
        { color: 'gray', wrap: 'truncate-end' },
        editing
          ? 'enter run/queue · shift+enter newline · tab browse history · esc close'
          : '↑/↓ select · v toggle detail · tab/i focus prompt · esc/q close',
      ),
    ),
  );
}