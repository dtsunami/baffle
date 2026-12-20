/**
 * Interactive Fenced-Code Artifact Inspector, Clipboard Copy & Sandbox Saver (`src/ui/ArtifactPane.js`).
 *
 * Pure ESM (`React.createElement`), ported from `davai/src/ui/ArtifactPane.jsx` with sentinel-safe
 * hydration (`@sym:*` hydrated locally; `@vault:*` protected) and Tab-completed save paths.
 */
import React, { useState, useCallback } from 'react';
import { Box, Text, useInput } from 'ink';
import { colors, glyphs } from './theme.js';
import { suggestName } from '../context/artifacts.js';
import { useLineEditor } from './editor.js';
import { HighlightedInput } from './highlight.js';
import { completeInput } from './complete.js';

const h = React.createElement;

export function ArtifactPane({ session, onClose, onNotice }) {
  const items = session.artifacts?.items || [];
  const [cursor, setCursor] = useState(Math.max(0, items.length - 1));
  const [saving, setSaving] = useState(false);

  const safeIdx = Math.max(0, Math.min(cursor, Math.max(0, items.length - 1)));
  const current = items[safeIdx] || null;

  const completePath = useCallback(
    (val, cur) => completeInput(val, cur, session, { mode: 'path' }),
    [session],
  );

  const pathEditor = useLineEditor({
    initialValue: '',
    isActive: saving,
    multiline: false,
    enableHistory: false,
    complete: completePath,
    onSubmit: (dest) => {
      const clean = dest.trim();
      if (!clean || !current) {
        setSaving(false);
        return;
      }
      try {
        const r = session.artifacts.save(current.n, clean, session);
        onNotice?.(`${glyphs.ok} Saved artifact #${current.n} ${glyphs.arrow} ${r.path} (${r.bytes} bytes)`);
      } catch (err) {
        onNotice?.(`Save failed: ${err.message}`);
      }
      setSaving(false);
    },
    onEscape: () => setSaving(false),
  });

  useInput(
    (input, key) => {
      if (saving) return;
      if (key.escape || input === 'q' || (key.ctrl && input === 'a')) {
        onClose();
        return;
      }
      if (!items.length) return;
      if (key.upArrow) setCursor((c) => Math.max(0, c - 1));
      else if (key.downArrow) setCursor((c) => Math.min(items.length - 1, c + 1));
      else if (input === 'c' || key.return) {
        session.artifacts
          .copy(current.n, { sanitizer: session.sanitizer })
          .then(() =>
            onNotice?.(`${glyphs.ok} Copied artifact #${current.n} (${current.lang}, ${current.lines} lines) to clipboard`),
          )
          .catch((err) => onNotice?.(`Copy failed: ${err.message}`));
      } else if (input === 's') {
        const suggested = suggestName(current);
        pathEditor.setBuffer(suggested, suggested.length);
        setSaving(true);
      }
    },
    { isActive: !saving },
  );

  const previewText = current
    ? (session.sanitizer ? session.sanitizer.hydrate(current.text, { includeVault: false }) : current.text)
        .split('\n')
        .slice(0, 12)
    : [];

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
      h(Text, { bold: true, color: colors.accent }, `Artifacts (${items.length})`),
      current
        ? h(Text, { color: colors.dim }, `#${current.n} · ${current.lang} · ${current.lines} lines · ${current.bytes} B`)
        : null,
    ),
    items.length === 0
      ? h(
          Box,
          { marginY: 1 },
          h(Text, { color: colors.dim }, 'No code/config blocks emitted yet — every non-bf_ops fenced block is captured automatically.'),
        )
      : h(
          Box,
          { flexDirection: 'column', marginTop: 1 },
          ...items.slice(-8).map((it) => {
            const active = current && it.n === current.n;
            const first = (session.sanitizer
              ? session.sanitizer.hydrate(it.text, { includeVault: false })
              : it.text)
              .split('\n')[0]
              .slice(0, 56);
            return h(
              Box,
              { key: it.n },
              h(Text, { color: active ? colors.accent : colors.dim }, active ? `${glyphs.prompt} ` : '  '),
              h(Text, { bold: active }, `#${String(it.n).padEnd(3)} `),
              h(Text, { color: colors.op }, it.lang.padEnd(12)),
              h(Text, { color: colors.dim }, `${String(it.lines).padStart(4)}L  ${first}`),
            );
          }),
          current
            ? h(
                Box,
                {
                  flexDirection: 'column',
                  borderStyle: 'single',
                  borderColor: colors.dim,
                  paddingX: 1,
                  marginTop: 1,
                },
                ...previewText.map((ln, idx) =>
                  h(Text, { key: idx, color: 'white', wrap: 'truncate-end' }, ln || ' '),
                ),
                current.lines > 12
                  ? h(Text, { color: colors.dim }, `… (+${current.lines - 12} more lines)`)
                  : null,
              )
            : null,
        ),
    saving
      ? h(
          Box,
          { flexDirection: 'column', marginTop: 1 },
          h(HighlightedInput, {
            value: pathEditor.value,
            cursor: pathEditor.cursor,
            mode: 'path',
            sandbox: session.sandbox,
            prefix: h(Text, { color: colors.accent, bold: true }, 'save as: '),
          }),
          pathEditor.hint ? h(Text, { color: colors.dim }, `  ${pathEditor.hint}`) : null,
          h(Text, { color: colors.dim }, `Enter save ${glyphs.bullet} Tab complete path ${glyphs.bullet} Esc cancel`),
        )
      : h(
          Box,
          { marginTop: 1 },
          h(
            Text,
            { color: colors.dim },
            `↑/↓ select ${glyphs.bullet} [c / Enter] copy to clipboard ${glyphs.bullet} [s] save to file ${glyphs.bullet} Ctrl+A or Esc close`,
          ),
        ),
  );
}