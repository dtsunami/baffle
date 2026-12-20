/**
 * Live Collapsible `<think>` Stream Box (`src/ui/ThinkingBox.js`).
 *
 * Pure ESM (`React.createElement`), ported from `davai/src/ui/ThinkingBox.jsx` with local
 * `@sym:*` sentinel hydration (`@vault:*` never rendered!) and live `Ctrl+O` expand/collapse
 * + `Alt+A` KV-cached `act_now` hint.
 */
import React from 'react';
import { Box, Text } from 'ink';
import { colors, glyphs, formatTokens } from './theme.js';
import { estimateTokensFromChars } from '../session/perf_context.js';
import { formatThinkBudget } from './budgets.js';

const h = React.createElement;
const COLLAPSED_LINES = 6;
const EXPANDED_LINES = 24;
const MAX_RENDER_THINK_CHARS = 12_000;

export function ThinkingBox({
  text,
  expanded = false,
  visible = true,
  thinkBudget = null,
  sanitizer = null,
}) {
  if (!text) return null;
  const tokEst = formatTokens(estimateTokensFromChars(text.length));
  // Bound hydration and line-splitting to the trailing 12 KB window (counting earlier newlines in O(N)
  // charCode scan) so 80 KB+ deep-reasoning turns never stall the UI event loop.
  let skippedLines = 0;
  let windowText = text;
  if (text.length > MAX_RENDER_THINK_CHARS) {
    const cut = text.indexOf('\n', text.length - MAX_RENDER_THINK_CHARS);
    if (cut > 0) {
      for (let i = 0; i <= cut; i++) {
        if (text.charCodeAt(i) === 10) skippedLines++;
      }
      windowText = text.slice(cut + 1);
    }
  }
  const hydrated = sanitizer ? sanitizer.hydrate(windowText, { includeVault: false }) : windowText;
  const lines = hydrated.trimEnd().split('\n');
  const totalLines = skippedLines + lines.length;
  const budgetTag =
    thinkBudget !== null && thinkBudget !== undefined
      ? ` / ${formatThinkBudget(thinkBudget)}`
      : '';

  if (!visible) {
    return h(
      Box,
      { paddingX: 1, marginTop: 1 },
      h(
        Text,
        { color: colors.dim },
        `💭 thinking (~${tokEst}${budgetTag} tok, ${totalLines} lines hidden ${glyphs.bullet} Alt+A act now ${glyphs.bullet} /think show)`,
      ),
    );
  }

  const maxLines = expanded ? EXPANDED_LINES : COLLAPSED_LINES;
  const tail = lines.slice(-maxLines);
  const hidden = Math.max(0, totalLines - tail.length);

  return h(
    Box,
    {
      flexDirection: 'column',
      borderStyle: 'round',
      borderColor: colors.dim,
      paddingX: 1,
      marginTop: 1,
    },
    h(
      Box,
      { justifyContent: 'space-between' },
      h(
        Text,
        { color: colors.op },
        `💭 thinking `,
        h(
          Text,
          { color: colors.dim },
          `~${tokEst}${budgetTag} tok`,
          hidden > 0 ? ` ${glyphs.bullet} +${hidden} earlier lines` : '',
        ),
      ),
      h(
        Text,
        { color: colors.dim },
        `Alt+A act now ${glyphs.bullet} Alt+↑/↓ budget ${glyphs.bullet} Ctrl+O ${expanded ? 'collapse' : 'expand'}`,
      ),
    ),
    ...tail.map((line, i) =>
      h(Text, { key: i, color: colors.dim, wrap: 'truncate-end' }, line || ' '),
    ),
  );
}