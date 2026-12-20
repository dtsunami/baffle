/**
 * `baffle` TUI Palette, Glyphs & Progress Bars (`src/ui/theme.js`).
 *
 * Ported from `davai/src/ui/theme.js` — ANSI-safe, UTF-8 / ConHost-adaptive,
 * with security-sentinel accents (`vault`, `sentinel`, `tx`, `shield`).
 */
export const colors = {
  accent: 'cyan',
  ok: 'green',
  warn: 'yellow',
  err: 'red',
  dim: 'gray',
  op: 'magenta',
  tx: 'magenta',
  user: 'cyan',
  shield: 'blue',
};

const modern = Boolean(
  process.env.WT_SESSION ||
    process.env.TERM_PROGRAM ||
    process.env.COLORTERM ||
    /utf-?8/i.test(process.env.LANG || process.env.LC_ALL || ''),
);

export const glyphs = modern
  ? {
      prompt: '❯',
      shellPrompt: '$',
      bullet: '·',
      ok: '✓',
      err: '✗',
      warn: '▲',
      arrow: '→',
      barFull: '█',
      barEmpty: '░',
      pin: '◆',
      ellipsis: '…',
    }
  : {
      prompt: '>',
      shellPrompt: '$',
      bullet: '*',
      ok: '+',
      err: 'x',
      warn: '!',
      arrow: '->',
      barFull: '#',
      barEmpty: '-',
      pin: '*',
      ellipsis: '...',
    };

export function bar(ratio, width = 12) {
  const clamped = Math.max(0, Math.min(1, ratio || 0));
  const full = Math.round(clamped * width);
  return glyphs.barFull.repeat(full) + glyphs.barEmpty.repeat(Math.max(0, width - full));
}

export function usageColor(pct) {
  if (pct >= 80) return colors.err;
  if (pct >= 60) return colors.warn;
  return colors.ok;
}

export function formatTokens(n) {
  const v = Number(n || 0);
  if (v >= 1_000_000) return `${(v / 1_000_000).toFixed(2).replace(/\.?0+$/, '')}M`;
  if (v >= 10_000) return `${Math.round(v / 1000)}k`;
  if (v >= 1000) return `${(v / 1000).toFixed(1)}k`;
  return `${Math.round(v)}`;
}