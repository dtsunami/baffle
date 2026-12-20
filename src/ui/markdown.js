/**
 * Minimal ANSI Markdown + Code Fence Syntax Highlighter for Terminal Transcripts (`src/ui/markdown.js`).
 *
 * Ported from `davai/src/ui/markdown.js` using `cli-highlight` (already in `baffle/package.json`)
 * and upgraded to highlight inline `@sym:*` and `@vault:*` sentinels distinctly.
 */
import { highlight } from 'cli-highlight';

const BOLD = /\*\*([^*]+)\*\*/g;
const CODE = /`([^`\n]+)`/g;
const HEADING = /^(#{1,3})\s+(.+)$/;
const SENTINEL = /@(?:vault:[A-Za-z0-9_./-]+|sym:[A-Za-z0-9_:-]+)/g;

const esc = {
  bold: (s) => `\x1b[1m${s}\x1b[22m`,
  cyan: (s) => `\x1b[36m${s}\x1b[39m`,
  magenta: (s) => `\x1b[35m${s}\x1b[39m`,
  yellow: (s) => `\x1b[33m${s}\x1b[39m`,
  dim: (s) => `\x1b[2m${s}\x1b[22m`,
};

export function renderMarkdown(text) {
  const lines = String(text || '').split('\n');
  const out = [];
  let i = 0;

  while (i < lines.length) {
    const fence = lines[i].match(/^([ \t]*)(`{3,}|~{3,})[ \t]*([^\s`]*)[ \t]*$/);
    if (fence) {
      const [, indent, mark, lang] = fence;
      const closer = new RegExp(`^[ \\t]*${mark[0]}{${mark.length},}[ \\t]*$`);
      const body = [];
      i++;
      while (i < lines.length && !closer.test(lines[i])) {
        body.push(lines[i].startsWith(indent) ? lines[i].slice(indent.length) : lines[i]);
        i++;
      }
      if (i < lines.length) i++;
      out.push(renderCode(body.join('\n'), lang));
      continue;
    }

    const line = lines[i++];
    const h = line.match(HEADING);
    if (h) {
      out.push(esc.bold(esc.cyan(h[2])));
      continue;
    }
    out.push(inline(line));
  }

  return out.join('\n');
}

function renderCode(code, lang) {
  let body = code;
  if (lang && lang !== 'bf_ops' && lang !== 'da_ops') {
    try {
      body = highlight(code, { language: lang, ignoreIllegals: true });
    } catch {
      body = code;
    }
  }
  const header = lang ? esc.dim(`── ${lang} `) : esc.dim('── ');
  const indented = body
    .split('\n')
    .map((l) => `  ${l}`)
    .join('\n');
  return `${header}\n${indented}`;
}

function inline(line) {
  return line
    .replace(CODE, (_, c) => esc.cyan(c))
    .replace(BOLD, (_, b) => esc.bold(b))
    .replace(SENTINEL, (tok) => (tok.startsWith('@vault:') ? esc.yellow(tok) : esc.magenta(tok)));
}