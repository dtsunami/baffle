/**
 * Fish/Zsh-Grade Live Input Syntax Highlighting for Baffle TUI (`src/ui/highlight.js`).
 *
 * Pure ESM (`React.createElement` — zero JSX build step!), ported from `davai/src/ui/highlight.jsx`
 * and upgraded to highlight `@vault:<slug>` and `@sym:<ID>` security sentinels inline:
 *   - Shell mode (`$` / `sh <cmd>`): validates executables against `$PATH`/builtins (green=found, red=missing),
 *     colors pipes/redirections, flags, `$VAR`s, quotes, and underlines existing workspace file paths!
 *   - Slash commands (`/modal spawn ...`): validates command against `SLASH_COMMANDS` (cyan=valid, yellow=prefix, red=unknown).
 *   - Natural-language prompts: highlights `[[paste#N]]`, `` `code` ``, `@vault:*` (yellow bold), `@sym:*` (magenta bold),
 *     and `@path/to/file` (cyan bold + underline when path exists in sandbox).
 */
import React from 'react';
import { Box, Text } from 'ink';
import { colors, glyphs } from './theme.js';
import { COMMAND_WRAPPERS, isKnownShellCommand, pathExistsCached } from './shell-env.js';
import { knownSlashCommandNames } from './complete.js';

const h = React.createElement;

const SHELL_OPERATORS = ['&&', '||', '|&', '>>', '<<', '2>&1', '2>', '&>', '|', ';', '&', '>', '<', '(', ')'];

export function tokenizeShell(text, { sandbox, cwd, checkCommands = true } = {}) {
  const spans = [];
  const push = (start, end, style = {}) => {
    if (end > start) spans.push({ start, end, ...style });
  };

  let i = 0;
  let expectCommand = true;
  const n = text.length;

  while (i < n) {
    const ch = text[i];

    if (ch === '\n') {
      push(i, i + 1);
      expectCommand = true;
      i++;
      continue;
    }

    if (/\s/.test(ch)) {
      const start = i;
      while (i < n && text[i] !== '\n' && /\s/.test(text[i])) i++;
      push(start, i);
      continue;
    }

    if (ch === '#' && (i === 0 || /\s/.test(text[i - 1]))) {
      const start = i;
      while (i < n && text[i] !== '\n') i++;
      push(start, i, { color: colors.dim });
      continue;
    }

    const op = SHELL_OPERATORS.find((cand) => text.startsWith(cand, i));
    if (op) {
      push(i, i + op.length, { color: colors.op, bold: true });
      if (op === '|' || op === '|&' || op === '&&' || op === '||' || op === ';' || op === '&' || op === '(') {
        expectCommand = true;
      }
      i += op.length;
      continue;
    }

    if (ch === "'" || ch === '"' || ch === '`') {
      const quote = ch;
      const start = i;
      i++;
      let closed = false;
      while (i < n) {
        if (quote !== "'" && text[i] === '\\' && i + 1 < n) {
          i += 2;
          continue;
        }
        if (text[i] === quote) {
          i++;
          closed = true;
          break;
        }
        i++;
      }
      push(start, i, closed ? { color: colors.warn } : { color: colors.err, underline: true });
      expectCommand = false;
      continue;
    }

    const wordStart = i;
    while (i < n) {
      const c = text[i];
      if (c === '\\' && i + 1 < n) {
        i += 2;
        continue;
      }
      if (/\s/.test(c) || c === "'" || c === '"' || c === '`') break;
      if (SHELL_OPERATORS.some((cand) => text.startsWith(cand, i))) break;
      i++;
    }
    const wordEnd = i;
    const word = text.slice(wordStart, wordEnd);

    if (word.startsWith('@vault:')) {
      push(wordStart, wordEnd, { color: colors.warn, bold: true });
      expectCommand = false;
      continue;
    }
    if (word.startsWith('@sym:')) {
      push(wordStart, wordEnd, { color: colors.op, bold: true });
      expectCommand = false;
      continue;
    }

    const envAssign = expectCommand ? word.match(/^([A-Za-z_][A-Za-z0-9_]*)(=)(.*)$/) : null;
    if (envAssign) {
      const kEnd = wordStart + envAssign[1].length;
      const eqEnd = kEnd + 1;
      push(wordStart, kEnd, { color: colors.accent });
      push(kEnd, eqEnd, { color: colors.dim });
      push(eqEnd, wordEnd, { color: colors.warn });
      continue;
    }

    if (expectCommand) {
      if (word === 'sudo') {
        push(wordStart, wordEnd, { color: colors.warn, bold: true });
        continue;
      }
      if (COMMAND_WRAPPERS.has(word)) {
        push(wordStart, wordEnd, { color: colors.ok, bold: true });
        continue;
      }
      if (word.startsWith('-')) {
        push(wordStart, wordEnd, { color: colors.accent });
        continue;
      }
      const valid = !checkCommands || isKnownShellCommand(word, { sandbox, cwd });
      push(wordStart, wordEnd, valid ? { color: colors.ok, bold: true } : { color: colors.err });
      expectCommand = false;
      continue;
    }

    if (/^\$(?:\{[^}]*\}|[A-Za-z_?0-9][A-Za-z0-9_]*)$/.test(word) || /^%[A-Za-z_][A-Za-z0-9_]*%$/.test(word)) {
      push(wordStart, wordEnd, { color: colors.accent });
      continue;
    }

    if (/^--?[A-Za-z0-9][\w-]*(?:=.*)?$/.test(word)) {
      const eq = word.indexOf('=');
      if (eq !== -1) {
        const flagEnd = wordStart + eq;
        const val = word.slice(eq + 1);
        push(wordStart, flagEnd, { color: colors.accent });
        push(flagEnd, flagEnd + 1, { color: colors.dim });
        const valExists = looksLikePathToken(val) && pathExistsCached(val, { sandbox, cwd });
        push(flagEnd + 1, wordEnd, valExists ? { color: colors.warn, underline: true } : { color: colors.warn });
      } else {
        push(wordStart, wordEnd, { color: colors.accent });
      }
      continue;
    }

    if (looksLikePathToken(word) && pathExistsCached(word, { sandbox, cwd })) {
      push(wordStart, wordEnd, { underline: true });
      continue;
    }

    push(wordStart, wordEnd);
  }

  return spans;
}

function looksLikePathToken(word) {
  if (!word) return false;
  if (word.includes('/') || word.includes('\\') || word.startsWith('.')) return true;
  return /^[\w.-]+\.[A-Za-z0-9]{1,8}$/.test(word);
}

function tokenizeSlash(text, { sandbox, cwd } = {}) {
  const spans = [];
  const push = (start, end, style = {}) => {
    if (end > start) spans.push({ start, end, ...style });
  };

  const firstSpace = text.search(/\s/);
  const cmdEnd = firstSpace === -1 ? text.length : firstSpace;
  const cmdToken = text.slice(0, cmdEnd);
  const commands = knownSlashCommandNames();

  const exact = commands.includes(cmdToken);
  const partialMatch = !exact && firstSpace === -1 && commands.some((c) => c.startsWith(cmdToken));
  push(
    0,
    cmdEnd,
    exact
      ? { color: colors.accent, bold: true }
      : partialMatch
        ? { color: colors.warn }
        : { color: colors.err },
  );

  let i = cmdEnd;
  const n = text.length;
  while (i < n) {
    if (/\s/.test(text[i])) {
      const s = i;
      while (i < n && /\s/.test(text[i])) i++;
      push(s, i);
      continue;
    }
    const s = i;
    while (i < n && !/\s/.test(text[i])) i++;
    const w = text.slice(s, i);
    if (w.startsWith('@vault:')) {
      push(s, i, { color: colors.warn, bold: true });
    } else if (w.startsWith('@sym:')) {
      push(s, i, { color: colors.op, bold: true });
    } else if (w.startsWith('--')) {
      push(s, i, { color: colors.op });
    } else if (w.includes('=')) {
      const eq = w.indexOf('=');
      push(s, s + eq, { color: colors.accent });
      push(s + eq, s + eq + 1, { color: colors.dim });
      push(s + eq + 1, i, { color: colors.warn });
    } else if (looksLikePathToken(w) && pathExistsCached(w, { sandbox, cwd })) {
      push(s, i, { color: colors.accent, underline: true });
    } else {
      push(s, i, { color: colors.ok });
    }
  }
  return spans;
}

function tokenizePrompt(text, { sandbox, cwd } = {}) {
  const spans = [];
  const push = (start, end, style = {}) => {
    if (end > start) spans.push({ start, end, ...style });
  };

  const pattern =
    /(\[\[paste\s*#\d+(?::[^\]]*)?\]\]|\[paste\s*#\d+(?::[^\]]*)?\])|(`[^`\n]+`)|(@vault:[A-Za-z0-9_./-]+)|(@sym:[A-Za-z0-9_:-]+)|((?:^|(?<=\s))@\S+)/gi;
  let last = 0;
  for (const m of text.matchAll(pattern)) {
    const start = m.index;
    const full = m[0];
    const end = start + full.length;
    if (start > last) push(last, start);
    if (m[1]) {
      push(start, end, { color: colors.op });
    } else if (m[2]) {
      push(start, end, { color: colors.accent });
    } else if (m[3]) {
      push(start, end, { color: colors.warn, bold: true });
    } else if (m[4]) {
      push(start, end, { color: colors.op, bold: true });
    } else if (m[5]) {
      const ref = full.slice(1);
      const exists = pathExistsCached(ref, { sandbox, cwd });
      push(start, end, { color: colors.accent, bold: true, underline: exists });
    }
    last = end;
  }
  if (last < text.length) push(last, text.length);
  return spans;
}

function tokenizePathInput(text) {
  const slash = Math.max(text.lastIndexOf('/'), text.lastIndexOf('\\'));
  if (slash === -1) return text.length ? [{ start: 0, end: text.length, color: colors.accent }] : [];
  const spans = [{ start: 0, end: slash + 1, color: colors.dim }];
  if (slash + 1 < text.length) {
    spans.push({ start: slash + 1, end: text.length, color: colors.accent, bold: true });
  }
  return spans;
}

export function tokenizeInput(text, opts = {}) {
  if (!text) return [];
  const { mode = 'composer', shellMode = false, txMode = false, sandbox, cwd } = opts;

  if (mode === 'plain') return [{ start: 0, end: text.length }];
  if (mode === 'path') return tokenizePathInput(text);
  if (mode === 'shell' || shellMode) return tokenizeShell(text, { sandbox, cwd });
  if (txMode && !text.startsWith('/')) {
    return [{ start: 0, end: text.length, color: colors.accent }];
  }

  if (text === '$' || text.startsWith('$ ')) {
    const head = [{ start: 0, end: 1, color: colors.ok, bold: true }];
    if (text.length === 1) return head;
    const rest = tokenizeShell(text.slice(1), { sandbox, cwd }).map((s) => ({
      ...s,
      start: s.start + 1,
      end: s.end + 1,
    }));
    return [...head, ...rest];
  }

  if (text === 'sh' || text.startsWith('sh ')) {
    const head = [{ start: 0, end: 2, color: colors.warn, bold: true }];
    if (text.length === 2) return head;
    const rest = tokenizeShell(text.slice(2), { sandbox, cwd }).map((s) => ({
      ...s,
      start: s.start + 2,
      end: s.end + 2,
    }));
    return [...head, ...rest];
  }

  if (text === 'tx' || /^tx[\s\n]/.test(text)) {
    const head = [{ start: 0, end: 2, color: colors.op, bold: true }];
    if (text.length === 2) return head;
    return [...head, { start: 2, end: text.length, color: colors.accent }];
  }

  if (text.startsWith('/')) return tokenizeSlash(text, { sandbox, cwd });
  return tokenizePrompt(text, { sandbox, cwd });
}

function renderLineSpans(text, spans, lineStart, lineEnd, cursor, hideCursor) {
  const cursorInLine = !hideCursor && cursor >= lineStart && cursor <= lineEnd ? cursor : -1;

  const lineSpans = spans
    .filter((s) => s.end > lineStart && s.start < lineEnd)
    .map((s) => ({
      ...s,
      start: Math.max(s.start, lineStart),
      end: Math.min(s.end, lineEnd),
    }));

  const parts = [];
  let key = 0;

  for (const s of lineSpans) {
    const props = {
      ...(s.color ? { color: s.color } : {}),
      ...(s.bold ? { bold: true } : {}),
      ...(s.dim ? { dimColor: true } : {}),
      ...(s.underline ? { underline: true } : {}),
    };
    if (cursorInLine >= s.start && cursorInLine < s.end) {
      const code = text.charCodeAt(cursorInLine);
      const step = code >= 0xd800 && code <= 0xdbff && cursorInLine + 1 < s.end ? 2 : 1;
      const before = text.slice(s.start, cursorInLine);
      const at = text.slice(cursorInLine, cursorInLine + step);
      const after = text.slice(cursorInLine + step, s.end);
      if (before) parts.push(h(Text, { key: key++, ...props }, before));
      parts.push(h(Text, { key: key++, ...props, inverse: true }, at));
      if (after) parts.push(h(Text, { key: key++, ...props }, after));
    } else {
      parts.push(h(Text, { key: key++, ...props }, text.slice(s.start, s.end)));
    }
  }

  if (cursorInLine === lineEnd) {
    parts.push(h(Text, { key: key++, inverse: true }, ' '));
  }

  return parts;
}

/**
 * Mask secret arguments on inline sensitive slash commands with `•` (preserving string length 1:1
 * for cursor geometry) so accidental inline `/vault unlock <pass>` typing never leaks to screen capture.
 */
export function maskSensitiveInlineDisplay(value) {
  if (!value || !value.startsWith('/')) return value;
  const patterns = [
    /^(\/vault\s+unlock\s+)(?!phone(?:\s|$))([\s\S]+)$/i,
    /^(\/vault\s+set\s+\S+\s+)([\s\S]+)$/i,
    /^(\/modal\s+hf-token\s+)([\s\S]+)$/i,
    /^(\/keys?(?:\s+set)?\s+\S+\s+)([\s\S]+)$/i,
    /^(\/(?:2fa|totp)\s+add\s+\S+\s+)([\s\S]+)$/i,
    /^(\/sync\s+(?:ingest|import)\s+\S+\s+)([\s\S]+)$/i,
    /^(\/sync\s+(?:pickup|dropoff|fountain|dsss-tx|css-tx|dsss-rx|css-rx)(?:\s+--(?:keys|all))*\s+)(?!--)([\s\S]+)$/i,
  ];
  for (const re of patterns) {
    const m = re.exec(value);
    if (m) {
      return m[1] + m[2].replace(/[^\n]/g, '•');
    }
  }
  return value;
}

export function HighlightedInput({
  value,
  cursor = 0,
  hideCursor = false,
  mode = 'composer',
  shellMode = false,
  txMode = false,
  sandbox,
  cwd,
  prefix = null,
  continuationPrefix = `${glyphs.bullet} `,
}) {
  const displayValue = mode === 'composer' ? maskSensitiveInlineDisplay(value) : value;
  const spans = tokenizeInput(displayValue, { mode, shellMode, txMode, sandbox, cwd });

  if (!displayValue.includes('\n')) {
    return h(
      Box,
      {},
      prefix,
      h(Text, {}, ...renderLineSpans(displayValue, spans, 0, displayValue.length, cursor, hideCursor)),
    );
  }

  const lines = [];
  let pos = 0;
  for (const rawLine of displayValue.split('\n')) {
    lines.push({ start: pos, end: pos + rawLine.length });
    pos += rawLine.length + 1;
  }

  return h(
    Box,
    { flexDirection: 'column' },
    ...lines.map((ln, idx) =>
      h(
        Box,
        { key: idx },
        idx === 0 ? prefix : h(Text, { color: colors.dim }, continuationPrefix),
        h(Text, {}, ...renderLineSpans(displayValue, spans, ln.start, ln.end, cursor, hideCursor)),
      ),
    ),
  );
}