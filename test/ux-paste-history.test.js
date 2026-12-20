/**
 * Regression suite for UX features ported from `davai`:
 *   - Numbered paste store (`src/context/pastes.js`)
 *   - Persistent prompt history (`src/session/history.js`)
 *   - Shell-grade line editor (`src/ui/editor.js`)
 */
import { describe, it, expect, beforeEach } from 'vitest';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

import { Pastes, looksLikePaste } from '../src/context/pastes.js';
import { PromptHistory } from '../src/session/history.js';
import {
  tokenizeRawInput,
  applyEditorEvent,
  createEditorState,
  wordLeft,
  wordRight,
  lineBounds,
  prevCharIndex,
  nextCharIndex,
} from '../src/ui/editor.js';
import { completeSlashCommand } from '../src/ui/App.js';

// ── Paste store ──────────────────────────────────────────────────────────────

describe('Pastes (numbered paste store)', () => {
  let pastes;
  beforeEach(() => {
    pastes = new Pastes();
  });

  it('detects multi-line pastes including bare-CR Windows bursts', () => {
    expect(looksLikePaste('single line')).toBe(false);
    expect(looksLikePaste('line1\nline2')).toBe(true);
    expect(looksLikePaste('line1\rline2')).toBe(true); // Windows ConHost bare CR
    expect(looksLikePaste('line1\r\nline2')).toBe(true);
    expect(looksLikePaste('')).toBe(false);
    expect(looksLikePaste('a')).toBe(false);
  });

  it('captures multi-line pastes as numbered placeholders and expands them', () => {
    const cap = pastes.capture('error: foo\n  at bar (baz.js:1:1)\n  at qux');
    expect(cap).not.toBeNull();
    expect(cap.n).toBe(1);
    expect(cap.placeholder).toBe('[[paste#1: 3 lines]]');

    const cap2 = pastes.capture('line A\r\nline B');
    expect(cap2.n).toBe(2);
    expect(cap2.placeholder).toBe('[[paste#2: 2 lines]]');

    // Expand a prompt referencing both pastes.
    const { text, referenced } = pastes.expand('please fix [[paste#1: 3 lines]] and [[paste#2: 2 lines]]');
    expect(referenced).toHaveLength(2);
    expect(referenced[0].n).toBe(1);
    expect(referenced[1].n).toBe(2);
    expect(text).toContain('[paste#1]');
    expect(text).toContain('[paste#2]');
    expect(text).not.toContain('[[paste#');
  });

  it('returns null for single-line pastes (insert literally)', () => {
    expect(pastes.capture('just one line')).toBeNull();
    expect(pastes.capture('trailing newline\n')).toBeNull();
  });

  it('leaves unknown paste ids visible rather than dropping them', () => {
    const { text, referenced } = pastes.expand('ref [[paste#99: 1 line]] here');
    expect(referenced).toHaveLength(0);
    expect(text).toBe('ref [[paste#99: 1 line]] here');
  });
});

// ── Prompt history ───────────────────────────────────────────────────────────

describe('PromptHistory (persistent JSONL)', () => {
  let tmp;
  beforeEach(() => {
    tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'baffle-hist-'));
  });

  it('records prompts, collapses consecutive duplicates, and persists across instances', () => {
    const h1 = new PromptHistory({ home: tmp, cwd: '/work' });
    h1.add('first prompt');
    h1.add('second prompt');
    h1.add('second prompt'); // duplicate — collapsed
    expect(h1.length).toBe(2);

    // New instance reads back from disk.
    const h2 = new PromptHistory({ home: tmp, cwd: '/work' });
    expect(h2.length).toBe(2);
    expect(h2.all()).toEqual(['first prompt', 'second prompt']);
  });

  it('supports recent() with 1-based indices and at() with negative indexing', () => {
    const h = new PromptHistory({ home: tmp });
    ['a', 'b', 'c', 'd', 'e'].forEach((t) => h.add(t));
    const rec = h.recent(3);
    expect(rec.map((r) => r.text)).toEqual(['c', 'd', 'e']);
    expect(rec.map((r) => r.n)).toEqual([3, 4, 5]);
    expect(h.at(1)).toBe('a');
    expect(h.at(-1)).toBe('e');
    expect(h.at(-5)).toBe('a');
    expect(h.at(99)).toBeNull();
  });

  it('enforces the entry limit', () => {
    const h = new PromptHistory({ home: tmp, limit: 3 });
    ['a', 'b', 'c', 'd', 'e'].forEach((t) => h.add(t));
    expect(h.length).toBe(3);
    expect(h.all()).toEqual(['c', 'd', 'e']);
  });

  it('ignores empty/whitespace prompts', () => {
    const h = new PromptHistory({ home: tmp });
    expect(h.add('')).toBeNull();
    expect(h.add('   ')).toBeNull();
    expect(h.length).toBe(0);
  });
});

// ── Line editor: tokenization ────────────────────────────────────────────────

describe('editor tokenizeRawInput', () => {
  it('parses bracketed paste', () => {
    const evs = tokenizeRawInput('\x1b[200~line1\nline2\x1b[201~');
    expect(evs).toEqual([{ type: 'paste', text: 'line1\nline2', bracketed: true }]);
  });

  it('parses unbracketed multi-line paste', () => {
    const evs = tokenizeRawInput('line1\nline2');
    expect(evs).toEqual([{ type: 'paste', text: 'line1\nline2', bracketed: false }]);
  });

  it('parses arrow keys, enter, backspace, and ctrl chords', () => {
    expect(tokenizeRawInput('\x1b[D')).toEqual([{ type: 'left' }]);
    expect(tokenizeRawInput('\x1b[C')).toEqual([{ type: 'right' }]);
    expect(tokenizeRawInput('\x1b[A')).toEqual([{ type: 'up', ctrl: false }]);
    expect(tokenizeRawInput('\x1b[B')).toEqual([{ type: 'down', ctrl: false }]);
    expect(tokenizeRawInput('\r')).toEqual([{ type: 'enter' }]);
    expect(tokenizeRawInput('\x7f')).toEqual([{ type: 'backspace' }]);
    expect(tokenizeRawInput('\x03')).toEqual([{ type: 'ctrl', key: 'c' }]);
    expect(tokenizeRawInput('\x17')).toEqual([{ type: 'killWordBack' }]); // Ctrl+W
    expect(tokenizeRawInput('\x1b[1;5D')).toEqual([{ type: 'wordLeft' }]); // Ctrl+Left
  });

  it('parses text runs and mixed input', () => {
    const evs = tokenizeRawInput('hel\x1b[Dlo');
    expect(evs).toEqual([
      { type: 'text', text: 'hel' },
      { type: 'left' },
      { type: 'text', text: 'lo' },
    ]);
  });
});

// ── Line editor: event reducer ───────────────────────────────────────────────

describe('editor applyEditorEvent', () => {
  it('inserts text at cursor and tracks undo', () => {
    let s = createEditorState('', []);
    s = applyEditorEvent(s, { type: 'text', text: 'hello' }, {}).state;
    expect(s.value).toBe('hello');
    expect(s.cursor).toBe(5);
    s = applyEditorEvent(s, { type: 'undo' }, {}).state;
    expect(s.value).toBe('');
  });

  it('navigates history with up/down arrows (prefix-aware)', () => {
    let s = createEditorState('', ['alpha', 'beta', 'alpha gamma']);
    s = applyEditorEvent(s, { type: 'up' }, { enableHistory: true }).state;
    expect(s.value).toBe('alpha gamma');
    s = applyEditorEvent(s, { type: 'up' }, { enableHistory: true }).state;
    expect(s.value).toBe('beta');
    s = applyEditorEvent(s, { type: 'up' }, { enableHistory: true }).state;
    expect(s.value).toBe('alpha');
    s = applyEditorEvent(s, { type: 'down' }, { enableHistory: true }).state;
    expect(s.value).toBe('beta');
    s = applyEditorEvent(s, { type: 'down' }, { enableHistory: true }).state;
    expect(s.value).toBe('alpha gamma');
    s = applyEditorEvent(s, { type: 'down' }, { enableHistory: true }).state;
    expect(s.value).toBe(''); // back to draft (empty)
    expect(s.histIndex).toBe(-1);
  });

  it('reverse incremental search (ctrl+r) finds and navigates matches', () => {
    let s = createEditorState('', ['foo bar', 'baz qux', 'foo baz']);
    s = applyEditorEvent(s, { type: 'ctrl', key: 'r' }, { enableSearch: true, enableHistory: true }).state;
    expect(s.search).not.toBeNull();
    expect(s.value).toBe('foo baz'); // most recent match for empty query

    s = applyEditorEvent(s, { type: 'text', text: 'foo' }, { enableSearch: true, enableHistory: true }).state;
    expect(s.value).toBe('foo baz');

    s = applyEditorEvent(s, { type: 'ctrl', key: 'r' }, { enableSearch: true, enableHistory: true }).state;
    expect(s.value).toBe('foo bar'); // older match

    s = applyEditorEvent(s, { type: 'escape' }, { enableSearch: true, enableHistory: true }).state;
    expect(s.search).toBeNull();
  });

  it('kill ring: ctrl+w kills word, ctrl+y yanks', () => {
    let s = createEditorState('hello world foo', []);
    s.cursor = s.value.length; // end of buffer
    s = applyEditorEvent(s, { type: 'killWordBack' }, {}).state;
    expect(s.value).toBe('hello world '); // trailing space remains
    expect(s.killRing).toBe('foo');
    s = applyEditorEvent(s, { type: 'ctrl', key: 'y' }, {}).state;
    expect(s.value).toBe('hello world foo');
  });

  it('multiline: up/down navigate lines before history', () => {
    let s = createEditorState('line1\nline2\nline3', ['hist']);
    s.cursor = s.value.length; // end of line3
    s = applyEditorEvent(s, { type: 'up' }, { multiline: true, enableHistory: true }).state;
    expect(s.cursor).toBe(11); // end of line2 (col 5 preserved: line2 starts at 6, end 11)
    s = applyEditorEvent(s, { type: 'up' }, { multiline: true, enableHistory: true }).state;
    expect(s.cursor).toBe(5); // end of line1
    // At first line, up now goes to history
    s = applyEditorEvent(s, { type: 'up' }, { multiline: true, enableHistory: true }).state;
    expect(s.value).toBe('hist');
  });

  it('word navigation respects path/flag boundaries', () => {
    // '/usr/local/bin/node --flag' is 26 chars; cursor at 26 (end).
    expect(wordLeft('/usr/local/bin/node --flag', 26)).toBe(22); // before 'flag' (stops at '-')
    expect(wordLeft('/usr/local/bin/node --flag', 22)).toBe(20); // before '--' (stops at space)
    expect(wordLeft('/usr/local/bin/node --flag', 19)).toBe(15); // before 'node' (stops at '/')
    expect(wordRight('hello world', 0)).toBe(5);
    expect(wordRight('hello world', 5)).toBe(11);
  });

  it('UTF-16 surrogate pair navigation', () => {
    const emoji = 'ab\u{1F600}cd'; // ab😀cd (😀 is 2 UTF-16 units)
    expect(emoji.length).toBe(6);
    // cursor at 4 (between 😀 and c)
    expect(prevCharIndex(emoji, 4)).toBe(2); // steps over both surrogate units
    expect(nextCharIndex(emoji, 2)).toBe(4); // steps over both surrogate units
  });

  it('lineBounds computes correct geometry', () => {
    const tb = lineBounds('abc\ndef\ngh', 7);
    expect(tb.lineIndex).toBe(1);
    expect(tb.lineCount).toBe(3);
    expect(tb.start).toBe(4);
    expect(tb.end).toBe(7);
    expect(tb.col).toBe(3);
  });
});

// ── Slash command tab completion ─────────────────────────────────────────────

describe('completeSlashCommand', () => {
  it('completes a unique top-level command with trailing space', () => {
    const res = completeSlashCommand('/stat', 5);
    expect(res).toEqual({ value: '/status ', cursor: 8 });
  });

  it('offers a cycle menu for ambiguous top-level prefixes', () => {
    const res = completeSlashCommand('/s', 2);
    expect(res.value).toBe('/s');
    expect(res.cursor).toBe(2);
    expect(res.replaceRange).toEqual([0, 2]);
    expect(res.items.map((i) => i.label)).toEqual([
      '/save',
      '/sessions',
      '/stream',
      '/status',
      '/shard',
      '/sovereign',
      '/sip',
      '/sync',
    ]);
  });

  it('completes subcommands after a recognized command', () => {
    const res = completeSlashCommand('/vault un', 9);
    expect(res).toEqual({ value: '/vault unlock ', cursor: 14 });
  });

  it('offers a cycle menu for real grounded subcommands', () => {
    const res = completeSlashCommand('/modal ', 7);
    expect(res.replaceRange).toEqual([7, 7]);
    expect(res.items.map((i) => i.label)).toContain('spawn');
    expect(res.items.map((i) => i.label)).toContain('teardown');
    expect(completeSlashCommand('/voice ', 7)).toBeNull(); // /voice was hallucinated; /sip is grounded!
  });

  it('returns null for non-slash input and unknown commands', () => {
    expect(completeSlashCommand('hello', 5)).toBeNull();
    expect(completeSlashCommand('/zzz', 4)).toBeNull();
  });

  it('returns null for commands without subcommands after a space', () => {
    expect(completeSlashCommand('/help ', 6)).toBeNull();
  });
});
