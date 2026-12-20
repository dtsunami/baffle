/**
 * Numbered paste store (`src/context/pastes.js`).
 *
 * Multi-line pastes are stored and replaced in the input buffer with a numbered sentinel
 * (`[[paste#1: N lines]]` in TUI composer / `[paste #1]` in Web GUI composer & transcript).
 * On submit (for BOTH prompts and mid-turn steers!), each unconsumed paste is scrubbed
 * through `SentinelSanitizer` (`@vault:*` / `@sym:*`), recorded as its own redacted
 * `type: 'paste'` transcript entry & context segment, while the user prompt/steer retains
 * the `[paste #1]` sentinel.
 */

const PLACEHOLDER = /\[\[paste\s*#(\d+)(?::[^\]]*)?\]\]|\[paste\s*#(\d+)(?::[^\]]*)?\]/gi;

/**
 * Does this input chunk look pasted rather than typed?
 *
 * Accepts bare `\r` as well as `\n` because Windows console paste bursts can arrive
 * as a single chunk separated by `\r` with `key.return` unset.
 */
export function looksLikePaste(input) {
  return Boolean(input) && input.length > 1 && /[\r\n]/.test(input);
}

export class Pastes {
  constructor() {
    this.items = new Map();
    this.n = 0;
  }

  /**
   * Capture a multi-line paste and store its redacted copy immediately when a sanitizer is supplied.
   *
   * @param {string} text
   * @param {{ sanitizer?: { scrub: (s: string) => string } | null }} [opts]
   * @returns {{ placeholder: string, sentinel: string, n: number, lines: number, redactedText: string } | null}
   */
  capture(text, opts = {}) {
    if (typeof text !== 'string' || !text) return null;
    const trimmed = text.replace(/\r\n?/g, '\n').replace(/\n+$/, '');
    const lines = trimmed.split('\n');
    if (lines.length <= 1) return null;

    const n = ++this.n;
    const redactedText = opts.sanitizer ? opts.sanitizer.scrub(trimmed) : trimmed;
    this.items.set(n, {
      n,
      text: trimmed,
      redactedText,
      lines: lines.length,
      committed: false,
      createdAt: Date.now(),
    });
    return {
      n,
      lines: lines.length,
      redactedText,
      sentinel: `[paste #${n}]`,
      placeholder: `[[paste#${n}: ${lines.length} lines]]`,
    };
  }

  get(n) {
    return this.items.get(Number(n));
  }

  /**
   * Non-mutating expansion of paste placeholders into `[paste#N]` (or `[paste #N]` when `spaced: true`)
   * plus the referenced paste items.
   *
   * @param {string} input
   * @param {{ spaced?: boolean, onlyUncommitted?: boolean }} [opts]
   * @returns {{ text: string, referenced: Array<{ n: number, text: string, redactedText: string, lines: number }> }}
   */
  expand(input, opts = {}) {
    const { spaced = false, onlyUncommitted = false } = opts;
    const referenced = [];
    const seen = new Set();
    const text = String(input ?? '').replace(PLACEHOLDER, (match, g1, g2) => {
      const id = g1 ?? g2;
      const item = this.get(id);
      if (!item) return match; // unknown id: leave visible rather than silently dropping
      if (!seen.has(item.n) && (!onlyUncommitted || !item.committed)) {
        seen.add(item.n);
        referenced.push(item);
      }
      return spaced ? `[paste #${item.n}]` : `[paste#${item.n}]`;
    });
    return { text, referenced };
  }

  /**
   * Consume paste placeholders for a submitted prompt or steer:
   *   - Formats inline tokens as `[paste #N]`
   *   - Scrubs each newly referenced paste with `sanitizer` so raw secrets/PII never persist
   *   - Marks consumed pastes `committed = true` so later turns mentioning `[paste #1]` in prose
   *     do not re-attach the full paste payload a second time.
   *
   * @param {string} input
   * @param {{ sanitizer?: { scrub: (s: string) => string } | null }} [opts]
   */
  consume(input, opts = {}) {
    const { sanitizer = null } = opts;
    const { text, referenced } = this.expand(input, { spaced: true, onlyUncommitted: true });
    const pastes = referenced.map((item) => {
      const redactedText = sanitizer ? sanitizer.scrub(item.text) : item.redactedText || item.text;
      item.redactedText = redactedText;
      if (sanitizer) item.text = redactedText;
      item.committed = true;
      return {
        n: item.n,
        lines: item.lines,
        redactedText,
      };
    });
    return { text, pastes };
  }
}