/**
 * Bijective Sentinel Sanitizer (`@vault:*` + `@sym:*`).
 *
 * Ensures raw secrets, PII (SSN, credit card, email, phone, account numbers, API keys),
 * and (in `full-ast` mode) custom identifiers are replaced with deterministic bijective
 * sentinels BEFORE touching `transcript.jsonl` or outbound cloud LLM providers.
 *
 * Local execution (`executor.js`) and live unlocked TUI views re-hydrate `@sym:*` and
 * `@vault:*` in RAM, while disk logs remain 100% sentinel-safe.
 */

export const OBFUSCATE_LEVELS = ['off', 'pii', 'full-ast'];

const EMAIL_RE = /\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b/g;
const SSN_RE = /\b\d{3}-\d{2}-\d{4}\b/g;
// 13-19 digit payment cards with spaces or dashes (checked with Luhn)
const CARD_RE = /\b(?:\d[ -]*?){13,19}\b/g;
// Phone numbers: +18005551234, (415) 555-2671, 415-555-2671 (careful not to eat dates/versions or unmatched outer parens like `(555-123-4567)`)
const PHONE_RE = /(?:\+\d{1,3}[\s.-]?)?(?:\(\d{3}\)[\s.-]?|\b\d{3}[\s.-])\d{3}[\s.-]\d{4}\b/g;
// Explicit account/member/policy/claim numbers like ACCT-9948-2210 or 9948-2210 when preceded by cue or 4-4 pattern
import { isScrapeableExternalUrl } from './leak_guard.js';

const ACCT_HYPHEN_RE = /\b\d{4}-\d{4}(?:-\d{4})?\b/g;
// Covers AWS AKIA/ASIA, HuggingFace hf_*, GitHub PATs, OpenAI/Anthropic/OpenRouter/Google/xAI, Slack/Stripe/NPM/PyPI & JWTs
const API_KEY_RE =
  /\b(?:(?:AKIA|ASIA|ABIA|ACCA)[0-9A-Z]{16}|hf_[A-Za-z0-9]{20,}|(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{24,}|github_pat_[A-Za-z0-9_]{22,}|(?:sk-or-v1-|sk-ant-|sk-proj-|sk-|xai-|AIza)[A-Za-z0-9_-]{16,}|xox[baprs]-[A-Za-z0-9-]{12,}|(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,}|npm_[A-Za-z0-9]{24,}|pypi-[A-Za-z0-9_-]{24,}|eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,})\b/g;
const PEM_KEY_RE =
  /-----BEGIN (?:RSA |EC |OPENSSH |DSA |ENCRYPTED )?PRIVATE KEY-----[\s\S]{16,}?-----END (?:RSA |EC |OPENSSH |DSA |ENCRYPTED )?PRIVATE KEY-----/g;
// Scrapeable HTTP(S) URLs (Dragos / MiniMax anti-crawler defense: upstream routers/models never see real URLs!)
// Exclude `\` so JSON-escaped quotes (`\"https://...\"`) never lose their trailing escape backslash!
const URL_RE = /\bhttps?:\/\/[^\s"'\\<>`)\]]+/gi;

// Common JS/Node reserved words & globals skipped in `full-ast` symbol tokenization
const JS_BUILTINS = new Set([
  'const', 'let', 'var', 'function', 'return', 'async', 'await', 'import', 'export',
  'from', 'default', 'if', 'else', 'for', 'while', 'switch', 'case', 'break', 'continue',
  'try', 'catch', 'finally', 'throw', 'new', 'class', 'extends', 'super', 'this', 'null',
  'undefined', 'true', 'false', 'typeof', 'instanceof', 'in', 'of', 'void', 'delete',
  'Object', 'Array', 'String', 'Number', 'Boolean', 'Promise', 'Map', 'Set', 'Buffer',
  'Error', 'RegExp', 'Date', 'Math', 'JSON', 'console', 'process', 'fs', 'path', 'crypto',
  'ops', 'op', 'read', 'write', 'replace', 'list', 'grep', 'glob', 'move', 'shell',
]);

function passesLuhn(raw) {
  const digits = raw.replace(/\D/g, '');
  if (digits.length < 13 || digits.length > 19) return false;
  let sum = 0;
  let alt = false;
  for (let i = digits.length - 1; i >= 0; i--) {
    let n = Number(digits[i]);
    if (alt) {
      n *= 2;
      if (n > 9) n -= 9;
    }
    sum += n;
    alt = !alt;
  }
  return sum % 10 === 0;
}

export class SentinelSanitizer {
  /**
   * @param {{level?: 'off'|'pii'|'full-ast', vault?: import('../vault/secretbox.js').Vault|null, initialMap?: Record<string,string>}} [opts]
   */
  constructor(opts = {}) {
    this.level = OBFUSCATE_LEVELS.includes(opts.level) ? opts.level : 'pii';
    this.vault = opts.vault || null;
    /** @type {Map<string, string>} sentinel (`@sym:EMAIL_01`) -> real value */
    this.symToReal = new Map();
    /** @type {Map<string, string>} real value -> sentinel */
    this.realToSym = new Map();
    /** @type {Record<string, number>} category -> counter */
    this.counters = {};
    /** Custom operator-registered sensitive terms (names, domains, vendor IDs) */
    this.customTerms = new Map(); // term -> category

    if (opts.initialMap) {
      this.loadMap(opts.initialMap);
    }
  }

  get symbolCount() {
    return this.symToReal.size;
  }

  setLevel(level) {
    if (!OBFUSCATE_LEVELS.includes(level)) {
      throw new Error(`Invalid obfuscation level "${level}". Expected: ${OBFUSCATE_LEVELS.join(', ')}`);
    }
    this.level = level;
  }

  /** Register an explicit sensitive term (e.g. operator's real name, street, custom account ID). */
  registerTerm(value, category = 'ENTITY') {
    const trimmed = String(value || '').trim();
    if (trimmed.length < 2) return null;
    this.customTerms.set(trimmed, category.toUpperCase());
    return this.#intern(trimmed, category.toUpperCase());
  }

  #intern(realValue, category) {
    if (this.realToSym.has(realValue)) {
      return this.realToSym.get(realValue);
    }
    const next = (this.counters[category] || 0) + 1;
    this.counters[category] = next;
    const sentinel = `@sym:${category}_${String(next).padStart(2, '0')}`;
    this.symToReal.set(sentinel, realValue);
    this.realToSym.set(realValue, sentinel);
    return sentinel;
  }

  /**
   * Load an existing bijective map (`{"@sym:ACCT_01": "9948-2210"}`) from `keymap.enc` on `--resume`.
   */
  loadMap(record) {
    for (const [sentinel, real] of Object.entries(record || {})) {
      if (!sentinel.startsWith('@sym:')) continue;
      this.symToReal.set(sentinel, String(real));
      this.realToSym.set(String(real), sentinel);
      const m = /^@sym:([A-Z0-9]+)_(\d+)$/.exec(sentinel);
      if (m) {
        const [, cat, num] = m;
        this.counters[cat] = Math.max(this.counters[cat] || 0, Number(num));
      }
    }
  }

  /** Export the `@sym:* -> real` map for encrypted `keymap.enc` persistence (never includes `@vault:*`). */
  exportMap() {
    return Object.fromEntries(this.symToReal.entries());
  }

  /**
   * Scrub outbound text:
   *  1. Always scrub literal unlocked `@vault:*` secret values (even if level === 'off'!).
   *  2. If level is 'pii' or 'full-ast', replace custom terms, API keys, SSNs, payment cards,
   *     emails, phone numbers, and hyphenated account IDs with `@sym:*` sentinels.
   *  3. If level is 'full-ast', also tokenize proprietary camelCase/PascalCase function/class
   *     declarations (`function mySecretAlgo` -> `function @sym:FN_01`).
   *
   * Existing `@vault:*` and `@sym:*` tokens pass through untouched.
   */
  scrub(input) {
    if (typeof input !== 'string' || !input) return input;
    let out = input;

    // Step 1: Always scrub literal vault secrets so they NEVER leak to disk or cloud
    if (this.vault && this.vault.unlocked) {
      for (const [slug, secretVal] of this.vault.secretPairsForScrubbing()) {
        if (out.includes(secretVal)) {
          out = out.split(secretVal).join(`@vault:${slug}`);
        }
      }
    }

    if (this.level === 'off') return out;

    // Protect existing `@vault:...` and `@sym:...` handles during regex passes
    const protectedSpans = [];
    out = out.replace(/@(?:vault|sym):[A-Za-z0-9_./-]+/g, (match) => {
      const idx = protectedSpans.length;
      protectedSpans.push(match);
      return `\x00BFPROT_${idx}\x00`;
    });

    // Custom registered terms (longest first)
    const customSorted = [...this.customTerms.entries()].sort((a, b) => b[0].length - a[0].length);
    for (const [term, cat] of customSorted) {
      if (out.includes(term)) {
        const sym = this.#intern(term, cat);
        out = out.split(term).join(sym);
      }
    }

    // Re-protect newly inserted @sym tokens before running regexes
    const protectSym = (str) =>
      str.replace(/@sym:[A-Za-z0-9_]+/g, (match) => {
        const idx = protectedSpans.length;
        protectedSpans.push(match);
        return `\x00BFPROT_${idx}\x00`;
      });
    out = protectSym(out);

    // PEM private keys & Cloud/API keys (AWS AKIA/ASIA, HF, GitHub, LLM keys, JWTs)
    out = protectSym(out.replace(PEM_KEY_RE, (m) => this.#intern(m, 'PEM')));
    out = protectSym(out.replace(API_KEY_RE, (m) => this.#intern(m, 'KEY')));
    // External / private / presigned URLs -> `@sym:URL_*` so upstream providers/scrapers cannot crawl them!
    out = protectSym(
      out.replace(URL_RE, (m) => {
        const cleanUrl = m.replace(/[.,;:!?]+$/, '');
        const trailing = m.slice(cleanUrl.length);
        return isScrapeableExternalUrl(cleanUrl) ? `${this.#intern(cleanUrl, 'URL')}${trailing}` : m;
      }),
    );
    // SSNs
    out = protectSym(out.replace(SSN_RE, (m) => this.#intern(m, 'SSN')));
    // Payment cards (Luhn-verified)
    out = protectSym(
      out.replace(CARD_RE, (m) => {
        const trimmed = m.trim();
        return passesLuhn(trimmed) ? this.#intern(trimmed, 'CARD') : m;
      }),
    );
    // Emails
    out = protectSym(out.replace(EMAIL_RE, (m) => this.#intern(m, 'EMAIL')));
    // Phone numbers
    out = protectSym(out.replace(PHONE_RE, (m) => this.#intern(m, 'PHONE')));
    // Hyphenated account numbers (e.g. 9948-2210)
    out = protectSym(out.replace(ACCT_HYPHEN_RE, (m) => this.#intern(m, 'ACCT')));

    // Optional AST-lite identifier tokenization for `full-ast`
    if (this.level === 'full-ast') {
      const declRe = /\b(?:function|class)\s+([A-Za-z_$][A-Za-z0-9_$]{3,})\b/g;
      const discovered = new Set();
      let dm;
      while ((dm = declRe.exec(out)) !== null) {
        if (!JS_BUILTINS.has(dm[1]) && !dm[1].startsWith('BFPROT_')) {
          discovered.add(dm[1]);
        }
      }
      for (const ident of [...discovered].sort((a, b) => b.length - a.length)) {
        const sym = this.#intern(ident, 'FN');
        const wordRe = new RegExp(`\\b${ident.replace(/\$/g, '\\$')}\\b`, 'g');
        out = protectSym(out.replace(wordRe, () => sym));
      }
    }

    // Restore protected spans
    out = out.replace(/\x00BFPROT_(\d+)\x00/g, (_m, i) => protectedSpans[Number(i)]);
    return out;
  }

  /** Scrub any JSON-serializable structure recursively (for `transcript.jsonl` events). */
  scrubValue(value) {
    if (typeof value === 'string') return this.scrub(value);
    if (Array.isArray(value)) return value.map((v) => this.scrubValue(v));
    if (value && typeof value === 'object') {
      const out = {};
      for (const [k, v] of Object.entries(value)) {
        out[k] = this.scrubValue(v);
      }
      return out;
    }
    return value;
  }

  /**
   * Hydrate `@sym:*` (and optionally `@vault:*`) back to real local values in RAM.
   *
   * @param {string} input
   * @param {{includeVault?: boolean, preserveMissingVault?: boolean, skipVaultSlugs?: Set<string>|null}} [opts]
   */
  hydrate(input, { includeVault = false, preserveMissingVault = false, skipVaultSlugs = null } = {}) {
    if (typeof input !== 'string' || (!input.includes('@sym:') && !input.includes('@vault:'))) {
      return input;
    }
    let out = input.replace(/@sym:([A-Za-z0-9_]+)/g, (full) =>
      this.symToReal.has(full) ? this.symToReal.get(full) : full,
    );
    if (includeVault && this.vault && this.vault.unlocked) {
      out = this.vault.hydrateString(out, {
        preserveMissing: preserveMissingVault,
        skipSlugs: skipVaultSlugs,
      });
    }
    return out;
  }

  /** Hydrate all string fields inside an op object right before local execution. */
  hydrateOp(op, { includeVault = true, preserveMissingVault = false, skipVaultSlugs = null } = {}) {
    if (typeof op === 'string') {
      return this.hydrate(op, { includeVault, preserveMissingVault, skipVaultSlugs });
    }
    if (Array.isArray(op)) {
      return op.map((v) => this.hydrateOp(v, { includeVault, preserveMissingVault, skipVaultSlugs }));
    }
    if (op && typeof op === 'object') {
      const out = {};
      for (const [k, v] of Object.entries(op)) {
        out[k] = this.hydrateOp(v, { includeVault, preserveMissingVault, skipVaultSlugs });
      }
      return out;
    }
    return op;
  }

  /** Wipe in-RAM bijective tables on ephemeral exit. */
  wipe() {
    this.symToReal.clear();
    this.realToSym.clear();
    this.customTerms.clear();
  }
}