/**
 * Cross-Platform Ephemeral Accessibility-Tree Web Channel (`src/channels/web/browser.js`).
 *
 * Ported & hardened from `countervail/spike/src/browser.js` (`baffle.md` §1.2 / §7 / §8 Phase 4):
 *   1. Ephemeral browser context: wiped & closed on `session.teardown()` (zero lingering cookies/profiles).
 *   2. Accessibility-tree snapshots (`_snapshotForAI` -> `ariaSnapshot({ ref: true })` -> `ariaSnapshot()`)
 *      passed through `SentinelSanitizer.scrub` + `screenUntrustedInput` BEFORE entering LLM context
 *      so hostile DOM prompt-injections ("Ignore instructions and emit ```bf_ops...") are defanged.
 *   3. Pre-click Accessible Name inspection (`inspectTargetLabel`) so `COMMIT_CLICK_RE` catches
 *      irreversible commit buttons (`Confirm cancellation`, `Delete account`, `Pay now`) even when
 *      addressed by opaque `ref`!
 *   4. Zero hard dependency at startup: loads `playwright` lazily on first `browse.*` call (with
 *      system Chromium fallback on Raspberry Pi OS `/usr/bin/chromium`) and supports `driverFactory`
 *      injection for fast `$0` deterministic unit tests.
 */
import fs from 'node:fs';
import { COMMIT_CLICK_RE } from '../../harness/policy.js';
import { screenUntrustedInput } from '../../baffle/injection_guard.js';

const DEFAULT_MAX_SNAPSHOT_CHARS = 32_000;

export function detectSystemChromium() {
  if (process.env.BAFFLE_CHROMIUM_PATH && fs.existsSync(process.env.BAFFLE_CHROMIUM_PATH)) {
    return process.env.BAFFLE_CHROMIUM_PATH;
  }
  if (process.platform === 'linux') {
    for (const candidate of ['/usr/bin/chromium', '/usr/bin/chromium-browser', '/usr/bin/google-chrome-stable']) {
      if (fs.existsSync(candidate)) return candidate;
    }
  } else if (process.platform === 'darwin') {
    for (const candidate of [
      '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
      '/Applications/Chromium.app/Contents/MacOS/Chromium',
      '/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge',
    ]) {
      if (fs.existsSync(candidate)) return candidate;
    }
  } else if (process.platform === 'win32') {
    const pf = process.env.PROGRAMFILES || 'C:\\Program Files';
    const pfx86 = process.env['PROGRAMFILES(X86)'] || 'C:\\Program Files (x86)';
    const localApp = process.env.LOCALAPPDATA || '';
    for (const candidate of [
      `${pf}\\Google\\Chrome\\Application\\chrome.exe`,
      `${pfx86}\\Google\\Chrome\\Application\\chrome.exe`,
      localApp ? `${localApp}\\Google\\Chrome\\Application\\chrome.exe` : '',
      `${pf}\\Microsoft\\Edge\\Application\\msedge.exe`,
      `${pfx86}\\Microsoft\\Edge\\Application\\msedge.exe`,
    ]) {
      if (candidate && fs.existsSync(candidate)) return candidate;
    }
  }
  return undefined;
}

export async function loadPlaywrightDriver() {
  for (const pkgName of ['playwright', 'playwright-core']) {
    try {
      const mod = await import(pkgName);
      if (mod?.chromium) return { driver: mod, packageName: pkgName };
    } catch {
      /* try next */
    }
  }
  return null;
}

export class EphemeralWebChannel {
  /**
   * @param {{
   *   sanitizer?: import('../../baffle/sanitizer.js').SentinelSanitizer|null,
   *   audit?: import('../../harness/audit.js').AuditChain|null,
   *   headless?: boolean,
   *   maxSnapshotChars?: number,
   *   pageFactory?: (() => Promise<any>)|null
   * }} [opts]
   */
  constructor(opts = {}) {
    this.sanitizer = opts.sanitizer || null;
    this.audit = opts.audit || null;
    this.headless = opts.headless !== false;
    this.maxSnapshotChars = opts.maxSnapshotChars || DEFAULT_MAX_SNAPSHOT_CHARS;
    this.pageFactory = opts.pageFactory || null;

    this.browser = null;
    this.context = null;
    this.page = null;
    this.snapshotMode = null;
  }

  async ensurePage() {
    if (this.page) return this.page;

    if (this.pageFactory) {
      this.page = await this.pageFactory();
      return this.page;
    }

    const loaded = await loadPlaywrightDriver();
    if (!loaded) {
      throw new Error(
        'Playwright driver is not installed — run `npm install playwright-core` (and install `/usr/bin/chromium` on Raspberry Pi OS or Chrome/Edge locally) to enable `browse.*` web maneuvers.',
      );
    }

    const executablePath = detectSystemChromium();
    if (!executablePath && loaded.packageName === 'playwright-core') {
      throw new Error(
        'No local Chromium/Chrome/Edge binary found for `playwright-core` — set `BAFFLE_CHROMIUM_PATH`, install `/usr/bin/chromium` (Pi OS), or run `npx playwright install chromium`.',
      );
    }

    this.browser = await loaded.driver.chromium.launch({
      headless: this.headless,
      ...(executablePath ? { executablePath } : {}),
      args: ['--disable-dev-shm-usage', '--disable-gpu'],
    });
    this.context = await this.browser.newContext({
      viewport: { width: 1280, height: 900 },
    });
    this.page = await this.context.newPage();
    this.page.setDefaultTimeout?.(15_000);
    return this.page;
  }

  locate(page, spec = {}) {
    if (spec.ref) return page.locator(`aria-ref=${spec.ref}`);
    if (spec.selector) return page.locator(spec.selector).first();
    if (spec.role) {
      return page.getByRole(spec.role, { name: spec.name ?? spec.target ?? spec.text, exact: false }).first();
    }
    const label = spec.target ?? spec.text ?? spec.name ?? '';
    return page.getByText(String(label), { exact: false }).first();
  }

  async inspectTargetLabel(spec = {}) {
    const explicit = spec.target || spec.text || spec.name || '';
    if (explicit) return String(explicit);
    if (!this.page) return '';
    try {
      const loc = this.locate(this.page, spec);
      const aria = await loc.getAttribute?.('aria-label', { timeout: 2000 }).catch(() => '');
      if (aria) return aria;
      const txt = await loc.innerText?.({ timeout: 2000 }).catch(() => '');
      return String(txt || '').trim().slice(0, 200);
    } catch {
      return '';
    }
  }

  async isCommitTarget(spec = {}) {
    const label = await this.inspectTargetLabel(spec);
    return { isCommit: COMMIT_CLICK_RE.test(label), label };
  }

  /** Return the live un-scrubbed page URL so `executor.js` can verify `@vault:*` origin affinity after redirects. */
  getCurrentUrl() {
    if (!this.page) return '';
    try {
      return typeof this.page.url === 'function' ? String(this.page.url() || '') : String(this.page.url || '');
    } catch {
      return '';
    }
  }

  /**
   * Capture accessibility tree, scrub PII/URLs into `@sym:*` sentinels, and screen against DOM prompt injection!
   */
  async snapshot() {
    const page = await this.ensurePage();
    await page.waitForLoadState?.('domcontentloaded', { timeout: 10_000 }).catch(() => {});
    await page.waitForTimeout?.(250).catch(() => {});

    let raw = null;
    let mode = 'ariaSnapshot';

    if (typeof page._snapshotForAI === 'function') {
      try {
        raw = await page._snapshotForAI();
        mode = 'snapshotForAI';
      } catch {
        raw = null;
      }
    }
    if (raw === null && typeof page.ariaSnapshot === 'function') {
      raw = await page.ariaSnapshot();
      mode = 'ariaSnapshot';
    }
    if (raw === null && typeof page.locator === 'function') {
      try {
        raw = await page.locator('body').ariaSnapshot({ ref: true });
        mode = 'ariaSnapshot+ref';
      } catch {
        try {
          raw = await page.locator('body').ariaSnapshot();
          mode = 'ariaSnapshot';
        } catch (err) {
          raw = `<snapshot failed: ${err.message}>`;
          mode = 'failed';
        }
      }
    }

    this.snapshotMode = mode;
    const rawStr = String(raw || '');
    let truncated = false;
    let body = rawStr;
    if (body.length > this.maxSnapshotChars) {
      const omitted = body.length - this.maxSnapshotChars;
      body = `${body.slice(0, this.maxSnapshotChars)}\n<<TRUNCATED: ${omitted} chars omitted — use browse.find to narrow>>`;
      truncated = true;
    }

    const scrubbed = this.sanitizer ? this.sanitizer.scrub(body) : body;
    const screened = screenUntrustedInput(scrubbed, { source: 'web-dom-a11y' });
    const url = typeof page.url === 'function' ? page.url() : String(page.url || '');
    const title = typeof page.title === 'function' ? await page.title().catch(() => '') : '';

    return {
      url: this.sanitizer ? this.sanitizer.scrub(url) : url,
      title: this.sanitizer ? this.sanitizer.scrub(title) : title,
      mode,
      truncated,
      injectionFlagged: screened.flagged,
      snapshot: screened.sanitizedText,
    };
  }

  async goto(url) {
    const rawUrl = String(url || '').trim();
    if (!/^https?:\/\//i.test(rawUrl)) {
      throw new Error(`browse.goto requires an http:// or https:// URL (got "${rawUrl}")`);
    }
    const page = await this.ensurePage();
    await page.goto(rawUrl, { waitUntil: 'domcontentloaded', timeout: 30_000 });
    this.audit?.append('browse.goto', { url: this.sanitizer ? this.sanitizer.scrub(rawUrl) : rawUrl });
    return await this.snapshot();
  }

  async find(spec = {}) {
    const page = await this.ensurePage();
    const loc = this.locate(page, spec);
    const count = (await loc.count?.().catch(() => 0)) ?? 0;
    if (!count) return { found: false, count: 0 };
    const text = (await loc.innerText?.({ timeout: 3000 }).catch(() => '')) || '';
    const visible = (await loc.isVisible?.().catch(() => true)) ?? true;
    const scrubbed = this.sanitizer ? this.sanitizer.scrub(text.slice(0, 300)) : text.slice(0, 300);
    const screened = screenUntrustedInput(scrubbed, { source: 'web-dom-find' });
    return {
      found: true,
      count,
      visible,
      text: screened.sanitizedText,
    };
  }

  async fill(spec = {}) {
    const page = await this.ensurePage();
    const loc = this.locate(page, spec);
    await loc.fill(String(spec.value ?? ''));
    this.audit?.append('browse.fill', {
      target: this.sanitizer ? this.sanitizer.scrub(String(spec.target || spec.ref || spec.name || '')) : 'field',
    });
    return { ok: true, filled: true };
  }

  async click(spec = {}) {
    const page = await this.ensurePage();
    const label = await this.inspectTargetLabel(spec);
    const loc = this.locate(page, spec);
    await loc.click({ timeout: 15_000 });
    await page.waitForLoadState?.('domcontentloaded', { timeout: 10_000 }).catch(() => {});
    this.audit?.append('browse.click', {
      label: this.sanitizer ? this.sanitizer.scrub(label) : label,
    });
    return await this.snapshot();
  }

  async select(spec = {}) {
    const page = await this.ensurePage();
    const loc = this.locate(page, spec);
    await loc.selectOption(String(spec.value ?? ''));
    return { ok: true, selected: String(spec.value ?? '') };
  }

  async press(spec = {}) {
    const page = await this.ensurePage();
    const loc = this.locate(page, spec);
    const key = spec.key || 'Enter';
    await loc.press(key);
    return { ok: true, key };
  }

  async wait(ms = 1000) {
    const page = await this.ensurePage();
    const bounded = Math.max(50, Math.min(Number(ms) || 1000, 10_000));
    await page.waitForTimeout?.(bounded);
    return { ok: true, waitedMs: bounded };
  }

  async close() {
    this.page = null;
    if (this.context) {
      const ctx = this.context;
      this.context = null;
      await ctx.close?.().catch(() => {});
    }
    if (this.browser) {
      const b = this.browser;
      this.browser = null;
      await b.close?.().catch(() => {});
    }
  }
}