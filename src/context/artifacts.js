/**
 * Sentinel-Safe Artifact Registry (`src/context/artifacts.js`).
 *
 * Captures every non-`bf_ops` fenced code block emitted by the model, hydrated for local
 * operator copy/save (`@sym:*` hydrated; `@vault:*` never written to plaintext clipboard unless
 * saved via sandbox policy).
 */
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import { Journal } from '../harness/journal.js';

export class Artifacts {
  constructor() {
    this.items = [];
  }

  /** @param {{lang?: string, body?: string, text?: string}} block */
  add(block) {
    const body = String(block?.body ?? block?.text ?? '');
    const item = {
      n: this.items.length + 1,
      lang: block?.lang || 'text',
      text: body,
      lines: body.split('\n').length,
      bytes: Buffer.byteLength(body, 'utf8'),
      createdAt: Date.now(),
    };
    this.items.push(item);
    return item;
  }

  get(n) {
    return this.items[Number(n) - 1] || null;
  }

  get latest() {
    return this.items[this.items.length - 1] || null;
  }

  /**
   * Save an artifact through the sandbox write jail and atomic journal.
   * Hydrates `@sym:*` symbols (never `@vault:*` secrets!) when a sanitizer is supplied.
   */
  save(n, destPath, ctx) {
    const item = this.get(n);
    if (!item) throw new Error(`no artifact #${n}`);
    const abs = ctx.sandbox.resolveForWrite(destPath);
    const existed = fs.existsSync(abs);
    const pre = ctx.journal.snapshot(abs);
    ctx.journal.record({ op: 'write', path: abs, pre, existed });
    const outText = ctx.sanitizer
      ? ctx.sanitizer.hydrate(item.text, { includeVault: false })
      : item.text;
    Journal.atomicWrite(abs, Buffer.from(outText, 'utf8'));
    return { path: ctx.sandbox.rel(abs), bytes: Buffer.byteLength(outText, 'utf8'), overwrote: existed };
  }

  async copy(n, { sanitizer = null } = {}) {
    const item = this.get(n);
    if (!item) throw new Error(`no artifact #${n}`);
    const outText = sanitizer ? sanitizer.hydrate(item.text, { includeVault: false }) : item.text;
    await writeClipboard(outText);
    return item;
  }
}

export const EXT = {
  javascript: 'js', js: 'js', mjs: 'mjs', typescript: 'ts', ts: 'ts', jsx: 'jsx', tsx: 'tsx',
  python: 'py', py: 'py', rust: 'rs', go: 'go', java: 'java', sh: 'sh', bash: 'sh',
  powershell: 'ps1', ps1: 'ps1', json: 'json', yaml: 'yml', yml: 'yml', toml: 'toml',
  md: 'md', markdown: 'md', html: 'html', css: 'css', sql: 'sql', text: 'txt',
};

export function suggestName(item) {
  return `artifact-${item?.n || 1}.${EXT[item?.lang?.toLowerCase()] || 'txt'}`;
}

export function writeClipboard(text) {
  const [cmd, args] =
    process.platform === 'win32'
      ? ['clip.exe', []]
      : process.platform === 'darwin'
        ? ['pbcopy', []]
        : process.env.WAYLAND_DISPLAY
          ? ['wl-copy', []]
          : ['xclip', ['-selection', 'clipboard']];

  return new Promise((resolve, reject) => {
    let child;
    try {
      child = spawn(cmd, args, { stdio: ['pipe', 'ignore', 'ignore'], windowsHide: true });
    } catch (err) {
      return reject(new Error(`clipboard unavailable (${cmd}): ${err.message}`));
    }
    child.on('error', (err) =>
      reject(new Error(`clipboard unavailable (${cmd}): ${err.message}`)),
    );
    child.on('close', (code) =>
      code === 0 ? resolve() : reject(new Error(`${cmd} exited ${code}`)),
    );
    child.stdin.end(String(text ?? ''), 'utf8');
  });
}