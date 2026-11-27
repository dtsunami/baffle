/**
 * Sentinel-Redacted Tamper-Evident SHA-256 Hash-Chained Receipt Log (`audit.js`).
 *
 * Every op execution, voice disclosure, modem frame receipt, or policy decision appends a
 * SHA-256 hash-chained record (`prevHash -> hash`) into `~/.baffle/sessions/<id>/receipts/chain.jsonl`.
 * All fields are passed through `SentinelSanitizer.scrubValue()` before hashing & writing,
 * so exported evidentiary bundles prove exact sequence and integrity without leaking secrets!
 */
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';

const GENESIS_HASH = '0'.repeat(64);

export class AuditChain {
  /**
   * @param {{sessionDir: string, sanitizer?: import('../baffle/sanitizer.js').SentinelSanitizer|null}} opts
   */
  constructor({ sessionDir, sanitizer = null }) {
    this.dir = path.join(sessionDir, 'receipts');
    this.file = path.join(this.dir, 'chain.jsonl');
    this.sanitizer = sanitizer;
    this.seq = 0;
    this.headHash = GENESIS_HASH;
    fs.mkdirSync(this.dir, { recursive: true });
    this.#loadExisting();
  }

  #loadExisting() {
    if (!fs.existsSync(this.file)) return;
    const lines = fs.readFileSync(this.file, 'utf8').split('\n').filter(Boolean);
    for (const line of lines) {
      const rec = JSON.parse(line);
      this.seq = rec.seq;
      this.headHash = rec.hash;
    }
  }

  /**
   * Append a sentinel-scrubbed receipt entry to the hash chain.
   */
  append(kind, payload = {}) {
    const safePayload = this.sanitizer ? this.sanitizer.scrubValue(payload) : payload;
    const entry = {
      seq: ++this.seq,
      ts: new Date().toISOString(),
      kind,
      prevHash: this.headHash,
      payload: safePayload,
    };
    const canonical = JSON.stringify(entry);
    const hash = crypto.createHash('sha256').update(canonical).digest('hex');
    const signed = { ...entry, hash };
    fs.appendFileSync(this.file, JSON.stringify(signed) + '\n');
    this.headHash = hash;
    return signed;
  }

  /**
   * Cryptographically verify every link in `chain.jsonl`.
   * @returns {{ok: boolean, count: number, headHash: string, brokenAt?: number, reason?: string}}
   */
  verify() {
    if (!fs.existsSync(this.file)) {
      return { ok: true, count: 0, headHash: GENESIS_HASH };
    }
    const lines = fs.readFileSync(this.file, 'utf8').split('\n').filter(Boolean);
    let expectedPrev = GENESIS_HASH;
    for (let i = 0; i < lines.length; i++) {
      let parsed;
      try {
        parsed = JSON.parse(lines[i]);
      } catch {
        return { ok: false, count: lines.length, headHash: expectedPrev, brokenAt: i + 1, reason: 'invalid JSON' };
      }
      const { hash, ...unsigned } = parsed;
      if (unsigned.prevHash !== expectedPrev) {
        return {
          ok: false,
          count: lines.length,
          headHash: expectedPrev,
          brokenAt: parsed.seq ?? i + 1,
          reason: `prevHash mismatch (expected ${expectedPrev.slice(0, 12)}…, got ${String(unsigned.prevHash).slice(0, 12)}…)`,
        };
      }
      const recomputed = crypto.createHash('sha256').update(JSON.stringify(unsigned)).digest('hex');
      if (recomputed !== hash) {
        return {
          ok: false,
          count: lines.length,
          headHash: expectedPrev,
          brokenAt: parsed.seq ?? i + 1,
          reason: 'SHA-256 content hash mismatch (tampered entry)',
        };
      }
      expectedPrev = hash;
    }
    return { ok: true, count: lines.length, headHash: expectedPrev };
  }
}