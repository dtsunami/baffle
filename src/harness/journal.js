/**
 * Atomic File Mutation Journal + Pre-Change Snapshots (`src/harness/journal.js`).
 */
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';

export function renameOver(from, to) {
  try {
    fs.renameSync(from, to);
  } catch (err) {
    if ((err.code === 'EPERM' || err.code === 'EACCES') && fs.existsSync(to)) {
      const before = fs.statSync(to).mode;
      fs.chmodSync(to, 0o666);
      try {
        fs.renameSync(from, to);
      } catch (again) {
        try {
          fs.chmodSync(to, before);
        } catch {
          /* ignore */
        }
        throw again;
      }
      return;
    }
    throw err;
  }
}

export class Journal {
  constructor({ dir }) {
    this.dir = dir;
    this.snapDir = path.join(dir, 'snaps');
    this.file = path.join(dir, 'journal.jsonl');
    this.seq = 0;
    fs.mkdirSync(this.snapDir, { recursive: true });
  }

  snapshot(abs) {
    if (!fs.existsSync(abs)) return null;
    const stat = fs.statSync(abs);
    if (stat.isDirectory()) return null;
    const seq = String(++this.seq).padStart(4, '0');
    const snap = path.join(this.snapDir, `${seq}-${path.basename(abs)}`);
    fs.copyFileSync(abs, snap);
    fs.chmodSync(snap, stat.mode);
    return snap;
  }

  snapshotTree(absDir, { maxBytes = 64 * 1024 * 1024 } = {}) {
    let total = 0;
    const files = [];
    const dirs = [];
    const walk = (dir) => {
      for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
        const p = path.join(dir, ent.name);
        if (ent.isDirectory()) {
          dirs.push(p);
          walk(p);
        } else if (ent.isFile()) {
          total += fs.statSync(p).size;
          if (total > maxBytes) {
            throw new Error(`refusing to snapshot ${path.basename(absDir)} (>64MB)`);
          }
          files.push(p);
        }
      }
    };
    walk(absDir);
    const seq = String(++this.seq).padStart(4, '0');
    const root = path.join(this.snapDir, `${seq}-tree-${path.basename(absDir)}`);
    fs.mkdirSync(root, { recursive: true });
    for (const d of dirs) fs.mkdirSync(path.join(root, path.relative(absDir, d)), { recursive: true });
    for (const f of files) {
      const dest = path.join(root, path.relative(absDir, f));
      fs.mkdirSync(path.dirname(dest), { recursive: true });
      fs.copyFileSync(f, dest);
      fs.chmodSync(dest, fs.statSync(f).mode);
    }
    return root;
  }

  static atomicWrite(abs, data) {
    const dir = path.dirname(abs);
    fs.mkdirSync(dir, { recursive: true });
    let mode;
    try {
      const st = fs.statSync(abs);
      if (st.isFile()) mode = st.mode;
    } catch {
      /* new file */
    }
    const tmp = path.join(dir, `.baffle-${crypto.randomBytes(6).toString('hex')}.tmp`);
    const fd = fs.openSync(tmp, 'w', mode);
    try {
      fs.writeSync(fd, data);
      fs.fsyncSync(fd);
    } finally {
      fs.closeSync(fd);
    }
    renameOver(tmp, abs);
    if (mode !== undefined) {
      try {
        fs.chmodSync(abs, mode);
      } catch {
        /* ignore */
      }
    }
  }

  record(entry) {
    // Only record relative/safe metadata in journal.jsonl; never log file contents
    const full = { seq: this.seq, ts: new Date().toISOString(), ...entry };
    fs.appendFileSync(this.file, JSON.stringify(full) + '\n');
    return full;
  }

  rollback(entries) {
    const failures = [];
    for (const e of [...entries].reverse()) {
      try {
        undoEntry(e);
      } catch (err) {
        failures.push(`${e.op} ${e.path || e.to || ''}: ${err.message}`);
      }
    }
    return failures;
  }
}

function undoEntry(e) {
  switch (e.op) {
    case 'write':
    case 'replace':
      if (e.pre) fs.copyFileSync(e.pre, e.path);
      else if (!e.existed) fs.rmSync(e.path, { recursive: true, force: true });
      return;
    case 'delete':
      if (e.preTree) {
        fs.rmSync(e.path, { recursive: true, force: true });
        fs.cpSync(e.preTree, e.path, { recursive: true });
      } else if (e.pre) {
        fs.mkdirSync(path.dirname(e.path), { recursive: true });
        fs.copyFileSync(e.pre, e.path);
      }
      return;
    case 'move':
      if (fs.existsSync(e.to)) {
        fs.mkdirSync(path.dirname(e.from), { recursive: true });
        renameOver(e.to, e.from);
      }
      if (e.pre) fs.copyFileSync(e.pre, e.to);
      return;
  }
}