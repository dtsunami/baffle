/**
 * Daily-Driver Session Scenario Recorder (`src/session/scenario_recorder.js`).
 *
 * Passively captures sentinel-scrubbed accessed files, file stats, per-turn mutations,
 * unified diffs, and verification shell runs across every interactive/headless Baffle session
 * (`~/.baffle/sessions/<id>/scenarios/`):
 *
 *   1. Content-Addressed Pre/Post Blobs (`scenarios/blobs/<sha256>.txt`):
 *      Captures exact pre-mutation & accessed file snapshots (UTF-8 text <= 512 KiB),
 *      scrubbed through `SentinelSanitizer` and gated by `scanForRawSecrets` so raw secrets
 *      or PII NEVER touch disk.
 *   2. Per-Turn & Per-Episode State Ledger (`scenarios/episodes.jsonl`):
 *      Records `baseFiles` (t=0 pre-images & stats), `turns[]` (ops, accessed stats, per-file
 *      unified diffs, shell test/build exit codes), and `postFiles` (final state & stats).
 *   3. Deterministic Replay (`atTurn: 0`) & Fast-Forward (`atTurn: k | 'ff'`):
 *      Reconstructs the exact workspace file map at `t=0` or fast-forwarded after turn `k`
 *      so `baffle forge harvest` and `baffle forge rollout --from-sessions` can turn any
 *      engineer's daily workstyle into execution-verified RFT rollouts & SFT datasets.
 */
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { scanForRawSecrets } from '../baffle/leak_guard.js';

export const MAX_SCENARIO_BLOB_BYTES = 512 * 1024;
export const MAX_DIFF_LINES = 1200;

function sha256Hex(input) {
  return crypto.createHash('sha256').update(input).digest('hex');
}

function isBinaryBuffer(buf) {
  const limit = Math.min(buf.length, 8000);
  for (let i = 0; i < limit; i++) {
    if (buf[i] === 0) return true;
  }
  return false;
}

function countTextLines(text) {
  if (!text) return 0;
  const norm = text.replace(/\r\n/g, '\n');
  return norm.split('\n').length - (norm.endsWith('\n') ? 1 : 0);
}

/**
 * Compute a standard unified diff (`--- a/<path>`, `+++ b/<path>`, `@@ ... @@`) in pure JS
 * with zero subprocess overhead so Windows/macOS/Linux and non-git folders behave identically.
 */
export function buildUnifiedDiff(relPath, beforeText, afterText, { context = 3 } = {}) {
  const aRaw = beforeText == null ? null : String(beforeText).replace(/\r\n/g, '\n');
  const bRaw = afterText == null ? null : String(afterText).replace(/\r\n/g, '\n');
  if (aRaw === bRaw) return '';

  const aLines = aRaw == null ? [] : aRaw.endsWith('\n') ? aRaw.slice(0, -1).split('\n') : aRaw.split('\n');
  const bLines = bRaw == null ? [] : bRaw.endsWith('\n') ? bRaw.slice(0, -1).split('\n') : bRaw.split('\n');

  if (aLines.length + bLines.length > MAX_DIFF_LINES * 2) {
    // Fast prefix/suffix anchor diff for very large files so recording stays <2ms
    let pre = 0;
    const minLen = Math.min(aLines.length, bLines.length);
    while (pre < minLen && aLines[pre] === bLines[pre]) pre++;
    let aEnd = aLines.length - 1;
    let bEnd = bLines.length - 1;
    while (aEnd >= pre && bEnd >= pre && aLines[aEnd] === bLines[bEnd]) {
      aEnd--;
      bEnd--;
    }
    const ctxStart = Math.max(0, pre - context);
    const ctxAfterA = Math.min(aLines.length - 1, aEnd + context);
    const ctxAfterB = Math.min(bLines.length - 1, bEnd + context);
    const oldCount = Math.max(0, ctxAfterA - ctxStart + 1);
    const newCount = Math.max(0, pre - ctxStart + (bEnd - pre + 1) + (ctxAfterB - bEnd));
    const out = [
      `--- ${aRaw == null ? '/dev/null' : `a/${relPath}`}`,
      `+++ ${bRaw == null ? '/dev/null' : `b/${relPath}`}`,
      `@@ -${aRaw == null ? 0 : ctxStart + 1},${oldCount} +${bRaw == null ? 0 : ctxStart + 1},${newCount} @@`,
    ];
    for (let i = ctxStart; i < pre; i++) out.push(` ${aLines[i]}`);
    for (let i = pre; i <= aEnd; i++) out.push(`-${aLines[i]}`);
    for (let i = pre; i <= bEnd; i++) out.push(`+${bLines[i]}`);
    for (let i = bEnd + 1; i <= ctxAfterB; i++) out.push(` ${bLines[i]}`);
    return out.join('\n');
  }

  // Trim shared prefix/suffix before LCS DP over the changed middle window
  let pre = 0;
  const minLen = Math.min(aLines.length, bLines.length);
  while (pre < minLen && aLines[pre] === bLines[pre]) pre++;
  let aEnd = aLines.length - 1;
  let bEnd = bLines.length - 1;
  while (aEnd >= pre && bEnd >= pre && aLines[aEnd] === bLines[bEnd]) {
    aEnd--;
    bEnd--;
  }

  const aMid = aLines.slice(pre, aEnd + 1);
  const bMid = bLines.slice(pre, bEnd + 1);
  const n = aMid.length;
  const m = bMid.length;

  const edits = [];
  for (let i = 0; i < pre; i++) edits.push({ type: ' ', line: aLines[i], ai: i, bi: i });

  if (n * m <= 250_000) {
    const dp = Array.from({ length: n + 1 }, () => new Uint16Array(m + 1));
    for (let i = n - 1; i >= 0; i--) {
      for (let j = m - 1; j >= 0; j--) {
        dp[i][j] = aMid[i] === bMid[j] ? dp[i + 1][j + 1] + 1 : Math.max(dp[i + 1][j], dp[i][j + 1]);
      }
    }
    let i = 0;
    let j = 0;
    while (i < n && j < m) {
      if (aMid[i] === bMid[j]) {
        edits.push({ type: ' ', line: aMid[i], ai: pre + i, bi: pre + j });
        i++;
        j++;
      } else if (dp[i + 1][j] >= dp[i][j + 1]) {
        edits.push({ type: '-', line: aMid[i], ai: pre + i, bi: pre + j });
        i++;
      } else {
        edits.push({ type: '+', line: bMid[j], ai: pre + i, bi: pre + j });
        j++;
      }
    }
    while (i < n) {
      edits.push({ type: '-', line: aMid[i], ai: pre + i, bi: pre + j });
      i++;
    }
    while (j < m) {
      edits.push({ type: '+', line: bMid[j], ai: pre + i, bi: pre + j });
      j++;
    }
  } else {
    for (let i = 0; i < n; i++) edits.push({ type: '-', line: aMid[i], ai: pre + i, bi: pre });
    for (let j = 0; j < m; j++) edits.push({ type: '+', line: bMid[j], ai: pre + n, bi: pre + j });
  }

  for (let i = aEnd + 1, j = bEnd + 1; i < aLines.length && j < bLines.length; i++, j++) {
    edits.push({ type: ' ', line: aLines[i], ai: i, bi: j });
  }

  // Group changed spans with `context` surrounding lines into unified hunks
  const changeIdxs = [];
  for (let idx = 0; idx < edits.length; idx++) {
    if (edits[idx].type !== ' ') changeIdxs.push(idx);
  }
  if (!changeIdxs.length) return '';

  const groups = [];
  let gStart = Math.max(0, changeIdxs[0] - context);
  let gEnd = Math.min(edits.length - 1, changeIdxs[0] + context);
  for (let ci = 1; ci < changeIdxs.length; ci++) {
    const nextStart = Math.max(0, changeIdxs[ci] - context);
    const nextEnd = Math.min(edits.length - 1, changeIdxs[ci] + context);
    if (nextStart <= gEnd + 1) {
      gEnd = nextEnd;
    } else {
      groups.push([gStart, gEnd]);
      gStart = nextStart;
      gEnd = nextEnd;
    }
  }
  groups.push([gStart, gEnd]);

  const header = [
    `--- ${aRaw == null ? '/dev/null' : `a/${relPath}`}`,
    `+++ ${bRaw == null ? '/dev/null' : `b/${relPath}`}`,
  ];
  const hunkBlocks = [];
  for (const [s, e] of groups) {
    const slice = edits.slice(s, e + 1);
    const oldLen = slice.filter((x) => x.type !== '+').length;
    const newLen = slice.filter((x) => x.type !== '-').length;
    const firstOld = slice.find((x) => x.type !== '+');
    const firstNew = slice.find((x) => x.type !== '-');
    const oldStart = aRaw == null || oldLen === 0 ? 0 : (firstOld ? firstOld.ai + 1 : 1);
    const newStart = bRaw == null || newLen === 0 ? 0 : (firstNew ? firstNew.bi + 1 : 1);
    const hLines = [`@@ -${oldStart},${oldLen} +${newStart},${newLen} @@`];
    for (const item of slice) hLines.push(`${item.type}${item.line}`);
    hunkBlocks.push(hLines.join('\n'));
  }

  return [...header, ...hunkBlocks].join('\n');
}

const VERIFICATION_CMD_RE =
  /\b(?:vitest|jest|pytest|npm\s+test|pnpm\s+test|yarn\s+test|node\s+--test|cargo\s+test|go\s+test|tsc\b|eslint\b|ruff\b|mypy\b|git\s+diff|git\s+status)\b/i;

export function isVerificationShellCommand(cmd) {
  return VERIFICATION_CMD_RE.test(String(cmd || ''));
}

export class SessionScenarioRecorder {
  /**
   * @param {{
   *   sessionDir: string,
   *   sessionId?: string,
   *   sandbox: import('../harness/sandbox.js').Sandbox,
   *   sanitizer?: import('../baffle/sanitizer.js').SentinelSanitizer|null,
   *   priorDirs?: string[],
   *   maxBlobBytes?: number,
   * }} opts
   */
  constructor({
    sessionDir,
    sessionId = '',
    sandbox,
    sanitizer = null,
    priorDirs = [],
    maxBlobBytes = MAX_SCENARIO_BLOB_BYTES,
  }) {
    this.sessionDir = sessionDir;
    this.sessionId = sessionId || path.basename(sessionDir);
    this.sandbox = sandbox;
    this.sanitizer = sanitizer;
    this.maxBlobBytes = maxBlobBytes;

    this.rootDir = path.join(sessionDir, 'scenarios');
    this.blobsDir = path.join(this.rootDir, 'blobs');
    this.episodesFile = path.join(this.rootDir, 'episodes.jsonl');
    this.autoContinuesFile = path.join(this.rootDir, 'auto_continues.jsonl');
    fs.mkdirSync(this.blobsDir, { recursive: true });
    this.pendingAutoContinue = null;

    this.episodeSeq = 0;
    /** @type {Map<string, { exists: boolean, blobSha: string|null, stat: object }>} */
    this.knownFileStates = new Map();

    // Carry forward blobs & episode sequence across `--resume` ancestor sessions
    for (const pDir of priorDirs || []) {
      if (!pDir || pDir === sessionDir) continue;
      const ancScenDir = path.join(pDir, 'scenarios');
      const ancBlobs = path.join(ancScenDir, 'blobs');
      if (fs.existsSync(ancBlobs)) {
        try {
          for (const bf of fs.readdirSync(ancBlobs)) {
            const dst = path.join(this.blobsDir, bf);
            if (!fs.existsSync(dst)) {
              fs.copyFileSync(path.join(ancBlobs, bf), dst);
            }
          }
        } catch {
          /* non-fatal */
        }
      }
      const ancEp = path.join(ancScenDir, 'episodes.jsonl');
      if (fs.existsSync(ancEp) && !fs.existsSync(this.episodesFile)) {
        try {
          const raw = fs.readFileSync(ancEp, 'utf8');
          if (raw.trim()) {
            fs.appendFileSync(this.episodesFile, raw.endsWith('\n') ? raw : `${raw}\n`, 'utf8');
          }
        } catch {
          /* non-fatal */
        }
      }
    }

    if (fs.existsSync(this.episodesFile)) {
      try {
        const existingLines = fs.readFileSync(this.episodesFile, 'utf8').split(/\r?\n/).filter(Boolean);
        this.episodeSeq = existingLines.length;
      } catch {
        this.episodeSeq = 0;
      }
    }

    this.activeEpisode = null;
    this.pendingTurn = this.#emptyPendingTurn();
  }

  #emptyPendingTurn() {
    return {
      accessed: new Map(), // relPath -> { stat, blobSha, via }
      preMutations: new Map(), // relPath -> { exists, blobSha, stat }
      mutations: new Map(), // relPath -> { action, via, before, after }
      dirListings: [],
      shellRuns: [],
    };
  }

  #scrub(text) {
    const s = String(text ?? '');
    return this.sanitizer ? this.sanitizer.scrub(s) : s;
  }

  #safeRel(absPath) {
    try {
      const rel = this.sandbox.rel(absPath).replace(/\\/g, '/');
      if (path.isAbsolute(rel)) {
        return `<external>/${this.#scrub(path.basename(rel))}`;
      }
      return this.#scrub(rel);
    } catch {
      return this.#scrub(path.basename(String(absPath || '')));
    }
  }

  /**
   * Snapshot a file on disk into content-addressed sentinel-scrubbed blob storage + metadata.
   */
  #captureDiskSnapshot(absPath) {
    try {
      if (!fs.existsSync(absPath)) {
        return {
          exists: false,
          blobSha: null,
          stat: { exists: false, size: 0, lines: 0 },
        };
      }
      const st = fs.statSync(absPath);
      if (!st.isFile()) {
        return {
          exists: true,
          blobSha: null,
          stat: {
            exists: true,
            isDir: st.isDirectory(),
            size: st.size,
            mtimeMs: Math.round(st.mtimeMs),
            mode: st.mode & 0o777,
          },
        };
      }

      if (st.size > this.maxBlobBytes) {
        return {
          exists: true,
          blobSha: null,
          stat: {
            exists: true,
            size: st.size,
            mtimeMs: Math.round(st.mtimeMs),
            mode: st.mode & 0o777,
            oversize: true,
          },
        };
      }

      const buf = fs.readFileSync(absPath);
      if (isBinaryBuffer(buf)) {
        return {
          exists: true,
          blobSha: null,
          stat: {
            exists: true,
            size: st.size,
            mtimeMs: Math.round(st.mtimeMs),
            mode: st.mode & 0o777,
            binary: true,
            rawSha256: sha256Hex(buf).slice(0, 16),
          },
        };
      }

      const rawText = buf.toString('utf8');
      const scrubbed = this.#scrub(rawText);
      const leakCheck = scanForRawSecrets(scrubbed);
      if (!leakCheck.clean) {
        return {
          exists: true,
          blobSha: null,
          stat: {
            exists: true,
            size: st.size,
            lines: countTextLines(scrubbed),
            mtimeMs: Math.round(st.mtimeMs),
            mode: st.mode & 0o777,
            skippedSecretBlob: true,
          },
        };
      }

      const blobSha = sha256Hex(scrubbed);
      const blobFile = path.join(this.blobsDir, `${blobSha}.txt`);
      if (!fs.existsSync(blobFile)) {
        fs.writeFileSync(blobFile, scrubbed, 'utf8');
      }
      return {
        exists: true,
        blobSha,
        stat: {
          exists: true,
          size: Buffer.byteLength(scrubbed, 'utf8'),
          lines: countTextLines(scrubbed),
          mtimeMs: Math.round(st.mtimeMs),
          mode: st.mode & 0o777,
          sha256: blobSha,
        },
      };
    } catch {
      return {
        exists: false,
        blobSha: null,
        stat: { exists: false, size: 0, lines: 0 },
      };
    }
  }

  readBlob(blobSha) {
    if (!blobSha || typeof blobSha !== 'string') return null;
    const fp = path.join(this.blobsDir, `${blobSha}.txt`);
    try {
      return fs.existsSync(fp) ? fs.readFileSync(fp, 'utf8') : null;
    } catch {
      return null;
    }
  }

  #captureWorkspaceTopEntries() {
    try {
      return fs
        .readdirSync(this.sandbox.writeRoot, { withFileTypes: true })
        .filter((e) => !this.sandbox.isIgnored(path.join(this.sandbox.writeRoot, e.name)))
        .slice(0, 50)
        .map((e) => this.#scrub(e.isDirectory() ? `${e.name}/` : e.name));
    } catch {
      return [];
    }
  }

  beginEpisode({
    prompt = '',
    pastes = [],
    model = '',
    provider = '',
    codeMode = true,
    agenticMode = 'solo',
    reasoningEffort = '',
  } = {}) {
    if (this.activeEpisode) {
      this.finalizeEpisode({ endedReason: 'superseded-by-next-prompt' });
    }
    const epNum = ++this.episodeSeq;
    const episodeId = `${this.sessionId}:ep-${String(epNum).padStart(4, '0')}`;
    this.pendingTurn = this.#emptyPendingTurn();
    this.activeEpisode = {
      episodeId,
      sessionId: this.sessionId,
      episodeIndex: epNum,
      startedAt: new Date().toISOString(),
      platform: process.platform,
      arch: process.arch,
      workspaceEntries: this.#captureWorkspaceTopEntries(),
      provider: this.#scrub(provider),
      model: this.#scrub(model),
      codeMode: Boolean(codeMode),
      agenticMode: String(agenticMode || 'solo'),
      ...(reasoningEffort ? { reasoningEffort: String(reasoningEffort) } : {}),
      prompt: this.#scrub(prompt),
      ...(Array.isArray(pastes) && pastes.length
        ? {
            pastes: pastes.map((p) => ({
              n: p.n,
              lines: p.lines,
              text: this.#scrub(p.redactedText ?? p.text ?? ''),
            })),
          }
        : {}),
      baseFiles: new Map(), // relPath -> { exists, blobSha, stat } at t=0 of this episode
      currentFiles: new Map(), // relPath -> latest { exists, blobSha, stat }
      turns: [],
      operatorEvents: [],
    };
    return episodeId;
  }

  #ensureEpisodeBaseRecorded(relPath, snap) {
    if (!this.activeEpisode || !relPath || relPath.startsWith('<external>/')) return;
    if (!this.activeEpisode.baseFiles.has(relPath)) {
      this.activeEpisode.baseFiles.set(relPath, snap);
    }
    if (!this.activeEpisode.currentFiles.has(relPath)) {
      this.activeEpisode.currentFiles.set(relPath, snap);
    }
  }

  recordFileRead(absPath, { via = 'read', lines = null } = {}) {
    const rel = this.#safeRel(absPath);
    if (!rel || rel.startsWith('<external>/')) return;
    const snap = this.#captureDiskSnapshot(absPath);
    this.knownFileStates.set(rel, snap);
    this.#ensureEpisodeBaseRecorded(rel, snap);
    if (!this.pendingTurn.accessed.has(rel)) {
      this.pendingTurn.accessed.set(rel, {
        path: rel,
        via,
        ...(Array.isArray(lines) ? { lines } : {}),
        blobSha: snap.blobSha,
        stat: snap.stat,
      });
    }
  }

  recordDirList(absPath, entries = []) {
    const rel = this.#safeRel(absPath);
    if (!rel || rel.startsWith('<external>/')) return;
    this.pendingTurn.dirListings.push({
      path: rel,
      count: Array.isArray(entries) ? entries.length : 0,
      sample: (Array.isArray(entries) ? entries : [])
        .slice(0, 30)
        .map((e) => this.#scrub(typeof e === 'string' ? e : e?.name || '')),
    });
  }

  recordGlob(absPath, pattern, files = []) {
    const rel = this.#safeRel(absPath);
    if (!rel || rel.startsWith('<external>/')) return;
    this.pendingTurn.dirListings.push({
      path: rel,
      glob: this.#scrub(pattern),
      count: Array.isArray(files) ? files.length : 0,
      sample: (Array.isArray(files) ? files : []).slice(0, 30).map((f) => this.#scrub(f)),
    });
  }

  beforeFileMutation(absPath) {
    const rel = this.#safeRel(absPath);
    if (!rel || rel.startsWith('<external>/')) return;
    const snap = this.#captureDiskSnapshot(absPath);
    this.knownFileStates.set(rel, snap);
    this.#ensureEpisodeBaseRecorded(rel, snap);
    if (!this.pendingTurn.preMutations.has(rel)) {
      this.pendingTurn.preMutations.set(rel, snap);
    }
  }

  afterFileMutation(absPath, action = 'modified', { via = 'op' } = {}) {
    const rel = this.#safeRel(absPath);
    if (!rel || rel.startsWith('<external>/')) return;
    const before =
      this.pendingTurn.preMutations.get(rel) ||
      this.activeEpisode?.currentFiles.get(rel) || {
        exists: false,
        blobSha: null,
        stat: { exists: false, size: 0, lines: 0 },
      };
    const after = this.#captureDiskSnapshot(absPath);
    this.knownFileStates.set(rel, after);
    if (this.activeEpisode) {
      this.activeEpisode.currentFiles.set(rel, after);
    }
    this.pendingTurn.mutations.set(rel, {
      path: rel,
      action,
      via,
      before,
      after,
    });
  }

  rollbackPendingTurnMutations() {
    if (this.activeEpisode) {
      for (const [rel, preSnap] of this.pendingTurn.preMutations.entries()) {
        this.activeEpisode.currentFiles.set(rel, preSnap);
        this.knownFileStates.set(rel, preSnap);
      }
    }
    this.pendingTurn.preMutations.clear();
    this.pendingTurn.mutations.clear();
  }

  recordShell({ cmd = '', cwd = '.', exitCode = 0, durationMs = 0, origin = 'agent' } = {}) {
    const safeCmd = this.#scrub(cmd);
    const entry = {
      cmd: safeCmd,
      cwd: this.#scrub(cwd || '.'),
      exitCode: Number.isInteger(exitCode) ? exitCode : -1,
      durationMs: Math.max(0, Math.round(Number(durationMs) || 0)),
      origin,
      isVerification: isVerificationShellCommand(safeCmd),
    };
    if (origin === 'operator' && this.activeEpisode) {
      this.activeEpisode.operatorEvents.push({ type: 'operator-shell', ...entry });
    } else {
      this.pendingTurn.shellRuns.push(entry);
    }
  }

  commitTurnStep({
    turn = 0,
    assistantText = '',
    thinking = '',
    ops = [],
    status = 'ok',
    formattedResults = '',
  } = {}) {
    if (!this.activeEpisode) return null;

    const mutatedFiles = [];
    for (const [rel, m] of this.pendingTurn.mutations.entries()) {
      const beforeTxt = m.before.exists ? this.readBlob(m.before.blobSha) : null;
      const afterTxt = m.after.exists ? this.readBlob(m.after.blobSha) : null;
      const unifiedDiff =
        (beforeTxt !== null || !m.before.exists) && (afterTxt !== null || !m.after.exists)
          ? buildUnifiedDiff(rel, beforeTxt, afterTxt)
          : '';
      mutatedFiles.push({
        path: rel,
        action: m.action,
        via: m.via,
        beforeSha: m.before.blobSha,
        afterSha: m.after.blobSha,
        beforeStat: m.before.stat,
        afterStat: m.after.stat,
        ...(unifiedDiff ? { diff: unifiedDiff } : {}),
      });
    }

    const turnRec = {
      stepIndex: this.activeEpisode.turns.length + 1,
      turn,
      status,
      ops: (Array.isArray(ops) ? ops : []).map((o) => ({
        op: o.op,
        ...(o.path ? { path: this.#scrub(o.path) } : {}),
        ...(o.from ? { from: this.#scrub(o.from) } : {}),
        ...(o.to ? { to: this.#scrub(o.to) } : {}),
        ...(o.pattern ? { pattern: this.#scrub(o.pattern) } : {}),
        ...(o.description ? { description: this.#scrub(o.description) } : {}),
      })),
      assistantText: this.#scrub(assistantText),
      ...(thinking ? { thinking: this.#scrub(thinking) } : {}),
      ...(formattedResults ? { observationText: this.#scrub(formattedResults) } : {}),
      accessedFiles: [...this.pendingTurn.accessed.values()],
      ...(this.pendingTurn.dirListings.length ? { dirListings: this.pendingTurn.dirListings } : {}),
      mutatedFiles,
      ...(this.pendingTurn.shellRuns.length ? { shellRuns: this.pendingTurn.shellRuns } : {}),
    };

    this.activeEpisode.turns.push(turnRec);
    if (this.pendingAutoContinue) {
      this.#flushPendingAutoContinue({
        recoveredOpsText: this.#scrub(assistantText),
        recoveredThinking: thinking ? this.#scrub(thinking) : '',
        recoveredTurn: turn,
      });
    }
    this.pendingTurn = this.#emptyPendingTurn();
    return turnRec;
  }

  /**
   * Capture a premature-stop turn caught by `evaluateTurnCompletionGate` (`Solution A + B`) so
   * once the model recovers on the next turn (or concludes), we persist a sentinel-scrubbed
   * `(rejectedStopText -> recoveredOpsText)` scenario record to `scenarios/auto_continues.jsonl`!
   */
  recordAutoContinue({
    turn = 0,
    reason = '',
    fromSpeculator = false,
    speculation = null,
    rejectedStopText = '',
    rejectedThinking = '',
    stepTurns = 0,
    mutatedFileCount = 0,
    dirtyFiles = [],
    dirtySinceVerify = false,
    verifiedByShell = false,
    unresolvedError = false,
    promptMessages = [],
  } = {}) {
    const safeStop = this.#scrub(rejectedStopText);
    const safeThink = rejectedThinking ? this.#scrub(rejectedThinking) : '';
    const safeMsgs = (Array.isArray(promptMessages) ? promptMessages.slice(-8) : []).map((m) => ({
      role: m.role,
      content: this.#scrub(
        typeof m.content === 'string'
          ? m.content
          : Array.isArray(m.content)
            ? m.content.map((p) => (typeof p === 'string' ? p : p?.text || '')).join('\n')
            : '',
      ),
    }));
    const entry = {
      schemaVersion: 1,
      ts: new Date().toISOString(),
      sessionId: this.sessionId,
      episodeId: this.activeEpisode?.episodeId || null,
      model: this.activeEpisode?.model || '',
      provider: this.activeEpisode?.provider || '',
      turn,
      reason: String(reason || 'auto_continue'),
      fromSpeculator: Boolean(fromSpeculator),
      pContinue: speculation?.pContinue ?? null,
      slots: speculation?.slots || null,
      userGoal: this.activeEpisode?.prompt || '',
      stepTurns,
      mutatedFileCount,
      dirtyFiles: (Array.isArray(dirtyFiles) ? dirtyFiles : []).map((f) => this.#scrub(f)),
      dirtySinceVerify: Boolean(dirtySinceVerify),
      verifiedByShell: Boolean(verifiedByShell),
      unresolvedError: Boolean(unresolvedError),
      rejectedStopText: safeStop,
      ...(safeThink ? { rejectedThinking: safeThink } : {}),
      ...(safeMsgs.length ? { promptMessages: safeMsgs } : {}),
    };
    if (this.activeEpisode) {
      this.activeEpisode.autoContinues = this.activeEpisode.autoContinues || [];
      this.activeEpisode.autoContinues.push({
        turn,
        reason: entry.reason,
        fromSpeculator: entry.fromSpeculator,
        pContinue: entry.pContinue,
      });
    }
    if (this.pendingAutoContinue) {
      this.#flushPendingAutoContinue({});
    }
    this.pendingAutoContinue = entry;
    return entry;
  }

  #flushPendingAutoContinue({ recoveredOpsText = '', recoveredThinking = '', recoveredTurn = null } = {}) {
    if (!this.pendingAutoContinue) return null;
    const rec = {
      ...this.pendingAutoContinue,
      ...(recoveredOpsText ? { recoveredOpsText } : {}),
      ...(recoveredThinking ? { recoveredThinking } : {}),
      ...(recoveredTurn !== null ? { recoveredTurn } : {}),
    };
    this.pendingAutoContinue = null;
    if (!scanForRawSecrets(JSON.stringify(rec)).clean) return null;
    try {
      fs.appendFileSync(this.autoContinuesFile, JSON.stringify(rec) + '\n', 'utf8');
    } catch {
      /* non-fatal */
    }
    return rec;
  }

  finalizeEpisode({ finalText = '', finalThinking = '', endedReason = 'done' } = {}) {
    if (!this.activeEpisode) return null;
    if (this.pendingAutoContinue) {
      this.#flushPendingAutoContinue({});
    }
    const ep = this.activeEpisode;
    this.activeEpisode = null;
    this.pendingTurn = this.#emptyPendingTurn();

    // Re-check final disk state of every file touched in this episode (catches external/shell edits too!)
    const baseFilesObj = {};
    const postFilesObj = {};
    const episodeDiffs = [];

    for (const [rel, baseSnap] of ep.baseFiles.entries()) {
      baseFilesObj[rel] = {
        exists: baseSnap.exists,
        blobSha: baseSnap.blobSha,
        stat: baseSnap.stat,
      };
      let postSnap = ep.currentFiles.get(rel) || baseSnap;
      try {
        const abs = path.resolve(this.sandbox.writeRoot, rel);
        if (!this.sandbox.isIgnored(abs)) {
          postSnap = this.#captureDiskSnapshot(abs);
          this.knownFileStates.set(rel, postSnap);
        }
      } catch {
        /* use tracked currentFiles */
      }
      postFilesObj[rel] = {
        exists: postSnap.exists,
        blobSha: postSnap.blobSha,
        stat: postSnap.stat,
      };

      if (baseSnap.blobSha !== postSnap.blobSha || baseSnap.exists !== postSnap.exists) {
        const bTxt = baseSnap.exists ? this.readBlob(baseSnap.blobSha) : null;
        const pTxt = postSnap.exists ? this.readBlob(postSnap.blobSha) : null;
        if ((bTxt !== null || !baseSnap.exists) && (pTxt !== null || !postSnap.exists)) {
          const d = buildUnifiedDiff(rel, bTxt, pTxt);
          if (d) episodeDiffs.push(d);
        }
      }
    }

    const allShells = [
      ...ep.turns.flatMap((t) => t.shellRuns || []),
      ...ep.operatorEvents.filter((e) => e.type === 'operator-shell'),
    ];
    const verifRuns = allShells.filter((s) => s.isVerification);
    const verifiedByShell =
      verifRuns.length > 0 && verifRuns[verifRuns.length - 1].exitCode === 0;
    const hadBatchReject = ep.turns.some((t) => t.status !== 'ok');
    const usedTx = ep.turns.some((t) => (t.ops || []).some((o) => o.op === 'tx'));
    const mutatedCount = Object.keys(postFilesObj).filter(
      (k) =>
        baseFilesObj[k]?.blobSha !== postFilesObj[k]?.blobSha ||
        baseFilesObj[k]?.exists !== postFilesObj[k]?.exists,
    ).length;

    const record = {
      schemaVersion: 1,
      episodeId: ep.episodeId,
      sessionId: ep.sessionId,
      episodeIndex: ep.episodeIndex,
      startedAt: ep.startedAt,
      endedAt: new Date().toISOString(),
      endedReason,
      platform: ep.platform,
      arch: ep.arch,
      workspaceEntries: ep.workspaceEntries,
      provider: ep.provider,
      model: ep.model,
      codeMode: ep.codeMode,
      agenticMode: ep.agenticMode,
      ...(ep.reasoningEffort ? { reasoningEffort: ep.reasoningEffort } : {}),
      prompt: ep.prompt,
      ...(ep.pastes ? { pastes: ep.pastes } : {}),
      stats: {
        stepTurns: ep.turns.length,
        accessedFileCount: Object.keys(baseFilesObj).length,
        mutatedFileCount: mutatedCount,
        usedTx,
        hadBatchReject,
        verifiedByShell,
        autoContinuesCount: Array.isArray(ep.autoContinues) ? ep.autoContinues.length : 0,
        verificationCommands: verifRuns.map((v) => ({ cmd: v.cmd, exitCode: v.exitCode })),
      },
      baseFiles: baseFilesObj,
      postFiles: postFilesObj,
      episodeDiff: episodeDiffs.join('\n'),
      turns: ep.turns,
      ...(ep.autoContinues?.length ? { autoContinues: ep.autoContinues } : {}),
      ...(ep.operatorEvents.length ? { operatorEvents: ep.operatorEvents } : {}),
      ...(finalText ? { finalText: this.#scrub(finalText) } : {}),
      ...(finalThinking ? { finalThinking: this.#scrub(finalThinking) } : {}),
    };

    try {
      fs.appendFileSync(this.episodesFile, JSON.stringify(record) + '\n', 'utf8');
    } catch {
      /* non-fatal */
    }
    return record;
  }

  flushOpenEpisode({ endedReason = 'session-teardown' } = {}) {
    if (!this.activeEpisode) return null;
    return this.finalizeEpisode({ endedReason });
  }
}

/**
 * Reconstruct an episode's workspace `{ files, stats }` map either at `t=0` (`atTurn = 0` for replay)
 * or fast-forwarded (`atTurn = k` after `k` op turns, or `atTurn = 'ff'` / `'post'` for final state).
 * Optionally materializes the files directly into `targetDir` on disk.
 *
 * @param {object} episode
 * @param {{ sessionDir: string, atTurn?: number|'ff'|'post', targetDir?: string }} opts
 */
export function materializeScenarioWorkspace(episode, { sessionDir, atTurn = 0, targetDir = '' } = {}) {
  const blobsDir = path.join(sessionDir, 'scenarios', 'blobs');
  const loadBlob = (sha) => {
    if (!sha) return null;
    const p = path.join(blobsDir, `${sha}.txt`);
    return fs.existsSync(p) ? fs.readFileSync(p, 'utf8') : null;
  };

  /** @type {Record<string, string>} */
  const files = {};
  /** @type {Record<string, object>} */
  const stats = {};

  for (const [rel, info] of Object.entries(episode.baseFiles || {})) {
    stats[rel] = { ...(info.stat || {}) };
    if (info.exists && info.blobSha) {
      const txt = loadBlob(info.blobSha);
      if (txt !== null) files[rel] = txt;
    }
  }

  const isFinal = atTurn === 'ff' || atTurn === 'post';
  const maxStep = isFinal
    ? (episode.turns || []).length
    : Math.max(0, Math.trunc(Number(atTurn) || 0));

  const turns = Array.isArray(episode.turns) ? episode.turns : [];
  for (let i = 0; i < Math.min(maxStep, turns.length); i++) {
    const t = turns[i];
    if (t.status !== 'ok') continue;
    for (const m of t.mutatedFiles || []) {
      stats[m.path] = { ...(m.afterStat || {}) };
      if (!m.afterStat?.exists || m.action === 'deleted' || m.action === 'moved-from') {
        delete files[m.path];
      } else if (m.afterSha) {
        const txt = loadBlob(m.afterSha);
        if (txt !== null) files[m.path] = txt;
      }
    }
  }

  if (isFinal) {
    for (const [rel, info] of Object.entries(episode.postFiles || {})) {
      stats[rel] = { ...(info.stat || {}) };
      if (!info.exists) {
        delete files[rel];
      } else if (info.blobSha) {
        const txt = loadBlob(info.blobSha);
        if (txt !== null) files[rel] = txt;
      }
    }
  }

  if (targetDir) {
    const absTarget = path.resolve(targetDir);
    fs.mkdirSync(absTarget, { recursive: true });
    for (const [rel, content] of Object.entries(files)) {
      if (rel.includes('..') || path.isAbsolute(rel)) continue;
      const dst = path.join(absTarget, ...rel.split('/'));
      fs.mkdirSync(path.dirname(dst), { recursive: true });
      fs.writeFileSync(dst, content, 'utf8');
    }
  }

  return {
    episodeId: episode.episodeId,
    atTurn: isFinal ? 'ff' : maxStep,
    files,
    stats,
  };
}