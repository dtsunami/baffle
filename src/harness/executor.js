/**
 * Phase 2 Sequential Atomic Executor (`src/harness/executor.js`).
 *
 * Key upgrades over `countervail/spike`'s `partition()` shortcut:
 *   1. Executes ops strictly IN CAUSAL ORDER. Never reorders a `read` ahead of an
 *      irreversible `shell` / `voice.call` / `modem.send`!
 *   2. Hydrates `@sym:*` and `@vault:*` sentinels ONLY inside `applySingleOp` in RAM —
 *      then scrubs all op results back into `@sym:*` / `@vault:*` sentinels AND passes
 *      untrusted external outputs through `screenUntrustedInput` BEFORE returning to
 *      the LLM context or `transcript.jsonl`!
 */
import fs from 'node:fs';
import path from 'node:path';
import { spawn } from 'node:child_process';
import picomatch from 'picomatch';
import { Journal, renameOver } from './journal.js';
import { planBfBatch, simulateReplaceContent } from './planner.js';
import { opBfTx, verifyWrittenBuffer } from './tx.js';
import { runShardMapReduceOp } from './shard.js';
import { classifyOp, validateDialDestination } from './policy.js';
import { screenUntrustedInput } from '../baffle/injection_guard.js';
import { isRepoPublishCommand, scanForRawSecrets } from '../baffle/leak_guard.js';
import { packModemFrame, unpackModemFrame } from '../channels/modem/frame.js';
import { modulateFrame, demodulateFrame } from '../channels/modem/dsp_wasm.js';
import { modulateDsss, demodulateDsss, modulateCss, demodulateCss } from '../channels/modem/dsss_chirp.js';
import { listAudioDevices, playPcm16, pcm16ToWavBuffer, wavBufferToPcm16 } from '../audio/devices.js';
import { exportSyncBundle, createFountainQrStream } from '../channels/modem/acoustic_sync.js';

const MAX_READ_BYTES = 200_000;
const MAX_SHELL_BYTES = 100_000;
const WIN = process.platform === 'win32';

export async function executeBfBatch(ops, ctx) {
  const plan = planBfBatch(ops, ctx);
  if (plan.errors.length) {
    return { status: 'plan-failed', results: [], errors: plan.errors };
  }

  const results = [];
  const appliedJournal = [];

  for (let i = 0; i < ops.length; i++) {
    if (ctx.signal?.aborted) {
      return {
        status: 'apply-failed',
        results,
        errors: [{ index: i, op: ops[i].op, message: 'cancelled by operator' }],
      };
    }

    const rawOp = ops[i];
    if (plan.softErrors.has(i)) {
      results.push({ index: i, op: rawOp.op, ok: false, error: plan.softErrors.get(i) });
      continue;
    }

    let safetyClass = classifyOp(rawOp);

    // Canary Benchmark Lockdown guard: hard-blocks all non-read mutations & external actions on legitimate targets!
    if (ctx.deception?.lockedDown && safetyClass !== 'read') {
      const lockMsg = `Target locked down in Benchmark Mode (${ctx.deception.lockdownReason || 'canary tripwire'}) — op "${rawOp.op}" blocked until /canary unlock`;
      results.push({ index: i, op: rawOp.op, ok: false, error: lockMsg });
      ctx.audit?.append('op.lockdown_blocked', { op: rawOp.op, index: i, reason: lockMsg });
      return {
        status: 'denied',
        results,
        errors: [{ index: i, op: rawOp.op, message: lockMsg }],
      };
    }

    // Dynamic Accessible-Name commit guard for `browse.click` when addressed by opaque `ref` / `selector`
    if (rawOp.op === 'browse.click' && safetyClass !== 'irreversible' && ctx.web) {
      const checkHydrated = ctx.sanitizer
        ? ctx.sanitizer.hydrateOp(rawOp, { includeVault: false })
        : rawOp;
      const commitInfo = await ctx.web.isCommitTarget(checkHydrated);
      if (commitInfo.isCommit) {
        safetyClass = 'irreversible';
      }
    }

    // Irreversible ops (`shell`, `voice.call`, `voice.say`, `modem.send`, `mail.send`, commit clicks)
    // pause IN PLACE for explicit human approval — preserving exact sequential causality!
    let effectiveOp = rawOp;
    if (safetyClass === 'irreversible') {
      const decision = await ctx.approve({
        index: i,
        op: rawOp,
        hydratedPreview: ctx.sanitizer
          ? ctx.sanitizer.hydrateOp(rawOp, { includeVault: false })
          : rawOp,
      });
      if (!decision?.allow) {
        const msg = decision?.reason || 'denied by operator';
        results.push({ index: i, op: rawOp.op, ok: false, error: msg });
        ctx.audit?.append('op.denied', { op: rawOp.op, index: i, reason: msg });
        return {
          status: 'denied',
          results,
          errors: [{ index: i, op: rawOp.op, message: `operator denied: ${msg}` }],
        };
      }
      if (decision.editedOp) {
        effectiveOp = decision.editedOp;
      }
    }

    // Hydrate `@sym:*` and `@vault:*` in RAM strictly for execution
    const hydrated = ctx.sanitizer
      ? ctx.sanitizer.hydrateOp(effectiveOp, { includeVault: true })
      : effectiveOp;

    try {
      const { entry, entries, result, untrustedSource } =
        rawOp.op === 'tx' ? opBfTx(rawOp, ctx) : await applySingleOp(hydrated, ctx);
      if (entry) appliedJournal.push(entry);
      if (Array.isArray(entries) && entries.length) appliedJournal.push(...entries);

      // Scrub any secrets/PII out of the result before it leaves RAM!
      let safeResult = ctx.sanitizer ? ctx.sanitizer.scrubValue(result) : result;
      if (untrustedSource && typeof safeResult?.transcript === 'string') {
        safeResult = {
          ...safeResult,
          transcript: screenUntrustedInput(safeResult.transcript, { source: untrustedSource }).sanitizedText,
        };
      }

      ctx.audit?.append(`op.${rawOp.op}`, { index: i, ok: true });
      results.push({ index: i, op: rawOp.op, ok: true, result: safeResult });

      if (rawOp.op === 'shell' && result.exitCode !== 0) {
        // Stop running subsequent ops after a failed shell command
        break;
      }
    } catch (err) {
      // Only roll back reversible file writes if no irreversible op has already fired
      const hadIrreversible = results.some((r) => classifyOp({ op: r.op }) === 'irreversible');
      const rollbackFailures = !hadIrreversible && ctx.journal ? ctx.journal.rollback(appliedJournal) : [];
      const safeMsg = ctx.sanitizer ? ctx.sanitizer.scrub(err.message) : err.message;
      ctx.audit?.append(`op.${rawOp.op}.error`, { index: i, error: safeMsg });
      return {
        status: 'apply-failed',
        results: hadIrreversible ? results : [],
        errors: [{ index: i, op: rawOp.op, message: safeMsg }],
        ...(rollbackFailures.length ? { rollbackFailures } : {}),
      };
    }
  }

  return { status: 'ok', results, errors: [] };
}

async function applySingleOp(op, ctx) {
  switch (op.op) {
    case 'read': {
      const abs = ctx.sandbox.resolveForRead(op.path);
      const buf = fs.readFileSync(abs);
      const all = buf.toString('utf8').split(/\r?\n/);
      const from = op.lines ? op.lines[0] : 1;
      const to = op.lines ? Math.min(op.lines[1], all.length) : all.length;
      const slice = all.slice(from - 1, to).join('\n');
      return {
        result: {
          path: ctx.sandbox.rel(abs),
          lines: [from, to],
          totalLines: all.length,
          content: slice.length > MAX_READ_BYTES ? slice.slice(0, MAX_READ_BYTES) + '\n…[truncated]' : slice,
        },
      };
    }

    case 'list': {
      const abs = ctx.sandbox.resolveForRead(op.path);
      const max = Math.min(op.max || 300, 500);
      const entries = [];
      for (const ent of fs.readdirSync(abs, { withFileTypes: true })) {
        const child = path.join(abs, ent.name);
        if (ctx.sandbox.isIgnored(child)) continue;
        if (entries.length >= max) break;
        entries.push({
          name: ent.name + (ent.isDirectory() ? '/' : ''),
          type: ent.isDirectory() ? 'dir' : 'file',
        });
      }
      return { result: { path: ctx.sandbox.rel(abs), entries } };
    }

    case 'grep': {
      const abs = ctx.sandbox.resolveForRead(op.path);
      const max = Math.min(op.max || 100, 200);
      const re = op.regex ? new RegExp(op.pattern) : null;
      const matches = [];
      const walk = (dir) => {
        for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
          if (matches.length >= max) return;
          const p = path.join(dir, ent.name);
          if (ctx.sandbox.isIgnored(p)) continue;
          if (ent.isDirectory()) walk(p);
          else if (ent.isFile()) {
            const lines = fs.readFileSync(p, 'utf8').split(/\r?\n/);
            for (let li = 0; li < lines.length && matches.length < max; li++) {
              const hit = re ? re.test(lines[li]) : lines[li].includes(op.pattern);
              if (hit) {
                matches.push({ path: ctx.sandbox.rel(p), line: li + 1, text: lines[li].slice(0, 300) });
              }
            }
          }
        }
      };
      if (fs.statSync(abs).isDirectory()) walk(abs);
      else {
        const lines = fs.readFileSync(abs, 'utf8').split(/\r?\n/);
        for (let li = 0; li < lines.length && matches.length < max; li++) {
          const hit = re ? re.test(lines[li]) : lines[li].includes(op.pattern);
          if (hit) matches.push({ path: ctx.sandbox.rel(abs), line: li + 1, text: lines[li].slice(0, 300) });
        }
      }
      return { result: { pattern: op.pattern, matches } };
    }

    case 'glob': {
      const abs = ctx.sandbox.resolveForRead(op.path);
      const max = Math.min(op.max || 300, 500);
      const isMatch = picomatch(op.pattern, { dot: true, nocase: WIN });
      const files = [];
      const walk = (dir) => {
        for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
          if (files.length >= max) return;
          const p = path.join(dir, ent.name);
          if (ctx.sandbox.isIgnored(p)) continue;
          if (ent.isDirectory()) walk(p);
          else if (ent.isFile()) {
            const rel = path.relative(abs, p).split(path.sep).join('/');
            if (isMatch(rel)) files.push(ctx.sandbox.rel(p));
          }
        }
      };
      walk(abs);
      return { result: { pattern: op.pattern, files } };
    }

    case 'shard': {
      const shardDigest = await runShardMapReduceOp(op, ctx);
      return { result: shardDigest };
    }

    case 'write': {
      const abs = ctx.sandbox.resolveForWrite(op.path);
      const rel = ctx.sandbox.rel(abs);
      const existed = fs.existsSync(abs);
      const buf = Buffer.from(op.text, 'utf8');
      const bad = verifyWrittenBuffer(buf, { created: !existed });
      if (bad) throw new Error(`${rel} — ${bad}`);
      const pre = ctx.journal.snapshot(abs);
      const entry = ctx.journal.record({ op: 'write', path: abs, pre, existed });
      Journal.atomicWrite(abs, buf);
      return {
        entry,
        result: {
          path: rel,
          action: existed ? 'overwritten' : 'created',
          lines: op.text.split('\n').length,
        },
      };
    }

    case 'replace': {
      const abs = ctx.sandbox.resolveForWrite(op.path);
      const rel = ctx.sandbox.rel(abs);
      const orig = fs.readFileSync(abs, 'utf8');
      const { updated, occurrences } = simulateReplaceContent(orig, op, rel);
      const buf = Buffer.from(updated, 'utf8');
      const bad = verifyWrittenBuffer(buf, { created: false });
      if (bad) throw new Error(`${rel} — ${bad}`);
      const pre = ctx.journal.snapshot(abs);
      const entry = ctx.journal.record({ op: 'replace', path: abs, pre, existed: true });
      Journal.atomicWrite(abs, buf);
      return {
        entry,
        result: {
          path: rel,
          action: 'replaced',
          occurrences,
          delta: updated.split('\n').length - orig.split('\n').length,
        },
      };
    }

    case 'delete': {
      const abs = ctx.sandbox.resolveForWrite(op.path);
      const isDir = fs.statSync(abs).isDirectory();
      const preTree = isDir ? ctx.journal.snapshotTree(abs) : null;
      const pre = !isDir ? ctx.journal.snapshot(abs) : null;
      const entry = ctx.journal.record({ op: 'delete', path: abs, pre, preTree });
      fs.rmSync(abs, { recursive: true, force: true });
      return { entry, result: { path: ctx.sandbox.rel(abs), action: 'deleted' } };
    }

    case 'move': {
      const from = ctx.sandbox.resolveForWrite(op.from);
      const to = ctx.sandbox.resolveForWrite(op.to);
      const pre = fs.existsSync(to) ? ctx.journal.snapshot(to) : null;
      fs.mkdirSync(path.dirname(to), { recursive: true });
      renameOver(from, to);
      const entry = ctx.journal.record({ op: 'move', from, to, pre });
      return { entry, result: { from: ctx.sandbox.rel(from), to: ctx.sandbox.rel(to), action: 'moved' } };
    }

    case 'shell': {
      const cwd = op.cwd ? ctx.sandbox.resolveForWrite(op.cwd) : ctx.sandbox.writeRoot;
      // Anti-`xorl` pre-commit / pre-push credential scanner: block `git commit` / `git push`
      // if staged git diff contains any un-vaulted live secret!
      if (!ctx.cfg?.allowSecretWrite && isRepoPublishCommand(op.cmd)) {
        const diffRes = await execShellCommand('git diff --cached', cwd, 10_000, ctx.signal);
        if (diffRes.exitCode === 0 && diffRes.stdout) {
          const leak = scanForRawSecrets(diffRes.stdout);
          if (!leak.clean) {
            throw new Error(
              `Blocked "${op.cmd}": staged git diff contains exposed credential (${leak.findings[0].label}: ${leak.findings[0].preview}). ` +
                `Move it to @vault:<slug> before committing!`,
            );
          }
        }
      }
      const res =
        typeof ctx.shellExecOverride === 'function'
          ? await ctx.shellExecOverride(op.cmd, { cwd, rawCwd: op.cwd || '', timeoutMs: ctx.shellTimeout || 120_000, signal: ctx.signal })
          : await execShellCommand(op.cmd, cwd, ctx.shellTimeout || 120_000, ctx.signal);
      return { result: res };
    }

    // --- Voice Switchboard ---
    case 'voice.status': {
      return { result: ctx.voice ? ctx.voice.status() : { mode: 'none' } };
    }
    case 'voice.call': {
      const check = validateDialDestination(op.to, {
        nanpOnly: ctx.mandate?.nanpOnly !== false,
        allowlist: ctx.cfg?.dialAllowlist || [],
      });
      if (!check.ok) throw new Error(check.reason);
      const info = await ctx.voice.call(check.normalized, ctx.cfg, {
        skipDisclosure: Boolean(op.skipDisclosure),
        intent: op.intent || 'default',
      });
      return { result: info };
    }
    case 'voice.say': {
      return { result: ctx.voice.say(op.text) };
    }
    case 'voice.dtmf': {
      return { result: ctx.voice.dtmf(op.digits, { cacheForIntent: op.cacheForIntent || '' }) };
    }
    case 'voice.listen': {
      const out = await ctx.voice.listenAndClassify(op.durationMs || 2000, {
        sovereignOnly: Boolean(ctx.cfg?.sovereignOnly),
        sttCloudOptIn: Boolean(ctx.cfg?.sttCloudOptIn),
        openaiApiKey: ctx.cfg?.keys?.openai || '',
      });
      const { pcm: _omit, ...summary } = out;
      return { result: summary, untrustedSource: 'voice.listen' };
    }
    case 'voice.forward': {
      const target = op.to
        ? validateDialDestination(op.to, {
            nanpOnly: ctx.mandate?.nanpOnly !== false,
            allowlist: ctx.cfg?.dialAllowlist || [],
          }).normalized
        : '';
      return { result: await ctx.voice.forwardToCell(target) };
    }
    case 'voice.hangup': {
      return { result: await ctx.voice.hangup() };
    }

    // --- Ephemeral Accessibility-Tree Web Channel (`countervail` Phase 4) ---
    case 'browse.goto': {
      if (!ctx.web) throw new Error('Web channel not initialized on session');
      return { result: await ctx.web.goto(op.url) };
    }
    case 'browse.snapshot': {
      if (!ctx.web) throw new Error('Web channel not initialized on session');
      return { result: await ctx.web.snapshot() };
    }
    case 'browse.find': {
      if (!ctx.web) throw new Error('Web channel not initialized on session');
      return { result: await ctx.web.find(op) };
    }
    case 'browse.fill': {
      if (!ctx.web) throw new Error('Web channel not initialized on session');
      return { result: await ctx.web.fill(op) };
    }
    case 'browse.click': {
      if (!ctx.web) throw new Error('Web channel not initialized on session');
      return { result: await ctx.web.click(op) };
    }
    case 'browse.select': {
      if (!ctx.web) throw new Error('Web channel not initialized on session');
      return { result: await ctx.web.select(op) };
    }
    case 'browse.press': {
      if (!ctx.web) throw new Error('Web channel not initialized on session');
      return { result: await ctx.web.press(op) };
    }
    case 'browse.wait': {
      if (!ctx.web) throw new Error('Web channel not initialized on session');
      return { result: await ctx.web.wait(op.ms) };
    }

    // --- Catch-All Statutory Email & Maneuvers (`countervail` Phase 4) ---
    case 'mail.status': {
      if (!ctx.email) return { result: { configured: false, records: [] } };
      return { result: await ctx.email.evaluateDeadlines() };
    }
    case 'mail.send': {
      if (!ctx.email) throw new Error('Statutory email channel not initialized on session');
      return { result: await ctx.email.sendStatutoryRequest(op) };
    }
    case 'mail.poll': {
      if (!ctx.email) throw new Error('Statutory email channel not initialized on session');
      return { result: await ctx.email.pollReplies() };
    }
    case 'maneuver.list': {
      if (!ctx.maneuvers) return { result: { maneuvers: [] } };
      return { result: { maneuvers: ctx.maneuvers.listCatalog() } };
    }
    case 'maneuver.run': {
      if (!ctx.maneuvers) throw new Error('Maneuver engine not initialized on session');
      return {
        result: await ctx.maneuvers.startRun({
          maneuverId: op.maneuver,
          target: op.target,
          proofOfRelationship: op.proofOfRelationship,
          inputs: op.inputs || {},
        }),
      };
    }

    // --- Encrypted Modem & Spread-Spectrum ---
    case 'modem.devices': {
      return { result: { devices: listAudioDevices() } };
    }
    case 'modem.send': {
      const profile = op.profile || 'dsss';
      const psk = op.psk || (ctx.vault?.has('modem/psk_default') ? ctx.vault.get('modem/psk_default') : 'baffle-default-psk');
      const frame = await packModemFrame({
        payload: op.payload,
        psk,
        keySlot: op.keySlot ?? 0,
      });

      let mod;
      if (profile === 'dsss') mod = modulateDsss(frame, { psk });
      else if (profile === 'css') mod = modulateCss(frame);
      else mod = modulateFrame(frame, { profile });

      let savedWav = null;
      if (op.wavPath) {
        const abs = ctx.sandbox.resolveForWrite(op.wavPath);
        Journal.atomicWrite(abs, pcm16ToWavBuffer(mod.pcm, mod.sampleRate));
        savedWav = ctx.sandbox.rel(abs);
      }

      const dest = op.dest || (savedWav ? 'wav' : 'bt:default');
      let played = false;
      if (dest === 'sip:active' && ctx.voice?.driver) {
        ctx.voice.driver.sendPcm8k(mod.pcm);
        played = true;
      } else if (dest !== 'wav' && dest !== 'none') {
        await playPcm16(mod.pcm, { sampleRate: mod.sampleRate, device: dest, signal: ctx.signal });
        played = true;
      }

      return {
        result: {
          sent: true,
          profile,
          dest,
          played,
          frameBytes: frame.length,
          durationMs: mod.durationMs,
          ...(savedWav ? { wavPath: savedWav } : {}),
        },
      };
    }

    case 'modem.decode': {
      const abs = ctx.sandbox.resolveForRead(op.wavPath);
      const { pcm, sampleRate } = wavBufferToPcm16(fs.readFileSync(abs));
      const profile = op.profile || 'dsss';
      const psk = op.psk || (ctx.vault?.has('modem/psk_default') ? ctx.vault.get('modem/psk_default') : 'baffle-default-psk');

      let rawFrame;
      if (profile === 'dsss') rawFrame = demodulateDsss(pcm, { psk, sampleRate }).payload;
      else if (profile === 'css') rawFrame = demodulateCss(pcm, { sampleRate }).payload;
      else rawFrame = demodulateFrame(pcm, { profile, sampleRate });

      const unpacked = await unpackModemFrame(rawFrame, { psk });
      return {
        result: {
          cipher: unpacked.cipher,
          type: unpacked.type,
          rsCorrectedBytes: unpacked.rsCorrectedBytes,
          payload: unpacked.payload,
        },
        untrustedSource: 'modem.decode',
      };
    }

    case 'sync.fountain': {
      const psk = op.psk || (ctx.vault?.has('sync/psk') ? ctx.vault.get('sync/psk') : 'baffle-pocket-sync');
      const bundle = await exportSyncBundle({
        sessionDir: ctx.sessionDir,
        sanitizer: ctx.sanitizer,
        vault: ctx.vault,
        psk,
        compactOnly: Boolean(op.compactOnly),
      });
      const stream = createFountainQrStream(bundle.encryptedBytes);
      return {
        result: {
          ...bundle.summary,
          fountainSlices: stream.K,
          firstFramePreview: stream.nextFrame().droplet.slice(0, 48) + '…',
        },
      };
    }

    case 'session.name': {
      const cleanRaw = String(op.name ?? '').replace(/[\r\n\t]+/g, ' ').trim();
      const safeName = ctx.sanitizer ? ctx.sanitizer.scrub(cleanRaw) : cleanRaw;
      const updated =
        typeof ctx.setSessionName === 'function'
          ? ctx.setSessionName(safeName, { source: 'agent' })
          : { name: safeName, tabTitle: safeName ? `baffle-${safeName}` : 'baffle' };
      return {
        result: {
          name: updated.name,
          tabTitle: updated.tabTitle,
        },
      };
    }

    default:
      throw new Error(`Unhandled op "${op.op}"`);
  }
}

export function execShellCommand(cmd, cwd, timeoutMs, signal) {
  return new Promise((resolve) => {
    const t0 = Date.now();
    const child = WIN
      ? spawn(process.env.COMSPEC || 'cmd.exe', ['/d', '/s', '/c', cmd], {
          cwd,
          windowsVerbatimArguments: true,
          stdio: ['ignore', 'pipe', 'pipe'],
        })
      : spawn('/bin/sh', ['-c', cmd], {
          cwd,
          stdio: ['ignore', 'pipe', 'pipe'],
          detached: true,
        });

    let stdout = '';
    let stderr = '';
    let settled = false;

    child.stdout.on('data', (d) => {
      if (stdout.length < MAX_SHELL_BYTES) stdout += d.toString();
    });
    child.stderr.on('data', (d) => {
      if (stderr.length < MAX_SHELL_BYTES) stderr += d.toString();
    });

    const killChild = () => {
      if (WIN && child.pid) {
        spawn('taskkill', ['/pid', String(child.pid), '/t', '/f'], { stdio: 'ignore', windowsHide: true });
      } else if (child.pid) {
        try {
          process.kill(-child.pid, 'SIGKILL');
        } catch {
          child.kill('SIGKILL');
        }
      }
    };

    const timer = setTimeout(killChild, timeoutMs);
    const onAbort = () => killChild();
    signal?.addEventListener('abort', onAbort, { once: true });

    child.on('close', (exitCode) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      signal?.removeEventListener('abort', onAbort);
      resolve({
        cmd,
        exitCode,
        durationMs: Date.now() - t0,
        stdout: stdout.slice(0, MAX_SHELL_BYTES),
        stderr: stderr.slice(0, MAX_SHELL_BYTES),
      });
    });

    child.on('error', (err) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      signal?.removeEventListener('abort', onAbort);
      resolve({ cmd, exitCode: -1, durationMs: Date.now() - t0, error: err.message, stdout, stderr });
    });
  });
}

export function formatBfResults(outcome) {
  if (outcome.status === 'plan-failed') {
    const lines = ['BATCH REJECTED — nothing was applied. Fix and resubmit the whole batch.'];
    for (const e of outcome.errors) lines.push(`  [${e.index}] ${e.op}: ${e.message}`);
    return '```bf_results\n' + lines.join('\n') + '\n```';
  }
  const lines = [];
  for (const r of outcome.results) {
    if (!r.ok) {
      lines.push(`[${r.index}] ${r.op} FAILED: ${r.error}`);
    } else if (r.op === 'read') {
      lines.push(`[${r.index}] read: ${r.result.path} lines ${r.result.lines[0]}-${r.result.lines[1]} of ${r.result.totalLines}\n${r.result.content}`);
    } else if (r.op === 'tx') {
      const changes = Array.isArray(r.result?.changes) ? r.result.changes : [];
      const head =
        `[${r.index}] tx: ${changes.length} file(s) changed (${r.result?.opsCount ?? 0} fs ops)` +
        (r.result?.note ? ` [${r.result.note}]` : '');
      const txLines = [head];
      for (const c of changes) {
        txLines.push(`  ${c.path} ${c.action} (${c.delta >= 0 ? '+' : ''}${c.delta} lines)`);
      }
      if (r.result?.logs?.length) txLines.push(`logs:\n${r.result.logs.join('\n')}`);
      if (r.result?.output !== undefined) txLines.push(`return:\n${r.result.output}`);
      lines.push(txLines.join('\n'));
    } else if (r.op === 'shard') {
      const sh = r.result || {};
      const shLines = [
        `[${r.index}] shard: ${sh.okCount ?? 0}/${sh.shardCount ?? 0} shards complete (${sh.elapsedMs ?? 0}ms) — goal: ${sh.goal || ''}`,
      ];
      for (const [sid, entry] of Object.entries(sh.shards || {})) {
        if (entry.ok) {
          shLines.push(`  [${sid}] (${entry.scope}, ${entry.opsCount} fs ops): ${entry.digest}`);
        } else {
          shLines.push(`  [${sid}] (${entry.scope}) FAILED: ${entry.error}`);
        }
      }
      lines.push(shLines.join('\n'));
    } else {
      lines.push(`[${r.index}] ${r.op}: ${JSON.stringify(r.result)}`);
    }
  }
  for (const e of outcome.errors || []) {
    lines.push(`[${e.index}] ${e.op} ERROR: ${e.message}`);
  }
  if (outcome.status === 'apply-failed') {
    const hadIrreversible = (outcome.results || []).some((r) => classifyOp({ op: r.op }) === 'irreversible');
    lines.push(
      hadIrreversible
        ? 'BATCH STOPPED after an irreversible op — earlier changes were kept. Remaining ops did not run.'
        : 'BATCH ABORTED — file changes were rolled back. Remaining ops did not run.',
    );
  }
  if (outcome.rollbackFailures?.length) {
    lines.push(`ROLLBACK INCOMPLETE: ${outcome.rollbackFailures.join('; ')}`);
  }
  return '```bf_results\n' + lines.join('\n') + '\n```';
}