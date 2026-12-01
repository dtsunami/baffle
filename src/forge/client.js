/**
 * Local Host Controller & Telemetry Streamer for `baffle forge train` (`src/forge/client.js`).
 *
 * Mirrors `blenderbot/src/blenderbot/splats/client.py`:
 *   1. Spawns `baffle_modal/forge_trainer.py` with structured `BAFFLE_FORGE_EVENT {...}` parsing.
 *   2. Persists every scalar telemetry tick locally to `~/.baffle/forge_jobs/<jobId>/telemetry.jsonl`
 *      + `meta.json` so `/forge diag` and resume bursts work offline!
 *   3. Pushes live mid-training controls (`paused`, `stop_early`, `stop_phase`, `save_checkpoint`,
 *      `lr_scale`) into `modal.Dict("baffle-forge-ctl")` without interrupting GPU kernels!
 */
import { EventEmitter } from 'node:events';
import { spawn, spawnSync } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { resolveModalRunner, resolveHfModelId } from '../baffle/modal_ephemeral.js';
import {
  setModalPythonCmd,
  trackModalChildPid,
  untrackModalChildPid,
  trackModalAppId,
  untrackModalAppId,
  stopModalAppsSync,
} from '../baffle/modal_reaper.js';
import { resolveBaffleHome } from '../session/bootstrap.js';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const TRAINER_SCRIPT = path.resolve(HERE, '..', '..', 'baffle_modal', 'forge_trainer.py');
const ANSI_RE = /\x1b\[[0-9;]*[A-Za-z]/g;

export function makeForgeJobId(adapterName = 'inkling2_bf_ops') {
  const clean = String(adapterName).replace(/[^A-Za-z0-9_-]+/g, '_').slice(0, 28);
  const stamp = new Date().toISOString().slice(11, 19).replace(/:/g, '');
  const rnd = crypto.randomBytes(2).toString('hex');
  return `${clean}_${stamp}_${rnd}`;
}

export function listForgeJobs(home = resolveBaffleHome()) {
  const root = path.join(home, 'forge_jobs');
  if (!fs.existsSync(root)) return [];
  const out = [];
  for (const name of fs.readdirSync(root).sort().reverse()) {
    const jdir = path.join(root, name);
    const metaFile = path.join(jdir, 'meta.json');
    const telemFile = path.join(jdir, 'telemetry.jsonl');
    if (!fs.existsSync(metaFile) && !fs.existsSync(telemFile)) continue;
    try {
      const meta = fs.existsSync(metaFile) ? JSON.parse(fs.readFileSync(metaFile, 'utf8')) : { jobId: name };
      out.push({ ...meta, dir: jdir });
    } catch {
      /* skip */
    }
  }
  return out;
}

export function summarizeForgeTelemetry(jobDir) {
  const telemFile = path.join(jobDir, 'telemetry.jsonl');
  const metaFile = path.join(jobDir, 'meta.json');
  const meta = fs.existsSync(metaFile) ? JSON.parse(fs.readFileSync(metaFile, 'utf8')) : {};
  const sftTicks = [];
  const dpoTicks = [];
  if (fs.existsSync(telemFile)) {
    for (const ln of fs.readFileSync(telemFile, 'utf8').split(/\r?\n/)) {
      if (!ln.trim()) continue;
      try {
        const ev = JSON.parse(ln);
        if (ev.event === 'telemetry') {
          if (ev.phase === 'dpo') dpoTicks.push(ev);
          else sftTicks.push(ev);
        }
      } catch {
        /* ignore */
      }
    }
  }
  const statSeries = (arr) => {
    if (!arr.length) return null;
    const losses = arr.map((t) => t.loss);
    const stepMs = arr.slice(Math.min(1, arr.length - 1)).map((t) => t.step_ms);
    const meanMs = stepMs.reduce((a, b) => a + b, 0) / Math.max(1, stepMs.length);
    return {
      steps: arr.length,
      firstLoss: losses[0],
      lastLoss: losses[losses.length - 1],
      lastEma: arr[arr.length - 1].loss_ema,
      minLoss: Math.min(...losses),
      maxGradNorm: Math.max(...arr.map((t) => t.grad_norm || 0)),
      steadyStepMs: Math.round(meanMs),
      peakVramGiB: Math.max(...arr.map((t) => t.vram_gib || 0)),
      lastRewardMargin: arr[arr.length - 1].reward_margin ?? null,
      lastRewardAcc: arr[arr.length - 1].reward_acc ?? null,
    };
  };
  return {
    jobDir,
    meta,
    sft: statSeries(sftTicks),
    dpo: statSeries(dpoTicks),
  };
}

/**
 * Push a live mid-training control update into `modal.Dict("baffle-forge-ctl")` (`paused`, `stop_early`,
 * `stop_phase`, `save_checkpoint`, `lr_scale`).
 */
export function pushForgeControl(jobId, updates) {
  const runner = resolveModalRunner();
  const pyCmd = runner.prefixArgs[0] === '-m' ? runner.cmd : 'python';
  const pyCode = [
    'import json, sys, time, modal',
    'jid, raw = sys.argv[1], sys.argv[2]',
    'd = modal.Dict.from_name("baffle-forge-ctl", create_if_missing=True)',
    'cur = d.get(jid)',
    'm = dict(cur) if isinstance(cur, dict) else {}',
    'm.update(json.loads(raw))',
    'm["seq"] = int(m.get("seq", 0)) + 1',
    'm["ts"] = round(time.time(), 3)',
    'd[jid] = m',
    'print(json.dumps(m))',
  ].join('; ');

  return new Promise((resolve, reject) => {
    const child = spawn(pyCmd, ['-W', 'ignore', '-c', pyCode, jobId, JSON.stringify(updates)], {
      stdio: ['ignore', 'pipe', 'pipe'],
      windowsHide: true,
      env: { ...process.env, PYTHONUTF8: '1', PYTHONIOENCODING: 'utf-8' },
    });
    let out = '';
    let err = '';
    child.stdout.on('data', (d) => (out += d.toString()));
    child.stderr.on('data', (d) => (err += d.toString()));
    child.on('error', reject);
    child.on('close', (code) => {
      if (code === 0 && out.trim()) {
        try {
          resolve(JSON.parse(out.trim().split(/\r?\n/).pop()));
          return;
        } catch {
          /* fallthrough */
        }
      }
      reject(new Error(err.trim() || `pushForgeControl exited ${code}`));
    });
  });
}

export class ForgeTrainController extends EventEmitter {
  constructor(opts = {}) {
    super();
    const home = opts.home || resolveBaffleHome();
    const dataDir = opts.dataDir || path.join(home, 'forge_data');
    this.baseModel = resolveHfModelId(opts.model || 'inkling-2-mini');
    this.adapterName = opts.adapterName || 'inkling2_26b_bf_ops_v1';
    this.jobId = opts.jobId || makeForgeJobId(this.adapterName);
    this.gpu = opts.gpu || 'rtx-pro-6000';
    this.loraRank = Number(opts.loraRank || 16);
    this.maxSeqLength = Number(opts.maxSeqLength || 8192);
    this.numEpochs = Number(opts.numEpochs || 1);
    this.smokeSteps = Number(opts.smokeSteps || 0);
    this.addSteps = Number(opts.addSteps || 0);
    this.dpoOnly = Boolean(opts.dpoOnly);
    this.mergeOnly = Boolean(opts.mergeOnly);
    this.sftOnlyBackup = Boolean(opts.sftOnlyBackup);
    this.fromAdapter = opts.fromAdapter || '';
    this.mergedName = opts.mergedName || '';
    this.dpoBeta = Number(opts.dpoBeta || 0.25);
    this.dpoLr = Number(opts.dpoLr || 5e-6);
    this.dpoMaxMargin = opts.dpoMaxMargin !== undefined ? Number(opts.dpoMaxMargin) : 4.0;
    this.noHesitantDpo = Boolean(opts.noHesitantDpo);
    this.resumeAdapter = Boolean(
      opts.resumeAdapter || this.addSteps > 0 || this.mergeOnly || this.sftOnlyBackup || this.fromAdapter,
    );
    this.merge16bit = Boolean(opts.merge16bit || this.mergeOnly);
    this.exportGguf = opts.exportGguf || '';
    this.sftFile = opts.sftFile || path.join(dataDir, 'sft_trajectories.jsonl');
    this.dpoFile = opts.noDpo ? '' : opts.dpoFile || path.join(dataDir, 'dpo_pairs.jsonl');

    this.jobDir = path.join(home, 'forge_jobs', this.jobId);
    this.proc = null;
    this.modalAppId = null;
    this.state = 'idle'; // 'idle' | 'starting' | 'running' | 'paused' | 'stopping' | 'done' | 'error'
    this.stage = 'init';
    this.paused = false;
    this.lrScale = 1.0;
    this.gpuInfo = null;
    this.modelInfo = null;
    this.sftTicks = [];
    this.dpoTicks = [];
    this.logs = [];
    this.doneMeta = null;
    this.error = null;
  }

  snapshot() {
    const activeTicks = this.stage.startsWith('dpo') || (this.dpoTicks.length && this.state !== 'idle') ? this.dpoTicks : this.sftTicks;
    const latest = activeTicks[activeTicks.length - 1] || null;
    return {
      jobId: this.jobId,
      adapterName: this.adapterName,
      baseModel: this.baseModel,
      gpu: this.gpu,
      loraRank: this.loraRank,
      maxSeqLength: this.maxSeqLength,
      smokeSteps: this.smokeSteps,
      resumeAdapter: this.resumeAdapter,
      merge16bit: this.merge16bit,
      exportGguf: this.exportGguf,
      state: this.state,
      stage: this.stage,
      paused: this.paused,
      lrScale: this.lrScale,
      modalAppId: this.modalAppId,
      gpuInfo: this.gpuInfo,
      modelInfo: this.modelInfo,
      sftTicks: this.sftTicks,
      dpoTicks: this.dpoTicks,
      latestTick: latest,
      logs: this.logs,
      doneMeta: this.doneMeta,
      error: this.error,
      jobDir: this.jobDir,
    };
  }

  #pushLog(rawLine) {
    const clean = String(rawLine || '').replace(ANSI_RE, '').replace(/\r/g, '').trim();
    if (!clean || clean.includes('DeprecationWarning') || clean.includes('WindowsSelectorEventLoopPolicy')) return;
    const appM = /\b(ap-[A-Za-z0-9]{12,})\b/.exec(clean);
    if (appM && !this.modalAppId) {
      this.modalAppId = appM[1];
      trackModalAppId(this.modalAppId);
    }
    this.logs = [...this.logs.slice(-24), clean];
    this.emit('update', this.snapshot());
  }

  #handleEvent(ev) {
    try {
      fs.mkdirSync(this.jobDir, { recursive: true });
      fs.appendFileSync(path.join(this.jobDir, 'telemetry.jsonl'), JSON.stringify(ev) + '\n');
    } catch {
      /* non-fatal */
    }

    if (ev.event === 'stage') {
      this.stage = ev.stage || this.stage;
      if (ev.stage === 'paused') {
        this.paused = true;
        this.state = 'paused';
      } else if (ev.stage?.endsWith('_resumed')) {
        this.paused = false;
        this.state = 'running';
      } else if (this.state === 'starting') {
        this.state = 'running';
      }
      if (ev.stage === 'gpu_online') {
        this.gpuInfo = { name: ev.gpu, vramGiB: ev.vram_total_gib, hourlyUsd: ev.hourly_usd };
      } else if (ev.stage === 'model_loaded') {
        this.modelInfo = {
          loadSec: ev.load_sec,
          reservedGiB: ev.vram_reserved_gib,
          trainableParams: ev.trainable_params,
          totalParams: ev.total_params,
          resumed: ev.resumed,
        };
      }
    } else if (ev.event === 'telemetry') {
      this.state = 'running';
      this.stage = ev.phase === 'dpo' ? 'dpo_train' : 'sft_train';
      if (ev.phase === 'dpo') this.dpoTicks = [...this.dpoTicks, ev];
      else this.sftTicks = [...this.sftTicks, ev];
    } else if (ev.event === 'checkpoint_saved') {
      this.#pushLog(`✓ Saved mid-run checkpoint (${ev.phase} step ${ev.step}) -> ${ev.path}`);
    } else if (ev.event === 'control_ack') {
      if (ev.lr_scale) this.lrScale = ev.lr_scale;
      this.#pushLog(`✓ Applied live control: ${ev.action} = ${ev.lr_scale ?? ''}`);
    } else if (ev.event === 'done') {
      this.doneMeta = ev;
      this.state = 'done';
      this.stage = 'done';
      try {
        fs.writeFileSync(path.join(this.jobDir, 'meta.json'), JSON.stringify(ev, null, 2) + '\n');
      } catch {
        /* ignore */
      }
    }
    this.emit('event', ev);
    this.emit('update', this.snapshot());
  }

  start() {
    if (!this.mergeOnly && !this.dpoOnly && !fs.existsSync(this.sftFile)) {
      throw new Error(`Missing ${this.sftFile} — run \`baffle forge dataset\` first.`);
    }
    if (this.dpoOnly && (!this.dpoFile || !fs.existsSync(this.dpoFile))) {
      throw new Error(`Missing ${this.dpoFile} — run \`baffle forge dataset\` first.`);
    }
    fs.mkdirSync(this.jobDir, { recursive: true });
    this.state = 'starting';
    this.stage = 'spawning_modal';

    const runner = resolveModalRunner();
    const modalArgs = runner.prefixArgs.map((x) => (x.endsWith('ephemeral_vllm.py') ? TRAINER_SCRIPT : x));
    const fullArgs = [
      ...(runner.prefixArgs[0] === '-m' ? ['-W', 'ignore'] : []),
      ...modalArgs,
      '--job-id',
      this.jobId,
      '--base-model',
      this.baseModel,
      ...(this.sftFile && fs.existsSync(this.sftFile) ? ['--sft-file', this.sftFile] : []),
      ...(this.dpoFile && fs.existsSync(this.dpoFile) ? ['--dpo-file', this.dpoFile] : []),
      '--adapter-name',
      this.adapterName,
      '--gpu',
      this.gpu,
      '--lora-rank',
      String(this.loraRank),
      '--max-seq-length',
      String(this.maxSeqLength),
      '--num-epochs',
      String(this.numEpochs),
      ...(this.smokeSteps > 0 ? ['--smoke-steps', String(this.smokeSteps)] : []),
      ...(this.addSteps > 0 ? ['--add-steps', String(this.addSteps)] : []),
      ...(this.dpoOnly ? ['--dpo-only'] : []),
      ...(this.mergeOnly ? ['--merge-only'] : []),
      ...(this.sftOnlyBackup ? ['--sft-only-backup'] : []),
      ...(this.fromAdapter ? ['--from-adapter', this.fromAdapter] : []),
      ...(this.mergedName ? ['--merged-name', this.mergedName] : []),
      '--dpo-beta',
      String(this.dpoBeta),
      '--dpo-lr',
      String(this.dpoLr),
      '--dpo-max-margin',
      String(this.dpoMaxMargin),
      ...(this.noHesitantDpo ? ['--no-hesitant-dpo'] : []),
      ...(this.resumeAdapter ? ['--resume-adapter'] : []),
      ...(this.merge16bit ? ['--merge-16bit'] : []),
      ...(this.exportGguf ? ['--export-gguf', this.exportGguf] : []),
    ];

    if (runner.prefixArgs[0] === '-m') setModalPythonCmd(runner.cmd);
    return new Promise((resolve, reject) => {
      const child = spawn(runner.cmd, fullArgs, {
        stdio: ['ignore', 'pipe', 'pipe'],
        windowsHide: true,
        env: { ...process.env, PYTHONUTF8: '1', PYTHONIOENCODING: 'utf-8' },
      });
      this.proc = child;
      if (child.pid) trackModalChildPid(child.pid);

      let outBuf = '';
      child.stdout.setEncoding('utf8');
      child.stdout.on('data', (chunk) => {
        outBuf += chunk;
        let nl;
        while ((nl = outBuf.indexOf('\n')) !== -1) {
          const line = outBuf.slice(0, nl).trim();
          outBuf = outBuf.slice(nl + 1);
          if (!line) continue;
          if (line.startsWith('BAFFLE_FORGE_EVENT ')) {
            try {
              this.#handleEvent(JSON.parse(line.slice('BAFFLE_FORGE_EVENT '.length)));
              continue;
            } catch {
              /* fall through to log */
            }
          }
          if (line.startsWith('BAFFLE_FORGE_DONE ')) {
            try {
              const meta = JSON.parse(line.slice('BAFFLE_FORGE_DONE '.length));
              if (!this.doneMeta) this.#handleEvent({ event: 'done', ...meta });
              continue;
            } catch {
              /* ignore */
            }
          }
          this.#pushLog(line);
        }
      });

      child.stderr.setEncoding('utf8');
      child.stderr.on('data', (chunk) => {
        for (const ln of chunk.split(/\r?\n/)) {
          if (ln.trim()) this.#pushLog(ln);
        }
      });

      child.on('error', (err) => {
        this.state = 'error';
        this.error = err.message;
        this.proc = null;
        this.emit('update', this.snapshot());
        reject(err);
      });

      child.on('close', (code) => {
        if (child.pid) untrackModalChildPid(child.pid);
        this.proc = null;
        if (this.aborted) {
          if (this.modalAppId) untrackModalAppId(this.modalAppId);
          this.state = 'done';
          this.stage = 'aborted';
          this.emit('update', this.snapshot());
          resolve(this.snapshot());
        } else if (code === 0 || this.doneMeta) {
          if (this.modalAppId) untrackModalAppId(this.modalAppId);
          this.state = 'done';
          this.emit('update', this.snapshot());
          resolve(this.doneMeta || this.snapshot());
        } else {
          this.state = 'error';
          this.error = this.error || `Trainer exited with code ${code}`;
          this.emit('update', this.snapshot());
          reject(new Error(this.error));
        }
      });
    });
  }

  async togglePause() {
    const next = !this.paused;
    this.paused = next;
    this.emit('update', this.snapshot());
    return pushForgeControl(this.jobId, { paused: next });
  }

  async saveCheckpoint() {
    this.#pushLog('⏳ Requesting mid-run LoRA checkpoint save on next step…');
    return pushForgeControl(this.jobId, { save_checkpoint: true });
  }

  async scaleLr(factor) {
    const next = Math.max(0.05, Math.min(5.0, Number((this.lrScale * factor).toFixed(3))));
    this.lrScale = next;
    this.emit('update', this.snapshot());
    return pushForgeControl(this.jobId, { lr_scale: next });
  }

  async skipCurrentPhase() {
    this.#pushLog('⏭ Requesting early finish of current phase (proceeding to next phase/save)…');
    return pushForgeControl(this.jobId, { stop_phase: true });
  }

  async stopEarlyAndSave() {
    this.state = 'stopping';
    this.#pushLog('⏹ Stopping early — saving & committing trained LoRA adapter after current step…');
    return pushForgeControl(this.jobId, { stop_early: true, paused: false });
  }

  async hardKill() {
    this.aborted = true;
    this.state = 'stopping';
    this.#pushLog('⏹ Aborting remote Modal Forge app & freeing GPU…');

    if (this.proc?.pid && this.proc.exitCode === null) {
      if (process.platform === 'win32') {
        spawnSync('taskkill', ['/pid', String(this.proc.pid), '/t', '/f'], {
          stdio: 'ignore',
          timeout: 4000,
          windowsHide: true,
        });
      } else {
        try {
          this.proc.kill('SIGTERM');
        } catch {
          /* ignore */
        }
      }
    }

    if (this.proc?.pid) untrackModalChildPid(this.proc.pid);

    // Synchronously guarantee remote Modal teardown BEFORE process exit via `stopModalAppsSync`!
    const runner = resolveModalRunner();
    if (runner.prefixArgs[0] === '-m') {
      const targetId = this.modalAppId;
      this.modalAppId = null;
      stopModalAppsSync({
        pyCmd: runner.cmd,
        appIds: targetId ? [targetId] : [],
        sweepBaffleEphemeral: !targetId,
      });
    }
  }
}