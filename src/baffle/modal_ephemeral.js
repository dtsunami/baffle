/**
 * Ephemeral E2EE Modal Multi-GPU Sandbox Manager (`4xH100` & `4xB200`) (`modal_ephemeral.js`).
 *
 * Default configuration targets `deepseek-v4.1-flash-1017` (`deepseek-ai/DeepSeek-V4.1-Flash-1017`)
 * across `4xh100` (`H100:4`, TP=4) or `4xb200` (`B200:4`, TP=4) with OpenRouter-identical
 * real-time token + `<think>` / `reasoning_content` streaming!
 *
 * Security & Ephemerality Guarantees:
 *   1. Zero standing cloud deployment (`modal run`, NEVER `modal deploy`).
 *   2. Outbound prompt JSON is sealed with `X25519` (`crypto_box_seal`) to the container's
 *      RAM-only public key.
 *   3. Inbound SSE/NDJSON response stream is decrypted chunk-by-chunk in real time using the
 *      one-time 32-byte `replyKey` + monotonic sequence AAD (`baffle-stream-seq:<n>`), preventing
 *      chunk injection, reordering, or truncation while Modal's ingress proxy sees opaque ciphertext!
 *   4. Inline `<think>...</think>` state-machine parser ensures reasoning thoughts ALWAYS stream
 *      separately as `{t: 'thinking', delta}` whether vLLM's `deepseek_r1` parser extracted them
 *      into `reasoning_content` OR the checkpoint emitted raw `<think>` tags in `content`!
 */
import { spawn, spawnSync } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { sealToPublicKey, aeadDecrypt, generateX25519Keypair } from '../vault/secretbox.js';
import {
  setModalPythonCmd,
  trackModalChildPid,
  untrackModalChildPid,
  trackModalAppId,
  untrackModalAppId,
  stopModalAppsSync,
} from './modal_reaper.js';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(HERE, '..', '..');
const MODAL_SCRIPT = path.resolve(REPO_ROOT, 'baffle_modal', 'ephemeral_vllm.py');
const WIN = process.platform === 'win32';

/**
 * Automatically locate `baffle/.venv` (installed via `pip install -e .`), system `modal`,
 * or `python -m modal` so `baffle` works seamlessly whether `.venv` is activated or not!
 *
 * @returns {{ cmd: string, prefixArgs: string[] }}
 */
export function resolveModalRunner() {
  // 1. Local `baffle/.venv` created via `python -m venv .venv && pip install -e .`
  const venvPy = WIN
    ? path.join(REPO_ROOT, '.venv', 'Scripts', 'python.exe')
    : path.join(REPO_ROOT, '.venv', 'bin', 'python');
  if (fs.existsSync(venvPy)) {
    return { cmd: venvPy, prefixArgs: ['-m', 'modal', 'run', MODAL_SCRIPT] };
  }

  // 2. Active virtualenv (`VIRTUAL_ENV`)
  if (process.env.VIRTUAL_ENV) {
    const activePy = WIN
      ? path.join(process.env.VIRTUAL_ENV, 'Scripts', 'python.exe')
      : path.join(process.env.VIRTUAL_ENV, 'bin', 'python');
    if (fs.existsSync(activePy)) {
      return { cmd: activePy, prefixArgs: ['-m', 'modal', 'run', MODAL_SCRIPT] };
    }
  }

  // 3. System `python` / `python3` with `modal` module installed
  for (const py of WIN ? ['python', 'py'] : ['python3', 'python']) {
    const chk = spawnSync(py, ['-c', 'import modal'], { stdio: 'ignore', windowsHide: true });
    if (chk.status === 0) {
      return { cmd: py, prefixArgs: ['-m', 'modal', 'run', MODAL_SCRIPT] };
    }
  }

  // 4. Bare `modal` CLI on PATH
  return { cmd: WIN ? 'modal.exe' : 'modal', prefixArgs: ['run', MODAL_SCRIPT] };
}

/**
 * Resolve the Modal CLI command + prefix args (without `run <script>`) so callers like
 * `baffle model teardown` / `modal_reaper.js` can invoke `modal app list --json` and
 * `modal app stop -y <id>` whether Modal is installed in `.venv`, `VIRTUAL_ENV`, system
 * `python -m modal`, or as a standalone `modal` binary on PATH.
 *
 * @returns {{ cmd: string, prefixArgs: string[] }}
 */
export function resolveModalCli() {
  const runner = resolveModalRunner();
  if (runner.prefixArgs[0] === '-m') {
    return { cmd: runner.cmd, prefixArgs: ['-W', 'ignore', '-m', 'modal'] };
  }
  return { cmd: runner.cmd, prefixArgs: [] };
}

export const MODAL_GPU_CONFIGS = {
  'rtx-pro-6000': { gpu: 'rtx-pro-6000', modalSpec: 'RTX-PRO-6000', tp: 1, label: '1× NVIDIA RTX PRO 6000 Blackwell (96 GB GDDR7)' },
  'rtc-pro-6000': { gpu: 'rtx-pro-6000', modalSpec: 'RTX-PRO-6000', tp: 1, label: '1× NVIDIA RTX PRO 6000 Blackwell (96 GB GDDR7)' },
  '1xrtx-pro-6000': { gpu: 'rtx-pro-6000', modalSpec: 'RTX-PRO-6000', tp: 1, label: '1× NVIDIA RTX PRO 6000 Blackwell (96 GB GDDR7)' },
  'l40s': { gpu: 'l40s', modalSpec: 'L40S', tp: 1, label: '1× NVIDIA L40S (48 GB GDDR6)' },
  '1xl40s': { gpu: 'l40s', modalSpec: 'L40S', tp: 1, label: '1× NVIDIA L40S (48 GB GDDR6)' },
  'a100-80gb': { gpu: 'a100-80gb', modalSpec: 'A100-80GB', tp: 1, label: '1× NVIDIA A100 (80 GB HBM2e)' },
  'a100': { gpu: 'a100', modalSpec: 'A100', tp: 1, label: '1× NVIDIA A100 (40 GB HBM2)' },
  '4xh100': { gpu: '4xh100', modalSpec: 'H100:4', tp: 4, label: '4× NVIDIA H100 (320 GB HBM3)' },
  '4xh200': { gpu: '4xh200', modalSpec: 'H200:4', tp: 4, label: '4× NVIDIA H200 (564 GB HBM3e)' },
  '4xb200': { gpu: '4xb200', modalSpec: 'B200:4', tp: 4, label: '4× NVIDIA Blackwell B200 (720 GB HBM3e)' },
  '4xb300': { gpu: '4xb300', modalSpec: 'B300:4', tp: 4, label: '4× NVIDIA Blackwell Ultra B300 (1.15 TB HBM3e)' },
  '2xh100': { gpu: '2xh100', modalSpec: 'H100:2', tp: 2, label: '2× NVIDIA H100 (160 GB HBM3)' },
  '2xh200': { gpu: '2xh200', modalSpec: 'H200:2', tp: 2, label: '2× NVIDIA H200 (282 GB HBM3e)' },
  '2xb200': { gpu: '2xb200', modalSpec: 'B200:2', tp: 2, label: '2× NVIDIA Blackwell B200 (360 GB HBM3e)' },
  '2xb300': { gpu: '2xb300', modalSpec: 'B300:2', tp: 2, label: '2× NVIDIA Blackwell Ultra B300 (576 GB HBM3e)' },
  'h100': { gpu: '1xh100', modalSpec: 'H100', tp: 1, label: '1× NVIDIA H100 (80 GB HBM3)' },
  'h200': { gpu: '1xh200', modalSpec: 'H200', tp: 1, label: '1× NVIDIA H200 (141 GB HBM3e)' },
  'b200': { gpu: '1xb200', modalSpec: 'B200', tp: 1, label: '1× NVIDIA Blackwell B200 (180 GB HBM3e)' },
  'b300': { gpu: '1xb300', modalSpec: 'B300', tp: 1, label: '1× NVIDIA Blackwell Ultra B300 (288 GB HBM3e)' },
  '1xh100': { gpu: '1xh100', modalSpec: 'H100', tp: 1, label: '1× NVIDIA H100 (80 GB HBM3)' },
  '1xh200': { gpu: '1xh200', modalSpec: 'H200', tp: 1, label: '1× NVIDIA H200 (141 GB HBM3e)' },
  '1xb200': { gpu: '1xb200', modalSpec: 'B200', tp: 1, label: '1× NVIDIA Blackwell B200 (180 GB HBM3e)' },
  '1xb300': { gpu: '1xb300', modalSpec: 'B300', tp: 1, label: '1× NVIDIA Blackwell Ultra B300 (288 GB HBM3e)' },
  '8xh100': { gpu: '8xh100', modalSpec: 'H100:8', tp: 8, label: '8× NVIDIA H100 (640 GB HBM3)' },
  '8xh200': { gpu: '8xh200', modalSpec: 'H200:8', tp: 8, label: '8× NVIDIA H200 (1.13 TB HBM3e)' },
  '8xb200': { gpu: '8xb200', modalSpec: 'B200:8', tp: 8, label: '8× NVIDIA Blackwell B200 (1.44 TB HBM3e)' },
  '8xb300': { gpu: '8xb300', modalSpec: 'B300:8', tp: 8, label: '8× NVIDIA Blackwell Ultra B300 (2.30 TB HBM3e)' },
};

import {
  DEFAULT_INKLING_ADAPTER,
  MODAL_MODEL_ALIASES,
  defaultGpuForModel,
  defaultMaxModelLenForConfig,
  getModelSpec,
  resolveHfModelId,
} from './model_specs.js';

export {
  DEFAULT_INKLING_ADAPTER,
  MODAL_MODEL_ALIASES,
  defaultGpuForModel,
  defaultMaxModelLenForConfig,
  getModelSpec,
  resolveHfModelId,
};

export function normalizeGpuPreset(raw = '4xh100') {
  const k = String(raw || '4xh100').trim().toLowerCase();
  if (MODAL_GPU_CONFIGS[k]) return MODAL_GPU_CONFIGS[k];
  return { gpu: raw, modalSpec: raw, tp: raw.includes(':') ? Number(raw.split(':')[1]) || 1 : 1, label: raw };
}

/**
 * Shared HuggingFace token resolver across `ModalEphemeralManager` (inference) and
 * `ForgeTrainController` (`baffle forge cache|inspect|train|merge` headless CLI & REPL).
 *
 * Checks (in priority order):
 *   1. Unlocked `@vault:hf/token`
 *   2. `process.env.{BAFFLE_HF_TOKEN, HF_TOKEN, HUGGING_FACE_HUB_TOKEN}`
 *   3. `~/.baffle/.env` (or `BAFFLE_HOME/.env`), `~/.davai/.env`, `./.env`
 *      — also tolerates common `HT_TOKEN=` typo if it holds an `hf_...` token!
 *   4. `~/.cache/huggingface/token` (or `HF_HOME/token`)
 *
 * @param {{ vault?: any, home?: string, env?: NodeJS.ProcessEnv, cwd?: string }} [opts]
 * @returns {string}
 */
export function discoverLocalHfToken(opts = {}) {
  const { vault = null, env = process.env, cwd = REPO_ROOT } = opts;
  if (vault?.unlocked && vault.has?.('hf/token')) {
    const v = String(vault.get('hf/token') || '').trim();
    if (v) return v;
  }
  for (const k of ['BAFFLE_HF_TOKEN', 'HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN']) {
    if (env[k]?.trim()) return env[k].trim();
  }
  if (env.HT_TOKEN?.trim().startsWith('hf_')) return env.HT_TOKEN.trim();

  const osHome = env.USERPROFILE || env.HOME || '';
  const baffleHome = opts.home || (env.BAFFLE_HOME?.trim() ? path.resolve(env.BAFFLE_HOME.trim()) : osHome ? path.join(osHome, '.baffle') : '');
  const envPaths = [
    baffleHome ? path.join(baffleHome, '.env') : '',
    osHome ? path.join(osHome, '.baffle', '.env') : '',
    osHome ? path.join(osHome, '.davai', '.env') : '',
    cwd ? path.join(cwd, '.env') : '',
    path.join(REPO_ROOT, '.env'),
  ].filter(Boolean);

  const seen = new Set();
  for (const envPath of envPaths) {
    const norm = path.resolve(envPath);
    if (seen.has(norm) || !fs.existsSync(norm)) continue;
    seen.add(norm);
    try {
      const raw = fs.readFileSync(norm, 'utf8');
      const m = /^\s*(?:export\s+)?(?:BAFFLE_HF_TOKEN|HF_TOKEN|HUGGING_FACE_HUB_TOKEN)\s*=\s*['"]?([^'"\r\n#]+)['"]?/m.exec(raw);
      if (m?.[1]?.trim()) return m[1].trim();
      // Catch `HT_TOKEN=hf_...` typo cleanly if the value is clearly a HuggingFace token
      const typo = /^\s*(?:export\s+)?HT_TOKEN\s*=\s*['"]?(hf_[^'"\r\n#\s]+)['"]?/m.exec(raw);
      if (typo?.[1]?.trim()) return typo[1].trim();
    } catch {
      /* ignore */
    }
  }

  const hfCacheCandidates = [
    env.HF_TOKEN_PATH || '',
    env.HF_HOME ? path.join(env.HF_HOME, 'token') : '',
    osHome ? path.join(osHome, '.cache', 'huggingface', 'token') : '',
  ].filter(Boolean);
  for (const tokFile of hfCacheCandidates) {
    if (fs.existsSync(tokFile)) {
      try {
        const tok = fs.readFileSync(tokFile, 'utf8').trim();
        if (tok) return tok;
      } catch {
        /* ignore */
      }
    }
  }
  return '';
}

/**
 * Streaming `<think>...</think>` splitter for open-weight reasoning models.
 * If vLLM already split `reasoning_content`, `feedText` simply passes normal text through;
 * if a new checkpoint like `deepseek-v4.1-flash-1017` emits literal `<think>...</think>` tags
 * in `content`, this splits them cleanly across arbitrary token chunk boundaries!
 */
export class ThinkTagStreamSplitter {
  /**
   * @param {{ startsInThink?: boolean }} [opts]
   */
  constructor(opts = {}) {
    this.inThink = Boolean(opts.startsInThink);
    this.sawNativeReasoning = false;
    this.buf = '';
  }

  /**
   * Call when upstream (`vLLM --reasoning-parser`) already emitted `{t: 'thinking'}` so
   * `startsInThink` does not misclassify normal post-CoT `content` tokens as thinking!
   */
  noteNativeReasoning() {
    if (!this.sawNativeReasoning) {
      this.sawNativeReasoning = true;
      if (this.inThink && !this.buf) this.inThink = false;
    }
  }

  /**
   * @param {string} chunk
   * @returns {{t: 'thinking'|'text', delta: string}[]}
   */
  push(chunk) {
    this.buf += chunk;
    const out = [];

    for (;;) {
      if (!this.inThink) {
        const openIdx = this.buf.indexOf('<think>');
        const orphanCloseIdx = this.buf.indexOf('</think>');
        // If an orphaned `</think>` appears BEFORE any `<think>` (prompt-prefilled `<think>\n`!),
        // treat the span before `</think>` as `thinking` and strip the `</think>` tag cleanly!
        if (orphanCloseIdx !== -1 && (openIdx === -1 || orphanCloseIdx < openIdx)) {
          if (orphanCloseIdx > 0) out.push({ t: 'thinking', delta: this.buf.slice(0, orphanCloseIdx) });
          this.buf = this.buf.slice(orphanCloseIdx + 8).replace(/^\r?\n/, '');
          continue;
        }
        if (openIdx !== -1) {
          if (openIdx > 0) out.push({ t: 'text', delta: this.buf.slice(0, openIdx) });
          this.buf = this.buf.slice(openIdx + 7);
          this.inThink = true;
          continue;
        }
        // Hold back partial `<think` or `</think>` prefix at the tail of `this.buf`
        const hold = Math.max(
          partialSuffixMatch(this.buf, '<think>'),
          partialSuffixMatch(this.buf, '</think>'),
        );
        const safeLen = this.buf.length - hold;
        if (safeLen > 0) {
          out.push({ t: 'text', delta: this.buf.slice(0, safeLen) });
          this.buf = this.buf.slice(safeLen);
        }
        break;
      } else {
        // Strip redundant leading `<think>` if `startsInThink` was true AND model also emitted `<think>`
        if (this.buf.startsWith('<think>')) {
          this.buf = this.buf.slice(7).replace(/^\r?\n/, '');
        }
        const closeIdx = this.buf.indexOf('</think>');
        if (closeIdx !== -1) {
          if (closeIdx > 0) out.push({ t: 'thinking', delta: this.buf.slice(0, closeIdx) });
          // Strip single leading newline right after `</think>\n`
          this.buf = this.buf.slice(closeIdx + 8).replace(/^\r?\n/, '');
          this.inThink = false;
          continue;
        }
        const hold = partialSuffixMatch(this.buf, '</think>');
        const safeLen = this.buf.length - hold;
        if (safeLen > 0) {
          out.push({ t: 'thinking', delta: this.buf.slice(0, safeLen) });
          this.buf = this.buf.slice(safeLen);
        }
        break;
      }
    }
    return out;
  }

  flush() {
    if (!this.buf) return [];
    const rest = this.buf;
    this.buf = '';
    return [{ t: this.inThink ? 'thinking' : 'text', delta: rest }];
  }
}

function partialSuffixMatch(text, tag) {
  const maxCheck = Math.min(text.length, tag.length - 1);
  for (let len = maxCheck; len >= 1; len--) {
    if (text.endsWith(tag.slice(0, len))) return len;
  }
  return 0;
}

export class ModalEphemeralManager {
  constructor({
    defaultModel = 'deepseek-v4.1-flash-1017',
    defaultGpu = '4xh100',
    idleKillSec = 300,
    vault = null,
    modalCommand = null,
    modalArgsPrefix = null,
  } = {}) {
    this.model = resolveHfModelId(defaultModel);
    this.gpuConfig = normalizeGpuPreset(defaultGpu);
    this.idleKillSec = idleKillSec;
    this.vault = vault;
    this.modalCommand = modalCommand;
    this.modalArgsPrefix = modalArgsPrefix; // Overrideable in lifecycle spinup/teardown unit tests!
    this.proc = null;
    this.workerUrl = null;
    /** @type {Buffer|null} worker's RAM-only X25519 public key */
    this.workerPubKey = null;
    this.clientKeypair = null;
    this.startedAt = null;
    this.maxModelLen = defaultMaxModelLenForConfig(this.model, this.gpuConfig.gpu);
    this.configuredMaxModelLen = null;
    this.state = 'stopped'; // 'stopped' | 'spawning' | 'ready' | 'error'
    this.lastError = null;
    this.heartbeatTimer = null;
    /** @type {Set<(ev: object) => void>} */
    this.telemetryListeners = new Set();
    /**
     * Exact spin-up & teardown phase stopwatch (`ms`).
     */
    this.timings = {
      spinupTotalMs: null,
      containerAllocMs: null,
      hfCacheMs: null,
      vllmInitMs: null,
      cachedOffline: null,
      teardownTotalMs: null,
      shutdownRpcMs: null,
      procExitMs: null,
    };
  }

  isReady() {
    return this.state === 'ready' && Boolean(this.workerUrl && this.workerPubKey);
  }

  status() {
    return {
      state: this.state,
      model: this.model,
      lora: this.activeLora || null,
      servingMerged: Boolean(this.servingMerged),
      maxModelLen: this.maxModelLen || 65536,
      reasoningEffort: this.reasoningEffort || null,
      gpu: this.gpuConfig.gpu,
      gpuLabel: this.gpuConfig.label,
      tensorParallel: this.gpuConfig.tp,
      workerUrl: this.workerUrl,
      workerPubKeyBase64: this.workerPubKey ? this.workerPubKey.toString('base64') : null,
      workerPubKeyFp: this.workerPubKey ? this.workerPubKey.subarray(0, 8).toString('hex') : null,
      uptimeSec: this.startedAt ? Math.round((Date.now() - this.startedAt) / 1000) : 0,
      idleKillSec: this.idleKillSec,
      timings: { ...this.timings },
      presets: Object.keys(MODAL_GPU_CONFIGS),
      lastError: this.lastError,
    };
  }

  /**
   * Connect directly to an already-running E2EE endpoint (used in unit tests & custom tunnels).
   */
  attachEndpoint({ url, pubkeyBase64, model, gpu = '4xh100' }) {
    this.workerUrl = url;
    this.workerPubKey = Buffer.from(pubkeyBase64, 'base64');
    if (model) this.model = resolveHfModelId(model);
    this.gpuConfig = normalizeGpuPreset(gpu);
    this.startedAt = Date.now();
    this.state = 'ready';
  }

  /**
   * Spawn the ephemeral Modal Multi-GPU Sandbox (`4xh100` or `4xb200`), wait for its
   * RAM-generated X25519 public key + inside-container tunnel URL handshake, and record
   * phase-by-phase spin-up latency (`spinupTotalMs`, `containerAllocMs`, `hfCacheMs`, `vllmInitMs`).
   */
  #discoverLocalHfToken() {
    return discoverLocalHfToken({ vault: this.vault });
  }

  /**
   * @param {{ model?: string, gpu?: string, maxModelLen?: number, stallTimeoutMs?: number, maxWallMs?: number, onLog?: (l:string)=>void }} [opts]
   */
  async spawn({
    model,
    gpu,
    lora = null,
    loopPasses = 0,
    guidedProtocol = false,
    maxModelLen = undefined,
    stallTimeoutMs = 900_000, // 15 min without ANY log progress = stalled; resets on active HF/vLLM progress!
    maxWallMs = 3_600_000, // 60 min absolute ceiling for huge 400B+ cold downloads
    onLog,
  } = {}) {
    if (this.proc) {
      await this.kill();
    }
    if (model) {
      this.model = resolveHfModelId(model);
      if (!gpu) this.gpuConfig = normalizeGpuPreset(defaultGpuForModel(this.model));
    }
    if (gpu) this.gpuConfig = normalizeGpuPreset(gpu);
    // Preserve any pre-configured `activeLora` (e.g. from `--lora` CLI flag) when `spawn()` is
    // called without an explicit `lora` override, and auto-prefer our fine-tuned Inkling-2
    // `bf_ops` checkpoint (`inkling2_26b_bf_ops_v1` if present on Volume) unless `'none'`/'base' is passed!
    const modelSpec = getModelSpec(this.model);
    if (lora === 'none' || lora === 'base' || lora === false) {
      this.activeLora = null;
    } else if (lora !== undefined && lora !== null) {
      this.activeLora = lora;
    } else if (!this.activeLora && modelSpec.defaultAdapter) {
      this.activeLora = process.env.BAFFLE_MODAL_LORA || modelSpec.defaultAdapter;
    }
    const resolvedCtxLen =
      maxModelLen ||
      this.configuredMaxModelLen ||
      Number(process.env.BAFFLE_MAX_MODEL_LEN || 0) ||
      defaultMaxModelLenForConfig(this.model, this.gpuConfig.gpu);
    this.maxModelLen = resolvedCtxLen;
    this.loopPasses = Number(loopPasses) || 0;
    this.guidedProtocol = Boolean(guidedProtocol);

    const tWall0 = performance.now();
    let tGpuStart = tWall0;
    let coldPrepMs = 0;

    this.state = 'spawning';
    this.lastError = null;
    this.clientKeypair = await generateX25519Keypair();

    // Auto-discover `@vault:hf/token`, `HF_TOKEN`, or `~/.cache/huggingface/token` for fast authenticated Xet pulls!
    const hfToken = this.#discoverLocalHfToken();

    return new Promise((resolve, reject) => {
      const cliFlags = [
        '--model',
        this.model,
        '--gpu',
        this.gpuConfig.gpu,
        '--max-model-len',
        String(resolvedCtxLen),
        '--idle-kill-sec',
        String(this.idleKillSec),
        ...(this.activeLora ? ['--lora', this.activeLora] : []),
        ...(this.loopPasses > 0 ? ['--loop-passes', String(this.loopPasses)] : []),
      ];
      const runner = this.modalCommand
        ? { cmd: this.modalCommand, prefixArgs: this.modalArgsPrefix || ['run', MODAL_SCRIPT] }
        : resolveModalRunner();
      const isRealModal = !this.modalCommand && runner.prefixArgs[0] === '-m';
      if (isRealModal) setModalPythonCmd(runner.cmd);
      const args = [...runner.prefixArgs, ...cliFlags];

      const child = spawn(runner.cmd, args, {
        stdio: ['ignore', 'pipe', 'pipe'],
        windowsHide: true,
        env: {
          ...process.env,
          PYTHONUTF8: '1',
          PYTHONIOENCODING: 'utf-8',
          ...(hfToken ? { BAFFLE_HF_TOKEN: hfToken } : {}),
        },
      });
      this.proc = child;
      if (isRealModal && child.pid) trackModalChildPid(child.pid);

      let buf = '';
      let stallTimer = null;
      const wallTimer = setTimeout(() => {
        if (stallTimer) clearTimeout(stallTimer);
        this.kill().catch(() => {});
        const err = new Error(`Exceeded max wall timeout (${maxWallMs}ms) spawning Modal ${this.gpuConfig.gpu}`);
        this.state = 'error';
        this.lastError = err.message;
        reject(err);
      }, maxWallMs);

      const bumpProgressWatchdog = () => {
        if (stallTimer) clearTimeout(stallTimer);
        stallTimer = setTimeout(() => {
          clearTimeout(wallTimer);
          this.kill().catch(() => {});
          const err = new Error(`Modal ${this.gpuConfig.gpu} spawn stalled with no progress for ${stallTimeoutMs}ms`);
          this.state = 'error';
          this.lastError = err.message;
          reject(err);
        }, stallTimeoutMs);
      };
      bumpProgressWatchdog();

      const clearAllTimers = () => {
        if (stallTimer) clearTimeout(stallTimer);
        clearTimeout(wallTimer);
      };

      const captureAppId = (line) => {
        const appMatch = /\b(ap-[A-Za-z0-9]{12,})\b/.exec(line);
        if (appMatch && !this.modalAppId) {
          this.modalAppId = appMatch[1];
          if (isRealModal) trackModalAppId(this.modalAppId);
        }
      };

      // Modal prints a FATAL runner error and then produces no further output. Without this the
      // progress watchdog sits for its full `stallTimeoutMs` (15 min) after the run is already
      // dead — observed on the Ergo 626 GB pull, where the client died during cache-function
      // shutdown and the harness waited another 15 minutes before reporting a "stall".
      const FATAL_RUNNER_RE =
        /Runner failed with exception|Runner has been shutting down for too long|Function call failed|modal\.exception\.(?:RemoteError|ExecutionError|FunctionTimeoutError)|CUDA out of memory|torch\.OutOfMemoryError/i;

      let fatalSeen = null;
      const noteFatal = (line) => {
        if (fatalSeen || !FATAL_RUNNER_RE.test(line)) return;
        fatalSeen = line.trim().slice(0, 300);
        // Give the child a brief grace window to exit on its own so `close` reports the real code;
        // if it is still alive after that, fail fast rather than waiting out the stall watchdog.
        setTimeout(() => {
          if (this.state !== 'spawning') return;
          clearAllTimers();
          this.kill().catch(() => {});
          this.state = 'error';
          this.lastError = `Modal runner failed during spawn: ${fatalSeen}`;
          reject(new Error(this.lastError));
        }, 15_000).unref?.();
      };

      const handleLine = (line) => {
        bumpProgressWatchdog();
        captureAppId(line);
        noteFatal(line);
        onLog?.(line);
        const g = /^BAFFLE_MODAL_GPU_SPINUP_START\s+(\{.+\})$/.exec(line.trim());
        if (g) {
          try {
            const prep = JSON.parse(g[1]);
            coldPrepMs = Math.round(performance.now() - tWall0);
            tGpuStart = performance.now();
            this.timings.coldPrepMs = coldPrepMs;
            this.timings.wasPreCached = Boolean(prep.wasCached);
          } catch {
            /* ignore */
          }
          return;
        }

        const m = /^BAFFLE_MODAL_READY\s+(\{.+\})$/.exec(line.trim());
        if (m) {
          try {
            const info = JSON.parse(m[1]);
            const spinupTotalMs = Math.max(1, Math.round(performance.now() - tGpuStart));
            const wallSpinupMs = Math.max(1, Math.round(performance.now() - tWall0));
            const hfCacheMs = typeof info.hfCacheMs === 'number' ? info.hfCacheMs : 0;
            const vllmInitMs = typeof info.vllmInitMs === 'number' ? info.vllmInitMs : 0;
            this.timings = {
              ...this.timings,
              coldPrepMs,
              wallSpinupMs,
              spinupTotalMs,
              hfCacheMs,
              vllmInitMs,
              cachedOffline: Boolean(info.cachedOffline),
              containerAllocMs: Math.max(0, spinupTotalMs - hfCacheMs - vllmInitMs),
            };
            this.workerUrl = info.url;
            this.workerPubKey = Buffer.from(info.pubkey, 'base64');
            this.servingMerged = Boolean(info.servingMerged);
            if (typeof info.maxModelLen === 'number' && info.maxModelLen > 0) this.maxModelLen = info.maxModelLen;
            if (info.lora !== undefined) this.activeLora = info.lora || null;
            this.startedAt = Date.now();
            this.state = 'ready';
            clearAllTimers();
            this.#startHeartbeats();
            resolve(this.status());
          } catch (err) {
            clearAllTimers();
            this.state = 'error';
            this.lastError = err.message;
            reject(err);
          }
        }
      };

      child.stdout.setEncoding('utf8');
      child.stdout.on('data', (chunk) => {
        bumpProgressWatchdog();
        buf += chunk;
        let nl;
        while ((nl = buf.indexOf('\n')) !== -1) {
          handleLine(buf.slice(0, nl));
          buf = buf.slice(nl + 1);
        }
      });

      child.stderr.setEncoding('utf8');
      child.stderr.on('data', (chunk) => {
        bumpProgressWatchdog();
        for (const l of chunk.split(/\r?\n/).filter(Boolean)) {
          captureAppId(l);
          noteFatal(l);
          onLog?.(l);
        }
      });

      child.on('error', (err) => {
        clearAllTimers();
        this.state = 'error';
        this.lastError = `Failed to launch 'modal' CLI (install via 'pip install modal && modal setup'): ${err.message}`;
        this.proc = null;
        reject(new Error(this.lastError));
      });

      child.on('close', (code) => {
        clearAllTimers();
        this.#stopHeartbeats();
        if (child.pid) untrackModalChildPid(child.pid);
        if (code === 0 && this.modalAppId) untrackModalAppId(this.modalAppId);
        const wasSpawning = this.state === 'spawning';
        this.proc = null;
        this.workerUrl = null;
        if (this.workerPubKey) this.workerPubKey.fill(0);
        this.workerPubKey = null;
        this.state = 'stopped';
        if (wasSpawning) {
          reject(new Error(`Modal sandbox exited before ready (code ${code})`));
        }
      });
    });
  }

  #startHeartbeats() {
    this.#stopHeartbeats();
    this.heartbeatTimer = setInterval(async () => {
      if (!this.isReady()) return;
      try {
        const hb = await sealToPublicKey(
          JSON.stringify({ op: 'heartbeat', ts: Date.now() }),
          this.workerPubKey,
        );
        await fetch(`${this.workerUrl}/e2ee/heartbeat`, {
          method: 'POST',
          headers: { 'content-type': 'application/json' },
          body: JSON.stringify(hb),
        });
      } catch {
        /* dead-man timer handles prolonged disconnect */
      }
    }, 60_000);
    this.heartbeatTimer.unref?.();
  }

  #stopHeartbeats() {
    if (this.heartbeatTimer) {
      clearInterval(this.heartbeatTimer);
      this.heartbeatTimer = null;
    }
  }

  /**
   * Explicitly destroy the ephemeral 4×H100 / 4×B200 container, await child process exit,
   * zero all X25519 keys in RAM, and return exact teardown stopwatch telemetry (`ms`)!
   */
  async kill() {
    const tKill0 = performance.now();
    let shutdownRpcMs = 0;
    let procExitMs = 0;

    this.#stopHeartbeats();
    if (this.isReady()) {
      const tRpc0 = performance.now();
      try {
        const killMsg = await sealToPublicKey(
          JSON.stringify({ op: 'shutdown', ts: Date.now() }),
          this.workerPubKey,
        );
        await fetch(`${this.workerUrl}/e2ee/shutdown`, {
          method: 'POST',
          headers: { 'content-type': 'application/json' },
          body: JSON.stringify(killMsg),
          signal: AbortSignal.timeout(2500),
        });
      } catch {
        /* process tree kill below is authoritative */
      }
      shutdownRpcMs = Math.round(performance.now() - tRpc0);
    }

    if (this.proc) {
      const p = this.proc;
      this.proc = null;
      const tProc0 = performance.now();
      const exitPromise =
        p.exitCode !== null
          ? Promise.resolve()
          : new Promise((resolve) => {
              const safety = setTimeout(resolve, 3000);
              p.once('close', () => {
                clearTimeout(safety);
                resolve();
              });
            });

      if (WIN && p.pid && p.exitCode === null) {
        try {
          spawn('taskkill', ['/pid', String(p.pid), '/t', '/f'], { stdio: 'ignore', windowsHide: true });
        } catch {
          p.kill('SIGKILL');
        }
      } else if (p.exitCode === null) {
        try {
          p.kill('SIGTERM');
        } catch {
          /* already dead */
        }
      }
      await exitPromise;
      procExitMs = Math.round(performance.now() - tProc0);
    }

    // Belt-and-suspenders cloud guarantee: stop any captured `ap-...` OR sweep `modal app list --json`
    // for any non-stopped `baffle-ephemeral-*` app (`modal app stop` requires `ap-...` for ephemeral runs!).
    const hadChildOrApp = Boolean(this.modalAppId || procExitMs > 0);
    if (hadChildOrApp && !this.modalCommand) {
      const appId = this.modalAppId;
      this.modalAppId = null;
      const runner = resolveModalRunner();
      const pyCmd = runner.prefixArgs[0] === '-m' ? runner.cmd : null;
      if (pyCmd) {
        stopModalAppsSync({
          pyCmd,
          appIds: appId ? [appId] : [],
          sweepBaffleEphemeral: !appId,
        });
      }
    }

    if (this.workerPubKey) {
      this.workerPubKey.fill(0);
      this.workerPubKey = null;
    }
    if (this.clientKeypair) {
      this.clientKeypair.privateKey.fill(0);
      this.clientKeypair = null;
    }
    this.workerUrl = null;
    this.startedAt = null;
    this.state = 'stopped';

    const teardownTotalMs = Math.max(1, Math.round(performance.now() - tKill0));
    this.timings = {
      ...this.timings,
      shutdownRpcMs,
      procExitMs,
      teardownTotalMs,
    };
    return { ...this.timings };
  }

  /**
   * Subscribe to decrypted hardware & per-token ITL telemetry emitted by the E2EE Modal worker.
   */
  onTelemetry(fn) {
    this.telemetryListeners.add(fn);
    return () => this.telemetryListeners.delete(fn);
  }

  #emitTelemetry(ev) {
    for (const fn of this.telemetryListeners) {
      try {
        fn(ev);
      } catch {
        /* listener errors never break inference */
      }
    }
  }

  /**
   * Poll `/e2ee/telemetry` on the running Modal container (blind to Modal ingress via XChaCha20-Poly1305).
   */
  async sampleHardwareTelemetry() {
    if (!this.isReady()) return null;
    const replyKey = crypto.randomBytes(32);
    try {
      const sealed = await sealToPublicKey(
        JSON.stringify({ op: 'telemetry', replyKey: replyKey.toString('base64'), ts: Date.now() }),
        this.workerPubKey,
      );
      const res = await fetch(`${this.workerUrl}/e2ee/telemetry`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify(sealed),
        signal: AbortSignal.timeout(2500),
      });
      if (!res.ok) return null;
      const env = await res.json();
      const pt = await aeadDecrypt(env, replyKey, 'baffle-telemetry:0');
      const snap = JSON.parse(pt.toString('utf8'));
      pt.fill(0);
      const enriched = { event: 'hw_telemetry', gpu: this.gpuConfig.gpu, ...snap };
      this.#emitTelemetry(enriched);
      return enriched;
    } catch {
      return null;
    } finally {
      replyKey.fill(0);
    }
  }

  /**
   * End-to-end Spin-Up -> E2EE Streaming Warm Ping (TTFT & tok/s) -> Cryptographic Teardown Benchmark!
   * Works against both real Modal (`4xh100` / `4xb200`) and local simulated E2EE workers.
   */
  async benchmarkLifecycle({ gpu, model, onLog } = {}) {
    const st = await this.spawn({ gpu, model, onLog });
    const adapter = this.asProviderAdapter();

    const tPing0 = performance.now();
    let ttftMs = null;
    let outTokens = 0;
    let thinkingChars = 0;
    let textChars = 0;

    let firstRawDeltaMs = null;
    for await (const ev of adapter.send({
      system: 'Reply concisely in one short sentence.',
      messages: [{ role: 'user', content: [{ type: 'text', text: 'Confirm TP cluster ready.' }] }],
    })) {
      if (ev.t === 'thinking' || ev.t === 'text') {
        const nowDelta = Math.max(1, Math.round(performance.now() - tPing0));
        if (firstRawDeltaMs === null) firstRawDeltaMs = nowDelta;
        if (ttftMs === null && /\S/.test(ev.delta || '')) ttftMs = nowDelta;
      }
      if (ev.t === 'thinking') thinkingChars += ev.delta.length;
      if (ev.t === 'text') textChars += ev.delta.length;
      if (ev.t === 'usage') outTokens = ev.out || 0;
    }
    if (ttftMs === null && firstRawDeltaMs !== null) ttftMs = firstRawDeltaMs;
    const streamTotalMs = Math.max(1, Math.round(performance.now() - tPing0));
    const genSec = Math.max(0.001, (streamTotalMs - (ttftMs || 0)) / 1000);
    const estToks = outTokens || Math.max(1, Math.round((thinkingChars + textChars) / 3.8));
    const tokPerSec = Number((estToks / genSec).toFixed(1));

    const td = await this.kill();

    return {
      gpu: st.gpu,
      gpuLabel: st.gpuLabel,
      model: st.model,
      cachedOffline: st.timings.cachedOffline,
      spinupTotalMs: st.timings.spinupTotalMs,
      containerAllocMs: st.timings.containerAllocMs,
      hfCacheMs: st.timings.hfCacheMs,
      vllmInitMs: st.timings.vllmInitMs,
      firstTurnTtftMs: ttftMs ?? streamTotalMs,
      streamTotalMs,
      tokPerSec,
      shutdownRpcMs: td.shutdownRpcMs,
      procExitMs: td.procExitMs,
      teardownTotalMs: td.teardownTotalMs,
    };
  }

  /**
   * OpenRouter-equivalent streaming provider adapter over E2EE NDJSON!
   * Yields live `{t: 'thinking', delta}`, `{t: 'text', delta}`, `{t: 'usage', ...}`, `{t: 'stop'}`.
   */
  asProviderAdapter() {
    const self = this;
    return {
      name: `modal-e2ee(${self.gpuConfig.gpu})`,
      model: self.model,
      async *send({ system, messages, signal, maxTokens, temperature, reasoningEffort, chatTemplateKwargs }) {
        if (!self.isReady()) {
          throw new Error('Modal E2EE worker is not running — run `/modal spawn 4xh100` or `/modal spawn 4xb200` first');
        }
        const modelSpec = getModelSpec(self.model);
        const effReasoning =
          reasoningEffort || self.reasoningEffort || process.env.BAFFLE_REASONING_EFFORT || 'low';
        const startsInThink = Boolean(
          modelSpec.promptPrefillsThink && !(modelSpec.supportsEnableThinking && effReasoning === 'minimal'),
        );
        const replyKey = crypto.randomBytes(32);
        const splitter = new ThinkTagStreamSplitter({ startsInThink });

        try {
          const isInkling = Boolean(modelSpec.supportsReasoningEffort);
          const flatMessages = [
            ...(typeof system === 'string' && system.length > 0 ? [{ role: 'system', content: system }] : []),
            ...messages.map((m) => {
              const text =
                typeof m.content === 'string'
                  ? m.content
                  : Array.isArray(m.content)
                    ? m.content.map((p) => (typeof p === 'string' ? p : p?.text || '')).join('\n')
                    : '';
              const extra =
                m.role === 'assistant' && (m.reasoning_content || m.thinking)
                  ? { reasoning_content: m.reasoning_content || m.thinking }
                  : {};
              return { role: m.role, content: text, ...extra };
            }),
          ];
          // Dynamically clamp `max_tokens` against estimated input tokens so `prompt_tokens + max_tokens`
          // NEVER exceeds vLLM's `--max-model-len` (`65536`) and triggers `400 Bad Request -> Error: terminated`!
          const totalPromptChars = flatMessages.reduce((acc, m) => acc + (m.content?.length || 0) + 16, 0);
          const estPromptTokens = Math.ceil(totalPromptChars / 3.2);
          const ctxCeiling = self.maxModelLen || 262144;
          const familyMax =
            Number(modelSpec.defaultMaxTokens) > 0
              ? Number(modelSpec.defaultMaxTokens)
              : isInkling
                ? ctxCeiling >= 524288
                  ? 65536
                  : ctxCeiling >= 131072
                    ? 32768
                    : 16384
                : 16384;
          // Honor a caller-supplied `maxTokens` (benchmarks, evals) instead of always using the
          // family ceiling. Without this the bench printed "512 max tokens" while the adapter
          // silently requested 16384, and Ergo — which always reasons — ran to 5720 tokens.
          const desiredMax = Number(maxTokens) > 0 ? Math.min(Number(maxTokens), familyMax) : familyMax;
          const safeMaxTokens = Math.max(1, Math.min(desiredMax, ctxCeiling - estPromptTokens - 512));

          const effTemp =
            typeof temperature === 'number' && Number.isFinite(temperature)
              ? temperature
              : (modelSpec.defaultTemperature ?? 0.2);

          const inner = {
            model: self.model,
            ...(self.activeLora ? { lora: self.activeLora } : {}),
            ...(self.guidedProtocol ? { guidedProtocol: true } : {}),
            ...(isInkling || modelSpec.supportsEnableThinking ? { reasoning_effort: effReasoning } : {}),
            ...(chatTemplateKwargs && typeof chatTemplateKwargs === 'object'
              ? { chat_template_kwargs: chatTemplateKwargs }
              : {}),
            ...(modelSpec.defaultTopP !== undefined ? { top_p: modelSpec.defaultTopP } : {}),
            ...(modelSpec.defaultTopK !== undefined ? { top_k: modelSpec.defaultTopK } : {}),
            ...(modelSpec.defaultPresencePenalty !== undefined
              ? { presence_penalty: modelSpec.defaultPresencePenalty }
              : {}),
            max_tokens: safeMaxTokens,
            temperature: effTemp,
            replyKey: replyKey.toString('base64'),
            messages: flatMessages,
          };
          const sealed = await sealToPublicKey(JSON.stringify(inner), self.workerPubKey);
          const res = await fetch(`${self.workerUrl}/e2ee/chat/stream`, {
            method: 'POST',
            headers: { 'content-type': 'application/json' },
            body: JSON.stringify(sealed),
            signal,
          });
          if (!res.ok || !res.body) {
            throw new Error(`Modal E2EE worker HTTP ${res.status}`);
          }

          const decoder = new TextDecoder();
          let lineBuf = '';
          let expectedSeq = 0;
          let sawStop = false;

          for await (const chunkBytes of res.body) {
            lineBuf += decoder.decode(chunkBytes, { stream: true });
            let nl;
            while ((nl = lineBuf.indexOf('\n')) !== -1) {
              const line = lineBuf.slice(0, nl).trim();
              lineBuf = lineBuf.slice(nl + 1);
              if (!line) continue;

              const env = JSON.parse(line);
              if (env.seq !== expectedSeq) {
                throw new Error(`Modal E2EE stream sequence mismatch (expected ${expectedSeq}, got ${env.seq})`);
              }
              expectedSeq++;

              const aad = `baffle-stream-seq:${env.seq}`;
              const ptBuf = await aeadDecrypt(env, replyKey, aad);
              const ev = JSON.parse(ptBuf.toString('utf8'));
              ptBuf.fill(0);

              if (ev.t === 'thinking' && ev.delta) {
                splitter.noteNativeReasoning();
                self.#emitTelemetry({ event: 'token_tick', kind: 'thinking', itlMs: ev.itlMs || 0 });
                yield { t: 'thinking', delta: ev.delta, itlMs: ev.itlMs || 0 };
              } else if (ev.t === 'text' && ev.delta) {
                self.#emitTelemetry({ event: 'token_tick', kind: 'text', itlMs: ev.itlMs || 0 });
                for (const part of splitter.push(ev.delta)) {
                  if (part.delta) yield { ...part, itlMs: ev.itlMs || 0 };
                }
              } else if (ev.t === 'telem') {
                self.#emitTelemetry({ event: 'turn_complete', hw: ev });
              } else if (ev.t === 'usage') {
                yield {
                  t: 'usage',
                  in: ev.in || 0,
                  out: ev.out || 0,
                  cacheRead: 0,
                  cacheWrite: 0,
                  contextIn: ev.in || 0,
                };
              } else if (ev.t === 'error') {
                throw new Error(ev.message || `Modal E2EE worker error (${ev.status || 'unknown'})`);
              } else if (ev.t === 'stop') {
                for (const tail of splitter.flush()) {
                  if (tail.delta) yield tail;
                }
                sawStop = true;
                yield { t: 'stop', reason: ev.reason || 'end_turn' };
              }
            }
          }

          if (!sawStop) {
            for (const tail of splitter.flush()) {
              if (tail.delta) yield tail;
            }
            yield { t: 'stop', reason: 'end_turn' };
          }
        } finally {
          replyKey.fill(0);
        }
      },
      async countTokens() {
        return null;
      },
    };
  }
}