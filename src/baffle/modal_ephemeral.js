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
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { sealToPublicKey, aeadDecrypt, generateX25519Keypair } from '../vault/secretbox.js';
import { iterateWithIdleTimeout, raceWithAbort } from '../providers/watchdog.js';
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

function defaultHomeDir() {
  return process.env.BAFFLE_HOME?.trim()
    ? path.resolve(process.env.BAFFLE_HOME.trim())
    : path.join(os.homedir(), '.baffle');
}

export function activeModalWorkerPath(baffleHome = defaultHomeDir()) {
  return path.join(baffleHome, 'active_modal_worker.json');
}

export function writeActiveModalWorkerFile(info, baffleHome = defaultHomeDir()) {
  try {
    fs.mkdirSync(baffleHome, { recursive: true });
    const file = activeModalWorkerPath(baffleHome);
    fs.writeFileSync(file, JSON.stringify(info, null, 2) + '\n', { mode: 0o600 });
    return file;
  } catch {
    return null;
  }
}

export function readActiveModalWorkerFile(baffleHome = defaultHomeDir()) {
  try {
    const file = activeModalWorkerPath(baffleHome);
    if (!fs.existsSync(file)) return null;
    const parsed = JSON.parse(fs.readFileSync(file, 'utf8'));
    if (!parsed?.url || !parsed?.pubkeyBase64) return null;
    return parsed;
  } catch {
    return null;
  }
}

export function removeActiveModalWorkerFile({ workerUrl = '', pid = 0 } = {}, baffleHome = defaultHomeDir()) {
  try {
    const file = activeModalWorkerPath(baffleHome);
    if (!fs.existsSync(file)) return;
    if (workerUrl || pid) {
      const cur = JSON.parse(fs.readFileSync(file, 'utf8'));
      if (workerUrl && cur?.url && cur.url !== workerUrl) return;
      if (!workerUrl && pid && cur?.pid && cur.pid !== pid) return;
    }
    fs.unlinkSync(file);
  } catch {
    /* ignore cleanup errors */
  }
}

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
  DEFAULT_RIPPLE_INSTRUCT_ADAPTER,
  MODAL_MODEL_ALIASES,
  defaultGpuForModel,
  defaultMaxModelLenForConfig,
  getModelSpec,
  resolveHfModelId,
  resolveModelModalities,
} from './model_specs.js';
import {
  VIDEO_TOKENS_PER_SECOND,
  estimateImageTokens,
  estimateVideoTokens,
  isYouTubeUrl,
  resolveYouTubeForMultimodal,
} from '../context/media.js';

/**
 * Convert Baffle's structured `messages` (text + image + local video + YouTube refs) into
 * vLLM-compatible OpenAI Chat Completions wire messages (`image_url` -> `<|patch|>`, `video_url` -> `<|video|>`),
 * keeping text-only messages as compact plain strings while estimating media token budgets accurately
 * (never counting multi-megabyte base64 strings as prompt text chars!).
 */
async function serializeMessagesForModalVllm(
  rawMessages = [],
  { system = '', model = '', sanitizer = null, youtubeResolver = null, signal = undefined } = {},
) {
  const caps = resolveModelModalities({ provider: 'modal-e2ee', model });
  const coalescedMsgs = [];
  for (const m of rawMessages || []) {
    if (!m) continue;
    const prev = coalescedMsgs[coalescedMsgs.length - 1];
    if (
      prev &&
      prev.role === 'user' &&
      m.role === 'user' &&
      Array.isArray(prev.content) &&
      Array.isArray(m.content)
    ) {
      prev.content = [...prev.content, ...m.content];
    } else {
      coalescedMsgs.push(Array.isArray(m.content) ? { ...m, content: [...m.content] } : { ...m });
    }
  }

  let totalTextChars = typeof system === 'string' ? system.length + 16 : 0;
  let extraMediaTokens = 0;
  const wireMessages = typeof system === 'string' && system.length > 0 ? [{ role: 'system', content: system }] : [];

  for (const m of coalescedMsgs) {
    const extra =
      m.role === 'assistant' && (m.reasoning_content || m.thinking)
        ? { reasoning_content: m.reasoning_content || m.thinking }
        : {};

    if (typeof m.content === 'string' || !Array.isArray(m.content)) {
      const text = typeof m.content === 'string' ? m.content : '';
      totalTextChars += text.length + 16;
      wireMessages.push({ role: m.role, content: text, ...extra });
      continue;
    }

    const hasMedia = m.content.some(
      (p) =>
        p &&
        typeof p === 'object' &&
        (p.type === 'image' ||
          p.type === 'image_url' ||
          p.type === 'input_image' ||
          p.type === 'video' ||
          p.type === 'video_url' ||
          p.type === 'input_video'),
    );

    if (!hasMedia) {
      const text = m.content.map((p) => (typeof p === 'string' ? p : p?.text || '')).join('\n');
      totalTextChars += text.length + 16;
      wireMessages.push({ role: m.role, content: text, ...extra });
      continue;
    }

    const wireParts = [];
    for (const p of m.content) {
      if (typeof p === 'string') {
        if (p) {
          totalTextChars += p.length;
          wireParts.push({ type: 'text', text: p });
        }
        continue;
      }
      if (!p || typeof p !== 'object') continue;

      if (p.type === 'image' || p.type === 'image_url' || p.type === 'input_image') {
        if (!caps.images) {
          throw new Error(
            `Active Modal model "${model}" has multimodal vision disabled — switch to Muse Glimmer 1.5 (\`/modal spawn 1xb200 muse-glimmer-1.5-30b\`) or Gemini.`,
          );
        }
        const url =
          p.image_url?.url ||
          p.url ||
          (p.data ? `data:${p.mediaType || 'image/png'};base64,${p.data}` : '');
        if (url) {
          wireParts.push({ type: 'image_url', image_url: { url } });
          const approxBytes = p.bytes || (p.data ? Math.floor((p.data.length * 3) / 4) : 300_000);
          extraMediaTokens += Number(p.tokens) > 0 ? Number(p.tokens) : estimateImageTokens(approxBytes);
        }
      } else if (p.type === 'video' || p.type === 'video_url' || p.type === 'input_video') {
        if (!caps.video) {
          throw new Error(
            `Active Modal model "${model}" does not accept video inputs — switch to Muse Glimmer 1.5 (\`/modal spawn 1xb200 muse-glimmer-1.5-30b\`) or Gemini.`,
          );
        }
        const rawRefUrl = p.uri || p.video_url?.url || p.url || '';
        const hydratedCheck =
          sanitizer && typeof sanitizer.hydrate === 'function' && rawRefUrl
            ? sanitizer.hydrate(rawRefUrl, { includeVault: false })
            : rawRefUrl;
        if (p.data) {
          wireParts.push({
            type: 'video_url',
            video_url: { url: `data:${p.mediaType || 'video/mp4'};base64,${p.data}` },
          });
          const approxBytes = p.bytes || Math.floor((p.data.length * 3) / 4);
          extraMediaTokens += Number(p.tokens) > 0 ? Number(p.tokens) : estimateVideoTokens(approxBytes);
        } else if (rawRefUrl && (p.uri || isYouTubeUrl(hydratedCheck))) {
          const yt = await resolveYouTubeForMultimodal(hydratedCheck, {
            sanitizer,
            customResolver: youtubeResolver,
            signal,
          });
          wireParts.push({
            type: 'video_url',
            video_url: { url: `data:${yt.mediaType};base64,${yt.data}` },
          });
          if (yt.captionText) {
            totalTextChars += yt.captionText.length;
            wireParts.push({ type: 'text', text: yt.captionText });
          }
          // Reconcile assumed 10-minute (`~177,000` tok) YouTube placeholders against the actual resolved
          // clip duration / byte size so default 262k single-GPU contexts never clamp `safeMaxTokens` unnecessarily.
          const resolvedYtTokens =
            !p.assumed && Number(p.tokens) > 0
              ? Number(p.tokens)
              : Number(yt.durationSec) > 0
                ? Math.max(VIDEO_TOKENS_PER_SECOND, Math.round(Number(yt.durationSec) * VIDEO_TOKENS_PER_SECOND))
                : estimateVideoTokens(yt.bytes);
          if (p.assumed && Number(yt.durationSec) > 0) {
            p.tokens = resolvedYtTokens;
            p.minutes = Math.max(0.05, Number((Number(yt.durationSec) / 60).toFixed(2)));
            p.assumed = false;
          }
          extraMediaTokens += resolvedYtTokens;
        } else if (rawRefUrl) {
          wireParts.push({ type: 'video_url', video_url: { url: rawRefUrl } });
          extraMediaTokens += Number(p.tokens) > 0 ? Number(p.tokens) : 4096;
        }
      } else if (typeof p.text === 'string' && p.text.length > 0) {
        totalTextChars += p.text.length;
        wireParts.push({ type: 'text', text: p.text });
      }
    }

    totalTextChars += 16;
    wireMessages.push({
      role: m.role,
      content: wireParts.length ? wireParts : '',
      ...extra,
    });
  }

  return { wireMessages, totalTextChars, extraMediaTokens };
}

export {
  DEFAULT_INKLING_ADAPTER,
  DEFAULT_RIPPLE_INSTRUCT_ADAPTER,
  MODAL_MODEL_ALIASES,
  defaultGpuForModel,
  defaultMaxModelLenForConfig,
  getModelSpec,
  resolveHfModelId,
};

/**
 * Modal GPU hourly burn rates (USD/hr) — reuses the existing Forge cost tables
 * (`src/forge/ultraterminal.js` `UT_GPU_HOURLY_USD` + `baffle_modal/forge_trainer.py`
 * `GPU_HOURLY_USD`). No new pricing is invented here; unknown presets fall back to
 * the UltraTerminal default (`7.49`).
 */
export const MODAL_GPU_HOURLY_USD = {
  'rtx-pro-6000': 3.39,
  '1xh100': 3.95,
  '1xh200': 4.54,
  '1xb200': 7.49,
  '1xb300': 8.99,
  '2xh100': 7.9,
  '2xh200': 9.08,
  '2xb200': 14.98,
  '2xb300': 17.98,
  '4xh100': 15.8,
  '4xh200': 18.16,
  '4xb200': 29.96,
  '4xb300': 35.96,
  '8xh100': 31.6,
  '8xh200': 36.32,
  '8xb200': 59.92,
  '8xb300': 71.92,
  l40s: 1.99,
  'a100-80gb': 2.69,
  a100: 2.19,
};

const MODAL_SINGLE_GPU_HOURLY_USD = {
  'rtx-pro-6000': 3.39,
  h100: 3.95,
  h200: 4.54,
  b200: 7.49,
  b300: 8.99,
  l40s: 1.99,
  'a100-80gb': 2.69,
  a100: 2.19,
  a10: 0.99,
  l4: 0.74,
  t4: 0.54,
};

export function modalHourlyUsdForGpu(gpuOrConfig) {
  if (gpuOrConfig && typeof gpuOrConfig === 'object') {
    const byPreset = modalHourlyUsdForGpu(gpuOrConfig.gpu);
    if (byPreset !== 7.49 || MODAL_GPU_HOURLY_USD[String(gpuOrConfig.gpu || '').toLowerCase()] !== undefined) return byPreset;
    return modalHourlyUsdForGpu(gpuOrConfig.modalSpec);
  }
  const k = String(gpuOrConfig || '').trim().toLowerCase();
  if (!k) return 7.49;
  if (MODAL_GPU_HOURLY_USD[k] !== undefined) return MODAL_GPU_HOURLY_USD[k];
  if (k.includes(':')) {
    const [base, countRaw] = k.split(':');
    const count = Number(countRaw) || 1;
    const single = MODAL_SINGLE_GPU_HOURLY_USD[base];
    if (single !== undefined) return Number((single * count).toFixed(2));
  }
  if (MODAL_SINGLE_GPU_HOURLY_USD[k] !== undefined) return MODAL_SINGLE_GPU_HOURLY_USD[k];
  return 7.49;
}

export function normalizeGpuPreset(raw = '4xh100') {
  const k = String(raw || '4xh100').trim().toLowerCase();
  if (MODAL_GPU_CONFIGS[k]) return MODAL_GPU_CONFIGS[k];
  if (/^(?:b200|b300|h100|h200|a100|a100-80gb|l40s|rtx-pro-6000|a10g|t4)(?::\d+)?$/i.test(k)) {
    const tp = k.includes(':') ? Number(k.split(':')[1]) || 1 : 1;
    return { gpu: raw, modalSpec: raw.toUpperCase(), tp, label: raw };
  }
  const suggestions = Object.keys(MODAL_GPU_CONFIGS).filter((p) => !p.startsWith('rtc-') && (p.startsWith(k) || k.startsWith(p)));
  const hint = suggestions.length ? ` (did you mean "${suggestions[0]}"?)` : '';
  throw new Error(
    `Unknown Modal GPU preset "${raw}"${hint}. Valid presets: 1xb200, 2xb200, 4xb200, 8xb200, 1xb300, 2xb300, 4xb300, rtx-pro-6000, 1xh100, 4xh100, 1xh200, 4xh200, a100-80gb, l40s`,
  );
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
    this.closedOnce = false;
    this.sawVisibleText = false;
    this.buf = '';
    /** Last character emitted while inside `inThink` (detects inline quoted `` `</think>` `` across chunks). */
    this.lastThinkChar = '';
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

  #emitThinking(out, delta) {
    if (!delta) return;
    this.lastThinkChar = delta[delta.length - 1];
    out.push({ t: 'thinking', delta });
  }

  #emitText(out, delta) {
    if (!delta) return;
    if (/\S/.test(delta)) this.sawVisibleText = true;
    out.push({ t: 'text', delta });
  }

  /**
   * Locate the first structural `</think>` in `this.buf`, skipping symmetrically quoted
   * inline mentions (`\`</think>\``, `"</think>"`, `'</think>'`) inside reasoning traces.
   *
   * @returns {{ index: number, waitMore: boolean }}
   */
  #findStructuralCloseThink() {
    let searchFrom = 0;
    for (;;) {
      const iXml = this.buf.indexOf('</think>', searchFrom);
      const iBrk = this.buf.indexOf('[/THINK]', searchFrom);
      const idx = iXml === -1 ? iBrk : iBrk === -1 ? iXml : Math.min(iXml, iBrk);
      if (idx === -1) return { index: -1, waitMore: false };
      // Both `</think>` and `[/THINK]` are 8 characters long!
      const prev = idx > 0 ? this.buf[idx - 1] : this.lastThinkChar;
      if (prev === '`' || prev === '"' || prev === "'") {
        if (idx + 8 >= this.buf.length) {
          // Need 1 more char (or `flush()`) to know if trailing quote closes an inline literal
          return { index: idx, waitMore: true };
        }
        if (this.buf[idx + 8] === prev) {
          searchFrom = idx + 9;
          continue;
        }
      }
      return { index: idx, waitMore: false };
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
        // Once non-whitespace visible reply text has started, pass ALL subsequent prose and
        // `da_ops`/`bf_ops` payloads straight through verbatim so source files containing literal
        // `<think>` / `</think>` / `[THINK]` are NEVER corrupted!
        if (this.sawVisibleText) {
          if (this.buf) {
            this.#emitText(out, this.buf);
            this.buf = '';
          }
          break;
        }
        const oXml = this.buf.indexOf('<think>');
        const oBrk = this.buf.indexOf('[THINK]');
        const openIdx = oXml === -1 ? oBrk : oBrk === -1 ? oXml : Math.min(oXml, oBrk);
        const cXml = this.closedOnce ? -1 : this.buf.indexOf('</think>');
        const cBrk = this.closedOnce ? -1 : this.buf.indexOf('[/THINK]');
        const orphanCloseIdx = cXml === -1 ? cBrk : cBrk === -1 ? cXml : Math.min(cXml, cBrk);
        // If an orphaned `</think>` or `[/THINK]` appears BEFORE any open tag (prompt-prefilled `<think>`/`[THINK]`),
        // treat the span before the close tag as `thinking` and strip the close tag cleanly!
        if (orphanCloseIdx !== -1 && (openIdx === -1 || orphanCloseIdx < openIdx)) {
          if (orphanCloseIdx > 0) this.#emitThinking(out, this.buf.slice(0, orphanCloseIdx));
          this.buf = this.buf.slice(orphanCloseIdx + 8).replace(/^\r?\n/, '');
          this.closedOnce = true;
          this.lastThinkChar = '';
          continue;
        }
        if (openIdx !== -1 && !/\S/.test(this.buf.slice(0, openIdx))) {
          // Both `<think>` and `[THINK]` are 7 characters long!
          this.buf = this.buf.slice(openIdx + 7);
          this.inThink = true;
          this.lastThinkChar = '';
          continue;
        }
        // Hold back partial `<think`, `</think>`, `[THINK`, or `[/THINK]` prefix at the tail of `this.buf` only at turn start
        const hold = Math.max(
          partialSuffixMatch(this.buf, '<think>'),
          partialSuffixMatch(this.buf, '</think>'),
          partialSuffixMatch(this.buf, '[THINK]'),
          partialSuffixMatch(this.buf, '[/THINK]'),
        );
        const safeLen = this.buf.length - hold;
        if (safeLen > 0) {
          this.#emitText(out, this.buf.slice(0, safeLen));
          this.buf = this.buf.slice(safeLen);
        }
        break;
      } else {
        // Strip redundant leading `<think>` / `[THINK]` if `startsInThink` was true AND model also emitted it
        if ((this.buf.startsWith('<think>') || this.buf.startsWith('[THINK]')) && !this.lastThinkChar) {
          this.buf = this.buf.slice(7).replace(/^\r?\n/, '');
        }
        const { index: closeIdx, waitMore } = this.#findStructuralCloseThink();
        if (waitMore) {
          if (closeIdx > 0) {
            this.#emitThinking(out, this.buf.slice(0, closeIdx));
            this.buf = this.buf.slice(closeIdx);
          }
          break;
        }
        if (closeIdx !== -1) {
          if (closeIdx > 0) this.#emitThinking(out, this.buf.slice(0, closeIdx));
          // Strip single leading newline right after `</think>\n` or `[/THINK]\n`
          this.buf = this.buf.slice(closeIdx + 8).replace(/^\r?\n/, '');
          this.inThink = false;
          this.closedOnce = true;
          this.lastThinkChar = '';
          continue;
        }
        const hold = Math.max(
          partialSuffixMatch(this.buf, '</think>'),
          partialSuffixMatch(this.buf, '[/THINK]'),
        );
        const safeLen = this.buf.length - hold;
        if (safeLen > 0) {
          this.#emitThinking(out, this.buf.slice(0, safeLen));
          this.buf = this.buf.slice(safeLen);
        }
        break;
      }
    }
    return out;
  }

  flush() {
    if (!this.buf) return [];
    if (this.inThink && (this.buf === '</think>' || this.buf === '[/THINK]')) {
      this.buf = '';
      this.inThink = false;
      this.lastThinkChar = '';
      return [];
    }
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

const MODAL_REPEAT_WINDOW = 2048;
const MODAL_REPEAT_PROBE = 64;
const MODAL_REPEAT_MAX_PERIOD = 512;
const MODAL_REPEAT_MIN_REPEATS = 4;

function detectModalThinkCycle(buf) {
  if (!buf || buf.length < MODAL_REPEAT_WINDOW) return null;
  const tail = buf.slice(-MODAL_REPEAT_WINDOW);
  const probe = tail.slice(-MODAL_REPEAT_PROBE);
  const at = tail.lastIndexOf(probe, tail.length - MODAL_REPEAT_PROBE - 1);
  if (at < 0) return null;
  const period = tail.length - MODAL_REPEAT_PROBE - at;
  if (period < 2 || period > MODAL_REPEAT_MAX_PERIOD) return null;
  if (tail.length / period < MODAL_REPEAT_MIN_REPEATS) return null;
  if (tail.slice(period) !== tail.slice(0, -period)) return null;
  return { period, repeats: Math.floor(tail.length / period) };
}

export const ABORTED_OPS_SENTINEL = '// [aborted: repeated op]';

export const DEFAULT_OP_REPEAT_INJECT_PROMPT =
  'Wait — I just repeated an op! I need to end properly and restart the {fence} block correctly without duplicate ops (or answer directly if no more ops are needed).';

function stableCanonicalJson(val) {
  if (val === null || typeof val !== 'object') return JSON.stringify(val);
  if (Array.isArray(val)) return `[${val.map(stableCanonicalJson).join(',')}]`;
  const keys = Object.keys(val).sort();
  return `{${keys.map((k) => `${JSON.stringify(k)}:${stableCanonicalJson(val[k])}`).join(',')}}`;
}

/**
 * Resolve mid-stream `da_ops`/`bf_ops` repeated-op autoregressive injection settings from env or override.
 *
 * Env vars (`BAFFLE_*` and `DAVAI_*` are symmetric aliases):
 *   - `BAFFLE_OP_REPEAT_INJECT` / `DAVAI_OP_REPEAT_INJECT`:
 *       * unset / `1` / `true` / `on` / `auto`: enabled with `DEFAULT_OP_REPEAT_INJECT_PROMPT`
 *       * `0` / `false` / `off` / `none`: disabled
 *       * any other string: enabled using that exact string as the injected continuation prompt (`{fence}` -> `da_ops`|`bf_ops`)
 *   - `BAFFLE_OP_REPEAT_THRESHOLD` / `DAVAI_OP_REPEAT_THRESHOLD`: duplicate count before injecting (default `2` = 3 identical ops)
 *   - `BAFFLE_OP_REPEAT_MAX_RESCUES` / `DAVAI_OP_REPEAT_MAX_RESCUES`: max injections per turn (default `2`)
 */
export function resolveOpRepeatInjectConfig(env = process.env, explicitOverride = undefined) {
  const raw =
    explicitOverride !== undefined
      ? explicitOverride
      : env?.BAFFLE_OP_REPEAT_INJECT !== undefined && env.BAFFLE_OP_REPEAT_INJECT !== ''
        ? env.BAFFLE_OP_REPEAT_INJECT
        : env?.DAVAI_OP_REPEAT_INJECT;
  const thrRaw = Number(env?.BAFFLE_OP_REPEAT_THRESHOLD ?? env?.DAVAI_OP_REPEAT_THRESHOLD ?? 2);
  const threshold = Number.isFinite(thrRaw) ? Math.min(10, Math.max(1, Math.trunc(thrRaw))) : 2;
  const maxRaw = Number(env?.BAFFLE_OP_REPEAT_MAX_RESCUES ?? env?.DAVAI_OP_REPEAT_MAX_RESCUES ?? 2);
  const maxRescues = Number.isFinite(maxRaw) ? Math.min(5, Math.max(1, Math.trunc(maxRaw))) : 2;

  if (raw === false) {
    return { enabled: false, promptTemplate: '', threshold, maxRescues };
  }
  const trimmed = typeof raw === 'string' ? raw.trim() : '';
  const low = trimmed.toLowerCase();
  if (low === '0' || low === 'false' || low === 'off' || low === 'no' || low === 'none') {
    return { enabled: false, promptTemplate: '', threshold, maxRescues };
  }
  if (!trimmed || low === '1' || low === 'true' || low === 'on' || low === 'yes' || low === 'auto') {
    return { enabled: true, promptTemplate: DEFAULT_OP_REPEAT_INJECT_PROMPT, threshold, maxRescues };
  }
  return { enabled: true, promptTemplate: trimmed, threshold, maxRescues };
}

/**
 * Check if `visibleText` is currently inside an UNCLOSED `da_ops`/`bf_ops` JSON envelope (NOT inside a
 * `--davai:NAME--` / `--baffle:NAME--` payload block!) and has repeated an identical op `>= threshold` times.
 */
export function detectOpenOpsEnvelopeRepeat(visibleText, { threshold = 2 } = {}) {
  if (!visibleText || visibleText.length < 24) return null;
  const lines = visibleText.split('\n');
  let openFence = null;
  let offset = 0;

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const nextOffset = offset + line.length + (i < lines.length - 1 ? 1 : 0);
    if (!openFence) {
      const m =
        line.match(/^[ \t]*(`{3,}|~{3,})[ \t]*(da_ops|bf_ops)[ \t]*\r?$/i) ||
        line.match(/^(?:.*\S)[ \t]*(`{3,}|~{3,})[ \t]*(da_ops|bf_ops)[ \t]*\r?$/i);
      if (m) {
        openFence = {
          ticks: m[1],
          lang: m[2].toLowerCase(),
          bodyStart: nextOffset,
          inPayload: false,
          sawPayload: false,
        };
      }
    } else {
      if (!openFence.inPayload && /^[ \t]*--(?:davai|baffle):(?!end--)[A-Za-z0-9_.-]+--[ \t]*\r?$/i.test(line)) {
        openFence.inPayload = true;
        openFence.sawPayload = true;
      } else if (openFence.inPayload && /^[ \t]*--(?:davai|baffle):end--[ \t]*\r?$/i.test(line)) {
        openFence.inPayload = false;
      } else if (!openFence.inPayload) {
        const ch = openFence.ticks[0];
        const minLen = openFence.ticks.length;
        const closeRe = new RegExp(`^[ \\t]*${ch}{${minLen},}[ \\t]*\\r?$`);
        if (closeRe.test(line)) {
          openFence = null;
        }
      }
    }
    offset = nextOffset;
  }

  // Only inspect while actively inside the JSON envelope before any `--davai:NAME--` payload section!
  if (!openFence || openFence.inPayload || openFence.sawPayload) return null;
  const envBody = visibleText.slice(openFence.bodyStart);
  if (!envBody || envBody.includes(ABORTED_OPS_SENTINEL)) return null;

  // Scan balanced `{ ... }` objects inside the `"ops": [ ... ]` envelope
  const opSigs = [];
  let inStr = false;
  let esc = false;
  let braceDepth = 0;
  let bracketDepth = 0;
  let opStart = -1;

  for (let idx = 0; idx < envBody.length; idx++) {
    const c = envBody[idx];
    if (inStr) {
      if (esc) esc = false;
      else if (c === '\\') esc = true;
      else if (c === '"') inStr = false;
      continue;
    }
    if (c === '"') {
      inStr = true;
      continue;
    }
    if (c === '[') {
      bracketDepth++;
    } else if (c === ']') {
      bracketDepth = Math.max(0, bracketDepth - 1);
    } else if (c === '{') {
      braceDepth++;
      // Op objects sit at `braceDepth === 2` inside `{"ops": [ {...} ]}` or `braceDepth === 1` in bare `[ {...} ]`
      if ((braceDepth === 2 && bracketDepth >= 1) || (braceDepth === 1 && bracketDepth >= 1 && opStart === -1)) {
        opStart = idx;
      }
    } else if (c === '}') {
      if (
        opStart !== -1 &&
        ((braceDepth === 2 && bracketDepth >= 1) || (braceDepth === 1 && bracketDepth >= 1))
      ) {
        const cand = envBody.slice(opStart, idx + 1);
        opStart = -1;
        try {
          const obj = JSON.parse(cand);
          if (obj && typeof obj === 'object' && typeof obj.op === 'string') {
            opSigs.push(stableCanonicalJson(obj));
          }
        } catch {
          /* ignore incomplete/nested object */
        }
      }
      braceDepth = Math.max(0, braceDepth - 1);
    }
  }

  const needed = threshold + 1;
  if (opSigs.length >= needed) {
    const last = opSigs[opSigs.length - 1];
    let run = 1;
    for (let j = opSigs.length - 2; j >= 0 && opSigs[j] === last; j--) run++;
    if (run >= needed) {
      return {
        fenceTicks: openFence.ticks,
        fenceLang: openFence.lang,
        repeatedOp: last,
        repeats: run - 1,
      };
    }
  }

  // Also catch 2-op alternating cycles `(A, B, A, B, A, B)` inside `"ops"`
  if (opSigs.length >= needed * 2) {
    const b = opSigs[opSigs.length - 1];
    const a = opSigs[opSigs.length - 2];
    let ok = true;
    for (let k = 0; k < needed; k++) {
      if (opSigs[opSigs.length - 1 - k * 2] !== b || opSigs[opSigs.length - 2 - k * 2] !== a) {
        ok = false;
        break;
      }
    }
    if (ok) {
      return {
        fenceTicks: openFence.ticks,
        fenceLang: openFence.lang,
        repeatedOp: `${a},${b}`,
        repeats: threshold,
      };
    }
  }

  // Fallback for mid-token/mid-object character loops inside an open ops envelope before `}` closes
  if (envBody.length >= 384) {
    const tail = envBody.slice(-384);
    const probe = tail.slice(-24);
    const prevIdx = tail.lastIndexOf(probe, tail.length - 25);
    if (prevIdx >= 0) {
      const period = tail.length - 24 - prevIdx;
      const minReps = Math.max(4, threshold + 2);
      if (period >= 6 && period <= 96 && tail.length >= period * minReps) {
        const span = tail.slice(-period * minReps);
        if (span.slice(period) === span.slice(0, -period)) {
          return {
            fenceTicks: openFence.ticks,
            fenceLang: openFence.lang,
            repeatedOp: tail.slice(-period).trim(),
            repeats: minReps - 1,
          };
        }
      }
    }
  }

  return null;
}

/**
 * Strip aborted repeated-op fenced blocks (and the single injected self-correction prompt line right after)
 * before persisting an assistant turn into multi-turn conversation history (`ledger` / `this.messages`),
 * so future turns see only the clean restarted block or prose conclusion.
 */
export function stripAbortedOpRescueSpans(text) {
  const src = String(text || '');
  if (!src.includes(ABORTED_OPS_SENTINEL)) return src;
  return src
    .replace(
      /(?:^|\n)[ \t]*(`{3,}|~{3,})[ \t]*(?:da_ops|bf_ops)[ \t]*\r?\n[\s\S]*?\/\/ \[aborted: repeated op\]\r?\n[ \t]*\1[ \t]*\r?\n(?:[^\n]*\r?\n)?/gi,
      '\n',
    )
    .replace(/^\n+/, '');
}

export class ModalEphemeralManager {
  constructor({
    defaultModel = 'deepseek-v4.1-flash-1017',
    defaultGpu = '4xh100',
    idleKillSec = 300,
    costCapUsd = undefined,
    idleWatchMs = 5000,
    vault = null,
    modalCommand = null,
    modalArgsPrefix = null,
    opRepeatInject = undefined,
  } = {}) {
    this.model = resolveHfModelId(defaultModel);
    this.gpuConfig = normalizeGpuPreset(defaultGpu);
    this.idleKillSec = idleKillSec;
    const rawCap = costCapUsd !== undefined ? costCapUsd : process.env.BAFFLE_MODAL_COST_CAP_USD;
    const parsedCap = Number(rawCap);
    this.costCapUsd = Number.isFinite(parsedCap) && parsedCap > 0 ? parsedCap : null;
    this.idleWatchMs = Number.isFinite(Number(idleWatchMs)) && Number(idleWatchMs) > 0 ? Number(idleWatchMs) : 5000;
    this.costCapHit = false;
    this.costCapReason = null;
    this.despawnReason = null;
    this.lastActivityAt = null;
    this.activeTurns = 0;
    this.idleTimer = null;
    this._idleKillFired = false;
    this._costCapFired = false;
    this._billableEndAt = null;
    this._lastStateKey = null;
    this._lastCostTickAt = 0;
    this._lastCostTickUsd = 0;
    this.vault = vault;
    this.modalCommand = modalCommand;
    this.modalArgsPrefix = modalArgsPrefix; // Overrideable in lifecycle spinup/teardown unit tests!
    this.opRepeatInject = opRepeatInject;
    const rawTb = process.env.BAFFLE_THINK_BUDGET ?? process.env.DAVAI_THINK_BUDGET;
    this.thinkBudgetTokens =
      rawTb === undefined || rawTb === '' || /^(?:auto|max|inf)$/i.test(String(rawTb).trim())
        ? null
        : /^(?:0|off|none|false)$/i.test(String(rawTb).trim())
          ? 0
          : Math.max(64, Math.trunc(Number(rawTb) || 0)) || null;
    this.maxTokensOverride = null;
    this.reasoningEffort = process.env.BAFFLE_REASONING_EFFORT || null;
    const rawTemp = process.env.BAFFLE_TEMPERATURE;
    this.temperatureOverride =
      rawTemp !== undefined && rawTemp !== '' && Number.isFinite(Number(rawTemp)) ? Number(rawTemp) : null;
    this.topPOverride = null;
    this.topKOverride = null;
    this.minPOverride = null;
    this.typicalPOverride = null;
    this.presencePenaltyOverride = null;
    this.repetitionPenaltyOverride = null;
    this.specControlSeq = 0;
    this.activeStreamCtrl = null;
    this.proc = null;
    this.workerUrl = null;
    /** @type {Buffer|null} worker's RAM-only X25519 public key */
    this.workerPubKey = null;
    this.clientKeypair = null;
    this.startedAt = null;
    this.spawnStartedAt = null;
    this.activeSpawnPromise = null;
    this.speculative = null;
    this.disableSpeculative = false;
    this.gpuSnapshot = /^(1|true|yes)$/i.test(String(process.env.BAFFLE_MODAL_GPU_SNAPSHOT || '').trim());
    this.gpuSnapshotActive = false;
    this.lastHw = null;
    this.maxModelLen = defaultMaxModelLenForConfig(this.model, this.gpuConfig.gpu);
    this.configuredMaxModelLen = null;
    this.engineParams = { gpuMemoryUtilization: null, maxNumSeqs: null, maxNumBatchedTokens: null, kvCacheDtype: null, enablePrefixCaching: true, enforceEager: false };
    this.logRing = [];
    this.state = 'stopped'; // 'stopped' | 'spawning' | 'ready' | 'error'
    this.stoppedUnexpectedly = false;
    this._killing = false;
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

  /** Hourly burn rate (USD/hr) for the currently configured GPU preset. */
  hourlyUsd() {
    return modalHourlyUsdForGpu(this.gpuConfig);
  }

  /** Billable window start: spawn start (spawning) or ready time (ready). */
  _billableStartAt() {
    return this.spawnStartedAt || this.startedAt || null;
  }

  /**
   * Session cost accrued from the billable window (spawn start → now, or → billable end
   * once despawned). Uses the existing Forge hourly tables; no new pricing.
   */
  sessionCostUsd() {
    const start = this._billableStartAt();
    if (!start) return 0;
    const end = this._billableEndAt || Date.now();
    const secs = Math.max(0, (end - start) / 1000);
    return Number(((secs / 3600) * this.hourlyUsd()).toFixed(4));
  }

  /** Billable session duration (spawn start → now, or → despawn once stopped). */
  sessionElapsedSec() {
    const start = this._billableStartAt();
    if (!start) return 0;
    const end = this._billableEndAt || Date.now();
    return Math.max(0, Math.floor((end - start) / 1000));
  }

  /** Seconds since the last operator activity (turn / spawn). */
  idleSec() {
    if (this.activeTurns > 0) return 0;
    if (!this.lastActivityAt) return 0;
    return Math.max(0, Math.floor((Date.now() - this.lastActivityAt) / 1000));
  }

  /** Mark operator activity — resets the idle watchdog and refreshes cost ticks. */
  noteActivity() {
    this.lastActivityAt = Date.now();
    this._idleKillFired = false;
    this._checkCostCap();
  }

  /** Set / clear the session cost cap (USD). Returns the effective cap. */
  setCostCapUsd(value) {
    const n = Number(value);
    this.costCapUsd = Number.isFinite(n) && n > 0 ? n : null;
    if (this.costCapUsd === null) {
      this.costCapHit = false;
      this.costCapReason = null;
      this._costCapFired = false;
    }
    this._checkCostCap();
    return this.costCapUsd;
  }

  /** Set the idle-kill timeout (seconds). Returns the effective value. */
  setIdleKillSec(value) {
    const n = Number(value);
    if (Number.isFinite(n) && n > 0) {
      this.idleKillSec = Math.trunc(n);
      if (this.state === 'ready' && this.proc) this._startIdleWatchdog();
    }
    return this.idleKillSec;
  }

  _checkCostCap() {
    if (this._costCapFired || !this.costCapUsd || this.state !== 'ready') return;
    if (this.sessionCostUsd() >= this.costCapUsd) {
      this._costCapFired = true;
      this.costCapHit = true;
      this.costCapReason = `cost cap $${this.costCapUsd.toFixed(2)} reached`;
      this.despawnReason = 'cost-cap';
      this.#emitTelemetry({ event: 'modal_state', state: 'ready', reason: 'cost-cap', modal: this.status() });
      this.kill().catch(() => {});
    }
  }

  _startIdleWatchdog() {
    this._stopIdleWatchdog();
    this.idleTimer = setInterval(() => {
      if (this.state !== 'ready') return;
      this._checkCostCap();
      if (this._idleKillFired || this._costCapFired || this.activeTurns > 0) return;
      if (!Number.isFinite(this.idleKillSec) || this.idleKillSec <= 0) return;
      if (!this.lastActivityAt) return;
      if (this.idleSec() >= this.idleKillSec) {
        this._idleKillFired = true;
        this.despawnReason = 'idle';
        this.#emitTelemetry({ event: 'modal_state', state: 'ready', reason: 'idle', modal: this.status() });
        this.kill().catch(() => {});
      }
    }, this.idleWatchMs);
    this.idleTimer.unref?.();
  }

  _stopIdleWatchdog() {
    if (this.idleTimer) {
      clearInterval(this.idleTimer);
      this.idleTimer = null;
    }
  }

  /** Emit a `modal_state` event whenever the coarse state / despawn reason changes. */
  _emitStateIfChanged() {
    const key = `${this.state}|${this.despawnReason || ''}|${this.costCapHit ? 'cap' : ''}`;
    if (key === this._lastStateKey) return;
    this._lastStateKey = key;
    this.#emitTelemetry({ event: 'modal_state', state: this.state, reason: this.despawnReason || null, modal: this.status() });
  }

  status() {
    return {
      state: this.state,
      model: this.model,
      lora: this.activeLora || null,
      servingMerged: Boolean(this.servingMerged),
      gpuSnapshot: Boolean(this.gpuSnapshotActive || this.gpuSnapshot),
      speculative: this.speculative || null,
      lastHw: this.lastHw ? { ...this.lastHw } : null,
      maxModelLen: this.maxModelLen || 65536,
      reasoningEffort: this.reasoningEffort || null,
      gpu: this.gpuConfig.gpu,
      gpuLabel: this.gpuConfig.label,
      tensorParallel: this.gpuConfig.tp,
      workerUrl: this.workerUrl,
      workerPubKeyBase64: this.workerPubKey ? this.workerPubKey.toString('base64') : null,
      workerPubKeyFp: this.workerPubKey ? this.workerPubKey.subarray(0, 8).toString('hex') : null,
      spawnElapsedSec:
        this.state === 'spawning' && this.spawnStartedAt
          ? Math.max(0, Math.floor((Date.now() - this.spawnStartedAt) / 1000))
          : 0,
      uptimeSec: this.startedAt ? Math.round((Date.now() - this.startedAt) / 1000) : 0,
      sessionElapsedSec: this.sessionElapsedSec(),
      idleKillSec: this.idleKillSec,
      idleSec: this.idleSec(),
      lastActivityAt: this.lastActivityAt,
      hourlyUsd: this.hourlyUsd(),
      sessionCostUsd: this.sessionCostUsd(),
      costCapUsd: this.costCapUsd,
      costCapHit: Boolean(this.costCapHit),
      costCapReason: this.costCapReason,
      despawnReason: this.despawnReason,
      canRelaunch: this.state === 'stopped' || this.state === 'error',
      stoppedUnexpectedly: Boolean(this.stoppedUnexpectedly),
      timings: { ...this.timings },
      thinkBudgetTokens: this.thinkBudgetTokens,
      maxTokensOverride: this.maxTokensOverride,
      specParams: this.getSpecParams(),
      engineParams: this.getEngineParams(),
      recentLogs: this.logRing.slice(-40),
      presets: Object.keys(MODAL_GPU_CONFIGS),
      lastError: this.lastError,
    };
  }

  /**
   * Return active speculation/sampling meta-parameters merged with the model family's calibrated defaults.
   */
  getSpecParams() {
    const spec = getModelSpec(this.model);
    const remoteOv = this.lastHw?.specOverrides || {};
    const pickNum = (localVal, remoteKey, defVal) =>
      typeof localVal === 'number' && Number.isFinite(localVal)
        ? localVal
        : typeof remoteOv[remoteKey] === 'number' && Number.isFinite(remoteOv[remoteKey])
          ? remoteOv[remoteKey]
          : defVal ?? null;
    const effEffort =
      this.reasoningEffort || remoteOv.reasoning_effort || spec.defaultReasoningEffort || 'low';
    return {
      seq: Math.max(this.specControlSeq || 0, Number(remoteOv.seq) || 0),
      speculative: this.speculative || null,
      defaults: {
        temperature: spec.defaultTemperature ?? 0.2,
        topP: spec.defaultTopP ?? 0.95,
        topK: spec.defaultTopK ?? -1,
        minP: spec.defaultMinP ?? 0.0,
        typicalP: 1.0,
        presencePenalty: spec.defaultPresencePenalty ?? 0.0,
        repetitionPenalty: 1.0,
        reasoningEffort: spec.defaultReasoningEffort || 'low',
      },
      overrides: {
        temperature: this.temperatureOverride ?? remoteOv.temperature ?? null,
        topP: this.topPOverride ?? remoteOv.top_p ?? null,
        topK: this.topKOverride ?? remoteOv.top_k ?? null,
        minP: this.minPOverride ?? remoteOv.min_p ?? null,
        typicalP: this.typicalPOverride ?? remoteOv.typical_p ?? null,
        presencePenalty: this.presencePenaltyOverride ?? remoteOv.presence_penalty ?? null,
        repetitionPenalty: this.repetitionPenaltyOverride ?? remoteOv.repetition_penalty ?? null,
        reasoningEffort: this.reasoningEffort ?? remoteOv.reasoning_effort ?? null,
      },
      effective: {
        temperature: pickNum(this.temperatureOverride, 'temperature', spec.defaultTemperature ?? 0.2),
        topP: pickNum(this.topPOverride, 'top_p', spec.defaultTopP ?? 0.95),
        topK: pickNum(this.topKOverride, 'top_k', spec.defaultTopK ?? -1),
        minP: pickNum(this.minPOverride, 'min_p', spec.defaultMinP ?? 0.0),
        typicalP: pickNum(this.typicalPOverride, 'typical_p', 1.0),
        presencePenalty: pickNum(this.presencePenaltyOverride, 'presence_penalty', spec.defaultPresencePenalty ?? 0.0),
        repetitionPenalty: pickNum(this.repetitionPenaltyOverride, 'repetition_penalty', 1.0),
        reasoningEffort: effEffort,
      },
    };
  }

  getEngineParams() {
    return { ...this.engineParams };
  }

  /**
   * Stage live vLLM engine params for the NEXT spawn (engine flags are boot-time only in vLLM V1).
   * Returns { ok, applied, pending } — `applied` is true only when no worker is running.
   */
  updateEngineParams(updates = {}) {
    const num = (v, lo, hi) => {
      if (v === null || v === undefined || v === '' || v === 'auto' || v === 'default') return null;
      const n = Number(v);
      return Number.isFinite(n) ? Math.max(lo, Math.min(hi, n)) : undefined;
    };
    const set = (key, val) => {
      if (val !== undefined && this.engineParams[key] !== val) {
        this.engineParams[key] = val;
        return true;
      }
      return false;
    };
    let changed = false;
    if ('gpuMemoryUtilization' in updates || 'gpu_memory_utilization' in updates)
      changed = set('gpuMemoryUtilization', num(updates.gpuMemoryUtilization ?? updates.gpu_memory_utilization, 0.5, 0.99)) || changed;
    if ('maxNumSeqs' in updates || 'max_num_seqs' in updates)
      changed = set('maxNumSeqs', num(updates.maxNumSeqs ?? updates.max_num_seqs, 1, 512)) || changed;
    if ('maxNumBatchedTokens' in updates || 'max_num_batched_tokens' in updates)
      changed = set('maxNumBatchedTokens', num(updates.maxNumBatchedTokens ?? updates.max_num_batched_tokens, 256, 65536)) || changed;
    if ('kvCacheDtype' in updates || 'kv_cache_dtype' in updates) {
      const v = updates.kvCacheDtype ?? updates.kv_cache_dtype;
      changed = set('kvCacheDtype', v === null || v === '' || v === 'auto' || v === 'default' ? null : String(v).trim()) || changed;
    }
    if ('enablePrefixCaching' in updates || 'enable_prefix_caching' in updates)
      changed = set('enablePrefixCaching', Boolean(updates.enablePrefixCaching ?? updates.enable_prefix_caching)) || changed;
    if ('enforceEager' in updates || 'enforce_eager' in updates)
      changed = set('enforceEager', Boolean(updates.enforceEager ?? updates.enforce_eager)) || changed;
    if ('maxModelLen' in updates || 'max_model_len' in updates) {
      const v = num(updates.maxModelLen ?? updates.max_model_len, 4096, 2097152);
      if (v !== undefined) {
        this.configuredMaxModelLen = v;
        changed = true;
      }
    }
    const ev = {
      event: 'engine_params_updated',
      engineParams: this.getEngineParams(),
      maxModelLen: this.configuredMaxModelLen,
      pending: this.isReady() || this.state === 'spawning',
    };
    this.#emitTelemetry(ev);
    return { ok: true, changed, applied: !ev.pending, pending: ev.pending, engineParams: this.getEngineParams() };
  }

  #applyLocalSpecUpdates(updates = {}) {
    if (!updates || typeof updates !== 'object') return false;
    let changed = false;
    const parseOptFloat = (val, lo, hi) => {
      if (val === null || val === '' || val === 'auto' || val === 'default') return null;
      const n = Number(val);
      if (!Number.isFinite(n)) return undefined;
      return Math.max(lo, Math.min(hi, Math.round(n * 10000) / 10000));
    };
    const parseOptInt = (val, lo, hi) => {
      if (val === null || val === '' || val === 'auto' || val === 'default') return null;
      const n = Math.trunc(Number(val));
      if (!Number.isFinite(n)) return undefined;
      if (n <= 0) return -1;
      return Math.max(lo, Math.min(hi, n));
    };

    if (updates.clearAll || updates.resetOverrides) {
      this.temperatureOverride = null;
      this.topPOverride = null;
      this.topKOverride = null;
      this.minPOverride = null;
      this.typicalPOverride = null;
      this.presencePenaltyOverride = null;
      this.repetitionPenaltyOverride = null;
      this.reasoningEffort = null;
      changed = true;
    }

    const setIf = (keys, prop, parser) => {
      for (const k of keys) {
        if (k in updates) {
          const nxt = parser(updates[k]);
          if (nxt !== undefined && this[prop] !== nxt) {
            this[prop] = nxt;
            changed = true;
          }
          break;
        }
      }
    };

    setIf(['temperature', 'temp'], 'temperatureOverride', (v) => parseOptFloat(v, 0.0, 2.0));
    setIf(['topP', 'top_p'], 'topPOverride', (v) => parseOptFloat(v, 0.05, 1.0));
    setIf(['topK', 'top_k'], 'topKOverride', (v) => parseOptInt(v, 1, 512));
    setIf(['minP', 'min_p'], 'minPOverride', (v) => parseOptFloat(v, 0.0, 0.5));
    setIf(['typicalP', 'typical_p'], 'typicalPOverride', (v) => parseOptFloat(v, 0.05, 1.0));
    setIf(['presencePenalty', 'presence_penalty'], 'presencePenaltyOverride', (v) => parseOptFloat(v, -2.0, 2.0));
    setIf(['repetitionPenalty', 'repetition_penalty'], 'repetitionPenaltyOverride', (v) => parseOptFloat(v, 0.5, 2.0));

    for (const rk of ['reasoningEffort', 'reasoning_effort']) {
      if (rk in updates) {
        const raw = updates[rk];
        const nxt =
          raw === null || /^(?:|auto|default)$/i.test(String(raw).trim()) ? null : String(raw).trim();
        if (this.reasoningEffort !== nxt) {
          this.reasoningEffort = nxt;
          changed = true;
        }
        break;
      }
    }

    if (changed || updates.resetBaseline || updates.reset_baseline) {
      this.specControlSeq = (this.specControlSeq || 0) + 1;
    }
    return changed;
  }

  /**
   * Push live speculation & sampling meta-parameter overrides (`temperature`, `topP`, `topK`, `minP`,
   * `typicalP`, `presencePenalty`, `repetitionPenalty`, `reasoningEffort`, `resetBaseline`, `clearAll`)
   * both locally AND over sealed E2EE `/e2ee/spec_control` to the active Modal GPU container!
   */
  async updateSpecControl(updates = {}) {
    this.#applyLocalSpecUpdates(updates);
    let remoteAck = null;
    if (this.isReady()) {
      const replyKey = crypto.randomBytes(32);
      try {
        const sealed = await sealToPublicKey(
          JSON.stringify({
            op: 'spec_control',
            updates,
            replyKey: replyKey.toString('base64'),
            ts: Date.now(),
          }),
          this.workerPubKey,
        );
        const res = await fetch(`${this.workerUrl}/e2ee/spec_control`, {
          method: 'POST',
          headers: { 'content-type': 'application/json' },
          body: JSON.stringify(sealed),
          signal: AbortSignal.timeout(3000),
        });
        if (res.ok) {
          const env = await res.json();
          if (env && env.ciphertext && env.nonce) {
            const pt = await aeadDecrypt(env, replyKey, 'baffle-spec-ctl:0');
            remoteAck = JSON.parse(pt.toString('utf8'));
            pt.fill(0);
            if (remoteAck?.hw) {
              this.lastHw = remoteAck.hw;
            }
          }
        }
      } catch {
        /* fallback to local client-side overrides if worker predates /e2ee/spec_control */
      } finally {
        replyKey.fill(0);
      }
    }
    const specParams = this.getSpecParams();
    const ev = {
      event: 'spec_control_ack',
      gpu: this.gpuConfig.gpu,
      model: this.model,
      specParams,
      hw: remoteAck?.hw || this.lastHw || null,
      remoteApplied: Boolean(remoteAck?.ok),
    };
    this.#emitTelemetry(ev);
    return { ok: true, ...ev };
  }

  /**
   * Live mid-stream operator control (`act_now` to cut `<think>` and act immediately from KV prefix cache,
   * or `set_budgets` to dial `thinkBudgetTokens` / `maxTokensOverride` on the fly with mouse wheel!).
   */
  control({ action, steerNote = '', thinkBudget, maxTokens, ...specRest } = {}) {
    if (
      action === 'set_spec' ||
      specRest.temperature !== undefined ||
      specRest.topP !== undefined ||
      specRest.top_p !== undefined ||
      specRest.topK !== undefined ||
      specRest.top_k !== undefined ||
      specRest.minP !== undefined ||
      specRest.min_p !== undefined ||
      specRest.typicalP !== undefined ||
      specRest.typical_p !== undefined ||
      specRest.presencePenalty !== undefined ||
      specRest.presence_penalty !== undefined ||
      specRest.repetitionPenalty !== undefined ||
      specRest.repetition_penalty !== undefined ||
      specRest.reasoningEffort !== undefined ||
      specRest.reasoning_effort !== undefined ||
      specRest.clearAll ||
      specRest.resetOverrides ||
      specRest.resetBaseline
    ) {
      this.#applyLocalSpecUpdates(specRest);
    }
    if (thinkBudget !== undefined) {
      if (thinkBudget === null || thinkBudget === 'auto') this.thinkBudgetTokens = null;
      else if (thinkBudget === 0 || thinkBudget === 'off') this.thinkBudgetTokens = 0;
      else if (Number.isFinite(Number(thinkBudget))) {
        this.thinkBudgetTokens = Math.max(64, Math.trunc(Number(thinkBudget)));
      }
    }
    if (maxTokens !== undefined && Number.isFinite(Number(maxTokens)) && Number(maxTokens) >= 256) {
      this.maxTokensOverride = Math.trunc(Number(maxTokens));
    }

    const active = this.activeStreamCtrl;
    if (active) {
      if (action === 'act_now' && active.inThink()) {
        active.actNow(String(steerNote || '').trim(), 'operator_act_now');
        return {
          ok: true,
          handledInStream: true,
          thinkBudgetTokens: this.thinkBudgetTokens,
          maxTokensOverride: this.maxTokensOverride,
        };
      }
      // If wheeling `thinkBudget` down below already-streamed `<think>` tokens, flush `<think>` immediately!
      if (
        active.inThink() &&
        this.thinkBudgetTokens !== null &&
        active.estThinkTokens() >= Math.max(1, this.thinkBudgetTokens)
      ) {
        active.actNow('', 'think_budget_cap');
        return {
          ok: true,
          handledInStream: true,
          thinkBudgetTokens: this.thinkBudgetTokens,
          maxTokensOverride: this.maxTokensOverride,
        };
      }
      // Idempotency across multi-tick mouse-wheel bursts: once Pass 1 has ALREADY been cut and Pass 2
      // is transitioning on the KV cache (0 visible text yet), subsequent wheel ticks (`512 -> 256 -> 0`)
      // or duplicate empty `act_now` presses MUST report `handledInStream: true` so the caller never
      // mistakes the Pass 1 -> Pass 2 TTFT window for an unhandled cloud stream and aborts Pass 2!
      if (active.isTransitioningToAct() && !(action === 'act_now' && String(steerNote || '').trim())) {
        return {
          ok: true,
          handledInStream: true,
          thinkBudgetTokens: this.thinkBudgetTokens,
          maxTokensOverride: this.maxTokensOverride,
        };
      }
    }

    return {
      ok: true,
      handledInStream: false,
      thinkBudgetTokens: this.thinkBudgetTokens,
      maxTokensOverride: this.maxTokensOverride,
    };
  }

  /**
   * Connect directly to an already-running E2EE endpoint (used in unit tests & custom tunnels).
   */
  attachEndpoint({
    url,
    pubkeyBase64,
    model,
    gpu = '4xh100',
    lora = undefined,
    speculative = undefined,
    servingMerged = undefined,
    maxModelLen = undefined,
  }) {
    this.workerUrl = url;
    this.workerPubKey = Buffer.from(pubkeyBase64, 'base64');
    if (model) this.model = resolveHfModelId(model);
    this.gpuConfig = normalizeGpuPreset(gpu);
    if (lora !== undefined) this.activeLora = lora;
    if (speculative !== undefined) this.speculative = speculative;
    if (servingMerged !== undefined) this.servingMerged = Boolean(servingMerged);
    if (typeof maxModelLen === 'number' && maxModelLen > 0) this.maxModelLen = maxModelLen;
    this.startedAt = Date.now();
    this.state = 'ready';
    this.noteActivity();
    this._emitStateIfChanged();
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
    disableSpeculative = undefined,
    gpuSnapshot = undefined,
    engineParams = undefined,
    idleKillSec = undefined,
    costCapUsd = undefined,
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
    if (idleKillSec !== undefined) this.setIdleKillSec(idleKillSec);
    if (costCapUsd !== undefined) this.setCostCapUsd(costCapUsd);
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
    const effDisableSpec =
      disableSpeculative !== undefined
        ? Boolean(disableSpeculative)
        : Boolean(
            this.disableSpeculative ||
              /^(1|true|yes)$/i.test(String(process.env.BAFFLE_DISABLE_SPECULATIVE || '').trim()),
          );
    this.disableSpeculative = effDisableSpec;
    const effGpuSnapshot =
      gpuSnapshot !== undefined
        ? Boolean(gpuSnapshot)
        : Boolean(
            this.gpuSnapshot ||
              /^(1|true|yes)$/i.test(String(process.env.BAFFLE_MODAL_GPU_SNAPSHOT || '').trim()),
          );
    this.gpuSnapshot = effGpuSnapshot;

    if (engineParams && typeof engineParams === 'object') this.updateEngineParams(engineParams);
    const tWall0 = performance.now();
    let tGpuStart = tWall0;
    let coldPrepMs = 0;

    this.state = 'spawning';
    this.stoppedUnexpectedly = false;
    this._killing = false;
    this.spawnStartedAt = Date.now();
    this._billableEndAt = null;
    this.costCapHit = false;
    this.costCapReason = null;
    this.despawnReason = null;
    this._idleKillFired = false;
    this._costCapFired = false;
    this._lastStateKey = null;
    this.noteActivity();
    this._emitStateIfChanged();
    this.speculative = null;
    this.gpuSnapshotActive = false;
    this.lastError = null;
    this.clientKeypair = await generateX25519Keypair();

    // Auto-discover `@vault:hf/token`, `HF_TOKEN`, or `~/.cache/huggingface/token` for fast authenticated Xet pulls!
    const hfToken = this.#discoverLocalHfToken();

    const spawnPromise = new Promise((resolve, reject) => {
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
        ...(effDisableSpec ? ['--disable-speculative'] : []),
        ...(effGpuSnapshot ? ['--gpu-snapshot'] : []),
        ...(this.engineParams.gpuMemoryUtilization ? ['--gpu-memory-utilization', String(this.engineParams.gpuMemoryUtilization)] : []),
        ...(this.engineParams.maxNumSeqs ? ['--max-num-seqs', String(Math.trunc(this.engineParams.maxNumSeqs))] : []),
        ...(this.engineParams.maxNumBatchedTokens ? ['--max-num-batched-tokens', String(Math.trunc(this.engineParams.maxNumBatchedTokens))] : []),
        ...(this.engineParams.kvCacheDtype ? ['--kv-cache-dtype', this.engineParams.kvCacheDtype] : []),
        ...(this.engineParams.enablePrefixCaching === false ? ['--no-prefix-caching'] : []),
        ...(this.engineParams.enforceEager ? ['--enforce-eager'] : []),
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
        const clean = String(line || '').replace(/\x1b\[[0-9;]*[A-Za-z]/g, '').replace(/\r/g, '').trim();
        if (clean && !clean.includes('DeprecationWarning') && !clean.includes('WindowsSelectorEventLoopPolicy') && !/^[│┌┐└┘├┤─\s]+$/.test(clean)) {
          this.logRing.push({ ts: Date.now(), line: clean });
          if (this.logRing.length > 200) this.logRing.splice(0, this.logRing.length - 200);
          this.#emitTelemetry({ event: 'modal_log', line: clean });
        }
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
            this.gpuSnapshotActive = Boolean(info.gpuSnapshot);
            this.speculative = info.speculative || (info.dspark ? 'dspark(k=7)' : null);
            if (typeof info.maxModelLen === 'number' && info.maxModelLen > 0) this.maxModelLen = info.maxModelLen;
            if (info.lora !== undefined) this.activeLora = info.lora || null;
            this.startedAt = Date.now();
            this.state = 'ready';
            this.noteActivity();
            this._startIdleWatchdog();
            this._emitStateIfChanged();
            if (!this.modalCommand) {
              writeActiveModalWorkerFile({
                url: this.workerUrl,
                pubkeyBase64: info.pubkey,
                model: this.model,
                lora: this.activeLora || null,
                servingMerged: this.servingMerged,
                speculative: this.speculative || null,
                gpu: this.gpuConfig.gpu,
                gpuLabel: this.gpuConfig.label,
                maxModelLen: this.maxModelLen,
                pid: process.pid,
                startedAt: new Date().toISOString(),
              });
            }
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
          const clean = String(l || '').replace(/\x1b\[[0-9;]*[A-Za-z]/g, '').replace(/\r/g, '').trim();
          if (clean && !clean.includes('DeprecationWarning') && !clean.includes('WindowsSelectorEventLoopPolicy') && !/^[│┌┐└┘├┤─\s]+$/.test(clean)) {
            this.logRing.push({ ts: Date.now(), line: clean });
            if (this.logRing.length > 200) this.logRing.splice(0, this.logRing.length - 200);
            this.#emitTelemetry({ event: 'modal_log', line: clean });
          }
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
        const wasReady = this.state === 'ready';
        const prevUrl = this.workerUrl;
        if (!this.modalCommand && prevUrl) {
          removeActiveModalWorkerFile({ workerUrl: prevUrl });
        }
        this.proc = null;
        this.workerUrl = null;
        if (this.workerPubKey) this.workerPubKey.fill(0);
        this.workerPubKey = null;
        if (wasReady && !this._killing) {
          this.stoppedUnexpectedly = true;
        }
        this._billableEndAt = Date.now();
        this._stopIdleWatchdog();
        this.state = 'stopped';
        this._emitStateIfChanged();
        if (wasSpawning) {
          reject(new Error(`Modal sandbox exited before ready (code ${code})`));
        }
      });
    });
    this.activeSpawnPromise = spawnPromise;
    spawnPromise.finally(() => {
      if (this.activeSpawnPromise === spawnPromise) this.activeSpawnPromise = null;
    }).catch(() => {});
    return spawnPromise;
  }

  #startHeartbeats() {
    this.#stopHeartbeats();
    this.heartbeatTimer = setInterval(async () => {
      if (!this.isReady()) return;
      this._checkCostCap();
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

    this._killing = true;
    this.stoppedUnexpectedly = false;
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

    if (!this.modalCommand && this.workerUrl) {
      removeActiveModalWorkerFile({ workerUrl: this.workerUrl });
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
    this.stoppedUnexpectedly = false;
    this._killing = false;
    this._billableEndAt = Date.now();
    this._stopIdleWatchdog();
    this.state = 'stopped';
    this._emitStateIfChanged();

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
      this.lastHw = snap;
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
    const abortRemoteStreamById = (sid) => {
      if (!sid || !self.workerUrl || !self.workerPubKey) return;
      sealToPublicKey(
        JSON.stringify({ op: 'abort', streamId: sid, ts: Date.now() }),
        self.workerPubKey,
      )
        .then((sealedAbort) =>
          fetch(`${self.workerUrl}/e2ee/abort`, {
            method: 'POST',
            headers: { 'content-type': 'application/json' },
            body: JSON.stringify(sealedAbort),
            signal: AbortSignal.timeout(2000),
          }),
        )
        .catch(() => {});
    };

    return {
      name: `modal-e2ee(${self.gpuConfig.gpu})`,
      model: self.model,
      async *boost({ trunks = [], leaves = [], maxTokens, cancelPrior = false, signal } = {}) {
        if (!self.isReady()) {
          throw new Error('Modal E2EE worker is not running — spawn Modal cluster first');
        }
        self.activeTurns++;
        self.noteActivity();
        const replyKey = crypto.randomBytes(32);
        const boostId = `bst-${crypto.randomBytes(8).toString('hex')}`;
        const boostAc = new AbortController();
        const onOuterAbort = () => {
          boostAc.abort();
          abortRemoteStreamById(boostId);
        };
        signal?.addEventListener('abort', onOuterAbort, { once: true });

        const serializedTrunks = [];
        let maxTrunkEstToks = 0;
        for (const tr of trunks) {
          const ser = await serializeMessagesForModalVllm(tr.messages || [], {
            system: '',
            model: self.model,
            sanitizer: self.sanitizer || null,
            youtubeResolver: self.youtubeResolver || null,
            signal: boostAc.signal,
          });
          const trToks = Math.ceil(ser.totalTextChars / 3.2) + ser.extraMediaTokens;
          if (trToks > maxTrunkEstToks) maxTrunkEstToks = trToks;
          serializedTrunks.push({ trunkId: tr.trunkId, messages: ser.wireMessages });
        }
        const estPromptToks = maxTrunkEstToks;
        const ctxCeiling = self.maxModelLen || 65536;
        const safeMax = Math.max(256, Math.min(Number(maxTokens || 16384), ctxCeiling - estPromptToks - 512));

        const modelSpec = getModelSpec(self.model);
        const preparedLeaves = [];
        for (let idx = 0; idx < leaves.length; idx++) {
          const lf = leaves[idx];
          let leafWireMsgs = lf.messages;
          if (Array.isArray(lf.messages)) {
            const serLf = await serializeMessagesForModalVllm(lf.messages, {
              system: '',
              model: self.model,
              sanitizer: self.sanitizer || null,
              youtubeResolver: self.youtubeResolver || null,
              signal: boostAc.signal,
            });
            leafWireMsgs = serLf.wireMessages;
          }
          preparedLeaves.push({
            ...lf,
            ...(leafWireMsgs ? { messages: leafWireMsgs } : {}),
            cid: lf.cid || `c${idx}`,
            streamId: lf.streamId || `${boostId}-${idx}`,
            max_tokens: lf.max_tokens || safeMax,
          });
        }

        // Per-leaf `<think>...</think>` stream splitters!
        // When `baffle_deepseek_v41.jinja` (or Sovereign ChatML) prefills `<｜Assistant｜><think>` on `:think`
        // leaves without vLLM `--reasoning-parser` (avoided because `deepseek_r1` misroutes `:nocot` leaves!),
        // vLLM streams `<reasoning>...</think>\n```bf_ops...` inside `leaf_text`. Splitting per leaf here:
        //   1. Emits live `leaf_thinking` deltas so `+48`-token `[plan: ...]` pruning fires mid-thought.
        //   2. Strips the closing `</think>` cleanly so `:think` leaves never trip `cotLeak` in the CoW sieve!
        const leafSplitters = new Map(
          preparedLeaves.map((lf) => {
            const kw = lf.chat_template_kwargs || {};
            const effReLow = String(lf.reasoning_effort ?? 'low').trim().toLowerCase();
            const explicitThink = typeof kw.enable_thinking === 'boolean' ? kw.enable_thinking : undefined;
            const disablesViaEffort =
              effReLow === 'none' || effReLow === '0' || (!modelSpec.supportsReasoningEffort && effReLow === 'minimal');
            const startsInThink =
              explicitThink === false
                ? false
                : Boolean(
                    (modelSpec.promptPrefillsThink && !(modelSpec.supportsEnableThinking && disablesViaEffort)) ||
                      (modelSpec.supportsEnableThinking && explicitThink === true),
                  );
            return [lf.cid, new ThinkTagStreamSplitter({ startsInThink })];
          }),
        );
        const abortFn = (sid) => abortRemoteStreamById(sid);

        try {
          const inner = {
            boostId,
            cancelPrior: Boolean(cancelPrior),
            model: self.model,
            ...(self.activeLora ? { lora: self.activeLora } : {}),
            max_tokens: safeMax,
            replyKey: replyKey.toString('base64'),
            trunks: serializedTrunks,
            leaves: preparedLeaves,
          };
          const sealed = await sealToPublicKey(JSON.stringify(inner), self.workerPubKey);
          const streamIdleMs = Number(self.streamIdleTimeoutMs) > 0 ? Number(self.streamIdleTimeoutMs) : 180_000;
          const res = await raceWithAbort(
            fetch(`${self.workerUrl}/e2ee/chat/boost`, {
              method: 'POST',
              headers: { 'content-type': 'application/json' },
              body: JSON.stringify(sealed),
              signal: boostAc.signal,
            }),
            boostAc.signal,
            streamIdleMs,
          );
          if (!res.ok || !res.body) {
            throw new Error(`Modal E2EE boost HTTP ${res.status}`);
          }

          const decoder = new TextDecoder();
          let lineBuf = '';
          let expectedSeq = 0;

          for await (const chunkBytes of iterateWithIdleTimeout(res.body, {
            signal: boostAc.signal,
            firstChunkMs: streamIdleMs,
            idleMs: streamIdleMs,
          })) {
            lineBuf += decoder.decode(chunkBytes, { stream: true });
            let nl;
            while ((nl = lineBuf.indexOf('\n')) !== -1) {
              const line = lineBuf.slice(0, nl).trim();
              lineBuf = lineBuf.slice(nl + 1);
              if (!line) continue;

              const env = JSON.parse(line);
              if (env.seq !== expectedSeq) {
                throw new Error(`Modal E2EE boost sequence mismatch (expected ${expectedSeq}, got ${env.seq})`);
              }
              expectedSeq++;

              const aad = `baffle-stream-seq:${env.seq}`;
              const ptBuf = await aeadDecrypt(env, replyKey, aad);
              const ev = JSON.parse(ptBuf.toString('utf8'));
              ptBuf.fill(0);

              if (ev.t === 'telem') {
                self.lastHw = ev;
                self.#emitTelemetry({ event: 'turn_complete', hw: ev });
              }

              const sp = ev.cid ? leafSplitters.get(ev.cid) : null;
              if (ev.t === 'leaf_thinking' && ev.delta) {
                sp?.noteNativeReasoning();
                self.#emitTelemetry({ event: 'token_tick', kind: 'thinking', itlMs: ev.itlMs || 0 });
                yield { ...ev, abortLeaf: (sid) => abortFn(sid || ev.streamId) };
              } else if (ev.t === 'leaf_text' && ev.delta && sp) {
                self.#emitTelemetry({ event: 'token_tick', kind: 'text', itlMs: ev.itlMs || 0 });
                for (const part of sp.push(ev.delta)) {
                  if (!part.delta) continue;
                  yield {
                    ...ev,
                    t: part.t === 'thinking' ? 'leaf_thinking' : 'leaf_text',
                    delta: part.delta,
                    abortLeaf: (sid) => abortFn(sid || ev.streamId),
                  };
                }
              } else if (ev.t === 'leaf_done' && sp) {
                for (const tail of sp.flush()) {
                  if (!tail.delta) continue;
                  yield {
                    cid: ev.cid,
                    trunkId: ev.trunkId,
                    streamId: ev.streamId,
                    t: tail.t === 'thinking' ? 'leaf_thinking' : 'leaf_text',
                    delta: tail.delta,
                    itlMs: 0,
                    abortLeaf: (sid) => abortFn(sid || ev.streamId),
                  };
                }
                yield { ...ev, abortLeaf: (sid) => abortFn(sid || ev.streamId) };
              } else {
                yield {
                  ...ev,
                  abortLeaf: (sid) => abortFn(sid || ev.streamId),
                };
              }
            }
          }
        } finally {
          self.activeTurns = Math.max(0, self.activeTurns - 1);
          self.noteActivity();
          signal?.removeEventListener('abort', onOuterAbort);
          replyKey.fill(0);
        }
      },
      async *send({
        system,
        messages,
        signal,
        maxTokens,
        temperature,
        reasoningEffort,
        chatTemplateKwargs,
        cancelPrior = true,
      }) {
        if (!self.isReady()) {
          throw new Error('Modal E2EE worker is not running — run `/modal spawn 4xh100` or `/modal spawn 4xb200` first');
        }
        self.activeTurns++;
        self.noteActivity();
        const modelSpec = getModelSpec(self.model);
        const effReasoning =
          reasoningEffort ||
          self.reasoningEffort ||
          process.env.BAFFLE_REASONING_EFFORT ||
          modelSpec.defaultReasoningEffort ||
          'low';
        const effReLow = String(effReasoning || '').trim().toLowerCase();
        const forceSkipThinking = self.thinkBudgetTokens === 0;
        const rawCallerKwargs =
          chatTemplateKwargs && typeof chatTemplateKwargs === 'object' ? chatTemplateKwargs : undefined;
        // Ensure `deepseek_frontier` LoRAs trained with `<｜latest_reminder｜><turn_mode ... />`
        // (`tail_turn_mode: true`) receive matching tail formatting in Solo (`B=1`) mode too!
        const needsLoraTailTurnMode =
          Boolean(self.activeLora) &&
          modelSpec.family === 'deepseek_frontier' &&
          rawCallerKwargs?.tail_turn_mode === undefined;
        const baseEffKwargs = needsLoraTailTurnMode
          ? { ...(rawCallerKwargs || {}), tail_turn_mode: true }
          : rawCallerKwargs;
        const effChatTplKwargs = forceSkipThinking
          ? { ...(baseEffKwargs || {}), enable_thinking: false }
          : baseEffKwargs;
        const explicitEnableThinking =
          effChatTplKwargs && typeof effChatTplKwargs.enable_thinking === 'boolean'
            ? effChatTplKwargs.enable_thinking
            : undefined;
        const disablesThinkViaEffort =
          effReLow === 'none' || (!modelSpec.supportsReasoningEffort && effReLow === 'minimal');
        const startsInThink =
          explicitEnableThinking === false
            ? false
            : Boolean(
                (modelSpec.promptPrefillsThink && !(modelSpec.supportsEnableThinking && disablesThinkViaEffort)) ||
                  (modelSpec.supportsEnableThinking && explicitEnableThinking === true),
              );
        const isInkling = Boolean(modelSpec.supportsReasoningEffort);
        const serialized = await serializeMessagesForModalVllm(messages, {
          system,
          model: self.model,
          sanitizer: self.sanitizer || null,
          youtubeResolver: self.youtubeResolver || null,
          signal,
        });
        const flatMessages = serialized.wireMessages;
        // Dynamically clamp `max_tokens` against estimated input tokens (text + multimodal patch/video tokens)
        // so `prompt_tokens + max_tokens` NEVER exceeds vLLM's `--max-model-len`!
        const totalPromptChars = serialized.totalTextChars;
        const estPromptTokens = Math.ceil(totalPromptChars / 3.2) + serialized.extraMediaTokens;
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
        // Honor live `maxTokensOverride` (wheel-adjusted) or caller `maxTokens` up to `familyMax`
        const defaultOutBudget = modelSpec.alwaysReasoning
          ? familyMax
          : Math.min(familyMax, Math.max(16384, Math.floor(ctxCeiling / 2)));
        const callerMax = self.maxTokensOverride ?? maxTokens;
        const desiredMax = Number(callerMax) > 0 ? Math.min(Number(callerMax), familyMax) : defaultOutBudget;
        const safeMaxTokens = Math.max(1, Math.min(desiredMax, ctxCeiling - estPromptTokens - 512));

        const effTemp =
          typeof temperature === 'number' && Number.isFinite(temperature)
            ? temperature
            : typeof self.temperatureOverride === 'number' && Number.isFinite(self.temperatureOverride)
              ? self.temperatureOverride
              : (modelSpec.defaultTemperature ?? 0.2);

        const abortRemoteStream = (sid) => {
          if (!sid || !self.workerUrl || !self.workerPubKey) return;
          sealToPublicKey(
            JSON.stringify({ op: 'abort', streamId: sid, ts: Date.now() }),
            self.workerPubKey,
          )
            .then((sealedAbort) =>
              fetch(`${self.workerUrl}/e2ee/abort`, {
                method: 'POST',
                headers: { 'content-type': 'application/json' },
                body: JSON.stringify(sealedAbort),
                signal: AbortSignal.timeout(2000),
              }),
            )
            .catch(() => {});
        };

        // Turn-scoped controller kept alive across Pass 1 -> Pass 2 so rapid mouse-wheel bursts
        // (`auto -> 4k -> ... -> 0`) stay idempotent during Pass 2's KV-prefill TTFT window!
        const turnCtrlState = {
          activePassCtrl: null,
          cutPendingOrDone: false,
          sawAnyVisibleText: false,
        };
        const turnCtrl = {
          inThink: () => Boolean(turnCtrlState.activePassCtrl?.inThink()),
          estThinkTokens: () => turnCtrlState.activePassCtrl?.estThinkTokens() ?? 0,
          isTransitioningToAct: () => turnCtrlState.cutPendingOrDone && !turnCtrlState.sawAnyVisibleText,
          actNow: (steerNote = '', reason = 'operator_act_now') => {
            turnCtrlState.cutPendingOrDone = true;
            turnCtrlState.activePassCtrl?.actNow(steerNote, reason);
          },
        };
        const canStreamThinking =
          startsInThink ||
          (Boolean(modelSpec.supportsEnableThinking) && explicitEnableThinking !== false && !disablesThinkViaEffort);
        if (canStreamThinking && cancelPrior) self.activeStreamCtrl = turnCtrl;

        /**
         * Stream one E2EE pass. Supports live mid-`<think>` `actNow(steerNote)` interruption + dynamic
         * `thinkBudgetTokens` soft-cap, chaining Pass 2 directly from vLLM's prefix KV cache!
         */
        async function* runPass({
          passStartsInThink,
          passTplKwargs,
          passReasonEffort,
          abortOnThinkCycle = false,
          passTemp = effTemp,
          passPresencePenalty = modelSpec.defaultPresencePenalty,
        }) {
          const replyKey = crypto.randomBytes(32);
          const streamId = `bf-${crypto.randomBytes(8).toString('hex')}`;
          const splitter = new ThinkTagStreamSplitter({ startsInThink: passStartsInThink });
          const passAc = new AbortController();
          const onOuterAbort = () => {
            passAc.abort();
            abortRemoteStream(streamId);
          };
          signal?.addEventListener('abort', onOuterAbort, { once: true });
          let passThinkChars = 0;
          let passThinkChecked = 0;
          let passThinkTail = '';
          let passThinkBuf = '';
          let cycledThink = false;
          let forcedActNow = null;
          let repeatedOpsHit = null;
          let lastOpCheckLen = accumVisibleText.length;
          let passTextChars = 0;
          let passUsage = null;
          let passStopReason = 'end_turn';

          const ctrlHandle = {
            inThink: () => passTextChars === 0 && !splitter.closedOnce && !splitter.sawVisibleText && !forcedActNow,
            estThinkTokens: () => Math.ceil(passThinkChars / 3.8),
            actNow: (steerNote = '', reason = 'operator_act_now') => {
              if (forcedActNow) return;
              turnCtrlState.cutPendingOrDone = true;
              forcedActNow = { steerNote: String(steerNote || '').trim(), reason };
              passAc.abort();
            },
          };
          if (passStartsInThink || (canStreamThinking && passTplKwargs?.enable_thinking !== false)) {
            turnCtrlState.activePassCtrl = ctrlHandle;
          }

          const noteThinkDelta = (d) => {
            passThinkChars += d.length;
            if (passThinkBuf.length < 24576) {
              passThinkBuf = (passThinkBuf + d).slice(0, 24576);
            }
            // Cap runaway `<think>` traces before they exhaust `safeMaxTokens` and leave 0 tokens for `bf_ops`!
            // Explicit `self.thinkBudgetTokens` takes precedence; otherwise reserve >= 25% (at least 2,048 tokens
            // when `safeMaxTokens >= 6,144`) for the post-`</think>` ops/reply pass via KV-cached `prefill_thinking`.
            const autoThinkCap =
              safeMaxTokens >= 6144 ? Math.max(2048, safeMaxTokens - Math.max(2048, Math.floor(safeMaxTokens * 0.25))) : null;
            const tb = self.thinkBudgetTokens !== null ? self.thinkBudgetTokens : autoThinkCap;
            if (tb !== null && tb >= 0 && Math.ceil(passThinkChars / 3.8) >= Math.max(1, tb)) {
              forcedActNow = { steerNote: '', reason: 'think_budget_cap' };
              abortRemoteStream(streamId);
              passAc.abort();
              return true;
            }
            if (!abortOnThinkCycle) return false;
            passThinkTail = (passThinkTail + d).slice(-4096);
            if (passThinkChars - passThinkChecked >= 512) {
              passThinkChecked = passThinkChars;
              if (detectModalThinkCycle(passThinkTail)) {
                cycledThink = true;
                passAc.abort();
                return true;
              }
            }
            return false;
          };

          const noteVisibleDelta = (d) => {
            accumVisibleText += d;
            if (/\S/.test(d)) {
              passTextChars += d.length;
              turnCtrlState.sawAnyVisibleText = true;
            }
            if (
              injectCfg.enabled &&
              opRepeatRescues < injectCfg.maxRescues &&
              (d.includes('}') || accumVisibleText.length - lastOpCheckLen >= 96)
            ) {
              lastOpCheckLen = accumVisibleText.length;
              const hit = detectOpenOpsEnvelopeRepeat(accumVisibleText, { threshold: injectCfg.threshold });
              if (hit) {
                repeatedOpsHit = hit;
                passAc.abort();
                return true;
              }
            }
            return false;
          };

          try {
            const effTopP = self.topPOverride ?? modelSpec.defaultTopP;
            const effMinP = self.minPOverride ?? modelSpec.defaultMinP;
            const effTopK = self.topKOverride ?? modelSpec.defaultTopK;
            const effTypicalP = self.typicalPOverride ?? undefined;
            const effPresence = self.presencePenaltyOverride ?? passPresencePenalty;
            const effRepetition = self.repetitionPenaltyOverride ?? undefined;
            const inner = {
              streamId,
              cancelPrior: Boolean(cancelPrior),
              model: self.model,
              ...(self.activeLora ? { lora: self.activeLora } : {}),
              ...(self.guidedProtocol ? { guidedProtocol: true } : {}),
              ...(isInkling || modelSpec.supportsEnableThinking ? { reasoning_effort: passReasonEffort } : {}),
              ...(passTplKwargs && typeof passTplKwargs === 'object'
                ? { chat_template_kwargs: passTplKwargs }
                : {}),
              ...(effTopP !== undefined ? { top_p: effTopP } : {}),
              ...(effMinP !== undefined ? { min_p: effMinP } : {}),
              ...(effTopK !== undefined ? { top_k: effTopK } : {}),
              ...(effTypicalP !== undefined ? { typical_p: effTypicalP } : {}),
              ...(self.allowNativeTools ? { allowNativeTools: true } : {}),
              ...(effPresence !== undefined ? { presence_penalty: effPresence } : {}),
              ...(effRepetition !== undefined ? { repetition_penalty: effRepetition } : {}),
              max_tokens: safeMaxTokens,
              temperature: passTemp,
              replyKey: replyKey.toString('base64'),
              messages: flatMessages,
            };
            const sealed = await sealToPublicKey(JSON.stringify(inner), self.workerPubKey);
            const streamIdleMs = Number(self.streamIdleTimeoutMs) > 0 ? Number(self.streamIdleTimeoutMs) : 180_000;
            const res = await raceWithAbort(
              fetch(`${self.workerUrl}/e2ee/chat/stream`, {
                method: 'POST',
                headers: { 'content-type': 'application/json' },
                body: JSON.stringify(sealed),
                signal: passAc.signal,
              }),
              passAc.signal,
              streamIdleMs,
            );
            if (!res.ok || !res.body) {
              throw new Error(`Modal E2EE worker HTTP ${res.status}`);
            }

            const decoder = new TextDecoder();
            let lineBuf = '';
            let expectedSeq = 0;
            let sawStop = false;

            outerStream: for await (const chunkBytes of iterateWithIdleTimeout(res.body, {
              signal: passAc.signal,
              firstChunkMs: streamIdleMs,
              idleMs: streamIdleMs,
            })) {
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
                  if (noteThinkDelta(ev.delta)) break outerStream;
                } else if (ev.t === 'text' && ev.delta) {
                  self.#emitTelemetry({ event: 'token_tick', kind: 'text', itlMs: ev.itlMs || 0 });
                  for (const part of splitter.push(ev.delta)) {
                    if (part.delta) {
                      if (part.t === 'thinking') {
                        yield { ...part, itlMs: ev.itlMs || 0 };
                        if (noteThinkDelta(part.delta)) break outerStream;
                      } else {
                        yield { ...part, itlMs: ev.itlMs || 0 };
                        if (noteVisibleDelta(part.delta)) break outerStream;
                      }
                    }
                  }
                } else if (ev.t === 'telem') {
                  self.lastHw = ev;
                  self.#emitTelemetry({ event: 'turn_complete', hw: ev });
                } else if (ev.t === 'usage') {
                  passUsage = {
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
                    if (tail.delta) {
                      if (tail.t === 'thinking') {
                        passThinkChars += tail.delta.length;
                        if (passThinkBuf.length < 24576) passThinkBuf = (passThinkBuf + tail.delta).slice(0, 24576);
                        yield tail;
                      } else {
                        yield tail;
                        if (noteVisibleDelta(tail.delta)) break outerStream;
                      }
                    }
                  }
                  sawStop = true;
                  passStopReason = ev.reason || 'end_turn';
                }
              }
            }

            if (!sawStop && !cycledThink && !forcedActNow && !repeatedOpsHit) {
              for (const tail of splitter.flush()) {
                if (tail.delta) {
                  if (tail.t === 'thinking') {
                    passThinkChars += tail.delta.length;
                    if (passThinkBuf.length < 24576) passThinkBuf = (passThinkBuf + tail.delta).slice(0, 24576);
                    yield tail;
                  } else {
                    yield tail;
                    if (noteVisibleDelta(tail.delta)) break;
                  }
                }
              }
              throw new Error('Modal E2EE stream premature close before stop event');
            }
          } catch (err) {
            if (!cycledThink && !forcedActNow && !repeatedOpsHit) {
              if (signal?.aborted) throw err;
              // Modal's HTTP tunnel proxy (`*.w.modal.host`) can drop a long-lived (>90s) SSE stream
              // (`TypeError: terminated` / `UND_ERR_SOCKET`) during multi-minute `<think>` traces even
              // while the container & vLLM remain healthy! If we were still inside `<think>` with 0 visible
              // text, recover seamlessly in-turn by chaining Pass 2 (`prefill_thinking`) on the KV cache!
              const errMsg = String(err?.message || err);
              const isMidThinkTunnelDrop =
                passTextChars === 0 &&
                passThinkChars > 0 &&
                !splitter.closedOnce &&
                !splitter.sawVisibleText &&
                Boolean(self.workerUrl && self.workerPubKey) &&
                /terminated|socket|ECONNRESET|UND_ERR|fetch failed|premature close/i.test(errMsg);
              if (isMidThinkTunnelDrop) {
                forcedActNow = { steerNote: '', reason: 'tunnel_drop_recovery' };
                abortRemoteStream(streamId);
              } else {
                throw err;
              }
            } else if (signal?.aborted) {
              throw err;
            }
          } finally {
            if (turnCtrlState.activePassCtrl === ctrlHandle) turnCtrlState.activePassCtrl = null;
            signal?.removeEventListener('abort', onOuterAbort);
            replyKey.fill(0);
          }

          return {
            thinkChars: passThinkChars,
            thinkBuf: passThinkBuf,
            textChars: passTextChars,
            closedThink: splitter.closedOnce || splitter.sawVisibleText,
            cycledThink,
            forcedActNow,
            repeatedOpsHit,
            usage: passUsage,
            stopReason: passStopReason,
          };
        }

        const injectCfg = resolveOpRepeatInjectConfig(process.env, self.opRepeatInject);
        let accumThink = '';
        let accumVisibleText = '';
        let opRepeatRescues = 0;
        let latestInToks = 0;
        let totalOutToks = 0;
        let sawAnyUsage = false;

        const recordPassUsage = (u) => {
          if (!u) return;
          sawAnyUsage = true;
          if (u.in) latestInToks = u.in;
          totalOutToks += u.out || 0;
        };

        try {
        let curRes;
        const p1Gen = runPass({
          passStartsInThink: startsInThink,
          passTplKwargs: effChatTplKwargs,
          passReasonEffort: forceSkipThinking ? 'none' : effReasoning,
          abortOnThinkCycle: canStreamThinking && Boolean(modelSpec.supportsEnableThinking),
        });
        for (;;) {
          const step = await p1Gen.next();
          if (step.done) {
            curRes = step.value;
            break;
          }
          yield step.value;
        }
        recordPassUsage(curRes.usage);
        if (!curRes.cycledThink && curRes.thinkBuf.trim()) {
          accumThink = curRes.thinkBuf.trim();
        }
        if (curRes.forcedActNow) {
          const note = curRes.forcedActNow.steerNote
            ? `[Operator live steer — pivot immediately]: ${curRes.forcedActNow.steerNote}`
            : '[Concluding analysis — acting directly now.]';
          accumThink = accumThink ? `${accumThink}\n\n${note}` : note;
          self.#emitTelemetry({
            event: 'think_flushed',
            reason: curRes.forcedActNow.reason,
            steered: Boolean(curRes.forcedActNow.steerNote),
          });
        }

        // 1. If Pass 1 stopped inside `<think>` / `to=self` with 0 visible text (operator `actNow`, `thinkBudget` cap,
        //    `<think>` cycle, OR premature `<|eot|>` / `<|im_end|>` / `max_tokens`), chain Pass 2 — preserving Pass 1's
        //    CoT via `prefill_thinking` so the model acts immediately from its KV prefix cache!
        const shouldAutoContinueAfterThink =
          (canStreamThinking || Boolean(curRes.forcedActNow)) &&
          !signal?.aborted &&
          !curRes.repeatedOpsHit &&
          curRes.textChars === 0 &&
          (Boolean(curRes.forcedActNow) ||
            (Boolean(modelSpec.supportsEnableThinking) &&
              curRes.thinkChars > 0 &&
              (curRes.cycledThink ||
                ((curRes.stopReason === 'end_turn' || curRes.stopReason === 'max_tokens') && !curRes.closedThink))));

        if (shouldAutoContinueAfterThink) {
          const wasCycled = curRes.cycledThink;
          const p2Gen = runPass({
            passStartsInThink: false,
            passTplKwargs: {
              ...(effChatTplKwargs && typeof effChatTplKwargs === 'object' ? effChatTplKwargs : {}),
              enable_thinking: false,
              ...(!wasCycled && accumThink ? { prefill_thinking: accumThink } : {}),
            },
            passReasonEffort: 'none',
            ...(wasCycled
              ? {
                  passTemp: Math.max(effTemp, 0.4),
                  passPresencePenalty: Math.max(modelSpec.defaultPresencePenalty ?? 0, 0.45),
                }
              : {}),
          });
          for (;;) {
            const step = await p2Gen.next();
            if (step.done) {
              curRes = step.value;
              break;
            }
            yield step.value;
          }
          recordPassUsage(curRes.usage);
        }

        // 2. Autoregressive mid-`da_ops`/`bf_ops` repeated-op rescue:
        //    Close the broken block with `// [aborted: repeated op]`, inject the self-correction prompt
        //    into BOTH the live stream and `prefill_assistant`, and resume directly from the prefix KV cache!
        while (curRes.repeatedOpsHit && !signal?.aborted && opRepeatRescues < injectCfg.maxRescues) {
          const hit = curRes.repeatedOpsHit;
          opRepeatRescues++;
          const resolvedPrompt = injectCfg.promptTemplate.replace(/\{fence\}/g, hit.fenceLang);
          const nl = accumVisibleText.endsWith('\n') ? '' : '\n';
          const injectDelta = `${nl}${ABORTED_OPS_SENTINEL}\n${hit.fenceTicks}\n${resolvedPrompt}\n`;
          accumVisibleText += injectDelta;
          yield { t: 'text', delta: injectDelta, itlMs: 0 };
          self.#emitTelemetry({
            event: 'op_repeat_injected',
            rescue: opRepeatRescues,
            fence: hit.fenceLang,
            repeatedOp: hit.repeatedOp,
          });

          const rescueGen = runPass({
            passStartsInThink: false,
            passTplKwargs: {
              ...(chatTemplateKwargs && typeof chatTemplateKwargs === 'object' ? chatTemplateKwargs : {}),
              enable_thinking: false,
              ...(accumThink ? { prefill_thinking: accumThink } : {}),
              prefill_assistant: accumVisibleText,
            },
            passReasonEffort: 'none',
            passTemp: Math.max(effTemp, 0.35 + 0.05 * opRepeatRescues),
            passPresencePenalty: Math.max(modelSpec.defaultPresencePenalty ?? 0, 0.35 + 0.1 * opRepeatRescues),
          });
          for (;;) {
            const step = await rescueGen.next();
            if (step.done) {
              curRes = step.value;
              break;
            }
            yield step.value;
          }
          recordPassUsage(curRes.usage);
        }

        if (sawAnyUsage) {
          yield {
            t: 'usage',
            in: latestInToks,
            out: totalOutToks,
            cacheRead: 0,
            cacheWrite: 0,
            contextIn: latestInToks,
          };
        }
        yield { t: 'stop', reason: curRes.stopReason };
        } finally {
          self.activeTurns = Math.max(0, self.activeTurns - 1);
          self.noteActivity();
          if (self.activeStreamCtrl === turnCtrl) self.activeStreamCtrl = null;
        }
      },
      async countTokens() {
        return null;
      },
    };
  }
}