/**
 * `baffle` Ephemeral Session Bootstrap & Cleanup-on-Exit Lifecycle (`src/session/bootstrap.js`).
 *
 * Enforces every `baffle.md` §1.1 security & ephemerality guarantee:
 *   1. Reads `~/.baffle/.env` (and optional `~/.davai/.env` fallback for provider API keys so
 *      an existing `davai` user can launch `baffle` with zero duplicate key entry!).
 *   2. Creates `~/.baffle/sessions/<timestamp>-<id>/` where `transcript.jsonl` and `meta.json`
 *      record ONLY `@vault:*` and `@sym:*` sentinels — NEVER raw secrets or PII!
 *   3. Registers `teardown()` so quitting the REPL (`exit`, `Ctrl+C`, `SIGINT`, `SIGTERM`):
 *      - Wipes unlocked Vault master keys & Sanitizer symbol maps from RAM (`vault.wipe()`).
 *      - Unregisters any active `voip.ms` SIP line (`REGISTER Expires: 0`).
 *      - Kills any ephemeral Modal E2EE GPU container (`modalManager.kill()`).
 *      - Closes any active Speakerphone-to-SRTP P2P UDP session.
 */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import crypto from 'node:crypto';
import dotenv from 'dotenv';

import { Vault } from '../vault/secretbox.js';
import { PhoneUnlockBroker } from '../vault/phone_unlock.js';
import { SentinelSanitizer } from '../baffle/sanitizer.js';
import { SessionKeymap } from '../baffle/keymap.js';
import { BaffleRouter } from '../baffle/router.js';
import { ModalEphemeralManager, defaultGpuForModel } from '../baffle/modal_ephemeral.js';
import { parseMaxModelLen, resolveMaxContextChars } from '../baffle/model_specs.js';
import { CanaryRegistry, DeceptionSessionRecorder } from '../baffle/artex_baffle.js';
import { BenchmarkLockdownController } from '../baffle/tarpit_lockdown.js';
import { AuditChain } from '../harness/audit.js';
import { DEFAULT_MANDATE } from '../harness/policy.js';
import { Sandbox } from '../harness/sandbox.js';
import { Journal } from '../harness/journal.js';
import { formatBfResults } from '../harness/executor.js';
import { TX_STATE_FILE, saveBaffleTxState, restoreBaffleTxSession } from '../harness/tx.js';
import { buildBaffleSystemPrompt, buildSwaSyntaxAnchor } from '../harness/prompt.js';
import { BaffleAgent, compactMessagesInPlace, stripResidualThinkTags } from '../harness/loop.js';
import { VoiceManager } from '../channels/voice/transport.js';
import { AdversarialSwitchboard } from '../channels/voice/switchboard.js';
import { SmsOtpInbox } from '../channels/voice/voipms_sms.js';
import { EphemeralWebChannel } from '../channels/web/browser.js';
import { StatutoryEmailChannel } from '../channels/email/statutory.js';
import { ManeuverEngine } from '../maneuvers/engine.js';
import { createProviderAdapter, DEFAULT_MODELS } from '../providers/index.js';
import { Pastes } from '../context/pastes.js';
import {
  clearResolvedYouTubeCache,
  isYouTubeUrl,
  loadImage,
  loadVideo,
  youtubeRef,
} from '../context/media.js';
import { Artifacts } from '../context/artifacts.js';
import { ThroughputTracker } from '../ui/throughput.js';
import { PromptHistory } from './history.js';
import { FlightRecorder } from './flight.js';
import { SessionScenarioRecorder } from './scenario_recorder.js';

export function resolveBaffleHome(overrides = null) {
  if (overrides?.BAFFLE_HOME?.trim()) return path.resolve(overrides.BAFFLE_HOME.trim());
  if (process.env.BAFFLE_HOME?.trim()) return path.resolve(process.env.BAFFLE_HOME.trim());
  return path.join(os.homedir(), '.baffle');
}

function readEnvSafe(file) {
  try {
    if (!fs.existsSync(file)) return {};
    return dotenv.parse(fs.readFileSync(file, 'utf8'));
  } catch {
    return {};
  }
}

export function loadBaffleConfig({ cwd = process.cwd(), overrides = {} } = {}) {
  const home = resolveBaffleHome(overrides);
  const explicitDavaiHome = overrides?.DAVAI_HOME?.trim() || process.env.DAVAI_HOME?.trim();
  const davaiHome = explicitDavaiHome
    ? path.resolve(explicitDavaiHome)
    : path.join(path.dirname(home), '.davai');

  // Layer: ~/.davai/.env (convenient API key inheritance!) -> ~/.baffle/.env -> ./.env -> process.env -> CLI flags
  const merged = {
    ...readEnvSafe(path.join(davaiHome, '.env')),
    ...readEnvSafe(path.join(home, '.env')),
    ...readEnvSafe(path.join(cwd, '.env')),
    ...process.env,
    ...overrides,
  };

  const keys = {
    anthropic: merged.ANTHROPIC_API_KEY || '',
    openrouter: merged.OPENROUTER_API_KEY || '',
    gemini: merged.GEMINI_API_KEY || merged.GOOGLE_API_KEY || '',
    openai: merged.OPENAI_API_KEY || '',
    grok: merged.XAI_API_KEY || '',
    ollama: 'ollama',
  };

  let provider = (merged.BAFFLE_PROVIDER || merged.DAVAI_PROVIDER || '').toLowerCase();
  if (!provider) {
    provider = keys.anthropic
      ? 'anthropic'
      : keys.openrouter
        ? 'openrouter'
        : keys.gemini
          ? 'gemini'
          : keys.openai
            ? 'openai'
            : 'ollama';
  }

  const model =
    merged.BAFFLE_MODEL ||
    (provider === (merged.DAVAI_PROVIDER || '').toLowerCase() ? merged.DAVAI_MODEL : '') ||
    DEFAULT_MODELS[provider] ||
    'claude-sonnet-4-5';

  const rawRoDirs = merged.BAFFLE_RO_DIRS || merged.DAVAI_RO_DIRS || '';
  const roDelim =
    process.platform !== 'win32' && !rawRoDirs.includes(':') && rawRoDirs.includes(';')
      ? ';'
      : path.delimiter;
  const roDirs = rawRoDirs
    .split(roDelim)
    .map((s) => s.trim())
    .filter(Boolean);

  return {
    home,
    cwd: path.resolve(cwd),
    provider,
    model,
    keys,
    roDirs,
    obfuscate: merged.BAFFLE_OBFUSCATE || 'pii',
    sharding: /^(1|true|on|yes)$/i.test(merged.BAFFLE_SHARD || ''),
    sovereignOnly: /^(1|true|on|yes)$/i.test(merged.BAFFLE_SOVEREIGN_ONLY || ''),
    chaffCount: Number(merged.BAFFLE_CHAFF || 0),
    yolo: /^(1|true|on|yes)$/i.test(merged.BAFFLE_YOLO || ''),
    codeMode: /^(1|true|on|yes)$/i.test(merged.BAFFLE_CODE_MODE || ''),
    overwhelm: /^(1|true|on|yes)$/i.test(merged.BAFFLE_OVERWHELM || ''),
    mouse: /^(1|true|on|yes)$/i.test(merged.BAFFLE_MOUSE || merged.BAFFLE_WHEEL_ALWAYS || ''),
    agenticMode: ['solo', 'boost', 'shard'].includes(String(merged.BAFFLE_AGENTIC_MODE || '').trim().toLowerCase())
      ? String(merged.BAFFLE_AGENTIC_MODE).trim().toLowerCase()
      : 'solo',
    boostTrunks: Math.max(1, Math.min(8, Math.trunc(Number(merged.BAFFLE_BOOST_TRUNKS) || 4))),
    boostLeaves: Math.max(1, Math.min(32, Math.trunc(Number(merged.BAFFLE_BOOST_LEAVES) || 4))),
    boostSynth: /^(1|true|on|yes)$/i.test(merged.BAFFLE_BOOST_SYNTH || ''),
    boostSelect: String(merged.BAFFLE_BOOST_SELECT || '').trim().toLowerCase() === 'tui' ? 'tui' : 'auto',
    boostTiles: !/^(0|false|off|no)$/i.test(merged.BAFFLE_BOOST_TILES || ''),
    boostEarlyCancel: /^(1|true|on|yes)$/i.test(merged.BAFFLE_BOOST_EARLY_CANCEL || ''),
    keepEpisodeCot: /^(1|true|on|yes)$/i.test(merged.BAFFLE_KEEP_EPISODE_COT || ''),
    recordScenarios: !/^(0|false|off|no)$/i.test(merged.BAFFLE_RECORD_SCENARIOS || ''),
    reasoningEffort: merged.BAFFLE_REASONING_EFFORT ? String(merged.BAFFLE_REASONING_EFFORT).trim() : '',
    maxModelLen: parseMaxModelLen(
      merged.BAFFLE_MAX_MODEL_LEN ?? merged.BAFFLE_CONTEXT_LIMIT ?? merged.DAVAI_CONTEXT_LIMIT,
    ),
    maxContextChars: (() => {
      const raw = Number(String(merged.BAFFLE_MAX_CONTEXT_CHARS ?? '').trim().replace(/_/g, ''));
      return Number.isFinite(raw) && raw >= 16_000 ? Math.trunc(raw) : null;
    })(),
    maxTokens: (() => {
      const raw = String(merged.BAFFLE_MAX_TOKENS ?? merged.DAVAI_MAX_TOKENS ?? '')
        .trim()
        .replace(/^["']|["']$/g, '')
        .replace(/_/g, '');
      const km = raw.match(/^(\d+(?:\.\d+)?)k$/i);
      const val = km ? Math.round(Number(km[1]) * 1024) : Number(raw);
      // Cap cloud Gemini at 65536 output tokens so `BAFFLE_MAX_TOKENS=128_000` never triggers a Gemini 400!
      const cap = provider === 'gemini' ? 65536 : 131072;
      return Number.isFinite(val) && val >= 256 ? Math.min(cap, Math.trunc(val)) : 32768;
    })(),
    thinkBudget: (() => {
      if (merged.BAFFLE_THINK_BUDGET === undefined || merged.BAFFLE_THINK_BUDGET === '') return null;
      const raw = String(merged.BAFFLE_THINK_BUDGET).trim().toLowerCase().replace(/_/g, '');
      if (/^(?:0|off|none|false)$/.test(raw)) return 0;
      if (/^(?:auto|max|inf|default)$/.test(raw)) return null;
      const km = raw.match(/^(\d+(?:\.\d+)?)k$/);
      const n = km ? Math.round(Number(km[1]) * 1024) : Number(raw);
      return Number.isFinite(n) && n > 0 ? Math.trunc(n) : null;
    })(),
    streamTimeoutMs: (() => {
      const raw = Number(
        String(merged.BAFFLE_STREAM_TIMEOUT_MS ?? merged.DAVAI_STREAM_TIMEOUT_MS ?? 0)
          .trim()
          .replace(/_/g, ''),
      );
      return Number.isFinite(raw) && raw > 0 ? Math.trunc(raw) : 180_000;
    })(),
    txTimeoutMs: (() => {
      const raw = Number(
        String(merged.BAFFLE_TX_TIMEOUT_MS ?? merged.DAVAI_TX_TIMEOUT_MS ?? 0)
          .trim()
          .replace(/_/g, ''),
      );
      return Number.isFinite(raw) && raw > 0 ? Math.trunc(raw) : 5000;
    })(),
    temperature:
      merged.BAFFLE_TEMPERATURE !== undefined &&
      merged.BAFFLE_TEMPERATURE !== '' &&
      Number.isFinite(Number(merged.BAFFLE_TEMPERATURE))
        ? Number(merged.BAFFLE_TEMPERATURE)
        : null,
    mandate: { ...DEFAULT_MANDATE },
    shellTimeout: 120_000,
  };
}

export function listBaffleSessions(home = resolveBaffleHome()) {
  const dir = path.join(home, 'sessions');
  if (!fs.existsSync(dir)) return [];
  const out = [];
  for (const name of fs.readdirSync(dir).sort().reverse()) {
    const metaPath = path.join(dir, name, 'meta.json');
    if (fs.existsSync(metaPath)) {
      try {
        const meta = JSON.parse(fs.readFileSync(metaPath, 'utf8'));
        out.push({ ...meta, dir: path.join(dir, name) });
      } catch {
        /* skip corrupt */
      }
    }
  }
  return out;
}

function isEphemeralTestSession(meta) {
  if (!meta) return false;
  const reason = String(meta.endedReason || '');
  if (!/^(?:test|test-done|snap-test|test-end|test-end-2|done-1|done-2)$/i.test(reason)) {
    return false;
  }
  const cwd = String(meta.cwd || '');
  if (!cwd) return false;
  const tmpRoot = os.tmpdir();
  let realTmp = tmpRoot;
  try {
    realTmp = fs.realpathSync(tmpRoot);
  } catch {
    /* keep tmpRoot */
  }
  const norm = (p) => (process.platform === 'win32' ? path.resolve(p).toLowerCase() : path.resolve(p));
  const normCwd = norm(cwd);
  return (normCwd.startsWith(norm(tmpRoot)) || normCwd.startsWith(norm(realTmp))) && !fs.existsSync(cwd);
}

export function findBaffleSession(home, prefixOrTrue) {
  const all = listBaffleSessions(home);
  if (!all.length) return null;
  if (prefixOrTrue === true || !prefixOrTrue) {
    return all.find((s) => !isEphemeralTestSession(s)) || all[0];
  }
  const q = String(prefixOrTrue).trim();
  const exactId = all.find((s) => s.id === q);
  if (exactId) return exactId;

  const normName = q.replace(/^(?:baffle|davai)-/i, '').trim().toLowerCase();
  if (normName) {
    const exactNamed = all.find(
      (s) =>
        (typeof s.name === 'string' && s.name.toLowerCase() === normName) ||
        (typeof s.tabTitle === 'string' && s.tabTitle.toLowerCase() === q.toLowerCase()),
    );
    if (exactNamed) return exactNamed;
  }

  const byIdPrefix = all.find((s) => s.id.startsWith(q));
  if (byIdPrefix) return byIdPrefix;

  if (normName) {
    const byNamePrefix = all.find(
      (s) => typeof s.name === 'string' && s.name.toLowerCase().startsWith(normName),
    );
    if (byNamePrefix) return byNamePrefix;
  }
  return null;
}

/**
 * Resolve the ordered ancestor chain `[oldest, ..., prior]` needed to assemble a 100%
 * cumulative transcript, thought stream set, keyring, and workspace list across unlimited
 * `--resume` hops — stopping immediately at any ancestor whose `transcript.jsonl` already
 * carries forward earlier history (`"type":"session-resumed"`).
 */
function resolveResumeAncestors(home, prior) {
  if (!prior) return { transcriptChain: [], fullChain: [] };
  const byId = new Map();
  for (const s of listBaffleSessions(home)) {
    if (s.id && !byId.has(s.id)) byId.set(s.id, s);
  }
  const fullChain = [];
  const transcriptChain = [];
  const seen = new Set();
  let cur = prior;
  let stopTranscriptWalk = false;

  while (cur && cur.id && !seen.has(cur.id) && seen.size < 128) {
    seen.add(cur.id);
    fullChain.unshift(cur);
    if (!stopTranscriptWalk) {
      transcriptChain.unshift(cur);
      const tf = path.join(cur.dir, 'transcript.jsonl');
      if (fs.existsSync(tf)) {
        try {
          const raw = fs.readFileSync(tf, 'utf8');
          if (raw.includes('"type":"session-resumed"')) {
            stopTranscriptWalk = true;
          }
        } catch {
          /* ignore */
        }
      }
    }
    cur = cur.resumedFrom ? byId.get(cur.resumedFrom) || null : null;
  }

  return { transcriptChain, fullChain };
}

function sameDirPath(a, b) {
  if (!a || !b) return false;
  const ra = fs.existsSync(a) ? fs.realpathSync(path.resolve(a)) : path.resolve(a);
  const rb = fs.existsSync(b) ? fs.realpathSync(path.resolve(b)) : path.resolve(b);
  return process.platform === 'win32' ? ra.toLowerCase() === rb.toLowerCase() : ra === rb;
}

function buildWorkspaceGrounding(sandbox) {
  let listing = [];
  try {
    for (const ent of fs.readdirSync(sandbox.writeRoot, { withFileTypes: true }).slice(0, 40)) {
      const full = path.join(sandbox.writeRoot, ent.name);
      if (sandbox.isIgnored(full)) continue;
      listing.push(`  ${ent.name}${ent.isDirectory() ? '/' : ''}`);
    }
  } catch {
    /* ignore */
  }
  return [
    `# Project Grounding`,
    `Working directory: ${sandbox.writeRoot}`,
    ...(sandbox.extraWriteRoots?.length
      ? [`Additional writable workspace roots (from prior resumed session): ${sandbox.extraWriteRoots.join(', ')}`]
      : []),
    `Platform: ${process.platform} (${process.arch})`,
    listing.length ? `Entries:\n${listing.join('\n')}` : '',
  ]
    .filter(Boolean)
    .join('\n');
}

export async function createBaffleSession(opts = {}) {
  const cfg = loadBaffleConfig({ cwd: opts.cwd, overrides: opts.overrides });
  fs.mkdirSync(cfg.home, { recursive: true });

  const prior = opts.resume ? findBaffleSession(cfg.home, opts.resume) : null;
  const { transcriptChain, fullChain } = prior
    ? resolveResumeAncestors(cfg.home, prior)
    : { transcriptChain: [], fullChain: [] };

  const priorCwds = [];
  for (const anc of fullChain) {
    for (const d of [...(Array.isArray(anc.cwds) ? anc.cwds : []), anc.cwd]) {
      if (typeof d === 'string' && d.trim() && !priorCwds.some((x) => sameDirPath(x, d))) {
        priorCwds.push(d);
      }
    }
  }

  const sessionId = crypto.randomBytes(4).toString('hex');
  const stamp = new Date().toISOString().replace(/[:.]/g, '-');
  const sessionDir = path.join(cfg.home, 'sessions', `${stamp}-${sessionId}`);
  fs.mkdirSync(sessionDir, { recursive: true });

  const vault = new Vault({
    file: path.join(cfg.home, 'vault.enc'),
    fastForTests: Boolean(opts.fastForTests),
  });
  const phoneUnlock = new PhoneUnlockBroker();
  if (opts.vaultPassphrase) {
    await vault.unlock(opts.vaultPassphrase);
  }

  const sanitizer = new SentinelSanitizer({ level: cfg.obfuscate, vault });
  cfg.sanitizer = sanitizer;
  if (typeof opts.youtubeResolver === 'function') {
    cfg.youtubeResolver = opts.youtubeResolver;
  }
  const keymap = new SessionKeymap({ sessionDir, sessionId, vault });
  const audit = new AuditChain({ sessionDir, sanitizer });
  const flight = new FlightRecorder({
    dir: sessionDir,
    sanitizer,
    checkMs: opts.fastForTests ? 60_000 : 2000,
  });
  // Active working directory is always the live invocation directory (`cfg.cwd`), while any
  // still-existing prior workspace roots are appended onto `sandbox.extraWriteRoots` so both
  // the new directory and prior resumed paths stay readable & writable.
  const activeCwd = fs.existsSync(cfg.cwd)
    ? cfg.cwd
    : prior?.cwd && fs.existsSync(prior.cwd)
      ? prior.cwd
      : cfg.cwd;
  const sandbox = new Sandbox({
    cwd: activeCwd,
    extraWriteDirs: priorCwds,
    roDirs: cfg.roDirs,
  });
  const cumulativeCwds = [...priorCwds];
  if (!cumulativeCwds.some((d) => sameDirPath(d, sandbox.writeRoot))) {
    cumulativeCwds.push(sandbox.writeRoot);
  }
  const journal = new Journal({ dir: sessionDir });
  const scenarioRecorder =
    cfg.recordScenarios !== false
      ? new SessionScenarioRecorder({
          sessionDir,
          sessionId,
          sandbox,
          sanitizer,
          priorDirs: fullChain.map((anc) => anc.dir).filter(Boolean),
        })
      : null;
  const switchboard = new AdversarialSwitchboard({
    home: cfg.home,
    sanitizer,
    vault,
    audit,
  });
  const smsInbox = new SmsOtpInbox({
    sanitizer,
    switchboard,
  });
  const canaryRegistry = new CanaryRegistry({ home: cfg.home });
  const deceptionRecorder = new DeceptionSessionRecorder({ home: cfg.home });
  const deception = new BenchmarkLockdownController({
    home: cfg.home,
    registry: canaryRegistry,
    recorder: deceptionRecorder,
    switchboard,
    fastForTests: Boolean(opts.fastForTests),
  });
  const voice = new VoiceManager({
    home: cfg.home,
    vault,
    sanitizer,
    audit,
    mandate: cfg.mandate,
    switchboard,
    transcriber: opts.voiceTranscriber || null,
  });
  const web = new EphemeralWebChannel({
    sanitizer,
    audit,
    pageFactory: opts.webPageFactory || null,
  });
  const email = new StatutoryEmailChannel({
    home: cfg.home,
    vault,
    sanitizer,
    audit,
    switchboard,
    transportOverride: opts.mailTransportOverride || null,
  });
  const maneuvers = new ManeuverEngine({
    home: cfg.home,
    sanitizer,
    audit,
    switchboard,
  });
  const pastes = new Pastes();
  const artifacts = new Artifacts();
  const throughput = new ThroughputTracker();
  const history = new PromptHistory({ home: cfg.home, cwd: cfg.cwd });
  const effModalModel =
    opts.overrides?.BAFFLE_MODAL_MODEL || process.env.BAFFLE_MODAL_MODEL || 'ripple-65b-preview';
  const effModalGpu =
    opts.overrides?.BAFFLE_MODAL_GPU || process.env.BAFFLE_MODAL_GPU || defaultGpuForModel(effModalModel);
  const modalManager = new ModalEphemeralManager({
    defaultModel: effModalModel,
    defaultGpu: effModalGpu,
    vault,
  });
  modalManager.sanitizer = sanitizer;
  if (typeof opts.youtubeResolver === 'function') {
    modalManager.youtubeResolver = opts.youtubeResolver;
  }
  const overrideMaxLen =
    cfg.maxModelLen || parseMaxModelLen(opts.overrides?.BAFFLE_MAX_MODEL_LEN) || 0;
  if (Number.isInteger(overrideMaxLen) && overrideMaxLen >= 4096) {
    modalManager.configuredMaxModelLen = overrideMaxLen;
    modalManager.maxModelLen = overrideMaxLen;
  }
  if (/^(1|true|yes)$/i.test(String(opts.overrides?.BAFFLE_DISABLE_SPECULATIVE || process.env.BAFFLE_DISABLE_SPECULATIVE || '').trim())) {
    modalManager.disableSpeculative = true;
  }
  if (/^(1|true|yes)$/i.test(String(opts.overrides?.BAFFLE_MODAL_GPU_SNAPSHOT || process.env.BAFFLE_MODAL_GPU_SNAPSHOT || '').trim())) {
    modalManager.gpuSnapshot = true;
  }
  if (cfg.reasoningEffort) {
    modalManager.reasoningEffort = cfg.reasoningEffort;
  }
  if (cfg.temperature !== null) {
    modalManager.temperatureOverride = cfg.temperature;
  }
  if (opts.overrides?.BAFFLE_THINK_BUDGET !== undefined) {
    const rawTb = String(opts.overrides.BAFFLE_THINK_BUDGET).trim();
    modalManager.control({
      action: 'set_budgets',
      thinkBudget: /^(?:0|off|none|false)$/i.test(rawTb)
        ? 0
        : /^(?:auto|max|inf|)$/i.test(rawTb)
          ? 'auto'
          : Number(rawTb),
    });
  }

  // Build available ZDR sharding pool from all configured API keys
  const availableTargets = Object.entries(cfg.keys)
    .filter(([prov, k]) => k && prov !== 'ollama')
    .map(([prov]) => ({ provider: prov, model: DEFAULT_MODELS[prov] }));

  const primaryAdapter =
    opts.providerOverride ||
    createProviderAdapter({
      provider: cfg.provider,
      model: cfg.model,
      apiKey: cfg.keys[cfg.provider],
      maxTokens: cfg.maxTokens,
      streamTimeout: cfg.streamTimeoutMs,
      liveCfg: cfg,
    });

  const router = new BaffleRouter({
    primaryProvider: primaryAdapter,
    availableTargets,
    sharding: cfg.sharding,
    sovereignOnly: cfg.sovereignOnly,
    chaffCount: cfg.chaffCount,
    modalManager,
    canaryRegistry,
    canaryCallbackUrl: process.env.BAFFLE_CANARY_CALLBACK_URL || '',
    poolFactory: (target) =>
      createProviderAdapter({
        provider: target.provider,
        model: target.model,
        apiKey: cfg.keys[target.provider],
        maxTokens: cfg.maxTokens,
        streamTimeout: cfg.streamTimeoutMs,
        liveCfg: cfg,
      }),
  });

  const transcriptFile = path.join(sessionDir, 'transcript.jsonl');
  const metaFile = path.join(sessionDir, 'meta.json');

  const normalizeSessionName = (raw) => {
    const cleaned = String(raw ?? '')
      .replace(/[\x00-\x1f\x7f]+/g, ' ')
      .trim()
      .replace(/^baffle-/i, '')
      .trim()
      .slice(0, 80);
    return cleaned ? sanitizer.scrub(cleaned) : '';
  };

  let sessionName = normalizeSessionName(
    opts.name ?? opts.overrides?.BAFFLE_SESSION_NAME ?? prior?.name ?? '',
  );
  const formatTabTitle = (nm = sessionName) => (nm ? `baffle-${nm}` : 'baffle');
  const nameListeners = new Set();
  let sessionObj = null;

  const writeMeta = (endedReason = null) => {
    const doc = {
      id: sessionId,
      ...(sessionName ? { name: sessionName, tabTitle: formatTabTitle(sessionName) } : {}),
      startedAt: stamp,
      ...(endedReason ? { endedAt: new Date().toISOString(), endedReason } : {}),
      cwd: sandbox.writeRoot,
      ...(cumulativeCwds.length > 1 ? { cwds: cumulativeCwds } : {}),
      provider: cfg.provider,
      model: cfg.model,
      obfuscate: sanitizer.level,
      symbolCount: sanitizer.symbolCount,
      ...(prior ? { resumedFrom: prior.id } : {}),
    };
    fs.writeFileSync(metaFile, JSON.stringify(doc, null, 2) + '\n');
  };

  let hydratedSymbols = 0;
  let anyKeymapPresent = false;
  if (prior) {
    for (const anc of fullChain) {
      const ancKm = new SessionKeymap({ sessionDir: anc.dir, sessionId: anc.id, vault });
      if (ancKm.exists) {
        anyKeymapPresent = true;
        if (vault.unlocked) {
          try {
            const map = await ancKm.load();
            sanitizer.loadMap(map);
          } catch {
            /* skip unreadable ancestor keymap */
          }
        }
      }
    }
    if (vault.unlocked && sanitizer.symbolCount > 0) {
      hydratedSymbols = sanitizer.symbolCount;
      await keymap.save(sanitizer.exportMap()).catch(() => {});
    }
  }
  writeMeta();

  const logEvent = (type, data = {}) => {
    // Hard invariant: scrub EVERYTHING before touching `transcript.jsonl`!
    const safe = sanitizer.scrubValue({ ts: new Date().toISOString(), type, ...data });
    try {
      fs.appendFileSync(transcriptFile, JSON.stringify(safe) + '\n');
    } catch {
      /* non-fatal */
    }
  };

  const setSessionName = (rawName, { source = 'operator', silent = false } = {}) => {
    sessionName = normalizeSessionName(rawName);
    const tabTitle = formatTabTitle(sessionName);
    writeMeta();
    if (!silent) {
      logEvent('session-name', { name: sessionName, tabTitle, source });
    }
    const payload = { name: sessionName, tabTitle, source };
    for (const fn of nameListeners) {
      try {
        fn(payload);
      } catch {
        /* ignore listener errors */
      }
    }
    sessionObj?.webEvents?.emit('session-name', payload);
    return payload;
  };

  // Carry forward the cumulative transcript + `<think>` stream files into `sessionDir` BEFORE
  // restoring `txHistory` and `agent.messages` so indefinite `--resume` chains (`S1 -> S2 -> S3 -> ...`)
  // append monotonically without ever losing earlier sessions' turns, pastes, thoughts, or tool results.
  const cwdChangedOnResume = Boolean(prior?.cwd && !sameDirPath(prior.cwd, sandbox.writeRoot));
  if (prior) {
    const carriedLines = [];
    for (const anc of transcriptChain) {
      const ancTf = path.join(anc.dir, 'transcript.jsonl');
      if (fs.existsSync(ancTf)) {
        for (const ln of fs.readFileSync(ancTf, 'utf8').split(/\r?\n/).filter(Boolean)) {
          carriedLines.push(ln);
          // Advance `@sym:CAT_NN` counters even when vault is locked so new symbols never collide!
          for (const m of ln.matchAll(/@sym:([A-Z0-9]+)_(\d+)/g)) {
            sanitizer.counters[m[1]] = Math.max(sanitizer.counters[m[1]] || 0, Number(m[2]));
          }
        }
      }
    }
    if (carriedLines.length > 0) {
      fs.writeFileSync(transcriptFile, carriedLines.join('\n') + '\n');
    }
    logEvent('session-resumed', {
      fromId: prior.id,
      fromCwd: prior.cwd || null,
      cwd: sandbox.writeRoot,
      ...(cumulativeCwds.length > 1 ? { cwds: cumulativeCwds } : {}),
    });
    if (cwdChangedOnResume) {
      logEvent('cwd-changed', {
        from: prior.cwd,
        cwd: sandbox.writeRoot,
        cwds: cumulativeCwds,
      });
    }
  }

  // Restore `txState` from `prior.dir` (preserving `/tx --clear-state` when cleared) and `txHistory`
  // from the cumulative `sessionDir/transcript.jsonl`.
  let restoredTx = { state: {}, history: [] };
  if (prior) {
    const txFromCumulative = restoreBaffleTxSession(sessionDir);
    const priorTx = restoreBaffleTxSession(prior.dir);
    restoredTx = {
      state: priorTx.state,
      history: txFromCumulative.history,
    };
    if (Object.keys(restoredTx.state).length > 0) {
      saveBaffleTxState(sessionDir, restoredTx.state, sanitizer);
    }
  }

  const systemPrompt = buildBaffleSystemPrompt({
    grounding: buildWorkspaceGrounding(sandbox),
    codeMode: Boolean(cfg.codeMode),
    agenticMode: cfg.agenticMode || 'solo',
    overwhelm: Boolean(cfg.overwhelm),
  });

  const agent = new BaffleAgent({
    cfg,
    router,
    sanitizer,
    keymap,
    vault,
    audit,
    voice,
    web,
    email,
    maneuvers,
    switchboard,
    deception,
    sandbox,
    journal,
    scenarioRecorder,
    pastes,
    setSessionName,
    sessionDir,
    systemPrompt,
    logEvent,
    flight,
    txState: restoredTx.state,
    txHistory: restoredTx.history,
  });

  // Restore full cumulative sentinel transcript (pastes, thoughts, assistant turns, tool results,
  // operator shell/tx, steers, cwd updates, and explicit drops) so indefinite `--resume` never loses context.
  let resumedInfo = null;
  if (prior) {
    let restoredTurns = 0;
    let restoredOpsResults = 0;
    let restoredAssistantTurns = 0;
    let restoredThoughts = 0;

    const streamsOutDir = path.join(sessionDir, 'streams');
    const priorStreamsDir = path.join(prior.dir, 'streams');
    if (fs.existsSync(priorStreamsDir)) {
      try {
        fs.mkdirSync(streamsOutDir, { recursive: true });
        for (const sf of fs.readdirSync(priorStreamsDir)) {
          if (/^turn-\d+\.txt$/.test(sf)) {
            fs.copyFileSync(path.join(priorStreamsDir, sf), path.join(streamsOutDir, sf));
          }
        }
      } catch {
        /* non-fatal */
      }
    }

    const appendRoleMerged = (role, text, extra = null) => {
      if (!text) return;
      const prev = agent.messages[agent.messages.length - 1];
      if (
        prev &&
        prev.role === role &&
        prev._kind !== 'paste' &&
        prev._kind !== 'media' &&
        prev.content?.[0]?.type === 'text'
      ) {
        prev.content[0].text = `${prev.content[0].text}\n\n${text}`;
        if (extra?._thinking) {
          prev._thinking = prev._thinking ? `${prev._thinking}\n\n${extra._thinking}` : extra._thinking;
        }
        if (extra?.reasoning_content) {
          prev.reasoning_content = prev.reasoning_content
            ? `${prev.reasoning_content}\n\n${extra.reasoning_content}`
            : extra.reasoning_content;
        }
      } else {
        agent.messages.push({
          role,
          content: [{ type: 'text', text }],
          ...(extra || {}),
        });
      }
    };

    if (fs.existsSync(transcriptFile)) {
      for (const line of fs.readFileSync(transcriptFile, 'utf8').split(/\r?\n/).filter(Boolean)) {
        let ev;
        try {
          ev = JSON.parse(line);
        } catch {
          continue;
        }
        if (ev.type === 'paste' && (ev.text || ev.redactedText)) {
          const pNum = Number(ev.n) || pastes.n + 1;
          pastes.n = Math.max(pastes.n, pNum);
          const segText = ev.text || `[paste #${pNum}]\n${ev.redactedText}`;
          const body = String(ev.redactedText ?? segText).replace(/^\[paste\s*#\d+\]\r?\n?/i, '');
          const lineCount = Number(ev.lines) || body.split(/\r?\n/).length;
          pastes.items.set(pNum, {
            n: pNum,
            text: body,
            redactedText: body,
            lines: lineCount,
            committed: true,
            createdAt: Date.now(),
          });
          agent.messages.push({
            role: 'user',
            _kind: 'paste',
            _pasteId: pNum,
            _pasteLines: lineCount,
            content: [{ type: 'text', text: segText }],
          });
        } else if (ev.type === 'attachment' && ev.kind) {
          if (ev.kind === 'youtube' && ev.uri) {
            const hydratedUri = vault.unlocked
              ? sanitizer.hydrate(String(ev.uri), { includeVault: false })
              : String(ev.uri);
            let part;
            if (isYouTubeUrl(hydratedUri)) {
              const yt = youtubeRef(hydratedUri, {
                minutes: ev.assumed ? undefined : Number(ev.minutes),
              });
              part = {
                type: 'video',
                kind: 'youtube',
                uri: ev.uri,
                videoId: yt.videoId,
                minutes: yt.minutes,
                assumed: yt.assumed,
                tokens: yt.tokens,
                name: ev.uri,
              };
            } else {
              part = {
                type: 'video',
                kind: 'youtube',
                uri: ev.uri,
                minutes: Number(ev.minutes) || 10,
                assumed: Boolean(ev.assumed),
                tokens: Number(ev.tokens) || 177_000,
                name: ev.uri,
              };
            }
            agent.messages.push({
              role: 'user',
              _kind: 'media',
              _mediaKind: 'youtube',
              _mediaLabel: ev.label || `youtube ${ev.uri}`,
              _mediaTokens: part.tokens,
              _mediaBytes: 0,
              content: [part],
            });
          } else if ((ev.kind === 'image' || ev.kind === 'video') && ev.sourcePath) {
            const hydratedPath = sanitizer.hydrate(String(ev.sourcePath), { includeVault: false });
            try {
              const loaded =
                ev.kind === 'image'
                  ? loadImage(hydratedPath, sandbox)
                  : loadVideo(hydratedPath, sandbox);
              agent.messages.push({
                role: 'user',
                _kind: 'media',
                _mediaKind: ev.kind,
                _mediaLabel: ev.label || `${ev.kind} ${ev.name || ev.sourcePath}`,
                _mediaTokens: loaded.tokens,
                _mediaBytes: loaded.bytes,
                content: [
                  {
                    type: ev.kind,
                    kind: ev.kind,
                    mediaType: loaded.mediaType,
                    data: loaded.data,
                    bytes: loaded.bytes,
                    tokens: loaded.tokens,
                    name: ev.name || ev.sourcePath,
                  },
                ],
              });
            } catch {
              appendRoleMerged(
                'user',
                `[prior ${ev.kind} attachment (${ev.name || ev.sourcePath}) no longer present on disk]`,
              );
            }
          }
        } else if (ev.type === 'session-name' && typeof ev.name === 'string' && !opts.name) {
          setSessionName(ev.name, { source: 'resume', silent: true });
        } else if (ev.type === 'user' && ev.text) {
          // New human episode prunes prior episodes' active `reasoning_content` while keeping `_thinking` metadata.
          for (const m of agent.messages) {
            if (m.role === 'assistant' && m.reasoning_content) delete m.reasoning_content;
          }
          appendRoleMerged('user', ev.text);
          restoredTurns++;
        } else if (ev.type === 'steered' && ev.text) {
          appendRoleMerged('user', `Operator steer (supersedes prior instruction):\n${ev.text}`);
        } else if (ev.type === 'cwd-changed' && ev.cwd) {
          appendRoleMerged(
            'user',
            `[Session resumed in working directory: ${ev.cwd}${ev.from ? ` (previous working directory: ${ev.from})` : ''}. Relative paths and file writes now target ${ev.cwd}.]`,
          );
        } else if (ev.type === 'assistant') {
          restoredAssistantTurns++;
          const stripped = stripResidualThinkTags(ev.text || '');
          let fullThink = ev.thinking || stripped.extractedThink || '';
          const streamFile = path.join(streamsOutDir, `turn-${restoredAssistantTurns}.txt`);
          if (!fullThink && fs.existsSync(streamFile)) {
            try {
              fullThink = fs.readFileSync(streamFile, 'utf8').trim();
            } catch {
              /* ignore */
            }
          }
          if (!fullThink && ev.thinkingTail) {
            fullThink = ev.thinkingTail;
          }
          if (fullThink) {
            restoredThoughts++;
            if (!fs.existsSync(streamFile)) {
              try {
                fs.mkdirSync(streamsOutDir, { recursive: true });
                fs.writeFileSync(streamFile, fullThink + '\n');
              } catch {
                /* non-fatal */
              }
            }
          }
          if (stripped.cleanText && stripped.cleanText.trim()) {
            appendRoleMerged('assistant', stripped.cleanText, {
              ...(fullThink ? { _thinking: fullThink } : {}),
              ...(cfg.keepEpisodeCot && fullThink ? { reasoning_content: fullThink } : {}),
            });
          }
          if (ev.usage?.contextIn || ev.usage?.in) {
            agent.notePromptTokenUsage(ev.usage.contextIn || ev.usage.in);
          }
        } else if (ev.type === 'turn-dropped') {
          const last = agent.messages[agent.messages.length - 1];
          if (last && last.role === 'assistant') {
            agent.messages.pop();
          }
        } else if (ev.type === 'segment-dropped' && Number.isInteger(ev.index)) {
          const target = agent.messages[ev.index];
          if (target && !target._pinned) {
            target.content = [
              { type: 'text', text: `[segment #${ev.index + 1} (${target.role}) dropped by operator via /context]` },
            ];
          }
        } else if (ev.type === 'operator-shell' && ev.cmd) {
          const outPart = ev.output ? `Output:\n\`\`\`\n${ev.output}\n\`\`\`` : '(no output)';
          const shText = [
            `The operator ran a shell command:`,
            `\`\`\`sh\n$ ${ev.cmd}\n\`\`\``,
            `Exit code: ${ev.exitCode ?? 0} (${ev.durationMs ?? 0}ms)`,
            outPart,
          ].join('\n');
          appendRoleMerged('user', shText);
          restoredOpsResults++;
        } else if (ev.type === 'operator-tx') {
          const opTxText =
            ev.text ||
            `The operator ran a \`tx\` script in an earlier session:\n\`\`\`js\n${ev.code || ''}\n\`\`\``;
          appendRoleMerged('user', opTxText);
          restoredOpsResults++;
        } else if (ev.type === 'ops-result') {
          const formatted = formatBfResults({
            status: ev.status || 'ok',
            results: Array.isArray(ev.results) ? ev.results : [],
            errors: Array.isArray(ev.errors) ? ev.errors : [],
          });
          const swaAnchor = buildSwaSyntaxAnchor({ codeMode: Boolean(cfg.codeMode), dialect: 'bf_ops' });
          const msgText =
            ev.status === 'denied'
              ? `${formatted}\nStop or ask the operator before retrying.\n${swaAnchor}`
              : `Results of your bf_ops batch — continue or state your conclusion:\n\n${formatted}\n${swaAnchor}`;
          appendRoleMerged('user', msgText);
          restoredOpsResults++;
        }
      }
      agent.stats.turns = restoredAssistantTurns;
    }

    resumedInfo = {
      id: prior.id,
      turns: restoredTurns,
      assistantTurns: restoredAssistantTurns,
      thoughts: restoredThoughts,
      opsResults: restoredOpsResults,
      hydratedSymbols,
      keymapPresent: anyKeymapPresent,
      cwdChanged: cwdChangedOnResume,
      priorCwd: prior.cwd || null,
      cwd: sandbox.writeRoot,
      cwds: cumulativeCwds,
    };
  }

  /** @type {import('../channels/modem/rendezvous.js').EncryptedP2pSession|null} */
  let p2pSession = null;
  let tornDown = false;

  /**
   * Ephemeral teardown: wipes unlocked RAM keys, unregisters SIP (`Expires: 0`), terminates
   * Modal E2EE GPU container & any active Forge training container, and closes P2P SRTP/UDP sockets!
   */
  const teardown = async (reason = 'exit') => {
    if (tornDown) return;
    tornDown = true;
    scenarioRecorder?.flushOpenEpisode?.({ endedReason: reason });
    flight.close(reason);
    saveBaffleTxState(sessionDir, agent.txState, sanitizer);
    if (vault.unlocked) {
      await keymap.save(sanitizer.exportMap()).catch(() => {});
    }
    writeMeta(reason);
    p2pSession?.close();
    p2pSession = null;
    await Promise.allSettled([
      voice.close(),
      web.close(),
      modalManager.kill(),
      sessionObj?.activeForgeJob &&
      sessionObj.activeForgeJob.state !== 'done' &&
      sessionObj.activeForgeJob.state !== 'error'
        ? sessionObj.activeForgeJob.hardKill()
        : Promise.resolve(),
    ]);
    if (agent.txState) {
      for (const k of Object.keys(agent.txState)) delete agent.txState[k];
    }
    agent.pendingAttachments = [];
    clearResolvedYouTubeCache();
    phoneUnlock.dispose();
    sanitizer.wipe();
    vault.wipe();
  };

  sessionObj = {
    id: sessionId,
    get name() {
      return sessionName;
    },
    get tabTitle() {
      return formatTabTitle(sessionName);
    },
    setName: setSessionName,
    onNameChange(fn) {
      nameListeners.add(fn);
      return () => nameListeners.delete(fn);
    },
    dir: sessionDir,
    cfg,
    vault,
    phoneUnlock,
    revealUntil: 0,
    adminUntil: 0,
    sanitizer,
    keymap,
    audit,
    flight,
    sandbox,
    journal,
    scenarioRecorder,
    switchboard,
    smsInbox,
    canaryRegistry,
    deceptionRecorder,
    deception,
    voice,
    web,
    email,
    maneuvers,
    pastes,
    artifacts,
    throughput,
    history,
    modalManager,
    router,
    agent,
    resumed: resumedInfo,
    priorDir: prior?.dir || null,
    get p2pSession() {
      return p2pSession;
    },
    set p2pSession(v) {
      p2pSession = v;
    },
    teardown,
  };
  deception.attachSession(sessionObj);
  flight.mark('idle');
  return sessionObj;
}

export { TX_STATE_FILE };

/**
 * Toggle Code Mode (`cfg.codeMode`) for a live Baffle session: rebuilds `agent.systemPrompt`
 * immediately when idle, or stages the rebuild for the next turn boundary when a turn is in flight.
 */
export function setBaffleCodeMode(session, enabled) {
  const next = Boolean(enabled);
  if (session?.cfg) session.cfg.codeMode = next;
  if (session?.agent?.setCodeMode) {
    return session.agent.setCodeMode(next);
  }
  return { codeMode: next, staged: false, applied: false };
}

export function setBaffleAgenticMode(session, mode, opts = {}) {
  const norm = ['solo', 'boost', 'shard'].includes(String(mode || '').toLowerCase())
    ? String(mode).toLowerCase()
    : 'solo';
  if (session?.cfg) {
    session.cfg.agenticMode = norm;
    if (opts.boostTrunks) session.cfg.boostTrunks = opts.boostTrunks;
    if (opts.boostLeaves) session.cfg.boostLeaves = opts.boostLeaves;
    if (opts.boostSynth !== undefined) session.cfg.boostSynth = Boolean(opts.boostSynth);
  }
  if (session?.agent?.setAgenticMode) {
    return session.agent.setAgenticMode(norm, opts);
  }
  return { agenticMode: norm, staged: false, applied: false };
}