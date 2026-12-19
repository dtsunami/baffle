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
import { SentinelSanitizer } from '../baffle/sanitizer.js';
import { SessionKeymap } from '../baffle/keymap.js';
import { BaffleRouter } from '../baffle/router.js';
import { ModalEphemeralManager, defaultGpuForModel } from '../baffle/modal_ephemeral.js';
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
import { PromptHistory } from './history.js';

export function resolveBaffleHome() {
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
  const home = resolveBaffleHome();
  const davaiHome = path.join(os.homedir(), '.davai');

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

  const roDirs = (merged.BAFFLE_RO_DIRS || merged.DAVAI_RO_DIRS || '')
    .split(path.delimiter)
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
    reasoningEffort: merged.BAFFLE_REASONING_EFFORT ? String(merged.BAFFLE_REASONING_EFFORT).trim() : '',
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

export function findBaffleSession(home, prefixOrTrue) {
  const all = listBaffleSessions(home);
  if (!all.length) return null;
  if (prefixOrTrue === true || !prefixOrTrue) return all[0];
  return all.find((s) => s.id.startsWith(String(prefixOrTrue))) || null;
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
  const sessionId = crypto.randomBytes(4).toString('hex');
  const stamp = new Date().toISOString().replace(/[:.]/g, '-');
  const sessionDir = path.join(cfg.home, 'sessions', `${stamp}-${sessionId}`);
  fs.mkdirSync(sessionDir, { recursive: true });

  const vault = new Vault({
    file: path.join(cfg.home, 'vault.enc'),
    fastForTests: Boolean(opts.fastForTests),
  });
  if (opts.vaultPassphrase) {
    await vault.unlock(opts.vaultPassphrase);
  }

  const sanitizer = new SentinelSanitizer({ level: cfg.obfuscate, vault });
  const keymap = new SessionKeymap({ sessionDir, sessionId, vault });
  const audit = new AuditChain({ sessionDir, sanitizer });
  const sandbox = new Sandbox({ cwd: prior?.cwd || cfg.cwd, roDirs: cfg.roDirs });
  const journal = new Journal({ dir: sessionDir });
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
  const overrideMaxLen = Number(opts.overrides?.BAFFLE_MAX_MODEL_LEN || 0);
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
      }),
  });

  const transcriptFile = path.join(sessionDir, 'transcript.jsonl');
  const metaFile = path.join(sessionDir, 'meta.json');

  const writeMeta = (endedReason = null) => {
    const doc = {
      id: sessionId,
      startedAt: stamp,
      ...(endedReason ? { endedAt: new Date().toISOString(), endedReason } : {}),
      cwd: sandbox.writeRoot,
      provider: cfg.provider,
      model: cfg.model,
      obfuscate: sanitizer.level,
      symbolCount: sanitizer.symbolCount,
      ...(prior ? { resumedFrom: prior.id } : {}),
    };
    fs.writeFileSync(metaFile, JSON.stringify(doc, null, 2) + '\n');
  };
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

  const restoredTx = prior ? restoreBaffleTxSession(prior.dir) : { state: {}, history: [] };
  if (prior && Object.keys(restoredTx.state).length > 0) {
    saveBaffleTxState(sessionDir, restoredTx.state, sanitizer);
  }

  const systemPrompt = buildBaffleSystemPrompt({
    grounding: buildWorkspaceGrounding(sandbox),
    codeMode: Boolean(cfg.codeMode),
    agenticMode: cfg.agenticMode || 'solo',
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
    sessionDir,
    systemPrompt,
    logEvent,
    txState: restoredTx.state,
    txHistory: restoredTx.history,
  });

  // Restore prior sentinel transcript (including `ops-result` + `operator-tx` + `steered` blocks so strict
  // user/assistant role alternation, shared REPL `txState`, AND previously read file slices survive `--resume`!)
  let resumedInfo = null;
  if (prior) {
    const priorTranscript = path.join(prior.dir, 'transcript.jsonl');
    let restoredTurns = 0;
    let restoredOpsResults = 0;
    const appendRoleMerged = (role, text) => {
      if (!text) return;
      const prev = agent.messages[agent.messages.length - 1];
      if (prev && prev.role === role) {
        prev.content[0].text = `${prev.content[0].text}\n\n${text}`;
      } else {
        agent.messages.push({ role, content: [{ type: 'text', text }] });
      }
    };
    if (fs.existsSync(priorTranscript)) {
      for (const line of fs.readFileSync(priorTranscript, 'utf8').split(/\r?\n/).filter(Boolean)) {
        let ev;
        try {
          ev = JSON.parse(line);
        } catch {
          continue;
        }
        if (ev.type === 'user' && ev.text) {
          appendRoleMerged('user', ev.text);
          restoredTurns++;
        } else if (ev.type === 'steered' && ev.text) {
          appendRoleMerged('user', `Operator steer (supersedes prior instruction):\n${ev.text}`);
        } else if (ev.type === 'assistant' && ev.text) {
          appendRoleMerged('assistant', stripResidualThinkTags(ev.text).cleanText);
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
      // Compact oversized historical `bf_results` payloads on resume so long prior runs never overflow context!
      compactMessagesInPlace(agent.messages, cfg.maxContextChars || 550_000);
    }
    let hydratedSymbols = 0;
    const priorKeymap = new SessionKeymap({ sessionDir: prior.dir, sessionId: prior.id, vault });
    if (priorKeymap.exists && vault.unlocked) {
      const map = await priorKeymap.load();
      sanitizer.loadMap(map);
      hydratedSymbols = Object.keys(map).length;
    }
    resumedInfo = {
      id: prior.id,
      turns: restoredTurns,
      opsResults: restoredOpsResults,
      hydratedSymbols,
      keymapPresent: priorKeymap.exists,
    };
  }

  /** @type {import('../channels/modem/rendezvous.js').EncryptedP2pSession|null} */
  let p2pSession = null;
  let tornDown = false;
  let sessionObj = null;

  /**
   * Ephemeral teardown: wipes unlocked RAM keys, unregisters SIP (`Expires: 0`), terminates
   * Modal E2EE GPU container & any active Forge training container, and closes P2P SRTP/UDP sockets!
   */
  const teardown = async (reason = 'exit') => {
    if (tornDown) return;
    tornDown = true;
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
    sanitizer.wipe();
    vault.wipe();
  };

  sessionObj = {
    id: sessionId,
    dir: sessionDir,
    cfg,
    vault,
    sanitizer,
    keymap,
    audit,
    sandbox,
    journal,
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