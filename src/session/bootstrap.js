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
import { ModalEphemeralManager } from '../baffle/modal_ephemeral.js';
import { AuditChain } from '../harness/audit.js';
import { DEFAULT_MANDATE } from '../harness/policy.js';
import { Sandbox } from '../harness/sandbox.js';
import { Journal } from '../harness/journal.js';
import { buildBaffleSystemPrompt } from '../harness/prompt.js';
import { BaffleAgent } from '../harness/loop.js';
import { VoiceManager } from '../channels/voice/transport.js';
import { createProviderAdapter, DEFAULT_MODELS } from '../providers/index.js';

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
  const voice = new VoiceManager({ vault, audit, mandate: cfg.mandate });
  const modalManager = new ModalEphemeralManager({
    defaultModel: opts.overrides?.BAFFLE_MODAL_MODEL || process.env.BAFFLE_MODAL_MODEL || 'deepseek-v4.1-flash-1017',
    defaultGpu: opts.overrides?.BAFFLE_MODAL_GPU || process.env.BAFFLE_MODAL_GPU || '4xh100',
    vault,
  });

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

  const systemPrompt = buildBaffleSystemPrompt({
    grounding: buildWorkspaceGrounding(sandbox),
  });

  const agent = new BaffleAgent({
    cfg,
    router,
    sanitizer,
    keymap,
    vault,
    audit,
    voice,
    sandbox,
    journal,
    sessionDir,
    systemPrompt,
    logEvent,
  });

  // Restore prior sentinel transcript (and `keymap.enc` if vault is unlocked!) on `--resume`
  let resumedInfo = null;
  if (prior) {
    const priorTranscript = path.join(prior.dir, 'transcript.jsonl');
    let restoredTurns = 0;
    if (fs.existsSync(priorTranscript)) {
      for (const line of fs.readFileSync(priorTranscript, 'utf8').split('\n').filter(Boolean)) {
        const ev = JSON.parse(line);
        if (ev.type === 'user' && ev.text) {
          agent.messages.push({ role: 'user', content: [{ type: 'text', text: ev.text }] });
          restoredTurns++;
        } else if (ev.type === 'assistant' && ev.text) {
          agent.messages.push({ role: 'assistant', content: [{ type: 'text', text: ev.text }] });
        }
      }
    }
    let hydratedSymbols = 0;
    const priorKeymap = new SessionKeymap({ sessionDir: prior.dir, sessionId: prior.id, vault });
    if (priorKeymap.exists && vault.unlocked) {
      const map = await priorKeymap.load();
      sanitizer.loadMap(map);
      hydratedSymbols = Object.keys(map).length;
    }
    resumedInfo = { id: prior.id, turns: restoredTurns, hydratedSymbols, keymapPresent: priorKeymap.exists };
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
    if (vault.unlocked) {
      await keymap.save(sanitizer.exportMap()).catch(() => {});
    }
    writeMeta(reason);
    p2pSession?.close();
    p2pSession = null;
    await Promise.allSettled([
      voice.close(),
      modalManager.kill(),
      sessionObj?.activeForgeJob &&
      sessionObj.activeForgeJob.state !== 'done' &&
      sessionObj.activeForgeJob.state !== 'error'
        ? sessionObj.activeForgeJob.hardKill()
        : Promise.resolve(),
    ]);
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
    voice,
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
  return sessionObj;
}