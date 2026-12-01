/**
 * `baffle` Interactive Slash Command Dispatcher (`src/ui/commands.js`).
 *
 * Implements every `baffle.md` §6 REPL command across Windows, macOS, and Linux/Pi:
 *   - `/vault <unlock <pass> | set <slug> <val> | list | wipe>`
 *   - `/obfuscate <off | pii | full-ast | term <value>>`
 *   - `/shard <on | off>` · `/chaff <0..4>`
 *   - `/modal <spawn [model] | status | kill>`
 *   - `/sip <setup ... | listen | call <num> | say <txt> | dtmf <d> | takeover | status | hangup>`
 *   - `/rendezvous <init [psk] | join [psk] | status | close>` (Speakerphone Cell-Call -> P2P SRTP!)
 *   - `/sync <fountain [psk] | dsss-tx [psk] | dsss-rx [psk] | css-tx | pocket>` (iPhone Pocket Sync!)
 *   - `/modem <devices | send <profile> <text> | voice-drop <wavPath>>`
 *   - `/audit` · `/status` · `/clear` · `/help` · `/exit`
 */
import { OBFUSCATE_LEVELS } from '../baffle/sanitizer.js';
import { autoProvisionVoipms, rankVoipmsPops } from '../channels/voice/voipms_onboarding.js';
import { listAudioDevices, playPcm16 } from '../audio/devices.js';
import { recordPcm16 } from '../audio/capture.js';
import { packModemFrame, unpackModemFrame } from '../channels/modem/frame.js';
import { modulateFrame } from '../channels/modem/dsp_wasm.js';
import { modulateDsss, demodulateDsss, modulateCss, inspectPcmSignal, derivePrngState } from '../channels/modem/dsss_chirp.js';
import { encodeQrMatrix, renderQrUnicodeHalfBlocks } from '../channels/modem/fountain_qr.js';
import {
  exportSyncBundle,
  importSyncBundle,
  createFountainQrStream,
  packCouplerTicket,
  unpackCouplerTicket,
} from '../channels/modem/acoustic_sync.js';
import {
  packMultiHarnessSyncArchive,
  unpackMultiHarnessSyncArchive,
} from '../forge/multi_harvest.js';
import {
  generateX25519Keypair,
} from '../vault/secretbox.js';
import {
  discoverStunEndpoint,
  packRendezvousTicket,
  unpackRendezvousTicket,
  modulateVoicedFormantFsk,
  demodulateVoicedFormantFsk,
  completeRendezvousCrypto,
} from '../channels/modem/rendezvous.js';
import { startPocketServer } from '../server/pocket_server.js';
import dgram from 'node:dgram';
import crypto from 'node:crypto';
import path from 'node:path';

export const BAFFLE_HELP = `Baffle Slash Commands
  /vault unlock <pass>             unlock (or initialize) Argon2id/XChaCha20 vault.enc in RAM
  /vault set <slug> <secret>       save secret as @vault:<slug> (scrubbed everywhere!)
  /vault list                      list stored @vault:<slug> handles
  /obfuscate <off|pii|full-ast>    set sentinel redaction level (or /obfuscate term <word>)
  /shard <on|off>                  rotate turns across uncorrelated ZDR providers
  /sovereign <on|off>              block ALL 3rd-party cloud APIs (allow ONLY local / E2EE Modal!)
  /chaff <0..4>                    fire k synthetic decoy queries per real turn
  /model <id | pair <arch> <exec> | teardown> switch model, set handoff pair, or destroy Modal app instances
  /forge <profiles|dataset|train|eval> multi-harness (.baffle/.davai/.davag/.blenderbot) SFT/DPO & LoRA
  /modal spawn [gpu] [mdl] [lora]  spawn E2EE Modal GPU (e.g. /modal spawn 1xb200 inkling-2-mini)
  /modal <hf-token <tok>|status|kill|teardown> save @vault:hf/token, inspect cluster, or destroy Modal apps
  /sip setup api <email> <apiPass> 1-step automated voip.ms sub-account + fastest POP setup!
  /sip setup direct <user> <pass>  configure existing SIP sub-account + fastest POP probe
  /sip <listen|call <num>|takeover|hangup|status> control ephemeral cross-platform SIP line
  /rendezvous <init|join> [psk]    speakerphone cell-call voiced-FSK -> direct P2P E2EE link!
  /sync pickup [psk]               beam 256-bit key to iPhone + stage all .davai/.davag/.blenderbot/.baffle sessions!
  /sync dropoff [psk]              receive encrypted fleet sessions + acoustic key from iPhone on Rig B!
  /sync fountain [psk]             animated TUI Luby-Transform Fountain-QR to iPhone camera!
  /sync <dsss-tx|dsss-rx> [psk]    stealth PSK spread-spectrum acoustic sync with iPhone Pocket
  /sync pocket                     show QR to install offline Baffle Pocket PWA onto iPhone!
  /modem <devices|send <prof> <msg>> send encrypted AFSK/BPSK/QPSK/DSSS/CSS audio burst
  /audit                           verify SHA-256 tamper-evident receipt hash chain
  /doctor                          same environment check as the baffle doctor CLI + live state
  /status                          show session sentinels, router, vault, SIP, Modal & P2P state
  /clear                           clear conversation messages
  /exit                            wipe RAM keys, unregister SIP, kill cloud GPU & exit`;

export async function handleSlashCommand(rawLine, deps) {
  const { session, push, openFountainPane, exit } = deps;
  // Test seams. Production callers pass none of these and get the real hardware/LAN
  // implementations, so behaviour is unchanged; tests drive the real handlers without
  // needing a mic, a speaker, or the operator's actual `~/.davai` session tree.
  const playAudio = deps.playAudio || playPcm16;
  const recordAudio = deps.recordAudio || recordPcm16;
  const openServer = deps.startPocketServer || startPocketServer;
  const trimmed = rawLine.trim();
  if (!trimmed.startsWith('/')) return false;

  const [cmd, ...rest] = trimmed.split(/\s+/);
  const argStr = trimmed.slice(cmd.length).trim();

  try {
    switch (cmd.toLowerCase()) {
      case '/help': {
        push({ role: 'system', text: BAFFLE_HELP });
        return true;
      }

      case '/exit':
      case '/quit': {
        await session.teardown('operator-exit');
        exit();
        return true;
      }

      case '/clear': {
        session.agent.messages = [];
        push({ role: 'system', text: 'Cleared in-memory conversation context.' });
        return true;
      }

      case '/doctor': {
        const { runDoctor, formatDoctorReport } = await import('../doctor.js');
        const report = await runDoctor({ cwd: session.sandbox.writeRoot, home: session.cfg.home });
        const live = [
          '',
          'live session',
          `  ${session.id} · provider=${session.router.name}/${session.router.model}`,
          `  vault=${session.vault.unlocked ? 'UNLOCKED' : 'locked'} · obfuscate=${session.sanitizer.level} · ${session.sanitizer.symbolCount} @sym sentinels`,
          `  sip=${session.voice.status().mode} · modal=${session.modalManager.status().state} · p2p=${session.p2pSession ? 'CONNECTED' : 'idle'}`,
        ].join('\n');
        push({ role: 'system', text: formatDoctorReport(report) + live });
        return true;
      }

      case '/status': {
        const vStatus = session.voice.status();
        const mStatus = session.modalManager.status();
        const auditRes = session.audit.verify();
        const p2p = session.p2pSession
          ? `CONNECTED (${session.p2pSession.peerIp}:${session.p2pSession.peerPort} · SAS: ${session.p2pSession.sas})`
          : 'idle';
        push({
          role: 'system',
          text: [
            `Session ${session.id} (${process.platform}/${process.arch})`,
            `  Vault       : ${session.vault.unlocked ? `UNLOCKED (${session.vault.list().length} secrets)` : 'LOCKED'}`,
            `  Obfuscator  : level=${session.sanitizer.level} · ${session.sanitizer.symbolCount} active @sym:* sentinels`,
            `  Router      : ${session.router.name} (${session.router.model}) · shard=${session.router.sharding} · chaff=${session.router.chaffCount}`,
            `  Modal E2EE  : ${mStatus.state}${mStatus.workerPubKeyFp ? ` (X25519 fp ${mStatus.workerPubKeyFp})` : ''}`,
            `  SIP Line    : ${vStatus.mode}${vStatus.registered ? ` REGISTERED @ ${vStatus.server}` : ''}${vStatus.call ? ` · CALL ${vStatus.call.state}` : ''}`,
            `  P2P CellUp  : ${p2p}`,
            `  Audit Chain : ${auditRes.ok ? `VERIFIED (${auditRes.count} links, head ${auditRes.headHash.slice(0, 12)}…)` : `BROKEN: ${auditRes.reason}`}`,
          ].join('\n'),
        });
        return true;
      }

      case '/audit': {
        const res = session.audit.verify();
        push({
          role: 'system',
          text: res.ok
            ? `✓ SHA-256 Receipt Chain intact: ${res.count} entries · head ${res.headHash}`
            : `✗ Receipt Chain TAMPERED at #${res.brokenAt}: ${res.reason}`,
        });
        return true;
      }

      case '/vault': {
        const sub = (rest[0] || '').toLowerCase();
        if (sub === 'unlock') {
          const pass = argStr.replace(/^unlock\s+/i, '');
          if (!pass) {
            push({ role: 'error', text: 'Usage: /vault unlock <passphrase>' });
            return true;
          }
          const info = await session.vault.unlock(pass);
          if (session.priorDir) {
            const { SessionKeymap } = await import('../baffle/keymap.js');
            const pk = new SessionKeymap({ sessionDir: session.priorDir, sessionId: session.resumed?.id, vault: session.vault });
            if (pk.exists) session.sanitizer.loadMap(await pk.load());
          }
          push({
            role: 'system',
            text: info.created
              ? `✓ Created & unlocked new ${info.kdf} vault (${session.vault.file})`
              : `✓ Unlocked ${info.kdf} vault (${info.count} @vault:* secrets in RAM; wiped on exit)`,
          });
          return true;
        }
        if (sub === 'set') {
          const slug = rest[1];
          const val = argStr.replace(/^set\s+\S+\s+/i, '');
          if (!slug || !val) {
            push({ role: 'error', text: 'Usage: /vault set <slug> <secret>' });
            return true;
          }
          await session.vault.set(slug, val);
          push({ role: 'system', text: `✓ Stored @vault:${slug} (literal occurrences auto-scrubbed)` });
          return true;
        }
        if (sub === 'list') {
          if (!session.vault.unlocked) {
            push({ role: 'error', text: 'Vault is locked — run `/vault unlock <pass>` first.' });
            return true;
          }
          const slugs = session.vault.list();
          push({
            role: 'system',
            text: slugs.length ? slugs.map((s) => `  @vault:${s}`).join('\n') : 'Vault is empty.',
          });
          return true;
        }
        if (sub === 'wipe' || sub === 'lock') {
          session.vault.wipe();
          push({ role: 'system', text: '✓ Wiped unlocked master key and secrets from RAM.' });
          return true;
        }
        push({ role: 'info', text: 'Usage: /vault <unlock <pass> | set <slug> <val> | list | lock>' });
        return true;
      }

      case '/obfuscate': {
        const sub = (rest[0] || '').toLowerCase();
        if (sub === 'term') {
          const term = argStr.replace(/^term\s+/i, '').trim();
          const sym = session.sanitizer.registerTerm(term, 'ENTITY');
          push({ role: 'system', text: `✓ Registered custom sensitive term -> ${sym}` });
          return true;
        }
        if (OBFUSCATE_LEVELS.includes(sub)) {
          session.sanitizer.setLevel(sub);
          push({
            role: 'system',
            text: `✓ Sentinel obfuscation level set to "${sub}" (${session.sanitizer.symbolCount} active @sym:* tokens)`,
          });
          return true;
        }
        push({ role: 'info', text: `Current: ${session.sanitizer.level} · Options: ${OBFUSCATE_LEVELS.join(' | ')} | term <word>` });
        return true;
      }

      case '/shard': {
        const on = (rest[0] || '').toLowerCase() === 'on';
        session.router.setSharding(on);
        push({
          role: 'system',
          text: `✓ Multi-provider ZDR turn sharding: ${on ? `ON (${session.router.targets.length} providers)` : 'OFF'}`,
        });
        return true;
      }

      case '/chaff': {
        const k = Number(rest[0] ?? 0);
        session.router.setChaff(k);
        push({ role: 'system', text: `✓ Synthetic chaff decoys per real turn: k=${k}` });
        return true;
      }

      case '/sovereign': {
        const on = (rest[0] || '').toLowerCase() === 'on';
        session.router.setSovereignOnly(on);
        push({
          role: 'system',
          text: on
            ? '✓ Sovereign-only egress lock ON — third-party cloud APIs blocked; only local (`ollama`/`llamacpp`) or E2EE Modal (`modal-e2ee`) permitted.'
            : '✓ Sovereign-only egress lock OFF.',
        });
        return true;
      }

      case '/model': {
        const { createProviderAdapter } = await import('../providers/index.js');
        const sub = (rest[0] || '').toLowerCase();
        if (!sub) {
          push({
            role: 'info',
            text: `Active route: ${session.router.name} · ${session.router.model}\nUsage: /model <provider:model | inkling-2-mini | pair <architect> <executor> | unpair | teardown [--all]>`,
          });
          return true;
        }
        if (sub === 'teardown') {
          const { resolveModalCli } = await import('../baffle/modal_ephemeral.js');
          const { teardownModalApps } = await import('../baffle/modal_reaper.js');
          const includeAll = rest.includes('--all') || rest.includes('-a');
          const dryRun = rest.includes('--dry-run') || rest.includes('-n');
          const explicitIds = rest.slice(1).filter((x) => !x.startsWith('-'));
          if (!dryRun) {
            await session.modalManager.kill();
            if (
              session.activeForgeJob &&
              session.activeForgeJob.state !== 'done' &&
              session.activeForgeJob.state !== 'error'
            ) {
              await session.activeForgeJob.hardKill();
            }
          }
          const cli = resolveModalCli();
          const res = teardownModalApps({
            cmd: cli.cmd,
            prefixArgs: cli.prefixArgs,
            appIds: explicitIds,
            includeAll,
            dryRun,
          });
          if (!res.ok) {
            push({ role: 'error', text: `Modal teardown error: ${res.error}` });
            return true;
          }
          if (dryRun) {
            push({
              role: 'system',
              text: res.matched.length
                ? `Dry run — would destroy ${res.matched.length} Modal app(s): ${res.matched.map((r) => `${r.app_id} (${r.description || r.state})`).join(', ')}`
                : 'Dry run — 0 active Modal app instances matched.',
            });
            return true;
          }
          push({
            role: 'system',
            text: res.stopped.length
              ? `✓ Destroyed ${res.stopped.length} Modal app instance(s): ${res.stopped.map((r) => `${r.app_id}${r.description ? ` (${r.description})` : ''}`).join(', ')}`
              : '✓ Local session Modal state cleared; 0 active remote Modal app instances found.',
          });
          return true;
        }
        if (sub === 'unpair') {
          session.router.setExecutor(null);
          push({ role: 'system', text: '✓ Cleared Architect -> Executor handoff pair.' });
          return true;
        }
        if (sub === 'effort' && rest[1]) {
          const eff = rest[1].toLowerCase();
          if (!['minimal', 'low', 'medium', 'high'].includes(eff)) {
            push({ role: 'error', text: 'Usage: /model effort <minimal | low | medium | high>' });
            return true;
          }
          session.modalManager.reasoningEffort = eff;
          push({ role: 'system', text: `✓ Set Modal reasoning_effort = "${eff}"` });
          return true;
        }
        const makePairSlotAdapter = (specStr) => {
          const low = specStr.toLowerCase();
          if (low === 'modal' || low.startsWith('modal:')) {
            if (!session.modalManager?.isReady()) {
              throw new Error('Modal E2EE worker is not running — spawn it first (`/modal spawn 1xb200 inkling-2-mini`)');
            }
            const ad = session.modalManager.asProviderAdapter();
            ad.isModalRef = true;
            return ad;
          }
          if (specStr.includes(':')) {
            const [prov, ...mParts] = specStr.split(':');
            const pLower = prov.toLowerCase();
            if (['anthropic', 'openrouter', 'gemini', 'openai', 'grok', 'ollama', 'llamacpp'].includes(pLower)) {
              return createProviderAdapter({ provider: pLower, model: mParts.join(':'), apiKey: session.cfg.keys[pLower] });
            }
          }
          if (low.includes('gguf')) {
            return createProviderAdapter({ provider: 'llamacpp', model: specStr });
          }
          if ((low.startsWith('inkling') || low.startsWith('deepseek')) && session.modalManager?.isReady()) {
            const ad = session.modalManager.asProviderAdapter();
            ad.isModalRef = true;
            return ad;
          }
          if (low.startsWith('inkling') || low.startsWith('qwen')) {
            return createProviderAdapter({ provider: 'ollama', model: specStr });
          }
          return createProviderAdapter({
            provider: session.cfg.provider,
            model: specStr,
            apiKey: session.cfg.keys[session.cfg.provider],
          });
        };
        if (sub === 'pair' && rest[1] && rest[2]) {
          const archAdapter = makePairSlotAdapter(rest[1]);
          const execAdapter = makePairSlotAdapter(rest[2]);
          session.router.setPrimary(archAdapter);
          session.router.setExecutor(execAdapter);
          push({
            role: 'system',
            text: `✓ Configured Architect -> Executor handoff: Turn 0 [${archAdapter.name}/${archAdapter.model}] -> Follow-Up Ops [${execAdapter.name}/${execAdapter.model}]`,
          });
          return true;
        }
        const parseSpec = (specStr) => {
          if (specStr.includes(':')) {
            const [prov, ...mParts] = specStr.split(':');
            const pLower = prov.toLowerCase();
            if (['anthropic', 'openrouter', 'gemini', 'openai', 'grok', 'ollama', 'llamacpp'].includes(pLower)) {
              return { provider: pLower, model: mParts.join(':') };
            }
          }
          if (specStr.toLowerCase().includes('gguf')) return { provider: 'llamacpp', model: specStr };
          if (specStr.toLowerCase().startsWith('inkling') || specStr.toLowerCase().startsWith('qwen')) {
            return { provider: 'ollama', model: specStr };
          }
          return { provider: session.cfg.provider, model: specStr };
        };
        const spec = parseSpec(rest[0]);
        session.router.setPrimary(
          createProviderAdapter({ ...spec, apiKey: session.cfg.keys[spec.provider] }),
        );
        session.router.setExecutor(null);
        push({ role: 'system', text: `✓ Switched primary model -> ${spec.provider}/${spec.model}` });
        return true;
      }

      case '/forge': {
        const sub = (rest[0] || 'profiles').toLowerCase();
        const {
          SOVEREIGN_MODEL_PROFILES,
          buildForgeDataset,
          runForgeEval,
          ForgeTrainController,
          listForgeJobs,
          summarizeForgeTelemetry,
          pushForgeControl,
        } = await import('../forge/index.js');
        const pathMod = await import('node:path');
        if (sub === 'profiles') {
          const lines = Object.entries(SOVEREIGN_MODEL_PROFILES).map(
            ([k, p]) =>
              `  ${k.padEnd(20)} ${p.id} (${p.architecture})\n` +
              `    ├─ Params/Disk : ${p.totalParams || '-'} · active ${p.activeParams || '-'} · ${p.diskFootprint || 'cloud/local'}\n` +
              `    └─ Recommended : ${p.recommendedGpu}${p.watchouts ? `\n    ⚠ Watchout     : ${p.watchouts}` : ''}`,
          );
          push({ role: 'system', text: `Baffle Forge Sovereign Model Profiles:\n${lines.join('\n')}` });
          return true;
        }
        if (sub === 'dataset') {
          const outDir = rest[1] && !rest[1].startsWith('--') ? rest[1] : pathMod.join(session.cfg.home, 'forge_data');
          const sessionsDir = pathMod.join(session.cfg.home, 'sessions');
          const importedRootDir = pathMod.join(session.cfg.home, 'imported_sessions');
          const baffleOnly = rest.includes('--baffle-only');
          const ds = buildForgeDataset({
            sessionsDir,
            importedRootDir,
            includeSiblingHarnesses: !baffleOnly,
            outDir,
            returnRows: false,
          });
          const breakdown = Object.entries(ds.byHarness || {})
            .map(([h, n]) => `${h}=${n}`)
            .join(', ');
          push({
            role: 'system',
            text:
              `✓ Synthesized sentinel-safe multi-harness Forge dataset in ${outDir}\n` +
              `  Scanned sessions : ${ds.scannedSessions} (skipped ${ds.skippedRawSecretTurns} raw-secret turns)\n` +
              `  Harness SFT breakdown : ${breakdown || 'seeds only'}\n` +
              `  SFT trajectories : ${ds.sftCount} (${(ds.sftBytes / (1024 * 1024)).toFixed(2)} MB) -> sft_trajectories.jsonl\n` +
              `  5-way DPO pairs  : ${ds.dpoCount} (${(ds.dpoBytes / (1024 * 1024)).toFixed(2)} MB) -> dpo_pairs.jsonl`,
          });
          return true;
        }
        if (sub === 'eval') {
          const arm = (rest[1] || 'A1').toUpperCase() === 'A0' ? 'A0' : 'A1';
          push({ role: 'system', text: `Running Baffle Forge Ablation Eval [${arm}] against ${session.router.name}/${session.router.model}…` });
          const rep = await runForgeEval({ adapter: session.router, arm, padContext: rest.includes('--pad-context') });
          push({
            role: 'system',
            text: [
              `Forge Eval [${rep.arm}] — ${rep.provider}/${rep.model}`,
              `  Protocol Pass@1 : ${rep.protocolPassAt1}%`,
              `  Action Eagerness: ${rep.actionEagerness}%`,
              `  Replace Exact   : ${rep.uniqueReplaceHitRate}%`,
              `  Sentinel Hygiene: ${rep.sentinelPreservationRate}%`,
              `  Mean GRPO Reward: ${rep.meanReward} · Avg Thinking: ${rep.avgThinkingChars} chars`,
            ].join('\n'),
          });
          return true;
        }
        if (sub === 'jobs' || sub === 'list') {
          const jobs = listForgeJobs(session.cfg.home);
          if (!jobs.length) {
            push({ role: 'info', text: 'No local Forge training jobs recorded yet.' });
            return true;
          }
          push({
            role: 'system',
            text:
              'Recent Baffle Forge Training Jobs (`~/.baffle/forge_jobs/`):\n' +
              jobs
                .slice(0, 12)
                .map(
                  (j) =>
                    `  ${(j.jobId || '?').padEnd(32)} adapter=${j.adapterName || '-'} · sft=${j.sftSteps ?? '-'} steps (loss=${j.sftLoss?.toFixed?.(4) ?? '-'}) · $${j.costUsd ?? '-'}`,
                )
                .join('\n'),
          });
          return true;
        }
        if (sub === 'diag') {
          const jobs = listForgeJobs(session.cfg.home);
          const target = rest[1] ? jobs.find((j) => (j.jobId || '').includes(rest[1])) : jobs[0];
          if (!target) {
            push({ role: 'error', text: 'No matching Forge job telemetry found.' });
            return true;
          }
          const d = summarizeForgeTelemetry(target.dir);
          push({
            role: 'system',
            text: [
              `Forge Telemetry Diagnostics — ${target.jobId}`,
              d.sft
                ? `  SFT (${d.sft.steps} steps): loss ${d.sft.firstLoss} -> ${d.sft.lastLoss} (EMA ${d.sft.lastEma}, min ${d.sft.minLoss}) · steady ${d.sft.steadyStepMs}ms/it · peak ${d.sft.peakVramGiB} GiB`
                : '  SFT: no ticks',
              d.dpo
                ? `  DPO (${d.dpo.steps} steps): loss ${d.dpo.firstLoss} -> ${d.dpo.lastLoss} · margin=${d.dpo.lastRewardMargin ?? '-'} · acc=${d.dpo.lastRewardAcc ?? '-'}`
                : '  DPO: none',
            ].join('\n'),
          });
          return true;
        }
        if (sub === 'ctl' && rest[1] && rest[2]) {
          const jid = rest[1];
          const act = rest[2].toLowerCase();
          const payload =
            act === 'pause'
              ? { paused: true }
              : act === 'resume'
                ? { paused: false }
                : act === 'stop'
                  ? { stop_early: true, paused: false }
                  : act === 'ckpt'
                    ? { save_checkpoint: true }
                    : act === 'lr'
                      ? { lr_scale: Number(rest[3] || 1.0) }
                      : null;
          if (!payload) {
            push({ role: 'error', text: 'Usage: /forge ctl <jobId> <pause|resume|stop|ckpt|lr <mult>>' });
            return true;
          }
          const ack = await pushForgeControl(jid, payload);
          push({ role: 'system', text: `✓ Pushed live control to ${jid}: ${JSON.stringify(ack)}` });
          return true;
        }
        if (sub === 'train' || sub === 'resume') {
          let model = 'inkling-2-mini';
          let adapterName = 'inkling2_26b_bf_ops_v1';
          let gpu = 'rtx-pro-6000';
          let loraRank = 16;
          let maxSeqLength = 8192;
          let smokeSteps = 0;
          let addSteps = 0;
          let dpoOnly = false;
          let merge16bit = false;
          let exportGguf = '';
          let noDpo = false;
          let resumeAdapter = sub === 'resume';

          const fArgs = rest.slice(1);
          for (let i = 0; i < fArgs.length; i++) {
            const a = fArgs[i];
            if (a === '--model' || a === '-m') model = fArgs[++i] || model;
            else if (a === '--adapter') adapterName = fArgs[++i] || adapterName;
            else if (a === '--gpu') gpu = fArgs[++i] || gpu;
            else if (a === '--rank') loraRank = Number(fArgs[++i] || loraRank);
            else if (a === '--ctx' || a === '--max-seq-length') maxSeqLength = Number(fArgs[++i] || maxSeqLength);
            else if (a === '--add-steps') {
              addSteps = Number(fArgs[++i] || 100);
              resumeAdapter = true;
            } else if (a === '--smoke-steps' || a === '--steps') smokeSteps = Number(fArgs[++i] || 5);
            else if (a === '--smoke') smokeSteps = 5;
            else if (a === '--dpo-only') dpoOnly = true;
            else if (a === '--resume') resumeAdapter = true;
            else if (a === '--merge' || a === '--merge-16bit') merge16bit = true;
            else if (a === '--export-gguf') exportGguf = fArgs[++i] || 'q4_k_m';
            else if (a === '--no-dpo') noDpo = true;
            else if (!a.startsWith('-')) {
              if (i === 0) model = a;
              else if (i === 1) adapterName = a;
            }
          }
          if (resumeAdapter && smokeSteps > 0 && addSteps === 0) {
            addSteps = smokeSteps;
            smokeSteps = 0;
          }

          const ctl = new ForgeTrainController({
            home: session.cfg.home,
            model,
            adapterName,
            gpu,
            loraRank,
            maxSeqLength,
            smokeSteps,
            addSteps,
            dpoOnly,
            resumeAdapter,
            merge16bit,
            exportGguf,
            noDpo,
          });
          session.activeForgeJob = ctl;

          if (deps.openForgePane) {
            deps.openForgePane(ctl);
            ctl.start().catch((err) => {
              push({ role: 'error', text: `Forge train error: ${err.message}` });
            });
            return true;
          }

          const done = await ctl.start();
          push({ role: 'system', text: `✓ Forge training complete: ${JSON.stringify(done, null, 2)}` });
          return true;
        }
        if (sub === 'studio') {
          if (session.activeForgeJob && deps.openForgePane) {
            deps.openForgePane(session.activeForgeJob);
            return true;
          }
          push({ role: 'info', text: 'No active Forge job in this session — launch one with `/forge train --smoke` or `/forge train --merge`!' });
          return true;
        }
        push({
          role: 'info',
          text: 'Usage: /forge <profiles | dataset | train [--smoke|--steps N|--resume|--merge] | studio | jobs | diag [id] | ctl <id> <pause|resume|stop|ckpt|lr> | eval [A0|A1]>',
        });
        return true;
      }

      case '/modal': {
        const sub = (rest[0] || 'status').toLowerCase();
        if (sub === 'hf-token' && rest[1]) {
          if (!session.vault.unlocked) {
            push({ role: 'error', text: 'Unlock vault first (`/vault unlock <pass>`) to store @vault:hf/token encrypted.' });
            return true;
          }
          await session.vault.set('hf/token', rest[1]);
          push({ role: 'system', text: '✓ Stored HuggingFace token in @vault:hf/token (injected in-RAM on cold cache, then wiped).' });
          return true;
        }
        if (sub === 'logs') {
          deps.toggleModalLogs?.();
          return true;
        }
        if (sub === 'spawn' || sub === 'up') {
          const { MODAL_GPU_CONFIGS, defaultGpuForModel, resolveHfModelId } = await import(
            '../baffle/modal_ephemeral.js'
          );
          let gpu;
          let model;
          let lora;
          if (rest[1] && MODAL_GPU_CONFIGS[rest[1].toLowerCase()]) {
            gpu = rest[1].toLowerCase();
            model = rest[2] || undefined;
            lora = rest[3] || undefined;
          } else if (rest[2] && MODAL_GPU_CONFIGS[rest[2].toLowerCase()]) {
            model = rest[1] || undefined;
            gpu = rest[2].toLowerCase();
            lora = rest[3] || undefined;
          } else {
            model = rest[1] || undefined;
            lora = rest[2] || undefined;
          }
          const targetModel = model ? resolveHfModelId(model) : session.modalManager.model;
          const targetGpu = gpu || (model ? defaultGpuForModel(targetModel) : session.modalManager.gpuConfig.gpu);
          const effLora =
            lora ||
            session.modalManager.activeLora ||
            (targetModel.toLowerCase() === 'thinkingmachines/inkling-2-mini' ? 'inkling2_26b_bf_ops_v2' : undefined);
          push({
            role: 'system',
            text: `Spawning ephemeral E2EE Modal cluster [${targetGpu.toUpperCase()}] for ${targetModel}${effLora && effLora !== 'none' && effLora !== 'base' ? ` (checkpoint: ${effLora})` : ''}…`,
          });
          const logSink = deps.pushModalLog || ((l) => push({ role: 'dim', text: `  [modal] ${l}` }));
          const st = await session.modalManager.spawn({
            gpu,
            model,
            lora,
            onLog: logSink,
          });
          const ckptBadge = st.lora ? ` · ${st.servingMerged ? 'merged' : 'lora'}=${st.lora}` : '';
          const ctxBadge = st.maxModelLen ? ` · ctx=${Math.round(st.maxModelLen / 1024)}k` : '';
          push({
            role: 'system',
            text:
              `✓ Modal E2EE READY in ${(st.timings.spinupTotalMs / 1000).toFixed(2)}s ` +
              `(alloc ${st.timings.containerAllocMs}ms · hfCache ${st.timings.hfCacheMs}ms [offline=${st.timings.cachedOffline}] · vllmInit ${st.timings.vllmInitMs}ms)\n` +
              `  ${st.gpuLabel} (TP=${st.tensorParallel}) · ${st.model}${ckptBadge}${ctxBadge} · RAM X25519 fp=${st.workerPubKeyFp}`,
          });
          return true;
        }
        if (sub === 'bench') {
          const gpu = rest[1] || '4xh100';
          const model = rest[2] || undefined;
          push({ role: 'system', text: `Benchmarking full Modal E2EE Spin-Up -> Streaming TTFT -> Teardown [${gpu.toUpperCase()}]…` });
          const r = await session.modalManager.benchmarkLifecycle({
            gpu,
            model,
            onLog: (l) => push({ role: 'dim', text: `  [modal] ${l}` }),
          });
          push({
            role: 'system',
            text: [
              `Modal E2EE Lifecycle Benchmark — ${r.gpuLabel} · ${r.model}`,
              `  Spin-Up Total   : ${r.spinupTotalMs} ms (${(r.spinupTotalMs / 1000).toFixed(2)}s) [HF_HUB_OFFLINE=${r.cachedOffline}]`,
              `    ├─ Alloc/Boot : ${r.containerAllocMs} ms`,
              `    ├─ HF Volume  : ${r.hfCacheMs} ms`,
              `    └─ vLLM TP=4  : ${r.vllmInitMs} ms`,
              `  E2EE Warm Ping  : TTFT ${r.firstTurnTtftMs} ms · ${r.tokPerSec} tok/s (${r.streamTotalMs} ms total)`,
              `  Teardown Total  : ${r.teardownTotalMs} ms (E2EE /shutdown RPC ${r.shutdownRpcMs} ms + proc exit ${r.procExitMs} ms)`,
            ].join('\n'),
          });
          return true;
        }
        if (sub === 'kill' || sub === 'down' || sub === 'teardown') {
          const td = await session.modalManager.kill();
          if (sub === 'teardown') {
            const { resolveModalCli } = await import('../baffle/modal_ephemeral.js');
            const { teardownModalApps } = await import('../baffle/modal_reaper.js');
            const includeAll = rest.includes('--all') || rest.includes('-a');
            const explicitIds = rest.slice(1).filter((x) => !x.startsWith('-'));
            if (
              session.activeForgeJob &&
              session.activeForgeJob.state !== 'done' &&
              session.activeForgeJob.state !== 'error'
            ) {
              await session.activeForgeJob.hardKill();
            }
            const cli = resolveModalCli();
            const res = teardownModalApps({
              cmd: cli.cmd,
              prefixArgs: cli.prefixArgs,
              appIds: explicitIds,
              includeAll,
            });
            const extra = res.stopped?.length
              ? ` · swept ${res.stopped.length} remote app(s): ${res.stopped.map((r) => r.app_id).join(', ')}`
              : '';
            push({
              role: 'system',
              text: `✓ Destroyed ephemeral Modal GPU cluster & wiped X25519 keys in ${td.teardownTotalMs}ms${extra}.`,
            });
            return true;
          }
          push({
            role: 'system',
            text: `✓ Destroyed ephemeral Modal GPU cluster & wiped X25519 keys in ${td.teardownTotalMs}ms (RPC ${td.shutdownRpcMs}ms + exit ${td.procExitMs}ms).`,
          });
          return true;
        }
        push({ role: 'system', text: JSON.stringify(session.modalManager.status(), null, 2) });
        return true;
      }

      case '/sip': {
        const sub = (rest[0] || 'status').toLowerCase();
        if (sub === 'setup') {
          const mode = (rest[1] || '').toLowerCase();
          if (!session.vault.unlocked) {
            push({ role: 'error', text: 'Unlock your vault first (`/vault unlock <pass>`) so SIP credentials are stored encrypted!' });
            return true;
          }
          if (mode === 'api' && rest[2] && rest[3]) {
            push({ role: 'system', text: 'Probing fastest voip.ms POP & provisioning hardened sub-account…' });
            const res = await autoProvisionVoipms({ apiUser: rest[2], apiPassword: rest[3] });
            await session.vault.set('sip/server', res.pop);
            await session.vault.set('sip/username', res.subUsername);
            await session.vault.set('sip/password', res.password);
            if (res.primaryDid) await session.vault.set('sip/callerid', res.primaryDid);
            push({
              role: 'system',
              text: `✓ Provisioned ${res.subUsername} @ ${res.pop} (${res.popRttMs ?? '?'}ms RTT, International LOCKED, balance $${res.balance}). Saved to vault.enc!`,
            });
            return true;
          }
          if (mode === 'direct' && rest[2] && rest[3]) {
            push({ role: 'system', text: 'Probing UDP :5060 RTT across 12 regional voip.ms POPs…' });
            const ranked = await rankVoipmsPops({ timeoutMs: 1200 });
            const best = ranked.find((r) => r.reachable)?.host || rest[4] || 'newyork1.voip.ms';
            await session.vault.set('sip/server', best);
            await session.vault.set('sip/username', rest[2]);
            await session.vault.set('sip/password', rest[3]);
            push({ role: 'system', text: `✓ Saved @vault:sip/* using fastest POP ${best}. Run \`/sip listen\` or \`/sip call 4443\`!` });
            return true;
          }
          push({
            role: 'info',
            text: '1-Step Setup:\n  /sip setup api <voipms_email> <api_password>\n  /sip setup direct <123456_sub> <sub_password>',
          });
          return true;
        }
        if (sub === 'listen') {
          const r = await session.voice.listenInbound();
          push({ role: 'system', text: `✓ Ephemeral SIP REGISTERED @ ${r.server} (auto-unregisters on exit)` });
          return true;
        }
        if (sub === 'call') {
          const dest = rest[1];
          if (!dest) {
            push({ role: 'error', text: 'Usage: /sip call <number | 4443>' });
            return true;
          }
          const r = await session.voice.call(dest);
          push({ role: 'system', text: `✓ Connected call ${r.callId} -> ${dest}` });
          return true;
        }
        if (sub === 'say') {
          const txt = argStr.replace(/^say\s+/i, '');
          const r = session.voice.say(txt);
          push({ role: 'system', text: `✓ Spoke (${r.durationMs}ms)` });
          return true;
        }
        if (sub === 'dtmf') {
          const r = session.voice.dtmf(rest[1] || '');
          push({ role: 'system', text: `✓ Sent RFC 2833 DTMF: ${r.sent}` });
          return true;
        }
        if (sub === 'takeover') {
          const r = session.voice.setTakeover(!session.voice.operatorTakeover);
          push({ role: 'system', text: `✓ Local headset audio takeover: ${r.takeover ? 'ON' : 'OFF'}` });
          return true;
        }
        if (sub === 'hangup') {
          await session.voice.hangup();
          push({ role: 'system', text: '✓ Call hung up.' });
          return true;
        }
        push({ role: 'system', text: JSON.stringify(session.voice.status(), null, 2) });
        return true;
      }

      // ====================================================================
      // Speakerphone Cell-Call -> Direct Encrypted P2P SRTP/UDP (`/rendezvous`)
      // ====================================================================
      case '/rendezvous': {
        const sub = (rest[0] || 'status').toLowerCase();
        const psk =
          rest[1] ||
          (session.vault.has('modem/psk_default') ? session.vault.get('modem/psk_default') : 'baffle-cell-upgrade');

        if (sub === 'close') {
          session.p2pSession?.close();
          session.p2pSession = null;
          push({ role: 'system', text: '✓ Closed P2P encrypted rendezvous session.' });
          return true;
        }
        if (sub === 'status') {
          push({
            role: 'system',
            text: session.p2pSession
              ? `Active P2P Encrypted Line -> ${session.p2pSession.peerIp}:${session.p2pSession.peerPort} · SAS: ${session.p2pSession.sas}`
              : 'No active rendezvous line. Place cell call on speakerphone and run `/rendezvous init` (Alice) & `/rendezvous join` (Bob).',
          });
          return true;
        }

        if (sub === 'init' || sub === 'join') {
          const isInit = sub === 'init';
          const tempSock = dgram.createSocket('udp4');
          await new Promise((r) => tempSock.bind(0, r));
          const stun = await discoverStunEndpoint(tempSock);
          tempSock.close();

          const ownKp = await generateX25519Keypair();
          const ticket = packRendezvousTicket({
            publicKey: ownKp.publicKey,
            ip: stun.ip,
            port: stun.port,
            role: isInit ? 1 : 2,
            psk,
          });
          const chirp = modulateVoicedFormantFsk(ticket, { sampleRate: 16000 });

          if (isInit) {
            push({
              role: 'system',
              text: `[Rendezvous Initiator] External endpoint ${stun.ip}:${stun.port} — Chirping ${chirp.durationMs}ms Voiced-Formant FSK into speakerphone…`,
            });
            await playPcm16(chirp.pcm, { sampleRate: 16000 });
            push({ role: 'system', text: 'Listening 5s for buddy reply chirp…' });
            const rec = await recordPcm16({ durationMs: 5000, sampleRate: 16000 });
            const peerRaw = demodulateVoicedFormantFsk(rec.pcm, { sampleRate: rec.sampleRate });
            const peerTicket = unpackRendezvousTicket(peerRaw, { psk });
            const p2p = await completeRendezvousCrypto({ ownKeypair: ownKp, peerTicket, isInitiator: true });
            session.p2pSession = p2p;
            await p2p.punchNat({ timeoutMs: 4000 });
            push({
              role: 'system',
              text: `✓ ENCRYPTED P2P LINE LIVE (${peerTicket.ip}:${peerTicket.port}) · Verify SAS: "${p2p.sas}" — Hang Up Cell Call Now!`,
            });
          } else {
            push({ role: 'system', text: '[Rendezvous Responder] Listening 5s on speakerphone for Initiator chirp…' });
            const rec = await recordPcm16({ durationMs: 5000, sampleRate: 16000 });
            const peerRaw = demodulateVoicedFormantFsk(rec.pcm, { sampleRate: rec.sampleRate });
            const peerTicket = unpackRendezvousTicket(peerRaw, { psk });
            await new Promise((r) => setTimeout(r, 400)); // Let phone AEC settle!
            push({ role: 'system', text: `Verified Initiator MAC! Chirping ${chirp.durationMs}ms reply into speakerphone…` });
            await playPcm16(chirp.pcm, { sampleRate: 16000 });
            const p2p = await completeRendezvousCrypto({ ownKeypair: ownKp, peerTicket, isInitiator: false });
            session.p2pSession = p2p;
            await p2p.punchNat({ timeoutMs: 4000 });
            push({
              role: 'system',
              text: `✓ ENCRYPTED P2P LINE LIVE (${peerTicket.ip}:${peerTicket.port}) · Verify SAS: "${p2p.sas}" — Hang Up Cell Call Now!`,
            });
          }
          return true;
        }
        push({ role: 'info', text: 'Usage: /rendezvous <init | join | status | close> [psk]' });
        return true;
      }

      // ====================================================================
      // Multi-Physics iPhone Sync (`/sync fountain | dsss-tx | dsss-rx | pocket`)
      // ====================================================================
      case '/sync': {
        const sub = (rest[0] || 'fountain').toLowerCase();
        const psk =
          rest[1] ||
          (session.vault.has('sync/psk') ? session.vault.get('sync/psk') : 'baffle-pocket-sync');

        if (sub === 'fountain' || sub === 'pocket') {
          const isPocketOnly = sub === 'pocket';
          const bundle = isPocketOnly
            ? null
            : await exportSyncBundle({
                sessionDir: session.dir,
                sessionId: session.id,
                sanitizer: session.sanitizer,
                vault: session.vault,
                includeVaultSlugs: session.vault.unlocked ? session.vault.list() : [],
                maxTranscriptTurns: 24,
                psk,
              });
          const stream = isPocketOnly
            ? null
            : createFountainQrStream(bundle.encryptedBytes, {
                sliceBytes: 54,
                invertForDarkTerminal: false,
              });
          if (openFountainPane) {
            const { renderDualQrPair } = await import('../channels/modem/fountain_qr.js');
            const srv = await openServer();
            const appUrl = isPocketOnly ? srv.httpsUrl : `${srv.httpsUrl}/?mode=fountain`;
            const caLabel = srv.caCommonName || 'Baffle Pocket Root CA';
            const dualQr = renderDualQrPair(
              { title: '[1] Open Baffle Pocket (HTTPS)', subtitle: appUrl, data: appUrl },
              { title: `[2] Install iOS CA (${srv.rigName || 'HTTP .crt'})`, subtitle: srv.caUrl, data: srv.caUrl },
              { quiet: 3, invertForDarkTerminal: false, columns: (process.stdout.columns || 100) - 6 },
            );
            const offCa = srv.onAcousticDiag?.((ev) => {
              if (ev.event === 'ca_downloaded') {
                push({
                  role: 'system',
                  text:
                    `✓ iOS Root CA (.crt) downloaded (${ev.secure ? 'HTTPS' : 'HTTP'})! Finish in iPhone Settings:\n` +
                    `  1. Tap Allow -> Settings -> Profile Downloaded -> Install ("${ev.caCommonName || caLabel}").\n` +
                    `  2. Settings -> General -> About -> Certificate Trust Settings (bottom) -> toggle ON "${ev.caCommonName || caLabel}"!`,
                });
              }
            });
            openFountainPane({
              title: isPocketOnly
                ? 'Baffle Pocket Onboarding & iOS Root CA Installer (server stays open until Esc/q)'
                : 'Step 1/2 · Connect Phone to Baffle Pocket (auto-starts Fountain QR on connect!)',
              subtitle: isPocketOnly
                ? `Scan [2] in iPhone Safari first to install & trust Root CA (${srv.caUrl}), then scan [1] (${appUrl}) -> Share -> Add to Home Screen.`
                : `Scan [1] with Phone Camera (Chrome: Advanced -> Proceed · Safari: Details -> Visit Website). Scan [2] in Safari for permanent CA trust.`,
              dualQr,
              awaitClient: !isPocketOnly,
              srv,
              stream,
              onFountainDone: ({ bytes }) => {
                push({ role: 'system', text: `✓ Phone confirmed 100% Fountain-QR bundle receipt (${bytes} B)!` });
                setTimeout(() => {
                  openFountainPane(null);
                  offCa?.();
                  srv.close().catch(() => {});
                }, 1200).unref?.();
              },
              onCleanup: () => {
                offCa?.();
                return srv.close();
              },
            });
          } else if (sub === 'pocket') {
            const { renderDualQrPair } = await import('../channels/modem/fountain_qr.js');
            const srv = await openServer();
            const dualQr = renderDualQrPair(
              { title: '[1] Open Baffle Pocket (HTTPS)', subtitle: srv.httpsUrl, data: srv.httpsUrl },
              { title: '[2] Install iOS Root CA (HTTP .crt)', subtitle: srv.caUrl, data: srv.caUrl },
              { quiet: 3, invertForDarkTerminal: true, columns: (process.stdout.columns || 100) - 6 },
            );
            push({
              role: 'system',
              text: `Install Baffle Pocket on iPhone: ${srv.httpsUrl}\nInstall iOS Root CA (HTTP): ${srv.caUrl}\n${dualQr}`,
            });
          } else {
            // Non-TUI print fallback: render first droplet QR
            const f0 = stream.nextFrame();
            push({ role: 'system', text: `${f0.droplet}\n${f0.ascii}` });
          }
          return true;
        }

        if (sub === 'dsss-tx' || sub === 'css-tx') {
          const bundle = await exportSyncBundle({
            sessionDir: session.dir,
            sessionId: session.id,
            sanitizer: session.sanitizer,
            vault: session.vault,
            includeVaultSlugs: session.vault.unlocked ? session.vault.list() : [],
            psk,
            compactOnly: true, // Compact keyring + keymap.enc (< 2 KB) for sub-4s air-gap chirp!
          });
          const mod =
            sub === 'dsss-tx'
              ? modulateDsss(bundle.encryptedBytes, { psk, sampleRate: 16000 })
              : modulateCss(bundle.encryptedBytes, { sampleRate: 16000 });
          push({
            role: 'system',
            text: `Beaming ${bundle.encryptedBytes.length}B encrypted keyring via ${sub.toUpperCase()} (${mod.durationMs}ms)…`,
          });
          await playPcm16(mod.pcm, { sampleRate: 16000 });
          push({ role: 'system', text: '✓ Spread-spectrum burst transmitted.' });
          return true;
        }

        if (sub === 'dsss-rx') {
          push({ role: 'system', text: 'Listening 5s on microphone for iPhone DSSS spread-spectrum burst…' });
          const rec = await recordPcm16({ durationMs: 5000, sampleRate: 16000 });
          const { payload } = demodulateDsss(rec.pcm, { psk, sampleRate: rec.sampleRate });
          // Payload can be either a Pocket JSON keyring or a 0xBF59 bundle
          if (payload[0] === 0xbf && payload[1] === 0x59) {
            const imp = await importSyncBundle(payload, {
              psk,
              homeDir: session.cfg.home,
              vault: session.vault,
              sanitizer: session.sanitizer,
            });
            push({
              role: 'system',
              text: `✓ Imported Sync Bundle (${imp.importedSymbols} @sym tokens, ${imp.importedVaultCount} @vault secrets)!`,
            });
          } else {
            const parsed = JSON.parse(Buffer.from(payload).toString('utf8'));
            let count = 0;
            if (parsed.vault && session.vault.unlocked) {
              for (const [slug, secret] of Object.entries(parsed.vault)) {
                await session.vault.set(slug, secret);
                count++;
              }
            }
            push({ role: 'system', text: `✓ Received Pocket Keyring via DSSS (${count} @vault secrets imported)!` });
          }
          return true;
        }

        // Interactive TUI helper: show Pocket QR until phone connects AND (when `awaitMic: true`)
        // until the operator taps the Listen button & grants Mic permission (`/api/mic-listening`),
        // or hits Space/Enter manually for offline/Airplane-mode Pocket.
        const awaitPhoneInTui = async (
          srv,
          modeName,
          title,
          { awaitMic = false, micButtonLabel = 'Acoustic Sync' } = {},
        ) => {
          if (!openFountainPane) return { skipped: true };
          if (!awaitMic && srv.clientCount > 0) return { connected: true };
          if (awaitMic && srv.micListeningCount > 0) return { micLive: true };
          const { renderDualQrPair } = await import('../channels/modem/fountain_qr.js');
          const appUrl = `${srv.httpsUrl}/?mode=${modeName}`;
          const dualQr = renderDualQrPair(
            { title: '[1] Open Baffle Pocket (HTTPS)', subtitle: appUrl, data: appUrl },
            { title: '[2] Optional iOS Root CA (.crt)', subtitle: srv.caUrl, data: srv.caUrl },
            { quiet: 3, invertForDarkTerminal: true, columns: (process.stdout.columns || 100) - 6 },
          );
          return new Promise((resolve) => {
            openFountainPane({
              title,
              subtitle: awaitMic
                ? modeName === 'dropoff'
                  ? `Already holding Rig A's bundle on phone? Tap "${micButtonLabel}" on phone FIRST, then press [Space] here to chirp! (Or scan [1] + Load .bfpocket)`
                  : `Scan [1] with Phone Camera, then tap "${micButtonLabel}" (& Allow Mic) — auto-chirps when mic is live!`
                : `Scan [1] with Phone Camera (or press Space/Enter if Pocket is already open).`,
              dualQr,
              awaitClient: true,
              awaitMic,
              micButtonLabel,
              srv,
              onConnectedProceed: (info) => {
                openFountainPane(null);
                resolve(info || { connected: true });
              },
              onCancel: () => resolve(false),
            });
          });
        };

        const pskTag4 = (
          derivePrngState(String(psk || '').trim(), 'baffle-psk-diag-v1')[0] & 0xffff
        )
          .toString(16)
          .padStart(4, '0');
        const pskSourceLabel = rest[1]
          ? 'cli-arg'
          : session.vault.has('sync/psk')
            ? '@vault:sync/psk'
            : 'default(baffle-pocket-sync)';

        const wirePhoneDiagLogger = (srv, prefix) =>
          srv.onAcousticDiag?.((ev) => {
            const rs = ev.rawStats || {};
            const d = ev.diag || {};
            const pskMismatch =
              ev.pskTag && ev.pskTag !== pskTag4
                ? ` · ⚠ PSK MISMATCH! Phone psk#${ev.pskTag} != Rig psk#${pskTag4} (${pskSourceLabel})`
                : '';
            if (ev.event === 'ca_downloaded') {
              const caName = ev.caCommonName || srv.caCommonName || 'Baffle Pocket Root CA';
              push({
                role: 'system',
                text:
                  `${prefix} ✓ iOS Root CA (.crt) downloaded! Tap Allow -> Settings -> Profile Downloaded -> Install ("${caName}"), ` +
                  `then Settings -> General -> About -> Certificate Trust Settings -> toggle ON "${caName}".`,
              });
            } else if (ev.event === 'drop_pulled') {
              push({
                role: 'system',
                text: `${prefix} ✓ Phone pulled ${(Number(ev.bytes || 0) / 1024).toFixed(1)} KB encrypted fleet archive (drop ${ev.dropIdHex} burned on read)!`,
              });
            } else if (ev.event === 'pickup_armed') {
              push({
                role: 'system',
                text: `${prefix} ✓ Phone ARMED (${ev.sessionCount || 0} sessions + 256-bit key stored in Pocket)! Ready for \`/sync dropoff\` on Rig B.`,
              });
            } else if (ev.event === 'dropoff_no_bundle') {
              push({
                role: 'error',
                text:
                  `${prefix} [Phone Note] Tapped Dropoff on a fresh browser tab/origin (${ev.origin || '?'}) with no bundle!\n` +
                  `  -> Either switch back to your Rig A browser tab on phone (press [Space] here to chirp!), OR tap "Save .bfpocket" on the Rig A tab and "Load .bfpocket" on this tab.`,
              });
            } else if (ev.event === 'dropoff_complete') {
              push({
                role: 'system',
                text: `${prefix} ✓ Phone confirmed single-chirp re-seal & upload (${ev.sessionCount || 0} sessions)!`,
              });
            } else if (ev.event === 'dropoff_fail') {
              push({
                role: 'error',
                text: `${prefix} [Phone Dropoff Error] ${ev.error || 'unknown error'}`,
              });
            } else if (ev.event === 'rechirp_key') {
              push({
                role: 'system',
                text: `${prefix} Phone requested key re-chirp…`,
              });
            } else if (ev.event === 'rx_ok') {
              push({
                role: 'system',
                text: `${prefix} [Phone RX OK] mic=${rs.dbfs ?? '?'}dBFS (peak=${rs.peak ?? '?'}, ${ev.actualRate || '?'}Hz "${ev.trackLabel || ''}") · lock@${d.lockOffsetMs ?? '?'}ms · corr=${d.peakToMeanDb ?? '?'}dB · skew=${d.skewPpm ?? 0}ppm · fecFixed=${d.rsCorrectedBytes ?? 0}B${pskMismatch}`,
              });
            } else if (ev.event === 'rx_fail') {
              push({
                role: 'error',
                text:
                  `${prefix} [Phone RX FAIL] ${ev.error || d.reason || 'failed'}\n` +
                  `  Phone mic: ${rs.dbfs ?? '?'}dBFS (peak=${rs.peak ?? '?'}, dur=${rs.durationMs ?? '?'}ms @ ${ev.actualRate || '?'}Hz, cb=${ev.callbacks ?? '?'}, mic="${ev.trackLabel || '?'}")\n` +
                  `  DSP corr:  codeMatch=${d.pilotCodeMatchPct ?? '?'}% · ${d.peakToMeanDb ?? '?'}dB @ ${d.bestStartMs ?? '?'}ms · magicDist=${d.closestMagicHamming ?? '?'}/32 · psk#${ev.pskTag || '?'}${pskMismatch}`,
              });
            }
          });

        if (sub === 'pickup') {
          const oneTimeKey = crypto.randomBytes(32);
          const dropIdHex = crypto.randomBytes(8).toString('hex');
          const fleet = packMultiHarnessSyncArchive({
            encryptKey: oneTimeKey,
            vault: session.vault,
            scrub: true,
            // Unset in production -> os.homedir(), so sibling harness sessions are found as before.
            ...(deps.fleetHomeRoot ? { homeRoot: deps.fleetHomeRoot } : {}),
          });
          const srv = await openServer();
          srv.stageDrop(dropIdHex, fleet.encryptedBytes);
          deps.onPickupReady?.({ srv, dropIdHex, sessionCount: fleet.summary.totalSessions });
          const offDiag = wirePhoneDiagLogger(srv, '[Rig A Pickup]');

          const ticket = packCouplerTicket({
            direction: 1,
            ip: srv.ip,
            port: srv.port,
            dropIdHex,
            oneTimeKey,
            sessionCount: fleet.summary.totalSessions,
            psk,
          });
          oneTimeKey.fill(0);

          // Pre-synthesize the DSSS waveform BEFORE awaiting the phone's `/api/mic-listening`
          // so zero CPU ms are wasted after the phone starts its capture window!
          const mod = modulateDsss(ticket, { psk, sampleRate: 16000, amplitude: 22000 });

          const connected = await awaitPhoneInTui(
            srv,
            'pickup',
            'Step 1/2 · Connect Phone to Baffle Pocket for Acoustic Pickup',
            { awaitMic: true, micButtonLabel: '1 · Pickup from Rig A' },
          );
          if (!connected) {
            offDiag?.();
            await srv.close();
            push({ role: 'dim', text: 'Cancelled /sync pickup.' });
            return true;
          }

          const phonePskWarn =
            connected.pskTag && connected.pskTag !== pskTag4
              ? `\n  ⚠ PSK MISMATCH DETECTED: Phone psk#${connected.pskTag} != Rig psk#${pskTag4} (${pskSourceLabel}) — match the PSK field on phone!`
              : '';
          const breakdown = Object.entries(fleet.summary.countsByHarness)
            .map(([h, c]) => `${h}:${c}`)
            .join(', ');
          push({
            role: 'system',
            text:
              `[Rig A Pickup] Packaged ${fleet.summary.totalSessions} sentinel-scrubbed sessions (${breakdown || '0'}) -> ${(fleet.encryptedBytes.length / 1024).toFixed(1)} KB AES-256-GCM drop (psk#${pskTag4} via ${pskSourceLabel}).\n` +
              (connected.micLive
                ? `Phone mic is LIVE (${connected.sampleRate || '?'}Hz${connected.trackLabel ? `, "${connected.trackLabel}"` : ''}) — chirping 256-bit key (${mod.durationMs}ms DSSS)…`
                : `Chirping 256-bit key (${mod.durationMs}ms DSSS)…`) +
              phonePskWarn,
          });
          if (openFountainPane) {
            await new Promise((r) => setTimeout(r, connected.micLive ? 150 : 500));
          }
          try {
            let playing = true;
            const tPlay0 = Date.now();
            const playInfo = await playAudio(mod.pcm, { sampleRate: 16000 });
            const wallMs = Date.now() - tPlay0;
            playing = false;

            // If room noise spoiled try #1 and the operator taps "Acoustic Sync (Pickup)" again within 60s,
            // re-chirp automatically as long as the one-time drop hasn't been consumed yet!
            const offRetry = srv.onMicListening?.(async (reInfo) => {
              if (playing || !srv.hasDrop?.(dropIdHex)) return;
              playing = true;
              try {
                await new Promise((r) => setTimeout(r, 150));
                if (!srv.hasDrop?.(dropIdHex)) return;
                const retryWarn =
                  reInfo?.pskTag && reInfo.pskTag !== pskTag4
                    ? ` (⚠ Phone psk#${reInfo.pskTag} != Rig psk#${pskTag4}!)`
                    : '';
                push({
                  role: 'system',
                  text: `[Rig A Pickup] Phone mic re-armed (${reInfo?.sampleRate || '?'}Hz) — re-chirping 256-bit key (${mod.durationMs}ms DSSS)${retryWarn}…`,
                });
                const tRe0 = Date.now();
                const rePlay = await playAudio(mod.pcm, { sampleRate: 16000 });
                push({
                  role: 'dim',
                  text: `[Rig A Pickup] Re-chirp finished via ${rePlay?.backend || 'speaker'} in ${Date.now() - tRe0}ms.`,
                });
              } catch (reErr) {
                push({ role: 'error', text: `[Rig A Pickup] Re-chirp playback error: ${reErr.message}` });
              } finally {
                playing = false;
              }
            });

            push({
              role: 'system',
              text:
                `✓ Acoustic key beamed via ${playInfo?.backend || 'speaker'} (playback took ${wallMs}ms for ${mod.durationMs}ms waveform)! ` +
                `Keeping one-time encrypted drop open at ${srv.url}/api/coupler/${dropIdHex} for 60s (tap Listen again on phone to re-chirp if needed)…`,
            });
            const closePickupSrv = () => {
              clearTimeout(autoCloseTimer);
              offRetry?.();
              offArmedClose?.();
              offDiag?.();
              srv.close().catch(() => {});
            };
            const offArmedClose = srv.onAcousticDiag?.((ev) => {
              if (ev.event === 'pickup_armed') {
                setTimeout(closePickupSrv, 300).unref?.();
              }
            });
            const autoCloseTimer = setTimeout(closePickupSrv, 60_000);
            autoCloseTimer.unref?.();
          } catch (err) {
            offDiag?.();
            await srv.close();
            throw err;
          }
          return true;
        }

        if (sub === 'dropoff') {
          const srv = await openServer();
          const dropIdHex = crypto.randomBytes(8).toString('hex');
          // Generate a real 256-bit `rigBOneTimeKey` and beam it inside Rig B's dropoff beacon!
          // That way, as soon as the iPhone hears Rig B's beacon, it re-encrypts the archive in RAM
          // (`K_A -> K_B` via WebCrypto AES-256-GCM) and uploads — unlocking Rig B in ONE chirp with
          // zero iPhone speaker playback and zero Rig B microphone needed!
          const rigBOneTimeKey = crypto.randomBytes(32);
          deps.onDropoffReady?.({ srv, dropIdHex, rigBOneTimeKey });
          const offDiag = wirePhoneDiagLogger(srv, '[Rig B Dropoff]');

          const beacon = packCouplerTicket({
            direction: 2,
            ip: srv.ip,
            port: srv.port,
            dropIdHex,
            oneTimeKey: rigBOneTimeKey,
            sessionCount: 0,
            psk,
          });
          const mod = modulateDsss(beacon, { psk, sampleRate: 16000, amplitude: 22000 });

          const connected = await awaitPhoneInTui(
            srv,
            'dropoff',
            'Step 1/2 · Connect Phone to Baffle Pocket for Acoustic Dropoff',
            { awaitMic: true, micButtonLabel: '2 · Dropoff to Rig B' },
          );
          if (!connected) {
            offDiag?.();
            await srv.close();
            push({ role: 'dim', text: 'Cancelled /sync dropoff.' });
            return true;
          }

          const phonePskWarn =
            connected.pskTag && connected.pskTag !== pskTag4
              ? `\n  ⚠ PSK MISMATCH DETECTED: Phone psk#${connected.pskTag} != Rig psk#${pskTag4} (${pskSourceLabel})!`
              : '';
          push({
            role: 'system',
            text:
              `[Rig B Dropoff] ${connected.micLive ? `Phone mic is LIVE (${connected.sampleRate || '?'}Hz) — chirping` : 'Chirping'} dropoff beacon (${srv.ip}:${srv.port}, ${mod.durationMs}ms, psk#${pskTag4} via ${pskSourceLabel})…` +
              phonePskWarn,
          });
          let offRetry = null;
          try {
            let uploaded = false;
            let playing = true;
            const waitUpload = srv.waitForDrop(dropIdHex, 60_000).then((res) => {
              uploaded = true;
              return res;
            });
            offRetry = srv.onMicListening?.(async () => {
              if (playing || uploaded) return;
              playing = true;
              try {
                await new Promise((r) => setTimeout(r, 150));
                if (uploaded) return;
                push({
                  role: 'system',
                  text: `[Rig B Dropoff] Phone mic re-armed — re-chirping dropoff beacon (${mod.durationMs}ms)…`,
                });
                await playAudio(mod.pcm, { sampleRate: 16000 });
              } catch {
                /* ignore */
              } finally {
                playing = false;
              }
            });

            if (openFountainPane) {
              await new Promise((r) => setTimeout(r, connected.micLive ? 150 : 350));
            }

            // If the operator is staying on Rig A's browser tab on a DIFFERENT machine (`srv.ip !== rigAIp`),
            // the phone's `/api/mic-listening` went to Rig A (or 404'd), so Rig B repeats its dropoff beacon
            // every ~7.5s until the phone hears it and uploads the ciphertext (or user taps Dropoff anytime)!
            let stopBeaconLoop = false;
            const playOneBeacon = async (seqNum) => {
              playing = true;
              try {
                if (seqNum > 1) {
                  push({
                    role: 'dim',
                    text: `[Rig B Dropoff] Repeating dropoff beacon #${seqNum} (${mod.durationMs}ms — tap "2 · Dropoff to Rig B" on phone if not already listening)…`,
                  });
                }
                const t0 = Date.now();
                const info = await playAudio(mod.pcm, { sampleRate: 16000 });
                if (seqNum === 1) {
                  push({
                    role: 'system',
                    text: `✓ Dropoff beacon beamed via ${info?.backend || 'speaker'} (${Date.now() - t0}ms)! Waiting for phone upload (repeats every 7.5s until heard)…`,
                  });
                }
              } finally {
                playing = false;
              }
            };

            await playOneBeacon(1);

            // Pre-warm OS microphone device list while waiting for ciphertext upload so FFmpeg opens instantly!
            if (!deps.recordAudio) {
              try {
                listAudioDevices();
              } catch {
                /* ignore */
              }
            }

            const repeatLoop = openFountainPane
              ? (async () => {
                  let seqNum = 2;
                  while (!uploaded && !stopBeaconLoop && seqNum <= 6) {
                    await new Promise((r) => setTimeout(r, 3000));
                    if (uploaded || stopBeaconLoop) break;
                    if (!playing) {
                      await playOneBeacon(seqNum++).catch(() => {});
                    }
                  }
                })()
              : null;

            let encryptedArchive;
            let uploadMeta = {};
            try {
              const res = await waitUpload;
              encryptedArchive = res.bytes;
              uploadMeta = res.meta || {};
            } finally {
              stopBeaconLoop = true;
              offRetry?.();
              await repeatLoop?.catch(() => {});
            }

            const destRootDir = path.join(session.cfg.home, 'imported_sessions');
            let unpacked = null;

            // Fast path (Single-Chirp Air-Gap Re-Seal):
            // Because Rig B beamed `rigBOneTimeKey` acoustically in its dropoff beacon, the iPhone
            // re-encrypted the archive in RAM (`K_A -> K_B`) before uploading — so Rig B unlocks
            // immediately with ZERO iPhone speaker chirp and ZERO Rig B microphone needed!
            if (uploadMeta.reencrypted) {
              push({
                role: 'system',
                text: `✓ Received ${(encryptedArchive.length / 1024).toFixed(1)} KB archive sealed under Rig B's acoustic beacon key — unlocking immediately (no 2nd chirp needed)!`,
              });
              unpacked = unpackMultiHarnessSyncArchive(encryptedArchive, {
                decryptKey: rigBOneTimeKey,
                destRootDir,
                sanitizer: session.sanitizer,
              });
            } else {
              // Also opportunistically check if the client re-encrypted under `rigBOneTimeKey` without header
              try {
                unpacked = unpackMultiHarnessSyncArchive(encryptedArchive, {
                  decryptKey: rigBOneTimeKey,
                  destRootDir,
                  sanitizer: session.sanitizer,
                });
              } catch {
                unpacked = null;
              }
            }

            // Legacy 2-chirp fallback (if an older cached Pocket client uploaded raw `K_A` ciphertext):
            if (!unpacked) {
              let keyTicket = null;
              for (let attempt = 1; attempt <= 2 && !keyTicket; attempt++) {
                srv.markHostMicReady?.(false);
                push({
                  role: 'system',
                  text:
                    attempt === 1
                      ? `✓ Received ${(encryptedArchive.length / 1024).toFixed(1)} KB encrypted fleet archive! Opening Rig B mic (10.5s window — hold phone speaker near Rig mic, iPhone Silent switch OFF)…`
                      : `[Rig B Dropoff] Attempt #1 did not lock — listening 10.5s again (tap "Re-Chirp 256-bit Key to Rig B" on phone now!)…`,
                });

                const rec = await recordAudio({
                  durationMs: 10500,
                  sampleRate: 16000,
                  onCaptureLive: () => {
                    srv.markHostMicReady?.(true);
                  },
                });
                srv.markHostMicReady?.(true);
                const recStats = inspectPcmSignal(rec.pcm, rec.sampleRate || 16000);

                try {
                  const demodRes = demodulateDsss(rec.pcm, { psk, sampleRate: rec.sampleRate });
                  const d = demodRes.diag || {};
                  push({
                    role: 'system',
                    text: `[Rig B Mic RX OK] mic=${recStats.dbfs}dBFS (peak=${recStats.peak}, dev="${rec.device || rec.backend || '?'}") · lock@${d.lockOffsetMs ?? '?'}ms · corr=${d.peakToMeanDb ?? '?'}dB · skew=${d.skewPpm ?? 0}ppm · fecFixed=${d.rsCorrectedBytes ?? 0}B`,
                  });
                  keyTicket = unpackCouplerTicket(demodRes.payload, { psk });
                } catch (demodErr) {
                  const d = demodErr.diag || {};
                  const diagMsg =
                    `${demodErr.message}\n` +
                    `  Rig B mic: ${recStats.dbfs}dBFS (peak=${recStats.peak}, dur=${recStats.durationMs}ms, dev="${rec.device || rec.backend || '?'}")\n` +
                    `  DSP corr:  codeMatch=${d.pilotCodeMatchPct ?? '?'}% · ${d.peakToMeanDb ?? '?'}dB @ ${d.bestStartMs ?? '?'}ms · magicDist=${d.closestMagicHamming ?? '?'}/32 · psk#${pskTag4}` +
                    (recStats.peak < 80
                      ? `\n  ⚠ Rig B mic heard near-silence! Check iPhone Ringer/Silent switch + volume, or run \`/modem devices\` on Rig B.`
                      : '');
                  if (attempt === 1 && openFountainPane) {
                    push({ role: 'error', text: `[Rig B Mic RX try #1] ${diagMsg}` });
                  } else {
                    throw new Error(diagMsg);
                  }
                }
              }

              unpacked = unpackMultiHarnessSyncArchive(encryptedArchive, {
                decryptKey: keyTicket.oneTimeKey,
                destRootDir,
                sanitizer: session.sanitizer,
              });
              keyTicket.oneTimeKey.fill(0);
            }
            rigBOneTimeKey.fill(0);
            const hSummary = Object.entries(unpacked.writtenByHarness)
              .map(([h, n]) => `${h}:${n}`)
              .join(', ');
            push({
              role: 'system',
              text:
                `✓ ACOUSTIC DROPOFF UNLOCKED! Imported ${unpacked.writtenSessions} sessions (${hSummary || '0 new'}, ${unpacked.skippedExisting} already present) + ${unpacked.importedSymbols} @sym tokens into ${destRootDir}.\n` +
                `  Run \`/forge dataset\` to synthesize SFT + DPO training data across all local & imported sessions!`,
            });
          } finally {
            offDiag?.();
            await srv.close();
          }
          return true;
        }

        push({ role: 'info', text: 'Usage: /sync <pickup | dropoff | fountain | pocket | dsss-tx | css-tx | dsss-rx> [psk]' });
        return true;
      }

      case '/modem': {
        const sub = (rest[0] || 'devices').toLowerCase();
        if (sub === 'devices') {
          const devs = listAudioDevices({ refresh: true });
          push({
            role: 'system',
            text: devs.map((d) => `  ${d.id.padEnd(28)} (${d.kind})  ${d.name}`).join('\n'),
          });
          return true;
        }
        if (sub === 'test') {
          const pcm = new Int16Array(16000);
          for (let i = 0; i < pcm.length; i++) {
            const env = i < 800 ? i / 800 : i > 15200 ? (16000 - i) / 800 : 1;
            const f = i < 8000 ? 660 : 880;
            pcm[i] = Math.round(Math.sin((2 * Math.PI * f * i) / 16000) * 14000 * env);
          }
          push({ role: 'system', text: 'Playing 1.0s test tone (660Hz -> 880Hz) on default speaker…' });
          const r = await playAudio(pcm, { sampleRate: 16000 });
          push({ role: 'system', text: `✓ Test tone played via ${r?.backend || 'speaker'}.` });
          return true;
        }
        if (sub === 'send') {
          const profile = rest[1] || 'dsss';
          const msg = argStr.replace(/^send\s+\S+\s+/i, '');
          const psk = session.vault.has('modem/psk_default')
            ? session.vault.get('modem/psk_default')
            : 'baffle-default-psk';
          const frame = await packModemFrame({ payload: msg, psk });
          const mod =
            profile === 'dsss'
              ? modulateDsss(frame, { psk })
              : profile === 'css'
                ? modulateCss(frame)
                : modulateFrame(frame, { profile });
          await playPcm16(mod.pcm, { sampleRate: mod.sampleRate });
          push({ role: 'system', text: `✓ Sent ${frame.length}B encrypted frame via ${profile} (${mod.durationMs}ms)` });
          return true;
        }
        push({ role: 'info', text: 'Usage: /modem <devices | test | send <dsss|css|acoustic-fsk|pstn-qpsk|bt-bpsk> <message>>' });
        return true;
      }

      default:
        push({ role: 'error', text: `Unknown command "${cmd}" — type /help for commands.` });
        return true;
    }
  } catch (err) {
    push({ role: 'error', text: `${cmd} error: ${err.message}` });
    return true;
  }
}