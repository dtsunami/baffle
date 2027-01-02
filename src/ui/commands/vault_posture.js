/**
 * Session, Vault, Sanitizer & Security Posture Slash Commands (`src/ui/commands/vault_posture.js`).
 */
import { OBFUSCATE_LEVELS } from '../../baffle/sanitizer.js';
import { listBaffleSessions } from '../../session/bootstrap.js';
import { readBreadcrumbs } from '../../session/flight.js';
import {
  analyzeSessionContext,
  formatContextBreakdown,
  runManualCompact,
  formatTpsReport,
  readSessionThinkingStream,
  PROVIDER_ENV_VARS,
  setProviderKeyInEnv,
  listEnvProfiles,
  applyEnvProfile,
} from '../../session/perf_context.js';

export async function handleVaultAndPostureCommand(cmdLower, rest, argStr, deps) {
  const { session, push, exit, helpText } = deps;

  switch (cmdLower) {
    case '/help': {
      push({ role: 'system', text: helpText });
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
      session.agent.cowBeams = [];
      session.agent.pendingAttachments = [];
      push({ role: 'system', text: 'Cleared in-memory conversation context.' });
      return true;
    }

    case '/image': {
      const { clipboardImage, loadImage } = await import('../../context/media.js');
      const os = await import('node:os');
      const caps = session.agent.activeModalities();
      if (!caps.images) {
        push({
          role: 'error',
          text:
            `Active model "${session.router.model}" does not accept image inputs. ` +
            `Switch to Gemini (\`/model gemini:gemini-2.5-pro\`) or Muse Glimmer 1.5 (\`/modal spawn 1xb200 muse-glimmer-1.5-30b\`).`,
        });
        return true;
      }
      const rawPath = argStr.trim().replace(/^["']|["']$/g, '');
      const img = rawPath ? loadImage(rawPath, session.sandbox) : clipboardImage(os.tmpdir());
      if (!img) {
        push({
          role: 'error',
          text: 'No image found on clipboard — copy an image first or pass a path: /image <path/to/file.png>',
        });
        return true;
      }
      const attached = session.agent.attachMedia(img, { emitEvent: true });
      const kb = Math.max(1, Math.round((img.bytes || 0) / 1024));
      push({
        role: 'system',
        text: attached.queued
          ? `⏳ Queued image ${img.name} (${kb}KB, ~${img.tokens} tokens) — attaches to your next steer or prompt.`
          : `🖼 Attached image ${img.name} (${kb}KB, ~${img.tokens} tokens).`,
      });
      return true;
    }

    case '/video': {
      const { isYouTubeUrl, loadVideo } = await import('../../context/media.js');
      const caps = session.agent.activeModalities();
      if (!caps.video) {
        push({
          role: 'error',
          text:
            `Active model "${session.router.model}" does not accept video inputs. ` +
            `Switch to Gemini (\`/model gemini:gemini-2.5-pro\`) or Muse Glimmer 1.5 (\`/modal spawn 1xb200 muse-glimmer-1.5-30b\`).`,
        });
        return true;
      }
      const rawPath = argStr.trim().replace(/^["']|["']$/g, '');
      if (!rawPath) {
        push({ role: 'error', text: 'Usage: /video <path/to/clip.mp4> (or /youtube <url> [minutes])' });
        return true;
      }
      if (isYouTubeUrl(rawPath)) {
        push({ role: 'info', text: 'Tip: use `/youtube <url> [minutes]` for YouTube URLs — forwarding automatically…' });
        return handleVaultAndPostureCommand('/youtube', [rawPath], rawPath, deps);
      }
      const vid = loadVideo(rawPath, session.sandbox);
      const attached = session.agent.attachMedia(vid, { emitEvent: true });
      const mb = ((vid.bytes || 0) / 1024 / 1024).toFixed(1);
      push({
        role: 'system',
        text: attached.queued
          ? `⏳ Queued video ${vid.name} (${mb}MB, ~${vid.tokens} tokens) — attaches to your next steer or prompt.`
          : `🎬 Attached video ${vid.name} (${mb}MB, ~${vid.tokens} tokens).`,
      });
      return true;
    }

    case '/youtube': {
      const { isYouTubeUrl, youtubeRef } = await import('../../context/media.js');
      const caps = session.agent.activeModalities();
      if (!caps.video) {
        push({
          role: 'error',
          text:
            `Active model "${session.router.model}" does not accept video inputs. ` +
            `Switch to Gemini (\`/model gemini:gemini-2.5-pro\`) or Muse Glimmer 1.5 (\`/modal spawn 1xb200 muse-glimmer-1.5-30b\`).`,
        });
        return true;
      }
      const [rawUrl, minsRaw] = argStr.trim().split(/\s+/);
      if (!rawUrl) {
        push({ role: 'error', text: 'Usage: /youtube <url> [minutes]' });
        return true;
      }
      const cleanUrl = rawUrl.replace(/^["']|["']$/g, '');
      if (!isYouTubeUrl(cleanUrl)) {
        push({
          role: 'error',
          text: `"${cleanUrl}" is not a valid YouTube URL. Use /video <path> for local video files.`,
        });
        return true;
      }
      const yt = youtubeRef(cleanUrl, { minutes: minsRaw ? Number(minsRaw) : undefined });
      const attached = session.agent.attachMedia(yt, { emitEvent: true });
      const transportNote = caps.nativeYouTubeUrl
        ? 'Gemini by-reference fileUri'
        : 'local E2EE MP4 + screened captions on turn send';
      const durNote = yt.assumed
        ? `~${yt.tokens.toLocaleString()} tokens, assuming ${yt.minutes}m`
        : `~${yt.tokens.toLocaleString()} tokens for ${yt.minutes}m`;
      const safeDisplayUrl = session.sanitizer
        ? session.sanitizer.hydrate(session.sanitizer.scrub(yt.uri), { includeVault: false })
        : yt.uri;
      push({
        role: 'system',
        text: attached.queued
          ? `⏳ Queued YouTube ${safeDisplayUrl} (${durNote} · ${transportNote}) — attaches to your next steer or prompt.`
          : `📺 Attached YouTube ${safeDisplayUrl} (${durNote} · ${transportNote}).`,
      });
      return true;
    }

    case '/name':
    case '/rename':
    case '/title': {
      const raw = argStr.trim();
      if (!raw) {
        push({
          role: 'info',
          text: session.name
            ? `Session name: ${session.name} (tab title: ${session.tabTitle})\nUsage: /name <session-name> · /name clear`
            : `Session is unnamed (tab title: ${session.tabTitle || 'baffle'})\nUsage: /name <session-name>`,
        });
        return true;
      }
      const shouldClear = /^(?:clear|--clear|none|off|reset)$/i.test(raw);
      const updated =
        typeof session.setName === 'function'
          ? session.setName(shouldClear ? '' : raw, { source: 'operator' })
          : { name: shouldClear ? '' : raw, tabTitle: shouldClear ? 'baffle' : `baffle-${raw}` };
      push({
        role: 'system',
        text: updated.name
          ? `✓ Session named "${updated.name}" → tab title "${updated.tabTitle}"`
          : '✓ Cleared session name → tab title "baffle"',
      });
      return true;
    }

    case '/agentic': {
      const sub = (rest[0] || '').toLowerCase();
      if (!sub || sub === 'status') {
        const cur = session.cfg.agenticMode || 'solo';
        const k = session.cfg.boostTrunks || 4;
        const m = session.cfg.boostLeaves || 4;
        push({
          role: 'info',
          text:
            `Agentic Mode: ${cur.toUpperCase()}` +
            (cur === 'boost'
              ? ` (${k} trunks × ${m} leaves = ${k * m} streams · synth=${session.cfg.boostSynth ? 'on' : 'off'} · active CoW beams=${session.agent?.cowBeams?.length || 0})`
              : cur === 'shard'
                ? ' (parallel KV-shared Map-Reduce `shard` op enabled in system prompt)'
                : ' (single-stream B=1)') +
            '\nUsage: /agentic <solo | boost [totalStreams] | shard>',
        });
        return true;
      }
      if (sub === 'tiles') {
        const arg = (rest[1] || '').toLowerCase();
        const nextTiles = arg === 'off' ? false : arg === 'on' ? true : session.cfg.boostTiles === false;
        session.cfg.boostTiles = nextTiles;
        push({
          role: 'system',
          text: `✓ Live KV-Forest CoT Tiles -> ${nextTiles ? 'ON ([ / ] pages across all 128 threads)' : 'OFF'}`,
        });
        return true;
      }
      if (!['solo', 'boost', 'shard'].includes(sub)) {
        push({ role: 'error', text: `Invalid /agentic mode "${sub}" — expected solo | boost | shard | tiles.` });
        return true;
      }
      const totalN = rest[1] && /^\d+$/.test(rest[1]) ? Math.max(2, Math.min(128, Number(rest[1]))) : null;
      const autoTrunks = totalN ? (totalN > 96 ? 8 : totalN > 64 ? 6 : Math.min(4, totalN)) : null;
      const trunks = autoTrunks || session.cfg.boostTrunks || 4;
      const leaves = totalN ? Math.max(1, Math.ceil(totalN / trunks)) : session.cfg.boostLeaves || 4;
      if (rest.includes('--select')) session.cfg.boostSelect = 'tui';
      const { setBaffleAgenticMode } = await import('../../session/bootstrap.js');
      const r = setBaffleAgenticMode(session, sub, {
        ...(totalN ? { boostTrunks: trunks, boostLeaves: leaves } : {}),
        ...(rest.includes('--synth') ? { boostSynth: true } : {}),
      });
      push({
        role: 'system',
        text:
          `✓ Agentic Mode -> ${sub.toUpperCase()}` +
          (sub === 'boost' ? ` (${trunks} trunks × ${leaves} leaves = ${trunks * leaves} KV-shared streams)` : '') +
          (r.staged ? ' [staged for next turn boundary]' : ''),
      });
      return true;
    }

    case '/history': {
      const n = Math.max(1, Math.min(200, parseInt(rest[0], 10) || 15));
      const entries = session.history.recent(n);
      if (!entries.length) {
        push({ role: 'system', text: 'No prompts recorded yet.' });
        return true;
      }
      push({
        role: 'system',
        text: [`Recent prompts (${entries.length} of ${session.history.length}):`,
          ...entries.map((e) => {
            const when = new Date(e.at).toLocaleString();
            const preview = e.text.length > 80 ? e.text.slice(0, 77) + '…' : e.text;
            return `  ${String(e.n).padStart(3)}  ${when}  ${preview.replace(/\n/g, ' ⏎ ')}`;
          }),
          '',
          '↑/↓ arrows or ctrl+r to search · /replay <n> to run one again',
        ].join('\n'),
      });
      return true;
    }

    case '/replay': {
      const n = parseInt(rest[0], 10);
      if (!Number.isFinite(n) || n === 0) {
        push({ role: 'system', text: 'Usage: /replay <n> — see /history for indices.' });
        return true;
      }
      const text = session.history.at(n);
      if (!text) {
        push({ role: 'system', text: `No prompt at index ${n}.` });
        return true;
      }
      push({ role: 'system', text: `Replaying prompt #${n < 0 ? session.history.length + n + 1 : n}: ${text.slice(0, 120)}${text.length > 120 ? '…' : ''}` });
      // Re-submit through the normal path so pastes/history/steer all apply.
      await deps.onReplay?.(text);
      return true;
    }

    case '/doctor': {
      const { runDoctor, formatDoctorReport } = await import('../../doctor.js');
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
          `Session ${session.id}${session.name ? ` [${session.tabTitle}]` : ''} (${process.platform}/${process.arch})`,
          `  Vault       : ${session.vault.unlocked ? `UNLOCKED (${session.vault.list().length} secrets)` : 'LOCKED'}`,
          `  Obfuscator  : level=${session.sanitizer.level} · ${session.sanitizer.symbolCount} active @sym:* sentinels`,
          `  Code Mode   : ${session.cfg.codeMode ? 'ON' : 'OFF'} (${Object.keys(session.agent.txState || {}).length} state key(s), ${session.agent.txHistory?.length || 0} tx run(s))`,
          `  Router      : ${session.router.name} (${session.router.model}) · shard=${session.router.sharding} · chaff=${session.router.chaffCount}`,
          `  Modal E2EE  : ${mStatus.state}${mStatus.workerPubKeyFp ? ` (X25519 fp ${mStatus.workerPubKeyFp})` : ''}${
            mStatus.speculative ? ` · spec=${mStatus.speculative}` : ''
          }${
            mStatus.lastHw?.specAcceptRate != null
              ? ` · accept=${(mStatus.lastHw.specAcceptRate * 100).toFixed(1)}% (${mStatus.lastHw.specMeanAcceptLen ?? '—'} tok/target-pass)`
              : ''
          }`,
          `  KV / Prefix : ${mStatus.lastHw ? `kv=${mStatus.lastHw.kvUsagePct ?? 0}% · prefixHit=${mStatus.lastHw.prefixHitPct ?? 0}% · preemptions=${mStatus.lastHw.preemptions ?? 0}` : '—'}`,
          `  Web GUI     : ${session.monitorSrv ? `${session.monitorUrl} (${session.monitorSrv.webAuthEnabled ? '🔒 256-bit key active' : 'unauthenticated loopback'})` : 'off (run `/web start` or launch with `--web`)'}`,
          `  SIP Line    : ${vStatus.mode}${vStatus.registered ? ` REGISTERED @ ${vStatus.server}` : ''}${vStatus.call ? ` · CALL ${vStatus.call.state}` : ''}`,
          `  P2P CellUp  : ${p2p}`,
          `  Audit Chain : ${auditRes.ok ? `VERIFIED (${auditRes.count} links, head ${auditRes.headHash.slice(0, 12)}…)` : `BROKEN: ${auditRes.reason}`}`,
        ].join('\n'),
      });
      return true;
    }

    case '/web': {
      const sub = (rest[0] || 'status').toLowerCase();
      if (sub === 'start' || (!session.monitorSrv && /^\d+$/.test(sub))) {
        if (session.monitorSrv) {
          push({
            role: 'info',
            text: `Web GUI already running -> ${session.monitorSrv.agentAuthUrl}`,
          });
          return true;
        }
        const reqPort = /^\d+$/.test(sub) ? Number(sub) : /^\d+$/.test(rest[1] || '') ? Number(rest[1]) : 45960;
        const { startMonitorServer } = await import('../../server/monitor_server.js');
        const srv = await startMonitorServer({
          host: '127.0.0.1',
          port: reqPort,
          home: session.cfg.home,
          session,
        });
        session.monitorSrv = srv;
        session.monitorUrl = srv.agentUrl;
        session.monitorAuthUrl = srv.agentAuthUrl;
        push({
          role: 'system',
          text:
            `✓ Web GUI started on ${srv.url} [🔒 256-bit ephemeral key]\n` +
            `  Agent Workbench : ${srv.agentAuthUrl}\n` +
            `  Access Key      : ${srv.webKey}`,
        });
        return true;
      }
      if (!session.monitorSrv) {
        push({
          role: 'info',
          text: 'Web GUI is not active. Run `/web start [port]` right here or launch with `baffle --web`.',
        });
        return true;
      }
      if (sub === 'stop') {
        await session.monitorSrv.close();
        session.monitorSrv = null;
        session.monitorUrl = null;
        session.monitorAuthUrl = null;
        push({ role: 'system', text: '✓ Stopped Web GUI server and invalidated ephemeral session key.' });
        return true;
      }
      if (sub === 'rotate') {
        const nextKey = session.monitorSrv.rotateWebKey(rest[1]);
        session.monitorAuthUrl = session.monitorSrv.agentAuthUrl;
        push({
          role: 'system',
          text: nextKey
            ? `✓ Rotated Web GUI key & invalidated prior browser cookies/SSE streams.\n  New URL : ${session.monitorSrv.agentAuthUrl}\n  New Key : ${nextKey}`
            : 'Web GUI auth is disabled on this server (`--no-web-auth`).',
        });
        return true;
      }
      if (sub === 'copy') {
        const { writeClipboard } = await import('../../context/artifacts.js');
        await writeClipboard(session.monitorSrv.agentAuthUrl);
        push({ role: 'system', text: `✓ Copied authenticated Web GUI URL to clipboard.` });
        return true;
      }
      if (sub === 'open') {
        const { spawn } = await import('node:child_process');
        const target = session.monitorSrv.agentAuthUrl;
        if (process.platform === 'win32') {
          spawn('cmd', ['/c', 'start', '', target], { detached: true, stdio: 'ignore', windowsHide: true }).unref();
        } else if (process.platform === 'darwin') {
          spawn('open', [target], { detached: true, stdio: 'ignore' }).unref();
        } else {
          spawn('xdg-open', [target], { detached: true, stdio: 'ignore' }).unref();
        }
        push({ role: 'system', text: `✓ Opened ${session.monitorSrv.agentUrl} in default browser.` });
        return true;
      }
      push({
        role: 'system',
        text: [
          `Web GUI Server (${session.monitorSrv.url})`,
          `  Auth Mode       : ${session.monitorSrv.webAuthEnabled ? '🔒 256-bit ephemeral key + HttpOnly SameSite=Strict cookie' : 'unauthenticated loopback'}`,
          ...(session.monitorSrv.webKey ? [`  Access Key      : ${session.monitorSrv.webKey}`] : []),
          `  Agent Workbench : ${session.monitorSrv.agentAuthUrl}`,
          `  Commands        : /web copy · /web open · /web rotate · /web stop`,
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
      const finishUnlockWithPass = async (rawPass) => {
        const info = await session.vault.unlock(rawPass);
        if (session.priorDir) {
          const { SessionKeymap } = await import('../../baffle/keymap.js');
          const { listBaffleSessions: listSess } = await import('../../session/bootstrap.js');
          const byId = new Map(listSess(session.cfg.home).map((s) => [s.id, s]));
          const chain = [];
          const seen = new Set();
          let cur = session.resumed?.id ? byId.get(session.resumed.id) : null;
          while (cur && !seen.has(cur.id)) {
            seen.add(cur.id);
            chain.unshift(cur);
            cur = cur.resumedFrom ? byId.get(cur.resumedFrom) : null;
          }
          if (!chain.length && session.resumed?.id) {
            chain.push({ dir: session.priorDir, id: session.resumed.id });
          }
          for (const anc of chain) {
            const pk = new SessionKeymap({ sessionDir: anc.dir, sessionId: anc.id, vault: session.vault });
            if (pk.exists) {
              try {
                session.sanitizer.loadMap(await pk.load());
              } catch {
                /* ignore */
              }
            }
          }
          if (session.sanitizer.symbolCount > 0) {
            await session.keymap?.save(session.sanitizer.exportMap()).catch(() => {});
          }
        }
        push({
          role: 'system',
          text: info.created
            ? `✓ Created & unlocked new ${info.kdf} vault (${session.vault.file})`
            : `✓ Unlocked ${info.kdf} vault (${info.count} @vault:* secrets in RAM; wiped on exit)`,
        });
        return info;
      };

      if (sub === 'unlock') {
        const pass = /^unlock(?:\s+([\s\S]+))?$/i.exec(argStr)?.[1]?.trim() || '';
        if (!pass) {
          if (typeof deps.promptMaskedSecret === 'function') {
            deps.promptMaskedSecret({
              kind: 'vault-unlock',
              label: session.vault.exists
                ? '🔒 Vault passphrase (screen-redacted): '
                : '🔒 New vault passphrase (screen-redacted): ',
              hint: 'Type passphrase & press Enter (hidden from screencap & history) · Esc cancel',
              onSubmit: async (enteredPass) => {
                await finishUnlockWithPass(enteredPass);
              },
            });
            return true;
          }
          if (typeof deps.onWebPromptSecret === 'function') {
            deps.onWebPromptSecret({
              kind: 'vault-unlock',
              title: session.vault.exists ? 'Unlock Vault' : 'Initialize New Vault',
            });
            push({ role: 'info', text: '🔒 Enter vault passphrase in the screen-redacted prompt…' });
            return true;
          }
          push({ role: 'error', text: 'Usage: /vault unlock | /vault unlock phone' });
          return true;
        }
        if (pass.toLowerCase() === 'phone') {
          const { startPhoneUnlock, completePhoneUnlock } = await import('../../vault/phone_unlock.js');
          const { startPocketServer } = await import('../../server/pocket_server.js');
          const { encodeQrMatrix, renderQrUnicodeHalfBlocks } = await import('../../channels/modem/fountain_qr.js');
          const srv = await startPocketServer({ phoneUnlock: session.phoneUnlock });
          const ch = startPhoneUnlock(session, { baseUrl: srv.url, source: 'tui' });
          const qr = encodeQrMatrix(ch.qrPayload);
          push({
            role: 'system',
            text: [
              '📱 Phone unlock — scan with Baffle Pocket (Vault tab → Scan Unlock QR), then Face ID / Touch ID / passcode:',
              '',
              renderQrUnicodeHalfBlocks(qr, { quiet: 2, ansiHighContrast: true }),
              '',
              `Challenge ${ch.id} expires in ${Math.round(ch.ttlMs / 1000)}s · Pocket: ${srv.url}`,
            ].join('\n'),
          });
          try {
            const info = await completePhoneUnlock(session, ch.id);
            push({
              role: 'system',
              text: `✓ Phone-unlocked ${info.kdf} vault (${info.count} @vault:* secrets in RAM · reveal/admin until ${new Date(session.adminUntil).toLocaleTimeString()})`,
            });
          } catch (err) {
            push({ role: 'error', text: `✗ Phone unlock failed: ${err.message}` });
          } finally {
            await srv.close().catch(() => {});
          }
          return true;
        }
        await finishUnlockWithPass(pass);
        return true;
      }
      if (sub === 'set') {
        const slug = rest[1];
        if (!slug) {
          push({ role: 'error', text: 'Usage: /vault set <slug>  (prompts with screen-redacted input)' });
          return true;
        }
        if (!session.vault.unlocked) {
          push({ role: 'error', text: 'Vault is locked — run `/vault unlock` first.' });
          return true;
        }
        const val = /^set\s+\S+(?:\s+([\s\S]+))?$/i.exec(argStr)?.[1] ?? '';
        if (!val) {
          if (typeof deps.promptMaskedSecret === 'function') {
            deps.promptMaskedSecret({
              kind: 'vault-set',
              slug,
              label: `🔒 Secret for @vault:${slug.replace(/^@vault:/, '')} (screen-redacted): `,
              hint: 'Paste or type secret & press Enter (hidden from screencap & history) · Esc cancel',
              onSubmit: async (enteredSecret) => {
                await session.vault.set(slug, enteredSecret);
                push({
                  role: 'system',
                  text: `✓ Stored @vault:${slug.replace(/^@vault:/, '')} (literal occurrences auto-scrubbed)`,
                });
              },
            });
            return true;
          }
          if (typeof deps.onWebPromptSecret === 'function') {
            deps.onWebPromptSecret({
              kind: 'vault-set',
              slug: slug.replace(/^@vault:/, ''),
              title: `Set @vault:${slug.replace(/^@vault:/, '')}`,
            });
            push({ role: 'info', text: `🔒 Enter secret for @vault:${slug.replace(/^@vault:/, '')} in the screen-redacted prompt…` });
            return true;
          }
          push({ role: 'error', text: 'Usage: /vault set <slug> <secret>' });
          return true;
        }
        await session.vault.set(slug, val);
        push({ role: 'system', text: `✓ Stored @vault:${slug.replace(/^@vault:/, '')} (literal occurrences auto-scrubbed)` });
        return true;
      }
      if (sub === 'bind') {
        const slug = rest[1];
        const rawOrigins = rest.slice(2);
        if (!slug || !rawOrigins.length) {
          push({
            role: 'error',
            text: 'Usage: /vault bind <slug> <domain...>  (or `/vault bind <slug> clear` to remove origin pin)',
          });
          return true;
        }
        if (!session.vault.unlocked) {
          push({ role: 'error', text: 'Vault is locked — run `/vault unlock` first.' });
          return true;
        }
        const shouldClear = rawOrigins.length === 1 && /^(?:clear|none|off|reset)$/i.test(rawOrigins[0]);
        const bound = await session.vault.bindOrigins(slug, shouldClear ? [] : rawOrigins);
        const clean = slug.replace(/^@vault:/, '');
        push({
          role: 'system',
          text: bound.length
            ? `✓ Bound @vault:${clean} browser fills to origin(s): ${bound.join(', ')}`
            : `✓ Cleared explicit origin binding on @vault:${clean}`,
        });
        return true;
      }
      if (sub === 'list') {
        if (!session.vault.unlocked) {
          push({ role: 'error', text: 'Vault is locked — run `/vault unlock` first.' });
          return true;
        }
        const slugs = session.vault.list();
        push({
          role: 'system',
          text: slugs.length
            ? slugs
                .map((s) => {
                  const meta = session.vault.getMeta?.(s);
                  const orig = meta?.origins?.length ? `  [origins: ${meta.origins.join(', ')}]` : '';
                  return `  @vault:${s}${orig}`;
                })
                .join('\n')
            : 'Vault is empty.',
        });
        return true;
      }
      if (sub === 'wipe' || sub === 'lock') {
        const { clearReveal } = await import('../../vault/phone_unlock.js');
        clearReveal(session);
        session.vault.wipe();
        push({ role: 'system', text: '✓ Wiped unlocked master key and secrets from RAM.' });
        return true;
      }
      push({
        role: 'info',
        text: 'Usage: /vault <unlock | unlock phone | set <slug> | bind <slug> <domain> | list | lock>',
      });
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

    case '/tx':
    case '/repl':
    case '/codemode': {
      const trimmedArg = argStr.trim();
      const sub = (rest[0] || '').toLowerCase();

      if (!trimmedArg) {
        if (deps.openTxPane) {
          deps.openTxPane();
          return true;
        }
        const snap = session.agent?.txSnapshot?.() || { stateKeys: [], entries: [], queued: [] };
        push({
          role: 'info',
          text:
            `Code Mode (\`tx\` op): ${session.cfg.codeMode ? 'ON' : 'OFF'} · ` +
            `${snap.stateKeys.length} state key(s) · ${snap.entries.length} REPL run(s)` +
            (snap.queued.length ? ` · ${snap.queued.length} queued` : '') +
            ' · Usage: /tx <on | off | state | --clear-state | --prompt | JS snippet>',
        });
        return true;
      }

      if (sub === 'status') {
        const snap = session.agent?.txSnapshot?.() || { stateKeys: [], entries: [], queued: [] };
        push({
          role: 'info',
          text:
            `Code Mode (\`tx\` op): ${session.cfg.codeMode ? 'ON' : 'OFF'} · ` +
            `${snap.stateKeys.length} state key(s) · ${snap.entries.length} REPL run(s)` +
            (snap.queued.length ? ` · ${snap.queued.length} queued` : ''),
        });
        return true;
      }

      if (/^(--on|on|--enable|enable|--off|off|--disable|disable)$/i.test(trimmedArg)) {
        const want = /^(--on|on|--enable|enable)$/i.test(trimmedArg);
        const { setBaffleCodeMode } = await import('../../session/bootstrap.js');
        const r = setBaffleCodeMode(session, want);
        session.agent?.logEvent?.('code-mode', { enabled: want, staged: r.staged });
        push({
          role: 'system',
          text: want
            ? r.staged
              ? '✓ Code Mode (`tx` op) ON — staged for next turn boundary (preserves in-flight prompt cache).'
              : '✓ Code Mode (`tx` op) ON — transactional Copy-on-Write JS sandbox enabled in system prompt & planner.'
            : r.staged
              ? '✓ Code Mode (`tx` op) OFF — staged for next turn boundary.'
              : '✓ Code Mode (`tx` op) OFF — LLM `tx` protocol removed from system prompt.',
        });
        return true;
      }

      if (trimmedArg === '--prompt' || trimmedArg === 'prompt') {
        const { BAFFLE_CODE_MODE_PROTOCOL } = await import('../../harness/prompt.js');
        push({
          role: 'info',
          text: [
            `Code Mode LLM Addendum — ${session.cfg.codeMode ? 'ACTIVE in system prompt' : 'INACTIVE (enable with /tx on or --code-mode)'}`,
            '',
            BAFFLE_CODE_MODE_PROTOCOL,
          ].join('\n'),
        });
        return true;
      }

      if (trimmedArg === '--state' || trimmedArg === 'state') {
        const snap = session.agent?.txSnapshot?.() || { stateKeys: [], statePreview: {}, queued: [] };
        const keys = snap.stateKeys || [];
        const lines = [
          `Code Mode REPL state (${keys.length} key${keys.length === 1 ? '' : 's'}${snap.queued?.length ? `, ${snap.queued.length} queued` : ''})`,
          ...(keys.length
            ? keys.map((k) => {
                const pv = session.sanitizer
                  ? session.sanitizer.hydrate(String(snap.statePreview[k] ?? ''), { includeVault: false })
                  : String(snap.statePreview[k] ?? '');
                return `  ${k} = ${pv}`;
              })
            : ['  (empty)']),
        ];
        push({ role: 'info', text: lines.join('\n') });
        return true;
      }

      if (trimmedArg === '--clear-state' || trimmedArg === 'clear-state') {
        if (session.agent?.txState) {
          for (const k of Object.keys(session.agent.txState)) delete session.agent.txState[k];
        }
        const { saveBaffleTxState } = await import('../../harness/tx.js');
        saveBaffleTxState(session.dir, session.agent?.txState, session.sanitizer);
        session.agent?.logEvent?.('tx-state-clear', {});
        push({ role: 'system', text: '✓ Cleared Code Mode `tx` state.' });
        return true;
      }

      let expandedCode = trimmedArg;
      if (session.pastes) {
        const exp = session.pastes.expand(trimmedArg);
        expandedCode = exp.text;
        for (const p of exp.referenced) {
          expandedCode = expandedCode.replace(`[paste#${p.n}]`, p.text);
        }
      }
      push({ role: 'user', text: `tx ${expandedCode}` });
      const res = session.agent.runOperatorTx(expandedCode);
      // If invoked outside App.js (no `tx-applied` / `tx-queued` TUI listener attached), emit summary directly.
      if (session.agent.listenerCount('tx-applied') === 0 && session.agent.listenerCount('tx-queued') === 0) {
        if (res.queued) {
          push({ role: 'info', text: `⏳ tx queued (#${res.position}) for next turn boundary.` });
        } else if (res.entry?.ok) {
          const outText = res.entry.output ?? JSON.stringify(res.entry.changes || []);
          const hydratedOut = session.sanitizer
            ? session.sanitizer.hydrate(String(outText), { includeVault: false })
            : String(outText);
          push({ role: 'system', text: `✓ tx (${res.entry.opsCount} fs ops): ${hydratedOut}` });
        } else {
          push({ role: 'error', text: `✗ tx failed (no changes written): ${res.entry?.error || 'failed'}` });
        }
      }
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

    // ── Davai REPL UX Parity Commands (`parity.md`) ──────────────────────────

    case '/context': {
      const sub = (rest[0] || '').toLowerCase();
      if (sub === 'drop-pastes' || sub === 'clear-pastes') {
        session.pastes?.items?.clear?.();
        push({ role: 'system', text: '✓ Cleared stored multi-line paste buffer.' });
        return true;
      }
      if (deps.openContextPane && (sub === 'pane' || !sub)) {
        deps.openContextPane();
        return true;
      }
      push({ role: 'system', text: formatContextBreakdown(session) });
      return true;
    }

    case '/compact': {
      const targetToks = rest[0] ? Number(rest[0]) : null;
      const targetChars = targetToks && Number.isFinite(targetToks) ? Math.round(targetToks * 3.6) : null;
      const res = runManualCompact(session, targetChars);
      if (res.compacted) {
        push({
          role: 'system',
          text: `✓ Manual compact evicted ${res.evictedCount} older payload(s), freeing ~${res.freedTokens.toLocaleString()} tokens (${Math.round(res.freedChars / 1024)} KB).`,
        });
      } else {
        push({
          role: 'info',
          text: `Nothing compacted (${res.reason || 'no oversized older bf_results segments outside protected tail'}).`,
        });
      }
      return true;
    }

    case '/tps': {
      const sub = (rest[0] || '').toLowerCase();
      if (deps.openThroughputPane && sub !== 'table' && sub !== 'text') {
        deps.openThroughputPane();
        return true;
      }
      push({ role: 'system', text: formatTpsReport(session) });
      return true;
    }

    case '/vllm': {
      if (deps.openVllmPane) {
        deps.openVllmPane();
        return true;
      }
      const st = session.modalManager?.status?.() || {};
      push({
        role: 'system',
        text:
          `vLLM ${st.state || 'detached'} · ${st.gpu || '?'} · ${st.model || '?'}${st.speculative ? ` · ⚡${st.speculative}` : ''}\n` +
          `  ctx ${st.maxModelLen || '?'} · engine ${JSON.stringify(st.engineParams || {})}\n` +
          `  hw ${JSON.stringify(st.lastHw || {})}`,
      });
      return true;
    }

    case '/artifacts': {
      if (deps.openArtifactPane) {
        deps.openArtifactPane();
        return true;
      }
      const items = session.artifacts?.items || [];
      if (!items.length) {
        push({ role: 'info', text: 'No code artifacts captured in this session yet.' });
        return true;
      }
      push({
        role: 'system',
        text: [
          `Captured Artifacts (${items.length}):`,
          ...items.map((it) => `  #${it.n} [${it.lang}] ${it.lines} lines (${it.bytes} bytes)`),
          '',
          'Use /copy [n] or /save [n] <path>.',
        ].join('\n'),
      });
      return true;
    }

    case '/copy': {
      const items = session.artifacts?.items || [];
      if (!items.length) {
        push({ role: 'info', text: 'No code artifacts captured yet.' });
        return true;
      }
      const targetN = rest[0] ? parseInt(rest[0], 10) : items[items.length - 1].n;
      const item = await session.artifacts.copy(targetN, { sanitizer: session.sanitizer });
      push({ role: 'system', text: `✓ Copied artifact #${item.n} (${item.lang}, ${item.lines} lines) to clipboard.` });
      return true;
    }

    case '/save': {
      const items = session.artifacts?.items || [];
      if (!items.length) {
        push({ role: 'info', text: 'No code artifacts captured yet.' });
        return true;
      }
      let targetN = items[items.length - 1].n;
      let destPath = argStr.trim();
      if (rest.length >= 2 && /^\d+$/.test(rest[0])) {
        targetN = parseInt(rest[0], 10);
        destPath = argStr.replace(/^\d+\s+/, '').trim();
      }
      if (!destPath) {
        const { suggestName } = await import('../../context/artifacts.js');
        destPath = suggestName(session.artifacts.get(targetN));
      }
      const saved = session.artifacts.save(targetN, destPath, session);
      push({
        role: 'system',
        text: `✓ Saved artifact #${targetN} → ${saved.path} (${saved.bytes} bytes${saved.overwrote ? ', overwritten' : ''}).`,
      });
      return true;
    }

    case '/think':
    case '/budget': {
      const {
        applyBaffleBudgetControl,
        formatOutBudget,
        formatThinkBudget,
        parseOutBudget,
        parseThinkBudget,
      } = await import('../budgets.js');
      const sub = (rest[0] || '').toLowerCase();
      if (!sub) {
        const mSt = session.modalManager?.status?.() || {};
        const tb = mSt.thinkBudgetTokens ?? session.cfg?.thinkBudget ?? null;
        const ob = mSt.maxTokensOverride ?? session.cfg?.maxTokens ?? 16384;
        push({
          role: 'info',
          text:
            `Budgets: think=${formatThinkBudget(tb)} · max_output=${formatOutBudget(ob)}\n` +
            `Usage: /think <off | 512 | 1k | 2k | 4k | 8k | 16k | 32k | auto | show | hide> · /budget <think> [out]`,
        });
        return true;
      }
      if (sub === 'show' || sub === 'hide') {
        deps.setShowThinking?.(sub === 'show');
        push({ role: 'system', text: `✓ Live <think> stream display: ${sub === 'show' ? 'VISIBLE' : 'HIDDEN'}` });
        return true;
      }
      const nextThink = parseThinkBudget(rest[0]);
      const nextOut = rest[1] ? parseOutBudget(rest[1]) : undefined;
      const ctrl = applyBaffleBudgetControl(session, {
        action: 'set_budgets',
        thinkBudget: nextThink,
        ...(nextOut !== undefined ? { maxTokens: nextOut } : {}),
      });
      push({
        role: 'system',
        text:
          `✓ Live budgets updated: think=${formatThinkBudget(nextThink)}` +
          (nextOut !== undefined ? ` · out=${formatOutBudget(nextOut)}` : '') +
          (ctrl.handledInStream ? ' (applied to active Modal E2EE stream!)' : ''),
      });
      return true;
    }

    case '/act': {
      const note = argStr.trim();
      const res = session.agent.actNow(note);
      if (res.ok) {
        push({
          role: 'system',
          text: res.handledInStream
            ? '⚡ Cut active <think> stream in-place on Modal E2EE KV cache — transitioning to action!'
            : '⚡ Preempted <think> phase — transitioning immediately to visible output!',
        });
      } else {
        push({ role: 'info', text: `Nothing to cut (${res.reason || 'agent is not currently in <think> phase'}).` });
      }
      return true;
    }

    case '/nudge': {
      const note = argStr.trim();
      if (session.agent?.busy) {
        const res =
          typeof session.agent.nudge === 'function'
            ? session.agent.nudge(note)
            : session.agent.actNow(note);
        push({
          role: 'system',
          text: res?.ok
            ? `⚡ Nudged model (${res.mode || 'live'})${note ? `: ${note}` : ''}`
            : 'Could not nudge running turn.',
        });
        return true;
      }
      const prompt =
        note ||
        'Continue from where you left off: emit the next bf_ops batch to make progress, or state plainly that the work is complete.';
      if (deps.onReplay) {
        await deps.onReplay(prompt);
      } else if (session.agent?.run) {
        await session.agent.run(prompt);
      }
      return true;
    }

    case '/sessions': {
      const limit = Math.max(1, Math.min(50, parseInt(rest[0], 10) || 15));
      const rows = listBaffleSessions(session.cfg.home).slice(0, limit);
      if (!rows.length) {
        push({ role: 'info', text: 'No saved sessions yet.' });
        return true;
      }
      const lines = [
        `Recent Sentinel-Redacted Sessions (${rows.length}):`,
        '  ID        Started                   Provider / Model                  Sentinels  Workspace',
        '  ────────  ────────────────────────  ────────────────────────────────  ─────────  ─────────',
        ...rows.map((s) => {
          const cur = s.id === session.id ? '*' : ' ';
          const mdl = `${s.provider || '?'}/${s.model || '?'}`.slice(0, 32).padEnd(32);
          const syms = `${s.obfuscate || 'pii'}(${s.symbolCount ?? 0})`.padEnd(9);
          const tag = s.name ? `[baffle-${s.name}] ` : '';
          return `${cur} ${String(s.id).padEnd(8)}  ${String(s.startedAt).slice(0, 24).padEnd(24)}  ${mdl}  ${syms}  ${tag}${s.cwd || ''}`;
        }),
        '',
        'Resume any session from shell with: baffle --resume <id>',
      ];
      push({ role: 'system', text: lines.join('\n') });
      return true;
    }

    case '/stream': {
      const turnNum = rest[0] ? parseInt(rest[0], 10) : null;
      const res = readSessionThinkingStream(session, turnNum);
      if (!res.found) {
        push({
          role: 'info',
          text: `No streamed <think> reasoning recorded${turnNum ? ` for turn #${turnNum}` : ' in this session yet'}.`,
        });
        return true;
      }
      push({
        role: 'thinking',
        text: `💭 Streamed Reasoning — Turn #${res.turn} (${res.source}, ${res.text.length} chars):\n${res.text}`,
      });
      return true;
    }

    case '/breadcrumbs': {
      const max = Math.max(1, Math.min(200, parseInt(rest[0], 10) || 30));
      const rows = readBreadcrumbs(session.dir, { max });
      if (!rows.length) {
        push({ role: 'info', text: 'No flight-recorder breadcrumbs recorded in this session yet.' });
        return true;
      }
      const lines = [
        `Flight Recorder Breadcrumbs (last ${rows.length} of ${session.id}):`,
        ...rows.map((r) => {
          const t = String(r.ts || '').slice(11, 23);
          if (r.kind === 'stall-heartbeat') {
            return `  ⚠ ${t} [stall-heartbeat] phase=${r.phase} idle=${Math.round((r.idleMs || 0) / 1000)}s elapsed=${Math.round((r.elapsedMs || 0) / 1000)}s rss=${r.rssMb ?? '?'}MB heap=${r.heapMb ?? '?'}MB`;
          }
          if (r.kind === 'event-loop-lag') {
            return `  ⚠ ${t} [event-loop-lag] lag=${r.lagMs}ms phase=${r.phase} rss=${r.rssMb ?? '?'}MB heap=${r.heapMb ?? '?'}MB`;
          }
          if (r.kind === 'note') {
            return `  · ${t} [note:${r.event}] phase=${r.phase} (${r.phaseElapsedMs ?? 0}ms)${r.message ? ` — ${r.message}` : ''}`;
          }
          if (r.kind === 'close') {
            return `  ✓ ${t} [close:${r.reason}] lastPhase=${r.lastPhase} (${r.lastPhaseMs ?? 0}ms)`;
          }
          const turnTag = r.turn ? ` turn=${r.turn}` : '';
          const prevTag = r.prev ? ` (prev=${r.prev} ${r.prevMs ?? 0}ms)` : '';
          return `  → ${t} [${r.phase}]${turnTag}${prevTag}`;
        }),
      ];
      push({ role: 'system', text: lines.join('\n') });
      return true;
    }

    case '/keys': {
      const prov = (rest[0] || '').toLowerCase();
      const keyVal = rest[1] ? argStr.replace(/^\S+\s+/, '').trim() : '';
      if (!prov) {
        if (deps.openKeyPane) {
          deps.openKeyPane();
          return true;
        }
        const rows = Object.entries(PROVIDER_ENV_VARS).map(([p, envVar]) => {
          const present = Boolean(session.cfg.keys?.[p]);
          return `  ${p.padEnd(12)} (${envVar.padEnd(20)}) : ${present ? '✓ configured (value hidden)' : '· not set'}`;
        });
        push({
          role: 'system',
          text: [
            'Configured Provider Credentials (presence only — values never printed):',
            ...rows,
            '',
            'Set or rotate a key: /keys <anthropic|openrouter|gemini|openai|grok> <api_key>',
          ].join('\n'),
        });
        return true;
      }
      if (!keyVal) {
        push({ role: 'error', text: `Usage: /keys ${prov} <api_key>` });
        return true;
      }
      const saved = setProviderKeyInEnv(session, prov, keyVal);
      push({
        role: 'system',
        text: `✓ Saved ${saved.envVar} to ${saved.envFile} (0600) and updated live session key for "${saved.provider}".`,
      });
      return true;
    }

    case '/env': {
      const name = (rest[0] || '').trim();
      const profiles = listEnvProfiles(session.cfg.home);
      if (!name) {
        if (deps.openEnvPane) {
          deps.openEnvPane();
          return true;
        }
        push({
          role: 'system',
          text:
            `Active env profile: ${session.cfg.envProfile || 'default'}\n` +
            `Available profiles in ${session.cfg.home}: ${profiles.join(', ')}\n` +
            `Switch profile: /env <name> (reads ~/.baffle/.env.<name>)`,
        });
        return true;
      }
      const applied = applyEnvProfile(session, name);
      push({
        role: 'system',
        text: `✓ Switched to env profile "${applied.profile}" → ${applied.provider}/${applied.model}`,
      });
      return true;
    }

    case '/config': {
      const sbCfg = session.switchboard?.publicConfig() || {};
      const safeConfig = {
        sessionId: session.id,
        home: session.cfg.home,
        cwd: session.sandbox.writeRoot,
        roDirs: session.cfg.roDirs,
        provider: session.router.name,
        model: session.router.model,
        modalities: session.agent.activeModalities(),
        contextWindowTokens: analyzeSessionContext(session).windowTokens,
        maxModelLen: session.cfg.maxModelLen ?? null,
        envProfile: session.cfg.envProfile || 'default',
        obfuscate: session.sanitizer.level,
        activeSentinels: session.sanitizer.symbolCount,
        sharding: session.router.sharding,
        sovereignOnly: session.router.sovereignOnly,
        chaffCount: session.router.chaffCount,
        codeMode: Boolean(session.cfg.codeMode),
        yolo: Boolean(session.cfg.yolo),
        vaultUnlocked: session.vault.unlocked,
        configuredProviders: Object.entries(session.cfg.keys || {})
          .filter(([p, k]) => Boolean(k) && p !== 'ollama')
          .map(([p]) => p),
        mandate: session.cfg.mandate,
        sipShield: {
          screeningMode: sbCfg.screeningMode,
          cellForwardEnabled: sbCfg.cellForwardEnabled,
          cellNumberMasked: sbCfg.cellNumberMasked || null,
          ntfyEnabled: sbCfg.ntfyEnabled,
        },
      };
      push({ role: 'system', text: JSON.stringify(safeConfig, null, 2) });
      return true;
    }

    case '/yolo': {
      const arg = (rest[0] || '').toLowerCase();
      const next = arg === 'on' ? true : arg === 'off' ? false : !session.cfg.yolo;
      session.cfg.yolo = next;
      session.audit?.append('posture.yolo', { enabled: next });
      push({
        role: 'system',
        text: next
          ? '▲ YOLO auto-approve ON — irreversible ops (`shell`, `voice.call`, `mail.send`) will execute without interactive confirmation.'
          : '✓ YOLO auto-approve OFF — irreversible ops require explicit `[y / Enter]` approval.',
      });
      return true;
    }

    default:
      return false;
  }
}