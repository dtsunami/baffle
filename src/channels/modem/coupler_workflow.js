/**
 * Air-Gap Acoustic Sync & Multi-Physics Coupler Workflow (`src/channels/modem/coupler_workflow.js`).
 *
 * Extracted from `src/ui/commands.js` so TUI `/sync`, headless CLI, and test suites drive
 * one modular state machine for:
 *   - `/sync fountain` & `/sync pocket` (Luby-Transform Fountain-QR + iOS Root CA onboarding)
 *   - `/sync dsss-tx` · `/sync css-tx` · `/sync dsss-rx` (PSK spread-spectrum keyring beam)
 *   - `/sync pickup` (Rig A fleet AES-256-GCM drop + acoustic 256-bit key chirp)
 *   - `/sync dropoff` (Rig B single-chirp WebCrypto re-seal + legacy 2-chirp fallback)
 */
import fs from 'node:fs';
import crypto from 'node:crypto';
import path from 'node:path';
import { playPcm16, listAudioDevices } from '../../audio/devices.js';
import { recordPcm16 } from '../../audio/capture.js';
import {
  modulateDsss,
  demodulateDsss,
  modulateCss,
  demodulateCss,
  inspectPcmSignal,
  derivePrngState,
} from './dsss_chirp.js';
import {
  exportSyncBundle,
  importSyncBundle,
  createFountainQrStream,
  packCouplerTicket,
  unpackCouplerTicket,
  FountainDecoder,
  decodeArmoredBundle,
  unpackBfPocketContainer,
} from './acoustic_sync.js';
import {
  packMultiHarnessSyncArchive,
  unpackMultiHarnessSyncArchive,
} from '../../forge/multi_harvest.js';
import { startPocketServer } from '../../server/pocket_server.js';

function formatImportedAirgapSummary(imp, transportLabel) {
  const parts = [];
  if (imp.importedSessions > 0) parts.push(`${imp.importedSessions} session(s)`);
  if (imp.importedSymbols > 0) parts.push(`${imp.importedSymbols} @sym tokens`);
  if (imp.importedVaultCount > 0) parts.push(`${imp.importedVaultCount} @vault entries`);
  if (imp.importedApiProviders?.length) parts.push(`API keys (${imp.importedApiProviders.join(', ')})`);
  if (imp.importedEncKeys > 0) parts.push(`${imp.importedEncKeys} encryption key(s)`);
  return `✓ Imported Air-Gap Bundle via ${transportLabel}: ${parts.length ? parts.join(' · ') : 'verified empty bundle'}`;
}

export async function handleSyncSlashCommand(rest, deps) {
  const { session, push, openFountainPane } = deps;
  const playAudio = deps.playAudio || playPcm16;
  const recordAudio = deps.recordAudio || recordPcm16;
  const openServer =
    deps.startPocketServer ||
    ((opts = {}) =>
      startPocketServer({
        smsInbox: session.smsInbox || null,
        phoneUnlock: session.phoneUnlock || null,
        session,
        ...opts,
      }));

  const sub = (rest[0] || 'fountain').toLowerCase();
  const includeApiKeys = rest.includes('--keys') || rest.includes('--all');
  const positional = rest.slice(1).filter((t) => !t.startsWith('--'));
  const defaultPsk = session.vault.has('sync/psk') ? session.vault.get('sync/psk') : 'baffle-pocket-sync';
  const psk = sub === 'ingest' ? positional[1] || defaultPsk : positional[0] || defaultPsk;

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
          includeApiKeys,
          sessionKeysConfig: session.cfg?.keys || {},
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
      const { renderDualQrPair } = await import('./fountain_qr.js');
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
      const { renderDualQrPair } = await import('./fountain_qr.js');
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
      includeApiKeys,
      sessionKeysConfig: session.cfg?.keys || {},
      psk,
      compactOnly: true,
    });
    const mod =
      sub === 'dsss-tx'
        ? modulateDsss(bundle.encryptedBytes, { psk, sampleRate: 16000 })
        : modulateCss(bundle.encryptedBytes, { sampleRate: 16000 });
    push({
      role: 'system',
      text: `Beaming ${bundle.encryptedBytes.length}B encrypted air-gap keyring via ${sub.toUpperCase()} (${mod.durationMs}ms)…`,
    });
    await playAudio(mod.pcm, { sampleRate: 16000 });
    push({ role: 'system', text: '✓ Spread-spectrum burst transmitted.' });
    return true;
  }

  if (sub === 'dsss-rx' || sub === 'css-rx') {
    const isCss = sub === 'css-rx';
    push({
      role: 'system',
      text: `Listening 9.0s on microphone for iPhone ${isCss ? 'CSS Audio-LoRa' : 'DSSS spread-spectrum'} air-gap burst…`,
    });
    const rec = await recordAudio({ durationMs: 9000, sampleRate: 16000 });
    let demod;
    if (isCss) {
      demod = demodulateCss(rec.pcm, { sampleRate: rec.sampleRate });
    } else {
      try {
        demod = demodulateDsss(rec.pcm, { psk, sampleRate: rec.sampleRate });
      } catch (firstErr) {
        const pskSha = new Uint8Array(
          crypto.createHash('sha256').update(`baffle-modem-psk-v1:${String(psk).trim()}`, 'utf8').digest(),
        );
        try {
          demod = demodulateDsss(rec.pcm, { psk: pskSha, sampleRate: rec.sampleRate });
        } catch {
          throw firstErr;
        }
      }
    }
    const { payload } = demod;
    if (payload[0] === 0xbf && payload[1] === 0x59) {
      const imp = await importSyncBundle(payload, {
        psk,
        homeDir: session.cfg.home,
        vault: session.vault,
        sanitizer: session.sanitizer,
        session,
      });
      push({
        role: 'system',
        text: formatImportedAirgapSummary(imp, isCss ? 'CSS Audio-LoRa' : 'DSSS Acoustic'),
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
      push({
        role: 'system',
        text: `✓ Received Pocket Keyring via ${isCss ? 'CSS' : 'DSSS'} (${count} @vault secrets imported)!`,
      });
    }
    return true;
  }

  if (sub === 'ingest' || sub === 'import') {
    const rawTarget = positional[0] || '';
    if (!rawTarget) {
      push({
        role: 'error',
        text: 'Usage: /sync ingest <BF2:... | BF1:... | path/to/bundle.bfpocket> [psk]',
      });
      return true;
    }

    let encryptedBytes = null;
    let sourceDesc = 'Armored Envelope';

    if (rawTarget.startsWith('BF2:')) {
      encryptedBytes = decodeArmoredBundle(rawTarget);
      sourceDesc = 'BF2 Armored Envelope';
    } else if (rawTarget.startsWith('BF1:')) {
      const dec = new FountainDecoder();
      const st = dec.ingest(rawTarget);
      if (!st.done || !st.data) {
        push({
          role: 'error',
          text: `Fountain droplet requires ${st.total} slices (${st.solved}/${st.total} solved) — export a BF2:... envelope or .bfpocket file for single-step ingest.`,
        });
        return true;
      }
      encryptedBytes = st.data;
      sourceDesc = 'BF1 Fountain Frame';
    } else {
      const resolvedPath = session.sandbox?.resolveForRead
        ? session.sandbox.resolveForRead(rawTarget)
        : path.resolve(rawTarget);
      if (!fs.existsSync(resolvedPath)) {
        push({ role: 'error', text: `Air-gap bundle file not found: ${rawTarget}` });
        return true;
      }
      const fileBytes = new Uint8Array(fs.readFileSync(resolvedPath));
      if (fileBytes[0] === 0x42 && fileBytes[1] === 0x46 && fileBytes[2] === 0x50 && fileBytes[3] === 0x4b) {
        const { header, payloadBytes } = unpackBfPocketContainer(fileBytes);
        if (payloadBytes[0] === 0xbf && payloadBytes[1] === 0x5a && header.oneTimeKeyHex) {
          const destRootDir = path.join(session.cfg.home, 'imported_sessions');
          const unpacked = unpackMultiHarnessSyncArchive(payloadBytes, {
            decryptKey: Buffer.from(header.oneTimeKeyHex, 'hex'),
            destRootDir,
            sanitizer: session.sanitizer,
          });
          push({
            role: 'system',
            text: `✓ Imported .bfpocket Fleet Archive (${unpacked.writtenSessions} sessions, ${unpacked.importedSymbols} @sym tokens) into ${destRootDir}!`,
          });
          return true;
        }
        encryptedBytes = payloadBytes;
        sourceDesc = `.bfpocket (${header.tag || path.basename(resolvedPath)})`;
      } else {
        const asText = Buffer.from(fileBytes).toString('utf8').trim();
        if (asText.startsWith('BF2:')) {
          encryptedBytes = decodeArmoredBundle(asText);
          sourceDesc = `BF2 file (${path.basename(resolvedPath)})`;
        } else {
          encryptedBytes = fileBytes;
          sourceDesc = path.basename(resolvedPath);
        }
      }
    }

    const imp = await importSyncBundle(encryptedBytes, {
      psk,
      homeDir: session.cfg.home,
      vault: session.vault,
      sanitizer: session.sanitizer,
      session,
    });
    push({
      role: 'system',
      text: formatImportedAirgapSummary(imp, sourceDesc),
    });
    return true;
  }

  const awaitPhoneInTui = async (
    srv,
    modeName,
    title,
    { awaitMic = false, micButtonLabel = 'Acoustic Sync' } = {},
  ) => {
    if (!openFountainPane) return { skipped: true };
    if (!awaitMic && srv.clientCount > 0) return { connected: true };
    if (awaitMic && srv.micListeningCount > 0) return { micLive: true };
    const { renderDualQrPair } = await import('./fountain_qr.js');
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

  push({
    role: 'info',
    text: 'Usage: /sync <pickup | dropoff | fountain | ingest <BF2:...|file.bfpocket> | pocket | dsss-tx | css-tx | dsss-rx | css-rx> [--keys] [psk]',
  });
  return true;
}