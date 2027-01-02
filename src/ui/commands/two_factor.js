/**
 * Zero-Friction Sovereign 2FA Slash Commands (`/2fa`, `/totp`, plus `/sip sms`)
 * (`src/ui/commands/two_factor.js`).
 *
 * Unifies:
 *   1. Offline RFC 6238 TOTP Authenticator stored in `vault.enc` (`@vault:totp/<slug>`),
 *      automatically synced to iPhone **Baffle Pocket** via Fountain-QR or Acoustic DSSS!
 *   2. Instant terminal Unicode QR enrollment (`/2fa setup [label]`) — point iPhone camera once.
 *   3. Zero-typing Acoustic 2FA verification (`/2fa verify acoustic`) — tap **🔊 Chirp** next to
 *      any 2FA code on iPhone Baffle Pocket to beam a 24-byte `0xBF2F` HMAC-authenticated code!
 *   4. SIM-Swap-Proof `voip.ms` DID 2FA SMS Catcher (`/2fa sms` / `/sip sms`) — keeps SMS 2FA
 *      off carrier SIM cards and auto-extracts 4–8 digit verification codes.
 */
import os from 'node:os';
import crypto from 'node:crypto';
import {
  generateTotpSecret,
  buildOtpAuthUri,
  parseOtpAuthUri,
  serializeVaultTotpEntry,
  sanitizeTotpSlug,
  computeTotp,
  verifyTotp,
  unpackAcousticTotpPacket,
  formatTotpCodeDisplay,
} from '../../baffle/totp.js';
import { encodeQrMatrix, renderQrUnicodeHalfBlocks } from '../../channels/modem/fountain_qr.js';
import { demodulateDsss, demodulateCss } from '../../channels/modem/dsss_chirp.js';
import { recordPcm16 } from '../../audio/capture.js';
import {
  enableVoipmsDidSms,
  pollVoipmsSmsInbox,
  sendVoipmsSms,
} from '../../channels/voice/voipms_sms.js';
import { ApplianceAuthManager } from '../../appliance/auth.js';

function deriveAcousticPskSha256(pskText) {
  const txt = String(pskText || '').trim();
  if (/^[0-9a-fA-F]{64}$/.test(txt)) {
    return new Uint8Array(Buffer.from(txt, 'hex'));
  }
  return new Uint8Array(
    crypto.createHash('sha256').update(`baffle-modem-psk-v1:${txt}`, 'utf8').digest(),
  );
}

function renderCountdownBar(remainingSec, period = 30, width = 10) {
  const filled = Math.max(1, Math.min(width, Math.round((remainingSec / period) * width)));
  return '█'.repeat(filled) + '░'.repeat(Math.max(0, width - filled));
}

function listTotpSlugsFromVault(vault) {
  if (!vault?.unlocked) return [];
  return vault
    .list()
    .filter((s) => s.startsWith('totp/'))
    .sort();
}

function resolveTotpVaultSlug(vault, query = '') {
  const all = listTotpSlugsFromVault(vault);
  if (!all.length) return null;
  if (!query) {
    return all.find((s) => s === 'totp/baffle') || all[0];
  }
  const clean = sanitizeTotpSlug(query.replace(/^@vault:/, '').replace(/^totp\//, ''));
  const exact = all.find((s) => s === `totp/${clean}`);
  if (exact) return exact;
  return all.find((s) => s.includes(clean)) || null;
}

export async function handleSms2faSubcommand(rest, argStr, deps) {
  const { session, push } = deps;
  const fetchImpl = deps.fetchImpl || fetch;
  const act = (rest[0] || 'poll').toLowerCase();

  if (act === 'simulate') {
    const from = rest[1] || '+14155550199';
    const text = rest.slice(2).join(' ').replace(/^["']|["']$/g, '') || 'G-482910 is your verification code.';
    const { record } = session.smsInbox.ingest(
      {
        from,
        did: session.vault?.unlocked && session.vault.has('sip/callerid') ? session.vault.get('sip/callerid') : '15550109999',
        message: text,
        date: new Date().toISOString(),
      },
      { notify: true },
    );
    push({
      role: 'system',
      text:
        `✓ Simulated inbound 2FA SMS (${record.fromMasked} -> ${record.didMasked}):\n` +
        `  Extracted Code : ${record.primaryCode ? `${record.primaryCode}  [copied to SMS OTP inbox]` : '(no OTP detected)'}\n` +
        `  Scrubbed Text  : ${record.messageScrubbed}`,
    });
    return true;
  }

  if (act === 'inbox' || act === 'list') {
    const items = session.smsInbox.list({ limit: 15 });
    if (!items.length) {
      push({
        role: 'info',
        text:
          'No 2FA SMS messages in local inbox yet.\n' +
          '  · Poll live voip.ms DID texts : /2fa sms poll\n' +
          '  · Enable SMS on voip.ms DID   : /2fa sms enable [10-digit-did]\n' +
          '  · Test extractor locally      : /2fa sms simulate +14155550100 "Your GitHub verification code is 819-204"',
      });
      return true;
    }
    const lines = [
      `SIM-Swap-Proof 2FA SMS Inbox (${items.length} message${items.length === 1 ? '' : 's'}):`,
      '  Code       Sender / Brand          Received              Scrubbed Message',
      '  ─────────  ──────────────────────  ────────────────────  ────────────────',
      ...items.map((m) => {
        const codeCol = (m.primaryCode || '—').padEnd(9);
        const who = (m.senderHint ? `${m.senderHint} (${m.fromMasked})` : m.fromMasked).slice(0, 22).padEnd(22);
        const dt = String(m.date).slice(0, 19).padEnd(20);
        return `  ${codeCol}  ${who}  ${dt}  ${m.messageScrubbed.slice(0, 64)}`;
      }),
    ];
    push({ role: 'system', text: lines.join('\n') });
    return true;
  }

  if (!session.vault.unlocked) {
    push({
      role: 'error',
      text: 'Unlock your vault first (`/vault unlock <pass>`) to access `@vault:voipms/api_user` & `@vault:voipms/api_password`.',
    });
    return true;
  }

  const apiUser = session.vault.has('voipms/api_user') ? session.vault.get('voipms/api_user') : '';
  const apiPassword = session.vault.has('voipms/api_password') ? session.vault.get('voipms/api_password') : '';
  const defaultDid = session.vault.has('sip/callerid') ? session.vault.get('sip/callerid') : '';

  if (!apiUser || !apiPassword) {
    push({
      role: 'error',
      text:
        'Missing `@vault:voipms/api_user` or `@vault:voipms/api_password`.\n' +
        'Run `/sip setup api <voipms_email> <api_password>` (or `/vault set voipms/api_user <email>` and `/vault set voipms/api_password <pass>`).',
    });
    return true;
  }

  if (act === 'enable') {
    const did = rest[1] || defaultDid;
    if (!did) {
      push({ role: 'error', text: 'Usage: /2fa sms enable <10-digit-voipms-did> [optional-webhook-url]' });
      return true;
    }
    const r = await enableVoipmsDidSms({
      apiUser,
      apiPassword,
      did,
      smsUrlCallback: rest[2] || '',
      fetchImpl,
    });
    await session.vault.set('sip/callerid', r.did);
    push({
      role: 'system',
      text: `✓ Enabled SIM-swap-proof inbound/outbound SMS on voip.ms DID ${r.did}${r.webhookEnabled ? ' (instant webhook active)' : ''}!`,
    });
    return true;
  }

  if (act === 'send' || act === 'reply') {
    const dst = rest[1];
    const msg = rest.slice(2).join(' ').trim();
    if (!dst || !msg) {
      push({ role: 'error', text: 'Usage: /2fa sms send <destination-number> <message>' });
      return true;
    }
    if (!defaultDid) {
      push({ role: 'error', text: 'Set your sender DID first (`/vault set sip/callerid <10-digit-did>` or `/2fa sms enable <did>`).' });
      return true;
    }
    const sent = await sendVoipmsSms({
      apiUser,
      apiPassword,
      did: defaultDid,
      dst,
      message: msg,
      fetchImpl,
    });
    push({ role: 'system', text: `✓ Sent SMS reply from DID -> ${sent.dstMasked} (id=${sent.smsId || 'ok'}).` });
    return true;
  }

  // Default: `poll` recent inbound SMS messages from `voip.ms`
  const didFilter = rest[1] || defaultDid || '';
  const polled = await pollVoipmsSmsInbox({
    apiUser,
    apiPassword,
    did: didFilter,
    sanitizer: session.sanitizer,
    fetchImpl,
  });
  session.smsInbox.ingestBatch(polled.messages);
  const items = session.smsInbox.list({ limit: 15 });
  if (!items.length) {
    push({
      role: 'system',
      text: `✓ Polled voip.ms SMS inbox${didFilter ? ` (DID ***${String(didFilter).slice(-4)})` : ''} — 0 recent messages.`,
    });
    return true;
  }
  const lines = [
    `✓ Polled voip.ms 2FA SMS Inbox (${polled.otpCount} verification code${polled.otpCount === 1 ? '' : 's'} extracted across ${items.length} message${items.length === 1 ? '' : 's'}):`,
    '  Code       Sender / Brand          Received              Scrubbed Message',
    '  ─────────  ──────────────────────  ────────────────────  ────────────────',
    ...items.map((m) => {
      const codeCol = (m.primaryCode || '—').padEnd(9);
      const who = (m.senderHint ? `${m.senderHint} (${m.fromMasked})` : m.fromMasked).slice(0, 22).padEnd(22);
      const dt = String(m.date).slice(0, 19).padEnd(20);
      return `  ${codeCol}  ${who}  ${dt}  ${m.messageScrubbed.slice(0, 64)}`;
    }),
  ];
  push({ role: 'system', text: lines.join('\n') });
  return true;
}

export async function handleTwoFactorCommand(cmdLower, rest, argStr, deps) {
  if (cmdLower !== '/2fa' && cmdLower !== '/totp' && cmdLower !== '/otp') {
    return false;
  }

  const { session, push } = deps;
  const recordAudio = deps.recordAudio || recordPcm16;
  const sub = (rest[0] || 'list').toLowerCase();

  if (sub === 'sms' || sub === 'texts' || sub === 'text') {
    return handleSms2faSubcommand(rest.slice(1), argStr.replace(/^\S+\s*/, ''), deps);
  }

  if (sub === 'help') {
    push({
      role: 'system',
      text: [
        'Sovereign Zero-Friction 2FA (Offline iPhone Baffle Pocket TOTP + SIM-Swap-Proof voip.ms SMS):',
        '  /2fa                          list live 6/8-digit TOTP codes + countdowns + recent SMS 2FA codes',
        '  /2fa setup [account]          enroll Baffle 2FA & print terminal QR for iPhone Baffle Pocket camera!',
        '  /2fa add <label> <secret|uri> store any service TOTP seed in @vault:totp/<label> (syncs to iPhone!)',
        '  /2fa code [label]             print live + next-window 30s code for <label>',
        '  /2fa verify <code|acoustic>   verify a 6-digit code OR listen for 1-tap iPhone Acoustic Chirp!',
        '  /2fa sms [poll|enable|send]   SIM-swap-proof voip.ms DID 2FA text-code catcher & OTP extractor',
        '  /2fa remove <label>           delete @vault:totp/<label> (or `/2fa disable` to turn off appliance 2FA)',
      ].join('\n'),
    });
    return true;
  }

  if (sub === 'disable' || sub === 'off') {
    const auth = new ApplianceAuthManager({ home: session.cfg.home });
    if (auth.isTotpEnabled()) auth.disableTotp();
    push({ role: 'system', text: '✓ Disabled step-up TOTP requirement on Baffle Appliance login.' });
    return true;
  }

  if (!session.vault.unlocked) {
    push({
      role: 'error',
      text: 'Vault is locked — run `/vault unlock <passphrase>` first so 2FA seeds stay encrypted in `vault.enc`.',
    });
    return true;
  }

  if (sub === 'setup' || sub === 'enroll') {
    const rigHost = os.hostname() || 'rig';
    const account = rest[1] || `operator@${rigHost}`;
    const generated = generateTotpSecret(20);
    const uri = buildOtpAuthUri({
      secret: generated.base32,
      account,
      issuer: 'Baffle',
      digits: 6,
      period: 30,
      algorithm: 'SHA1',
    });
    await session.vault.set('totp/baffle', uri);

    // If an Appliance passphrase is already claimed in `~/.baffle/appliance_auth.json`, bind step-up 2FA!
    const auth = new ApplianceAuthManager({ home: session.cfg.home });
    let applianceBound = false;
    if (auth.isClaimed()) {
      await auth.enrollTotp({ secret: generated.base32, account, issuer: 'Baffle' });
      applianceBound = true;
    }

    const live = await computeTotp(uri);
    const qr = encodeQrMatrix(uri);
    const qrArt = renderQrUnicodeHalfBlocks(qr, { quiet: 2, ansiHighContrast: true });

    push({
      role: 'system',
      text: [
        `✓ Enrolled Sovereign Baffle 2FA -> @vault:totp/baffle${applianceBound ? ' + Appliance Login Step-Up ACTIVE' : ''}`,
        `  Scan with iPhone Baffle Pocket ("2FA" tab -> Scan QR) or iOS Camera (works 100% offline thereafter!):`,
        '',
        qrArt,
        '',
        `  Live Code Now : ${formatTotpCodeDisplay(live.code)}  (${live.remainingSec}s left · next ${formatTotpCodeDisplay(live.nextCode)})`,
        `  Sync to iPhone: Or run \`/sync pickup\` / \`/sync fountain\` to beam all @vault:totp/* seeds encrypted!`,
      ].join('\n'),
    });
    return true;
  }

  if (sub === 'add' || sub === 'import') {
    let labelArg = rest[1] || '';
    let secretArg = rest.slice(2).join(' ').trim();
    if (/^otpauth:\/\//i.test(labelArg) && !secretArg) {
      secretArg = labelArg;
      labelArg = '';
    }
    if (!secretArg) {
      push({
        role: 'error',
        text: 'Usage: /2fa add <label> <BASE32_SECRET_OR_OTPAUTH_URI>  (or `/2fa add otpauth://totp/...`)',
      });
      return true;
    }
    const parsed = parseOtpAuthUri(secretArg, labelArg || 'account');
    const slug = sanitizeTotpSlug(labelArg || parsed.slug);
    const canonicalUri = serializeVaultTotpEntry(
      {
        ...parsed,
        issuer: parsed.issuer || labelArg || 'Service',
        account: parsed.account || labelArg || slug,
      },
      slug,
    );
    await session.vault.set(`totp/${slug}`, canonicalUri);
    const live = await computeTotp(canonicalUri);
    push({
      role: 'system',
      text:
        `✓ Saved 2FA authenticator @vault:totp/${slug} (${parsed.digits}d · ${parsed.period}s · ${parsed.algorithm})\n` +
        `  Live Code : ${formatTotpCodeDisplay(live.code)}  [${renderCountdownBar(live.remainingSec, live.period)} ${live.remainingSec}s]` +
        (live.remainingSec <= 10 ? ` · next: ${formatTotpCodeDisplay(live.nextCode)}` : ''),
    });
    return true;
  }

  if (sub === 'remove' || sub === 'rm' || sub === 'delete') {
    const target = resolveTotpVaultSlug(session.vault, rest[1] || '');
    if (!target) {
      push({ role: 'error', text: `No @vault:totp/* entry matching "${rest[1] || ''}".` });
      return true;
    }
    await session.vault.delete(target);
    push({ role: 'system', text: `✓ Removed @vault:${target} from vault.` });
    return true;
  }

  if (sub === 'code' || sub === 'get') {
    const target = resolveTotpVaultSlug(session.vault, rest[1] || '');
    if (!target) {
      push({ role: 'error', text: 'No TOTP seeds in vault yet — run `/2fa setup` or `/2fa add <label> <secret>`.' });
      return true;
    }
    const uri = session.vault.get(target);
    const parsed = parseOtpAuthUri(uri, target.slice(5));
    const live = await computeTotp(uri);
    push({
      role: 'system',
      text:
        `🔐 ${parsed.label} (@vault:${target}):\n` +
        `  Current : ${formatTotpCodeDisplay(live.code)}  [${renderCountdownBar(live.remainingSec, live.period)} ${live.remainingSec}s]\n` +
        `  Next    : ${formatTotpCodeDisplay(live.nextCode)}`,
    });
    return true;
  }

  if (sub === 'verify' || sub === 'check') {
    const modeOrCode = (rest[1] || '').toLowerCase();
    const targetSlug = resolveTotpVaultSlug(session.vault, rest[2] || 'baffle');
    if (!targetSlug) {
      push({ role: 'error', text: 'Enroll a 2FA seed first with `/2fa setup` or `/2fa add <label> <secret>`.' });
      return true;
    }
    const uri = session.vault.get(targetSlug);

    if (modeOrCode === 'acoustic' || modeOrCode === 'chirp' || modeOrCode === 'air') {
      const pskText = session.vault.has('sync/psk') ? session.vault.get('sync/psk') : 'baffle-pocket-sync';
      const pskBytes = deriveAcousticPskSha256(pskText);
      push({
        role: 'system',
        text: `🎤 Listening 4.5s for iPhone Baffle Pocket Acoustic 2FA Chirp (tap 🔊 Chirp on your iPhone 2FA card now)…`,
      });
      const rec = await recordAudio({ durationMs: 4500, durationSec: 4.5, sampleRate: 16000 });
      const pcm16 = rec?.pcm instanceof Int16Array ? rec.pcm : rec;
      const actualRate = rec?.sampleRate || 16000;

      let decoded = null;
      let transport = 'DSSS';
      try {
        decoded = demodulateDsss(pcm16, { psk: pskText, sampleRate: actualRate });
      } catch {
        try {
          decoded = demodulateDsss(pcm16, { psk: pskBytes, sampleRate: actualRate });
        } catch {
          try {
            decoded = demodulateCss(pcm16, { sampleRate: actualRate });
            transport = 'CSS';
          } catch {
            decoded = null;
          }
        }
      }
      if (!decoded?.payload) {
        push({ role: 'error', text: '✗ No Acoustic 2FA chirp detected — hold iPhone speaker within 40 cm of mic and retry.' });
        return true;
      }
      const pkt = await unpackAcousticTotpPacket(decoded.payload, { pskBytes });
      const check = await verifyTotp(uri, pkt.code, { window: 1 });
      if (!check.ok) {
        push({ role: 'error', text: `✗ Acoustic ${transport} packet received, but TOTP code did not match @vault:${targetSlug}.` });
        return true;
      }
      push({
        role: 'system',
        text: `✓ Acoustic 2FA VERIFIED over ${transport} (${formatTotpCodeDisplay(pkt.code)} matched @vault:${targetSlug}, offset=${check.offset} step)!`,
      });
      return true;
    }

    if (!modeOrCode) {
      push({ role: 'error', text: 'Usage: /2fa verify <6-digit-code | acoustic> [label]' });
      return true;
    }
    const check = await verifyTotp(uri, modeOrCode, { window: 1 });
    push({
      role: check.ok ? 'system' : 'error',
      text: check.ok
        ? `✓ 2FA code VERIFIED for @vault:${targetSlug} (step=${check.step}, offset=${check.offset}).`
        : `✗ Invalid or expired 2FA code for @vault:${targetSlug} (${check.reason}).`,
    });
    return true;
  }

  // Default: `/2fa` or `/2fa list` — show all live TOTP codes + recent SMS OTPs in one glance!
  const slugs = listTotpSlugsFromVault(session.vault);
  const smsOtps = session.smsInbox?.list({ onlyOtp: true, limit: 5 }) || [];

  if (!slugs.length && !smsOtps.length) {
    push({
      role: 'info',
      text: [
        'No 2FA seeds or SMS codes yet. Quick start:',
        '  1. Enroll iPhone Baffle Pocket 2FA (prints QR) : /2fa setup',
        '  2. Import any service TOTP (GitHub, AWS, etc.) : /2fa add github <BASE32_OR_OTPAUTH_URI>',
        '  3. Poll SIM-swap-proof voip.ms DID 2FA texts   : /2fa sms poll',
      ].join('\n'),
    });
    return true;
  }

  const lines = [];
  if (slugs.length) {
    lines.push(`🔐 Live TOTP Authenticator (${slugs.length} vault seed${slugs.length === 1 ? '' : 's'} — syncs offline to iPhone Baffle Pocket):`);
    for (const s of slugs) {
      const uri = session.vault.get(s);
      try {
        const parsed = parseOtpAuthUri(uri, s.slice(5));
        const live = await computeTotp(uri);
        const bar = renderCountdownBar(live.remainingSec, live.period, 8);
        const nextHint = live.remainingSec <= 10 ? `  (next → ${formatTotpCodeDisplay(live.nextCode)})` : '';
        lines.push(
          `  ${s.slice(5).padEnd(18)}  ${formatTotpCodeDisplay(live.code).padEnd(10)}  [${bar} ${String(live.remainingSec).padStart(2)}s]  ${parsed.label}${nextHint}`,
        );
      } catch {
        lines.push(`  ${s.slice(5).padEnd(18)}  (invalid TOTP seed in @vault:${s})`);
      }
    }
  }

  if (smsOtps.length) {
    if (lines.length) lines.push('');
    lines.push(`📲 Recent SIM-Swap-Proof 2FA SMS Codes (/2fa sms):`);
    for (const m of smsOtps) {
      const brand = (m.senderHint || m.fromMasked).slice(0, 18).padEnd(18);
      lines.push(`  ${brand}  ${String(m.primaryCode).padEnd(10)}  ${m.messageScrubbed.slice(0, 56)}`);
    }
  }

  push({ role: 'system', text: lines.join('\n') });
  return true;
}