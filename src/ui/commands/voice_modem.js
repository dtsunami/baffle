/**
 * `/sip`, `/maneuver`, `/mail`, `/rendezvous` & `/modem` Slash Commands (`src/ui/commands/voice_modem.js`).
 *
 * Super-clean Adversarial VoIP / SIP / Asterisk (`orata`) UX:
 *   - 1-step `voip.ms` sub-account + fastest POP + carrier cell-forward provisioning (`/sip setup`)
 *   - Non-clobbering Asterisk 22 (`pjsip.baffle.conf` + `extensions.baffle.conf` + `baffle-sip-notify.sh`) generator
 *   - Pre-answer blocklist, allowlist, VIP caller books & DTMF/AI call screening
 *   - All notifications & screened calls forwarded to operator cell phone (`ntfy`, webhook, SIP `302`/`REFER`)
 *   - Full thread log viewer (`/sip threads`, `/sip log <id>`, `/sip pane`) & live Baffle Agent attachment (`/sip attach <id>`)
 */
import fs from 'node:fs';
import path from 'node:path';
import dgram from 'node:dgram';
import { autoProvisionVoipms, rankVoipmsPops } from '../../channels/voice/voipms_onboarding.js';
import {
  checkSipInstallReadiness,
  setupCellForwardingFlow,
  generateAsteriskAdversarialBundle,
} from '../../channels/voice/install_wizard.js';
import { SCREENING_MODES } from '../../channels/voice/switchboard.js';
import { SrtpP2pVoiceChannel } from '../../channels/voice/sip_srtp_p2p.js';
import { verifyDomainMailDns } from '../../channels/email/statutory.js';
import { listAudioDevices, playPcm16 } from '../../audio/devices.js';
import { recordPcm16 } from '../../audio/capture.js';
import { packModemFrame } from '../../channels/modem/frame.js';
import { modulateFrame } from '../../channels/modem/dsp_wasm.js';
import { modulateDsss, modulateCss } from '../../channels/modem/dsss_chirp.js';
import { generateX25519Keypair } from '../../vault/secretbox.js';
import {
  discoverStunEndpoint,
  packRendezvousTicket,
  unpackRendezvousTicket,
  modulateVoicedFormantFsk,
  demodulateVoicedFormantFsk,
  completeRendezvousCrypto,
} from '../../channels/modem/rendezvous.js';

function formatSipDashboard(session) {
  const v = session.voice.status();
  const sb = session.switchboard;
  const cfg = sb ? sb.publicConfig() : {};
  const books = sb ? sb.listBooks() : { vip: [], allowlist: [], blocklist: [] };
  const threads = sb ? sb.listThreads({ limit: 6 }) : [];
  const readiness = checkSipInstallReadiness({ vault: session.vault, switchboard: sb });

  const lines = [
    `Adversarial SIP Switchboard & Cell-Phone Forwarder (${readiness.completedCount}/${readiness.totalCount} setup checks ready)`,
    `  Trunk / Mode   : ${v.mode}${v.registered ? ` · REGISTERED @ ${v.server} (${v.username})` : ' · idle (ephemeral)'}${v.call ? ` · CALL ${v.call.state.toUpperCase()} (${v.call.destination || v.call.callId})` : ''}`,
    `  Shield Policy  : ${cfg.screeningMode || 'gate-then-forward'} (${books.vip.length} VIP · ${books.allowlist.length} allowlist · ${books.blocklist.length} pre-answer blocked)`,
    `  Cell Forward   : ${cfg.cellForwardEnabled && cfg.cellNumberMasked ? `ENABLED → ${cfg.cellNumberMasked}` : 'not configured (`/sip forward <10-digit-cell>`)'}`,
    `  Push Alerts    : ${cfg.ntfyEnabled ? `ntfy (${cfg.ntfyServer})` : cfg.webhookUrl ? `webhook (${cfg.webhookUrl})` : 'not set (`/sip notify ntfy <private-topic>`)'}`,
    `  Asterisk Bridge: ${cfg.asteriskHost || '127.0.0.1'}:${cfg.asteriskAudioSocketPort || 9092} (\`/sip asterisk\` to listen, \`/sip setup asterisk\` for configs)`,
  ];

  if (threads.length > 0) {
    lines.push('', '  Recent Call & Notification Threads (`/sip log <id>` or `/sip attach <id> [goal]`):');
    for (const t of threads) {
      const flag = t.forwardedToCell ? '📲cell' : t.agentAttached ? `🤖${t.agentState}` : t.status;
      lines.push(
        `    ${t.id.padEnd(18)}  ${String(flag).padEnd(14)}  ${String(t.subject || t.remote).slice(0, 38).padEnd(38)}  (${t.eventCount} ev)`,
      );
    }
  } else {
    lines.push('', '  Threads: none yet — run `/sip simulate +14155550142 "Acme Billing"` to test the shield & forwarding flow!');
  }

  lines.push(
    '',
    '  Quick Commands: `/sip pane` (TUI GUI) · `/sip check` (install wizard) · `/sip setup` · `/sip forward <cell>` · `baffle --port 45960` (/sip.html web GUI)',
  );
  return lines.join('\n');
}

export async function handleVoiceModemCommand(cmdLower, rest, argStr, deps) {
  const { session, push } = deps;
  const playAudio = deps.playAudio || playPcm16;
  const recordAudio = deps.recordAudio || recordPcm16;

  switch (cmdLower) {
    case '/sip': {
      const sub = (rest[0] || 'status').toLowerCase();

      if (sub === 'pane' || sub === 'ui' || sub === 'gui') {
        if (deps.openSipPane) {
          deps.openSipPane();
          return true;
        }
        push({ role: 'system', text: formatSipDashboard(session) });
        return true;
      }

      if (sub === 'status') {
        push({ role: 'system', text: formatSipDashboard(session) });
        return true;
      }

      if (sub === 'sms' || sub === '2fa' || sub === 'otp') {
        const { handleSms2faSubcommand } = await import('./two_factor.js');
        return handleSms2faSubcommand(rest.slice(1), argStr.replace(/^sms\s*/i, ''), deps);
      }

      if (sub === 'ip' || sub === 'ddns') {
        const { detectPublicIpv4, DynamicDnsUpdater } = await import('../../appliance/ddns.js');
        const ddns = new DynamicDnsUpdater({ home: session.home, vault: session.vault });
        const act = sub === 'ip' ? 'ip' : (rest[1] || 'status').toLowerCase();

        if (act === 'ip' || act === 'status') {
          const pubIp = await detectPublicIpv4();
          const st = ddns.publicStatus();
          push({
            role: 'system',
            text: [
              `Public IPv4 & Dynamic DNS Status:`,
              `  Outbound Public IPv4 : ${pubIp || '(offline / undetectable)'}`,
              `  voip.ms Whitelist Tip: Paste ${pubIp || 'your IPv4'} (or 0.0.0.0 during 1-time setup) in voip.ms -> Main Menu -> SOAP and REST/JSON API -> Enable IP Address.`,
              `                         (Note: 24/7 SIP calling uses sub-account digest auth — NO IP whitelist or DDNS needed for calls!)`,
              `  WireGuard DDNS Sync  : ${st.enabled ? `ACTIVE (${st.provider} -> ${st.domain}, lastIp=${st.lastIp || 'pending'})` : 'OFF'}`,
              `  Configure DDNS       : /sip ddns duckdns <subdomain> <token>  |  /sip ddns cloudflare <fqdn> <zoneId> <apiToken>  |  /sip ddns off`,
            ].join('\n'),
          });
          return true;
        }
        if (act === 'duckdns' && rest[2] && rest[3]) {
          const r = await ddns.configure({ enabled: true, provider: 'duckdns', domain: rest[2], token: rest[3] });
          ddns.stop();
          push({
            role: r.ok ? 'system' : 'error',
            text: r.ok
              ? `✓ DuckDNS synced (${rest[2].replace(/\.duckdns\.org$/i, '')}.duckdns.org -> ${r.ip}). Saved to ddns.json / vault.enc!`
              : `DuckDNS sync failed: ${r.error}`,
          });
          return true;
        }
        if (act === 'cloudflare' && rest[2] && rest[3] && rest[4]) {
          const r = await ddns.configure({
            enabled: true,
            provider: 'cloudflare',
            domain: rest[2],
            zoneId: rest[3],
            token: rest[4],
          });
          ddns.stop();
          push({
            role: r.ok ? 'system' : 'error',
            text: r.ok
              ? `✓ Cloudflare DNS A-record synced (${rest[2]} -> ${r.ip}).`
              : `Cloudflare DDNS failed: ${r.error}`,
          });
          return true;
        }
        if (act === 'off' || act === 'disable') {
          await ddns.configure({ enabled: false });
          push({ role: 'system', text: '✓ Disabled Dynamic DNS updater.' });
          return true;
        }
      }

      if (sub === 'check' || sub === 'wizard' || sub === 'doctor') {
        const rep = checkSipInstallReadiness({ vault: session.vault, switchboard: session.switchboard });
        const lines = [
          `SIP & Cell-Forward Install Readiness (${rep.completedCount}/${rep.totalCount} complete):`,
          ...rep.steps.map(
            (s) =>
              `  ${s.ok ? '✓' : '!'} ${s.title.padEnd(44)} ${s.detail}` +
              (!s.ok && s.cmd ? `\n      → ${s.cmd}` : ''),
          ),
        ];
        push({ role: 'system', text: lines.join('\n') });
        return true;
      }

      if (sub === 'setup') {
        const mode = (rest[1] || '').toLowerCase();

        // Non-clobbering Asterisk 22 (`orata`) + AudioSocket + Cell-Forward bundle generator
        if (mode === 'asterisk' || mode === 'orata') {
          let outDir = '';
          let cellNumber = session.switchboard?.getResolvedCellNumber() || '14155550199';
          let pop = session.vault?.unlocked && session.vault.has('sip/server') ? session.vault.get('sip/server') : 'newyork1.voip.ms';
          let subAccount = session.vault?.unlocked && session.vault.has('sip/username') ? session.vault.get('sip/username') : '123456_baffle';
          let ntfyTopic = 'CHANGE_ME_PRIVATE_TOPIC';

          for (let i = 2; i < rest.length; i++) {
            if (rest[i] === '--out' && rest[i + 1]) outDir = rest[++i];
            else if (rest[i] === '--cell' && rest[i + 1]) cellNumber = rest[++i];
            else if (rest[i] === '--pop' && rest[i + 1]) pop = rest[++i];
            else if (rest[i] === '--sub' && rest[i + 1]) subAccount = rest[++i];
            else if (rest[i] === '--ntfy' && rest[i + 1]) ntfyTopic = rest[++i];
          }

          const bundle = generateAsteriskAdversarialBundle({
            pop,
            subAccount,
            cellNumber,
            ntfyTopic,
            screeningMode: session.switchboard?.config.screeningMode || 'gate-then-forward',
          });

          if (outDir) {
            const targetAbs = session.sandbox.resolveForWrite(outDir);
            fs.mkdirSync(targetAbs, { recursive: true });
            for (const [fname, content] of Object.entries(bundle.files)) {
              fs.writeFileSync(path.join(targetAbs, fname), content, {
                mode: fname.endsWith('.sh') ? 0o755 : 0o640,
              });
            }
            push({
              role: 'system',
              text:
                `✓ Wrote non-clobbering Adversarial Asterisk 22 + Cell-Forward bundle to ${session.sandbox.rel(targetAbs)}:\n` +
                Object.keys(bundle.files).map((f) => `    · ${f}`).join('\n') +
                `\n  Deploy on Debian 13 / Raspberry Pi (orata): scp files to Pi and run \`./install-baffle-asterisk.sh\`.`,
            });
            return true;
          }

          push({
            role: 'system',
            text:
              `Generated Adversarial Asterisk 22 Bundle (POP=${bundle.summary.pop}, Cell=${bundle.summary.cellForward}, AudioSocket=${bundle.summary.audioSocket}):\n` +
              `Pass \`--out ./asterisk-baffle\` to write all 4 files to disk (or download in \`/sip.html\`):\n` +
              `  · pjsip.baffle.conf       (POP set across all 4 stanzas, WireGuard/LAN transport)\n` +
              `  · extensions.baffle.conf  (Pre-answer blocklist -> VIP/Allow -> Gate/AI Screen -> Cell Forward)\n` +
              `  · baffle-sip-notify.sh    (Never-blocking GUI thread + ntfy mobile push bridge)\n` +
              `  · install-baffle-asterisk.sh (Safe #tryinclude installer — never overwrites live secrets!)`,
          });
          return true;
        }

        if (!session.vault.unlocked) {
          push({ role: 'error', text: 'Unlock your vault first (`/vault unlock <pass>`) so SIP credentials are stored encrypted!' });
          return true;
        }
        if (mode === 'api' && rest[2] && rest[3]) {
          push({ role: 'system', text: 'Probing fastest voip.ms POP & provisioning hardened sub-account…' });
          const res = await autoProvisionVoipms({ apiUser: rest[2], apiPassword: rest[3], routeDid: true });
          await session.vault.set('sip/server', res.pop);
          await session.vault.set('sip/username', res.subUsername);
          await session.vault.set('sip/password', res.password);
          await session.vault.set('voipms/api_user', rest[2]);
          await session.vault.set('voipms/api_password', rest[3]);
          if (res.primaryDid) await session.vault.set('sip/callerid', res.primaryDid);
          await session.switchboard?.updateConfig({
            carrierChecklist: {
              internationalLocked: true,
              subAccountIsolated: true,
              noPortForward: true,
            },
          });
          let cellMsg = '';
          if (rest[4]) {
            const cf = await setupCellForwardingFlow({
              switchboard: session.switchboard,
              vault: session.vault,
              cellNumber: rest[4],
              voipmsApiUser: rest[2],
              voipmsApiPassword: rest[3],
              did: res.primaryDid || '',
            });
            cellMsg = ` · Cell failover & shield forwarding → ${cf.maskedCell}`;
          }
          push({
            role: 'system',
            text: `✓ Provisioned ${res.subUsername} @ ${res.pop} (${res.popRttMs ?? '?'}ms RTT, International LOCKED, balance $${res.balance})${cellMsg}. Saved to vault.enc!`,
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
          push({ role: 'system', text: `✓ Saved @vault:sip/* using fastest POP ${best}. Run \`/sip forward <your-cell>\`, \`/sip listen\`, or \`/sip call 4443\`!` });
          return true;
        }
        push({
          role: 'info',
          text: [
            'Adversarial SIP & Asterisk Install Flows:',
            '  1. 1-Step Automated voip.ms + Cell Failover:',
            '       /sip setup api <voipms_email> <api_password> [+14155550199]',
            '  2. Existing SIP Sub-Account + Fastest POP Probe:',
            '       /sip setup direct <123456_sub> <sub_password> [pop.voip.ms]',
            '  3. Asterisk 22 / orata Pi Drop-In Config Bundle + Installer:',
            '       /sip setup asterisk --out ./asterisk-baffle --cell +14155550199 --ntfy <private-topic>',
            '  4. Interactive Checklist & Web GUI:',
            '       /sip check   ·   /sip pane   ·   baffle --port 45960 (open /sip.html)',
          ].join('\n'),
        });
        return true;
      }

      if (sub === 'forward') {
        const arg1 = (rest[1] || '').toLowerCase();
        if (!arg1) {
          const cfg = session.switchboard.publicConfig();
          push({
            role: 'info',
            text:
              `Cell Forwarding: ${cfg.cellForwardEnabled && cfg.cellNumberMasked ? `ON → ${cfg.cellNumberMasked}` : 'OFF'}\n` +
              `Usage: /sip forward <+1XXXXXXXXXX>   (configure operator cell number)\n` +
              `       /sip forward call             (transfer active SIP call to cell now)\n` +
              `       /sip forward off              (pause cell forwarding)`,
          });
          return true;
        }
        if (arg1 === 'off' || arg1 === 'disable') {
          await session.switchboard.updateConfig({ cellForwardEnabled: false });
          push({ role: 'system', text: '✓ Paused cell-phone call forwarding (threads & logs still recorded).' });
          return true;
        }
        if (arg1 === 'call' || arg1 === 'now') {
          const r = await session.voice.forwardToCell(rest[2] || '');
          push({ role: 'system', text: `✓ Transferred active call ${r.callId} to cell phone (${r.method}).` });
          return true;
        }
        const cf = await setupCellForwardingFlow({
          switchboard: session.switchboard,
          vault: session.vault,
          cellNumber: rest[1],
          screeningMode: rest[2] && SCREENING_MODES.includes(rest[2]) ? rest[2] : session.switchboard.config.screeningMode,
        });
        push({
          role: 'system',
          text: `✓ Adversarial SIP Shield forwarding active → ${cf.maskedCell} (policy: ${cf.screeningMode}${session.vault.unlocked ? ', encrypted in @vault:sip/cell_forward' : ''}).`,
        });
        return true;
      }

      if (sub === 'screen' || sub === 'policy') {
        const mode = (rest[1] || '').toLowerCase();
        if (!SCREENING_MODES.includes(mode)) {
          push({
            role: 'info',
            text: `Current screening policy: ${session.switchboard.config.screeningMode}\nOptions: ${SCREENING_MODES.join(' | ')}`,
          });
          return true;
        }
        await session.switchboard.updateConfig({ screeningMode: mode });
        push({ role: 'system', text: `✓ Adversarial inbound screening policy set to "${mode}".` });
        return true;
      }

      if (sub === 'notify') {
        const kind = (rest[1] || '').toLowerCase();
        if (kind === 'ntfy' && rest[2]) {
          await session.switchboard.updateConfig({
            ntfyTopic: rest[2],
            ntfyServer: rest[3] || 'https://ntfy.sh',
            ntfyEnabled: true,
          });
          push({
            role: 'system',
            text: `✓ Mobile ntfy push enabled (${rest[3] || 'https://ntfy.sh'}). Install the ntfy app on your phone and subscribe to your private topic!`,
          });
          return true;
        }
        if (kind === 'webhook' && rest[2]) {
          await session.switchboard.updateConfig({ webhookUrl: rest[2] });
          push({ role: 'system', text: `✓ Notification webhook configured.` });
          return true;
        }
        if (kind === 'off') {
          await session.switchboard.updateConfig({ ntfyEnabled: false, webhookUrl: '' });
          push({ role: 'system', text: '✓ Mobile push notifications paused.' });
          return true;
        }
        if (kind === 'test') {
          const msg = argStr.replace(/^notify\s+test\s*/i, '').trim() || 'Test alert from Baffle Adversarial SIP Switchboard';
          const thr = session.switchboard.createThread({
            kind: 'notification',
            remote: 'baffle-self-test',
            callerName: 'Baffle Switchboard',
            subject: 'Push & Cell-Forward Self-Test',
            source: 'cli-test',
            status: 'notified',
          });
          const res = await session.switchboard.notifyAndForward(thr.id, {
            event: 'self-test',
            title: '🛡️ Baffle Switchboard Test',
            message: msg,
          });
          push({
            role: 'system',
            text: `✓ Created notification thread ${thr.id} (cellForward=${res.forwarded ? res.cellTargetMasked : 'off'}, deliveries=${res.deliveries.length}).`,
          });
          return true;
        }
        push({
          role: 'info',
          text: 'Usage:\n  /sip notify ntfy <private-topic> [https://ntfy.sh]\n  /sip notify webhook <https://...>\n  /sip notify test [message]\n  /sip notify off',
        });
        return true;
      }

      if (sub === 'book' || sub === 'books' || sub === 'block' || sub === 'allow' || sub === 'vip') {
        if (sub === 'books' || (sub === 'book' && !rest[1])) {
          const b = session.switchboard.listBooks();
          const fmt = (arr, tag) =>
            arr.length ? arr.map((e) => `    [${tag}] ${e.number} — ${e.name || e.label || ''}`).join('\n') : `    [${tag}] (none)`;
          push({
            role: 'system',
            text: ['Caller Books:', fmt(b.vip, 'VIP'), fmt(b.allowlist, 'ALLOW'), fmt(b.blocklist, 'BLOCK')].join('\n'),
          });
          return true;
        }
        const actionWord = sub === 'book' ? (rest[1] || '').toLowerCase() : sub;
        const num = sub === 'book' ? rest[2] : rest[1];
        const label = (sub === 'book' ? rest.slice(3) : rest.slice(2)).join(' ');
        if (!num) {
          push({ role: 'error', text: 'Usage: /sip book <block|allow|vip|del> <number> [name/label]' });
          return true;
        }
        if (actionWord === 'del' || actionWord === 'remove') {
          for (const bk of ['blocklist', 'allowlist', 'vip']) {
            session.switchboard.updateBook(bk, num, {}, 'remove');
          }
          push({ role: 'system', text: `✓ Removed ${num} from caller books.` });
          return true;
        }
        const targetBook =
          actionWord.startsWith('block') ? 'blocklist' : actionWord === 'vip' ? 'vip' : 'allowlist';
        const r = session.switchboard.updateBook(targetBook, num, { name: label, label });
        push({ role: 'system', text: `✓ Added ${r.key} to ${targetBook}${label ? ` ("${label}")` : ''}.` });
        return true;
      }

      if (sub === 'threads') {
        const lim = Math.max(1, Math.min(50, parseInt(rest[1], 10) || 20));
        const list = session.switchboard.listThreads({ limit: lim });
        if (!list.length) {
          push({ role: 'info', text: 'No SIP or notification threads yet.' });
          return true;
        }
        const lines = [
          `Switchboard Threads (${list.length}):`,
          '  Thread ID           Kind              Status               Subject / Caller                    Agent',
          '  ──────────────────  ────────────────  ───────────────────  ──────────────────────────────────  ─────────',
          ...list.map((t) => {
            const ag = t.agentAttached ? `🤖 ${t.agentState}` : '-';
            return `  ${t.id.padEnd(18)}  ${String(t.kind).padEnd(16)}  ${String(t.status).padEnd(19)}  ${String(t.subject || t.remote).slice(0, 34).padEnd(34)}  ${ag}`;
          }),
          '',
          'Inspect log: `/sip log <threadId>` · Attach Baffle Agent: `/sip attach <threadId> [goal]`',
        ];
        push({ role: 'system', text: lines.join('\n') });
        return true;
      }

      if (sub === 'log' || sub === 'view' || sub === 'thread') {
        const tid = rest[1];
        if (!tid) {
          push({ role: 'error', text: 'Usage: /sip log <threadId>' });
          return true;
        }
        const thr = session.switchboard.getThread(tid);
        if (!thr) {
          push({ role: 'error', text: `Thread "${tid}" not found.` });
          return true;
        }
        const lines = [
          `Thread ${thr.id} — ${thr.kind} · ${thr.remote} (${thr.callerName || 'unknown'})`,
          `  Status: ${thr.status} (${thr.disposition}) · Cell Forwarded: ${thr.forwardedToCell ? 'YES' : 'no'} · Agent: ${thr.agentAttached ? `${thr.agentState} (${thr.agentGoal || ''})` : 'not attached'}`,
          '',
          ...(thr.events || []).map(
            (e) => `  #${String(e.seq).padStart(2)}  ${e.ts}  [${e.type}]  ${e.detail || e.title || ''}`,
          ),
        ];
        push({ role: 'system', text: lines.join('\n') });
        return true;
      }

      if (sub === 'attach') {
        const tid = rest[1];
        if (!tid) {
          push({ role: 'error', text: 'Usage: /sip attach <threadId> [custom instructions...]' });
          return true;
        }
        const goal = argStr.replace(/^attach\s+\S+\s*/i, '').trim();
        push({ role: 'system', text: `🤖 Attaching Baffle Agent to thread ${tid}…` });
        await session.switchboard.attachAgentToThread(tid, {
          session,
          goal,
          awaitCompletion: true,
        });
        push({ role: 'system', text: `✓ Baffle Agent finished processing thread ${tid} (run \`/sip log ${tid}\` to review).` });
        return true;
      }

      if (sub === 'simulate') {
        const from = rest[1] || '+14155550142';
        const callerName = rest.slice(2).join(' ').replace(/^["']|["']$/g, '') || 'Simulated Caller';
        const verdict = await session.switchboard.evaluateInboundCall({
          from,
          callerName,
          dtmfDigit: rest.includes('--press1') ? '1' : undefined,
          source: 'simulated',
        });
        push({
          role: 'system',
          text:
            `✓ Simulated inbound call from ${from} (${callerName}) → action="${verdict.action}"` +
            (verdict.challenge ? ` (${verdict.challenge})` : '') +
            ` · thread=${verdict.threadId}` +
            (verdict.forwardToCell ? ` · forwarded to ${verdict.cellTarget}` : ''),
        });
        return true;
      }

      if (sub === 'hardening') {
        if ((rest[1] || '').toLowerCase() === 'confirm-all') {
          await session.switchboard.updateConfig({
            carrierChecklist: {
              spendingCapSet: true,
              internationalLocked: true,
              subAccountIsolated: true,
              ipWhitelisted: true,
              noPortForward: true,
            },
          });
          push({ role: 'system', text: '✓ Confirmed all 5 carrier toll-fraud safeguards.' });
          return true;
        }
        const cfg = session.switchboard.publicConfig();
        push({
          role: 'system',
          text:
            `5-Point Carrier Hardening Checklist:\n` +
            Object.entries(cfg.carrierChecklist || {})
              .map(([k, v]) => `  ${v ? '✓' : '!'} ${k}`)
              .join('\n') +
            `\nConfirm after verifying in voip.ms portal: \`/sip hardening confirm-all\``,
        });
        return true;
      }

      if (sub === 'asterisk') {
        const host = rest[1] || session.switchboard.config.asteriskHost || '127.0.0.1';
        const port = rest[2] ? Number(rest[2]) : session.switchboard.config.asteriskAudioSocketPort || 9092;
        const addr = await session.voice.startAsteriskBridge({ host, port });
        push({
          role: 'system',
          text: `✓ Asterisk 22 AudioSocket bridge listening on ${addr.address}:${addr.port} (ready for \`orata\` / \`extensions.baffle.conf\`).`,
        });
        return true;
      }

      if (sub === 'listen') {
        const r = await session.voice.listenInbound();
        push({ role: 'system', text: `✓ Ephemeral SIP REGISTERED @ ${r.server} (inbound calls screened by Adversarial Shield; auto-unregisters on exit)` });
        return true;
      }
      if (sub === 'call') {
        const dest = rest[1];
        if (!dest) {
          push({ role: 'error', text: 'Usage: /sip call <number | 4443>' });
          return true;
        }
        const r = await session.voice.call(dest);
        push({
          role: 'system',
          text: `✓ Connected call ${r.callId} -> ${dest}${r.threadId ? ` (thread ${r.threadId})` : ''}${r.cachedDtmfSent ? ` · replayed cached IVR "${r.cachedDtmfSent}"` : ''}`,
        });
        return true;
      }
      if (sub === 'say') {
        const txt = argStr.replace(/^say\s+/i, '');
        const r = session.voice.say(txt);
        push({ role: 'system', text: `✓ Spoke (${r.durationMs}ms)` });
        return true;
      }
      if (sub === 'dtmf') {
        const r = session.voice.dtmf(rest[1] || '', { cacheForIntent: rest[2] || '' });
        push({ role: 'system', text: `✓ Sent RFC 2833 DTMF (${r.sentDigits ?? r.sent ?? 0} digits)` });
        return true;
      }
      if (sub === 'takeover') {
        const withMic = rest.includes('--mic') || rest.includes('mic');
        const r = session.voice.setTakeover(!session.voice.operatorTakeover, { micUplink: withMic });
        push({
          role: 'system',
          text: `✓ Local headset audio takeover: ${r.takeover ? 'ON' : 'OFF'}${r.micUplink ? ' (full-duplex mic uplink ON)' : ''}`,
        });
        return true;
      }
      if (sub === 'hangup') {
        await session.voice.hangup();
        push({ role: 'system', text: '✓ Call hung up.' });
        return true;
      }
      push({ role: 'system', text: formatSipDashboard(session) });
      return true;
    }

    case '/maneuver': {
      const sub = (rest[0] || 'list').toLowerCase();
      if (sub === 'list') {
        const catalog = session.maneuvers.listCatalog();
        const lines = [
          `Available Anti-Friction Maneuvers (${catalog.length}):`,
          ...catalog.map(
            (m) =>
              `  · ${m.maneuver.padEnd(24)} strategies=[${(m.strategies || []).join(' → ')}] · spend=$${m.mandate?.spend_authority ?? 0}`,
          ),
          '',
          'Start a maneuver: /maneuver run <id> <vendor_or_number> <proof_of_relationship>',
        ];
        push({ role: 'system', text: lines.join('\n') });
        return true;
      }
      if (sub === 'runs') {
        const runs = session.maneuvers.listRuns();
        push({
          role: 'system',
          text: runs.length
            ? runs.map((r) => `  ${r.runId}  [${r.state}]  ${r.maneuverId} → ${r.target} (thread ${r.threadId || 'n/a'})`).join('\n')
            : 'No maneuver runs recorded yet.',
        });
        return true;
      }
      if (sub === 'run') {
        const maneuverId = rest[1];
        const target = rest[2];
        const proof = rest.slice(3).join(' ');
        if (!maneuverId || !target || !proof) {
          push({ role: 'error', text: 'Usage: /maneuver run <maneuver-id> <vendor_or_number> <proof_of_relationship>' });
          return true;
        }
        const doc = await session.maneuvers.startRun({
          maneuverId,
          target,
          proofOfRelationship: proof,
        });
        push({
          role: 'system',
          text: `✓ Started maneuver ${doc.runId} (${maneuverId} → ${doc.target}) · thread=${doc.threadId} · receipt=${String(doc.receiptHash || '').slice(0, 12)}…\n  Attach Baffle Agent now with: \`/sip attach ${doc.threadId}\``,
        });
        return true;
      }
      push({ role: 'info', text: 'Usage: /maneuver <list | runs | run <id> <target> <proof>>' });
      return true;
    }

    case '/mail': {
      const sub = (rest[0] || 'status').toLowerCase();
      if (sub === 'dns' && rest[1]) {
        const rep = await verifyDomainMailDns(rest[1], { dkimSelector: rest[2] || '' });
        const lines = [
          `Statutory Email DNS Deliverability Check (${rep.domain}) — ${rep.ready ? '✓ READY' : '! INCOMPLETE'}`,
          ...Object.entries(rep.checks).map(([k, c]) => `  ${c.ok ? '✓' : '✗'} ${k.toUpperCase().padEnd(6)} ${c.detail}`),
        ];
        push({ role: 'system', text: lines.join('\n') });
        return true;
      }
      if (sub === 'poll') {
        const r = await session.email.pollReplies();
        push({ role: 'system', text: `✓ Polled catch-all inbox: ${r.matchedCount} statutory reply match(es) (${r.polled} messages scanned).` });
        return true;
      }
      if (sub === 'complaint' && rest[1]) {
        const pkg = session.email.buildComplaintPackage(rest[1]);
        push({ role: 'system', text: JSON.stringify(pkg, null, 2) });
        return true;
      }
      const dl = await session.email.evaluateDeadlines();
      push({
        role: 'system',
        text: dl.records.length
          ? [
              `Statutory Correspondence Deadlines (${dl.total} tracked, ${dl.overdueRunTags.length} overdue):`,
              ...dl.records.map(
                (r) =>
                  `  ${r.runTag}  [${r.state.padEnd(12)}]  ${r.statute.padEnd(15)}  ${r.vendorName}  due ${r.dueAt.slice(0, 10)}  (thread ${r.threadId || '-'})`,
              ),
            ].join('\n')
          : 'No statutory email threads yet. Configure `@vault:mail/*` or verify domain DNS via `/mail dns <your-domain>`.',
      });
      return true;
    }

    case '/rendezvous': {
      const sub = (rest[0] || 'status').toLowerCase();
      const psk =
        rest[1] ||
        (session.vault.has('modem/psk_default') ? session.vault.get('modem/psk_default') : 'baffle-cell-upgrade');

      if (sub === 'close') {
        session.srtpChannel?.close();
        session.srtpChannel = null;
        session.p2pSession?.close();
        session.p2pSession = null;
        push({ role: 'system', text: '✓ Closed P2P encrypted SRTP rendezvous session.' });
        return true;
      }
      if (sub === 'verify-sas' && session.srtpChannel) {
        const v = await session.srtpChannel.markSasVerified();
        push({ role: 'system', text: `✓ Marked 2-word SAS "${v.sas}" verified with peer!` });
        return true;
      }
      if (sub === 'relay') {
        const ep = rest[1] || '';
        if (!ep) {
          push({
            role: 'info',
            text: `CGNAT zero-knowledge UDP relay: ${process.env.BAFFLE_P2P_RELAY || 'none (direct STUN hole-punch only)'}\nUsage: /rendezvous relay <host:port | off>`,
          });
          return true;
        }
        if (ep.toLowerCase() === 'off' || ep.toLowerCase() === 'none') {
          delete process.env.BAFFLE_P2P_RELAY;
          push({ role: 'system', text: '✓ Disabled CGNAT UDP relay fallback (direct P2P only).' });
        } else {
          process.env.BAFFLE_P2P_RELAY = ep;
          push({ role: 'system', text: `✓ Configured zero-knowledge CGNAT UDP relay fallback: ${ep}` });
        }
        return true;
      }
      if (sub === 'status') {
        push({
          role: 'system',
          text: session.p2pSession
            ? `Active P2P Encrypted SRTP Line -> ${session.p2pSession.peerIp}:${session.p2pSession.peerPort}${session.p2pSession.viaRelay ? ' [via CGNAT relay]' : ''} · SAS: ${session.p2pSession.sas}` +
              (session.srtpChannel ? ` (verified=${session.srtpChannel.sasVerified}, codec=${session.srtpChannel.codec})` : '')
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
          await playAudio(chirp.pcm, { sampleRate: 16000 });
          push({ role: 'system', text: 'Listening 5s for buddy reply chirp…' });
          const rec = await recordAudio({ durationMs: 5000, sampleRate: 16000 });
          const peerRaw = demodulateVoicedFormantFsk(rec.pcm, { sampleRate: rec.sampleRate });
          const peerTicket = unpackRendezvousTicket(peerRaw, { psk });
          const p2p = await completeRendezvousCrypto({ ownKeypair: ownKp, peerTicket, isInitiator: true });
          session.p2pSession = p2p;
          session.srtpChannel = new SrtpP2pVoiceChannel({ p2pSession: p2p });
          await p2p.punchNat({ timeoutMs: 4000 });
          push({
            role: 'system',
            text: `✓ ENCRYPTED P2P SRTP LINE LIVE (${peerTicket.ip}:${peerTicket.port}) · Verify SAS: "${p2p.sas}" — Hang Up Cell Call Now!`,
          });
        } else {
          push({ role: 'system', text: '[Rendezvous Responder] Listening 5s on speakerphone for Initiator chirp…' });
          const rec = await recordAudio({ durationMs: 5000, sampleRate: 16000 });
          const peerRaw = demodulateVoicedFormantFsk(rec.pcm, { sampleRate: rec.sampleRate });
          const peerTicket = unpackRendezvousTicket(peerRaw, { psk });
          await new Promise((r) => setTimeout(r, 400));
          push({ role: 'system', text: `Verified Initiator MAC! Chirping ${chirp.durationMs}ms reply into speakerphone…` });
          await playAudio(chirp.pcm, { sampleRate: 16000 });
          const p2p = await completeRendezvousCrypto({ ownKeypair: ownKp, peerTicket, isInitiator: false });
          session.p2pSession = p2p;
          session.srtpChannel = new SrtpP2pVoiceChannel({ p2pSession: p2p });
          await p2p.punchNat({ timeoutMs: 4000 });
          push({
            role: 'system',
            text: `✓ ENCRYPTED P2P SRTP LINE LIVE (${peerTicket.ip}:${peerTicket.port}) · Verify SAS: "${p2p.sas}" — Hang Up Cell Call Now!`,
          });
        }
        return true;
      }
      push({ role: 'info', text: 'Usage: /rendezvous <init | join | verify-sas | status | close> [psk]' });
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
        await playAudio(mod.pcm, { sampleRate: mod.sampleRate });
        push({ role: 'system', text: `✓ Sent ${frame.length}B encrypted frame via ${profile} (${mod.durationMs}ms)` });
        return true;
      }
      push({ role: 'info', text: 'Usage: /modem <devices | test | send <dsss|css|acoustic-fsk|pstn-qpsk|bt-bpsk> <message>>' });
      return true;
    }

    default:
      return false;
  }
}