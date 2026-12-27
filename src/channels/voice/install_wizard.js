/**
 * Adversarial SIP / `voip.ms` / Asterisk 22 (`orata`) Install Flows, Cell-Forward Provisioner &
 * Non-Clobbering Config Synthesizer (`src/channels/voice/install_wizard.js`).
 *
 * Gives operators two super-clean deployment paths:
 *   - Path 1 (Zero-PBX Direct `voip.ms` + Carrier Cell Forward):
 *       1-command sub-account creation, fastest UDP `:5060` POP selection, carrier-level cell
 *       forwarding (`voip.ms` `setForwarding` + failover routing), and `ntfy` mobile push alerts.
 *   - Path 2 (Adversarial Asterisk 22 / `orata` Pi Appliance + `AudioSocket` `:9092` + Cell Forward):
 *       Synthesizes reviewed, non-clobbering Asterisk 22 configs (`pjsip.baffle.conf`,
 *       `extensions.baffle.conf`), a never-blocking `baffle-sip-notify.sh` webhook/ntfy script,
 *       and a Debian 13 / Raspberry Pi OS ARM64 setup helper (`install-baffle-asterisk.sh`).
 */
import { callVoipmsApi, rankVoipmsPops, VOIPMS_POPS } from './voipms_onboarding.js';
import { validateDialDestination } from '../../harness/policy.js';
import { hasBinary } from '../../audio/devices.js';
import { detectLocalSttBinary } from './tts_stt.js';

/**
 * Inspect local + vault readiness for SIP, Asterisk bridge, audio/TTS/STT, cell forwarding, and notifications.
 */
export function checkSipInstallReadiness({ vault = null, switchboard = null } = {}) {
  const vaultUnlocked = Boolean(vault?.unlocked);
  const hasSipCreds =
    vaultUnlocked && vault.has('sip/server') && vault.has('sip/username') && vault.has('sip/password');
  const hasCellVault = vaultUnlocked && vault.has('sip/cell_forward');
  const sbCfg = switchboard?.publicConfig() || {};

  const ffmpeg = hasBinary('ffmpeg');
  const ffplay = hasBinary('ffplay');
  const ttsBin =
    process.platform === 'win32'
      ? 'System.Speech (PowerShell)'
      : process.platform === 'darwin' && hasBinary('say', { args: ['-v', '?'] })
        ? 'say (macOS)'
        : hasBinary('espeak-ng')
          ? 'espeak-ng'
          : null;
  const sttBin = detectLocalSttBinary();

  const steps = [
    {
      id: 'vault',
      ok: vaultUnlocked,
      title: 'Argon2id Vault Unlocked',
      detail: vaultUnlocked
        ? 'vault.enc unlocked in RAM'
        : 'Locked — run `/vault unlock <passphrase>` so SIP & cell secrets stay encrypted at rest',
      cmd: '/vault unlock <passphrase>',
    },
    {
      id: 'sip_trunk',
      ok: hasSipCreds,
      title: 'Hardened SIP Sub-Account (@vault:sip/*)',
      detail: hasSipCreds
        ? `${vault.get('sip/username')} @ ${vault.get('sip/server')}`
        : 'Not provisioned — run `/sip setup api <email> <apiPass>` or use the GUI Setup Wizard',
      cmd: '/sip setup api <voipms_email> <api_password>',
    },
    {
      id: 'cell_forward',
      ok: Boolean(sbCfg.cellForwardEnabled && (hasCellVault || sbCfg.cellConfigured)),
      title: 'Adversarial Shield → Cell-Phone Forwarding',
      detail:
        sbCfg.cellForwardEnabled && sbCfg.cellNumberMasked
          ? `Active (${sbCfg.screeningMode}) → ${sbCfg.cellNumberMasked}`
          : 'Not set — run `/sip forward <10-digit-cell>` so screened calls & alerts forward to your phone',
      cmd: '/sip forward +14155550199',
    },
    {
      id: 'notifications',
      ok: Boolean(sbCfg.ntfyEnabled && sbCfg.ntfyTopic) || Boolean(sbCfg.webhookUrl),
      title: 'Mobile Push Notifications (ntfy / webhook)',
      detail:
        sbCfg.ntfyEnabled && sbCfg.ntfyTopic
          ? `ntfy active (${sbCfg.ntfyServer})`
          : sbCfg.webhookUrl
            ? `Webhook active (${sbCfg.webhookUrl})`
            : 'Optional — run `/sip notify ntfy <private-topic>` for instant cell push logs & 1-tap thread links',
      cmd: '/sip notify ntfy baffle-alerts-<random>',
    },
    {
      id: 'audio_tts',
      ok: Boolean(ffmpeg && ttsBin),
      title: 'Audio Capture, Playback & Local Zero-Leak TTS',
      detail: `ffmpeg=${ffmpeg ? 'yes' : 'no'} · ffplay=${ffplay ? 'yes' : 'no'} · tts=${ttsBin || 'chime-fallback'} · local-stt=${sttBin || 'none'}`,
      cmd: 'baffle doctor --fix',
    },
    {
      id: 'carrier_hardening',
      ok: Boolean(sbCfg.checklistComplete),
      title: '5-Point Carrier Toll-Fraud Checklist',
      detail: sbCfg.checklistComplete
        ? 'All 5 carrier safeguards confirmed'
        : (sbCfg.checklistWarnings || []).join(' · ') || 'Confirm spending cap & international lock in voip.ms portal',
      cmd: '/sip hardening confirm-all',
    },
  ];

  return {
    ready: steps.filter((s) => s.id !== 'notifications').every((s) => s.ok),
    completedCount: steps.filter((s) => s.ok).length,
    totalCount: steps.length,
    steps,
  };
}

/**
 * Configure cell-phone forwarding locally in `AdversarialSwitchboard` + `Vault`, and optionally
 * provision a carrier-level `voip.ms` Call Forwarding entry (`addForwarding`) so DID failover
 * reaches the operator's cell phone even when all local rigs are powered off!
 */
export async function setupCellForwardingFlow({
  switchboard,
  vault = null,
  cellNumber,
  screeningMode = 'gate-then-forward',
  ntfyTopic = '',
  ntfyServer = 'https://ntfy.sh',
  voipmsApiUser = '',
  voipmsApiPassword = '',
  did = '',
  fetchImpl = fetch,
}) {
  const check = validateDialDestination(cellNumber, { nanpOnly: true });
  if (!check.ok) throw new Error(check.reason);

  const tenDigit = check.normalized.slice(1); // voip.ms forwarding expects 10-digit NANP
  const cfg = await switchboard.updateConfig({
    cellNumber: check.normalized,
    cellForwardEnabled: true,
    screeningMode,
    ...(ntfyTopic ? { ntfyTopic, ntfyServer, ntfyEnabled: true } : {}),
  });

  let carrierForwardingId = null;
  if (voipmsApiUser && voipmsApiPassword) {
    const fwdRes = await callVoipmsApi({
      apiUser: voipmsApiUser,
      apiPassword: voipmsApiPassword,
      method: 'addForwarding',
      params: {
        phone_number: tenDigit,
        description: 'baffle-cell-shield-forward',
      },
      fetchImpl,
    });
    carrierForwardingId = fwdRes.forwarding || null;

    if (did && carrierForwardingId && vault?.unlocked && vault.has('sip/username')) {
      const sub = vault.get('sip/username');
      // Route DID to Baffle/Asterisk sub-account primary, with cell-phone failover when unreachable/busy!
      await callVoipmsApi({
        apiUser: voipmsApiUser,
        apiPassword: voipmsApiPassword,
        method: 'setDIDRouting',
        params: {
          did: did.replace(/\D/g, '').replace(/^1(\d{10})$/, '$1'),
          routing: `account:${sub}`,
          failover_unreachable: `fwd:${carrierForwardingId}`,
          failover_busy: `fwd:${carrierForwardingId}`,
          failover_noanswer: `fwd:${carrierForwardingId}`,
        },
        fetchImpl,
      }).catch(() => {});
    }
  }

  return {
    ok: true,
    normalizedCell: check.normalized,
    maskedCell: cfg.cellNumberMasked,
    screeningMode: cfg.screeningMode,
    carrierForwardingId,
    config: cfg,
  };
}

/**
 * Synthesize a complete, non-clobbering Adversarial Asterisk 22 (`orata`-compatible) + Baffle
 * `AudioSocket` + Cell-Phone Forwarding + `ntfy` Push Notification bundle!
 *
 * Follows every lesson documented in `orata/HANDOFF.md` & `countervail/docs/channel-voice.md`:
 *   - Places the chosen `voip.ms` POP in ALL FOUR required `pjsip.conf` stanzas (`aor`, `reg`, `endpoint`, `identify`).
 *   - Never `Answer()`s blocklisted callers.
 *   - Uses `#tryinclude` drop-in files (`/etc/asterisk/pjsip.baffle.conf` & `extensions.baffle.conf`)
 *     so existing `orata` secrets, NAT settings, and handset ring groups are NEVER overwritten!
 *   - Background notifier (`baffle-sip-notify.sh`) always exits `0` under `timeout` so a network
 *     hiccup can never stall call audio or cell-phone forwarding.
 */
export function generateAsteriskAdversarialBundle({
  pop = 'newyork1.voip.ms',
  subAccount = '123456_baffle',
  subPasswordPlaceholder = 'REPLACE_WITH_VAULT_SIP_PASSWORD',
  did = '15550109999',
  cellNumber = '14155550199',
  baffleHost = '127.0.0.1',
  audioSocketPort = 9092,
  monitorPort = 45960,
  screeningMode = 'gate-then-forward',
  ringTimeoutSec = 28,
  ntfyServer = 'https://ntfy.sh',
  ntfyTopic = 'CHANGE_ME_PRIVATE_TOPIC',
} = {}) {
  const cleanPop = String(pop || VOIPMS_POPS[0]).replace(/[^A-Za-z0-9.-]/g, '');
  const cleanSub = String(subAccount || '123456_baffle').replace(/[^A-Za-z0-9_-]/g, '');
  const cleanCell = String(cellNumber || '14155550199').replace(/\D/g, '').replace(/^(\d{10})$/, '1$1');
  const cleanDid = String(did || '').replace(/\D/g, '').replace(/^(\d{10})$/, '1$1');
  const cleanHost = String(baffleHost || '127.0.0.1').replace(/[^A-Za-z0-9.:_-]/g, '');
  const asPort = Number(audioSocketPort) || 9092;
  const monPort = Number(monitorPort) || 45960;
  const useAiScreen = screeningMode === 'ai-screen-then-forward';

  const pjsipConf = [
    '; =====================================================================',
    '; /etc/asterisk/pjsip.baffle.conf — Baffle Adversarial Trunk Drop-In',
    `; Generated for POP: ${cleanPop} (set identically in all 4 PJSIP stanzas)`,
    '; Include safely via: #tryinclude "pjsip.baffle.conf"',
    '; =====================================================================',
    '',
    '[transport-udp]',
    'type=transport',
    'protocol=udp',
    'bind=0.0.0.0:5060',
    'local_net=192.168.0.0/16',
    'local_net=10.0.0.0/8',
    'local_net=100.64.0.0/10 ; WireGuard / Tailscale CGNAT range',
    '',
    '[voipms_baffle_auth]',
    'type=auth',
    'auth_type=userpass',
    `username=${cleanSub}`,
    `password=${subPasswordPlaceholder}`,
    '',
    '[voipms_baffle_aor]',
    'type=aor',
    `contact=sip:${cleanPop}:5060`,
    'qualify_frequency=60',
    '',
    '[voipms_baffle_reg]',
    'type=registration',
    'transport=transport-udp',
    'outbound_auth=voipms_baffle_auth',
    `server_uri=sip:${cleanPop}`,
    `client_uri=sip:${cleanSub}@${cleanPop}`,
    'retry_interval=60',
    'forbidden_retry_interval=600',
    'expiration=180',
    'line=yes',
    'endpoint=voipms_baffle',
    '',
    '[voipms_baffle]',
    'type=endpoint',
    'transport=transport-udp',
    'context=baffle-inbound-shield',
    'disallow=all',
    'allow=ulaw',
    'allow=g722',
    'outbound_auth=voipms_baffle_auth',
    'aors=voipms_baffle_aor',
    `from_user=${cleanSub}`,
    `from_domain=${cleanPop}`,
    ...(cleanDid ? [`callerid="Baffle Shield" <${cleanDid}>`] : []),
    'direct_media=no',
    'rtp_symmetric=yes',
    'force_rport=yes',
    'rewrite_contact=yes',
    'dtmf_mode=rfc4733',
    '',
    '[voipms_baffle_identify]',
    'type=identify',
    'endpoint=voipms_baffle',
    `match=${cleanPop}`,
    '',
  ].join('\n');

  const extensionsConf = [
    '; =====================================================================',
    '; /etc/asterisk/extensions.baffle.conf — Adversarial SIP Shield + Cell Forward',
    '; Include safely via: #tryinclude "extensions.baffle.conf"',
    ';',
    '; Call flow:',
    ';   1. Blocklist check BEFORE Answer() (robocallers get carrier decline, 0 live-line proof)',
    ';   2. VIP / Allowlist check -> immediate notify + cell-phone forward',
    `;   3. Unknown callers -> ${useAiScreen ? 'Baffle AudioSocket AI Screener' : '1-digit Press-1 Robocall Gate'} -> Cell Forward`,
    ';   4. Outbound Baffle Agent queue/errand calls (`[baffle-agent-out]`) -> AudioSocket :9092',
    '; =====================================================================',
    '',
    '[globals]',
    `BAFFLE_CELL_FORWARD=${cleanCell}`,
    `BAFFLE_HOST=${cleanHost}`,
    `BAFFLE_AUDIOSOCKET_PORT=${asPort}`,
    `BAFFLE_MONITOR_URL=http://${cleanHost}:${monPort}`,
    'BAFFLE_NOTIFY=/usr/local/bin/baffle-sip-notify.sh',
    '',
    '[baffle-inbound-shield]',
    'exten => _X.,1,NoOp(BAFFLE SHIELD INBOUND ${CALLERID(num)} / ${CALLERID(name)})',
    ' ; Layer 1: Pre-answer blocklist (deliberately NO Answer() before Hangup!)',
    ' same => n,GotoIf($["${DB(block/${CALLERID(num)})}" = "1"]?blocked)',
    ' same => n,Set(CNAM=${DB(cnam/${CALLERID(num)})})',
    ' same => n,ExecIf($["${CNAM}" = ""]?Set(CNAM=${CALLERID(name)}))',
    ' ; Layer 2: VIP / Owner / Allowlist bypasses robocall gate',
    ' same => n,GotoIf($["${DB(owner/${CALLERID(num)})}" = "1"]?forward-cell)',
    ' same => n,GotoIf($["${DB(allow/${CALLERID(num)})}" = "1"]?forward-cell)',
    '',
    ' ; Layer 3: Adversarial Gate for unknown callers',
    ' same => n,Answer()',
    ' same => n,Wait(0.5)',
    ...(useAiScreen
      ? [
          ' ; Route unknown caller briefly to Baffle AudioSocket AI Screener before forwarding to cell',
          ' same => n,Set(BAFFLE_UUID=${SHELL(cat /proc/sys/kernel/random/uuid | tr -d "\\n")})',
          ' same => n,System(${BAFFLE_NOTIFY} "screening" "${CALLERID(num)}" "${CNAM}" "${BAFFLE_UUID}" >/dev/null 2>&1 &)',
          ' same => n,AudioSocket(${BAFFLE_UUID},${BAFFLE_HOST}:${BAFFLE_AUDIOSOCKET_PORT})',
          ' same => n,Goto(forward-cell)',
        ]
      : [
          ' ; Single-digit Press-1 human verification gate (press 9 to leave voicemail / hangup)',
          ' same => n,Read(BAFFLE_DIGIT,custom/press-one,1,,1,7)',
          ' same => n,GotoIf($["${BAFFLE_DIGIT}" = "1"]?gate-passed)',
          ' same => n,System(${BAFFLE_NOTIFY} "gate-failed" "${CALLERID(num)}" "${CNAM}" "" >/dev/null 2>&1 &)',
          ' same => n,Playback(vm-goodbye)',
          ' same => n,Hangup()',
          ' same => n(gate-passed),Set(DB(allow/${CALLERID(num)})=1)',
        ]),
    '',
    ' ; Layer 4: Fire push/GUI thread log & forward call to user cell phone (preserving caller context!)',
    ' same => n(forward-cell),System(${BAFFLE_NOTIFY} "forwarded" "${CALLERID(num)}" "${CNAM}" "${UNIQUEID}" >/dev/null 2>&1 &)',
    ` same => n,Dial(PJSIP/\${BAFFLE_CELL_FORWARD}@voipms_baffle,${Number(ringTimeoutSec) || 28},g)`,
    ' ; Optional fallback: if cell does not answer, hand off to Baffle Agent AudioSocket or voicemail',
    ' same => n,GotoIf($["${DIALSTATUS}" = "ANSWER"]?done)',
    ' same => n,System(${BAFFLE_NOTIFY} "cell-unanswered" "${CALLERID(num)}" "${CNAM}" "${UNIQUEID}" >/dev/null 2>&1 &)',
    ' same => n(done),Hangup()',
    '',
    ' same => n(blocked),System(${BAFFLE_NOTIFY} "blocked" "${CALLERID(num)}" "${CALLERID(name)}" "" >/dev/null 2>&1 &)',
    ' same => n,Hangup(21) ; SIP 603 Decline without answering',
    '',
    '[baffle-agent-out]',
    '; Outbound queue/retention errands originated by Baffle Agent -> bridged to AudioSocket :9092',
    'exten => _1NXXNXXXXXX,1,NoOp(BAFFLE AGENT OUTBOUND ${EXTEN} RUN=${BAFFLE_RUN})',
    ' same => n,Dial(PJSIP/${EXTEN}@voipms_baffle,60,U(baffle-agent-bridge^${BAFFLE_RUN}))',
    ' same => n,Hangup()',
    '',
    '[baffle-agent-bridge]',
    'exten => s,1,AudioSocket(${ARG1},${BAFFLE_HOST}:${BAFFLE_AUDIOSOCKET_PORT})',
    ' same => n,Return()',
    '',
  ].join('\n');

  const notifyScript = [
    '#!/usr/bin/env bash',
    '# /usr/local/bin/baffle-sip-notify.sh — Non-blocking Asterisk -> Baffle GUI & ntfy Push Bridge',
    '# Always exits 0 (modeled on orata-announce.sh) so notifier errors NEVER disrupt live calls.',
    'set -u',
    'EVENT="${1:-incoming}"',
    'NUM="${2:-unknown}"',
    'NAME="${3:-}"',
    'CALL_ID="${4:-}"',
    '',
    'CONF="/etc/baffle/sip-notify.conf"',
    '[ -r "$CONF" ] && . "$CONF"',
    '',
    `BAFFLE_URL="\${BAFFLE_MONITOR_URL:-http://${cleanHost}:${monPort}}"`,
    `NTFY_SERVER="\${BAFFLE_NTFY_SERVER:-${ntfyServer}}"`,
    `NTFY_TOPIC="\${BAFFLE_NTFY_TOPIC:-${ntfyTopic}}"`,
    '',
    '# 1. Post thread event to Baffle Switchboard GUI (/api/sip/threads)',
    'if command -v curl >/dev/null 2>&1; then',
    '  timeout 4 curl -fsS -X POST "${BAFFLE_URL}/api/sip/threads" \\',
    '    -H "Content-Type: application/json" \\',
    '    -d "{\\"source\\":\\"asterisk\\",\\"event\\":\\"${EVENT}\\",\\"from\\":\\"${NUM}\\",\\"callerName\\":\\"${NAME}\\",\\"callId\\":\\"${CALL_ID}\\"}" >/dev/null 2>&1 || true',
    '',
    '  # 2. Independent direct ntfy push fallback (works even if Baffle desktop session is offline!)',
    '  if [ -n "$NTFY_TOPIC" ] && [ "$NTFY_TOPIC" != "CHANGE_ME_PRIVATE_TOPIC" ] && [ "$EVENT" != "blocked" ]; then',
    '    timeout 4 curl -fsS -X POST "${NTFY_SERVER}/${NTFY_TOPIC}" \\',
    '      -H "Title: Baffle SIP (${EVENT}): ${NAME:-$NUM}" \\',
    '      -H "Tags: telephone_receiver,shield" \\',
    '      -d "Caller ${NUM} (${NAME:-unknown}) -> ${EVENT} (CallID ${CALL_ID:-n/a})" >/dev/null 2>&1 || true',
    '  fi',
    'fi',
    'exit 0',
    '',
  ].join('\n');

  const installerScript = [
    '#!/usr/bin/env bash',
    '# install-baffle-asterisk.sh — Non-Clobbering Debian 13 / Raspberry Pi OS (orata) Setup Helper',
    'set -euo pipefail',
    '',
    'echo "[1/4] Checking audio & notifier prerequisites (curl, jq, ffmpeg, espeak-ng, sox)..."',
    'sudo apt-get update -qq',
    'sudo apt-get install -y --no-install-recommends curl jq ffmpeg espeak-ng sox',
    '',
    'echo "[2/4] Installing /usr/local/bin/baffle-sip-notify.sh & /etc/baffle/sip-notify.conf..."',
    'sudo install -d -m 750 /etc/baffle',
    'sudo install -m 755 ./baffle-sip-notify.sh /usr/local/bin/baffle-sip-notify.sh',
    'if [ ! -f /etc/baffle/sip-notify.conf ]; then',
    '  sudo tee /etc/baffle/sip-notify.conf >/dev/null <<EOF',
    `BAFFLE_MONITOR_URL="http://${cleanHost}:${monPort}"`,
    `BAFFLE_NTFY_SERVER="${ntfyServer}"`,
    `BAFFLE_NTFY_TOPIC="${ntfyTopic}"`,
    'EOF',
    '  sudo chmod 640 /etc/baffle/sip-notify.conf',
    'fi',
    '',
    'echo "[3/4] Staging drop-in Asterisk configs (never overwrites existing pjsip.conf / extensions.conf!)..."',
    'if [ -d /etc/asterisk ]; then',
    '  sudo install -m 640 ./pjsip.baffle.conf /etc/asterisk/pjsip.baffle.conf',
    '  sudo install -m 640 ./extensions.baffle.conf /etc/asterisk/extensions.baffle.conf',
    '  grep -q "pjsip.baffle.conf" /etc/asterisk/pjsip.conf || echo \'#tryinclude "pjsip.baffle.conf"\' | sudo tee -a /etc/asterisk/pjsip.conf >/dev/null',
    '  grep -q "extensions.baffle.conf" /etc/asterisk/extensions.conf || echo \'#tryinclude "extensions.baffle.conf"\' | sudo tee -a /etc/asterisk/extensions.conf >/dev/null',
    '  sudo asterisk -rx "pjsip reload" || true',
    '  sudo asterisk -rx "dialplan reload" || true',
    'else',
    '  echo "  Note: /etc/asterisk not found yet — build Asterisk 22 LTS first (see orata/docs/build-from-source.md)."',
    'fi',
    '',
    `echo "[4/4] Done! Connect Baffle desktop/Pi via SSH tunnel if remote:"`,
    `echo "  ssh -R ${asPort}:127.0.0.1:${asPort} -R ${monPort}:127.0.0.1:${monPort} pi@<orata-host>"`,
    `echo "  baffle --port ${monPort}"`,
    '',
  ].join('\n');

  return {
    summary: {
      pop: cleanPop,
      subAccount: cleanSub,
      cellForward: cleanCell,
      audioSocket: `${cleanHost}:${asPort}`,
      monitorUrl: `http://${cleanHost}:${monPort}/sip.html`,
      screeningMode,
    },
    files: {
      'pjsip.baffle.conf': pjsipConf,
      'extensions.baffle.conf': extensionsConf,
      'baffle-sip-notify.sh': notifyScript,
      'install-baffle-asterisk.sh': installerScript,
    },
  };
}