/**
 * Persistent Non-Ephemeral Pi 4 / Pi 5 Appliance Daemon & 1-Click Onboarding Controller
 * (`src/appliance/daemon.js`).
 *
 * Bridges Baffle's security core with a Pi-hole-simple 24/7 home appliance lifecycle:
 *   1. `activateApplianceOneClick(...)` — Powers the single-screen First-Boot Claim Card:
 *        - Sets unified Web + Argon2id Vault passphrase
 *        - Auto-detects provider & model from the pasted API key (`sk-ant-`, `sk-or-`, `AIza`, `sk-`, `xai-`)
 *        - Configures Adversarial SIP Shield + Cell-Phone Forwarding + auto-minted private `ntfy` push topic
 *        - Optionally auto-provisions hardened `voip.ms` sub-account + fastest POP + DID cell failover
 *   2. `ApprovalQueue` — Captures Tier-1 / Tier-2 escalations & irreversible ops so the human can
 *      approve or decline in **1 tap** from their phone (`app.html`) instead of needing an open SSH TUI;
 *      applies safe fiduciary timeout defaults (`Silence is never consent` — `decisions.md`).
 *   3. Reboot / Power-Cut Recovery Notification — If the Pi reboots while `ntfy` is configured,
 *      keeps statutory mail & pre-answer caller books active and dispatches a quiet push link so
 *      the owner can tap once to unlock `vault.enc` in RAM.
 */
import crypto from 'node:crypto';
import { EventEmitter } from 'node:events';
import { detectProviderFromApiKey, detectApplianceHardware, detectLanIpv4 } from './hardware.js';
import { ApplianceAuthManager } from './auth.js';
import { setProviderKeyInEnv } from '../session/perf_context.js';
import { autoProvisionVoipms, rankVoipmsPops } from '../channels/voice/voipms_onboarding.js';
import { setupCellForwardingFlow } from '../channels/voice/install_wizard.js';
import { createProviderAdapter } from '../providers/index.js';

/**
 * 1-Tap Phone / Web Approval Queue (`countervail/docs/appliance.md` & `decisions.md`).
 */
export class ApplianceApprovalQueue extends EventEmitter {
  constructor({ switchboard = null, defaultTimeoutMs = 15 * 60 * 1000 } = {}) {
    super();
    this.switchboard = switchboard;
    this.defaultTimeoutMs = defaultTimeoutMs;
    /** @type {Map<string, object>} */
    this.pending = new Map();
    this.history = [];
  }

  /**
   * Queue an irreversible op approval request, fire a mobile push notification, and resolve when
   * the user taps **Approve** or **Decline** in `app.html` (or fire safe deny default on timeout!).
   */
  requestApproval(req, { threadId = null, timeoutMs = this.defaultTimeoutMs } = {}) {
    const id = `apr_${Date.now().toString(36)}_${crypto.randomBytes(2).toString('hex')}`;
    const createdAt = new Date().toISOString();
    const preview = req.hydratedPreview || req.op || {};

    return new Promise((resolve) => {
      const timer = setTimeout(() => {
        this.resolveApproval(id, {
          allow: false,
          reason: 'Timed out waiting for human approval — safe fiduciary default applied (no action taken)',
          by: 'timeout-safe-default',
        });
      }, timeoutMs);
      timer.unref?.();

      const item = {
        id,
        createdAt,
        threadId,
        opName: req.op?.op || 'unknown',
        preview,
        status: 'pending',
        _resolve: resolve,
        _timer: timer,
      };
      this.pending.set(id, item);
      this.emit('updated', this.list());

      if (this.switchboard) {
        void this.switchboard
          .notifyAndForward(threadId, {
            event: 'approval-required',
            title: `⚠️ 1-Tap Approval Needed: ${item.opName}`,
            message: `${JSON.stringify(preview).slice(0, 140)} — open Baffle to Approve or Decline.`,
            priority: 'high',
            skipCellForward: true,
          })
          .catch(() => {});
      }
    });
  }

  resolveApproval(id, { allow = false, reason = '', by = 'operator' } = {}) {
    const item = this.pending.get(id);
    if (!item) return null;
    clearTimeout(item._timer);
    this.pending.delete(id);

    const completed = {
      id: item.id,
      createdAt: item.createdAt,
      resolvedAt: new Date().toISOString(),
      threadId: item.threadId,
      opName: item.opName,
      preview: item.preview,
      status: allow ? 'approved' : 'declined',
      by,
      reason: reason || (allow ? 'approved in Web UI' : 'declined in Web UI'),
    };
    this.history.unshift(completed);
    if (this.history.length > 100) this.history.pop();

    item._resolve({ allow: Boolean(allow), reason: completed.reason });
    this.emit('updated', this.list());
    return completed;
  }

  list() {
    const pending = [...this.pending.values()].map(({ _resolve, _timer, ...pub }) => pub);
    return { pending, recent: this.history.slice(0, 25) };
  }
}

/**
 * Single-call activation handler powering the 1-Screen First-Boot Setup Card (`POST /api/appliance/claim`).
 *
 * Configures:
 *   1. Unified Web UI + Argon2id `vault.enc` passphrase
 *   2. Auto-detected AI Provider & Model from `apiKey`
 *   3. Cell-Phone Forwarding + Adversarial Screening Mode + Private `ntfy` Push Topic
 *   4. Optional 1-step `voip.ms` hardened sub-account + fastest POP + DID cell failover
 */
export async function activateApplianceOneClick({
  auth,
  session,
  switchboard,
  passphrase,
  apiKey,
  cellNumber = '',
  screeningMode = 'gate-then-forward',
  ntfyTopic = '',
  voipmsEmail = '',
  voipmsApiPassword = '',
  sipSubAccount = '',
  sipSubPassword = '',
  sipPop = '',
  fetchImpl = fetch,
}) {
  if (!passphrase || String(passphrase).length < 8) {
    throw new Error('Choose a passphrase of at least 8 characters');
  }

  const detected = apiKey ? detectProviderFromApiKey(apiKey) : null;
  if (apiKey && !detected) {
    throw new Error(
      'Could not recognize API key prefix — expected Anthropic (`sk-ant-...`), OpenRouter (`sk-or-...`), OpenAI (`sk-...`), Gemini (`AIza...`), Grok (`xai-...`), or `ollama`.',
    );
  }

  // Run external `voip.ms` provisioning / POP probe BEFORE writing `appliance_auth.json` so a
  // transient `ip_not_enabled` error lets the user whitelist their IP (or switch to Direct Sub-Account)
  // and retry 1-click activation cleanly!
  let voipProvisioned = null;
  if (sipSubAccount && sipSubPassword) {
    let bestPop = String(sipPop || '').trim();
    let popRttMs = null;
    if (!bestPop) {
      const ranked = await rankVoipmsPops({ timeoutMs: 1200 });
      const winner = ranked.find((r) => r.reachable);
      bestPop = winner ? winner.host : 'newyork1.voip.ms';
      popRttMs = winner?.rttMs ?? null;
    }
    voipProvisioned = {
      mode: 'direct-subaccount',
      subUsername: String(sipSubAccount).trim(),
      password: String(sipSubPassword),
      pop: bestPop,
      popRttMs,
      primaryDid: null,
    };
  } else if (voipmsEmail && voipmsApiPassword) {
    voipProvisioned = await autoProvisionVoipms({
      apiUser: voipmsEmail.trim(),
      apiPassword: voipmsApiPassword,
      routeDid: true,
      fetchImpl,
    });
  }

  // 1. Claim appliance LAN auth & unlock Argon2id `vault.enc` under the SAME passphrase!
  auth.setPassphrase(passphrase, { mustChange: false });
  if (session?.vault) {
    await session.vault.unlock(passphrase);
  }

  // 2. Wire AI provider key into `~/.baffle/.env` (0600), `vault.enc`, and live `BaffleRouter`
  if (detected && session) {
    if (detected.envVar) {
      setProviderKeyInEnv(session, detected.provider, apiKey.trim());
      if (session.vault?.unlocked) {
        await session.vault.set(`provider/${detected.provider}`, apiKey.trim());
      }
    }
    session.cfg.provider = detected.provider;
    session.cfg.model = detected.model;
    session.router.primary = createProviderAdapter({
      provider: detected.provider,
      model: detected.model,
      apiKey: detected.provider === 'ollama' ? 'ollama' : apiKey.trim(),
    });
  }

  // 3. Mint a private random `ntfy` push topic automatically if user didn't type one
  const effectiveNtfyTopic =
    String(ntfyTopic || '').trim() || `baffle-${crypto.randomBytes(6).toString('hex')}`;

  // 4. Persist SIP credentials (from either Direct Sub-Account or REST API provisioning) into `vault.enc`
  if (voipProvisioned) {
    if (session?.vault?.unlocked) {
      await session.vault.set('sip/server', voipProvisioned.pop);
      await session.vault.set('sip/username', voipProvisioned.subUsername);
      await session.vault.set('sip/password', voipProvisioned.password);
      if (voipProvisioned.primaryDid) {
        await session.vault.set('sip/callerid', voipProvisioned.primaryDid);
      }
    }
    await switchboard.updateConfig({
      carrierChecklist: {
        internationalLocked: voipProvisioned.mode !== 'direct-subaccount',
        subAccountIsolated: true,
        noPortForward: true,
      },
    });
  }

  // 5. Cell-phone forwarding + screening shield + ntfy push
  let cellInfo = null;
  if (cellNumber && String(cellNumber).trim()) {
    cellInfo = await setupCellForwardingFlow({
      switchboard,
      vault: session?.vault || null,
      cellNumber: String(cellNumber).trim(),
      screeningMode,
      ntfyTopic: effectiveNtfyTopic,
      voipmsApiUser: voipmsEmail ? voipmsEmail.trim() : '',
      voipmsApiPassword: voipmsApiPassword || '',
      did: voipProvisioned?.primaryDid || '',
      fetchImpl,
    });
  } else {
    await switchboard.updateConfig({
      screeningMode,
      ntfyTopic: effectiveNtfyTopic,
      ntfyEnabled: true,
    });
  }

  // Auto-register SIP inbound line immediately if credentials are ready!
  let sipRegistered = false;
  if (session?.voice && session?.vault?.unlocked && session.vault.has('sip/username')) {
    try {
      await session.voice.listenInbound();
      sipRegistered = true;
    } catch {
      sipRegistered = false;
    }
  }

  const cookie = auth.mintSessionCookie();
  return {
    ok: true,
    cookie,
    provider: detected ? { provider: detected.provider, model: detected.model, label: detected.label } : null,
    cellForward: cellInfo ? cellInfo.maskedCell : null,
    ntfyTopic: effectiveNtfyTopic,
    ntfySubscribeUrl: `https://ntfy.sh/${effectiveNtfyTopic}`,
    voipProvisioned: voipProvisioned
      ? { subUsername: voipProvisioned.subUsername, pop: voipProvisioned.pop, did: voipProvisioned.primaryDid }
      : null,
    sipRegistered,
    lanIp: detectLanIpv4(),
    hardware: detectApplianceHardware(),
  };
}