/**
 * Adversarial VoIP / SIP / Asterisk Switchboard, Cell-Phone Forwarder, Notification Hub &
 * Agent Thread Manager (`src/channels/voice/switchboard.js`).
 *
 * Architecture:
 *   All inbound calls, Asterisk / `orata` events, outbound hold-queue escalations, and statutory
 *   reply alerts flow through this adversarial perimeter BEFORE reaching the operator's cell phone:
 *
 *     PSTN / SIP / Asterisk (`orata`)
 *       ──► 1. Pre-Answer Blocklist (drops robocallers before `Answer()` — zero live-line signal!)
 *       ──► 2. Caller Book & Screening Gate (`vip` / `allowlist` bypass; unknown callers hit
 *              DTMF press-1 challenge or Baffle AI voice screener)
 *       ──► 3. Cell-Phone Forwarding + Multi-Channel Push (`ntfy`, webhook, SSE Switchboard GUI)
 *       ──► 4. Persistent Sentinel-Scrubbed Thread (`~/.baffle/sip/threads/<id>.json`) where the
 *              operator can view full logs OR attach a live `BaffleAgent` to handle the thread!
 */
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { EventEmitter } from 'node:events';
import { validateDialDestination, DEFAULT_MANDATE } from '../../harness/policy.js';
import { IvrTreeCache } from './ivr_hold.js';
import { screenUntrustedInput } from '../../baffle/injection_guard.js';

export const SCREENING_MODES = Object.freeze([
  'gate-then-forward',      // Blocklist -> VIP/Allowlist pass -> Unknown press-1 DTMF gate -> Forward to cell
  'ai-screen-then-forward', // Blocklist -> VIP/Allowlist pass -> Baffle AI asks caller name/reason -> Forward to cell w/ transcript
  'strict-allowlist',       // Blocklist -> Only VIP/Allowlist forwarded to cell; unknown rejected
  'forward-all',            // Blocklist -> Forward all non-blocked calls & notifications to cell
]);

export function normalizePhoneKey(raw) {
  const digits = String(raw || '').replace(/[^\d+]/g, '');
  if (!digits) return '';
  const clean = digits.replace(/^\+/, '');
  if (clean.length === 10) return `1${clean}`;
  return clean;
}

export class AdversarialSwitchboard extends EventEmitter {
  /**
   * @param {{
   *   home: string,
   *   sanitizer?: import('../../baffle/sanitizer.js').SentinelSanitizer|null,
   *   vault?: import('../../vault/secretbox.js').Vault|null,
   *   audit?: import('../../harness/audit.js').AuditChain|null,
   *   fetchImpl?: typeof fetch
   * }} opts
   */
  constructor(opts) {
    super();
    this.home = opts.home;
    this.sanitizer = opts.sanitizer || null;
    this.vault = opts.vault || null;
    this.audit = opts.audit || null;
    this.fetchImpl = opts.fetchImpl || fetch;

    this.baseDir = path.join(this.home, 'sip');
    this.threadsDir = path.join(this.baseDir, 'threads');
    this.configFile = path.join(this.baseDir, 'config.json');
    this.booksFile = path.join(this.baseDir, 'books.json');
    this.ivrCache = new IvrTreeCache({ file: path.join(this.home, 'ivr_cache.json') });

    fs.mkdirSync(this.threadsDir, { recursive: true });

    this.config = this.#loadConfig();
    this.books = this.#loadBooks();
    /** @type {Map<string, object>} */
    this.activeAttachments = new Map();
  }

  #defaultConfig() {
    return {
      screeningMode: 'gate-then-forward',
      cellForwardEnabled: false,
      cellNumberMasked: '',
      cellNumberSentinel: '',
      forwardOnHoldHuman: true,
      forwardOnEscalation: true,
      asteriskHost: '127.0.0.1',
      asteriskAudioSocketPort: 9092,
      asteriskTrunkName: 'voipms',
      ntfyEnabled: false,
      ntfyServer: 'https://ntfy.sh',
      ntfyTopic: '',
      webhookUrl: '',
      carrierChecklist: {
        spendingCapSet: false,
        internationalLocked: false,
        subAccountIsolated: false,
        ipWhitelisted: false,
        noPortForward: true,
      },
      updatedAt: new Date().toISOString(),
    };
  }

  #loadConfig() {
    try {
      if (fs.existsSync(this.configFile)) {
        return { ...this.#defaultConfig(), ...JSON.parse(fs.readFileSync(this.configFile, 'utf8')) };
      }
    } catch {
      /* fallback */
    }
    return this.#defaultConfig();
  }

  #saveConfig() {
    this.config.updatedAt = new Date().toISOString();
    fs.mkdirSync(this.baseDir, { recursive: true });
    const safeDoc = this.sanitizer ? this.sanitizer.scrubValue(this.config) : this.config;
    fs.writeFileSync(this.configFile, JSON.stringify(safeDoc, null, 2) + '\n');
  }

  #defaultBooks() {
    return {
      blocklist: {}, // normalizedNum -> { label, addedAt, hits }
      allowlist: {}, // normalizedNum -> { name, addedAt }
      vip: {},       // normalizedNum -> { name, bypassGate: true, addedAt }
    };
  }

  #loadBooks() {
    try {
      if (fs.existsSync(this.booksFile)) {
        const parsed = JSON.parse(fs.readFileSync(this.booksFile, 'utf8'));
        return {
          blocklist: parsed.blocklist || {},
          allowlist: parsed.allowlist || {},
          vip: parsed.vip || {},
        };
      }
    } catch {
      /* fallback */
    }
    return this.#defaultBooks();
  }

  #saveBooks() {
    fs.mkdirSync(this.baseDir, { recursive: true });
    fs.writeFileSync(this.booksFile, JSON.stringify(this.books, null, 2) + '\n');
  }

  /**
   * Resolve the operator's real cell number in RAM (prefers `@vault:sip/cell_forward`,
   * falls back to in-memory `this.#runtimeCellNumber` when vault isn't unlocked yet).
   */
  #runtimeCellNumber = '';

  getResolvedCellNumber() {
    if (this.vault?.unlocked && this.vault.has('sip/cell_forward')) {
      return this.vault.get('sip/cell_forward');
    }
    return this.#runtimeCellNumber || '';
  }

  /**
   * Update Switchboard configuration (screening mode, cell-phone forward target, `ntfy`, Asterisk, carrier checklist).
   */
  async updateConfig(patch = {}) {
    if (patch.screeningMode !== undefined) {
      if (!SCREENING_MODES.includes(patch.screeningMode)) {
        throw new Error(`Invalid screeningMode "${patch.screeningMode}". Allowed: ${SCREENING_MODES.join(', ')}`);
      }
      this.config.screeningMode = patch.screeningMode;
    }

    if (patch.cellNumber !== undefined) {
      const rawCell = String(patch.cellNumber || '').trim();
      if (!rawCell) {
        this.#runtimeCellNumber = '';
        this.config.cellNumberMasked = '';
        this.config.cellNumberSentinel = '';
        this.config.cellForwardEnabled = false;
      } else {
        const check = validateDialDestination(rawCell, { nanpOnly: true });
        if (!check.ok) {
          throw new Error(`Invalid cell forwarding number: ${check.reason}`);
        }
        const norm = check.normalized; // e.g. 14155550199
        this.#runtimeCellNumber = norm;
        this.config.cellNumberMasked = `+1 (***) ***-${norm.slice(-4)}`;
        this.config.cellNumberSentinel = this.sanitizer ? this.sanitizer.scrub(norm) : `@sym:CELL_${norm.slice(-4)}`;
        if (this.vault?.unlocked) {
          await this.vault.set('sip/cell_forward', norm);
        }
        if (patch.cellForwardEnabled === undefined) {
          this.config.cellForwardEnabled = true;
        }
      }
    }

    if (patch.cellForwardEnabled !== undefined) {
      this.config.cellForwardEnabled = Boolean(patch.cellForwardEnabled);
    }
    if (patch.forwardOnHoldHuman !== undefined) {
      this.config.forwardOnHoldHuman = Boolean(patch.forwardOnHoldHuman);
    }
    if (patch.forwardOnEscalation !== undefined) {
      this.config.forwardOnEscalation = Boolean(patch.forwardOnEscalation);
    }
    if (patch.asteriskHost !== undefined) {
      this.config.asteriskHost = String(patch.asteriskHost || '127.0.0.1').trim();
    }
    if (patch.asteriskAudioSocketPort !== undefined) {
      const p = Number(patch.asteriskAudioSocketPort);
      if (Number.isInteger(p) && p > 0 && p <= 65535) this.config.asteriskAudioSocketPort = p;
    }
    if (patch.asteriskTrunkName !== undefined) {
      this.config.asteriskTrunkName = String(patch.asteriskTrunkName || 'voipms').replace(/[^A-Za-z0-9_-]/g, '');
    }
    if (patch.ntfyEnabled !== undefined) {
      this.config.ntfyEnabled = Boolean(patch.ntfyEnabled);
    }
    if (patch.ntfyServer !== undefined) {
      this.config.ntfyServer = String(patch.ntfyServer || 'https://ntfy.sh').replace(/\/+$/, '');
    }
    if (patch.ntfyTopic !== undefined) {
      const topic = String(patch.ntfyTopic || '').trim();
      if (this.vault?.unlocked && topic) {
        await this.vault.set('sip/ntfy_topic', topic);
        this.config.ntfyTopic = '@vault:sip/ntfy_topic';
      } else {
        this.config.ntfyTopic = topic;
      }
      if (topic && patch.ntfyEnabled === undefined) this.config.ntfyEnabled = true;
    }
    if (patch.webhookUrl !== undefined) {
      this.config.webhookUrl = String(patch.webhookUrl || '').trim();
    }
    if (patch.carrierChecklist && typeof patch.carrierChecklist === 'object') {
      this.config.carrierChecklist = {
        ...this.config.carrierChecklist,
        ...Object.fromEntries(
          Object.entries(patch.carrierChecklist).map(([k, v]) => [k, Boolean(v)]),
        ),
      };
    }

    this.#saveConfig();
    this.audit?.append('sip.config.updated', {
      screeningMode: this.config.screeningMode,
      cellForwardEnabled: this.config.cellForwardEnabled,
      ntfyEnabled: this.config.ntfyEnabled,
    });
    this.#emitLive('sip_config_updated', { config: this.publicConfig() });
    return this.publicConfig();
  }

  publicConfig() {
    const checklist = this.config.carrierChecklist || {};
    const checklistWarnings = [];
    if (!checklist.spendingCapSet) checklistWarnings.push('voip.ms portal spending cap not yet confirmed');
    if (!checklist.internationalLocked) checklistWarnings.push('international dialing lock not yet confirmed');
    if (!checklist.subAccountIsolated) checklistWarnings.push('sub-account isolation not yet confirmed');
    return {
      ...this.config,
      cellConfigured: Boolean(this.getResolvedCellNumber() || this.config.cellNumberMasked),
      checklistComplete: checklistWarnings.length === 0,
      checklistWarnings,
    };
  }

  // ── Caller Books (`blocklist`, `allowlist`, `vip`) ─────────────────────────

  updateBook(book, number, meta = {}, action = 'add') {
    if (!['blocklist', 'allowlist', 'vip'].includes(book)) {
      throw new Error(`Unknown caller book "${book}" (expected blocklist | allowlist | vip)`);
    }
    const key = normalizePhoneKey(number);
    if (!key) throw new Error('Phone number required');

    if (action === 'remove' || action === 'del' || action === 'delete') {
      const existed = Boolean(this.books[book][key]);
      delete this.books[book][key];
      this.#saveBooks();
      this.#emitLive('sip_book_updated', { book, action: 'remove', key });
      return { ok: true, book, key, removed: existed };
    }

    // Adding to allowlist/vip removes from blocklist and vice versa
    if (book === 'blocklist') {
      delete this.books.allowlist[key];
      delete this.books.vip[key];
      this.books.blocklist[key] = {
        label: String(meta.label || meta.name || 'Blocked caller').slice(0, 80),
        addedAt: new Date().toISOString(),
        hits: this.books.blocklist[key]?.hits || 0,
      };
    } else {
      delete this.books.blocklist[key];
      this.books[book][key] = {
        name: String(meta.name || meta.label || 'Known contact').slice(0, 80),
        addedAt: new Date().toISOString(),
      };
    }
    this.#saveBooks();
    this.audit?.append(`sip.book.${book}`, { action: 'add', number: this.#scrub(key) });
    this.#emitLive('sip_book_updated', { book, action: 'add', key, entry: this.books[book][key] });
    return { ok: true, book, key, entry: this.books[book][key] };
  }

  listBooks() {
    return {
      blocklist: Object.entries(this.books.blocklist).map(([number, v]) => ({ number, ...v })),
      allowlist: Object.entries(this.books.allowlist).map(([number, v]) => ({ number, ...v })),
      vip: Object.entries(this.books.vip).map(([number, v]) => ({ number, ...v })),
    };
  }

  // ── Adversarial Inbound Screening & Cell Forwarding ────────────────────────

  /**
   * Evaluate an incoming call through Baffle's adversarial shield (`orata` + `countervail` rules),
   * create/update its persistent Thread, and trigger cell forwarding + push notifications when cleared.
   *
   * @param {{
   *   from: string,
   *   callerName?: string,
   *   did?: string,
   *   callId?: string,
   *   dtmfDigit?: string,
   *   screeningTranscript?: string,
   *   source?: 'sip-direct'|'asterisk'|'webhook'|'simulated'
   * }} callEv
   */
  async evaluateInboundCall(callEv) {
    const key = normalizePhoneKey(callEv.from);
    const callerName = String(callEv.callerName || '').trim();
    const source = callEv.source || 'sip-direct';

    // 1. Pre-Answer Blocklist (hang up BEFORE Answer() — never confirm line is live!)
    if (key && this.books.blocklist[key]) {
      this.books.blocklist[key].hits = (this.books.blocklist[key].hits || 0) + 1;
      this.#saveBooks();
      const thread = this.createThread({
        kind: 'inbound-call',
        remote: key || callEv.from,
        callerName: this.books.blocklist[key].label || callerName || 'Blocked Number',
        source,
        callId: callEv.callId,
        status: 'blocked',
        disposition: 'rejected-pre-answer',
      });
      this.appendThreadEvent(thread.id, {
        type: 'shield.blocked',
        detail: 'Matched blocklist — declined pre-answer (SIP 603 / Hangup without Answer())',
      });
      return {
        action: 'reject-pre-answer',
        reason: 'blocklist',
        forwardToCell: false,
        threadId: thread.id,
        thread: this.getThread(thread.id),
      };
    }

    // 2. VIP / Owner or Allowlist -> immediate cell forward + rich push notification
    const vipEntry = key ? this.books.vip[key] : null;
    const allowEntry = key ? this.books.allowlist[key] : null;
    const resolvedName = vipEntry?.name || allowEntry?.name || callerName || 'Unknown Caller';

    if (vipEntry || allowEntry || this.config.screeningMode === 'forward-all') {
      const tier = vipEntry ? 'vip' : allowEntry ? 'allowlist' : 'forward-all';
      const thread = this.createThread({
        kind: 'inbound-call',
        remote: key || callEv.from,
        callerName: resolvedName,
        source,
        callId: callEv.callId,
        status: this.config.cellForwardEnabled ? 'forwarded-to-cell' : 'ringing',
        disposition: `passed-${tier}`,
      });
      this.appendThreadEvent(thread.id, {
        type: 'shield.passed',
        detail: `Cleared adversarial shield (${tier}: ${resolvedName})`,
      });
      const fwd = await this.notifyAndForward(thread.id, {
        event: 'incoming-call',
        title: `📞 Call: ${resolvedName}`,
        message: `Cleared ${tier} shield (${key || callEv.from})${this.config.cellForwardEnabled ? ` → forwarding to cell ${this.config.cellNumberMasked}` : ''}`,
        priority: vipEntry ? 'high' : 'default',
      });
      return {
        action: this.config.cellForwardEnabled ? 'forward-to-cell' : 'ring-local',
        tier,
        forwardToCell: Boolean(fwd.forwarded),
        cellTarget: fwd.cellTargetMasked,
        threadId: thread.id,
        thread: this.getThread(thread.id),
      };
    }

    // 3. Strict allowlist mode rejects all unknown callers cleanly
    if (this.config.screeningMode === 'strict-allowlist') {
      const thread = this.createThread({
        kind: 'inbound-call',
        remote: key || callEv.from,
        callerName: resolvedName,
        source,
        callId: callEv.callId,
        status: 'rejected',
        disposition: 'strict-unknown-rejected',
      });
      this.appendThreadEvent(thread.id, {
        type: 'shield.strict-reject',
        detail: 'Unknown caller rejected under strict-allowlist policy',
      });
      return {
        action: 'reject',
        reason: 'strict-allowlist',
        forwardToCell: false,
        threadId: thread.id,
        thread: this.getThread(thread.id),
      };
    }

    // 4. Gate / AI-Screening mode for unknown callers!
    const passedDtmf = callEv.dtmfDigit === '1';
    const hasAiReason = Boolean(callEv.screeningTranscript && callEv.screeningTranscript.trim().length > 2);

    if (!passedDtmf && !hasAiReason) {
      const challengeKind =
        this.config.screeningMode === 'ai-screen-then-forward' ? 'ai-voice-screen' : 'dtmf-press-1';
      const thread = this.createThread({
        kind: 'inbound-call',
        remote: key || callEv.from,
        callerName: resolvedName,
        source,
        callId: callEv.callId,
        status: 'screening',
        disposition: `awaiting-${challengeKind}`,
      });
      this.appendThreadEvent(thread.id, {
        type: 'shield.challenge',
        challenge: challengeKind,
        detail:
          challengeKind === 'ai-voice-screen'
            ? 'Answered by Baffle AI Screener — asking caller to state name & purpose before ringing cell'
            : 'Challenged unknown caller with press-1 robocall DTMF gate',
      });
      return {
        action: 'challenge',
        challenge: challengeKind,
        promptText:
          challengeKind === 'ai-voice-screen'
            ? 'Automated screening assistant. Please state your name and reason for calling, and I will connect you.'
            : 'To reach the account holder, please press 1.',
        forwardToCell: false,
        threadId: thread.id,
        thread: this.getThread(thread.id),
      };
    }

    // Caller passed the DTMF or AI screening gate -> self-allowlist (if DTMF 1) & forward to cell with transcript!
    if (passedDtmf && key) {
      this.updateBook('allowlist', key, { name: callerName || 'Verified Human (Pressed 1)' }, 'add');
    }
    const screenedNote = callEv.screeningTranscript
      ? screenUntrustedInput(this.#scrub(callEv.screeningTranscript), { source: 'call-screener' }).sanitizedText
      : 'Pressed 1 on human DTMF gate';

    const thread = this.createThread({
      kind: 'inbound-call',
      remote: key || callEv.from,
      callerName: resolvedName,
      source,
      callId: callEv.callId,
      status: this.config.cellForwardEnabled ? 'forwarded-to-cell' : 'screened-ready',
      disposition: passedDtmf ? 'passed-dtmf-gate' : 'passed-ai-screen',
    });
    this.appendThreadEvent(thread.id, {
      type: 'shield.screened',
      detail: `Caller passed screening: ${screenedNote}`,
    });

    const fwd = await this.notifyAndForward(thread.id, {
      event: 'screened-call-forward',
      title: `🛡️ Screened Call: ${resolvedName}`,
      message: `${screenedNote}${this.config.cellForwardEnabled ? ` → forwarding to ${this.config.cellNumberMasked}` : ''}`,
      priority: 'high',
    });

    return {
      action: this.config.cellForwardEnabled ? 'forward-to-cell' : 'ring-local',
      forwardToCell: Boolean(fwd.forwarded),
      cellTarget: fwd.cellTargetMasked,
      screeningSummary: screenedNote,
      threadId: thread.id,
      thread: this.getThread(thread.id),
    };
  }

  /**
   * Dispatch push notifications (`ntfy`, webhook, live SSE GUI) AND mark/trigger cell-phone forwarding.
   */
  async notifyAndForward(
    threadId,
    {
      event = 'notification',
      title,
      message,
      priority = 'default',
      skipCellForward = false,
      ntfyTopicOverride = '',
      cellRealOverride = '',
    } = {},
  ) {
    const cellReal = cellRealOverride || this.getResolvedCellNumber();
    const shouldForward = Boolean(this.config.cellForwardEnabled && (cellReal || this.config.cellNumberMasked) && !skipCellForward);
    const deliveries = [];

    // 1. `ntfy` mobile push (delivers straight to iOS/Android ntfy app even off-LAN!)
    const ntfyTopic =
      ntfyTopicOverride ||
      (this.config.ntfyTopic === '@vault:sip/ntfy_topic'
        ? (this.vault?.unlocked && this.vault.has('sip/ntfy_topic') ? this.vault.get('sip/ntfy_topic') : '')
        : this.config.ntfyTopic);

    if (this.config.ntfyEnabled && ntfyTopic) {
      const url = `${this.config.ntfyServer}/${encodeURIComponent(ntfyTopic)}`;
      try {
        const res = await this.fetchImpl(url, {
          method: 'POST',
          headers: {
            Title: this.#scrub(title || 'Baffle SIP Shield'),
            Priority: priority,
            Tags: 'telephone_receiver,shield',
            ...(threadId ? { 'X-Baffle-Thread': threadId } : {}),
          },
          body: this.#scrub(message || event),
          signal: AbortSignal.timeout(6000),
        });
        deliveries.push({ channel: 'ntfy', ok: res.ok, status: res.status });
      } catch (err) {
        deliveries.push({ channel: 'ntfy', ok: false, error: err.message });
      }
    }

    // 2. Generic JSON webhook (Signal / Slack / Pushover / Home Webhook)
    if (this.config.webhookUrl) {
      try {
        const res = await this.fetchImpl(this.config.webhookUrl, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            event,
            threadId,
            title: this.#scrub(title || 'Baffle Notification'),
            message: this.#scrub(message || ''),
            forwardedToCell: shouldForward,
            ts: new Date().toISOString(),
          }),
          signal: AbortSignal.timeout(6000),
        });
        deliveries.push({ channel: 'webhook', ok: res.ok, status: res.status });
      } catch (err) {
        deliveries.push({ channel: 'webhook', ok: false, error: err.message });
      }
    }

    if (threadId) {
      this.appendThreadEvent(threadId, {
        type: shouldForward ? 'cell.forwarded' : 'notification.dispatched',
        title: this.#scrub(title || event),
        detail: this.#scrub(message || ''),
        cellTarget: shouldForward ? this.config.cellNumberMasked || 'configured-cell' : null,
        deliveries,
      });
    }

    this.audit?.append('sip.notify_forward', {
      threadId,
      event,
      forwarded: shouldForward,
      deliveries: deliveries.map((d) => ({ channel: d.channel, ok: d.ok })),
    });

    this.#emitLive('sip_notification', {
      threadId,
      notifyEvent: event,
      title: this.#scrub(title || event),
      message: this.#scrub(message || ''),
      forwarded: shouldForward,
      cellTargetMasked: this.config.cellNumberMasked || null,
      deliveries,
    });

    return {
      forwarded: shouldForward,
      cellTargetMasked: this.config.cellNumberMasked || null,
      dialTargetNormalized: shouldForward ? cellReal : null,
      deliveries,
    };
  }

  // ── Persistent Call & Notification Threads + Baffle Agent Attachment ───────

  createThread({
    kind = 'inbound-call',
    remote = '',
    callerName = '',
    subject = '',
    source = 'sip-direct',
    callId = null,
    maneuverId = null,
    status = 'open',
    disposition = 'active',
  } = {}) {
    const id = `thr_${Date.now().toString(36)}_${crypto.randomBytes(2).toString('hex')}`;
    const now = new Date().toISOString();
    const doc = {
      id,
      createdAt: now,
      updatedAt: now,
      kind, // 'inbound-call' | 'outbound-call' | 'notification' | 'statutory-email' | 'maneuver'
      remote: this.#scrub(remote),
      callerName: this.#scrub(callerName),
      subject: this.#scrub(subject || callerName || remote || kind),
      source,
      callId,
      maneuverId,
      status,
      disposition,
      forwardedToCell: status === 'forwarded-to-cell',
      agentAttached: false,
      agentState: 'idle', // 'idle' | 'running' | 'completed' | 'error'
      agentGoal: null,
      events: [],
    };
    this.#writeThread(doc);
    this.#emitLive('sip_thread_created', { thread: this.#hydrateThreadForOperator(doc) });
    return doc;
  }

  appendThreadEvent(threadId, ev = {}) {
    const doc = this.#readThreadRaw(threadId);
    if (!doc) throw new Error(`Thread "${threadId}" not found`);
    const entry = {
      seq: doc.events.length + 1,
      ts: new Date().toISOString(),
      ...this.#scrubObj(ev),
    };
    doc.events.push(entry);
    if (ev.status) doc.status = ev.status;
    if (ev.disposition) doc.disposition = ev.disposition;
    if (ev.type === 'cell.forwarded') doc.forwardedToCell = true;
    doc.updatedAt = entry.ts;
    this.#writeThread(doc);
    this.#emitLive('sip_thread_event', {
      threadId,
      entry: this.#hydrateObjForOperator(entry),
      status: doc.status,
      agentState: doc.agentState,
    });
    return entry;
  }

  updateThreadMeta(threadId, patch = {}) {
    const doc = this.#readThreadRaw(threadId);
    if (!doc) throw new Error(`Thread "${threadId}" not found`);
    Object.assign(doc, this.#scrubObj(patch), { updatedAt: new Date().toISOString() });
    this.#writeThread(doc);
    this.#emitLive('sip_thread_updated', { thread: this.#hydrateThreadForOperator(doc) });
    return this.getThread(threadId);
  }

  listThreads({ limit = 50, hydrate = true } = {}) {
    if (!fs.existsSync(this.threadsDir)) return [];
    const files = fs
      .readdirSync(this.threadsDir)
      .filter((f) => f.endsWith('.json'))
      .sort()
      .reverse();

    const out = [];
    for (const fname of files) {
      if (out.length >= limit) break;
      try {
        const doc = JSON.parse(fs.readFileSync(path.join(this.threadsDir, fname), 'utf8'));
        const view = hydrate ? this.#hydrateThreadForOperator(doc) : doc;
        const lastEv = view.events?.[view.events.length - 1] || null;
        out.push({
          ...view,
          eventCount: view.events?.length || 0,
          lastEvent: lastEv,
          events: undefined,
        });
      } catch {
        /* skip corrupt */
      }
    }
    return out.sort((a, b) => String(b.updatedAt).localeCompare(String(a.updatedAt)));
  }

  getThread(threadId, { hydrate = true } = {}) {
    const doc = this.#readThreadRaw(threadId);
    if (!doc) return null;
    return hydrate ? this.#hydrateThreadForOperator(doc) : doc;
  }

  /**
   * Attach a live `BaffleAgent` (from the active session or a custom runner) to a SIP / Notification
   * Thread! Streams every agent turn, thinking summary, `bf_ops` batch, and final conclusion directly
   * into the thread's log AND live SSE GUI!
   *
   * @param {string} threadId
   * @param {{
   *   session: object,
   *   goal?: string,
   *   mandate?: object,
   *   awaitCompletion?: boolean
   * }} opts
   */
  async attachAgentToThread(threadId, { session, goal = '', mandate = null, awaitCompletion = false } = {}) {
    const rawThread = this.#readThreadRaw(threadId);
    if (!rawThread) throw new Error(`Thread "${threadId}" not found`);
    if (!session?.agent) throw new Error('Active Baffle session required to attach agent to thread');

    const effectiveGoal =
      goal.trim() ||
      'Review this call/notification thread, handle routine IVR/hold or statutory follow-up under the Standing Mandate (decline all retention offers, $0 spend authority), and summarize next actions or forward to cell if human verification is required.';

    this.updateThreadMeta(threadId, {
      agentAttached: true,
      agentState: 'running',
      agentGoal: effectiveGoal,
      attachedSessionId: session.id,
    });
    this.appendThreadEvent(threadId, {
      type: 'agent.attached',
      sessionId: session.id,
      detail: `Attached Baffle Agent (${session.router?.name || 'local'}/${session.router?.model || 'model'}) — Goal: ${effectiveGoal}`,
    });

    const recentContext = (rawThread.events || [])
      .slice(-20)
      .map((e) => `  [${e.ts}] ${e.type}: ${e.detail || e.transcript || e.title || ''}`)
      .join('\n');

    const effMandate = { ...DEFAULT_MANDATE, ...(session.cfg?.mandate || {}), ...(mandate || {}) };
    const prompt = [
      `[ATTACHED_SWITCHBOARD_THREAD ${threadId}]`,
      `Kind: ${rawThread.kind} · Remote: ${rawThread.remote} (${rawThread.callerName || 'unknown'}) · Status: ${rawThread.status}`,
      `Standing Mandate: retention_offers=${effMandate.retentionOffers}, spend_authority=$${effMandate.spendAuthorityUsd}, require_disclosure=${effMandate.requireDisclosure}`,
      `Cell Forwarding: ${this.config.cellForwardEnabled ? `ENABLED (${this.config.cellNumberMasked})` : 'disabled'}`,
      recentContext ? `Thread Timeline:\n${recentContext}` : 'Thread Timeline: (new thread)',
      '',
      `Operator Instruction: ${effectiveGoal}`,
    ].join('\n');

    const agent = session.agent;

    const runAttachment = async () => {
      const onOps = (ops) => {
        this.appendThreadEvent(threadId, {
          type: 'agent.ops',
          detail: ops.map((o) => `${o.op}${o.to ? ` -> ${o.to}` : o.path ? ` ${o.path}` : ''}`).join(', '),
        });
      };
      const onTurnEnd = ({ text, thinking }) => {
        if (thinking && thinking.trim()) {
          this.appendThreadEvent(threadId, {
            type: 'agent.thinking',
            detail: thinking.trim().slice(-320),
          });
        }
        if (text && text.trim()) {
          this.appendThreadEvent(threadId, {
            type: 'agent.reply',
            detail: text.trim(),
          });
        }
      };
      const onErr = ({ message }) => {
        this.appendThreadEvent(threadId, { type: 'agent.error', detail: message });
      };

      agent.on('ops-parsed', onOps);
      agent.on('turn-end', onTurnEnd);
      agent.on('error', onErr);
      this.activeAttachments.set(threadId, { sessionId: session.id, startedAt: Date.now() });

      try {
        if (agent.busy) {
          agent.steer(prompt);
          this.appendThreadEvent(threadId, {
            type: 'agent.steered',
            detail: 'Agent was mid-turn; queued thread context via live steer.',
          });
        } else {
          await agent.run(prompt);
        }
        this.updateThreadMeta(threadId, { agentState: 'completed' });
      } catch (err) {
        this.appendThreadEvent(threadId, { type: 'agent.error', detail: err.message });
        this.updateThreadMeta(threadId, { agentState: 'error' });
      } finally {
        agent.off('ops-parsed', onOps);
        agent.off('turn-end', onTurnEnd);
        agent.off('error', onErr);
        this.activeAttachments.delete(threadId);
      }
    };

    if (awaitCompletion) {
      await runAttachment();
    } else {
      void runAttachment();
    }

    return this.getThread(threadId);
  }

  // ── Internal Persistence & Sentinel Helpers ────────────────────────────────

  #threadPath(threadId) {
    const clean = path.basename(String(threadId || '')).replace(/[^A-Za-z0-9_-]/g, '');
    return path.join(this.threadsDir, `${clean}.json`);
  }

  #readThreadRaw(threadId) {
    const fp = this.#threadPath(threadId);
    if (!fs.existsSync(fp)) return null;
    try {
      return JSON.parse(fs.readFileSync(fp, 'utf8'));
    } catch {
      return null;
    }
  }

  #writeThread(doc) {
    const fp = this.#threadPath(doc.id);
    const safe = this.#scrubObj(doc);
    fs.writeFileSync(fp, JSON.stringify(safe, null, 2) + '\n');
  }

  #scrub(str) {
    const s = String(str ?? '');
    return this.sanitizer ? this.sanitizer.scrub(s) : s;
  }

  #scrubObj(val) {
    return this.sanitizer ? this.sanitizer.scrubValue(val) : val;
  }

  #hydrateObjForOperator(val) {
    if (!this.sanitizer) return val;
    if (typeof val === 'string') return this.sanitizer.hydrate(val, { includeVault: false });
    if (Array.isArray(val)) return val.map((x) => this.#hydrateObjForOperator(x));
    if (val && typeof val === 'object') {
      const out = {};
      for (const [k, v] of Object.entries(val)) out[k] = this.#hydrateObjForOperator(v);
      return out;
    }
    return val;
  }

  #hydrateThreadForOperator(doc) {
    return this.#hydrateObjForOperator(doc);
  }

  #emitLive(event, payload) {
    this.emit('event', { event, ts: Date.now(), ...payload });
  }
}