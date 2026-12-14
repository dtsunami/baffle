/**
 * SIM-Swap-Proof `voip.ms` DID 2FA SMS Catcher, OTP Extractor & Webhook Receiver
 * (`src/channels/voice/voipms_sms.js`).
 *
 * Why a `voip.ms` DID beats carrier SIM SMS for 2FA:
 *   - Carrier SIM numbers are vulnerable to SS7 / retail-store SIM-swap attacks, and handing out
 *     your real iPhone carrier number links every account to your personal identity.
 *   - Routing SMS 2FA to an isolated `voip.ms` DID (protected by API/Portal 2FA + IP lock, with
 *     credentials stored strictly in `@vault:voipms/*`) keeps 2FA texts off carrier SIMs while
 *     auto-extracting 4–8 digit verification codes into `/2fa sms`, `/sip sms`, `ntfy`, and
 *     the iPhone **Baffle Pocket** `2FA` tab!
 */
import crypto from 'node:crypto';
import { callVoipmsApi } from './voipms_onboarding.js';
import { extractSmsVerificationCodes } from '../../baffle/totp.js';
import { screenUntrustedInput } from '../../baffle/injection_guard.js';

function cleanDigits(num) {
  return String(num || '').replace(/\D+/g, '').replace(/^1(?=\d{10}$)/, '');
}

function maskPhoneDisplay(num) {
  const d = cleanDigits(num);
  if (d.length >= 10) return `+1 (***) ***-${d.slice(-4)}`;
  if (d.length >= 4) return `***${d.slice(-4)}`;
  return 'shortcode';
}

/**
 * Enable inbound/outbound SMS on a `voip.ms` DID (`setSMS`) and optionally bind an instant
 * webhook URL (`sms_url_callback`) so 2FA texts arrive in `<1s` without polling delay.
 */
export async function enableVoipmsDidSms({
  apiUser,
  apiPassword,
  did,
  smsUrlCallback = '',
  fetchImpl = fetch,
}) {
  const cleanDid = cleanDigits(did);
  if (!cleanDid) {
    throw new Error('enableVoipmsDidSms requires a 10-digit voip.ms DID');
  }
  const params = {
    did: cleanDid,
    enable: 1,
    ...(smsUrlCallback
      ? {
          url_callback_enable: 1,
          url_callback: smsUrlCallback,
          url_callback_retry: 1,
        }
      : {}),
  };
  await callVoipmsApi({
    apiUser,
    apiPassword,
    method: 'setSMS',
    params,
    fetchImpl,
  });
  return { ok: true, did: cleanDid, webhookEnabled: Boolean(smsUrlCallback) };
}

/**
 * Normalize & sentinel-scrub a raw SMS record (from `voip.ms` `getSMS` OR inbound `url_callback`),
 * extracting any 4–8 digit 2FA verification codes while preventing prompt injection & PII leaks.
 */
export function normalizeInboundSmsRecord(raw, { sanitizer = null } = {}) {
  const id = String(raw.id || `sms_${Date.now().toString(36)}_${crypto.randomBytes(2).toString('hex')}`);
  const did = cleanDigits(raw.did || raw.to || '');
  const contact = String(raw.contact || raw.from || '').trim();
  const message = String(raw.message || raw.text || '').trim();
  const date = String(raw.date || new Date().toISOString());
  const direction = String(raw.type) === '0' || raw.direction === 'out' ? 'out' : 'in';

  const otp = extractSmsVerificationCodes(message);
  const inj = screenUntrustedInput(message);
  const scrubbedBody = sanitizer ? sanitizer.scrub(message) : message;
  const scrubbedFrom = sanitizer ? sanitizer.scrub(contact) : maskPhoneDisplay(contact);

  return {
    id,
    date,
    direction,
    didMasked: maskPhoneDisplay(did),
    fromMasked: maskPhoneDisplay(contact),
    fromSentinel: scrubbedFrom,
    senderHint: otp.senderHint || '',
    primaryCode: otp.primaryCode,
    codes: otp.codes,
    hasOtpContext: otp.hasOtpContext,
    messageScrubbed: scrubbedBody,
    injectionFlagged: !inj.safe,
  };
}

/**
 * Poll recent SMS messages from `voip.ms` (`getSMS`), extract 2FA verification codes, and
 * optionally record newly seen OTP texts into the sentinel-scrubbed switchboard inbox.
 */
export async function pollVoipmsSmsInbox({
  apiUser,
  apiPassword,
  did = '',
  limit = 20,
  fromDate = '',
  sanitizer = null,
  fetchImpl = fetch,
}) {
  const todayUtc = new Date().toISOString().slice(0, 10);
  const yesterdayUtc = new Date(Date.now() - 86_400_000).toISOString().slice(0, 10);
  const params = {
    type: 1, // 1 = received inbound SMS
    limit: Math.max(1, Math.min(100, Number(limit) || 20)),
    from: fromDate || yesterdayUtc,
    to: todayUtc,
    ...(did ? { did: cleanDigits(did) } : {}),
  };

  let rawList = [];
  try {
    const res = await callVoipmsApi({
      apiUser,
      apiPassword,
      method: 'getSMS',
      params,
      fetchImpl,
    });
    rawList = Array.isArray(res.sms) ? res.sms : [];
  } catch (err) {
    // `voip.ms` returns status `"no_sms"` when the inbox is simply empty for the date window!
    if (String(err?.message || '').includes('"no_sms"')) {
      rawList = [];
    } else {
      throw err;
    }
  }

  const messages = rawList.map((r) => normalizeInboundSmsRecord(r, { sanitizer }));
  return {
    ok: true,
    count: messages.length,
    otpCount: messages.filter((m) => m.primaryCode).length,
    messages,
  };
}

/**
 * Send an outbound SMS reply via `voip.ms` (`sendSMS`, max 160 chars — e.g. replying `YES` to a fraud alert).
 */
export async function sendVoipmsSms({
  apiUser,
  apiPassword,
  did,
  dst,
  message,
  fetchImpl = fetch,
}) {
  const cleanDid = cleanDigits(did);
  const cleanDst = cleanDigits(dst);
  const text = String(message || '').trim();
  if (!cleanDid || !cleanDst) {
    throw new Error('sendVoipmsSms requires 10-digit did and destination number');
  }
  if (!text || text.length > 160) {
    throw new Error('sendVoipmsSms message must be 1..160 characters');
  }
  const res = await callVoipmsApi({
    apiUser,
    apiPassword,
    method: 'sendSMS',
    params: { did: cleanDid, dst: cleanDst, message: text },
    fetchImpl,
  });
  return { ok: true, smsId: res.sms || null, dstMasked: maskPhoneDisplay(cleanDst) };
}

/**
 * In-memory + switchboard-backed SMS 2FA Code Ring Buffer (holds recent inbound SMS OTPs
 * for instant display in `/2fa sms`, `/sip sms`, and the Baffle Pocket iPhone `2FA` tab).
 */
export class SmsOtpInbox {
  constructor({ maxEntries = 50, sanitizer = null, switchboard = null } = {}) {
    this.maxEntries = maxEntries;
    this.sanitizer = sanitizer;
    this.switchboard = switchboard;
    /** @type {Array<ReturnType<typeof normalizeInboundSmsRecord>>} */
    this.items = [];
    /** @type {Set<string>} */
    this.seenIds = new Set();
  }

  ingest(rawRecord, { notify = false } = {}) {
    const rec = normalizeInboundSmsRecord(rawRecord, { sanitizer: this.sanitizer });
    if (this.seenIds.has(rec.id)) {
      return { added: false, record: rec };
    }
    this.seenIds.add(rec.id);
    this.items.unshift(rec);
    if (this.items.length > this.maxEntries) {
      const evicted = this.items.pop();
      if (evicted) this.seenIds.delete(evicted.id);
    }

    if (notify && this.switchboard && rec.primaryCode) {
      const brand = rec.senderHint ? ` (${rec.senderHint})` : '';
      void this.switchboard
        .notifyAndForward(null, {
          event: 'sms-2fa-code',
          title: `🔐 2FA SMS Code${brand}: ${rec.primaryCode}`,
          message: `From ${rec.fromMasked} -> ${rec.didMasked}: ${rec.messageScrubbed.slice(0, 120)}`,
          priority: 'high',
          skipCellForward: true,
        })
        .catch(() => {});
    }

    return { added: true, record: rec };
  }

  ingestBatch(records = []) {
    let addedCount = 0;
    // Iterate oldest-first so newest ends up at index 0
    for (const r of [...records].reverse()) {
      const { added } = this.ingest(r, { notify: false });
      if (added) addedCount++;
    }
    return addedCount;
  }

  list({ onlyOtp = false, limit = 25 } = {}) {
    const filtered = onlyOtp ? this.items.filter((m) => m.primaryCode) : this.items;
    return filtered.slice(0, limit);
  }
}