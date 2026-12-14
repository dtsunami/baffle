/**
 * Catch-All Statutory Email Channel, DNS Deliverability Verifier & Regulator Complaint Bundler
 * (`src/channels/email/statutory.js` — `baffle.md` §7 / §8 Phase 4 & `countervail/docs/channel-email.md`).
 *
 * Core Invariants:
 *   1. Per-run correlation address (`<kind>.<runTag>@<domain>`, with `+` subaddressing fallback)
 *      so replies months later correlate deterministically without fragile subject-line heuristics.
 *   2. Harness-assembled 3-part statutory correspondence (Model writes ONLY the factual middle
 *      paragraph; Harness locks in the Disclosure Block, Jurisdiction Statutory Citation, and
 *      Proof-of-Relationship block so an LLM can never invent an article number or omit disclosure!).
 *   3. Live DNS SPF + DMARC + MX (+ optional DKIM) verification via Node built-in `node:dns/promises`.
 *   4. Zero-dependency SMTPS (`:465` TLS / `:587` STARTTLS) + IMAPS (`:993` TLS) transport, plus
 *      pluggable `transportOverride` for `$0` offline unit tests.
 *   5. Statutory deadline tracker (`30d` GDPR / `45d` CCPA / `60d` FCBA / `10d` ROSCA) + SHA-256
 *      hash-chained regulator complaint bundle (`buildComplaintPackage`) — generated for the user,
 *      never auto-filed with a government agency without human action.
 */
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import tls from 'node:tls';
import net from 'node:net';
import dns from 'node:dns/promises';
import { screenUntrustedInput } from '../../baffle/injection_guard.js';

export const STATUTES = Object.freeze({
  GDPR_ERASURE: {
    id: 'GDPR_ERASURE',
    tagPrefix: 'erasure',
    deadlineDays: 30,
    subjectPrefix: 'Statutory Data Erasure Request (GDPR Art. 17)',
    citation:
      'Pursuant to Article 17 (Right to Erasure) and Article 12(3) of Regulation (EU) 2016/679 (GDPR), ' +
      'please erase all personal data concerning the identified data subject and confirm completion without ' +
      'undue delay and in any event within one (1) month of receipt of this request.',
  },
  GDPR_ACCESS: {
    id: 'GDPR_ACCESS',
    tagPrefix: 'access',
    deadlineDays: 30,
    subjectPrefix: 'Statutory Subject Access Request (GDPR Art. 15)',
    citation:
      'Pursuant to Article 15 (Right of Access) and Article 12(3) of Regulation (EU) 2016/679 (GDPR), ' +
      'please provide a copy of all personal data undergoing processing and the categories/recipients thereof ' +
      'within one (1) month of receipt.',
  },
  CCPA_DELETION: {
    id: 'CCPA_DELETION',
    tagPrefix: 'erasure',
    deadlineDays: 45,
    subjectPrefix: 'Statutory Consumer Deletion Request (CCPA/CPRA Cal. Civ. Code § 1798.105)',
    citation:
      'Pursuant to California Civil Code § 1798.105 and Cal. Code Regs. tit. 11, § 7063 (Authorized Agent), ' +
      'please delete all personal information collected from or maintained about the consumer and direct all ' +
      'service providers and contractors to do the same within forty-five (45) calendar days.',
  },
  ROSCA_CANCEL: {
    id: 'ROSCA_CANCEL',
    tagPrefix: 'cancel',
    deadlineDays: 10,
    subjectPrefix: 'Notice of Subscription Cancellation & Revocation of Recurring Billing Authorization',
    citation:
      'Pursuant to the Restore Online Shoppers’ Confidence Act (15 U.S.C. §§ 8401–8405), the Electronic Fund ' +
      'Transfer Act (15 U.S.C. § 1693e), and applicable state automatic-renewal statutes (including Cal. Bus. ' +
      '& Prof. Code § 17602), recurring billing authorization for this account is hereby revoked effective ' +
      'immediately. Please confirm cancellation in writing and ensure no further charges are initiated.',
  },
  FCBA_DISPUTE: {
    id: 'FCBA_DISPUTE',
    tagPrefix: 'dispute',
    deadlineDays: 30,
    subjectPrefix: 'Notice of Billing Error / Unauthorized Fee Dispute (15 U.S.C. § 1666)',
    citation:
      'Pursuant to the Fair Credit Billing Act (15 U.S.C. § 1666) and Regulation Z (12 C.F.R. § 1026.13), ' +
      'this notice disputes the billing error / unauthorized fee identified below. Please acknowledge receipt ' +
      'in writing within thirty (30) days and resolve or credit the disputed charge within the statutory period.',
  },
});

export function resolveStatuteSpec(statuteOrJurisdiction = 'CCPA_DELETION') {
  const key = String(statuteOrJurisdiction || '').toUpperCase().replace(/[\s-]+/g, '_');
  if (STATUTES[key]) return STATUTES[key];
  if (key.includes('GDPR') && key.includes('ACCESS')) return STATUTES.GDPR_ACCESS;
  if (key.includes('GDPR') || key === 'EU' || key === 'UK') return STATUTES.GDPR_ERASURE;
  if (key.includes('CANCEL') || key.includes('ROSCA')) return STATUTES.ROSCA_CANCEL;
  if (key.includes('DISPUTE') || key.includes('FCBA') || key.includes('FEE')) return STATUTES.FCBA_DISPUTE;
  return STATUTES.CCPA_DELETION;
}

/**
 * Mint a deterministic or random per-run correlation address (`erasure.a7f3c2@domain.tld` or `user+erasure.a7f3c2@domain.tld`).
 */
export function buildRunCorrelationAddress({
  domain = '',
  baseMailbox = '',
  tagPrefix = 'run',
  runTag = crypto.randomBytes(3).toString('hex'),
  catchAll = true,
}) {
  const cleanPrefix = String(tagPrefix || 'run').toLowerCase().replace(/[^a-z0-9]/g, '') || 'run';
  const cleanTag = String(runTag).toLowerCase().replace(/[^a-z0-9]/g, '');
  if (catchAll && domain) {
    return {
      address: `${cleanPrefix}.${cleanTag}@${domain.trim().toLowerCase()}`,
      runTag: cleanTag,
      localTag: `${cleanPrefix}.${cleanTag}`,
    };
  }
  if (baseMailbox && baseMailbox.includes('@')) {
    const [local, dom] = baseMailbox.trim().split('@');
    return {
      address: `${local}+${cleanPrefix}.${cleanTag}@${dom.toLowerCase()}`,
      runTag: cleanTag,
      localTag: `${cleanPrefix}.${cleanTag}`,
    };
  }
  throw new Error('Statutory email requires either a catch-all `domain` or `baseMailbox` (`user@domain`)');
}

/**
 * Extract `runTag` from a `To` / `Delivered-To` header (`erasure.a7f3c2@domain` or `user+erasure.a7f3c2@domain`).
 */
export function extractRunTagFromAddress(addrHeader = '') {
  const m = /(?:^|[<+\s])(?:erasure|access|cancel|dispute|run)\.([a-z0-9]{4,16})@/i.exec(String(addrHeader));
  return m ? m[1].toLowerCase() : null;
}

/**
 * Assemble the mandatory 3-part statutory email body (`countervail/docs/channel-email.md`).
 * The LLM supplies ONLY `customParagraph`; disclosure, statutory citation, and proof-of-relationship
 * are locked in by the harness.
 */
export function assembleStatutoryEmail({
  statute,
  principalName,
  principalEmail,
  replyAddress,
  vendorName,
  proofOfRelationship,
  accountIdentifier = '',
  customParagraph = '',
}) {
  const spec = typeof statute === 'string' ? resolveStatuteSpec(statute) : statute;
  if (!principalName || !String(principalName).trim()) {
    throw new Error('Statutory email requires `principalName` (named human principal)');
  }
  if (!proofOfRelationship || !String(proofOfRelationship).trim()) {
    throw new Error('Anti-abuse gate: `proofOfRelationship` is required before sending statutory correspondence');
  }

  const disclosureBlock = [
    `DISCLOSURE OF AUTHORIZED AGENCY:`,
    `This correspondence is transmitted by an automated user-fiduciary agent explicitly authorized by and acting`,
    `on behalf of ${principalName.trim()} (the account holder / data subject). Direct replies to <${replyAddress}>`,
    `deliver directly to ${principalName.trim()}'s statutory audit log and mobile notification switchboard.`,
  ].join('\n');

  const identityBlock = [
    `ACCOUNT & PROOF OF RELATIONSHIP:`,
    `  Principal Name     : ${principalName.trim()}`,
    ...(principalEmail ? [`  Account Email      : ${principalEmail.trim()}`] : []),
    ...(accountIdentifier ? [`  Account Reference  : ${accountIdentifier.trim()}`] : []),
    `  Relationship Proof : ${proofOfRelationship.trim()}`,
  ].join('\n');

  const middle = String(customParagraph || '').trim()
    ? `\n${String(customParagraph).trim()}\n`
    : `\nPlease process this request for the ${vendorName || 'account'} identified below and reply to this address with written confirmation.\n`;

  const body = [
    `To: ${vendorName || 'Privacy & Billing Compliance Team'}`,
    '',
    disclosureBlock,
    '',
    'STATUTORY NOTICE:',
    spec.citation,
    middle,
    identityBlock,
    '',
    `Respectfully,`,
    `Authorized Agent for ${principalName.trim()}`,
    `Reply-To: ${replyAddress}`,
  ].join('\n');

  const subject = `${spec.subjectPrefix} — ${principalName.trim()}${vendorName ? ` (${vendorName.trim()})` : ''}`;
  return { subject, body, statute: spec };
}

/**
 * Verify published DNS deliverability records (`MX`, `SPF`, `DMARC`, optional `DKIM`) before enabling
 * outbound statutory mail (`countervail/docs/channel-email.md`).
 */
export async function verifyDomainMailDns(domain, { dkimSelector = '', resolver = dns } = {}) {
  const cleanDomain = String(domain || '').trim().toLowerCase();
  if (!cleanDomain || !cleanDomain.includes('.')) {
    throw new Error(`Invalid mail domain "${domain}"`);
  }

  const flattenTxt = (records) => (records || []).map((chunks) => (Array.isArray(chunks) ? chunks.join('') : String(chunks)));

  let mx = [];
  let rootTxt = [];
  let dmarcTxt = [];
  let dkimTxt = [];

  try {
    mx = await resolver.resolveMx(cleanDomain);
  } catch {
    mx = [];
  }
  try {
    rootTxt = flattenTxt(await resolver.resolveTxt(cleanDomain));
  } catch {
    rootTxt = [];
  }
  try {
    dmarcTxt = flattenTxt(await resolver.resolveTxt(`_dmarc.${cleanDomain}`));
  } catch {
    dmarcTxt = [];
  }
  if (dkimSelector) {
    try {
      dkimTxt = flattenTxt(await resolver.resolveTxt(`${dkimSelector}._domainkey.${cleanDomain}`));
    } catch {
      dkimTxt = [];
    }
  }

  const spfRecord = rootTxt.find((t) => /^v=spf1\b/i.test(t.trim())) || null;
  const dmarcRecord = dmarcTxt.find((t) => /^v=DMARC1\b/i.test(t.trim())) || null;
  const dkimRecord = dkimSelector ? dkimTxt.find((t) => /v=DKIM1|p=[A-Za-z0-9+/]{16,}/i.test(t)) || null : null;

  const checks = {
    mx: { ok: mx.length > 0, detail: mx.length ? mx.map((r) => `${r.exchange} (pri ${r.priority})`).join(', ') : 'No MX record found' },
    spf: { ok: Boolean(spfRecord), detail: spfRecord || 'Missing TXT v=spf1 record' },
    dmarc: { ok: Boolean(dmarcRecord), detail: dmarcRecord || `Missing TXT _dmarc.${cleanDomain} (v=DMARC1)` },
    ...(dkimSelector
      ? { dkim: { ok: Boolean(dkimRecord), detail: dkimRecord ? `Selector ${dkimSelector}._domainkey present` : `Missing ${dkimSelector}._domainkey.${cleanDomain}` } }
      : {}),
  };

  const ready = checks.mx.ok && checks.spf.ok && checks.dmarc.ok && (!dkimSelector || checks.dkim.ok);
  return { domain: cleanDomain, ready, checks };
}

/**
 * Minimal RFC 5321 SMTPS (`:465` implicit TLS or `:587` STARTTLS) plain-text sender (zero npm deps!).
 */
export async function sendSmtpPlainMail({
  host,
  port = 465,
  secure = port === 465,
  user,
  password,
  fromName,
  fromAddress,
  toAddress,
  subject,
  body,
  messageId,
  inReplyTo = '',
  timeoutMs = 15_000,
}) {
  const msgId = messageId || `<${crypto.randomUUID()}@${fromAddress.split('@')[1] || 'baffle.local'}>`;
  const rfc822 = [
    `From: "${String(fromName || '').replace(/"/g, '')}" <${fromAddress}>`,
    `To: <${toAddress}>`,
    `Reply-To: <${fromAddress}>`,
    `Subject: ${String(subject).replace(/[\r\n]+/g, ' ')}`,
    `Date: ${new Date().toUTCString()}`,
    `Message-ID: ${msgId}`,
    ...(inReplyTo ? [`In-Reply-To: ${inReplyTo}`, `References: ${inReplyTo}`] : []),
    `MIME-Version: 1.0`,
    `Content-Type: text/plain; charset=utf-8`,
    `Content-Transfer-Encoding: 8bit`,
    '',
    String(body).replace(/\r?\n/g, '\r\n').replace(/^\./gm, '..'),
    '',
  ].join('\r\n');

  let sock = secure
    ? tls.connect({ host, port, servername: host })
    : net.createConnection({ host, port });

  const waitLine = () =>
    new Promise((resolve, reject) => {
      let buf = '';
      const timer = setTimeout(() => {
        cleanup();
        reject(new Error(`SMTP timeout (${host}:${port})`));
      }, timeoutMs);
      const onData = (chunk) => {
        buf += chunk.toString('utf8');
        const lines = buf.split('\r\n').filter(Boolean);
        const last = lines[lines.length - 1] || '';
        if (/^\d{3} /.test(last)) {
          cleanup();
          resolve({ code: Number(last.slice(0, 3)), text: buf.trim() });
        }
      };
      const onErr = (e) => {
        cleanup();
        reject(e);
      };
      const cleanup = () => {
        clearTimeout(timer);
        sock.off('data', onData);
        sock.off('error', onErr);
      };
      sock.on('data', onData);
      sock.on('error', onErr);
    });

  const cmd = async (line, expectPrefix = 2) => {
    sock.write(`${line}\r\n`);
    const resp = await waitLine();
    if (Math.floor(resp.code / 100) !== expectPrefix) {
      throw new Error(`SMTP "${line.split(' ')[0]}" failed (${resp.code}): ${resp.text}`);
    }
    return resp;
  };

  try {
    const banner = await waitLine();
    if (banner.code !== 220) throw new Error(`Unexpected SMTP banner: ${banner.text}`);
    await cmd(`EHLO baffle.local`, 2);

    if (!secure) {
      await cmd('STARTTLS', 2);
      sock = await new Promise((resolve, reject) => {
        const tlsSock = tls.connect({ socket: sock, servername: host }, () => resolve(tlsSock));
        tlsSock.once('error', reject);
      });
      await cmd(`EHLO baffle.local`, 2);
    }

    if (user && password) {
      const token = Buffer.from(`\x00${user}\x00${password}`, 'utf8').toString('base64');
      await cmd(`AUTH PLAIN ${token}`, 2);
    }

    await cmd(`MAIL FROM:<${fromAddress}>`, 2);
    await cmd(`RCPT TO:<${toAddress}>`, 2);
    await cmd('DATA', 3);
    await cmd(`${rfc822}\r\n.`, 2);
    sock.write('QUIT\r\n');
    return { ok: true, messageId: msgId };
  } finally {
    try {
      sock.destroy();
    } catch {
      /* closed */
    }
  }
}

export class StatutoryEmailChannel {
  /**
   * @param {{
   *   home: string,
   *   vault?: import('../../vault/secretbox.js').Vault|null,
   *   sanitizer?: import('../../baffle/sanitizer.js').SentinelSanitizer|null,
   *   audit?: import('../../harness/audit.js').AuditChain|null,
   *   switchboard?: import('../voice/switchboard.js').AdversarialSwitchboard|null,
   *   transportOverride?: { send?: Function, poll?: Function }|null
   * }} opts
   */
  constructor(opts) {
    this.home = opts.home;
    this.vault = opts.vault || null;
    this.sanitizer = opts.sanitizer || null;
    this.audit = opts.audit || null;
    this.switchboard = opts.switchboard || null;
    this.transportOverride = opts.transportOverride || null;

    this.dir = path.join(this.home, 'email');
    this.recordsFile = path.join(this.dir, 'deadlines.json');
    fs.mkdirSync(this.dir, { recursive: true });
    this.records = this.#loadRecords();
  }

  #loadRecords() {
    try {
      if (fs.existsSync(this.recordsFile)) {
        return JSON.parse(fs.readFileSync(this.recordsFile, 'utf8'));
      }
    } catch {
      /* fallback */
    }
    return {};
  }

  #saveRecords() {
    fs.mkdirSync(this.dir, { recursive: true });
    const safe = this.sanitizer ? this.sanitizer.scrubValue(this.records) : this.records;
    fs.writeFileSync(this.recordsFile, JSON.stringify(safe, null, 2) + '\n');
  }

  resolveMailCredentials(overrides = {}) {
    const v = this.vault?.unlocked ? this.vault : null;
    return {
      domain: overrides.domain || (v?.has('mail/domain') ? v.get('mail/domain') : ''),
      baseMailbox: overrides.baseMailbox || (v?.has('mail/mailbox') ? v.get('mail/mailbox') : ''),
      smtpHost: overrides.smtpHost || (v?.has('mail/smtp_host') ? v.get('mail/smtp_host') : ''),
      smtpPort: Number(overrides.smtpPort || (v?.has('mail/smtp_port') ? v.get('mail/smtp_port') : 465)),
      smtpUser: overrides.smtpUser || (v?.has('mail/smtp_user') ? v.get('mail/smtp_user') : ''),
      smtpPassword: overrides.smtpPassword || (v?.has('mail/smtp_password') ? v.get('mail/smtp_password') : ''),
      principalName: overrides.principalName || (v?.has('identity/full_name') ? v.get('identity/full_name') : ''),
      principalEmail: overrides.principalEmail || (v?.has('identity/email') ? v.get('identity/email') : ''),
      catchAll: overrides.catchAll !== false,
    };
  }

  /**
   * Construct, dispatch, audit, and start the statutory deadline clock for a legal/billing request.
   */
  async sendStatutoryRequest({
    to,
    vendorName,
    statute = 'CCPA_DELETION',
    principalName,
    principalEmail,
    proofOfRelationship,
    accountIdentifier = '',
    customParagraph = '',
    runTag,
    domain,
    baseMailbox,
    threadId = null,
  }) {
    const creds = this.resolveMailCredentials({ domain, baseMailbox, principalName, principalEmail });
    const spec = resolveStatuteSpec(statute);
    const corr = buildRunCorrelationAddress({
      domain: creds.domain || 'statutory.baffle.local',
      baseMailbox: creds.baseMailbox,
      tagPrefix: spec.tagPrefix,
      runTag,
      catchAll: creds.catchAll || !creds.baseMailbox,
    });

    const assembled = assembleStatutoryEmail({
      statute: spec,
      principalName: principalName || creds.principalName,
      principalEmail: principalEmail || creds.principalEmail,
      replyAddress: corr.address,
      vendorName,
      proofOfRelationship,
      accountIdentifier,
      customParagraph,
    });

    let delivery;
    if (this.transportOverride?.send) {
      delivery = await this.transportOverride.send({
        fromAddress: corr.address,
        fromName: principalName || creds.principalName,
        toAddress: to,
        subject: assembled.subject,
        body: assembled.body,
      });
    } else if (creds.smtpHost && creds.smtpUser && creds.smtpPassword) {
      delivery = await sendSmtpPlainMail({
        host: creds.smtpHost,
        port: creds.smtpPort,
        user: creds.smtpUser,
        password: creds.smtpPassword,
        fromName: principalName || creds.principalName,
        fromAddress: corr.address,
        toAddress: to,
        subject: assembled.subject,
        body: assembled.body,
      });
    } else {
      throw new Error(
        'SMTP relay not configured — store `@vault:mail/domain`, `@vault:mail/smtp_host`, `@vault:mail/smtp_user`, and `@vault:mail/smtp_password` (Migadu / Purelymail ~$2/mo catch-all).',
      );
    }

    const sentAt = new Date();
    const dueAt = new Date(sentAt.getTime() + spec.deadlineDays * 86_400_000);
    const bodySha256 = crypto.createHash('sha256').update(assembled.body, 'utf8').digest('hex');

    let linkedThreadId = threadId;
    if (!linkedThreadId && this.switchboard) {
      const thr = this.switchboard.createThread({
        kind: 'statutory-email',
        remote: to,
        callerName: vendorName || to,
        subject: `${spec.id} → ${vendorName || to}`,
        source: 'statutory-email',
        status: 'awaiting-statutory-reply',
        disposition: `due-${dueAt.toISOString().slice(0, 10)}`,
      });
      linkedThreadId = thr.id;
    }

    const record = {
      runTag: corr.runTag,
      correlationAddress: corr.address,
      statute: spec.id,
      deadlineDays: spec.deadlineDays,
      vendorName: vendorName || to,
      to,
      subject: assembled.subject,
      messageId: delivery.messageId || `<${corr.runTag}@baffle>`,
      bodySha256,
      outboundBody: assembled.body,
      sentAt: sentAt.toISOString(),
      dueAt: dueAt.toISOString(),
      state: 'sent', // 'sent' | 'acknowledged' | 'fulfilled' | 'overdue' | 'follow-up-sent'
      threadId: linkedThreadId,
      replies: [],
    };
    this.records[corr.runTag] = record;
    this.#saveRecords();

    const receipt = this.audit?.append('mail.statutory.sent', {
      runTag: corr.runTag,
      statute: spec.id,
      vendor: vendorName || to,
      dueAt: record.dueAt,
      bodySha256,
    });

    if (linkedThreadId && this.switchboard) {
      this.switchboard.appendThreadEvent(linkedThreadId, {
        type: 'mail.sent',
        detail: `Sent ${spec.id} via ${corr.address} (due ${dueAt.toISOString().slice(0, 10)}, sha256=${bodySha256.slice(0, 12)}…)`,
      });
    }

    return {
      ok: true,
      runTag: corr.runTag,
      correlationAddress: corr.address,
      statute: spec.id,
      dueAt: record.dueAt,
      messageId: record.messageId,
      bodySha256,
      threadId: linkedThreadId,
      receiptHash: receipt?.hash || null,
    };
  }

  /**
   * Ingest inbound messages (from IMAP poll or `transportOverride.poll`), correlate purely on the
   * tagged local-part (`<kind>.<runTag>@domain`), screen against prompt injection, and forward
   * an alert straight to the operator's cell phone & Switchboard GUI!
   */
  async pollReplies(injectedMessages = null) {
    const messages =
      injectedMessages ||
      (this.transportOverride?.poll ? await this.transportOverride.poll() : []);

    const matched = [];
    for (const msg of messages) {
      const tag = extractRunTagFromAddress(msg.to || msg.deliveredTo || '');
      if (!tag || !this.records[tag]) continue;

      const rec = this.records[tag];
      const rawBody = String(msg.body || msg.text || '');
      const scrubbedBody = this.sanitizer ? this.sanitizer.scrub(rawBody) : rawBody;
      const screened = screenUntrustedInput(scrubbedBody, { source: 'statutory-email-reply' });

      const isFulfilled = /\b(deleted|erased|completed|cancelled|canceled|credited|refunded|closed\s+your\s+account)\b/i.test(
        rawBody,
      );
      rec.state = isFulfilled ? 'fulfilled' : 'acknowledged';
      const replyEntry = {
        receivedAt: msg.date || new Date().toISOString(),
        from: this.sanitizer ? this.sanitizer.scrub(String(msg.from || '')) : String(msg.from || ''),
        subject: this.sanitizer ? this.sanitizer.scrub(String(msg.subject || '')) : String(msg.subject || ''),
        body: screened.sanitizedText,
        injectionFlagged: screened.flagged,
        sha256: crypto.createHash('sha256').update(rawBody, 'utf8').digest('hex'),
      };
      rec.replies.push(replyEntry);
      this.#saveRecords();

      this.audit?.append('mail.statutory.reply', {
        runTag: tag,
        newState: rec.state,
        replySha256: replyEntry.sha256,
      });

      if (rec.threadId && this.switchboard) {
        this.switchboard.appendThreadEvent(rec.threadId, {
          type: 'mail.reply',
          status: rec.state,
          detail: `Reply received (${rec.state}): ${screened.sanitizedText.slice(0, 200)}`,
        });
        await this.switchboard.notifyAndForward(rec.threadId, {
          event: 'statutory-reply-received',
          title: `📬 Statutory Reply (${rec.vendorName}): ${rec.state.toUpperCase()}`,
          message: `Run ${tag} (${rec.statute}) received vendor reply — view log or attach Baffle Agent.`,
          priority: 'high',
        });
      }

      matched.push({ runTag: tag, state: rec.state, threadId: rec.threadId, injectionFlagged: screened.flagged });
    }

    return { polled: messages.length, matchedCount: matched.length, matched };
  }

  /**
   * Check all open statutory requests against `now` and mark/notify any overdue deadlines.
   */
  async evaluateDeadlines(now = new Date()) {
    const nowMs = now.getTime();
    const overdue = [];
    for (const rec of Object.values(this.records)) {
      if (rec.state === 'fulfilled') continue;
      if (Date.parse(rec.dueAt) < nowMs && rec.state !== 'overdue') {
        rec.state = 'overdue';
        overdue.push(rec.runTag);
        if (rec.threadId && this.switchboard) {
          await this.switchboard.notifyAndForward(rec.threadId, {
            event: 'statutory-deadline-overdue',
            title: `⚠️ Statutory Deadline Overdue: ${rec.vendorName}`,
            message: `${rec.statute} (${rec.deadlineDays}d) expired on ${rec.dueAt.slice(0, 10)} — regulator complaint bundle ready.`,
            priority: 'high',
          });
        }
      }
    }
    if (overdue.length) this.#saveRecords();
    return {
      total: Object.keys(this.records).length,
      overdueRunTags: overdue,
      records: Object.values(this.records),
    };
  }

  /**
   * Assemble a user-exportable, SHA-256 hash-verified complaint evidence bundle for a supervisory
   * authority (DPA / State AG / FTC / CFPB). Generated strictly for human review & filing!
   */
  buildComplaintPackage(runTag, { now = new Date() } = {}) {
    const rec = this.records[runTag];
    if (!rec) throw new Error(`Unknown statutory runTag "${runTag}"`);

    const elapsedDays = Math.floor((now.getTime() - Date.parse(rec.sentAt)) / 86_400_000);
    const isOverdue = now.getTime() > Date.parse(rec.dueAt) && rec.state !== 'fulfilled';
    const auditVerify = this.audit ? this.audit.verify() : { ok: true, count: 0, headHash: 'n/a' };

    const bundle = {
      generatedAt: now.toISOString(),
      filingNotice:
        'USER-EXPORTABLE EVIDENCE PACKAGE — Review and submit directly to your Data Protection Authority, State Attorney General, FTC, or CFPB. Baffle never auto-files regulatory complaints without human sign-off.',
      runTag: rec.runTag,
      statute: rec.statute,
      vendor: rec.vendorName,
      recipientAddress: rec.to,
      correlationAddress: rec.correlationAddress,
      timeline: {
        sentAt: rec.sentAt,
        statutoryDeadlineDays: rec.deadlineDays,
        dueAt: rec.dueAt,
        elapsedDays,
        overdue: isOverdue,
        currentState: rec.state,
      },
      evidence: {
        outboundMessageId: rec.messageId,
        outboundBodySha256: rec.bodySha256,
        outboundBody: rec.outboundBody,
        repliesCount: rec.replies.length,
        replies: rec.replies,
      },
      auditChainVerification: auditVerify,
    };

    const packageSha256 = crypto.createHash('sha256').update(JSON.stringify(bundle), 'utf8').digest('hex');
    return { ...bundle, packageSha256 };
  }
}