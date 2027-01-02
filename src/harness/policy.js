/**
 * Standing Mandates, Irreversible Op Classification & Carrier Toll-Fraud Guard (`policy.js`).
 *
 * Enforces bright-line fiduciary rules inside the harness (never relying on prompt politeness):
 *   1. Irreversible op classification (`shell`, `voice.call`, `mail.send`, commit-pattern clicks).
 *   2. NANP / allowlist & toll-fraud guard on `voice.call` (blocks international `+` non-NANP
 *      and `1-900` / `976` premium-rate prefixes outright unless explicitly allowlisted).
 *   3. Standing Mandate rules (`retention_offers: decline_all`, `spend_authority: 0.00`,
 *      `daily_voice_minutes_cap`, mandatory synthetic-voice & recording disclosure).
 */

export const COMMIT_CLICK_RE =
  /\b(confirm|cancel|terminate|close\s+account|delete|remove|pay|purchase|buy|subscribe|renew|accept|agree|submit|place\s+order|downgrade|pause)\b/i;

/** North American premium-rate / Caribbean toll-fraud area codes blocked by default. */
const PREMIUM_NPA = new Set([
  '900', '976', '809', '829', '849', '876', '658', '473', '268', '246', '284', '345',
  '649', '664', '721', '758', '767', '784', '868', '869', '242', '441',
]);

export const DEFAULT_MANDATE = Object.freeze({
  id: 'default',
  retentionOffers: 'decline_all',
  spendAuthorityUsd: 0.0,
  dailyVoiceMinutesCap: 60,
  requireDisclosure: true,
  nanpOnly: true,
  disclosureText:
    'Automated assistant calling on behalf of the account holder; this call may be recorded for verification.',
});

/**
 * Normalize and check an outbound phone number against NANP + premium-rate toll-fraud rules.
 * Accepts NANP (`+1XXXXXXXXXX`, `1XXXXXXXXXX`, `XXXXXXXXXX`) or internal SIP test URIs (`sip:...` / `*43` / `4443` echo test).
 *
 * @param {string} dest
 * @param {{nanpOnly?: boolean, allowlist?: string[]}} [opts]
 * @returns {{ok: boolean, normalized?: string, reason?: string}}
 */
export function validateDialDestination(dest, opts = {}) {
  const raw = String(dest || '').trim();
  if (!raw) return { ok: false, reason: 'empty dial destination' };

  if (opts.allowlist?.includes(raw)) {
    return { ok: true, normalized: raw };
  }

  // voip.ms built-in Echo Test (`4443`) & DTMF test (`4443` / `*43`) — safe zero-cost self-test numbers!
  if (raw === '4443' || raw === '*43') {
    return { ok: true, normalized: raw };
  }

  // Direct SIP URI (only allowed if explicitly in allowlist or local LAN/loopback test)
  if (raw.startsWith('sip:')) {
    if (/^sip:[^@]+@(127\.0\.0\.1|localhost|192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+)(:\d+)?$/i.test(raw)) {
      return { ok: true, normalized: raw };
    }
    return {
      ok: false,
      reason: `Direct SIP URI "${raw}" requires explicit allowlisting or LAN/loopback host`,
    };
  }

  const digits = raw.replace(/[\s().-]/g, '');
  if (digits.startsWith('+') && !digits.startsWith('+1')) {
    if (opts.nanpOnly !== false) {
      return {
        ok: false,
        reason: `International destination "${raw}" blocked by NANP-only toll-fraud policy`,
      };
    }
  }

  const clean = digits.replace(/^\+/, '');
  const ten = clean.length === 11 && clean.startsWith('1') ? clean.slice(1) : clean;
  if (!/^[2-9]\d{2}[2-9]\d{6}$/.test(ten)) {
    return {
      ok: false,
      reason: `"${raw}" is not a valid 10-digit NANP number (or 4443 voip.ms echo test)`,
    };
  }

  const npa = ten.slice(0, 3);
  const nxx = ten.slice(3, 6);
  if (PREMIUM_NPA.has(npa) || nxx === '976') {
    return {
      ok: false,
      reason: `Area code / prefix ${npa}-${nxx} blocked by premium-rate / toll-fraud guard`,
    };
  }

  return { ok: true, normalized: `1${ten}` };
}

/**
 * Decide whether an op is `'read'`, `'write'`, or `'irreversible'`.
 * Harness-enforced: the model can never downgrade an irreversible op.
 */
export function classifyOp(op) {
  switch (op.op) {
    case 'read':
    case 'list':
    case 'grep':
    case 'glob':
    case 'shard':
    case 'modem.devices':
    case 'voice.status':
    case 'browse.snapshot':
    case 'browse.find':
    case 'mail.status':
    case 'maneuver.list':
      return 'read';

    case 'write':
    case 'replace':
    case 'delete':
    case 'move':
    case 'tx':
    case 'voice.dtmf':
    case 'voice.listen':
    case 'voice.hangup':
    case 'voice.forward':
    case 'modem.decode':
    case 'browse.goto':
    case 'browse.fill':
    case 'browse.select':
    case 'browse.press':
    case 'browse.wait':
    case 'mail.poll':
    case 'journal.distill':
    case 'session.name':
      return 'write';

    case 'journal.print':
      return op.dryRun ? 'write' : 'irreversible';

    case 'shell':
    case 'voice.call':
    case 'voice.say':
    case 'modem.send':
    case 'mail.send':
    case 'maneuver.run':
      return 'irreversible';

    case 'browse.click':
      return COMMIT_CLICK_RE.test(op.target || op.text || op.name || '') ? 'irreversible' : 'write';

    default:
      return 'write';
  }
}

const GENERIC_VAULT_NAMESPACES = new Set([
  'api',
  'app',
  'auth',
  'admin',
  'cred',
  'creds',
  'db',
  'default',
  'dev',
  'env',
  'http',
  'identity',
  'jwt',
  'key',
  'keys',
  'local',
  'login',
  'mail',
  'modem',
  'oauth',
  'pass',
  'password',
  'prod',
  'rpc',
  'secret',
  'secrets',
  'service',
  'sip',
  'smtp',
  'ssh',
  'sso',
  'staging',
  'sync',
  'test',
  'token',
  'totp',
  'user',
  'vault',
  'vendor',
  'web',
  'webhook',
]);

/**
 * Evaluate whether a `@vault:<slug>` credential fill matches the live browser page origin.
 *
 * 1. If explicit allowed `origins` are bound to `slug` (`vault.bindOrigins('acme/pass', ['acme.com'])`),
 *    the live page hostname MUST equal or be a subdomain of one of those bound hosts.
 * 2. Otherwise, check vendor-namespace affinity: `acme/pass` matches `https://acme.example.com/...`
 *    (domain label `acme`), whereas filling `acme/pass` into `https://evil.xyz/...` or an unbound
 *    generic slug (`prod/password`) into an external page returns `match: false` so `executor.js`
 *    escalates `browse.fill` / `browse.select` to mandatory human approval (even when YOLO is ON!).
 *
 * @param {string} slug
 * @param {string} currentUrl
 * @param {{origins?: string[]}|null} [slugMeta]
 */
export function checkVaultOriginAffinity(slug, currentUrl, slugMeta = null) {
  const cleanSlug = String(slug || '').trim().replace(/^@vault:/, '');
  let parsed;
  try {
    parsed = new URL(String(currentUrl || '').trim());
  } catch {
    return {
      match: false,
      explicit: Boolean(slugMeta?.origins?.length),
      origin: '',
      host: '',
      reason: 'browser has no active http(s) page origin',
    };
  }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    return {
      match: false,
      explicit: Boolean(slugMeta?.origins?.length),
      origin: parsed.origin || '',
      host: '',
      reason: `unsupported browser protocol "${parsed.protocol}"`,
    };
  }

  const host = parsed.hostname.toLowerCase().replace(/\.$/, '');
  const bound = Array.isArray(slugMeta?.origins)
    ? slugMeta.origins.map((o) => String(o || '').toLowerCase().replace(/^\*\./, '').replace(/\.$/, '')).filter(Boolean)
    : [];

  if (bound.length > 0) {
    const matchedHost = bound.find((allowed) => host === allowed || host.endsWith(`.${allowed}`));
    if (matchedHost) {
      return {
        match: true,
        explicit: true,
        origin: parsed.origin,
        host,
        matchedRule: `bound origin ${matchedHost}`,
      };
    }
    return {
      match: false,
      explicit: true,
      origin: parsed.origin,
      host,
      reason: `page host "${host}" does not match bound origin(s) [${bound.join(', ')}]`,
    };
  }

  if (host === 'localhost' || host === '127.0.0.1' || host === '[::1]' || /^\d+\.\d+\.\d+\.\d+$/.test(host)) {
    return {
      match: false,
      explicit: false,
      origin: parsed.origin,
      host,
      reason: `unverified IP/loopback origin "${parsed.origin}" has no explicit /vault bind for @vault:${cleanSlug}`,
    };
  }

  const rawNs = cleanSlug.includes('/') ? cleanSlug.split('/')[0] : '';
  const normNs = rawNs.toLowerCase().replace(/[^a-z0-9]/g, '');
  if (normNs.length >= 3 && !GENERIC_VAULT_NAMESPACES.has(normNs)) {
    const hostLabels = host
      .split('.')
      .slice(0, -1) // exclude TLD (`.com`, `.org`, `.io`) from matching namespace
      .map((lbl) => lbl.replace(/[^a-z0-9]/g, ''))
      .filter(Boolean);
    if (hostLabels.includes(normNs)) {
      return {
        match: true,
        explicit: false,
        origin: parsed.origin,
        host,
        matchedRule: `namespace "${rawNs}" matches host "${host}"`,
      };
    }
  }

  return {
    match: false,
    explicit: false,
    origin: parsed.origin,
    host,
    reason: `page host "${host}" does not match @vault:${cleanSlug} (bind explicitly with \`/vault bind ${cleanSlug} ${host}\`)`,
  };
}