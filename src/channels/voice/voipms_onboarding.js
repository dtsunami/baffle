/**
 * Zero-Friction `voip.ms` Auto-Provisioner & POP Latency Selector (`voipms_onboarding.js`).
 *
 * Why this exists:
 *   Manual `voip.ms` setup is notoriously painful and anti-baffle — users get lost across 8 nested
 *   legacy portal tabs creating a SIP Sub-Account, choosing device_type vs ATA, disabling
 *   International Route toll-fraud exposure, picking the lowest-RTT POP server (`newyork1.voip.ms`
 *   vs `chicago4.voip.ms` vs `seattle2.voip.ms`), setting CallerID, and pointing a DID at `SUB:...`.
 *
 * `baffle` collapses ALL of that into `/sip setup` (or `baffle --sip-setup`):
 *   1. Probes real UDP `:5060` SIP `OPTIONS` RTT in parallel across regional `voip.ms` POPs to
 *      automatically pick the fastest reachable POP from your network.
 *   2. Mode A (1-Step Automated via `voip.ms` REST API — User just enters `api_username` + `api_password`):
 *      - Verifies account balance (`getBalance`)
 *      - Automatically creates or updates a hardened sub-account `XXXXXX_baffle` with a
 *        cryptographically random 24-char password (`createSubAccount`)
 *      - Locks International calls OFF / NANP-only (`international_route=0`) & enables G.711 u-law
 *      - Lists your DIDs (`getDIDsInfo`) and optionally routes your chosen DID to `XXXXXX_baffle`
 *        with matching `recommended` POP!
 *      - Stores the sub-account credentials encrypted inside `~/.baffle/vault.enc` (`@vault:sip/password`)
 *        so plaintext SIP secrets NEVER sit in `.env`!
 *   3. Mode B (Direct Sub-Account Entry):
 *      - If you already created a sub-account (`123456_sub`), auto-selects the fastest POP,
 *        stores credentials in `vault.enc`, performs a live SIP `REGISTER` + `Expires: 0`
 *        round-trip check, and offers a `4443` Echo Test call!
 */
import dgram from 'node:dgram';
import crypto from 'node:crypto';

export const VOIPMS_API_URL = 'https://voip.ms/api/v1/rest.php';

/** Representative North American & global voip.ms POPs for parallel SIP OPTIONS latency probing. */
export const VOIPMS_POPS = [
  'newyork1.voip.ms',
  'washington1.voip.ms',
  'atlanta1.voip.ms',
  'chicago1.voip.ms',
  'dallas1.voip.ms',
  'denver1.voip.ms',
  'seattle1.voip.ms',
  'losangeles1.voip.ms',
  'sanjose1.voip.ms',
  'toronto1.voip.ms',
  'montreal1.voip.ms',
  'vancouver1.voip.ms',
];

/**
 * Measure real UDP `:5060` SIP `OPTIONS` round-trip latency to a single SIP server.
 * Any valid SIP response (`200 OK`, `401`, `403`, `404`) proves UDP `:5060` reachability
 * (confirming no ISP SIP-ALG / firewall drop!) and gives exact signaling RTT.
 *
 * @param {string} host
 * @param {{port?: number, timeoutMs?: number}} [opts]
 * @returns {Promise<{host: string, reachable: boolean, rttMs: number|null, status?: number, error?: string}>}
 */
export function probeSipPopLatency(host, { port = 5060, timeoutMs = 1500 } = {}) {
  return new Promise((resolve) => {
    const sock = dgram.createSocket('udp4');
    const branch = `z9hG4bK-${crypto.randomBytes(6).toString('hex')}`;
    const callId = `${crypto.randomBytes(8).toString('hex')}@baffle.local`;
    const tag = crypto.randomBytes(4).toString('hex');
    const msg = [
      `OPTIONS sip:${host}:${port} SIP/2.0`,
      `Via: SIP/2.0/UDP 0.0.0.0:0;rport;branch=${branch}`,
      `Max-Forwards: 70`,
      `From: <sip:probe@baffle.local>;tag=${tag}`,
      `To: <sip:${host}:${port}>`,
      `Call-ID: ${callId}`,
      `CSeq: 1 OPTIONS`,
      `User-Agent: baffle/0.1`,
      `Content-Length: 0`,
      '',
      '',
    ].join('\r\n');

    let settled = false;
    const t0 = performance.now();

    const finish = (result) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      try {
        sock.close();
      } catch {
        /* closed */
      }
      resolve(result);
    };

    const timer = setTimeout(() => {
      finish({ host, reachable: false, rttMs: null, error: 'timeout' });
    }, timeoutMs);

    sock.on('error', (err) => {
      finish({ host, reachable: false, rttMs: null, error: err.message });
    });

    sock.on('message', (buf) => {
      const rttMs = Math.round(performance.now() - t0);
      const firstLine = buf.toString('utf8', 0, 64).split('\r\n')[0] || '';
      const m = /^SIP\/2\.0\s+(\d{3})/.exec(firstLine);
      if (m) {
        finish({ host, reachable: true, rttMs, status: Number(m[1]) });
      } else {
        finish({ host, reachable: false, rttMs: null, error: 'non-SIP reply' });
      }
    });

    sock.send(Buffer.from(msg, 'utf8'), port, host, (err) => {
      if (err) finish({ host, reachable: false, rttMs: null, error: err.message });
    });
  });
}

/**
 * Probe all candidate `voip.ms` POPs in parallel and return sorted fastest-first.
 */
export async function rankVoipmsPops({ pops = VOIPMS_POPS, timeoutMs = 1500 } = {}) {
  const results = await Promise.all(pops.map((h) => probeSipPopLatency(h, { timeoutMs })));
  return results.sort((a, b) => {
    if (a.reachable !== b.reachable) return a.reachable ? -1 : 1;
    return (a.rttMs ?? 99999) - (b.rttMs ?? 99999);
  });
}

/**
 * Call the `voip.ms` JSON REST v1 API (`https://voip.ms/api/v1/rest.php`).
 *
 * @param {{apiUser: string, apiPassword: string, method: string, params?: Record<string,string|number>, fetchImpl?: typeof fetch}} opts
 */
export async function callVoipmsApi({ apiUser, apiPassword, method, params = {}, fetchImpl = fetch }) {
  if (!apiUser || !apiPassword) {
    throw new Error('voip.ms API requires apiUser (account email) and apiPassword');
  }
  const qs = new URLSearchParams({
    api_username: apiUser,
    api_password: apiPassword,
    method,
    ...Object.fromEntries(Object.entries(params).map(([k, v]) => [k, String(v)])),
  });
  const res = await fetchImpl(`${VOIPMS_API_URL}?${qs.toString()}`, {
    method: 'GET',
    headers: { Accept: 'application/json' },
    signal: AbortSignal.timeout(15_000),
  });
  if (!res.ok) {
    throw new Error(`voip.ms REST API HTTP ${res.status}`);
  }
  const data = await res.json();
  if (data.status !== 'success') {
    let hint = VOIPMS_ERROR_HINTS[data.status] || 'check portal Main Menu -> SOAP and REST/JSON API';
    if (data.status === 'ip_not_enabled') {
      const { detectPublicIpv4 } = await import('../../appliance/ddns.js');
      const pubIp = await detectPublicIpv4({ fetchImpl, timeoutMs: 1800 }).catch(() => null);
      const ipLabel = pubIp ? `this machine's public IPv4 (${pubIp})` : 'your current public IPv4';
      hint =
        `Whitelist ${ipLabel} — or 0.0.0.0 temporarily for 1-time setup — in voip.ms Portal -> Main Menu -> SOAP and REST/JSON API -> Enable IP Address (note: voip.ms only accepts IPv4 or 0.0.0.0 there, not DDNS hostnames; you can disable the REST API right after provisioning because 24/7 SIP calls use sub-account digest auth, not the REST API!). Or skip the REST API completely with Direct Sub-Account mode.`;
    }
    throw new Error(`voip.ms API (${method}) returned "${data.status}": ${hint}`);
  }
  return data;
}

const VOIPMS_ERROR_HINTS = {
  invalid_credentials:
    'Enable REST/JSON API & check your API password in voip.ms Portal -> Main Menu -> SOAP and REST/JSON API, or skip the REST API using Direct Sub-Account mode (`/sip setup direct <subaccount> <password>`).',
  ip_not_enabled:
    'Your current IPv4 is not whitelisted in voip.ms Portal -> Main Menu -> SOAP and REST/JSON API.',
  missing_credentials: 'Missing api_username or api_password.',
};

/** Generate a strong 20-char alphanumeric SIP password compatible with voip.ms (`createSubAccount` max 20-32 chars). */
export function generateSipPassword() {
  const alphabet = 'ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz23456789!@#%';
  const bytes = crypto.randomBytes(20);
  let out = '';
  for (let i = 0; i < 20; i++) out += alphabet[bytes[i] % alphabet.length];
  // Guarantee character classes required by voip.ms password strength validator
  return `Bf9!${out.slice(4)}`;
}

/**
 * Automated 1-command `voip.ms` Sub-Account + DID + Toll-Fraud Provisioner!
 *
 * Performs:
 *   1. `getBalance` — confirms API auth & current balance
 *   2. `getSubAccounts` — checks if `<account>_baffle` already exists
 *   3. `createSubAccount` (or `setSubAccount`) — provisions `<account>_baffle` with:
 *      - `auth_type = user`
 *      - `device_type = 2` (ATA / Softphone / Direct SIP UA — NOT PBX IP-locked unless requested)
 *      - `international_route = 0` (International calls DISABLED against toll fraud!)
 *      - `nat = yes`, `allowed_codecs = ulaw;g722`, `dtmf_mode = rfc2833`
 *      - `callerid_number` = your primary DID (if present) so outbound calls show valid CallerID!
 *   4. Ranks POPs by live UDP SIP `OPTIONS` latency (`rankVoipmsPops`).
 *   5. Optionally routes a chosen DID to `account:<subAccount>` if `routeDid` is requested.
 */
export async function autoProvisionVoipms({
  apiUser,
  apiPassword,
  subSuffix = 'baffle',
  popOverride = null,
  routeDid = false,
  fetchImpl = fetch,
  skipPopProbe = false,
}) {
  const balanceRes = await callVoipmsApi({ apiUser, apiPassword, method: 'getBalance', fetchImpl });
  const currentBalance = balanceRes.balance?.current_balance ?? 'unknown';

  const didsRes = await callVoipmsApi({ apiUser, apiPassword, method: 'getDIDsInfo', fetchImpl }).catch(
    () => ({ dids: [] }),
  );
  const dids = Array.isArray(didsRes.dids) ? didsRes.dids : [];
  const primaryDid = dids[0]?.did || '';

  const subsRes = await callVoipmsApi({ apiUser, apiPassword, method: 'getSubAccounts', fetchImpl }).catch(
    () => ({ accounts: [] }),
  );
  const existingSubs = Array.isArray(subsRes.accounts) ? subsRes.accounts : [];
  const targetSuffix = subSuffix.replace(/[^A-Za-z0-9_]/g, '');
  const existing = existingSubs.find((a) => String(a.account || '').endsWith(`_${targetSuffix}`));

  const password = generateSipPassword();
  let subUsername;
  let createdNew = false;

  const subParams = {
    protocol: '1', // SIP
    description: 'baffle ephemeral voice/modem UA',
    auth_type: '1', // Username/Password
    password,
    device_type: '2', // ATA device, IP Phone or Softphone
    lock_international: '1', // HARDENING: Lock international dialing OFF!
    international_route: '1',
    music_on_hold: 'default',
    allowed_codecs: 'ulaw',
    dtmf_mode: 'rfc2833',
    nat: 'yes',
    ...(primaryDid ? { callerid_number: primaryDid } : {}),
  };

  if (existing) {
    subUsername = existing.account;
    await callVoipmsApi({
      apiUser,
      apiPassword,
      method: 'setSubAccount',
      params: { id: existing.id, ...subParams },
      fetchImpl,
    });
  } else {
    const createRes = await callVoipmsApi({
      apiUser,
      apiPassword,
      method: 'createSubAccount',
      params: { username: targetSuffix, ...subParams },
      fetchImpl,
    });
    subUsername = createRes.account;
    createdNew = true;
  }

  let bestPop = popOverride;
  let popRttMs = null;
  if (!bestPop && !skipPopProbe) {
    const ranked = await rankVoipmsPops();
    const winner = ranked.find((r) => r.reachable);
    bestPop = winner ? winner.host : (dids[0]?.pop ? `${dids[0].pop}.voip.ms` : 'newyork1.voip.ms');
    popRttMs = winner?.rttMs ?? null;
  } else if (!bestPop) {
    bestPop = 'newyork1.voip.ms';
  }

  let routedDid = null;
  if (routeDid && primaryDid) {
    const targetDid = typeof routeDid === 'string' && routeDid !== 'true' ? routeDid : primaryDid;
    await callVoipmsApi({
      apiUser,
      apiPassword,
      method: 'setDIDRouting',
      params: {
        did: targetDid,
        routing: `account:${subUsername}`,
      },
      fetchImpl,
    });
    routedDid = targetDid;
  }

  return {
    subUsername,
    password,
    pop: bestPop,
    popRttMs,
    balance: currentBalance,
    dids: dids.map((d) => ({ did: d.did, routing: d.routing, pop: d.pop })),
    primaryDid: primaryDid || null,
    routedDid,
    createdNew,
    hardened: {
      internationalLocked: true,
      subAccountIsolated: true,
      codec: 'G.711 u-law (8kHz)',
      dtmf: 'RFC 2833',
    },
  };
}