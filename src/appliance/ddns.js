/**
 * Zero-Dependency Public IPv4 Detector & Dynamic DNS Heartbeat (`src/appliance/ddns.js`).
 *
 * Why this exists:
 *   1. `voip.ms` REST API (`ip_not_enabled`) requires whitelisting the caller's exact public IPv4
 *      (or `0.0.0.0` temporarily during 1-time provisioning) — `voip.ms` does NOT resolve DDNS
 *      hostnames in its REST API IP whitelist! Showing the user's exact live public IPv4 with a
 *      1-click Copy button eliminates guesswork (especially on dual-stack IPv6/IPv4 networks).
 *   2. Once provisioned, SIP `REGISTER` keepalives handle dynamic home IPs natively with zero DDNS.
 *   3. Where Dynamic DNS *is* critical on a home Pi 4 / Pi 5 is **WireGuard remote phone access**
 *      (reaching `app.html` for 1-tap approvals when away from home Wi-Fi). `DynamicDnsUpdater`
 *      keeps a **DuckDNS** or **Cloudflare DNS** `A` record synced automatically whenever the home
 *      ISP rotates the public IPv4 — no manual `ddclient` SSH setup required!
 */
import fs from 'node:fs';
import path from 'node:path';

const IPV4_RE = /^(?:\d{1,3}\.){3}\d{1,3}$/;

/**
 * Detect this machine's outbound public IPv4 address (specifically IPv4, which `voip.ms` checks).
 *
 * @param {{fetchImpl?: typeof fetch, timeoutMs?: number}} [opts]
 * @returns {Promise<string|null>}
 */
export async function detectPublicIpv4({ fetchImpl = fetch, timeoutMs = 2500 } = {}) {
  const endpoints = [
    { url: 'https://api4.ipify.org?format=json', kind: 'json' },
    { url: 'https://ipv4.icanhazip.com', kind: 'text' },
  ];

  for (const ep of endpoints) {
    try {
      const res = await fetchImpl(ep.url, {
        method: 'GET',
        headers: { Accept: ep.kind === 'json' ? 'application/json' : 'text/plain' },
        signal: AbortSignal.timeout(timeoutMs),
      });
      if (!res?.ok) continue;
      const candidate =
        ep.kind === 'json'
          ? String((await res.json())?.ip || '').trim()
          : String(await res.text()).trim();
      if (IPV4_RE.test(candidate)) return candidate;
    } catch {
      /* try next endpoint */
    }
  }
  return null;
}

export class DynamicDnsUpdater {
  /**
   * @param {{
   *   home: string,
   *   vault?: import('../vault/vault.js').Vault | null,
   *   fetchImpl?: typeof fetch,
   *   intervalMs?: number
   * }} opts
   */
  constructor({ home, vault = null, fetchImpl = fetch, intervalMs = 5 * 60 * 1000 }) {
    this.home = home;
    this.vault = vault;
    this.fetchImpl = fetchImpl;
    this.intervalMs = intervalMs;
    this.configFile = path.join(home, 'ddns.json');
    this.timer = null;
    this.state = this.#load();
  }

  #load() {
    try {
      if (fs.existsSync(this.configFile)) {
        return JSON.parse(fs.readFileSync(this.configFile, 'utf8'));
      }
    } catch {
      /* ignore */
    }
    return {
      enabled: false,
      provider: 'duckdns', // 'duckdns' | 'cloudflare'
      domain: '',          // e.g. 'myhomebaffle' (or 'myhomebaffle.duckdns.org' / 'vpn.example.com')
      zoneId: '',          // cloudflare zone id
      recordId: '',        // cloudflare dns record id (auto-discovered if blank)
      tokenRef: '',        // '@vault:ddns/token' or fallback
      lastIp: null,
      lastUpdatedAt: null,
      lastError: null,
    };
  }

  #save() {
    fs.mkdirSync(this.home, { recursive: true });
    const tmp = `${this.configFile}.tmp.${process.pid}`;
    fs.writeFileSync(tmp, JSON.stringify(this.state, null, 2) + '\n', { mode: 0o600 });
    fs.renameSync(tmp, this.configFile);
  }

  publicStatus() {
    const { tokenRef, ...rest } = this.state;
    return {
      ...rest,
      tokenConfigured: Boolean(tokenRef),
    };
  }

  async configure({ enabled = true, provider = 'duckdns', domain = '', token = '', zoneId = '' } = {}) {
    this.state.enabled = Boolean(enabled);
    this.state.provider = provider === 'cloudflare' ? 'cloudflare' : 'duckdns';
    if (domain !== undefined) this.state.domain = String(domain).trim();
    if (zoneId !== undefined) this.state.zoneId = String(zoneId).trim();

    if (token && String(token).trim()) {
      const cleanTok = String(token).trim();
      if (this.vault?.unlocked) {
        await this.vault.set('ddns/token', cleanTok);
        this.state.tokenRef = '@vault:ddns/token';
      } else {
        this.state.tokenRef = cleanTok;
      }
    }
    this.#save();
    if (this.state.enabled) {
      this.start();
      return this.syncNow({ force: true });
    }
    this.stop();
    return this.publicStatus();
  }

  #resolveToken() {
    const ref = this.state.tokenRef || '';
    if (ref === '@vault:ddns/token') {
      return this.vault?.unlocked && this.vault.has('ddns/token') ? this.vault.get('ddns/token') : '';
    }
    return ref;
  }

  async syncNow({ force = false, ipOverride = '' } = {}) {
    if (!this.state.enabled) {
      return { ok: false, skipped: true, reason: 'DDNS disabled', status: this.publicStatus() };
    }
    const token = this.#resolveToken();
    if (!token || !this.state.domain) {
      this.state.lastError = this.vault && !this.vault.unlocked
        ? 'Vault locked — unlock vault to sync DDNS'
        : 'Missing DDNS domain or token';
      this.#save();
      return { ok: false, error: this.state.lastError, status: this.publicStatus() };
    }

    const currentIp = ipOverride || (await detectPublicIpv4({ fetchImpl: this.fetchImpl }));
    if (!currentIp) {
      this.state.lastError = 'Could not detect public IPv4';
      this.#save();
      return { ok: false, error: this.state.lastError, status: this.publicStatus() };
    }

    if (!force && this.state.lastIp === currentIp && !this.state.lastError) {
      return { ok: true, unchanged: true, ip: currentIp, status: this.publicStatus() };
    }

    try {
      if (this.state.provider === 'duckdns') {
        const sub = this.state.domain.replace(/\.duckdns\.org$/i, '').trim();
        const url = `https://www.duckdns.org/update?domains=${encodeURIComponent(sub)}&token=${encodeURIComponent(token)}&ip=${encodeURIComponent(currentIp)}`;
        const res = await this.fetchImpl(url, { method: 'GET', signal: AbortSignal.timeout(10_000) });
        const body = res.ok ? String(await res.text()).trim() : `HTTP_${res.status}`;
        if (!body.startsWith('OK')) {
          throw new Error(`DuckDNS update rejected (${body}) — check subdomain & DuckDNS token`);
        }
      } else if (this.state.provider === 'cloudflare') {
        if (!this.state.zoneId) throw new Error('Cloudflare DDNS requires Zone ID');
        const headers = {
          Authorization: `Bearer ${token}`,
          'Content-Type': 'application/json',
        };
        let recId = this.state.recordId;
        if (!recId) {
          const listUrl = `https://api.cloudflare.com/client/v4/zones/${encodeURIComponent(this.state.zoneId)}/dns_records?type=A&name=${encodeURIComponent(this.state.domain)}`;
          const lr = await this.fetchImpl(listUrl, { method: 'GET', headers, signal: AbortSignal.timeout(10_000) });
          const lj = await lr.json();
          recId = lj?.result?.[0]?.id || '';
          this.state.recordId = recId;
        }
        const endpoint = recId
          ? `https://api.cloudflare.com/client/v4/zones/${encodeURIComponent(this.state.zoneId)}/dns_records/${encodeURIComponent(recId)}`
          : `https://api.cloudflare.com/client/v4/zones/${encodeURIComponent(this.state.zoneId)}/dns_records`;
        const cr = await this.fetchImpl(endpoint, {
          method: recId ? 'PUT' : 'POST',
          headers,
          body: JSON.stringify({ type: 'A', name: this.state.domain, content: currentIp, ttl: 120, proxied: false }),
          signal: AbortSignal.timeout(10_000),
        });
        const cj = await cr.json();
        if (!cj?.success) {
          throw new Error(`Cloudflare DNS API error: ${cj?.errors?.[0]?.message || cr.status}`);
        }
        if (cj.result?.id) this.state.recordId = cj.result.id;
      }

      this.state.lastIp = currentIp;
      this.state.lastUpdatedAt = new Date().toISOString();
      this.state.lastError = null;
      this.#save();
      return { ok: true, updated: true, ip: currentIp, status: this.publicStatus() };
    } catch (err) {
      this.state.lastError = err.message;
      this.#save();
      return { ok: false, error: err.message, status: this.publicStatus() };
    }
  }

  start() {
    this.stop();
    if (!this.state.enabled) return;
    this.timer = setInterval(() => {
      void this.syncNow().catch(() => {});
    }, this.intervalMs);
    this.timer.unref?.();
  }

  stop() {
    if (this.timer) {
      clearInterval(this.timer);
      this.timer = null;
    }
  }
}