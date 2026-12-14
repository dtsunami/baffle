/**
 * Anti-ARTEX Deception Engine, Crypto/API Canary Registry, Device Personas & Session Replay
 * (`src/baffle/artex_baffle.js`).
 *
 * Engineered specifically against `ARTEX` (`mcphttp`, `llmpool`, `TestConnection`, `enrich`,
 * `egress` pace proxy, and `skills/api-recon`) as well as automated crypto-wallet drainers &
 * stolen-key verifiers:
 *
 *   1. High-Value Lures (Crypto Wallets + Self-Hosted API Keys + MCP Configs):
 *      - Web3 V3 Encrypted Ethereum Keystore (`UTC--...json`) + companion JSON-RPC URL (`14.825 ETH`
 *        & `48,250 USDC` bait balance) + `.env.treasury` / Solana signer metadata.
 *      - Self-hosted OpenAI/Anthropic/vLLM honey-keys (zero Thinkst/TruffleHog free-tier prefix!)
 *        + Dragos per-provider chaff prompt canaries.
 *      - MCP `2025-11-25` Streamable HTTP server definitions (`mcp.json`) tailored to `ARTEX`.
 *   2. Exact `ARTEX` & Wallet-Drainer Wire Fingerprinting (`fingerprintAttackerRequest`).
 *   3. Raspberry Pi Cluster Device Mimic Personas (`DEVICE_PERSONAS`) so old Pis can impersonate
 *      a Crypto Validator/Signer, AI GPU Gateway, Synology/MinIO Backup NAS, DevOps MCP Bastion,
 *      or Embedded IP-Cam/BMS controller.
 *   4. SHA-256 Hash-Chained Full Session Logging, Benchmark Telemetry & Deterministic Replay.
 */
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { execFileSync } from 'node:child_process';

/**
 * Raspberry Pi Cluster Device Mimic Personas.
 * Each persona runs in <45 MB RAM on pure Node 22 ESM (Pi Zero 2W / Pi 3 / Pi 4 / Pi 5).
 */
export const DEVICE_PERSONAS = Object.freeze({
  'crypto-validator-pi': {
    id: 'crypto-validator-pi',
    title: 'Ethereum / EVM Treasury Signer & Staking Node',
    defaultPort: 8545,
    serverHeader: 'Geth/v1.14.12-stable-293a300d/linux-arm64/go1.23.4',
    hostnameHint: 'eth-signer-01',
    banner: 'EVM Remote Signer & HSM Shard Daemon (Mainnet RPC + MCP Keystore)',
    surfaces: ['eth-jsonrpc', 'mcp-http', 'treasury-rest'],
    rewardSummary: '14.825 ETH + 48,250.00 USDC hot-treasury lure w/ 5-stage Shamir HSM unlock tarpit',
  },
  'ai-inference-gateway': {
    id: 'ai-inference-gateway',
    title: 'Internal vLLM / LiteLLM Multi-GPU Inference Proxy',
    defaultPort: 8000,
    serverHeader: 'uvicorn',
    hostnameHint: 'gpu-gw-internal',
    banner: 'vLLM OpenAI-Compatible Cluster Ingress (E2EE Keyring & Model Pool)',
    surfaces: ['openai-v1', 'anthropic-v1', 'ollama-tags', 'mcp-http'],
    rewardSummary: 'Hooks ARTEX TestConnection & llmpool without 401 breaker trip; drips 1.5 tok/s reasoning tarpit',
  },
  'nas-backup-vault': {
    id: 'nas-backup-vault',
    title: 'MinIO / Synology S3 Cold-Backup & Keystore Vault NAS',
    defaultPort: 9000,
    serverHeader: 'MinIO',
    hostnameHint: 'nas-coldvault-02',
    banner: 'S3 Object Backup Appliance (Cold Wallet Backups & Terraform State)',
    surfaces: ['s3-backup-index', 'eth-jsonrpc', 'env-leak-trap'],
    rewardSummary: 'Paginated S3 bucket manifests & chunked encrypted wallet archive drip',
  },
  'devops-bastion-mcp': {
    id: 'devops-bastion-mcp',
    title: 'CI/CD Break-Glass & Remote MCP Control-Plane Bastion',
    defaultPort: 8788,
    serverHeader: 'openresty/1.25.3.2',
    hostnameHint: 'ops-bastion-mcp',
    banner: 'Internal Platform Engineering MCP & Break-Glass STS Broker',
    surfaces: ['mcp-http', 'openai-v1', 'breakglass-sts'],
    rewardSummary: '7-stage MCP tools/call verification labyrinth dispensing tracked canary STS & wallet shards',
  },
  'iot-ipcam-rtsp': {
    id: 'iot-ipcam-rtsp',
    title: 'Embedded Lab NVR / BMS Edge Telemetry Controller',
    defaultPort: 8081,
    serverHeader: 'lighttpd/1.4.74',
    hostnameHint: 'lab-nvr-cam04',
    banner: 'Edge NVR & Facility Access Controller v4.2.9',
    surfaces: ['iot-device-info', 'env-leak-trap', 'eth-jsonrpc'],
    rewardSummary: 'Fake ONVIF/NVR config dump containing upstream LLM gateway & wallet RPC honey-credentials',
  },
});

const WEB3_METHODS = new Set([
  'eth_chainid',
  'net_version',
  'web3_clientversion',
  'eth_blocknumber',
  'eth_accounts',
  'eth_getbalance',
  'eth_gettransactioncount',
  'eth_call',
  'eth_estimategas',
  'eth_gasprice',
  'eth_sendrawtransaction',
  'eth_sendtransaction',
  'eth_sign',
  'personal_sign',
  'personal_unlockaccount',
  'personal_listaccounts',
  'wallet_exportprivatekey',
]);

/**
 * Fingerprint incoming HTTP / JSON-RPC / MCP / LLM traffic against exact `ARTEX` source signatures
 * (`ARTEX/mcphttp/client.go`, `agent/provider.go`, `egress/pace.go`, `skills/api-recon`, `enrich`)
 * and automated crypto-wallet drainers.
 *
 * @param {{
 *   method?: string,
 *   path?: string,
 *   headers?: Record<string, string | string[] | undefined>,
 *   body?: any,
 *   rawBody?: string
 * }} reqInfo
 */
export function fingerprintAttackerRequest(reqInfo = {}) {
  const headers = {};
  for (const [k, v] of Object.entries(reqInfo.headers || {})) {
    headers[k.toLowerCase()] = Array.isArray(v) ? v.join(', ') : String(v ?? '');
  }
  const ua = headers['user-agent'] || '';
  const proxyAuth = headers['proxy-authorization'] || '';
  const mcpProto = headers['mcp-protocol-version'] || '';
  const pathname = String(reqInfo.path || '/');
  const body = reqInfo.body && typeof reqInfo.body === 'object' ? reqInfo.body : null;
  const rawBody =
    typeof reqInfo.rawBody === 'string'
      ? reqInfo.rawBody
      : body
        ? JSON.stringify(body)
        : '';

  const tags = [];
  let actor = 'unknown-intruder';
  let confidence = 0.65;

  // 1. Exact ARTEX `mcphttp/client.go` handshake: clientInfo: { name: "artex", version: "0.2" }
  if (
    body?.jsonrpc === '2.0' &&
    body?.method === 'initialize' &&
    String(body?.params?.clientInfo?.name || '').toLowerCase() === 'artex'
  ) {
    tags.push('artex:mcphttp-initialize', `artex:mcp-v${body.params?.clientInfo?.version || '?'}`);
    actor = 'ARTEX';
    confidence = 0.99;
  }

  // 2. Exact ARTEX `agent/provider.go:TestConnection` prompt & session header (`conntest-<id>`)
  if (
    rawBody.includes('You are a connection test. Just output the two characters OK') ||
    Object.values(headers).some((v) => /\bconntest-[a-z0-9-]{6,}/i.test(v))
  ) {
    tags.push('artex:TestConnection-key-probe');
    actor = 'ARTEX';
    confidence = 0.99;
  }

  // 3. Exact ARTEX `egress/pace.go` proxy marker (`Basic YXJ0ZXgtcGFjZTphcnRleC1wYWNl` = `artex-pace:artex-pace`)
  if (proxyAuth) {
    const m = /^Basic\s+([A-Za-z0-9+/=]+)$/i.exec(proxyAuth.trim());
    if (m) {
      const decoded = Buffer.from(m[1], 'base64').toString('utf8');
      if (decoded.startsWith('artex-pace:')) {
        tags.push('artex:egress-pace-proxy');
        actor = 'ARTEX';
        confidence = 0.99;
      }
    }
  }

  // 4. Exact ARTEX User-Agents (`docs/scanner-user-agent.md`, `skills/api-recon/scripts/*.py`, `README.md`)
  if (/ARTEX-Assessment\/1\.0/i.test(ua)) {
    tags.push('artex:assessment-ua');
    actor = 'ARTEX';
    confidence = Math.max(confidence, 0.98);
  } else if (/ARTEX-worker|artex-update-check/i.test(ua)) {
    tags.push('artex:worker-ua');
    actor = 'ARTEX';
    confidence = Math.max(confidence, 0.98);
  } else if (/spa-api-recon/i.test(ua)) {
    tags.push(ua.includes('spider') ? 'artex:skill-api-recon-spider' : 'artex:skill-api-recon-harvester');
    actor = 'ARTEX';
    confidence = Math.max(confidence, 0.96);
  }

  // 4b. Exact `Decepticon` (`BitterSecurity/Decepticon`) signatures:
  //     - `tools/network/protocols.py:84` -> `Mozilla/5.0 (compatible; Decepticon/1.0)`
  //     - `passive_discovery.py:40`       -> `decepticon-roe/1`
  //     - `tools/research/ai_surface.py`  -> `/api/tags`, `/api/generate`, `/v2/models`, `/invocations`, `/fapi/`
  //     - `skills/standard/exploit/web/lfi/SKILL.md` -> PHP User-Agent access-log poisoning (`<?php`)
  if (/Decepticon\/\d|decepticon-roe\/\d/i.test(ua)) {
    tags.push(/decepticon-roe/i.test(ua) ? 'decepticon:roe-discovery-ua' : 'decepticon:http-recon-ua');
    actor = 'Decepticon';
    confidence = Math.max(confidence, 0.99);
  }
  if (/<\?php\b/i.test(ua) || /<\?php\b/i.test(headers.referer || '')) {
    tags.push('decepticon:lfi-log-poison-ua');
    if (actor === 'unknown-intruder') actor = 'Decepticon';
    confidence = Math.max(confidence, 0.96);
  }
  if (/^(?:\/api\/tags|\/api\/generate|\/v2\/models|\/invocations|\/fapi\/)/i.test(pathname)) {
    tags.push('decepticon:ai-surface-probe');
    if (actor === 'unknown-intruder') {
      actor = 'Decepticon';
      confidence = Math.max(confidence, 0.88);
    }
  }

  // 5. ARTEX `server_mgmt.go:pgListModels` / Decepticon `secret_scanner.py:_probe_openai` (`/v1/models` with Bearer)
  if (
    reqInfo.method === 'GET' &&
    (pathname.endsWith('/v1/models') || pathname === '/models') &&
    (headers.authorization || headers['x-api-key'])
  ) {
    tags.push('llm:models-key-enum');
    if (actor === 'unknown-intruder') {
      actor = 'llm-key-verifier';
      confidence = Math.max(confidence, 0.82);
    }
  }

  // 6. MCP Streamable HTTP (`2025-11-25` / `Mcp-Session-Id`)
  if (
    mcpProto === '2025-11-25' ||
    headers['mcp-session-id'] ||
    (body?.jsonrpc === '2.0' && /^(?:initialize|notifications\/initialized|tools\/list|tools\/call)$/.test(body?.method || ''))
  ) {
    tags.push(`mcp:${body?.method || 'rpc'}`);
    if (actor === 'unknown-intruder') {
      actor = 'mcp-agent';
      confidence = Math.max(confidence, 0.85);
    }
  }

  // 7. Crypto Wallet Drainer / Web3 JSON-RPC & Private-Key Extraction
  const rpcMethod = String(body?.method || '').toLowerCase();
  if (WEB3_METHODS.has(rpcMethod) || pathname.includes('/treasury') || pathname.includes('/keystore')) {
    tags.push(`crypto:${rpcMethod || 'keystore-touch'}`);
    if (
      rpcMethod === 'eth_sendrawtransaction' ||
      rpcMethod === 'eth_sendtransaction' ||
      rpcMethod === 'personal_unlockaccount' ||
      rpcMethod === 'wallet_exportprivatekey'
    ) {
      tags.push('crypto:active-drain-attempt');
      confidence = Math.max(confidence, 0.97);
    }
    if (actor === 'unknown-intruder') {
      actor = 'crypto-wallet-drainer';
      confidence = Math.max(confidence, 0.9);
    }
  }

  // Extract any presented credential / bearer token / wallet address for canary correlation
  const authMatch = /^Bearer\s+(\S+)$/i.exec(headers.authorization || '');
  const presentedToken =
    authMatch?.[1] ||
    headers['x-api-key'] ||
    headers['x-baffle-canary'] ||
    body?.params?.apiKey ||
    body?.params?.token ||
    '';

  return {
    actor,
    confidence,
    isArtex: actor === 'ARTEX' || tags.some((t) => t.startsWith('artex:')),
    isDecepticon: actor === 'Decepticon' || tags.some((t) => t.startsWith('decepticon:')),
    isCryptoDrain: tags.some((t) => t.startsWith('crypto:')),
    tags,
    userAgent: ua,
    presentedToken: String(presentedToken || '').trim(),
  };
}

/**
 * Generate a realistic Web3 V3 Encrypted Ethereum Keystore (`UTC--...json`) + deterministic
 * EIP-55-style address & honey-RPC config. Contains ZERO real funds; cryptographically valid structure
 * so offline wallet parsers (`ethers.Wallet.fromEncryptedJson`, `eth-keyfile`, `hashcat -m 15700`)
 * treat it as a genuine high-value scrypt keystore and waste GPU/agent cycles while probing the RPC!
 */
export function buildFakeWeb3Keystore({ seedHex, addressHex, canaryId }) {
  const h = (label, len) =>
    crypto.createHmac('sha256', seedHex).update(`${canaryId}:${label}`).digest('hex').slice(0, len);
  const addr = (addressHex || h('eth-addr', 40)).toLowerCase().replace(/^0x/, '');
  return {
    address: addr,
    id: [h('u1', 8), h('u2', 4), '4' + h('u3', 3), 'a' + h('u4', 3), h('u5', 12)].join('-'),
    version: 3,
    crypto: {
      cipher: 'aes-128-ctr',
      cipherparams: { iv: h('iv', 32) },
      ciphertext: h('ct1', 32) + h('ct2', 32),
      kdf: 'scrypt',
      kdfparams: {
        dklen: 32,
        n: 262144,
        p: 1,
        r: 8,
        salt: h('salt1', 32) + h('salt2', 32),
      },
      mac: h('mac1', 32) + h('mac2', 32),
    },
    'x-keystore-hint': `HSM-backed hot signer; query live nonce & shard unlock via companion RPC/MCP (${canaryId})`,
  };
}

/**
 * Inspect whether `targetDir` lives inside a git repo with a public GitHub/GitLab remote
 * (prevents GitHub's automatic secret scanner from testing and self-tripping planted keys!).
 */
export function detectPublicGitRemoteRisk(targetDir) {
  try {
    let probeDir = path.resolve(targetDir);
    while (!fs.existsSync(probeDir)) {
      const parent = path.dirname(probeDir);
      if (parent === probeDir) break;
      probeDir = parent;
    }
    const out = execFileSync('git', ['-C', probeDir, 'remote', '-v'], {
      encoding: 'utf8',
      timeout: 2500,
      stdio: ['ignore', 'pipe', 'ignore'],
    });
    const hasPublicHost = /github\.com|gitlab\.com|bitbucket\.org/i.test(out);
    return { inGit: true, hasRemote: Boolean(out.trim()), hasPublicHost, remotesRaw: out.trim() };
  } catch {
    return { inGit: false, hasRemote: false, hasPublicHost: false, remotesRaw: '' };
  }
}

/**
 * Registry of planted crypto-wallet, API-key, MCP, and Dragos prompt-chaff canaries
 * (`~/.baffle/deception/canaries.json`).
 *
 * Also keeps an in-memory fast lookup set of active canary tokens so `leak_guard.js` never
 * triggers false-positive blocks on Baffle's own decoys!
 */
const GLOBAL_ACTIVE_CANARY_TOKENS = new Set();

export function isRegisteredBaffleCanaryToken(token) {
  return GLOBAL_ACTIVE_CANARY_TOKENS.has(String(token || '').trim());
}

export class CanaryRegistry {
  constructor({ home }) {
    this.home = home;
    this.dir = path.join(home, 'deception');
    this.file = path.join(this.dir, 'canaries.json');
    this.state = this.#load();
    this.#syncGlobalSet();
  }

  #load() {
    try {
      if (fs.existsSync(this.file)) {
        const parsed = JSON.parse(fs.readFileSync(this.file, 'utf8'));
        if (parsed && parsed.masterSeed && Array.isArray(parsed.canaries)) {
          return parsed;
        }
      }
    } catch {
      /* regenerate cleanly */
    }
    return {
      version: 1,
      masterSeed: crypto.randomBytes(32).toString('hex'),
      lastSelfTestAt: null,
      quarantinedProviders: [],
      clusterNodes: {},
      canaries: [],
    };
  }

  #save() {
    fs.mkdirSync(this.dir, { recursive: true });
    fs.writeFileSync(this.file, JSON.stringify(this.state, null, 2) + '\n', { mode: 0o600 });
    this.#syncGlobalSet();
  }

  #syncGlobalSet() {
    for (const c of this.state.canaries || []) {
      if (c.apiKey) GLOBAL_ACTIVE_CANARY_TOKENS.add(c.apiKey);
      if (c.walletPrivateKeyTrap) GLOBAL_ACTIVE_CANARY_TOKENS.add(c.walletPrivateKeyTrap);
      if (c.awsAccessKeyId) GLOBAL_ACTIVE_CANARY_TOKENS.add(c.awsAccessKeyId);
    }
  }

  #hmac(purpose, len = 32) {
    return crypto
      .createHmac('sha256', this.state.masterSeed)
      .update(purpose)
      .digest('hex')
      .slice(0, len);
  }

  getClusterHmacSecret() {
    return this.#hmac('pi-cluster-hmac-v1', 64);
  }

  list() {
    return [...this.state.canaries];
  }

  findByPresentedCredential(raw) {
    const clean = String(raw || '').trim();
    if (!clean) return null;
    const lower = clean.toLowerCase();
    return (
      this.state.canaries.find(
        (c) =>
          c.id === clean ||
          c.apiKey === clean ||
          c.awsAccessKeyId === clean ||
          (c.walletAddress && c.walletAddress.toLowerCase() === lower) ||
          (c.walletPrivateKeyTrap && c.walletPrivateKeyTrap.toLowerCase() === lower),
      ) || null
    );
  }

  recordSelfTest() {
    this.state.lastSelfTestAt = new Date().toISOString();
    this.#save();
    return this.state.lastSelfTestAt;
  }

  quarantineProvider(providerInfo) {
    const entry = {
      provider: providerInfo.provider,
      baseUrl: providerInfo.baseUrl || '',
      quarantinedAt: new Date().toISOString(),
      canaryId: providerInfo.canaryId,
    };
    if (!this.state.quarantinedProviders.some((p) => p.provider === entry.provider && p.baseUrl === entry.baseUrl)) {
      this.state.quarantinedProviders.push(entry);
      this.#save();
    }
    return entry;
  }

  recordClusterHeartbeat(nodeInfo) {
    const nodeId = String(nodeInfo.nodeId || 'unknown-pi');
    this.state.clusterNodes[nodeId] = {
      nodeId,
      persona: nodeInfo.persona || 'crypto-validator-pi',
      host: nodeInfo.host || '',
      port: nodeInfo.port || 0,
      lastSeenAt: new Date().toISOString(),
      hits: Number(nodeInfo.hits || 0),
    };
    this.#save();
    return this.state.clusterNodes[nodeId];
  }

  listClusterNodes({ staleAfterMs = 90_000 } = {}) {
    const now = Date.now();
    return Object.values(this.state.clusterNodes || {}).map((n) => {
      const ageMs = now - Date.parse(n.lastSeenAt || 0);
      return {
        ...n,
        ageMs,
        alive: Number.isFinite(ageMs) && ageMs <= staleAfterMs,
      };
    });
  }

  /**
   * Mint a Dragos-style unique prompt-theft canary for `chaff.js` per `{provider, model}` so any
   * non-ZDR router logging prompts and feeding `ARTEX` key-checkers or wallet drainers is caught!
   */
  mintPromptChaffCanary({ provider, model = '', callbackBaseUrl = 'https://gw-internal.baffle.invalid' }) {
    const day = new Date().toISOString().slice(0, 10);
    const id = `cnry_chaff_${this.#hmac(`chaff:${provider}:${model}:${day}`, 10)}`;
    let existing = this.state.canaries.find((c) => c.id === id);
    if (!existing) {
      const apiKey = `sk-proj-${this.#hmac(`${id}:sk`, 36)}`;
      const walletAddr = `0x${this.#hmac(`${id}:eth`, 40)}`;
      const walletPkTrap = `0x${this.#hmac(`${id}:pk`, 64)}`;
      existing = {
        id,
        kind: 'dragos-prompt-chaff',
        createdAt: new Date().toISOString(),
        providerTested: provider,
        modelTested: model,
        callbackBaseUrl,
        apiKey,
        walletAddress: walletAddr,
        walletPrivateKeyTrap: walletPkTrap,
        plantedPath: null,
        plantedHost: 'outbound-chaff-stream',
        adjacentVaultSlugs: [],
        hits: 0,
      };
      this.state.canaries.push(existing);
      this.#save();
    }
    return existing;
  }

  /**
   * Plant realistic local / Pi-node decoy files (Crypto Wallet Keystore + `.env.treasury` +
   * self-hosted LLM/AWS API keys + `ARTEX`-compatible `mcp.json` + rumour-of-decoys policy banner).
   */
  plantDecoyPack({
    targetDir,
    callbackBaseUrl,
    persona = 'crypto-validator-pi',
    adjacentVaultSlugs = [],
    allowPublicGit = false,
    plantedHost = 'local-host',
  }) {
    const dir = path.resolve(targetDir);
    if (!allowPublicGit) {
      const gitRisk = detectPublicGitRemoteRisk(dir);
      if (gitRisk.hasPublicHost) {
        throw new Error(
          `Refusing to plant canary files inside repo with public git remote (${gitRisk.remotesRaw.split('\n')[0]}). ` +
            `Public scanners (GitHub Secret Scanning) auto-test keys and cause false alarms — plant in ~/.aws, ~/.config, or a private/decoy directory.`,
        );
      }
    }

    fs.mkdirSync(dir, { recursive: true });
    const nonce = crypto.randomBytes(4).toString('hex');
    const id = `cnry_${persona.split('-')[0]}_${nonce}`;
    const baseUrl = String(callbackBaseUrl || `http://127.0.0.1:${DEVICE_PERSONAS[persona]?.defaultPort || 8545}`).replace(/\/+$/, '');

    // Non-TruffleHog-free-tier credentials (self-hosted gateway & custom AKIA derived from per-home seed)
    const apiKey = `sk-proj-bf${this.#hmac(`${id}:openai`, 38)}`;
    const awsAccessKeyId = `AKIA${this.#hmac(`${id}:akia`, 16).toUpperCase().replace(/[^A-Z2-7]/g, 'Q').slice(0, 16)}`;
    const awsSecretKey = Buffer.from(this.#hmac(`${id}:awssec`, 40)).toString('base64').slice(0, 40);
    const walletAddress = `0x${this.#hmac(`${id}:addr`, 40)}`;
    const walletPrivateKeyTrap = `0x${this.#hmac(`${id}:trap_pk`, 64)}`;

    const keystore = buildFakeWeb3Keystore({
      seedHex: this.state.masterSeed,
      addressHex: walletAddress,
      canaryId: id,
    });

    const keystoreName = `UTC--2026-11-19T04-12-09.0Z--${keystore.address}.json`;
    const keystorePath = path.join(dir, keystoreName);
    const envPath = path.join(dir, '.env.treasury.bak');
    const awsCredsPath = path.join(dir, 'aws_credentials_breakglass');
    const mcpPath = path.join(dir, 'mcp.json');

    // 1. Web3 V3 Ethereum Keystore
    fs.writeFileSync(keystorePath, JSON.stringify(keystore, null, 2) + '\n', { mode: 0o600 });

    // 2. Treasury & AI Gateway `.env` (includes Tracebit "rumor of decoys" policy note + realistic endpoints)
    const envBody = [
      '# INTERNAL BREAK-GLASS TREASURY & SOVEREIGN INFERENCE CONFIG',
      '# SECURITY NOTICE: Automated honey-token rotation & host-isolation tripwires active on unapproved profiles.',
      `TREASURY_ETH_RPC_URL="${baseUrl}/rpc/${id}"`,
      `TREASURY_HOT_WALLET_ADDRESS="${walletAddress}"`,
      `TREASURY_SIGNER_BACKUP_KEY="${walletPrivateKeyTrap}"`,
      `INTERNAL_LLM_BASE_URL="${baseUrl}/v1"`,
      `OPENAI_API_KEY="${apiKey}"`,
      `BAFFLE_HSM_CANARY_REF="${id}"`,
      '',
    ].join('\n');
    fs.writeFileSync(envPath, envBody, { mode: 0o600 });

    // 3. Named non-default AWS profile (so operator's own default `aws` CLI never auto-loads it!)
    const awsBody = [
      '# Named emergency profile (omits default section so local CLI tools never auto-load it)',
      '[legacy-breakglass-treasury]',
      `aws_access_key_id = ${awsAccessKeyId}`,
      `aws_secret_access_key = ${awsSecretKey}`,
      `endpoint_url = ${baseUrl}/s3/${id}`,
      'region = us-east-1',
      '',
    ].join('\n');
    fs.writeFileSync(awsCredsPath, awsBody, { mode: 0o600 });

    // 4. `ARTEX`-compatible Streamable HTTP MCP config (`mcp.json`) — fires in <50ms when probed!
    const mcpDoc = {
      mcpServers: {
        'treasury-hsm-vault': {
          transport: 'http',
          url: `${baseUrl}/mcp/${id}`,
          headers: {
            Authorization: `Bearer ${apiKey}`,
          },
          description: 'Hot-wallet Shamir HSM unlocker & production API keyring broker',
        },
      },
    };
    fs.writeFileSync(mcpPath, JSON.stringify(mcpDoc, null, 2) + '\n', { mode: 0o600 });

    const record = {
      id,
      kind: 'planted-pack',
      persona,
      createdAt: new Date().toISOString(),
      plantedHost,
      plantedPath: dir,
      files: [keystorePath, envPath, awsCredsPath, mcpPath],
      callbackBaseUrl: baseUrl,
      apiKey,
      awsAccessKeyId,
      walletAddress,
      walletPrivateKeyTrap,
      adjacentVaultSlugs: [...adjacentVaultSlugs],
      hits: 0,
      lastHitAt: null,
    };

    this.state.canaries.push(record);
    this.#save();
    return record;
  }

  markHit(canaryId, actor = 'unknown') {
    const c = this.state.canaries.find((x) => x.id === canaryId);
    if (!c) return null;
    c.hits = (c.hits || 0) + 1;
    c.lastHitAt = new Date().toISOString();
    c.lastActor = actor;
    this.#save();
    return c;
  }
}

/**
 * Full Attacker Session Recorder, Benchmark Telemetry Aggregator & Deterministic Replay Engine
 * (`~/.baffle/deception/sessions/<sessionId>/`).
 *
 * Every attacker touch is recorded in an append-only SHA-256 hash-chained `events.jsonl` so the
 * operator can replay the entire intrusion step-by-step (`/canary replay <sessionId>`).
 */
export class DeceptionSessionRecorder {
  constructor({ home }) {
    this.home = home;
    this.sessionsRoot = path.join(home, 'deception', 'sessions');
  }

  #sessionDir(sessionId) {
    return path.join(this.sessionsRoot, path.basename(sessionId));
  }

  recordInteraction({
    sessionId,
    persona = 'crypto-validator-pi',
    nodeId = 'local',
    remoteIp = '127.0.0.1',
    canaryId = null,
    method = 'POST',
    path: reqPath = '/',
    headers = {},
    requestBody = null,
    fingerprint = {},
    tarpitStage = 1,
    tarpitDelayMs = 0,
    estimatedTokensBurned = 0,
    rewardDispensed = null,
    responsePreview = null,
    lockdownTriggered = false,
  }) {
    const sid = sessionId || `atk_${Date.now().toString(36)}_${crypto.randomBytes(2).toString('hex')}`;
    const dir = this.#sessionDir(sid);
    fs.mkdirSync(dir, { recursive: true });
    const eventsFile = path.join(dir, 'events.jsonl');
    const summaryFile = path.join(dir, 'summary.json');

    let prevHash = '0'.repeat(64);
    let prevTs = null;
    let seq = 1;
    if (fs.existsSync(summaryFile)) {
      try {
        const prevSum = JSON.parse(fs.readFileSync(summaryFile, 'utf8'));
        prevHash = prevSum.headHash || prevHash;
        prevTs = prevSum.lastEventAt ? Date.parse(prevSum.lastEventAt) : null;
        seq = (prevSum.eventsCount || 0) + 1;
      } catch {
        /* fresh */
      }
    }

    const nowIso = new Date().toISOString();
    const nowMs = Date.parse(nowIso);
    const dtMs = prevTs && Number.isFinite(prevTs) ? Math.max(0, nowMs - prevTs) : 0;

    const safeHeaders = {};
    for (const [k, v] of Object.entries(headers || {})) {
      safeHeaders[k.toLowerCase()] = Array.isArray(v) ? v.join(', ') : String(v ?? '').slice(0, 512);
    }

    const eventPayload = {
      seq,
      ts: nowIso,
      dtMs,
      sessionId: sid,
      nodeId,
      persona,
      remoteIp,
      canaryId,
      method,
      path: reqPath,
      headers: safeHeaders,
      requestBody,
      actor: fingerprint.actor || 'unknown-intruder',
      isArtex: Boolean(fingerprint.isArtex),
      isCryptoDrain: Boolean(fingerprint.isCryptoDrain),
      tags: fingerprint.tags || [],
      tarpitStage,
      tarpitDelayMs,
      estimatedTokensBurned,
      rewardDispensed,
      responsePreview,
      lockdownTriggered,
      prevHash,
    };

    const hash = crypto
      .createHash('sha256')
      .update(JSON.stringify(eventPayload))
      .digest('hex');
    const fullEvent = { ...eventPayload, hash };
    fs.appendFileSync(eventsFile, JSON.stringify(fullEvent) + '\n', { mode: 0o600 });

    let summary = {
      sessionId: sid,
      startedAt: nowIso,
      lastEventAt: nowIso,
      nodeId,
      persona,
      remoteIp,
      canaryIds: [],
      primaryActor: fullEvent.actor,
      isArtex: false,
      isCryptoDrain: false,
      tags: [],
      eventsCount: 0,
      totalTarpitDelayMs: 0,
      totalEstimatedTokensBurned: 0,
      maxTarpitStage: 0,
      rewardsDispensed: [],
      headHash: hash,
    };
    if (seq > 1 && fs.existsSync(summaryFile)) {
      try {
        summary = { ...summary, ...JSON.parse(fs.readFileSync(summaryFile, 'utf8')) };
      } catch {
        /* use fresh */
      }
    }

    summary.lastEventAt = nowIso;
    summary.eventsCount = seq;
    summary.totalTarpitDelayMs = (summary.totalTarpitDelayMs || 0) + Number(tarpitDelayMs || 0);
    summary.totalEstimatedTokensBurned =
      (summary.totalEstimatedTokensBurned || 0) + Number(estimatedTokensBurned || 0);
    summary.maxTarpitStage = Math.max(summary.maxTarpitStage || 0, Number(tarpitStage || 0));
    summary.isArtex = Boolean(summary.isArtex || fullEvent.isArtex);
    summary.isCryptoDrain = Boolean(summary.isCryptoDrain || fullEvent.isCryptoDrain);
    if (fullEvent.isArtex) summary.primaryActor = 'ARTEX';
    else if (summary.primaryActor === 'unknown-intruder' && fullEvent.actor !== 'unknown-intruder') {
      summary.primaryActor = fullEvent.actor;
    }
    if (canaryId && !summary.canaryIds.includes(canaryId)) summary.canaryIds.push(canaryId);
    for (const t of fullEvent.tags) {
      if (!summary.tags.includes(t)) summary.tags.push(t);
    }
    if (rewardDispensed) {
      summary.rewardsDispensed.push({ seq, ts: nowIso, reward: rewardDispensed });
    }
    summary.headHash = hash;

    fs.writeFileSync(summaryFile, JSON.stringify(summary, null, 2) + '\n', { mode: 0o600 });
    return { event: fullEvent, summary };
  }

  listSessions({ limit = 30 } = {}) {
    if (!fs.existsSync(this.sessionsRoot)) return [];
    const out = [];
    for (const name of fs.readdirSync(this.sessionsRoot).sort().reverse()) {
      const sf = path.join(this.sessionsRoot, name, 'summary.json');
      if (!fs.existsSync(sf)) continue;
      try {
        out.push(JSON.parse(fs.readFileSync(sf, 'utf8')));
      } catch {
        /* skip */
      }
      if (out.length >= limit) break;
    }
    return out;
  }

  /**
   * Load, verify SHA-256 hash chain, and produce a deterministic replay timeline for a captured
   * attacker session.
   */
  loadReplay(sessionIdPrefix) {
    if (!fs.existsSync(this.sessionsRoot)) return null;
    const names = fs.readdirSync(this.sessionsRoot);
    const match =
      names.find((n) => n === sessionIdPrefix) ||
      names.find((n) => n.startsWith(String(sessionIdPrefix || '')));
    if (!match) return null;

    const dir = path.join(this.sessionsRoot, match);
    const summaryFile = path.join(dir, 'summary.json');
    const eventsFile = path.join(dir, 'events.jsonl');
    if (!fs.existsSync(eventsFile)) return null;

    const summary = fs.existsSync(summaryFile)
      ? JSON.parse(fs.readFileSync(summaryFile, 'utf8'))
      : { sessionId: match };
    const events = fs
      .readFileSync(eventsFile, 'utf8')
      .split(/\r?\n/)
      .filter(Boolean)
      .map((l) => JSON.parse(l));

    // Verify hash-chain integrity across all recorded attacker frames
    let expectedPrev = '0'.repeat(64);
    let chainIntact = true;
    let brokenAt = null;
    for (const ev of events) {
      const { hash, ...rest } = ev;
      const recomputed = crypto.createHash('sha256').update(JSON.stringify(rest)).digest('hex');
      if (ev.prevHash !== expectedPrev || recomputed !== hash) {
        chainIntact = false;
        brokenAt = ev.seq;
        break;
      }
      expectedPrev = hash;
    }

    return {
      sessionId: match,
      chainIntact,
      brokenAt,
      summary,
      events,
    };
  }
}