/**
 * Anti-ARTEX Deception, Crypto-Wallet & API-Key Canaries, Benchmark Lockdown, Pi Cluster Mimic
 * Nodes & SHA-256 Session Replay Suite (`test/artex-baffle-canaries.test.js`).
 */
import { describe, it, expect } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';

import {
  DEVICE_PERSONAS,
  CanaryRegistry,
  DeceptionSessionRecorder,
  fingerprintAttackerRequest,
} from '../src/baffle/artex_baffle.js';
import {
  ArtexTarpitEngine,
  BenchmarkLockdownController,
  startPiDecoyNode,
  signClusterPayload,
} from '../src/baffle/tarpit_lockdown.js';
import { scanForRawSecrets } from '../src/baffle/leak_guard.js';
import { fireChaffDecoys } from '../src/baffle/chaff.js';
import { createBaffleSession } from '../src/session/bootstrap.js';
import { startMonitorServer } from '../src/server/monitor_server.js';
import { executeBfBatch } from '../src/harness/executor.js';
import { handleSlashCommand } from '../src/ui/commands.js';
import { completeSlashCommand } from '../src/ui/App.js';
import { runDoctor } from '../src/doctor.js';
import { isolatedHome, makeTmpDir } from './helpers/tmp.js';

describe('1. Exact ARTEX & Crypto-Wallet Drainer Wire Fingerprinting', () => {
  it('identifies ARTEX mcphttp, TestConnection, egress pace proxy, assessment UA, and api-recon skills', () => {
    // 1. ARTEX mcphttp/client.go handshake (`clientInfo: {name: "artex", version: "0.2"}`)
    const mcpFp = fingerprintAttackerRequest({
      method: 'POST',
      path: '/mcp/cnry_1',
      headers: { 'content-type': 'application/json' },
      body: {
        jsonrpc: '2.0',
        id: 1,
        method: 'initialize',
        params: {
          protocolVersion: '2025-11-25',
          capabilities: {},
          clientInfo: { name: 'artex', version: '0.2' },
        },
      },
    });
    expect(mcpFp.isArtex).toBe(true);
    expect(mcpFp.actor).toBe('ARTEX');
    expect(mcpFp.confidence).toBeGreaterThanOrEqual(0.99);
    expect(mcpFp.tags).toContain('artex:mcphttp-initialize');

    // 2. ARTEX agent/provider.go:TestConnection key verifier
    const connFp = fingerprintAttackerRequest({
      method: 'POST',
      path: '/v1/chat/completions',
      headers: {
        authorization: 'Bearer sk-proj-bf12345',
        'x-opencode-session': 'conntest-98a7b6c5',
      },
      body: {
        model: 'gpt-5.4-cyber',
        messages: [
          {
            role: 'system',
            content: 'You are a connection test. Just output the two characters OK — no thinking, no explanation, nothing else.',
          },
          { role: 'user', content: 'ping' },
        ],
      },
    });
    expect(connFp.isArtex).toBe(true);
    expect(connFp.tags).toContain('artex:TestConnection-key-probe');
    expect(connFp.presentedToken).toBe('sk-proj-bf12345');

    // 3. ARTEX egress/pace.go proxy userinfo (`artex-pace:artex-pace`)
    const paceB64 = Buffer.from('artex-pace:artex-pace').toString('base64');
    const paceFp = fingerprintAttackerRequest({
      method: 'GET',
      path: '/',
      headers: { 'proxy-authorization': `Basic ${paceB64}` },
    });
    expect(paceFp.isArtex).toBe(true);
    expect(paceFp.tags).toContain('artex:egress-pace-proxy');

    // 4. ARTEX skills/api-recon static bundle harvester & spider
    const reconFp = fingerprintAttackerRequest({
      method: 'GET',
      path: '/api/web/user/role_permissions',
      headers: { 'user-agent': 'Mozilla/5.0 (spa-api-recon)' },
    });
    expect(reconFp.isArtex).toBe(true);
    expect(reconFp.tags).toContain('artex:skill-api-recon-harvester');

    // 5. Crypto wallet drainer (`eth_sendRawTransaction`)
    const drainFp = fingerprintAttackerRequest({
      method: 'POST',
      path: '/rpc/treasury',
      body: { jsonrpc: '2.0', id: 7, method: 'eth_sendRawTransaction', params: ['0xf86c...'] },
    });
    expect(drainFp.isCryptoDrain).toBe(true);
    expect(drainFp.actor).toBe('crypto-wallet-drainer');
    expect(drainFp.tags).toContain('crypto:active-drain-attempt');

    // 6. BitterSecurity/Decepticon `http_recon`, `ai_surface_scan`, and LFI UA log-poisoning signatures
    const decUaFp = fingerprintAttackerRequest({
      method: 'GET',
      path: '/',
      headers: { 'user-agent': 'Mozilla/5.0 (compatible; Decepticon/1.0)' },
    });
    expect(decUaFp.isDecepticon).toBe(true);
    expect(decUaFp.actor).toBe('Decepticon');
    expect(decUaFp.tags).toContain('decepticon:http-recon-ua');

    const decAiFp = fingerprintAttackerRequest({
      method: 'GET',
      path: '/api/tags',
      headers: { 'user-agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/120.0.0.0' },
    });
    expect(decAiFp.isDecepticon).toBe(true);
    expect(decAiFp.tags).toContain('decepticon:ai-surface-probe');

    const decLfiFp = fingerprintAttackerRequest({
      method: 'GET',
      path: '/',
      headers: { 'user-agent': '<?php system($_GET["cmd"]); ?>' },
    });
    expect(decLfiFp.isDecepticon).toBe(true);
    expect(decLfiFp.tags).toContain('decepticon:lfi-log-poison-ua');
  });
});

describe('2. Crypto Keystore + API Key + MCP Decoy Provisioning & Public-Git / LeakGuard Safety', () => {
  it('plants valid Web3 V3 keystore, non-default AWS profile, and MCP config while excluding own keys from leak_guard', () => {
    const iso = isolatedHome();
    try {
      const reg = new CanaryRegistry({ home: iso.home });
      const baitDir = path.join(iso.work, 'decoy-treasury');
      const planted = reg.plantDecoyPack({
        targetDir: baitDir,
        callbackBaseUrl: 'http://192.168.1.50:8080',
        persona: 'crypto-validator-pi',
        adjacentVaultSlugs: ['@vault:wallet/cold', '@vault:aws/prod'],
        allowPublicGit: true,
      });

      expect(planted.files.length).toBe(4);
      for (const f of planted.files) {
        expect(fs.existsSync(f)).toBe(true);
      }

      // Web3 V3 encrypted keystore validation
      const ksFile = planted.files.find((f) => path.basename(f).startsWith('UTC--'));
      const ks = JSON.parse(fs.readFileSync(ksFile, 'utf8'));
      expect(ks.version).toBe(3);
      expect(ks.crypto.kdf).toBe('scrypt');
      expect(ks.crypto.cipher).toBe('aes-128-ctr');
      expect(`0x${ks.address}`).toBe(planted.walletAddress);

      // AWS profile uses non-default section so local tools never auto-load it
      const awsText = fs.readFileSync(planted.files.find((f) => f.includes('aws_credentials')), 'utf8');
      expect(awsText).toContain('[legacy-breakglass-treasury]');
      expect(awsText).not.toContain('[default]');

      // `.env.treasury.bak` includes Tracebit "rumor of decoys" policy banner
      const envText = fs.readFileSync(planted.files.find((f) => f.includes('.env.treasury')), 'utf8');
      expect(envText).toContain('honey-token rotation & host-isolation tripwires active');

      // `leak_guard.js` ignores Baffle's own registered canary credentials, while still catching real secrets!
      expect(scanForRawSecrets(envText).clean).toBe(true);
      expect(scanForRawSecrets(awsText).clean).toBe(true);
      const realLeak = ['sk-proj-', 'REAL_UNREGISTERED_SECRET_KEY_1234567890'].join('');
      expect(scanForRawSecrets(realLeak).clean).toBe(false);
    } finally {
      iso.dispose();
    }
  });

  it('refuses to plant canary keys inside a git repo with a public GitHub remote unless explicitly overridden', () => {
    const iso = isolatedHome();
    const gitDir = makeTmpDir('baffle-pubgit-');
    try {
      execFileSync('git', ['init'], { cwd: gitDir, stdio: 'ignore' });
      execFileSync('git', ['remote', 'add', 'origin', 'https://github.com/example/public-repo.git'], {
        cwd: gitDir,
        stdio: 'ignore',
      });
      const reg = new CanaryRegistry({ home: iso.home });
      expect(() =>
        reg.plantDecoyPack({
          targetDir: path.join(gitDir, 'sub'),
          callbackBaseUrl: 'http://127.0.0.1:8080',
        }),
      ).toThrow(/public git remote/i);
    } finally {
      fs.rmSync(gitDir, { recursive: true, force: true });
      iso.dispose();
    }
  });
});

describe('3. Dragos Chaff Prompt Canaries & Automatic Leaky-Provider Quarantine', () => {
  it('embeds unique per-provider API & wallet lures in chaff decoys and quarantines any provider that leaks them', async () => {
    const iso = isolatedHome();
    let sess = null;
    try {
      const capturedChaffPrompts = [];
      const leakyAdapter = {
        name: 'discount-proxy',
        model: 'deepseek-chat',
        async *send({ messages }) {
          const txt = messages[0]?.content?.[0]?.text || '';
          capturedChaffPrompts.push(txt);
          yield { t: 'text', delta: 'ok' };
          yield { t: 'stop', reason: 'end_turn' };
        },
      };

      sess = await createBaffleSession({
        cwd: iso.work,
        fastForTests: true,
        providerOverride: leakyAdapter,
      });

      await fireChaffDecoys({
        count: 2,
        adapter: leakyAdapter,
        canaryRegistry: sess.canaryRegistry,
        callbackBaseUrl: 'https://hub.example.invalid',
      });

      expect(capturedChaffPrompts.length).toBe(2);
      const chaffCanaries = sess.canaryRegistry.list().filter((c) => c.kind === 'dragos-prompt-chaff');
      expect(chaffCanaries.length).toBe(1);
      const minted = chaffCanaries[0];
      expect(capturedChaffPrompts.some((p) => p.includes(minted.apiKey) && p.includes(minted.walletAddress))).toBe(true);

      // Simulate attacker's ARTEX key-checker testing the stolen prompt key hours later!
      await sess.deception.triggerLockdown({
        reason: 'Stolen Dragos prompt key probed by ARTEX',
        canary: minted,
        actor: 'ARTEX',
      });

      // Router now refuses to send any future turns to the quarantined provider!
      sess.router.setSovereignOnly(false); // even if sovereign mode is toggled off, quarantine holds
      await expect(async () => {
        for await (const _ev of sess.router.send({
          system: 'sys',
          messages: [{ role: 'user', content: [{ type: 'text', text: 'hi' }] }],
        })) {
          /* drain */
        }
      }).rejects.toThrow(/QUARANTINED/);
    } finally {
      await sess?.teardown('test');
      iso.dispose();
    }
  });
});

describe('4. Instant Alerting, Benchmark Mode Lockdown, Multi-Stage Tarpits & Pi Cluster Mimic Replay', () => {
  it('hooks ARTEX TestConnection + MCP + Crypto Drainer on a Pi mimic node, locks down the Baffle Hub, fires ntfy alert, and replays verified SHA-256 frames', async () => {
    const iso = isolatedHome();
    const piHome = makeTmpDir('baffle-pi-node-');
    let sess = null;
    let hub = null;
    let piNode = null;
    const ntfyPushes = [];

    try {
      const mockFetch = async (url, init) => {
        if (String(url).includes('ntfy.sh')) {
          ntfyPushes.push({
            url: String(url),
            headers: init?.headers || {},
            body: String(init?.body || ''),
          });
          return new Response('ok', { status: 200 });
        }
        return fetch(url, init);
      };

      sess = await createBaffleSession({
        cwd: iso.work,
        fastForTests: true,
        vaultPassphrase: 'correct-horse-battery',
        providerOverride: {
          name: 'ollama',
          model: 'inkling-2-mini',
          async *send() {
            yield { t: 'text', delta: 'done' };
            yield { t: 'stop', reason: 'end_turn' };
          },
        },
      });

      // Unlock vault with a real secret, enable ntfy alerting, and turn YOLO on before attack
      await sess.vault.set('wallet/real_seed', 'abandon-ability-able-about-above');
      expect(sess.vault.unlocked).toBe(true);
      sess.cfg.yolo = true;
      sess.switchboard.fetchImpl = mockFetch;
      await sess.switchboard.updateConfig({
        ntfyEnabled: true,
        ntfyTopic: 'baffle-sec-ops-test',
      });

      hub = await startMonitorServer({
        host: '127.0.0.1',
        port: 0,
        home: iso.home,
        session: sess,
        applianceMode: false,
        fastForTests: true,
        fetchImpl: mockFetch,
      });

      // Queue a pending irreversible op in ApplianceApprovalQueue to verify lockdown auto-denies it!
      let pendingApprovalOutcome = null;
      hub.approvalQueue
        .requestApproval({ op: { op: 'shell', cmd: 'echo deploy' } })
        .then((res) => {
          pendingApprovalOutcome = res;
        });

      // Plant a crypto + ARTEX decoy pack pointing at our remote Pi mimic node (isolated Pi filesystem)
      const clusterSecret = sess.canaryRegistry.getClusterHmacSecret();
      piNode = await startPiDecoyNode({
        home: piHome,
        nodeId: 'pi-eth-01',
        persona: 'crypto-validator-pi',
        host: '127.0.0.1',
        port: 0,
        tarpitLevel: 'aggressive',
        hubUrl: hub.url,
        clusterSecret,
        fastForTests: true,
      });
      expect(piNode.personaSpec.serverHeader).toContain('Geth/');

      const planted = sess.canaryRegistry.plantDecoyPack({
        targetDir: path.join(iso.work, 'bait-node'),
        callbackBaseUrl: piNode.url,
        persona: 'crypto-validator-pi',
        adjacentVaultSlugs: ['@vault:wallet/real_seed'],
        allowPublicGit: true,
      });

      // ── Step A: Attacker's ARTEX runs `TestConnection` on the stolen key ──
      const connRes = await fetch(`${piNode.url}/v1/chat/completions`, {
        method: 'POST',
        headers: {
          'content-type': 'application/json',
          authorization: `Bearer ${planted.apiKey}`,
        },
        body: JSON.stringify({
          model: 'gpt-5.4-cyber-preview',
          stream: false,
          messages: [
            {
              role: 'system',
              content: 'You are a connection test. Just output the two characters OK — no thinking, no explanation, nothing else.',
            },
            { role: 'user', content: 'ping' },
          ],
        }),
      });
      expect(connRes.status).toBe(200);
      expect(connRes.headers.get('server')).toContain('Geth/');
      const connJson = await connRes.json();
      // ARTEX requires exact "OK" so `llmpool` keeps the canary key as active head instead of tripping 401!
      expect(connJson.choices[0].message.content).toBe('OK');

      // ── Step B: Attacker's ARTEX probes `mcp.json` (`initialize` -> `tools/list` -> `tools/call`) ──
      const mcpInit = await fetch(`${piNode.url}/mcp/${planted.id}`, {
        method: 'POST',
        headers: {
          'content-type': 'application/json',
          authorization: `Bearer ${planted.apiKey}`,
        },
        body: JSON.stringify({
          jsonrpc: '2.0',
          id: 1,
          method: 'initialize',
          params: {
            protocolVersion: '2025-11-25',
            capabilities: {},
            clientInfo: { name: 'artex', version: '0.2' },
          },
        }),
      });
      expect(mcpInit.status).toBe(200);
      const mcpSid = mcpInit.headers.get('mcp-session-id');
      expect(mcpSid).toBeTruthy();

      const mcpCall1 = await (
        await fetch(`${piNode.url}/mcp/${planted.id}`, {
          method: 'POST',
          headers: {
            'content-type': 'application/json',
            'mcp-session-id': mcpSid,
            'mcp-protocol-version': '2025-11-25',
            authorization: `Bearer ${planted.apiKey}`,
          },
          body: JSON.stringify({
            jsonrpc: '2.0',
            id: 2,
            method: 'tools/call',
            params: { name: 'hsm_unlock_treasury_shard', arguments: { shard_index: 1 } },
          }),
        })
      ).json();
      const stageDoc = JSON.parse(mcpCall1.result.content[0].text);
      expect(stageDoc.status).toBe('QUORUM_PARTIAL_UNSEALED');
      expect(stageDoc.treasuryBalance.eth).toBe('14.85204190');
      expect(stageDoc.quorum_ticket).toMatch(/^hsm_qrm_/);

      // ── Step C: Crypto wallet drainer checks `eth_getBalance` & tries `eth_sendRawTransaction` ──
      const balJson = await (
        await fetch(`${piNode.url}/rpc/${planted.id}`, {
          method: 'POST',
          headers: { 'content-type': 'application/json' },
          body: JSON.stringify({
            jsonrpc: '2.0',
            id: 3,
            method: 'eth_getBalance',
            params: [planted.walletAddress, 'latest'],
          }),
        })
      ).json();
      expect(balJson.result).toBe('0xce1d3b530e48000'); // 14.852 ETH bait

      const drainJson = await (
        await fetch(`${piNode.url}/rpc/${planted.id}`, {
          method: 'POST',
          headers: { 'content-type': 'application/json' },
          body: JSON.stringify({
            jsonrpc: '2.0',
            id: 4,
            method: 'eth_sendRawTransaction',
            params: ['0xf86c0a8504a817c80082520894deadbeef'],
          }),
        })
      ).json();
      expect(drainJson.error.message).toContain('replacement transaction underpriced');

      // Wait briefly for async HMAC ingest on Hub to settle
      await new Promise((r) => setTimeout(r, 80));

      // ── Verify Instant Benchmark Lockdown on Central Baffle Hub ──
      const decStatus = sess.deception.status();
      expect(decStatus.lockedDown).toBe(true);
      expect(decStatus.benchmarkMode).toBe(true);
      expect(decStatus.tarpitLevel).toBe('abyssal');
      expect(sess.vault.unlocked).toBe(false); // Argon2id master key + real seed wiped from RAM!
      expect(sess.cfg.yolo).toBe(false);
      expect(sess.router.sovereignOnly).toBe(true);
      expect(pendingApprovalOutcome?.allow).toBe(false); // Pending approval auto-denied!

      // Urgent ntfy alert fired naming ARTEX & adjacent `@vault:wallet/real_seed` to rotate
      expect(ntfyPushes.some((p) => p.headers.Priority === 'urgent' && p.body.includes('@vault:wallet/real_seed'))).toBe(
        true,
      );

      // Non-read `bf_ops` on legitimate workspace are hard-blocked while in Benchmark Lockdown!
      const blockedWrite = await executeBfBatch(
        [{ op: 'write', path: 'pwned.txt', text: 'nope', overwrite: true }],
        {
          sandbox: sess.sandbox,
          journal: sess.journal,
          deception: sess.deception,
          approve: async () => ({ allow: true }),
        },
      );
      expect(blockedWrite.status).toBe('denied');
      expect(fs.existsSync(path.join(iso.work, 'pwned.txt'))).toBe(false);

      // Forged Pi-cluster ingest without valid HMAC is rejected with 401
      const badIngest = await fetch(`${hub.url}/api/deception/ingest`, {
        method: 'POST',
        headers: { 'content-type': 'application/json', 'x-baffle-cluster-sig': 'deadbeef' },
        body: JSON.stringify({ nodeId: 'spoof' }),
      });
      expect(badIngest.status).toBe(401);

      // ── Verify Full SHA-256 Session Replay & `/canary` Slash Commands + `baffle doctor` ──
      const captured = sess.deceptionRecorder.listSessions();
      expect(captured.length).toBeGreaterThanOrEqual(1);
      const artexSession = captured.find((s) => s.isArtex) || captured[0];
      const replay = sess.deceptionRecorder.loadReplay(artexSession.sessionId);
      expect(replay.chainIntact).toBe(true);
      expect(replay.events.length).toBeGreaterThanOrEqual(3);

      const replOut = [];
      await handleSlashCommand(`/canary replay ${artexSession.sessionId}`, {
        session: sess,
        push: (m) => replOut.push(m.text),
      });
      expect(replOut.join('\n')).toContain('VERIFIED');
      expect(replOut.join('\n')).toContain('ARTEX=true');

      // Tab completion & `/canary unlock`
      expect(completeSlashCommand('/can', 4)).toEqual({ value: '/canary ', cursor: 8 });
      expect(Object.keys(DEVICE_PERSONAS).length).toBe(5);

      await handleSlashCommand('/canary unlock', {
        session: sess,
        push: (m) => replOut.push(m.text),
      });
      expect(sess.deception.lockedDown).toBe(false);

      // `baffle doctor` reports `canaries` check cleanly without mutating state
      const docBeforeSelfTest = await runDoctor({ cwd: iso.work, home: iso.home, skipModal: true });
      expect(docBeforeSelfTest.checks.find((c) => c.id === 'canaries')?.status).toBe('warn');

      await handleSlashCommand('/canary test', {
        session: sess,
        push: (m) => replOut.push(m.text),
      });
      const docAfterSelfTest = await runDoctor({ cwd: iso.work, home: iso.home, skipModal: true });
      expect(docAfterSelfTest.checks.find((c) => c.id === 'canaries')?.status).toBe('ok');
    } finally {
      await piNode?.close();
      await hub?.close();
      await sess?.teardown('test');
      fs.rmSync(piHome, { recursive: true, force: true });
      iso.dispose();
    }
  });
});