/**
 * `/canary` Slash Command Handler & `baffle decoy-node` Pi Cluster CLI
 * (`src/ui/commands/canary_deception.js`).
 *
 * Commands:
 *   /canary status                         — Benchmark Lockdown state, planted canaries, Pi cluster nodes & burned attacker $
 *   /canary personas                       — List Raspberry Pi cluster mimic personas (`crypto-validator-pi`, `ai-inference-gateway`, ...)
 *   /canary plant <dir> [persona] [--url]  — Plant Web3 V3 crypto keystore + `.env.treasury.bak` + AWS breakglass + `ARTEX` `mcp.json`
 *   /canary test [id] [--full-drill]       — Verify instant `ntfy` + SIP cell alert (safe drill preserves vault unless `--full-drill`)
 *   /canary tarpit <passive|standard|aggressive|abyssal> — Set tarpit friction tier
 *   /canary sessions                       — List captured attacker / `ARTEX` / crypto-drainer sessions
 *   /canary replay <sessionId>             — Verify SHA-256 chain & render step-by-step intrusion replay + dispensed rewards
 *   /canary cluster                        — Show HMAC secret & 1-liner commands to deploy mimic nodes across an old Raspberry Pi cluster
 *   /canary unlock                         — Release Benchmark Mode lockdown after operator verification
 */
import path from 'node:path';
import { DEVICE_PERSONAS } from '../../baffle/artex_baffle.js';
import { TARPIT_LEVELS, startPiDecoyNode } from '../../baffle/tarpit_lockdown.js';
import { resolveBaffleHome } from '../../session/bootstrap.js';
import { detectLanIpv4 } from '../../appliance/hardware.js';

export function formatReplayTimeline(replay) {
  const s = replay.summary || {};
  const header = [
    `Captured Intrusion Replay — ${replay.sessionId}`,
    `  Chain Integrity : ${replay.chainIntact ? `✓ VERIFIED (${replay.events.length} SHA-256 frames, head ${String(s.headHash || '').slice(0, 14)}…)` : `✗ TAMPERED at frame #${replay.brokenAt}`}`,
    `  Primary Actor   : ${s.primaryActor || 'unknown'} (ARTEX=${Boolean(s.isArtex)} · CryptoDrain=${Boolean(s.isCryptoDrain)})`,
    `  Target Node     : ${s.nodeId || 'local'} · Persona=${s.persona || '-'} · Remote=${s.remoteIp || '-'}`,
    `  Tarpit Impact   : ${replay.events.length} step(s) · max stage ${s.maxTarpitStage || 1} · ${((s.totalTarpitDelayMs || 0) / 1000).toFixed(1)}s delay · ~${(s.totalEstimatedTokensBurned || 0).toLocaleString()} est. attacker tokens`,
    `  Fingerprints    : ${(s.tags || []).join(', ') || 'generic-probe'}`,
    '',
    '  Seq  +dt(ms)  Stage  Delay   Actor / Method & Path                         Reward / Trap Dispensed',
    '  ───  ───────  ─────  ──────  ────────────────────────────────────────────  ───────────────────────',
  ];

  const rows = replay.events.map((ev) => {
    const seq = String(ev.seq).padStart(3);
    const dt = `+${ev.dtMs || 0}`.padStart(7);
    const stg = `S${ev.tarpitStage || 1}`.padEnd(5);
    const dly = `${ev.tarpitDelayMs || 0}ms`.padEnd(6);
    const actPath = `${ev.actor}: ${ev.method} ${ev.path}`.slice(0, 44).padEnd(44);
    const rew = ev.rewardDispensed || (ev.lockdownTriggered ? 'LOCKDOWN_TRIGGERED' : '-');
    return `  ${seq}  ${dt}  ${stg}  ${dly}  ${actPath}  ${rew}`;
  });

  return [...header, ...rows].join('\n');
}

export async function handleCanaryCommand(cmdLower, rest, argStr, deps) {
  if (cmdLower !== '/canary') return false;
  const { session, push } = deps;
  const dec = session.deception;
  if (!dec) {
    push({ role: 'error', text: 'Deception engine is not initialized on this session.' });
    return true;
  }

  const sub = (rest[0] || 'status').toLowerCase();

  if (sub === 'status' || sub === 'list') {
    const st = dec.status();
    const canaries = dec.registry.list();
    const lines = [
      `Anti-ARTEX & Crypto Canary Shield — ${st.lockedDown ? '🚨 BENCHMARK LOCKDOWN ACTIVE' : '🛡️ ARMED'}`,
      `  Mode / Tarpit   : benchmark=${st.benchmarkMode ? 'ON' : 'off'} · tarpit=${st.tarpitLevel} · alertsSent=${st.alertsDispatched}`,
      ...(st.lockedDown
        ? [
            `  Lockdown Reason : ${st.lockdownReason} (at ${st.lockedDownAt})`,
            `  Actions Taken   : ${st.lockdownActions.join(', ')}`,
          ]
        : []),
      `  Planted & Chaff : ${canaries.length} canary token(s) · last self-test=${st.lastSelfTestAt || 'never (run `/canary test`)'}`,
      `  Pi Cluster      : ${st.clusterNodes.length} mimic node(s) (${st.clusterNodes.filter((n) => n.alive).length} live)`,
      `  Attacker Burn   : ${st.capturedSessionsCount} session(s) (ARTEX=${st.artexSessionsCount}, CryptoDrain=${st.cryptoDrainSessionsCount}) · ${(st.totalTarpitDelayMs / 1000).toFixed(1)}s stalled · ~${st.totalEstimatedTokensBurned.toLocaleString()} tokens (~$${st.estimatedAttackerUsdBurned})`,
    ];
    if (canaries.length) {
      lines.push('', '  Canaries:');
      for (const c of canaries.slice(-12)) {
        lines.push(
          `    · ${c.id.padEnd(22)} [${c.kind}] persona=${c.persona || c.providerTested || '-'} hits=${c.hits || 0} loc=${c.plantedPath || c.plantedHost}`,
        );
      }
    }
    push({ role: 'system', text: lines.join('\n') });
    return true;
  }

  if (sub === 'personas') {
    const lines = [
      'Raspberry Pi Cluster Device Mimic Personas:',
      ...Object.values(DEVICE_PERSONAS).map(
        (p) =>
          `  ${p.id.padEnd(23)} (:${String(p.defaultPort).padEnd(4)}) — ${p.title}\n` +
          `    Server: ${p.serverHeader} · Lure: ${p.rewardSummary}`,
      ),
    ];
    push({ role: 'system', text: lines.join('\n') });
    return true;
  }

  if (sub === 'plant') {
    const targetDir = rest[1];
    if (!targetDir) {
      push({
        role: 'error',
        text: 'Usage: /canary plant <dir> [persona] [--url http://hub:port] [--adjacent aws/prod,wallet/hot] [--allow-public-git]',
      });
      return true;
    }
    let persona = 'crypto-validator-pi';
    let callbackBaseUrl = '';
    let adjacentVaultSlugs = [];
    let allowPublicGit = false;

    for (let i = 2; i < rest.length; i++) {
      const tok = rest[i];
      if (tok === '--url' && rest[i + 1]) {
        callbackBaseUrl = rest[++i];
      } else if (tok === '--adjacent' && rest[i + 1]) {
        adjacentVaultSlugs = rest[++i]
          .split(',')
          .map((s) => s.trim())
          .filter(Boolean);
      } else if (tok === '--allow-public-git') {
        allowPublicGit = true;
      } else if (!tok.startsWith('-') && DEVICE_PERSONAS[tok]) {
        persona = tok;
      }
    }

    const lanIp = detectLanIpv4();
    const planted = dec.registry.plantDecoyPack({
      targetDir: path.resolve(session.sandbox.writeRoot, targetDir),
      callbackBaseUrl: callbackBaseUrl || `http://${lanIp}:8080`,
      persona,
      adjacentVaultSlugs,
      allowPublicGit,
    });
    push({
      role: 'system',
      text: [
        `✓ Planted Anti-ARTEX & Crypto Canary Pack "${planted.id}" (${persona}):`,
        `  Directory    : ${planted.plantedPath}`,
        `  Bait Wallet  : ${planted.walletAddress} (Web3 V3 scrypt keystore + 14.852 ETH / 48,250 USDC RPC lure)`,
        `  Honey API    : ${planted.apiKey.slice(0, 14)}… (excluded from local leak_guard; zero TruffleHog free-tier prefix)`,
        `  MCP Trap URL : ${planted.callbackBaseUrl}/mcp/${planted.id} (<50ms tripwire)`,
        `  Files        : ${planted.files.map((f) => path.basename(f)).join(', ')}`,
        '',
        'Next: run `/canary test` to verify 3 A.M. ntfy/SIP alert delivery!',
      ].join('\n'),
    });
    return true;
  }

  if (sub === 'test' || sub === 'drill') {
    const fullDrill = rest.includes('--full-drill');
    const idArg = rest.slice(1).find((x) => !x.startsWith('-'));
    const canary = idArg ? dec.registry.findByPresentedCredential(idArg) : dec.registry.list()[0] || null;
    const res = await dec.triggerLockdown({
      reason: 'Operator `/canary test` alert verification',
      canary,
      actor: 'operator-self-test',
      nodeId: 'local-repl',
      testDrill: !fullDrill,
      fullDrill,
    });
    if (!fullDrill) {
      // Restore benchmark flag after safe non-destructive drill
      dec.benchmarkMode = dec.lockedDown;
      dec.tarpit.setLevel('aggressive');
    }
    push({
      role: 'system',
      text: fullDrill
        ? `🚨 Full Lockdown Drill Executed (${res.actions.join(', ')}) — run \`/canary unlock\` to restore.`
        : `✓ Canary Self-Test Verified (${res.actions.join(', ')}) — alert pipeline exercised without wiping live Vault RAM.`,
    });
    return true;
  }

  if (sub === 'tarpit') {
    const lvl = (rest[1] || '').toLowerCase();
    if (!TARPIT_LEVELS[lvl]) {
      push({
        role: 'info',
        text: `Current tarpit: ${dec.tarpit.level} · Options: ${Object.keys(TARPIT_LEVELS).join(' | ')}`,
      });
      return true;
    }
    dec.tarpit.setLevel(lvl);
    push({ role: 'system', text: `✓ Anti-ARTEX / Crypto tarpit level set to "${lvl}".` });
    return true;
  }

  if (sub === 'sessions') {
    const rows = dec.recorder.listSessions({ limit: 25 });
    if (!rows.length) {
      push({ role: 'info', text: 'No attacker sessions captured yet.' });
      return true;
    }
    const lines = [
      `Captured Attacker & Benchmark Sessions (${rows.length}):`,
      '  Session ID            Actor                  Node / Persona               Steps  Stage  Delay    Est. Toks',
      '  ────────────────────  ─────────────────────  ───────────────────────────  ─────  ─────  ───────  ─────────',
      ...rows.map((s) => {
        const sid = String(s.sessionId).padEnd(20);
        const act = String(s.primaryActor || '?').slice(0, 21).padEnd(21);
        const np = `${s.nodeId}/${s.persona}`.slice(0, 27).padEnd(27);
        const steps = String(s.eventsCount || 0).padStart(5);
        const stg = `S${s.maxTarpitStage || 1}`.padStart(5);
        const dly = `${((s.totalTarpitDelayMs || 0) / 1000).toFixed(1)}s`.padStart(7);
        const toks = String(s.totalEstimatedTokensBurned || 0).padStart(9);
        return `  ${sid}  ${act}  ${np}  ${steps}  ${stg}  ${dly}  ${toks}`;
      }),
      '',
      'Inspect full SHA-256 verified replay: /canary replay <sessionId>',
    ];
    push({ role: 'system', text: lines.join('\n') });
    return true;
  }

  if (sub === 'replay') {
    const sid = rest[1];
    if (!sid) {
      push({ role: 'error', text: 'Usage: /canary replay <sessionId>' });
      return true;
    }
    const replay = dec.recorder.loadReplay(sid);
    if (!replay) {
      push({ role: 'error', text: `No captured session matching "${sid}". Run \`/canary sessions\`.` });
      return true;
    }
    push({ role: 'system', text: formatReplayTimeline(replay) });
    return true;
  }

  if (sub === 'cluster') {
    const secret = dec.registry.getClusterHmacSecret();
    const lanIp = detectLanIpv4();
    const nodes = dec.registry.listClusterNodes();
    const lines = [
      '🍓 Raspberry Pi Cluster Device Mimic Provisioning',
      `  Hub Ingest URL : http://${lanIp}:8080`,
      `  Cluster HMAC   : ${secret}`,
      '',
      '  Deploy distinct personas across your old Pi cluster (Pi Zero 2W / Pi 3 / Pi 4 / Pi 5):',
      `    pi-01 (Crypto Signer) : baffle decoy-node --id pi-eth-01 --persona crypto-validator-pi --port 8545 --hub http://${lanIp}:8080 --secret ${secret}`,
      `    pi-02 (vLLM Gateway)  : baffle decoy-node --id pi-gpu-02 --persona ai-inference-gateway --port 8000 --hub http://${lanIp}:8080 --secret ${secret}`,
      `    pi-03 (MinIO Vault)   : baffle decoy-node --id pi-nas-03 --persona nas-backup-vault --port 9000 --hub http://${lanIp}:8080 --secret ${secret}`,
      `    pi-04 (MCP Bastion)   : baffle decoy-node --id pi-mcp-04 --persona devops-bastion-mcp --port 8788 --hub http://${lanIp}:8080 --secret ${secret}`,
      ...(nodes.length
        ? [
            '',
            `  Registered Cluster Nodes (${nodes.length}):`,
            ...nodes.map(
              (n) =>
                `    · ${n.nodeId.padEnd(14)} [${n.alive ? 'LIVE' : 'stale'}] persona=${n.persona} @ ${n.host}:${n.port} hits=${n.hits}`,
            ),
          ]
        : []),
    ];
    push({ role: 'system', text: lines.join('\n') });
    return true;
  }

  if (sub === 'unlock' || sub === 'release') {
    const st = dec.releaseLockdown();
    push({
      role: 'system',
      text: `✓ Benchmark Mode lockdown released (tarpit=${st.tarpitLevel}). Re-unlock Vault with \`/vault unlock <pass>\` when ready.`,
    });
    return true;
  }

  push({
    role: 'info',
    text: 'Usage: /canary <status | personas | plant <dir> [persona] | test [--full-drill] | tarpit <level> | sessions | replay <id> | cluster | unlock>',
  });
  return true;
}

/**
 * CLI runner for `baffle decoy-node` on Raspberry Pi cluster nodes.
 */
export async function runDecoyNodeCli(argv = [], { stdout = process.stdout, stderr = process.stderr } = {}) {
  let nodeId = undefined;
  let persona = 'crypto-validator-pi';
  let host = '0.0.0.0';
  let port = undefined;
  let tarpitLevel = 'aggressive';
  let hubUrl = process.env.BAFFLE_HUB_URL || '';
  let clusterSecret = process.env.BAFFLE_CLUSTER_SECRET || '';
  let listPersonas = false;

  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    const next = () => argv[++i];
    if (a === '--id' || a === '--node-id') nodeId = next();
    else if (a === '--persona' || a === '-p') persona = next();
    else if (a === '--host') host = next();
    else if (a === '--port') port = Number(next());
    else if (a === '--tarpit') tarpitLevel = next();
    else if (a === '--hub') hubUrl = next();
    else if (a === '--secret') clusterSecret = next();
    else if (a === '--personas' || a === '--list') listPersonas = true;
    else if (a === '-h' || a === '--help') {
      stdout.write(
        `Usage: baffle decoy-node [options]\n\n` +
          `Runs a lightweight (<45 MB RAM) Anti-ARTEX & Crypto-Wallet Tarpit Mimic Node on an old Raspberry Pi.\n\n` +
          `Options:\n` +
          `  --id <nodeId>          cluster node identifier (e.g. pi-eth-01)\n` +
          `  --persona <id>         ${Object.keys(DEVICE_PERSONAS).join(' | ')}\n` +
          `  --host <addr>          bind address (default: 0.0.0.0)\n` +
          `  --port <port>          listen port (default: persona's native port, e.g. 8545 / 8000 / 9000)\n` +
          `  --tarpit <level>       passive | standard | aggressive | abyssal (default: aggressive)\n` +
          `  --hub <http://ip:port> central Baffle appliance/hub URL for instant lockdown & alert ingest\n` +
          `  --secret <hex>         HMAC secret from \`/canary cluster\` on the Baffle hub\n` +
          `  --personas             list all device mimic personas and exit\n`,
      );
      return 0;
    }
  }

  if (listPersonas) {
    for (const p of Object.values(DEVICE_PERSONAS)) {
      stdout.write(`${p.id.padEnd(24)} :${String(p.defaultPort).padEnd(5)} ${p.title} (${p.serverHeader})\n`);
    }
    return 0;
  }

  const spec = DEVICE_PERSONAS[persona];
  if (!spec) {
    stderr.write(`Unknown persona "${persona}". Available: ${Object.keys(DEVICE_PERSONAS).join(', ')}\n`);
    return 2;
  }

  const node = await startPiDecoyNode({
    home: resolveBaffleHome(),
    nodeId,
    persona,
    host,
    port: port ?? spec.defaultPort,
    tarpitLevel,
    hubUrl,
    clusterSecret,
  });

  stderr.write(
    `\n  🍓 Baffle Pi Cluster Mimic Node Live — [${node.nodeId}]\n` +
      `     Persona : ${spec.title} (${node.persona})\n` +
      `     Header  : Server: ${spec.serverHeader}\n` +
      `     Listen  : http://${node.host}:${node.port} (Tarpit: ${tarpitLevel})\n` +
      `     Hub     : ${hubUrl || 'standalone local recording (~/.baffle/deception/sessions)'}\n\n`,
  );

  await new Promise((resolve) => {
    process.once('SIGINT', resolve);
    process.once('SIGTERM', resolve);
  });
  await node.close();
  return 0;
}