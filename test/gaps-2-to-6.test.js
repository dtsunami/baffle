/**
 * Regression Suite for Roadmap Items 2 -> 6 (`test/gaps-2-to-6.test.js`):
 *   2. Pi 5 Out-of-the-Box `playwright-core` Web Channel, Local Speech (`whisper.cpp` + `piper`),
 *      `baffle doctor` (`web-browser` & `voice-speech`), and Atomic Rollback Updater (`update-pi-appliance.sh`).
 *   3. Modal GPU Memory Snapshot Worker (`create_e2ee_fastapi_app` full 5-route parity + `--gpu-snapshot`).
 *   4. Sovereign Teacher Pools (`deepseek_b200`, `ergo`, `frontier`) & Dual-Adapter Hindsight Self-OPD (`--opd-self`).
 *   5. Native iOS Secure Enclave Bridge (`ios/BafflePocketApp.swift` + `pocket.js`) & Zero-Knowledge CGNAT UDP Relay.
 *   6. Dual-Tiered `LICENSE` (`AGPL-3.0-or-later AND Apache-2.0`), `baffle.md` / `docs/parity.md` sync, and strict CI `doctor`.
 */
import { describe, it, expect } from 'vitest';
import { spawnSync } from 'node:child_process';
import { Writable } from 'node:stream';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { parseBaffleArgs, runApplianceCli } from '../bin/baffle.js';
import { runDoctor } from '../src/doctor.js';
import { detectSystemChromium, loadPlaywrightDriver } from '../src/channels/web/browser.js';
import { detectLocalSttBinary, detectLocalWhisperModel } from '../src/channels/voice/tts_stt.js';
import { detectLocalPiperConfig } from '../src/channels/voice/transport.js';
import { ModalEphemeralManager } from '../src/baffle/modal_ephemeral.js';
import { createBaffleSession } from '../src/session/bootstrap.js';
import { SOVEREIGN_TEACHER_POOLS, parseForgeDistillArgs } from '../src/forge/distill.js';
import {
  parseForgeTrainArgs,
  ForgeTrainController,
  formatForgeDryRunSummary,
  summarizeForgeTelemetry,
} from '../src/forge/client.js';
import {
  packRendezvousTicket,
  unpackRendezvousTicket,
  completeRendezvousCrypto,
  startEphemeralP2pRelayServer,
  parseRelayEndpoint,
} from '../src/channels/modem/rendezvous.js';
import { SrtpP2pVoiceChannel } from '../src/channels/voice/sip_srtp_p2p.js';
import { generateX25519Keypair } from '../src/vault/secretbox.js';
import { isolatedHome, makeTmpDir } from './helpers/tmp.js';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(HERE, '..');

function resolvePythonBin() {
  const venvPy =
    process.platform === 'win32'
      ? path.join(REPO_ROOT, '.venv', 'Scripts', 'python.exe')
      : path.join(REPO_ROOT, '.venv', 'bin', 'python');
  return fs.existsSync(venvPy) ? venvPy : process.platform === 'win32' ? 'python' : 'python3';
}

function captureStream() {
  const chunks = [];
  const stream = new Writable({
    write(chunk, _enc, cb) {
      chunks.push(chunk.toString());
      cb();
    },
  });
  stream.text = () => chunks.join('');
  return stream;
}

describe('Item 2: Pi 5 Web Channel (playwright-core), Local Speech, Doctor & Atomic Updater', () => {
  it('declares playwright-core, resolves env-overridden Chromium/Whisper/Piper paths, and reports web-browser + voice-speech in doctor', async () => {
    const pkg = JSON.parse(fs.readFileSync(path.join(REPO_ROOT, 'package.json'), 'utf8'));
    expect(pkg.dependencies['playwright-core']).toBeTruthy();

    const iso = isolatedHome();
    const fakeChrom = path.join(iso.work, 'fake-chromium');
    const fakeWhisper = path.join(iso.work, 'fake-whisper-cli');
    const fakeWhisperModel = path.join(iso.work, 'ggml-tiny.en.bin');
    const fakePiper = path.join(iso.work, 'fake-piper');
    const fakePiperModel = path.join(iso.work, 'en_US-lessac-low.onnx');
    for (const f of [fakeChrom, fakeWhisper, fakeWhisperModel, fakePiper, fakePiperModel]) {
      fs.writeFileSync(f, 'stub');
    }

    const prevEnv = {
      BAFFLE_CHROMIUM_PATH: process.env.BAFFLE_CHROMIUM_PATH,
      BAFFLE_WHISPER_BIN: process.env.BAFFLE_WHISPER_BIN,
      BAFFLE_WHISPER_MODEL: process.env.BAFFLE_WHISPER_MODEL,
      BAFFLE_PIPER_BIN: process.env.BAFFLE_PIPER_BIN,
      BAFFLE_PIPER_MODEL: process.env.BAFFLE_PIPER_MODEL,
    };
    try {
      process.env.BAFFLE_CHROMIUM_PATH = fakeChrom;
      process.env.BAFFLE_WHISPER_BIN = fakeWhisper;
      process.env.BAFFLE_WHISPER_MODEL = fakeWhisperModel;
      process.env.BAFFLE_PIPER_BIN = fakePiper;
      process.env.BAFFLE_PIPER_MODEL = fakePiperModel;

      expect(detectSystemChromium()).toBe(fakeChrom);
      expect(detectLocalSttBinary()).toBe(fakeWhisper);
      expect(detectLocalWhisperModel()).toBe(fakeWhisperModel);
      expect(detectLocalPiperConfig()).toEqual({ bin: fakePiper, model: fakePiperModel });

      const pw = await loadPlaywrightDriver();
      const rep = await runDoctor({ cwd: iso.work, home: iso.home, skipModal: true, binProbe: () => false });
      const webCheck = rep.checks.find((c) => c.id === 'web-browser');
      const speechCheck = rep.checks.find((c) => c.id === 'voice-speech');
      expect(webCheck).toBeTruthy();
      if (pw) {
        expect(webCheck.status).toBe('ok');
        expect(webCheck.detail).toContain(fakeChrom);
      }
      expect(speechCheck?.status).toBe('ok');
      expect(speechCheck?.detail).toContain('tts=piper-neural');
      expect(speechCheck?.detail).toContain('fake-whisper-cli');
    } finally {
      for (const [k, v] of Object.entries(prevEnv)) {
        if (v === undefined) delete process.env[k];
        else process.env[k] = v;
      }
      iso.dispose();
    }
  });

  it('provisions whisper.cpp + piper in install-pi-appliance.sh and supports atomic rollback in update-pi-appliance.sh', async () => {
    const installer = fs.readFileSync(path.join(REPO_ROOT, 'scripts', 'install-pi-appliance.sh'), 'utf8');
    expect(installer).toContain('--with-whisper');
    expect(installer).toContain('--with-piper');
    expect(installer).toContain('BAFFLE_WHISPER_BIN=/usr/local/bin/whisper-cli');
    expect(installer).toContain('BAFFLE_PIPER_BIN=');

    const updater = fs.readFileSync(path.join(REPO_ROOT, 'scripts', 'update-pi-appliance.sh'), 'utf8');
    expect(updater).toContain('/opt/baffle.next');
    expect(updater).toContain('/opt/baffle.prev');
    expect(updater).toContain('/api/appliance/status');
    expect(updater).toContain('rolling back to');

    const out = captureStream();
    const code = await runApplianceCli(['update', '--dry-run'], { stdout: out, stderr: out });
    expect(code).toBe(0);
    expect(out.text()).toContain('Atomic Rollback-Safe Update Plan');
    expect(out.text()).toContain('update-pi-appliance.sh');
  });
});

describe('Item 3: SnapshotE2eeWorker 5-Route FastAPI Parity & --gpu-snapshot Wiring', () => {
  it('shares create_e2ee_fastapi_app across standard and SnapshotE2eeWorker with all 5 E2EE routes', () => {
    const py = spawnSync(
      resolvePythonBin(),
      [
        '-c',
        [
          'import ast, pathlib, sys',
          'sys.path.insert(0, ".")',
          'src = pathlib.Path("baffle_modal/ephemeral_vllm.py").read_text(encoding="utf-8")',
          'tree = ast.parse(src, filename="baffle_modal/ephemeral_vllm.py")',
          'assert src.count("create_e2ee_fastapi_app(") >= 3, "Both workers must use create_e2ee_fastapi_app"',
          'from baffle_modal.ephemeral_vllm import E2EE_REQUIRED_ROUTES, create_e2ee_fastapi_app, build_post_restore_ephemeral_keypair',
          'from baffle_modal.model_specs import get_model_family_spec',
          'assert set(E2EE_REQUIRED_ROUTES) == {"/e2ee/heartbeat", "/e2ee/telemetry", "/e2ee/abort", "/e2ee/shutdown", "/e2ee/chat/stream", "/e2ee/spec_control"}',
          'try:',
          '    import fastapi',
          '    _, _, unseal = build_post_restore_ephemeral_keypair()',
          '    app = create_e2ee_fastapi_app(',
          '        unseal_box=unseal,',
          '        model_repo="thinkingmachines/Inkling-2-Mini",',
          '        family_spec=get_model_family_spec("inkling-2-mini"),',
          '        serving_merged=True,',
          '        effective_max_len=131072,',
          '    )',
          '    paths = {r.path for r in app.routes if hasattr(r, "path")}',
          '    assert set(E2EE_REQUIRED_ROUTES).issubset(paths), f"Missing routes: {set(E2EE_REQUIRED_ROUTES) - paths}"',
          'except ImportError:',
          '    pass',
          'print("SNAPSHOT_E2EE_ROUTES_OK")',
        ].join('\n'),
      ],
      { cwd: REPO_ROOT, encoding: 'utf8', windowsHide: true },
    );
    expect(py.status, py.stderr || py.stdout).toBe(0);
    expect(py.stdout).toContain('SNAPSHOT_E2EE_ROUTES_OK');
  });

  it('forwards --gpu-snapshot across CLI -> session -> ModalEphemeralManager.spawn -> ephemeral_vllm.py', async () => {
    const tmp = makeTmpDir();
    try {
      const argsLog = path.join(tmp, 'snap_args.json');
      const fakeWorker = path.join(tmp, 'fake_snap_worker.mjs');
      fs.writeFileSync(
        fakeWorker,
        `import fs from 'node:fs';
const argv = process.argv.slice(2);
fs.writeFileSync(${JSON.stringify(argsLog)}, JSON.stringify(argv));
process.stdout.write('BAFFLE_MODAL_READY ' + JSON.stringify({
  url: 'http://127.0.0.1:9',
  pubkey: Buffer.alloc(32, 7).toString('base64'),
  model: 'thinkingmachines/Inkling-2-Mini',
  lora: 'inkling2_26b_bf_ops_v2',
  servingMerged: true,
  gpuSnapshot: argv.includes('--gpu-snapshot'),
  maxModelLen: 131072,
  tp: 1,
}) + '\\n');
setTimeout(() => {}, 3000);
`,
      );

      const parsed = parseBaffleArgs(['--modal', '1xb200', '--gpu-snapshot', '-m', 'inkling-2-mini']);
      expect(parsed.gpuSnapshot).toBe(true);
      expect(parsed.overrides.BAFFLE_MODAL_GPU_SNAPSHOT).toBe('1');

      const sess = await createBaffleSession({
        cwd: tmp,
        fastForTests: true,
        overrides: { ...parsed.overrides, BAFFLE_HOME: path.join(tmp, 'bf-home') },
      });
      expect(sess.modalManager.gpuSnapshot).toBe(true);
      await sess.teardown('snap-test');

      const mgr = new ModalEphemeralManager({
        defaultModel: 'inkling-2-mini',
        defaultGpu: '1xb200',
        modalCommand: process.execPath,
        modalArgsPrefix: [fakeWorker],
      });
      const st = await mgr.spawn({ gpuSnapshot: true });
      expect(st.gpuSnapshot).toBe(true);
      const recordedArgs = JSON.parse(fs.readFileSync(argsLog, 'utf8'));
      expect(recordedArgs).toContain('--gpu-snapshot');
      await mgr.kill();
    } finally {
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  });
});

describe('Item 4: Sovereign Teacher Pools (Ergo / DeepSeek-1214 4xB200) & Dual-Adapter Hindsight Self-OPD', () => {
  it('exposes deepseek_b200, ergo, and frontier teacher pools and parses Self-OPD flags + telemetry', () => {
    expect(SOVEREIGN_TEACHER_POOLS.deepseek_b200).toEqual([
      { model: 'deepseek-ai/DeepSeek-V4.1-Flash-1214', gpu: '4xb200' },
    ]);
    expect(SOVEREIGN_TEACHER_POOLS.ergo).toEqual([{ model: 'Amazon-FMR/Ergo', gpu: '4xb200' }]);
    expect(SOVEREIGN_TEACHER_POOLS.frontier).toHaveLength(2);

    const distCfg = parseForgeDistillArgs(['--teachers', 'frontier', '--count', '500']);
    expect(distCfg.maxTokens).toBeGreaterThanOrEqual(24576); // Ergo alwaysReasoning floor

    const iso = isolatedHome();
    try {
      const opdCfg = parseForgeTrainArgs(
        [
          '-m',
          'ripple-65b-preview',
          '--from-adapter',
          'ripple65b_instruct_tx_64k_v6',
          '--adapter',
          'ripple65b_instruct_tx_64k_opd',
          '--opd-only',
          '--opd-steps',
          '50',
          '--opd-topk',
          '64',
          '--opd-max-tokens',
          '768',
          '--opd-lr',
          '3e-6',
          '--gpu',
          '1xb300',
          '--dry-run',
        ],
        { sub: 'opd', home: iso.home },
      );
      expect(opdCfg.opdSelf).toBe(true);
      expect(opdCfg.opdOnly).toBe(true);
      expect(opdCfg.opdSteps).toBe(50);
      expect(opdCfg.opdMaxTokens).toBe(768);
      expect(opdCfg.opdLr).toBe(3e-6);

      const ctl = new ForgeTrainController(opdCfg);
      const spec = ctl.buildModalSpawnSpec({ includeJobId: false });
      expect(spec.args).toContain('--opd-self');
      expect(spec.args).toContain('--opd-only');
      expect(spec.args).toContain('--opd-steps');
      expect(spec.args).toContain('50');
      expect(spec.args).toContain('--opd-max-tokens');
      expect(spec.args).toContain('768');
      expect(formatForgeDryRunSummary(ctl)).toContain('SELF-OPD-ONLY');

      // Telemetry summary tracks `phase: "opd"` ticks cleanly
      const jobDir = path.join(iso.home, 'forge_jobs', 'opd_test_job');
      fs.mkdirSync(jobDir, { recursive: true });
      fs.writeFileSync(
        path.join(jobDir, 'telemetry.jsonl'),
        [
          JSON.stringify({ event: 'telemetry', phase: 'opd', step: 1, loss: 0.42, loss_ema: 0.42, step_ms: 3100, vram_gib: 168.4 }),
          JSON.stringify({ event: 'telemetry', phase: 'opd', step: 2, loss: 0.18, loss_ema: 0.35, step_ms: 2900, vram_gib: 169.1 }),
        ].join('\n') + '\n',
      );
      const sum = summarizeForgeTelemetry(jobDir);
      expect(sum.opd?.steps).toBe(2);
      expect(sum.opd?.firstLoss).toBe(0.42);
      expect(sum.opd?.lastLoss).toBe(0.18);
    } finally {
      iso.dispose();
    }
  });

  it('synthesizes exact verifier hindsight hints in Python for all structural failure modes', () => {
    const py = spawnSync(
      resolvePythonBin(),
      [
        '-c',
        [
          'import ast, pathlib, sys',
          'sys.path.insert(0, ".")',
          'ast.parse(pathlib.Path("baffle_modal/forge_trainer.py").read_text(encoding="utf-8"))',
          'from baffle_modal.forge_trainer import build_hindsight_teacher_hint, compute_self_opd_reverse_kl_loss',
          '',
          '# 1. Clean completion -> empty hindsight hint',
          'ok_txt = "```bf_ops\\n{\\"ops\\": [{\\"op\\": \\"write\\", \\"path\\": \\"a.js\\", \\"text\\": \\"@1\\"}]}\\n--baffle:1--\\nconst u = \\"@sym:URL_01\\";\\nconst x = 1;\\nconst y = 2;\\n--baffle:end--\\n```"',
          'h_ok, sc_ok = build_hindsight_teacher_hint(ok_txt, expected_sentinels=["@sym:URL_01"], require_ops=True)',
          'assert h_ok == "" and sc_ok["reason"] == "ok", (h_ok, sc_ok)',
          '',
          '# 2. Unresolved @NAME payload ref -> targeted payload-inside-fence hint',
          'bad_ref = "```bf_ops\\n{\\"ops\\": [{\\"op\\": \\"write\\", \\"path\\": \\"a.js\\", \\"text\\": \\"@BODY\\"}]}\\n```"',
          'h_ref, sc_ref = build_hindsight_teacher_hint(bad_ref)',
          'assert "@BODY" in h_ref and "INSIDE the ops code fence" in h_ref, h_ref',
          '',
          '# 3. Missing sentinel -> targeted sentinel preservation hint',
          'no_sent = "```bf_ops\\n{\\"ops\\": [{\\"op\\": \\"read\\", \\"path\\": \\"a.js\\"}]}\\n```"',
          'h_sent, _ = build_hindsight_teacher_hint(no_sent, expected_sentinels=["@vault:sip/password"])',
          'assert "@vault:sip/password" in h_sent, h_sent',
          '',
          '# 4. Multiple ops fences -> batch-in-one-fence hint',
          'two_fences = no_sent + "\\n" + no_sent',
          'h_two, sc_two = build_hindsight_teacher_hint(two_fences)',
          'assert sc_two["reason"] == "multiple_ops_fences" and "at most ONE" in h_two',
          '',
          '# 5. Prose-only task (require_ops=False) passes cleanly when sentinels are preserved',
          'h_prose, sc_prose = build_hindsight_teacher_hint("Configured @sym:EMAIL_01.", expected_sentinels=["@sym:EMAIL_01"], require_ops=False)',
          'assert h_prose == "" and sc_prose["reason"] == "ok"',
          '',
          '# 6. If torch is installed locally, verify Top-K Reverse-KL loss non-negativity & zero minimum',
          'try:',
          '    import torch',
          '    logits = torch.randn(1, 5, 128, requires_grad=True)',
          '    zero_kl = compute_self_opd_reverse_kl_loss(logits, logits.detach(), topk=32)',
          '    assert abs(float(zero_kl.item())) < 1e-5, zero_kl.item()',
          '    other = torch.randn(1, 5, 128)',
          '    pos_kl = compute_self_opd_reverse_kl_loss(logits, other, topk=32)',
          '    assert float(pos_kl.item()) > 0.0',
          '    pos_kl.backward()',
          '    assert logits.grad is not None',
          'except ImportError:',
          '    pass',
          'print("SELF_OPD_HINDSIGHT_OK")',
        ].join('\n'),
      ],
      { cwd: REPO_ROOT, encoding: 'utf8', windowsHide: true },
    );
    expect(py.status, py.stderr || py.stdout).toBe(0);
    expect(py.stdout).toContain('SELF_OPD_HINDSIGHT_OK');
  });
});

describe('Item 5: iOS Secure Enclave FaceID Bridge & Symmetric-CGNAT Zero-Knowledge P2P Relay', () => {
  it('wires Secure Enclave P-256 + FaceID WKScriptMessageHandler in BafflePocketApp.swift and pocket.js', () => {
    const swift = fs.readFileSync(path.join(REPO_ROOT, 'ios', 'BafflePocketApp.swift'), 'utf8');
    expect(swift).toContain('kSecAttrTokenIDSecureEnclave');
    expect(swift).toContain('SecAccessControlCreateWithFlags');
    expect(swift).toContain('.userPresence');
    expect(swift).toContain('.deviceOwnerAuthentication');
    expect(swift).toContain('SecKeyCreateEncryptedData');
    expect(swift).toContain('SecKeyCreateDecryptedData');
    expect(swift).toContain('WKScriptMessageHandler');
    expect(swift).toContain('"baffleSecureEnclave"');

    const pocketHtml = fs.readFileSync(path.join(REPO_ROOT, 'src', 'ui', 'pocket', 'index.html'), 'utf8');
    const pocketJs = fs.readFileSync(path.join(REPO_ROOT, 'src', 'ui', 'pocket', 'pocket.js'), 'utf8');
    expect(pocketHtml).toContain('btnFaceIdUnlock');
    expect(pocketJs).toContain('baffleSecureEnclave');
    expect(pocketJs).toContain('__baffleSeResolve');
  });

  it('automatically falls back to zero-knowledge UDP relay when direct P2P hole-punch is blocked by symmetric CGNAT', async () => {
    expect(parseRelayEndpoint('203.0.113.10:34780')).toEqual({ host: '203.0.113.10', port: 34780 });
    expect(parseRelayEndpoint('')).toBeNull();

    const relaySrv = await startEphemeralP2pRelayServer({ host: '127.0.0.1', port: 0 });
    let alice = null;
    let bob = null;
    let aliceSrtp = null;
    let bobSrtp = null;
    try {
      const psk = 'cgnat-speakerphone-psk';
      const aliceKp = await generateX25519Keypair();
      const bobKp = await generateX25519Keypair();

      // Simulate strict symmetric CGNAT: both peers advertise unreachable mapped UDP ports (`127.0.0.1:9` discard)
      // so direct P2P packets never arrive and `punchNat()` MUST fall back to `relaySrv.endpoint`!
      const aliceTicketBytes = packRendezvousTicket({
        publicKey: aliceKp.publicKey,
        ip: '127.0.0.1',
        port: 9,
        role: 1,
        psk,
      });
      const bobTicketBytes = packRendezvousTicket({
        publicKey: bobKp.publicKey,
        ip: '127.0.0.1',
        port: 9,
        role: 2,
        psk,
      });

      const aliceDecodedBob = unpackRendezvousTicket(bobTicketBytes, { psk });
      const bobDecodedAlice = unpackRendezvousTicket(aliceTicketBytes, { psk });

      alice = await completeRendezvousCrypto({
        ownKeypair: aliceKp,
        peerTicket: aliceDecodedBob,
        isInitiator: true,
        relayEndpoint: relaySrv.endpoint,
      });
      bob = await completeRendezvousCrypto({
        ownKeypair: bobKp,
        peerTicket: bobDecodedAlice,
        isInitiator: false,
        relayEndpoint: relaySrv.endpoint,
      });

      const [resA, resB] = await Promise.all([
        alice.punchNat({ timeoutMs: 1200 }),
        bob.punchNat({ timeoutMs: 1200 }),
      ]);
      expect(resA.connected).toBe(true);
      expect(resB.connected).toBe(true);
      expect(resA.viaRelay).toBe(true);
      expect(resB.viaRelay).toBe(true);
      expect(resA.sas).toBe(resB.sas);
      expect(relaySrv.activeRooms()).toBe(1);

      // Verify end-to-end encrypted SRTP audio + bf_ops JSON multiplex cleanly over the zero-knowledge relay!
      aliceSrtp = new SrtpP2pVoiceChannel({ p2pSession: alice, codec: 'ulaw-8k' });
      bobSrtp = new SrtpP2pVoiceChannel({ p2pSession: bob, codec: 'ulaw-8k' });

      const rxJsonPromise = new Promise((resolve) => bobSrtp.once('control', resolve));
      const rxAudioPromise = new Promise((resolve) => bobSrtp.once('audio-rx', resolve));

      await aliceSrtp.sendControl({ op: 'ping', via: 'cgnat-relay' });
      const frame = new Int16Array(160);
      for (let i = 0; i < frame.length; i++) frame[i] = Math.round(Math.sin(i * 0.25) * 12000);
      await aliceSrtp.sendAudio(frame, { sampleRate: 8000 });

      const rxJson = await rxJsonPromise;
      const rxAudio = await rxAudioPromise;
      expect(rxJson).toEqual({ op: 'ping', via: 'cgnat-relay' });
      expect(rxAudio.pcm.length).toBe(160);
    } finally {
      aliceSrtp?.close();
      bobSrtp?.close();
      alice?.close();
      bob?.close();
      await relaySrv.close();
    }
  });
});

describe('Item 6: Dual-Tiered LICENSE, Roadmap Checkboxes, Parity Doc & Strict CI Doctor', () => {
  it('ships root dual LICENSE, completed Phase 1-4 checkboxes in baffle.md, synced parity.md, and unmasked CI doctor', () => {
    const lic = fs.readFileSync(path.join(REPO_ROOT, 'LICENSE'), 'utf8');
    expect(lic).toContain('Apache-2.0');
    expect(lic).toContain('AGPL-3.0-or-later');

    const pkg = JSON.parse(fs.readFileSync(path.join(REPO_ROOT, 'package.json'), 'utf8'));
    expect(pkg.license).toBe('AGPL-3.0-or-later AND Apache-2.0');
    expect(pkg.files).toContain('LICENSE');

    const baffleMd = fs.readFileSync(path.join(REPO_ROOT, 'baffle.md'), 'utf8');
    expect(baffleMd).not.toMatch(/^\s*-\s*\[\s\]/m);
    expect((baffleMd.match(/^\s*-\s*\[x\]/gim) || []).length).toBe(12);

    const parityMd = fs.readFileSync(path.join(REPO_ROOT, 'docs', 'parity.md'), 'utf8');
    expect(parityMd).toContain('src/ui/TxPane.js');
    expect(parityMd).not.toContain('baffle has no equivalent concept');

    const ciYml = fs.readFileSync(path.join(REPO_ROOT, '.github', 'workflows', 'ci.yml'), 'utf8');
    expect(ciYml).toContain('BAFFLE_PROVIDER: ollama');
    expect(ciYml).not.toContain('doctor --cwd . || true');
  });
});