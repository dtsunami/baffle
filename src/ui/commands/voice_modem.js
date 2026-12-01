/**
 * `/sip`, `/rendezvous` & `/modem` Slash Commands (`src/ui/commands/voice_modem.js`).
 */
import dgram from 'node:dgram';
import { autoProvisionVoipms, rankVoipmsPops } from '../../channels/voice/voipms_onboarding.js';
import { listAudioDevices, playPcm16 } from '../../audio/devices.js';
import { recordPcm16 } from '../../audio/capture.js';
import { packModemFrame } from '../../channels/modem/frame.js';
import { modulateFrame } from '../../channels/modem/dsp_wasm.js';
import { modulateDsss, modulateCss } from '../../channels/modem/dsss_chirp.js';
import { generateX25519Keypair } from '../../vault/secretbox.js';
import {
  discoverStunEndpoint,
  packRendezvousTicket,
  unpackRendezvousTicket,
  modulateVoicedFormantFsk,
  demodulateVoicedFormantFsk,
  completeRendezvousCrypto,
} from '../../channels/modem/rendezvous.js';

export async function handleVoiceModemCommand(cmdLower, rest, argStr, deps) {
  const { session, push } = deps;
  const playAudio = deps.playAudio || playPcm16;
  const recordAudio = deps.recordAudio || recordPcm16;

  switch (cmdLower) {
    case '/sip': {
      const sub = (rest[0] || 'status').toLowerCase();
      if (sub === 'setup') {
        const mode = (rest[1] || '').toLowerCase();
        if (!session.vault.unlocked) {
          push({ role: 'error', text: 'Unlock your vault first (`/vault unlock <pass>`) so SIP credentials are stored encrypted!' });
          return true;
        }
        if (mode === 'api' && rest[2] && rest[3]) {
          push({ role: 'system', text: 'Probing fastest voip.ms POP & provisioning hardened sub-account…' });
          const res = await autoProvisionVoipms({ apiUser: rest[2], apiPassword: rest[3] });
          await session.vault.set('sip/server', res.pop);
          await session.vault.set('sip/username', res.subUsername);
          await session.vault.set('sip/password', res.password);
          if (res.primaryDid) await session.vault.set('sip/callerid', res.primaryDid);
          push({
            role: 'system',
            text: `✓ Provisioned ${res.subUsername} @ ${res.pop} (${res.popRttMs ?? '?'}ms RTT, International LOCKED, balance $${res.balance}). Saved to vault.enc!`,
          });
          return true;
        }
        if (mode === 'direct' && rest[2] && rest[3]) {
          push({ role: 'system', text: 'Probing UDP :5060 RTT across 12 regional voip.ms POPs…' });
          const ranked = await rankVoipmsPops({ timeoutMs: 1200 });
          const best = ranked.find((r) => r.reachable)?.host || rest[4] || 'newyork1.voip.ms';
          await session.vault.set('sip/server', best);
          await session.vault.set('sip/username', rest[2]);
          await session.vault.set('sip/password', rest[3]);
          push({ role: 'system', text: `✓ Saved @vault:sip/* using fastest POP ${best}. Run \`/sip listen\` or \`/sip call 4443\`!` });
          return true;
        }
        push({
          role: 'info',
          text: '1-Step Setup:\n  /sip setup api <voipms_email> <api_password>\n  /sip setup direct <123456_sub> <sub_password>',
        });
        return true;
      }
      if (sub === 'listen') {
        const r = await session.voice.listenInbound();
        push({ role: 'system', text: `✓ Ephemeral SIP REGISTERED @ ${r.server} (auto-unregisters on exit)` });
        return true;
      }
      if (sub === 'call') {
        const dest = rest[1];
        if (!dest) {
          push({ role: 'error', text: 'Usage: /sip call <number | 4443>' });
          return true;
        }
        const r = await session.voice.call(dest);
        push({ role: 'system', text: `✓ Connected call ${r.callId} -> ${dest}` });
        return true;
      }
      if (sub === 'say') {
        const txt = argStr.replace(/^say\s+/i, '');
        const r = session.voice.say(txt);
        push({ role: 'system', text: `✓ Spoke (${r.durationMs}ms)` });
        return true;
      }
      if (sub === 'dtmf') {
        const r = session.voice.dtmf(rest[1] || '');
        push({ role: 'system', text: `✓ Sent RFC 2833 DTMF: ${r.sent}` });
        return true;
      }
      if (sub === 'takeover') {
        const r = session.voice.setTakeover(!session.voice.operatorTakeover);
        push({ role: 'system', text: `✓ Local headset audio takeover: ${r.takeover ? 'ON' : 'OFF'}` });
        return true;
      }
      if (sub === 'hangup') {
        await session.voice.hangup();
        push({ role: 'system', text: '✓ Call hung up.' });
        return true;
      }
      push({ role: 'system', text: JSON.stringify(session.voice.status(), null, 2) });
      return true;
    }

    case '/rendezvous': {
      const sub = (rest[0] || 'status').toLowerCase();
      const psk =
        rest[1] ||
        (session.vault.has('modem/psk_default') ? session.vault.get('modem/psk_default') : 'baffle-cell-upgrade');

      if (sub === 'close') {
        session.p2pSession?.close();
        session.p2pSession = null;
        push({ role: 'system', text: '✓ Closed P2P encrypted rendezvous session.' });
        return true;
      }
      if (sub === 'status') {
        push({
          role: 'system',
          text: session.p2pSession
            ? `Active P2P Encrypted Line -> ${session.p2pSession.peerIp}:${session.p2pSession.peerPort} · SAS: ${session.p2pSession.sas}`
            : 'No active rendezvous line. Place cell call on speakerphone and run `/rendezvous init` (Alice) & `/rendezvous join` (Bob).',
        });
        return true;
      }

      if (sub === 'init' || sub === 'join') {
        const isInit = sub === 'init';
        const tempSock = dgram.createSocket('udp4');
        await new Promise((r) => tempSock.bind(0, r));
        const stun = await discoverStunEndpoint(tempSock);
        tempSock.close();

        const ownKp = await generateX25519Keypair();
        const ticket = packRendezvousTicket({
          publicKey: ownKp.publicKey,
          ip: stun.ip,
          port: stun.port,
          role: isInit ? 1 : 2,
          psk,
        });
        const chirp = modulateVoicedFormantFsk(ticket, { sampleRate: 16000 });

        if (isInit) {
          push({
            role: 'system',
            text: `[Rendezvous Initiator] External endpoint ${stun.ip}:${stun.port} — Chirping ${chirp.durationMs}ms Voiced-Formant FSK into speakerphone…`,
          });
          await playAudio(chirp.pcm, { sampleRate: 16000 });
          push({ role: 'system', text: 'Listening 5s for buddy reply chirp…' });
          const rec = await recordAudio({ durationMs: 5000, sampleRate: 16000 });
          const peerRaw = demodulateVoicedFormantFsk(rec.pcm, { sampleRate: rec.sampleRate });
          const peerTicket = unpackRendezvousTicket(peerRaw, { psk });
          const p2p = await completeRendezvousCrypto({ ownKeypair: ownKp, peerTicket, isInitiator: true });
          session.p2pSession = p2p;
          await p2p.punchNat({ timeoutMs: 4000 });
          push({
            role: 'system',
            text: `✓ ENCRYPTED P2P LINE LIVE (${peerTicket.ip}:${peerTicket.port}) · Verify SAS: "${p2p.sas}" — Hang Up Cell Call Now!`,
          });
        } else {
          push({ role: 'system', text: '[Rendezvous Responder] Listening 5s on speakerphone for Initiator chirp…' });
          const rec = await recordAudio({ durationMs: 5000, sampleRate: 16000 });
          const peerRaw = demodulateVoicedFormantFsk(rec.pcm, { sampleRate: rec.sampleRate });
          const peerTicket = unpackRendezvousTicket(peerRaw, { psk });
          await new Promise((r) => setTimeout(r, 400));
          push({ role: 'system', text: `Verified Initiator MAC! Chirping ${chirp.durationMs}ms reply into speakerphone…` });
          await playAudio(chirp.pcm, { sampleRate: 16000 });
          const p2p = await completeRendezvousCrypto({ ownKeypair: ownKp, peerTicket, isInitiator: false });
          session.p2pSession = p2p;
          await p2p.punchNat({ timeoutMs: 4000 });
          push({
            role: 'system',
            text: `✓ ENCRYPTED P2P LINE LIVE (${peerTicket.ip}:${peerTicket.port}) · Verify SAS: "${p2p.sas}" — Hang Up Cell Call Now!`,
          });
        }
        return true;
      }
      push({ role: 'info', text: 'Usage: /rendezvous <init | join | status | close> [psk]' });
      return true;
    }

    case '/modem': {
      const sub = (rest[0] || 'devices').toLowerCase();
      if (sub === 'devices') {
        const devs = listAudioDevices({ refresh: true });
        push({
          role: 'system',
          text: devs.map((d) => `  ${d.id.padEnd(28)} (${d.kind})  ${d.name}`).join('\n'),
        });
        return true;
      }
      if (sub === 'test') {
        const pcm = new Int16Array(16000);
        for (let i = 0; i < pcm.length; i++) {
          const env = i < 800 ? i / 800 : i > 15200 ? (16000 - i) / 800 : 1;
          const f = i < 8000 ? 660 : 880;
          pcm[i] = Math.round(Math.sin((2 * Math.PI * f * i) / 16000) * 14000 * env);
        }
        push({ role: 'system', text: 'Playing 1.0s test tone (660Hz -> 880Hz) on default speaker…' });
        const r = await playAudio(pcm, { sampleRate: 16000 });
        push({ role: 'system', text: `✓ Test tone played via ${r?.backend || 'speaker'}.` });
        return true;
      }
      if (sub === 'send') {
        const profile = rest[1] || 'dsss';
        const msg = argStr.replace(/^send\s+\S+\s+/i, '');
        const psk = session.vault.has('modem/psk_default')
          ? session.vault.get('modem/psk_default')
          : 'baffle-default-psk';
        const frame = await packModemFrame({ payload: msg, psk });
        const mod =
          profile === 'dsss'
            ? modulateDsss(frame, { psk })
            : profile === 'css'
              ? modulateCss(frame)
              : modulateFrame(frame, { profile });
        await playAudio(mod.pcm, { sampleRate: mod.sampleRate });
        push({ role: 'system', text: `✓ Sent ${frame.length}B encrypted frame via ${profile} (${mod.durationMs}ms)` });
        return true;
      }
      push({ role: 'info', text: 'Usage: /modem <devices | test | send <dsss|css|acoustic-fsk|pstn-qpsk|bt-bpsk> <message>>' });
      return true;
    }

    default:
      return false;
  }
}