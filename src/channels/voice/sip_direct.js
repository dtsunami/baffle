/**
 * Pure-JS Ephemeral SIP + RTP (`G.711 u-law` 8kHz + RFC 2833 DTMF) User-Agent (`sip_direct.js`).
 *
 * Zero Asterisk dependency on Windows, macOS, or standalone Linux!
 *
 * Implements RFC 3261 (SIP/2.0 over UDP with `rport` symmetric NAT traversal), RFC 2617/7616
 * Digest MD5 `WWW-Authenticate` / `Proxy-Authenticate` (`qop=auth` & legacy), SDP negotiation
 * (`PCMU/8000` payload 0 + `telephone-event/8000` payload 101), bidirectional 20ms (`160-byte`)
 * G.711 u-law RTP streaming, RFC 2833 out-of-band DTMF bursts, and clean `REGISTER Expires: 0`
 * unregistration the instant `baffle` exits!
 */
import dgram from 'node:dgram';
import crypto from 'node:crypto';
import os from 'node:os';
import { EventEmitter } from 'node:events';
import { pcm16ToUlaw, ulawToPcm16 } from '../modem/dsp_wasm.js';

const DTMF_CODES = {
  '0': 0, '1': 1, '2': 2, '3': 3, '4': 4, '5': 5, '6': 6, '7': 7, '8': 8, '9': 9,
  '*': 10, '#': 11, 'A': 12, 'B': 13, 'C': 14, 'D': 15,
};

function md5Hex(str) {
  return crypto.createHash('md5').update(str, 'utf8').digest('hex');
}

/**
 * Parse a `WWW-Authenticate` or `Proxy-Authenticate` `Digest ...` header.
 */
export function parseDigestChallenge(headerVal) {
  const raw = String(headerVal || '').replace(/^Digest\s+/i, '');
  const params = {};
  const re = /([A-Za-z0-9_-]+)\s*=\s*(?:"([^"]*)"|([^,\s]+))/g;
  let m;
  while ((m = re.exec(raw)) !== null) {
    params[m[1].toLowerCase()] = m[2] !== undefined ? m[2] : m[3];
  }
  return params;
}

/**
 * Compute RFC 2617 Digest `Authorization` / `Proxy-Authorization` header value.
 */
export function buildDigestHeader({ method, uri, username, password, challenge, nc = '00000001', cnonce }) {
  const realm = challenge.realm || '';
  const nonce = challenge.nonce || '';
  const algo = (challenge.algorithm || 'MD5').toUpperCase();
  if (algo !== 'MD5') {
    throw new Error(`Unsupported SIP Digest algorithm: ${algo}`);
  }
  const qopList = (challenge.qop || '')
    .split(',')
    .map((s) => s.trim())
    .filter(Boolean);
  const useAuthQop = qopList.includes('auth');
  const cn = cnonce || crypto.randomBytes(6).toString('hex');

  const ha1 = md5Hex(`${username}:${realm}:${password}`);
  const ha2 = md5Hex(`${method}:${uri}`);
  const response = useAuthQop
    ? md5Hex(`${ha1}:${nonce}:${nc}:${cn}:auth:${ha2}`)
    : md5Hex(`${ha1}:${nonce}:${ha2}`);

  const parts = [
    `username="${username}"`,
    `realm="${realm}"`,
    `nonce="${nonce}"`,
    `uri="${uri}"`,
    `response="${response}"`,
    `algorithm=MD5`,
  ];
  if (challenge.opaque) parts.push(`opaque="${challenge.opaque}"`);
  if (useAuthQop) {
    parts.push(`qop=auth`, `nc=${nc}`, `cnonce="${cn}"`);
  }
  return `Digest ${parts.join(', ')}`;
}

/**
 * Parse a raw SIP message (`Buffer` or `string`) into `{isRequest, method, uri, status, reason, headers, body}`.
 */
export function parseSipMessage(raw) {
  const text = Buffer.isBuffer(raw) ? raw.toString('utf8') : String(raw);
  const sep = text.indexOf('\r\n\r\n');
  const headPart = sep === -1 ? text : text.slice(0, sep);
  const body = sep === -1 ? '' : text.slice(sep + 4);
  const lines = headPart.split('\r\n');
  const startLine = lines[0] || '';

  const headers = {};
  for (let i = 1; i < lines.length; i++) {
    const idx = lines[i].indexOf(':');
    if (idx === -1) continue;
    const key = lines[i].slice(0, idx).trim().toLowerCase();
    const val = lines[i].slice(idx + 1).trim();
    // Expand compact SIP headers (v->via, f->from, t->to, i->call-id, c->content-type, l->content-length, m->contact)
    const normKey = COMPACT_HEADERS[key] || key;
    if (headers[normKey] === undefined) headers[normKey] = val;
    else if (Array.isArray(headers[normKey])) headers[normKey].push(val);
    else headers[normKey] = [headers[normKey], val];
  }

  if (startLine.startsWith('SIP/2.0')) {
    const m = /^SIP\/2\.0\s+(\d{3})\s*(.*)$/.exec(startLine);
    return {
      isRequest: false,
      status: m ? Number(m[1]) : 0,
      reason: m ? m[2].trim() : '',
      headers,
      body,
    };
  }

  const m = /^([A-Z]+)\s+(\S+)\s+SIP\/2\.0$/.exec(startLine);
  return {
    isRequest: true,
    method: m ? m[1] : '',
    uri: m ? m[2] : '',
    headers,
    body,
  };
}

const COMPACT_HEADERS = {
  v: 'via',
  f: 'from',
  t: 'to',
  i: 'call-id',
  c: 'content-type',
  l: 'content-length',
  m: 'contact',
};

/** Parse remote RTP IP + port from SDP (`c=IN IP4 ...` and `m=audio <port> RTP/AVP ...`). */
export function parseSdpAudioEndpoint(sdp) {
  let host = null;
  let port = null;
  for (const rawLine of String(sdp || '').split(/\r?\n/)) {
    const line = rawLine.trim();
    const cm = /^c=IN\s+IP4\s+(\S+)/i.exec(line);
    if (cm) host = cm[1];
    const mm = /^m=audio\s+(\d+)\s+RTP\/AVP/i.exec(line);
    if (mm) port = Number(mm[1]);
  }
  return host && port ? { host, port } : null;
}

export function buildSdpOffer({ localIp, rtpPort, sessionId = Date.now() }) {
  return [
    'v=0',
    `o=baffle ${sessionId} ${sessionId} IN IP4 ${localIp}`,
    's=baffle-ephemeral',
    `c=IN IP4 ${localIp}`,
    't=0 0',
    `m=audio ${rtpPort} RTP/AVP 0 101`,
    'a=rtpmap:0 PCMU/8000',
    'a=rtpmap:101 telephone-event/8000',
    'a=fmtp:101 0-15',
    'a=ptime:20',
    'a=sendrecv',
    '',
  ].join('\r\n');
}

function detectLocalIpv4(remoteHost = '8.8.8.8') {
  const nets = os.networkInterfaces();
  for (const list of Object.values(nets)) {
    for (const iface of list || []) {
      if (iface.family === 'IPv4' && !iface.internal) {
        return iface.address;
      }
    }
  }
  void remoteHost;
  return '127.0.0.1';
}

/**
 * Ephemeral Direct SIP + RTP User-Agent (`SipDirectTransport`).
 */
export class SipDirectTransport extends EventEmitter {
  /**
   * @param {{
   *   server: string,
   *   port?: number,
   *   username: string,
   *   password: string,
   *   callerId?: string,
   *   expiresSec?: number,
   *   bindHost?: string
   * }} opts
   */
  constructor(opts) {
    super();
    this.server = opts.server;
    this.port = opts.port || 5060;
    this.username = opts.username;
    this.password = opts.password;
    this.callerId = opts.callerId || opts.username;
    this.expiresSec = opts.expiresSec ?? 120;
    this.bindHost = opts.bindHost || '0.0.0.0';

    this.sipSock = null;
    this.rtpSock = null;
    this.localIp = detectLocalIpv4();
    this.localSipPort = 0;
    this.localRtpPort = 0;

    this.registered = false;
    this.regCallId = `${crypto.randomBytes(8).toString('hex')}@baffle`;
    this.regCseq = 1;
    this.regTimer = null;

    /** Active call state (single foreground call line per ephemeral session) */
    this.call = null;
    this.pendingWaiters = new Map(); // callId -> resolver
    this.rtpSeq = crypto.randomInt(1, 30000);
    this.rtpTimestamp = crypto.randomInt(1, 0x0fffffff);
    this.rtpSsrc = crypto.randomInt(1, 0x7fffffff);
    this.txQueueUlaw = [];
    this.rxPcmChunks = [];
    this.rtpTxTimer = null;
  }

  async #ensureSockets() {
    if (this.sipSock && this.rtpSock) return;
    this.sipSock = dgram.createSocket('udp4');
    this.rtpSock = dgram.createSocket('udp4');

    await new Promise((resolve, reject) => {
      this.sipSock.once('error', reject);
      this.sipSock.bind(0, this.bindHost, () => {
        this.localSipPort = this.sipSock.address().port;
        resolve();
      });
    });

    await new Promise((resolve, reject) => {
      this.rtpSock.once('error', reject);
      this.rtpSock.bind(0, this.bindHost, () => {
        this.localRtpPort = this.rtpSock.address().port;
        resolve();
      });
    });

    this.sipSock.on('message', (msg, rinfo) => this.#onSipPacket(msg, rinfo));
    this.rtpSock.on('message', (msg) => this.#onRtpPacket(msg));
  }

  #sendSip(rawText, host = this.server, port = this.port) {
    if (!this.sipSock) return;
    const buf = Buffer.from(rawText, 'utf8');
    this.sipSock.send(buf, port, host);
  }

  #onSipPacket(buf, rinfo) {
    // Keepalive CRLF pong
    if (buf.length <= 4) return;
    const msg = parseSipMessage(buf);
    const callId = Array.isArray(msg.headers['call-id'])
      ? msg.headers['call-id'][0]
      : msg.headers['call-id'];

    // Discover public NAT address from `received=` + `rport=` in Via if behind NAT
    const via = Array.isArray(msg.headers.via) ? msg.headers.via[0] : msg.headers.via || '';
    const recMatch = /received=([0-9.]+)/.exec(via);
    if (recMatch && this.bindHost !== '127.0.0.1') {
      this.publicIp = recMatch[1];
    }

    if (!msg.isRequest) {
      const waiter = callId ? this.pendingWaiters.get(callId) : null;
      if (waiter) waiter(msg);
      return;
    }

    // Handle inbound requests (`OPTIONS` keepalive, `BYE`, incoming `INVITE`, `CANCEL`, `ACK`)
    if (msg.method === 'OPTIONS') {
      const resp = this.#buildResponse(msg, 200, 'OK');
      this.#sendSip(resp, rinfo.address, rinfo.port);
      return;
    }

    if (msg.method === 'BYE') {
      const resp = this.#buildResponse(msg, 200, 'OK');
      this.#sendSip(resp, rinfo.address, rinfo.port);
      if (this.call && this.call.callId === callId) {
        this.#stopRtpPump();
        this.call.state = 'ended';
        this.emit('hangup', { callId, by: 'remote' });
        this.call = null;
      }
      return;
    }

    if (msg.method === 'INVITE') {
      const ringing = this.#buildResponse(msg, 180, 'Ringing');
      this.#sendSip(ringing, rinfo.address, rinfo.port);
      const remoteRtp = parseSdpAudioEndpoint(msg.body);
      this.call = {
        callId,
        direction: 'inbound',
        fromHeader: msg.headers.from,
        toHeader: msg.headers.to,
        inviteMsg: msg,
        remoteHost: rinfo.address,
        remotePort: rinfo.port,
        remoteRtp,
        state: 'ringing',
        startedAt: Date.now(),
      };
      this.emit('incoming-call', {
        callId,
        from: msg.headers.from,
        answer: () => this.answerIncoming(),
        reject: () => this.hangup(),
      });
    }
  }

  answerIncoming() {
    if (!this.call || this.call.state !== 'ringing' || !this.call.inviteMsg) {
      throw new Error('No ringing inbound call to answer');
    }
    const sdp = buildSdpOffer({
      localIp: this.publicIp || this.localIp,
      rtpPort: this.localRtpPort,
    });
    const toTag = crypto.randomBytes(4).toString('hex');
    const msg = this.call.inviteMsg;
    const resp = this.#buildResponse(msg, 200, 'OK', {
      toTag,
      contentType: 'application/sdp',
      body: sdp,
    });
    this.#sendSip(resp, this.call.remoteHost, this.call.remotePort);
    this.call.toTag = toTag;
    this.call.state = 'up';
    this.#startRtpPump();
    this.emit('call-up', { callId: this.call.callId, direction: 'inbound' });
  }

  /**
   * Decline a ringing inbound call pre-answer (`603 Decline` — zero live-line confirmation for blocklisted numbers!).
   */
  rejectIncoming({ status = 603, reason = 'Decline' } = {}) {
    if (!this.call || this.call.state !== 'ringing' || !this.call.inviteMsg) {
      return { rejected: false };
    }
    const c = this.call;
    this.call = null;
    const toTag = crypto.randomBytes(4).toString('hex');
    const resp = this.#buildResponse(c.inviteMsg, status, reason, { toTag });
    this.#sendSip(resp, c.remoteHost, c.remotePort);
    this.emit('hangup', { callId: c.callId, by: 'shield-reject', status });
    return { rejected: true, callId: c.callId, status };
  }

  /**
   * Forward a ringing inbound call straight to the operator's cell phone via SIP `302 Moved Temporarily`!
   */
  redirectIncoming(targetNumber) {
    if (!this.call || this.call.state !== 'ringing' || !this.call.inviteMsg) {
      throw new Error('No ringing inbound call to redirect');
    }
    const cleanTarget = String(targetNumber).replace(/[^\d+]/g, '').replace(/^\+/, '');
    if (!cleanTarget) throw new Error('Invalid redirect target number');
    const c = this.call;
    this.call = null;
    const toTag = crypto.randomBytes(4).toString('hex');
    const contactOverride = `<sip:${cleanTarget}@${this.server}>`;
    const resp = this.#buildResponse(c.inviteMsg, 302, 'Moved Temporarily', {
      toTag,
      contactOverride,
    });
    this.#sendSip(resp, c.remoteHost, c.remotePort);
    this.emit('forwarded', { callId: c.callId, target: cleanTarget, method: '302-redirect' });
    return { forwarded: true, callId: c.callId, target: cleanTarget, method: '302-redirect' };
  }

  /**
   * Blind-transfer an answered/screened SIP call to the operator's cell phone via RFC 3515 `REFER`!
   */
  transferActiveCall(targetNumber) {
    if (!this.call || this.call.state !== 'up') {
      throw new Error('No active answered call to transfer');
    }
    const cleanTarget = String(targetNumber).replace(/[^\d+]/g, '').replace(/^\+/, '');
    if (!cleanTarget) throw new Error('Invalid transfer target number');
    const c = this.call;
    const contactIp = this.publicIp || this.localIp;
    const branch = `z9hG4bK-${crypto.randomBytes(6).toString('hex')}`;
    const dialogTarget = c.dialogTarget || `sip:${this.server}`;
    const referUri = `sip:${cleanTarget}@${this.server}`;
    const cseq = (c.cseq || 2) + 1;
    c.cseq = cseq;
    const refer = [
      `REFER ${dialogTarget} SIP/2.0`,
      `Via: SIP/2.0/UDP ${contactIp}:${this.localSipPort};rport;branch=${branch}`,
      `Max-Forwards: 70`,
      `From: <sip:${this.username}@${this.server}>;tag=${c.fromTag || crypto.randomBytes(4).toString('hex')}`,
      `To: ${c.toHeader}`,
      `Call-ID: ${c.callId}`,
      `CSeq: ${cseq} REFER`,
      `Refer-To: <${referUri}>`,
      `Referred-By: <sip:${this.username}@${this.server}>`,
      `Contact: <sip:${this.username}@${contactIp}:${this.localSipPort}>`,
      `User-Agent: baffle/0.1`,
      `Content-Length: 0`,
      '',
      '',
    ].join('\r\n');
    this.#sendSip(refer, c.remoteHost || this.server, c.remotePort || this.port);
    this.emit('forwarded', { callId: c.callId, target: cleanTarget, method: 'REFER' });
    return { forwarded: true, callId: c.callId, target: cleanTarget, method: 'REFER' };
  }

  #buildResponse(reqMsg, status, reason, { toTag, contentType, contactOverride, body = '' } = {}) {
    const vias = Array.isArray(reqMsg.headers.via) ? reqMsg.headers.via : [reqMsg.headers.via];
    let toHdr = reqMsg.headers.to || '';
    if (toTag && !/;tag=/i.test(toHdr)) toHdr = `${toHdr};tag=${toTag}`;
    const bodyBytes = Buffer.byteLength(body, 'utf8');
    const contactVal =
      contactOverride || `<sip:${this.username}@${this.publicIp || this.localIp}:${this.localSipPort}>`;
    const lines = [
      `SIP/2.0 ${status} ${reason}`,
      ...vias.filter(Boolean).map((v) => `Via: ${v}`),
      `From: ${reqMsg.headers.from}`,
      `To: ${toHdr}`,
      `Call-ID: ${reqMsg.headers['call-id']}`,
      `CSeq: ${reqMsg.headers.cseq}`,
      `Contact: ${contactVal}`,
      `User-Agent: baffle/0.1`,
      ...(contentType ? [`Content-Type: ${contentType}`] : []),
      `Content-Length: ${bodyBytes}`,
      '',
      body,
    ];
    return lines.join('\r\n');
  }

  /**
   * Ephemeral SIP `REGISTER` (or `Expires: 0` unregister).
   */
  async register({ expires = this.expiresSec, timeoutMs = 6000 } = {}) {
    await this.#ensureSockets();
    const uri = `sip:${this.server}`;
    const fromTag = crypto.randomBytes(5).toString('hex');

    const sendReg = (authHeader = null) => {
      const cseq = this.regCseq++;
      const branch = `z9hG4bK-${crypto.randomBytes(6).toString('hex')}`;
      const contactIp = this.publicIp || this.localIp;
      const lines = [
        `REGISTER ${uri} SIP/2.0`,
        `Via: SIP/2.0/UDP ${contactIp}:${this.localSipPort};rport;branch=${branch}`,
        `Max-Forwards: 70`,
        `From: <sip:${this.username}@${this.server}>;tag=${fromTag}`,
        `To: <sip:${this.username}@${this.server}>`,
        `Call-ID: ${this.regCallId}`,
        `CSeq: ${cseq} REGISTER`,
        `Contact: <sip:${this.username}@${contactIp}:${this.localSipPort}>`,
        `Expires: ${expires}`,
        ...(authHeader ? [authHeader] : []),
        `User-Agent: baffle/0.1`,
        `Content-Length: 0`,
        '',
        '',
      ];
      this.#sendSip(lines.join('\r\n'));
    };

    const res = await this.#transact(this.regCallId, () => sendReg(null), (challengeHdr, isProxy) => {
      const challenge = parseDigestChallenge(challengeHdr);
      const digest = buildDigestHeader({
        method: 'REGISTER',
        uri,
        username: this.username,
        password: this.password,
        challenge,
      });
      const hName = isProxy ? 'Proxy-Authorization' : 'Authorization';
      sendReg(`${hName}: ${digest}`);
    }, timeoutMs);

    if (res.status !== 200) {
      throw new Error(`SIP REGISTER rejected (${res.status} ${res.reason})`);
    }

    this.registered = expires > 0;
    if (this.regTimer) {
      clearInterval(this.regTimer);
      this.regTimer = null;
    }
    if (this.registered && expires >= 30) {
      this.regTimer = setInterval(() => {
        this.register({ expires }).catch((err) => this.emit('error', err));
      }, Math.max(15_000, Math.floor(expires * 750)));
      this.regTimer.unref?.();
    }
    return { registered: this.registered, server: this.server, expires };
  }

  /**
   * Place an outbound SIP `INVITE` call with `8 kHz` G.711 u-law + RFC 2833 DTMF SDP.
   */
  async dial(destination, { timeoutMs = 25_000 } = {}) {
    await this.#ensureSockets();
    if (this.call) throw new Error('A call is already active — hang up first');

    const cleanDest = String(destination).replace(/^sip:/, '').split('@')[0];
    const targetUri = `sip:${cleanDest}@${this.server}`;
    const callId = `${crypto.randomBytes(8).toString('hex')}@baffle`;
    const fromTag = crypto.randomBytes(5).toString('hex');
    let cseq = 1;
    const contactIp = this.publicIp || this.localIp;
    const sdp = buildSdpOffer({ localIp: contactIp, rtpPort: this.localRtpPort });

    const sendInvite = (authHeader = null) => {
      const curCseq = cseq++;
      const branch = `z9hG4bK-${crypto.randomBytes(6).toString('hex')}`;
      const lines = [
        `INVITE ${targetUri} SIP/2.0`,
        `Via: SIP/2.0/UDP ${contactIp}:${this.localSipPort};rport;branch=${branch}`,
        `Max-Forwards: 70`,
        `From: "${this.callerId}" <sip:${this.username}@${this.server}>;tag=${fromTag}`,
        `To: <${targetUri}>`,
        `Call-ID: ${callId}`,
        `CSeq: ${curCseq} INVITE`,
        `Contact: <sip:${this.username}@${contactIp}:${this.localSipPort}>`,
        ...(authHeader ? [authHeader] : []),
        `Allow: INVITE, ACK, CANCEL, BYE, OPTIONS`,
        `User-Agent: baffle/0.1`,
        `Content-Type: application/sdp`,
        `Content-Length: ${Buffer.byteLength(sdp, 'utf8')}`,
        '',
        sdp,
      ];
      this.#sendSip(lines.join('\r\n'));
      return curCseq;
    };

    let inviteCseq = 1;
    const res = await this.#transact(
      callId,
      () => {
        inviteCseq = sendInvite(null);
      },
      (challengeHdr, isProxy, challengeResp) => {
        // RFC 3261 requires ACK for the 401/407 before resending authenticated INVITE
        this.#sendAck({ targetUri, callId, fromTag, toHeader: challengeResp.headers.to, cseq: inviteCseq });
        const challenge = parseDigestChallenge(challengeHdr);
        const digest = buildDigestHeader({
          method: 'INVITE',
          uri: targetUri,
          username: this.username,
          password: this.password,
          challenge,
        });
        const hName = isProxy ? 'Proxy-Authorization' : 'Authorization';
        inviteCseq = sendInvite(`${hName}: ${digest}`);
      },
      timeoutMs,
    );

    if (res.status !== 200) {
      throw new Error(`SIP INVITE failed (${res.status} ${res.reason})`);
    }

    // Extract Contact target for in-dialog ACK & BYE
    const remoteContactMatch = /<([^>]+)>/.exec(res.headers.contact || '');
    const dialogTarget = remoteContactMatch ? remoteContactMatch[1] : targetUri;
    this.#sendAck({
      targetUri: dialogTarget,
      callId,
      fromTag,
      toHeader: res.headers.to,
      cseq: inviteCseq,
    });

    const remoteRtp = parseSdpAudioEndpoint(res.body);
    this.call = {
      callId,
      direction: 'outbound',
      destination: cleanDest,
      dialogTarget,
      fromTag,
      toHeader: res.headers.to,
      cseq: inviteCseq + 1,
      remoteRtp,
      state: 'up',
      startedAt: Date.now(),
    };

    this.rxPcmChunks = [];
    this.#startRtpPump();
    this.emit('call-up', { callId, destination: cleanDest, remoteRtp });
    return { callId, destination: cleanDest, remoteRtp };
  }

  #sendAck({ targetUri, callId, fromTag, toHeader, cseq }) {
    const contactIp = this.publicIp || this.localIp;
    const branch = `z9hG4bK-${crypto.randomBytes(6).toString('hex')}`;
    const ack = [
      `ACK ${targetUri} SIP/2.0`,
      `Via: SIP/2.0/UDP ${contactIp}:${this.localSipPort};rport;branch=${branch}`,
      `Max-Forwards: 70`,
      `From: <sip:${this.username}@${this.server}>;tag=${fromTag}`,
      `To: ${toHeader || `<${targetUri}>`}`,
      `Call-ID: ${callId}`,
      `CSeq: ${cseq} ACK`,
      `Content-Length: 0`,
      '',
      '',
    ].join('\r\n');
    this.#sendSip(ack);
  }

  /**
   * Queue `8 kHz` 16-bit signed mono PCM (`Int16Array`) onto the outbound 20ms G.711 u-law RTP stream.
   */
  sendPcm8k(pcm8k) {
    if (!this.call || this.call.state !== 'up') {
      throw new Error('No active SIP call');
    }
    const ulaw = pcm16ToUlaw(pcm8k);
    for (let off = 0; off < ulaw.length; off += 160) {
      const frame = Buffer.alloc(160, 0xff); // 0xff is G.711 u-law silence
      ulaw.copy(frame, 0, off, Math.min(off + 160, ulaw.length));
      this.txQueueUlaw.push({ pt: 0, marker: off === 0, payload: frame, tsStep: 160 });
    }
    return { queuedFrames: Math.ceil(ulaw.length / 160), durationMs: Math.round((ulaw.length / 8000) * 1000) };
  }

  /**
   * Send RFC 2833 (`telephone-event` payload 101) out-of-band DTMF digits (`0-9`, `*`, `#`, `,` pause).
   */
  sendDtmf(digits) {
    if (!this.call || this.call.state !== 'up') {
      throw new Error('No active SIP call');
    }
    let count = 0;
    for (const ch of String(digits || '').toUpperCase()) {
      if (ch === ',' || ch === 'W') {
        // 500ms silence pause (25 * 20ms frames)
        for (let i = 0; i < 25; i++) {
          this.txQueueUlaw.push({ pt: 0, marker: false, payload: Buffer.alloc(160, 0xff), tsStep: 160 });
        }
        continue;
      }
      const code = DTMF_CODES[ch];
      if (code === undefined) continue;
      count++;
      // 5 * 20ms = 100ms tone burst + 3 end-of-event packets (RFC 2833 §2.5)
      for (let step = 1; step <= 5; step++) {
        const ev = Buffer.alloc(4);
        ev[0] = code;
        ev[1] = 10; // volume -10 dBm0, E=0
        ev.writeUInt16BE(step * 160, 2);
        this.txQueueUlaw.push({ pt: 101, marker: step === 1, payload: ev, tsStep: step === 5 ? 800 : 0 });
      }
      for (let e = 0; e < 3; e++) {
        const endEv = Buffer.alloc(4);
        endEv[0] = code;
        endEv[1] = 0x80 | 10; // E=1 end bit
        endEv.writeUInt16BE(800, 2);
        this.txQueueUlaw.push({ pt: 101, marker: false, payload: endEv, tsStep: 0 });
      }
      // 60ms inter-digit silence
      for (let s = 0; s < 3; s++) {
        this.txQueueUlaw.push({ pt: 0, marker: false, payload: Buffer.alloc(160, 0xff), tsStep: 160 });
      }
    }
    return { sentDigits: count };
  }

  /**
   * Collect incoming `8 kHz` 16-bit PCM audio for `durationMs` (for hold-music FFT, STT, or modem demod).
   */
  async capturePcm8k(durationMs = 2000) {
    if (!this.call || this.call.state !== 'up') {
      throw new Error('No active SIP call');
    }
    const collected = [];
    const onAudio = (pcm) => collected.push(pcm);
    this.on('audio-rx', onAudio);
    try {
      await new Promise((r) => setTimeout(r, durationMs));
    } finally {
      this.off('audio-rx', onAudio);
    }
    const total = collected.reduce((acc, a) => acc + a.length, 0);
    const merged = new Int16Array(total);
    let off = 0;
    for (const c of collected) {
      merged.set(c, off);
      off += c.length;
    }
    return merged;
  }

  #startRtpPump() {
    this.#stopRtpPump();
    this.rtpTxTimer = setInterval(() => {
      if (!this.call || !this.call.remoteRtp || !this.rtpSock) return;
      const item = this.txQueueUlaw.shift() || {
        pt: 0,
        marker: false,
        payload: Buffer.alloc(160, 0xff), // Comfort silence keepalive for symmetric RTP NAT hole
        tsStep: 160,
      };
      const hdr = Buffer.alloc(12);
      hdr[0] = 0x80; // V=2, P=0, X=0, CC=0
      hdr[1] = (item.marker ? 0x80 : 0x00) | (item.pt & 0x7f);
      hdr.writeUInt16BE(this.rtpSeq & 0xffff, 2);
      hdr.writeUInt32BE(this.rtpTimestamp >>> 0, 4);
      hdr.writeUInt32BE(this.rtpSsrc >>> 0, 8);
      this.rtpSeq = (this.rtpSeq + 1) & 0xffff;
      this.rtpTimestamp = (this.rtpTimestamp + item.tsStep) >>> 0;

      const pkt = Buffer.concat([hdr, item.payload]);
      this.rtpSock.send(pkt, this.call.remoteRtp.port, this.call.remoteRtp.host);
    }, 20);
    this.rtpTxTimer.unref?.();
  }

  #stopRtpPump() {
    if (this.rtpTxTimer) {
      clearInterval(this.rtpTxTimer);
      this.rtpTxTimer = null;
    }
    this.txQueueUlaw.length = 0;
  }

  #onRtpPacket(buf) {
    if (buf.length < 12) return;
    const cc = buf[0] & 0x0f;
    const pt = buf[1] & 0x7f;
    const headerLen = 12 + cc * 4;
    if (buf.length <= headerLen) return;
    const payload = buf.subarray(headerLen);
    if (pt === 0) {
      // PCMU G.711 u-law
      const pcm = ulawToPcm16(payload);
      this.emit('audio-rx', pcm);
    } else if (pt === 101 && payload.length >= 4) {
      const endBit = (payload[1] & 0x80) !== 0;
      if (endBit) {
        const digit = Object.entries(DTMF_CODES).find(([, v]) => v === payload[0])?.[0];
        if (digit) this.emit('dtmf-rx', digit);
      }
    }
  }

  async hangup() {
    this.#stopRtpPump();
    if (!this.call) return { hungUp: false };
    const c = this.call;
    this.call = null;

    if (c.state === 'up' && c.dialogTarget) {
      const contactIp = this.publicIp || this.localIp;
      const branch = `z9hG4bK-${crypto.randomBytes(6).toString('hex')}`;
      const bye = [
        `BYE ${c.dialogTarget} SIP/2.0`,
        `Via: SIP/2.0/UDP ${contactIp}:${this.localSipPort};rport;branch=${branch}`,
        `Max-Forwards: 70`,
        `From: <sip:${this.username}@${this.server}>;tag=${c.fromTag}`,
        `To: ${c.toHeader}`,
        `Call-ID: ${c.callId}`,
        `CSeq: ${c.cseq || 2} BYE`,
        `User-Agent: baffle/0.1`,
        `Content-Length: 0`,
        '',
        '',
      ].join('\r\n');
      this.#sendSip(bye);
    } else if (c.inviteMsg) {
      const decline = this.#buildResponse(c.inviteMsg, 486, 'Busy Here');
      this.#sendSip(decline, c.remoteHost, c.remotePort);
    }
    this.emit('hangup', { callId: c.callId, by: 'local' });
    return { hungUp: true, callId: c.callId };
  }

  async #transact(callId, sendInitial, sendAuthed, timeoutMs) {
    return new Promise((resolve, reject) => {
      let challenged = false;
      const timer = setTimeout(() => {
        this.pendingWaiters.delete(callId);
        reject(new Error(`SIP transaction timed out after ${timeoutMs}ms (${this.server}:${this.port})`));
      }, timeoutMs);

      this.pendingWaiters.set(callId, (resp) => {
        // Ignore provisional 100 Trying / 180 Ringing / 183 Session Progress
        if (resp.status >= 100 && resp.status < 200) {
          this.emit('provisional', { callId, status: resp.status, reason: resp.reason });
          return;
        }
        if ((resp.status === 401 || resp.status === 407) && !challenged) {
          const hdr = resp.headers['www-authenticate'] || resp.headers['proxy-authenticate'];
          if (hdr) {
            challenged = true;
            try {
              sendAuthed(Array.isArray(hdr) ? hdr[0] : hdr, resp.status === 407, resp);
              return;
            } catch (err) {
              clearTimeout(timer);
              this.pendingWaiters.delete(callId);
              reject(err);
              return;
            }
          }
        }
        clearTimeout(timer);
        this.pendingWaiters.delete(callId);
        resolve(resp);
      });

      sendInitial();
    });
  }

  /**
   * Ephemeral teardown: hang up active call, send `REGISTER Expires: 0` to `voip.ms`, and close sockets!
   */
  async close() {
    if (this.regTimer) {
      clearInterval(this.regTimer);
      this.regTimer = null;
    }
    if (this.call) {
      await this.hangup().catch(() => {});
    }
    if (this.registered) {
      await this.register({ expires: 0, timeoutMs: 2000 }).catch(() => {});
      this.registered = false;
    }
    if (this.sipSock) {
      try {
        this.sipSock.close();
      } catch {
        /* closed */
      }
      this.sipSock = null;
    }
    if (this.rtpSock) {
      try {
        this.rtpSock.close();
      } catch {
        /* closed */
      }
      this.rtpSock = null;
    }
  }
}