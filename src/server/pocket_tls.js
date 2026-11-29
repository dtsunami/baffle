/**
 * Zero-Dependency Pure-Node X.509v3 Local Root CA & Ephemeral Leaf TLS Generator (`pocket_tls.js`).
 *
 * Why this exists:
 *   iOS Safari disables `navigator.mediaDevices.getUserMedia` (Camera + Raw Mic), `crypto.subtle`
 *   (WebCrypto Vault), and `navigator.serviceWorker` (offline PWA) on plain `http://<lan-ip>:<port>`.
 *
 *   Instead of shelling out to `openssl` (often missing on Windows), we generate RFC 5280 / Apple
 *   iOS-compliant ECDSA P-256 + SHA-256 certificates directly via `node:crypto`:
 *     1. A persistent local Root CA (`~/.baffle/pocket_ca/{ca.crt,ca.key}`, `CA:TRUE`, 10 yr)
 *        downloadable at `/ca.crt` (`application/x-x509-ca-cert`) for 1-time iOS trust.
 *     2. An ephemeral in-RAM 30-day server certificate (satisfies Apple / CA/B Forum <=47-day leaf
 *        caps) with `SubjectAltName` (`IP:<lanIp>`, `IP:127.0.0.1`, `DNS:localhost`, `DNS:baffle.local`)
 *        and `ExtendedKeyUsage = serverAuth`.
 *     3. Optional override via `BAFFLE_TLS_CERT` + `BAFFLE_TLS_KEY` (e.g. `mkcert` or Tailscale).
 */
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { resolveBaffleHome } from '../session/bootstrap.js';

// ASN.1 OIDs
const OID_ECDSA_SHA256 = [0x2a, 0x86, 0x48, 0xce, 0x3d, 0x04, 0x03, 0x02]; // 1.2.840.10045.4.3.2
const OID_CN = [0x55, 0x04, 0x03]; // 2.5.4.3
const OID_ORG = [0x55, 0x04, 0x0a]; // 2.5.4.10
const OID_SUBJ_KEY_ID = [0x55, 0x1d, 0x0e]; // 2.5.29.14
const OID_KEY_USAGE = [0x55, 0x1d, 0x0f]; // 2.5.29.15
const OID_SAN = [0x55, 0x1d, 0x11]; // 2.5.29.17
const OID_BASIC_CONSTRAINTS = [0x55, 0x1d, 0x13]; // 2.5.29.19
const OID_AUTH_KEY_ID = [0x55, 0x1d, 0x23]; // 2.5.29.35
const OID_EXT_KEY_USAGE = [0x55, 0x1d, 0x25]; // 2.5.29.37
const OID_KP_SERVER_AUTH = [0x2b, 0x06, 0x01, 0x05, 0x05, 0x07, 0x03, 0x01]; // 1.3.6.1.5.5.7.3.1

function derLen(n) {
  if (n < 0x80) return Buffer.from([n]);
  const bytes = [];
  let v = n;
  while (v > 0) {
    bytes.unshift(v & 0xff);
    v = Math.floor(v / 256);
  }
  return Buffer.from([0x80 | bytes.length, ...bytes]);
}

function tlv(tag, body) {
  const b = Buffer.from(body);
  return Buffer.concat([Buffer.from([tag]), derLen(b.length), b]);
}

const seq = (...items) => tlv(0x30, Buffer.concat(items));
const set = (...items) => tlv(0x31, Buffer.concat(items));
const oid = (bytes) => tlv(0x06, Buffer.from(bytes));
const utf8String = (s) => tlv(0x0c, Buffer.from(s, 'utf8'));
const octetString = (b) => tlv(0x04, Buffer.from(b));
const bitString = (b, unused = 0) => tlv(0x03, Buffer.concat([Buffer.from([unused]), Buffer.from(b)]));
const boolTrue = () => Buffer.from([0x01, 0x01, 0xff]);

function integer(rawBuf) {
  let b = Buffer.from(rawBuf);
  let i = 0;
  while (i < b.length - 1 && b[i] === 0) i++;
  b = b.subarray(i);
  if (b[0] & 0x80) b = Buffer.concat([Buffer.from([0x00]), b]);
  return tlv(0x02, b);
}

function asn1Time(date) {
  const iso = date.toISOString(); // YYYY-MM-DDTHH:mm:ss.sssZ
  const yyyy = Number(iso.slice(0, 4));
  const compact = iso.replace(/[-:T]/g, '').slice(0, 14) + 'Z'; // YYYYMMDDHHmmssZ
  if (yyyy < 2050) {
    return tlv(0x17, Buffer.from(compact.slice(2), 'ascii')); // UTCTime YYMMDDHHmmssZ
  }
  return tlv(0x18, Buffer.from(compact, 'ascii')); // GeneralizedTime
}

function x509Name(cn, org = 'Baffle Local Pocket') {
  return seq(
    set(seq(oid(OID_ORG), utf8String(org))),
    set(seq(oid(OID_CN), utf8String(cn))),
  );
}

function x509Ext(oidBytes, critical, extValDer) {
  return critical
    ? seq(oid(oidBytes), boolTrue(), octetString(extValDer))
    : seq(oid(oidBytes), octetString(extValDer));
}

function computeEcSki(publicKey) {
  const jwk = publicKey.export({ format: 'jwk' });
  const uncompressed = Buffer.concat([
    Buffer.from([0x04]),
    Buffer.from(jwk.x, 'base64url'),
    Buffer.from(jwk.y, 'base64url'),
  ]);
  return crypto.createHash('sha1').update(uncompressed).digest();
}

function derToPem(der, label) {
  const b64 = Buffer.from(der).toString('base64');
  const lines = b64.match(/.{1,64}/g) || [];
  return `-----BEGIN ${label}-----\n${lines.join('\n')}\n-----END ${label}-----\n`;
}

function pemToDer(pem) {
  const b64 = String(pem)
    .replace(/-----BEGIN [^-]+-----/g, '')
    .replace(/-----END [^-]+-----/g, '')
    .replace(/\s+/g, '');
  return Buffer.from(b64, 'base64');
}

function isIpv4(s) {
  const parts = String(s || '').split('.');
  return (
    parts.length === 4 &&
    parts.every((p) => /^\d+$/.test(p) && Number(p) >= 0 && Number(p) <= 255)
  );
}

const ALG_ECDSA_SHA256 = seq(oid(OID_ECDSA_SHA256));

/**
 * Sanitize host/rig label for RFC 5280 UTF8String Common Name (<= 64 bytes total CN).
 */
export function resolveRigDisplayName(override) {
  const raw = String(override || process.env.BAFFLE_RIG_NAME || os.hostname() || 'local')
    .trim()
    .replace(/\.local$/i, '')
    .replace(/[^\w.-]+/g, '-')
    .replace(/^-+|-+$/g, '');
  return (raw || 'local').slice(0, 32);
}

export function formatPocketCaCommonName(rigName) {
  return `Baffle Pocket Root CA (${resolveRigDisplayName(rigName)})`;
}

function parseSubjectAttr(subjectStr, key) {
  const m = new RegExp(`(?:^|\\n)${key}=([^\\n]+)`).exec(String(subjectStr || ''));
  return m ? m[1].trim() : '';
}

/**
 * Sign a 10-year Root CA using `privateKey` (either newly generated or reused so upgrading
 * a legacy rig-less `ca.crt` preserves the existing ECDSA P-256 keypair!).
 */
function buildRootCa({ cn, org, privateKey: existingKey } = {}) {
  const rig = resolveRigDisplayName();
  const resolvedCn = cn || formatPocketCaCommonName(rig);
  const resolvedOrg = org || `Baffle Local Pocket (${rig})`;
  const privateKey =
    existingKey || crypto.generateKeyPairSync('ec', { namedCurve: 'prime256v1' }).privateKey;
  const publicKey = crypto.createPublicKey(privateKey);
  const spkiDer = publicKey.export({ type: 'spki', format: 'der' });
  const ski = computeEcSki(publicKey);
  const name = x509Name(resolvedCn, resolvedOrg);

  const now = Date.now();
  const notBefore = new Date(now - 3600_000);
  const notAfter = new Date(now + 3650 * 86400_000); // 10-year local Root CA
  const serial = crypto.randomBytes(16);
  serial[0] &= 0x7f;
  if (serial[0] === 0) serial[0] = 1;

  const exts = seq(
    x509Ext(OID_BASIC_CONSTRAINTS, true, seq(boolTrue())), // CA:TRUE
    x509Ext(OID_KEY_USAGE, true, bitString(Buffer.from([0x86]), 1)), // digitalSignature | keyCertSign | cRLSign
    x509Ext(OID_SUBJ_KEY_ID, false, octetString(ski)),
  );

  const tbs = seq(
    tlv(0xa0, integer(Buffer.from([2]))), // v3
    integer(serial),
    ALG_ECDSA_SHA256,
    name,
    seq(asn1Time(notBefore), asn1Time(notAfter)),
    name,
    spkiDer,
    tlv(0xa3, exts),
  );

  const sig = crypto.sign('sha256', tbs, privateKey);
  const certDer = seq(tbs, ALG_ECDSA_SHA256, bitString(sig, 0));
  const certPem = derToPem(certDer, 'CERTIFICATE');
  const keyPem = privateKey.export({ type: 'pkcs8', format: 'pem' });
  return { certDer, certPem, keyPem, publicKey, privateKey, name, ski, cn: resolvedCn, org: resolvedOrg };
}

function loadExistingRootCa(certPem, keyPem, expectedCn, expectedOrg) {
  const privateKey = crypto.createPrivateKey(keyPem);
  const x509 = new crypto.X509Certificate(certPem);
  const existingCn = parseSubjectAttr(x509.subject, 'CN') || 'Baffle Pocket Local Root CA';
  const existingOrg = parseSubjectAttr(x509.subject, 'O') || 'Baffle Local Pocket';
  // If an older pre-rig-name CA (`CN=Baffle Pocket Local Root CA`) is on disk, re-sign `ca.crt`
  // with the SAME `ca.key` so the certificate now displays the rig name on iOS!
  if (expectedCn && existingCn === 'Baffle Pocket Local Root CA' && existingCn !== expectedCn) {
    return { upgraded: true, ...buildRootCa({ cn: expectedCn, org: expectedOrg, privateKey }) };
  }
  const publicKey = x509.publicKey;
  const ski = computeEcSki(publicKey);
  const certDer = pemToDer(certPem);
  const name = x509Name(existingCn, existingOrg);
  return {
    upgraded: false,
    certDer,
    certPem,
    keyPem,
    publicKey,
    privateKey,
    name,
    ski,
    cn: existingCn,
    org: existingOrg,
  };
}

function issueLeafCert(ca, { hosts = ['127.0.0.1', 'localhost'], rigName } = {}) {
  const rig = resolveRigDisplayName(rigName);
  const { publicKey, privateKey } = crypto.generateKeyPairSync('ec', { namedCurve: 'prime256v1' });
  const spkiDer = publicKey.export({ type: 'spki', format: 'der' });
  const leafSki = computeEcSki(publicKey);

  const ips = new Set(['127.0.0.1']);
  const dns = new Set(['localhost', 'baffle.local']);
  if (/^[a-zA-Z0-9-]+$/.test(rig)) {
    dns.add(rig.toLowerCase());
    dns.add(`${rig.toLowerCase()}.local`);
  }
  for (const h of hosts) {
    if (!h || h === '0.0.0.0') continue;
    if (isIpv4(h)) ips.add(h);
    else dns.add(h);
  }

  const generalNames = [
    ...[...dns].map((d) => tlv(0x82, Buffer.from(d, 'ascii'))),
    ...[...ips].map((ip) => tlv(0x87, Buffer.from(ip.split('.').map((n) => Number(n) & 0xff)))),
  ];

  const primaryIp = [...ips].find((ip) => ip !== '127.0.0.1') || '127.0.0.1';
  const leafCn = `${rig} (${primaryIp})`.slice(0, 64);
  const now = Date.now();
  const notBefore = new Date(now - 3600_000);
  const notAfter = new Date(now + 30 * 86400_000); // 30-day ephemeral leaf (<47d Apple cap)
  const serial = crypto.randomBytes(16);
  serial[0] &= 0x7f;
  if (serial[0] === 0) serial[0] = 1;

  const exts = seq(
    x509Ext(OID_BASIC_CONSTRAINTS, true, seq()), // CA:FALSE
    x509Ext(OID_KEY_USAGE, true, bitString(Buffer.from([0x80]), 7)), // digitalSignature
    x509Ext(OID_EXT_KEY_USAGE, false, seq(oid(OID_KP_SERVER_AUTH))),
    x509Ext(OID_SUBJ_KEY_ID, false, octetString(leafSki)),
    x509Ext(OID_AUTH_KEY_ID, false, seq(tlv(0x80, ca.ski))),
    x509Ext(OID_SAN, false, seq(...generalNames)),
  );

  const tbs = seq(
    tlv(0xa0, integer(Buffer.from([2]))),
    integer(serial),
    ALG_ECDSA_SHA256,
    ca.name,
    seq(asn1Time(notBefore), asn1Time(notAfter)),
    x509Name(leafCn, ca.org || `Baffle Local Pocket (${rig})`),
    spkiDer,
    tlv(0xa3, exts),
  );

  const sig = crypto.sign('sha256', tbs, ca.privateKey);
  const certDer = seq(tbs, ALG_ECDSA_SHA256, bitString(sig, 0));
  return {
    certPem: derToPem(certDer, 'CERTIFICATE'),
    keyPem: privateKey.export({ type: 'pkcs8', format: 'pem' }),
  };
}

/**
 * Resolve TLS credentials for `pocket_server.js`.
 * Honors `BAFFLE_TLS_CERT` / `BAFFLE_TLS_KEY` if provided; otherwise initializes or reuses
 * `<BAFFLE_HOME>/pocket_ca/{ca.crt,ca.key}` and signs a fresh 30-day SAN leaf in RAM.
 *
 * @param {{hosts?: string[], caDir?: string, persistCa?: boolean, rigName?: string}} [opts]
 */
export function ensurePocketTls(opts = {}) {
  const rigName = resolveRigDisplayName(opts.rigName);
  const expectedCn = formatPocketCaCommonName(rigName);
  const expectedOrg = `Baffle Local Pocket (${rigName})`;

  const customCert = process.env.BAFFLE_TLS_CERT;
  const customKey = process.env.BAFFLE_TLS_KEY;
  if (customCert && customKey && fs.existsSync(customCert) && fs.existsSync(customKey)) {
    const certPem = fs.readFileSync(customCert, 'utf8');
    const keyPem = fs.readFileSync(customKey, 'utf8');
    return {
      certPem,
      keyPem,
      caCertPem: certPem,
      caCertDer: pemToDer(certPem),
      caCommonName: expectedCn,
      rigName,
      custom: true,
    };
  }

  const caDir = opts.caDir || path.join(resolveBaffleHome(), 'pocket_ca');
  const caCertFile = path.join(caDir, 'ca.crt');
  const caKeyFile = path.join(caDir, 'ca.key');

  let ca = null;
  if (opts.persistCa !== false && fs.existsSync(caCertFile) && fs.existsSync(caKeyFile)) {
    try {
      ca = loadExistingRootCa(
        fs.readFileSync(caCertFile, 'utf8'),
        fs.readFileSync(caKeyFile, 'utf8'),
        expectedCn,
        expectedOrg,
      );
      if (ca.upgraded) {
        try {
          fs.writeFileSync(caCertFile, ca.certPem, { mode: 0o644 });
        } catch {
          /* ignore unwritable */
        }
      }
    } catch {
      ca = null;
    }
  }

  if (!ca) {
    ca = buildRootCa({ cn: expectedCn, org: expectedOrg });
    if (opts.persistCa !== false) {
      try {
        fs.mkdirSync(caDir, { recursive: true });
        fs.writeFileSync(caCertFile, ca.certPem, { mode: 0o644 });
        fs.writeFileSync(caKeyFile, ca.keyPem, { mode: 0o600 });
      } catch {
        /* fallback to in-RAM CA if home is unwritable */
      }
    }
  }

  const leaf = issueLeafCert(ca, { hosts: opts.hosts, rigName });
  return {
    certPem: leaf.certPem,
    keyPem: leaf.keyPem,
    caCertPem: ca.certPem,
    caCertDer: ca.certDer,
    caCertFile,
    caCommonName: ca.cn,
    rigName,
    custom: false,
  };
}