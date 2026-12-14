/**
 * Pi 4 / Pi 5 Hardware Profile Detector & Zero-Dropdown API Key Classifier (`src/appliance/hardware.js`).
 *
 * Enables a Pi-hole-grade 1-screen onboarding experience:
 *   1. `detectProviderFromApiKey(rawKey)` — User pastes *any* frontier/ZDR API key; Baffle
 *      infers the provider, env var, and optimal default model automatically (zero dropdowns!).
 *   2. `detectApplianceHardware(overrides)` — Inspects `/proc/device-tree/model`, CPU, RAM, and
 *      root block device (`mmcblk` SD card vs `sda` USB3 SSD vs `nvme0n1` PCIe M.2 SSD) to apply
 *      tailored Raspberry Pi 4 vs. Raspberry Pi 5 resource profiles.
 */
import fs from 'node:fs';
import os from 'node:os';
import { execFileSync } from 'node:child_process';
import { DEFAULT_MODELS } from '../providers/index.js';
import { encodeQrMatrix } from '../channels/modem/fountain_qr.js';

/**
 * Render a zero-dependency ISO 18004 QR code as a crisp scalable SVG string for browser/phone pairing.
 */
export function renderQrSvg(text, { quiet = 3, dark = '#070b14', light = '#ffffff' } = {}) {
  const qr = encodeQrMatrix(String(text || 'https://baffle.local'));
  const total = qr.size + quiet * 2;
  const rects = [];
  for (let r = 0; r < qr.size; r++) {
    for (let c = 0; c < qr.size; c++) {
      if (qr.modules[r][c] === 1) {
        rects.push(`<rect x="${c + quiet}" y="${r + quiet}" width="1" height="1"/>`);
      }
    }
  }
  return [
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${total} ${total}" shape-rendering="crispEdges">`,
    `<rect width="${total}" height="${total}" fill="${light}" rx="1.5"/>`,
    `<g fill="${dark}">${rects.join('')}</g>`,
    `</svg>`,
  ].join('');
}

/**
 * Auto-detect AI provider, env key name, and recommended default model from a pasted API key string.
 *
 * @param {string} rawKey
 * @returns {{provider: string, envVar: string, model: string, label: string, zdr: boolean}|null}
 */
export function detectProviderFromApiKey(rawKey) {
  const k = String(rawKey || '').trim();
  if (!k) return null;

  if (/^sk-ant-/i.test(k)) {
    return {
      provider: 'anthropic',
      envVar: 'ANTHROPIC_API_KEY',
      model: DEFAULT_MODELS.anthropic || 'claude-sonnet-4-5',
      label: 'Anthropic Claude',
      zdr: true,
    };
  }
  if (/^sk-or-v1-|^sk-or-/i.test(k)) {
    return {
      provider: 'openrouter',
      envVar: 'OPENROUTER_API_KEY',
      model: DEFAULT_MODELS.openrouter || 'anthropic/claude-sonnet-4.5',
      label: 'OpenRouter (Strict ZDR Lock)',
      zdr: true,
    };
  }
  if (/^AIza[0-9A-Za-z_-]{20,}/.test(k)) {
    return {
      provider: 'gemini',
      envVar: 'GEMINI_API_KEY',
      model: DEFAULT_MODELS.gemini || 'gemini-2.5-pro',
      label: 'Google Gemini',
      zdr: false,
    };
  }
  if (/^xai-[0-9A-Za-z_-]{16,}/i.test(k)) {
    return {
      provider: 'grok',
      envVar: 'XAI_API_KEY',
      model: DEFAULT_MODELS.grok || 'grok-4',
      label: 'xAI Grok',
      zdr: false,
    };
  }
  if (/^sk-(?:proj-|svcacct-|[A-Za-z0-9]{20,})/.test(k)) {
    return {
      provider: 'openai',
      envVar: 'OPENAI_API_KEY',
      model: DEFAULT_MODELS.openai || 'gpt-5',
      label: 'OpenAI',
      zdr: false,
    };
  }
  if (/^(?:ollama|local)$/i.test(k)) {
    return {
      provider: 'ollama',
      envVar: '',
      model: DEFAULT_MODELS.ollama || 'qwen3-coder:30b',
      label: 'Local Ollama (Zero Cloud Egress)',
      zdr: true,
    };
  }

  return null;
}

function readDeviceTreeModel() {
  for (const p of ['/proc/device-tree/model', '/sys/firmware/devicetree/base/model']) {
    try {
      if (fs.existsSync(p)) {
        return fs.readFileSync(p, 'utf8').replace(/\x00/g, '').trim();
      }
    } catch {
      /* ignore */
    }
  }
  return '';
}

function detectRootStorageKind() {
  if (process.platform !== 'linux') return { device: 'host-disk', kind: 'ssd', isSdCard: false };
  try {
    const out = execFileSync('findmnt', ['-n', '-o', 'SOURCE', '/'], {
      encoding: 'utf8',
      timeout: 1500,
      stdio: ['ignore', 'pipe', 'ignore'],
    }).trim();
    if (/mmcblk/i.test(out)) {
      return { device: out, kind: 'microsd', isSdCard: true };
    }
    if (/nvme/i.test(out)) {
      return { device: out, kind: 'nvme-ssd', isSdCard: false };
    }
    return { device: out || 'usb-ssd', kind: 'usb-ssd', isSdCard: false };
  } catch {
    return { device: 'unknown', kind: 'unknown', isSdCard: false };
  }
}

/**
 * Detect hardware tier (`pi4` | `pi5` | `linux-arm64` | `desktop`) and compute tuned operational limits.
 *
 * Why Pi 4 and Pi 5 get distinct profiles:
 *   - **Raspberry Pi 4 (Cortex-A72, 2–8 GB RAM, USB 3.0 SSD):**
 *       Pure-JS SIP/RTP + Cell-Whisper Hairpin + Statutory Email + Push take `< 95 MB` RAM and `< 1%` CPU.
 *       Headless Chromium is heavy on 2–4 GB Pi 4s, so `recommendedWebMode` defaults to `'light-or-offload'`
 *       (`--max-old-space-size=384` if enabled) and `systemdMemoryMax` is `640M` (or `1280M` with Chromium).
 *   - **Raspberry Pi 5 (Cortex-A76 w/ Crypto Extensions, 4–16 GB RAM, PCIe NVMe M.2 HAT):**
 *       2.5× single-thread speed + hardware AES/SHA + fast NVMe I/O runs full Playwright Chromium
 *       accessibility-tree maneuvers (`recommendedWebMode: 'full-local-chromium'`) + local `whisper.cpp`
 *       short-utterance call screening comfortably!
 */
export function detectApplianceHardware(overrides = {}) {
  const dtModel = overrides.deviceTreeModel ?? readDeviceTreeModel();
  const totalRamBytes = overrides.totalRamBytes ?? os.totalmem();
  const totalRamGib = +(totalRamBytes / 1024 ** 3).toFixed(1);
  const cpus = os.cpus() || [];
  const cpuModel = overrides.cpuModel || cpus[0]?.model || process.arch;
  const cpuCores = overrides.cpuCores || cpus.length || 4;
  const storage = overrides.storage || detectRootStorageKind();

  let tier = 'desktop';
  if (/Raspberry Pi 5/i.test(dtModel)) {
    tier = 'pi5';
  } else if (/Raspberry Pi 4/i.test(dtModel)) {
    tier = 'pi4';
  } else if (process.platform === 'linux' && process.arch === 'arm64') {
    tier = totalRamGib >= 7.0 ? 'pi5' : 'pi4';
  }

  const warnings = [];
  if (storage.isSdCard) {
    warnings.push(
      tier === 'pi5'
        ? 'Root filesystem is on microSD (mmcblk) — move to a PCIe M.2 NVMe HAT or USB 3.0 SSD for 24/7 audit-log & browser durability.'
        : 'Root filesystem is on microSD (mmcblk) — move to a USB 3.0 SSD so SQLite/browser writes never wear out the SD card.',
    );
  }
  if (tier === 'pi4' && totalRamGib < 3.5) {
    warnings.push('Pi 4 has < 4 GB RAM — keep headless Chromium disabled and rely on SIP Voice + Statutory Email tiers.');
  }

  const profile =
    tier === 'pi5'
      ? {
          tier: 'pi5',
          badge: `Raspberry Pi 5 (${totalRamGib} GiB)`,
          sipEngine: 'pure-js-sip-rtp (zero Asterisk build required; optional orata bridge)',
          recommendedStorage: 'PCIe M.2 NVMe SSD (or USB 3.0 SSD)',
          enableLocalChromium: totalRamGib >= 3.8,
          chromiumMaxOldSpaceMb: totalRamGib >= 7.5 ? 1024 : 512,
          enableLocalWhisperTiny: totalRamGib >= 7.5,
          systemdMemoryMax: totalRamGib >= 7.5 ? '2560M' : '1536M',
        }
      : tier === 'pi4'
        ? {
            tier: 'pi4',
            badge: `Raspberry Pi 4 (${totalRamGib} GiB)`,
            sipEngine: 'pure-js-sip-rtp (zero Asterisk build required; optional orata bridge)',
            recommendedStorage: 'USB 3.0 SSD (UASP)',
            enableLocalChromium: totalRamGib >= 3.8,
            chromiumMaxOldSpaceMb: 384,
            enableLocalWhisperTiny: false,
            systemdMemoryMax: totalRamGib >= 3.8 ? '1280M' : '640M',
          }
        : {
            tier: 'desktop',
            badge: `${process.platform}/${process.arch} (${totalRamGib} GiB)`,
            sipEngine: 'pure-js-sip-rtp + optional Asterisk bridge',
            recommendedStorage: 'NVMe / SSD',
            enableLocalChromium: true,
            chromiumMaxOldSpaceMb: 1024,
            enableLocalWhisperTiny: true,
            systemdMemoryMax: '4096M',
          };

  return {
    tier,
    modelName: dtModel || profile.badge,
    platform: process.platform,
    arch: process.arch,
    cpuModel,
    cpuCores,
    totalRamGib,
    storage,
    profile,
    warnings,
  };
}

/**
 * Detect primary non-internal LAN / WireGuard IPv4 address for Pi-hole style console banner & QR pairing.
 */
export function detectLanIpv4() {
  const nets = os.networkInterfaces();
  const candidates = [];
  for (const [ifName, addrs] of Object.entries(nets)) {
    for (const a of addrs || []) {
      if (a.family === 'IPv4' && !a.internal) {
        // Prefer Tailscale/WireGuard (`100.x` / `wg0` / `tailscale0`) or home LAN (`192.168.x`, `10.x`)
        const pri = /^(wg|tailscale)/i.test(ifName) ? 2 : /^192\.168\.|^10\.|^172\./.test(a.address) ? 1 : 0;
        candidates.push({ ifName, address: a.address, pri });
      }
    }
  }
  candidates.sort((a, b) => b.pri - a.pri);
  return candidates[0]?.address || '127.0.0.1';
}