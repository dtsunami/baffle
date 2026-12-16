# Raspberry Pi 5 Appliance Quickstart (`baffle appliance`)

This guide covers deploying `baffle` on a **Raspberry Pi 5** as a 24/7 home SIP call shield, 1-tap errand workbench (`app.html`), and encrypted vault host while preserving Baffle's **ephemeral-in-RAM** key custody model.

---

## 1. Ephemeral Custody Model on a 24/7 Pi 5

Running `baffle appliance` 24/7 does **not** store plaintext secrets at rest or expose a default login:

- **Zero baked-in credentials:** Fresh installs and cloned `.img.xz` builds boot **unclaimed** (`appliance_auth.json` absent; all `/api/*` routes except `/api/appliance/{status,public-ip,claim}` return `HTTP 401`).
- **RAM-only secret lifetime:** Provider keys, SIP credentials, DDNS tokens, and TOTP URIs live encrypted on disk inside `/var/lib/baffle/vault.enc` (`Argon2id + XChaCha20-Poly1305`), while transcripts and SMS bodies are sentinel-scrubbed before persistence. Decrypted keys exist only in Node process RAM after unlock and are zeroed on service stop, power loss, or a `<50ms` canary tripwire (`vault.wipe()`).
- **Power-cut recovery:** After an unattended reboot, `vault.enc` remains locked in RAM until you sign in; pre-answer caller blocklists stay active, and `baffle appliance` dispatches a quiet `ntfy` push link (`appliance-rebooted`) so you can tap once on your phone to re-unlock the vault.
- **Ephemeral inference options:** Pair the Pi 5 with Zero-Data-Retention keys (`sk-or-...` enforces OpenRouter `provider.data_collection: "deny"`), local `ollama`, or a self-destructing E2EE Modal GPU worker (`baffle serve --modal`).

---

## 2. Recommended Pi 5 Hardware & OS

| Component | Recommended Specification | Notes (`src/appliance/hardware.js`) |
|---|---|---|
| **Board** | **Raspberry Pi 5 (8 GB or 16 GB)** *(4 GB also supported)* | `8 GB+` enables full `pi5` profile (`MemoryMax=2560M`, `1024 MB` V8 heap, headless Chromium, and `whisper.cpp` tiny screening). `4 GB` uses `1536M` / `512 MB` heap with Chromium enabled. |
| **Storage** | **PCIe M.2 NVMe HAT SSD** *(or USB 3.0 UASP SSD)* | Booting off `nvme0n1` avoids microSD (`mmcblk`) wear from 24/7 hash-chained audit logs and Chromium profile writes. |
| **OS** | **Raspberry Pi OS Lite (64-bit / `arm64`)** | Debian 12 (Bookworm) or Debian 13 (Trixie). No desktop environment required. |
| **Network** | **Ethernet or 5 GHz Wi-Fi** (no router port forwards) | Outbound SIP `REGISTER` traverses NAT automatically; use WireGuard/Tailscale for off-LAN access. |

Flash Raspberry Pi OS Lite (64-bit) onto the NVMe/USB SSD with Raspberry Pi Imager (enable SSH and set your OS user/SSH public key), boot the Pi 5, and SSH in.

---

## 3. One-Command Installation

Copy or clone the `baffle` repository onto the Pi 5 and run `scripts/install-pi-appliance.sh` as root:

```bash
git clone <your-baffle-repo-url> ~/baffle
cd ~/baffle
sudo bash ./scripts/install-pi-appliance.sh
```

### Optional Installer Flags

```bash
sudo bash ./scripts/install-pi-appliance.sh \
  --port 8080 \
  --hostname baffle \
  --bind 0.0.0.0 \
  --with-chromium \
  --with-whisper \
  --with-piper         # all three default to 'auto' on Pi 5 (Chromium >= 4 GB, whisper.cpp >= 8 GB, Piper on arm64)
```

### What the Installer Provisions

1. **Hardware & storage detection:** Inspects `/proc/device-tree/model`, `/proc/meminfo`, and `findmnt /` (`nvme0n1` vs `sda` vs `mmcblk`), selecting `PI_TIER="pi5"`.
2. **Packages, `playwright-core` & Local Speech Stack:** Installs `ffmpeg`, `espeak-ng`, `sox`, `jq`, `avahi-daemon`, `libnss-mdns`, `logrotate`, `rsync`, Node.js 22 LTS (`arm64`), `/usr/bin/chromium` (driven out of the box by bundled `playwright-core`), plus local `whisper.cpp` (`whisper-cli` + `ggml-tiny.en.bin` on 8 GB+ Pi 5) and ARM64 neural `piper` TTS (`en_US-lessac-low.onnx`, with `espeak-ng` fallback). SIP signaling and 2-leg UDP RTP audio run in pure JS (`<1%` CPU).
3. **Filesystem & user isolation:**
   - System user `baffle` (`/usr/sbin/nologin`, `audio` group)
   - `/opt/baffle` (`0755`, `root:root`) — production code (`npm install --omit=dev --ignore-scripts`)
   - `/etc/baffle/appliance.env` (`0640`, `root:baffle`) — bind host/port, `BAFFLE_HOME=/var/lib/baffle`, `BAFFLE_CHROMIUM_PATH=/usr/bin/chromium`, `NODE_OPTIONS=--max-old-space-size=1024`
   - `/var/lib/baffle` (`0700`, `baffle:baffle`) — persistent `vault.enc`, `appliance_auth.json`, SIP threads/books, and maneuver runs
   - `/var/log/baffle` (`0750`, `baffle:baffle`) — rotated weekly (8 weeks compressed) via `/etc/logrotate.d/baffle-appliance`
   - `/etc/avahi/services/baffle.service` — advertises `http://<hostname>.local:8080/` over mDNS
4. **Hardened `systemd` units:**
   - `baffle-firstboot.service` (`oneshot` unique SSH/machine-id provisioner before first start)
   - `baffle-appliance.service` (`NoNewPrivileges=yes`, `ProtectSystem=strict`, `ProtectHome=yes`, `PrivateTmp=yes`, `ProtectKernelTunables=yes`, `ProtectKernelModules=yes`, `ProtectControlGroups=yes`, `RestrictAddressFamilies=AF_INET AF_INET6 AF_UNIX`, `ReadWritePaths=/var/lib/baffle /var/log/baffle`, `MemoryMax=2560M`)

---

## 4. First-Boot 1-Click Browser Claim (`app.html`)

Open a browser on any phone or laptop on the same Wi-Fi/LAN:

- `http://baffle.local:8080/` *(or `http://<PI_LAN_IP>:8080/`)*

Complete the single-screen **Welcome to Your Baffle Home Shield** setup card (`POST /api/appliance/claim`):

1. **Box Passphrase (`>= 8` characters):**
   - Sets one unified passphrase that both authenticates the LAN Web UI (`scrypt` verifier + 12-hour `HttpOnly; SameSite=Strict` HMAC session cookie, brute-force throttled at 5 failed attempts/min/IP -> `HTTP 429`) and unlocks `vault.enc` (`Argon2id`) in RAM.
2. **AI Provider Key (zero dropdowns — auto-detected by prefix):**
   - `sk-ant-...` $\to$ Anthropic Claude
   - `sk-or-...` $\to$ OpenRouter (with strict ZDR lock)
   - `sk-...` $\to$ OpenAI
   - `AIza...` $\to$ Google Gemini
   - `xai-...` $\to$ xAI Grok
   - `ollama` $\to$ Local Ollama (zero cloud egress)
3. **Cell Phone Number:**
   - Enables the 2-leg SIP RTP call-whisper hairpin (`Leg A inbound caller <-> Pi 5 <-> Leg B your cell`): whispers caller identity on answer, **Press 1** to bridge live audio, **Press 2** to hand the caller to `BaffleAgent`.
   - Auto-mints a private `ntfy.sh/baffle-<12hex>` push topic for call summaries and **1-tap mobile approvals** (unanswered approval prompts auto-decline after 15 minutes — *"silence is never consent"*).
4. **Optional `voip.ms` Trunk Onboarding (expandable section):**
   - **Path A — Direct Sub-Account (zero IP whitelist):** Paste an existing `123456_baffle` sub-account username + SIP password. The Pi 5 probes `voip.ms` POPs and registers against the lowest-RTT server automatically.
   - **Path B — 1-Time REST API Auto-Create:** Whitelist the live public IPv4 displayed on the card (or `0.0.0.0` temporarily during setup, then disable API access afterward) in *voip.ms $\to$ Main Menu $\to$ SOAP and REST/JSON API*. Enter your `voip.ms` email + API password to auto-create an isolated, international-locked sub-account and route your DID. *(If `ip_not_enabled` occurs, Baffle leaves the box unclaimed so you can whitelist and retry cleanly.)*

Click **🚀 Activate My Baffle (1 Click)**.

---

## 5. Post-Install Hardening & Day-2 Operations

### Enroll Zero-Oracle 2FA (`Baffle Pocket` iOS PWA)
1. Install the offline **Baffle Pocket** PWA onto your iPhone (`node /opt/baffle/bin/baffle.js --pocket` over SSH, or scan from the Web UI) and enroll TOTP 2FA in `app.html` (`POST /api/appliance/2fa`) or via `/2fa setup`.
2. `verifyLoginWith2fa` (`src/appliance/auth.js`) always executes `scrypt`, enforces 2FA presence before branching on passphrase match, blocks same-window TOTP replay (`lastAcceptedStep`), and returns uniform errors so autonomous scanners cannot brute-force one factor at a time.
3. Optional: enable SIM-swap-proof 2FA SMS capture on your `voip.ms` DID (`/2fa sms enable <10-digit-did>`).

### Remote Phone Access (WireGuard + Built-in DDNS)
- Keep `:8080` off the public internet (never add a router port forward for the Web UI).
- Install WireGuard or Tailscale on the Pi 5 so your phone can approve Tier-1/Tier-2 ops away from home (`detectLanIpv4()` automatically prefers `wg*` / `tailscale*` interfaces).
- If running native WireGuard on a dynamic residential IP, configure **DuckDNS** or **Cloudflare DNS** inside `app.html` (`/api/appliance/ddns`); the API token is sealed inside `@vault:ddns/token` and synced every 5 minutes on IP change.

### Encrypted Off-Box Backup & Restore
- **Export:** Open the Command Palette in `app.html` (`Ctrl+K` $\to$ *Backup*) or `POST /api/appliance/backup/export` with a backup passphrase (`>= 8` chars). Produces an AEAD-encrypted `baffle-appliance-backup-v1` JSON bundle containing `vault.enc`, `.env`, `ddns.json`, `ivr_cache.json`, `sip/{config,books,threads}`, `email/deadlines.json`, and `maneuver_runs`.
- **Restore:** Import via `app.html` or `POST /api/appliance/backup/import` on a replacement Pi 5 SSD.

### Optional: Add Spare Pis as Anti-ARTEX / Decepticon Decoy Nodes
Any spare Pi (Zero 2W / 3B+ / 4 / 5) on the LAN can act as a `<45 MB` honey-credential mimic node streaming HMAC alerts back to your Pi 5 appliance:

```bash
sudo bash ./scripts/install-pi-decoy-node.sh \
  --id pi-eth-01 \
  --persona crypto-validator-pi \
  --hub http://<PI5_LAN_IP>:8080 \
  --secret <HMAC_FROM_CANARY_CLUSTER>
```
*(Available personas: `crypto-validator-pi`, `ai-inference-gateway`, `nas-backup-vault`, `devops-bastion-mcp`, `iot-ipcam-rtsp`.)*

---

## 6. Sealing a Distributable Golden Pi 5 Image (`.img.xz`)

To clone a configured Pi 5 staging SSD into a clean image for Raspberry Pi Imager without leaking secrets, SSH host keys, or `/etc/machine-id`:

```bash
sudo bash /opt/baffle/scripts/build-pi-image.sh --confirm-seal-golden-image
sudo poweroff
```

Move the SSD to another machine, dump the block device, and compress (`xz -T0 -9 baffle-pi5.img`). On first boot of any flashed clone, `baffle-firstboot.service` (`/usr/local/bin/baffle-firstboot.sh`) regenerates unique SSH host keys and `/etc/machine-id`, ensures no stale `vault.enc` or `appliance_auth.json` exists, and presents the clean 1-click browser claim card.

---

## 7. Verification & Troubleshooting Commands

```bash
# Service health & live logs
sudo systemctl status baffle-appliance
sudo journalctl -u baffle-appliance -f

# Edit bind host, port, or V8 heap size
sudo nano /etc/baffle/appliance.env
sudo systemctl restart baffle-appliance

# Atomic rollback-safe appliance upgrade (preserves /var/lib/baffle vault & auto-reverts on healthcheck fail)
sudo bash /opt/baffle/scripts/update-pi-appliance.sh --src ~/baffle

# Run read-only environment, audio, web-browser, voice-speech, sandbox & audit-chain diagnostics
sudo -u baffle BAFFLE_HOME=/var/lib/baffle node /opt/baffle/bin/baffle.js doctor
```