# `baffle` — Design Specification & Implementation Handoff

> **baffle** *(n.)*: an acoustic or fluid-dynamic plate engineered to absorb shockwaves, damp noise, and redirect flow.  
> **baffle** *(v.)*: to thwart, confuse, and defeat an adversary's attempt to infer intent.

**Role in the Sovereignty Stack:** `baffle` (`bf_ops`) is a **cross-platform (Windows x64/ARM64, macOS Apple Silicon/x64, Linux / Raspberry Pi OS ARM64)**, **explicitly ephemeral** security-focused agentic harness and unified voice/modem communications runtime. It fuses **`davai`** (atomic in-band harness + multi-provider TUI), **`orata`** (PSTN/SIP voice shield + Bluetooth acoustic bridge), **`countervail`** (friction-absorbing maneuvers, Argon2id vault, standing mandates, hash-chained receipts), and **`ARTEX`** (`llmpool` sharding + egress containment).

---

## 1. Core Architectural Invariants

### 1.1 Explicit Ephemeral Lifecycle (Zero Background Daemons, Zero Standing Cloud Endpoints)
`baffle` is **never** a silent background daemon unless the operator is actively running a foreground session:
1. **Local Process Lifecycle:** The operator explicitly launches `baffle` in a terminal (`baffle` or `baffle --call ...`) and kills it (`exit` / `Ctrl+C`). On exit:
   * Unencrypted runtime memory, unlocked vault keys, temporary browser profiles, and decoded scratch buffers are **wiped and unlinked**.
   * No background OS service (`systemd`, LaunchAgent, Windows Service) stays resident when `baffle` is closed.
2. **Ephemeral Cloud GPU Lifecycle (`modal run --detach=false` / Tear-Down-on-Exit):**
   * For `Modal + HuggingFace` open-weight queries, `baffle` **does not leave a deployed `modal deploy` endpoint sitting in the cloud**.
   * Instead, when the operator opens a `CONFIDENTIAL` session (`/modal up` or `baffle --modal deepseek`), `baffle` spawns an **ephemeral, single-session Modal Sandbox / ephemeral app** with an in-RAM X25519 keypair, streams encrypted turns to it, and **explicitly terminates & deletes the container/app on session exit (`SIGINT` / `SIGTERM` / `exit` + dead-man TTL watchdog)**. When `baffle` isn't running, nothing exists on Modal's servers except your cold weights volume (or nothing at all if pulling straight from HF cache).
3. **Sentinel-Redacted Persistent Logs & Deterministic Replay (`--resume`):**
   * Session transcripts (`transcript.jsonl`), `tok/s` & cost statistics (`meta.json`), and SHA-256 maneuver receipts **are saved to `~/.baffle/sessions/<id>/`**, *but* **only in sentinel/tokenized form** (`@vault:acme/pass`, `@sym:ENTITY_01`, `@sym:ACCT_09`, `@sym:fn_17`).
   * Plaintext secrets and PII **never** hit disk in `transcript.jsonl` or `journal.jsonl`.
   * A separate per-session **Decoder Keyring (`keymap.enc`)** is encrypted with your Argon2id/XChaCha20 vault key (`secretbox`). When you run `baffle --resume <id>` and unlock the decoder key, the agent/TUI can **deterministically replay, inspect, or continue** the session with full local hydration—while a stolen disk or leaked log file contains only meaningless sentinels!

### 1.2 True Cross-Platform Parity (Windows, macOS, Linux / Raspberry Pi)
Every core subsystem runs identically across **Windows (`win32`)**, **macOS (`darwin`)**, and **Linux/Pi (`linux-arm64` / `linux-x64`)** with **zero native C/C++ compile step (`node-gyp` is banned)**:

| Subsystem | Cross-Platform Strategy (Windows + macOS + Linux/Pi) | Optional Pi Appliance Extension |
|---|---|---|
| **Runtime & TUI** | Pure Node 22+ ESM + Ink (`davai` core) — runs identically in Windows Terminal, macOS Terminal/iTerm2, and Pi SSH. | Same binary. |
| **Crypto & Vault** | `libsodium-wrappers-sumo` (WASM) — Argon2id + XChaCha20-Poly1305 + X25519 everywhere, zero native build. | Same WASM module. |
| **Modem & Acoustic DSP** | **Pure-JS / WASM DSP (`src/channels/modem/`)**: Bell 202 AFSK, BPSK, QPSK (`8 kHz` & `48 kHz`), Reed-Solomon `(255,223)` FEC, `ggwave` WASM acoustic FSK, and WASM `Codec2` — 100% identical in `vitest` on Windows, Mac, and Pi. | Same DSP core. |
| **Local Speaker / Mic Audio ( incl. Bluetooth )** | OS-native audio out/in via cross-platform **PortAudio / SDL / FFmpeg (`ffplay`/`ffmpeg -f dshow\|avfoundation\|alsa\|pulse`)**: routes straight to any paired Bluetooth speaker (`DCR010`, AirPods, etc.) via Windows WASAPI, macOS CoreAudio, or Linux PipeWire/ALSA. | Can also talk to `orata-audio-worker` unix socket if co-hosted with `orata`. |
| **Voice SIP / PSTN Line** | **Built-in Pure-JS/WASM SIP + RTP (`G.711 u-law` 8kHz) Ephemeral User-Agent (`src/channels/voice/sip_ua.js`)**! On Windows, Mac, or Pi, `baffle` registers directly outbound to `voip.ms` over UDP/TLS only while `baffle` is running (inbound calls ring `baffle` while open; outbound calls dial directly—**Asterisk is NOT required on Windows/Mac!**). | On a dedicated Pi where `orata` Asterisk 22 is already running, `baffle` can attach as an internal PJSIP extension or `AudioSocket` `:9092` peer. |
| **Browser Automation** | Playwright bundled Chromium (`win32`, `darwin-arm64`, `linux-arm64`). | System `/usr/bin/chromium` fallback on Pi OS. |

---

## 2. System Topology

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│              BAFFLE EPHEMERAL PROCESS (`baffle` — Win / macOS / Linux / Pi)            │
│   Launched explicitly by operator ──► Wipes keys, kills cloud GPU & unregisters on exit│
│                                                                                        │
│  ┌─────────────────────────┐  ┌────────────────────────┐  ┌─────────────────────────┐  │
│  │ 1. Sentinel Sanitizer   │  │ 2. Atomic Plan / Apply │  │ 3. Vault & Decoder Key  │  │
│  │ • Replaces secrets/PII/ │  │ • `bf_ops` parser      │  │ • Argon2id + XChaCha20  │  │
│  │   symbols w/ `@vault:*` │  │ • Sequential halt at   │  │ • `vault.enc` (secrets) │  │
│  │   & `@sym:*` sentinels  │  │   1st irreversible op  │  │ • `keymap.enc` per-run  │  │
│  │ • Writes ONLY sentinels │  │ • Mandate & `$` gate   │  │   decoder table so      │  │
│  │   to `transcript.jsonl` │  │ • SHA-256 receipts     │  │   `--resume` hydrates!  │  │
│  └────────────┬────────────┘  └───────────┬────────────┘  └────────────┬────────────┘  │
└───────────────┼───────────────────────────┼────────────────────────────┼───────────────┘
                │                           │                            │
     ┌──────────▼──────────┐     ┌──────────▼───────────┐     ┌──────────▼───────────┐
     │  Obfuscated Router  │     │ Cross-Platform Voice │     │ Audio-Modem & BT I/O │
     ├─────────────────────┤     ├──────────────────────┤     ├──────────────────────┤
     │ • Local (`llama.cpp`│     │ • Mode A (Win/Mac/Pi)│     │ • Pure-JS/WASM AFSK, │
     │   / Ollama / TT)    │     │   Ephemeral SIP+RTP  │     │   BPSK, QPSK, ggwave │
     │ • Ephemeral Modal   │     │   direct to `voip.ms`│     │   + Codec2 + RS-FEC  │
     │   Sandbox (spawn on │     │ • Mode B (Pi Bridge) │     │ • Plays/listens on   │
     │   demand, **deleted │     │   Asterisk `orata`   │     │   WASAPI (Win), Core │
     │   on session exit**)│     │   `AudioSocket` TCP  │     │   Audio (Mac), Pipe- │
     │ • Sharded ZDR APIs  │     │ • IVR + Hold + Live  │     │   Wire (Pi) -> any   │
     │   + Chaff decoys    │     │   Operator Bridge    │     │   paired BT device!  │
     └─────────────────────┘     └──────────────────────┘     └──────────────────────┘
```

---

## 3. Sentinel-Safe Persistence & Replayable Transcripts

You want full observability (`tok/s`, TTFT, turn transcripts, cost accounting, `--resume` replay) **without** ever writing secrets, account numbers, or raw PII to disk or sending them to cloud providers.

### How Sentinel Dual-Mapping Works (`~/.baffle/sessions/<timestamp>-<id>/`)

```text
~/.baffle/sessions/2026-11-27T18-00-00Z-8f3a1c/
  meta.json           # plaintext safe: model, turns, tok/s, $ cost, latency histograms
  transcript.jsonl    # SENTINEL-ONLY: safe to inspect, diff, or share without leaking secrets!
  journal.jsonl       # undo metadata (pre-change file snapshots encrypted if flagged sensitive)
  receipts/           # tamper-evident SHA-256 maneuver evidence bundles
  keymap.enc          # XChaCha20-Poly1305 encrypted bijective map: {"@sym:ACCT_01": "9948-2210", ...}
```

1. **Outbound (Operator / Tool $\rightarrow$ Transcript & Cloud LLM):**
   * Before a user prompt, file read, DOM snapshot, email, or call transcript enters the context ledger *or* touches `transcript.jsonl`, `sanitizer.js` scans and replaces:
     * Vault secrets $\rightarrow$ `@vault:gym/password` (value lives only in `vault.enc`, never even in `keymap.enc`).
     * Dynamic PII / entities / custom terms $\rightarrow$ `@sym:PERSON_01`, `@sym:ACCT_01`, `@sym:PHONE_01`, `@sym:fn_14`.
   * Both the **cloud LLM** and **`transcript.jsonl` on disk** see *only* the sentinel string (`"Cancel membership for @sym:PERSON_01 on account @sym:ACCT_01"`).
2. **Inbound (Cloud LLM $\rightarrow$ Local Execution & TUI):**
   * In the live TUI (while unlocked), `baffle` renders hydrated values in dim cyan (`@sym:ACCT_01 -> 9948-2210`) so you can verify what is happening, and `executor.js` hydrates `@vault:*` and `@sym:*` in RAM right as `browse.fill` / `voice.say` / `replace` executes.
3. **Replay (`baffle --resume 8f3a1c`):**
   * With password (unlocks `keymap.enc` + `vault.enc`): Full local hydration restored—agent continues seamlessly and all local ops resolve real values.
   * Without password (`baffle --stats` or inspecting `transcript.jsonl` raw): You still get 100% of token metrics, TTFT charts, cost logs, and structural transcripts, with zero secret exposure.

---

## 4. Seamless Cross-Platform Voice & Encrypted Acoustic/Modem Subsystem

### 4.1 Why Direct Ephemeral SIP + Optional Asterisk Bridge Is the Right Split
Asterisk 22 is Linux-only (`orata` on your Pi), so making Asterisk mandatory would break Windows and macOS. Instead, `baffle` defines a clean `VoiceTransport` interface with two plug-and-play drivers:

1. **`SipDirectTransport` (Default on Windows, macOS, and standalone Linux — Zero Dependencies):**
   * Pure Node.js SIP client (`INVITE` / `REGISTER` / `BYE` / RFC 2833 `DTMF` over UDP/TLS) + `8 kHz` G.711 $\mu$-law RTP stream straight to your `voip.ms` sub-account!
   * **Ephemeral Inbound + Outbound:** When you launch `baffle --listen` on your Windows rig or MacBook, it registers to `voip.ms` (`Expires: 120`), receives incoming voice or encrypted modem calls, places automated outbound calls for you, and sends `REGISTER Expires: 0` (unregister) the instant you quit `baffle`.
   * **Local Operator Audio Takeover:** Streams live call audio directly to/from your Mac/Windows headset (`WASAPI` / `CoreAudio`) when you hit `/takeover` (`voice.bridge_operator`) after the agent finishes waiting on hold!
2. **`AsteriskBridgeTransport` (When paired with your `orata` Raspberry Pi over LAN/WireGuard):**
   * Connects over SSH/WireGuard to `orata`'s `AudioSocket` (`127.0.0.1:9092`) and AMI/AGI so your always-on Pi handles 24/7 household robocall filtering while your desktop/laptop or Pi `baffle` session drives outbound calls and warm-transfers to your household MicroSIP/Groundwire handsets.

### 4.2 Physical-Layer DSP Constraints Across PSTN, Bluetooth & Room Air-Gap

| Path | Codec Reality | `baffle` Modem Profile | Payload Use Case |
|---|---|---|---|
| **SIP / PSTN (`G.711 u-law`, `8 kHz`)** | `300–3400 Hz` passband, `64 kbps` PCM; cellular legs add AMR/EVS vocoding. | **`pstn-qpsk`** (`2400 bps` QPSK @ `1800 Hz`) or **`pstn-afsk`** (`1200 bps` Bell 202 fallback). | `baffle`-to-`baffle` encrypted text/JSON/file bursts or encrypted `Codec2` voice drops over a phone call. |
| **Bluetooth Speaker / Headset (`A2DP` SBC/AAC or `HFP` mSBC)** | `A2DP` uses psychoacoustic masking that destroys ultrasonic (`>15 kHz`); `1–4 kHz` passes cleanly on Win/Mac/Pi. | **`bt-bpsk`** (`1200–2400 bps` BPSK/AFSK in `1200–3000 Hz`) + **Voice / `Codec2` speech**. | Delivering decrypted voice drops or modulated payloads to a paired Bluetooth speaker (`DCR010`), radio interface, or BT transceiver. |
| **Acoustic Air-Gap (Speaker $\rightarrow$ Mic across room)** | Room multipath reverb + mic AGC/noise-suppression warps phase. | **`acoustic-fsk`** (`150–300 bps` multi-tone FSK/OFDM via `ggwave` WASM + Reed-Solomon `(255,223)` FEC) + **Alexa/Voice Macros**. | Beaming encrypted OTPs, WireGuard keys, or signed approvals from Bluetooth speaker to an air-gapped phone/laptop mic—or triggering Echo/voice devices acoustically (`orata` style). |

### 4.3 Encrypted Modem Wire Frame (`BaffleModemFrame v1`)
Uses **both** Pre-Shared Key AEAD cryptography (`libsodium` WASM) *and* PSK/FSK audio modulation:

```
┌──────────────┬──────────┬──────────┬──────────────┬─────────────────┬──────────────┬───────────────┐
│ Chirp / Sync │ Magic+Ver│ KeySlot  │ Nonce        │ Ciphertext      │ Poly1305 Tag │ RS(255,223)   │
│ Preamble     │ `0xBF01` │ `uint8`  │ `24 bytes`   │ `0..1024 bytes` │ `16 bytes`   │ Parity Bytes  │
│ (400 ms)     │ (2 B)    │ (1 B)    │ (XChaCha20)  │ (Deflate/Codec2)│ (AEAD Auth)  │ (32 B / blk)  │
└──────────────┴──────────┴──────────┴──────────────┴─────────────────┴──────────────┴───────────────┘
```
* **Plaintext Envelope Inside Ciphertext:** `[uint8 payload_type (TEXT | JSON | CODEC2_VOICE | CMD | RENDEZVOUS | KEYRING_SYNC)] [uint64 timestamp_s] [uint32 seq] [bytes body]`.
* **Encrypted Voice-Drop (`CODEC2_VOICE`):** Compress 10 seconds of speech with WASM `Codec2` (`1200 bps` $\rightarrow$ just `1,500 bytes`!), encrypt with `XChaCha20-Poly1305` under `@vault:modem/psk_1`, modulate to audio or send over SIP, and let the receiving `baffle` instance decrypt, decode `Codec2` $\rightarrow$ PCM, and play the voice out of its paired Bluetooth speaker (`bt:default` / `bt:dcr010`). Zero plaintext voice ever crosses the carrier or cloud!

### 4.4 "Speakerphone-to-SRTP" Cellular Call Upgrade (`modem.rendezvous`)
Start an ordinary cellular voice call to a buddy who also runs `baffle`, put both phones on **speakerphone** next to your Windows/Mac/Pi rigs, and let `baffle` use the live voice call as a **human-verified, MITM-resistant acoustic rendezvous channel** to bootstrap a direct P2P end-to-end encrypted SIP/DTLS-SRTP (`werift` WebRTC/Opus) link:

1. **Defeating Cellular AMR-WB/EVS Vocoders & iOS "Voice Isolation" DSP:**
   * Path: `Rig A Speaker` $\rightarrow$ `Air` $\rightarrow$ `Phone A Mic (AGC + Neural Denoiser)` $\rightarrow$ `Carrier AMR-WB/EVS CELP Vocoder` $\rightarrow$ `Phone B Speakerphone` $\rightarrow$ `Air` $\rightarrow$ `Rig B Mic`.
   * Pure steady sine-wave PSK gets muted by iPhone/Pixel neural "Voice Isolation" and mangled by CELP vocoders. Instead, `baffle` uses a **Voiced-Formant FSK Burst (`80–160 bps` across `600–2400 Hz` vowel formants with a `120 Hz` harmonic pitch envelope, 1.5s burst + 200ms breath pause)** so both the phone's neural voice-isolation filter and the cellular CELP codec pass it cleanly as speech!
2. **Half-Duplex Acoustic Handshake (~8 Seconds Total):**
   * **Step 0 (Local STUN Pre-Flight):** Both `baffle` instances query public STUN (`stun.cloudflare.com:3478`) to learn their external UDP `IP:Port` and open a local `werift` DTLS-SRTP / XChaCha20-Opus UDP socket.
   * **Chirp 1 (`3.5s`, Alice $\rightarrow$ Bob):** Alice runs `/rendezvous` (`initiator`). Her rig chirps a **64-byte Rendezvous Ticket** (`0xBF52` + `Alice Ephemeral X25519 PubKey` + `Alice STUN IP:Port` + `PSK/Ed25519 Auth MAC` + `RS(96,64)` FEC).
   * **Chirp 2 (`3.5s`, Bob $\rightarrow$ Alice):** Bob's `baffle` decodes Chirp 1, verifies the MAC, waits `400 ms` so speakerphone Acoustic Echo Cancellation (AEC) releases, and chirps back `Bob Ephemeral X25519 PubKey + Bob STUN IP:Port + MAC`.
   * **UDP Hole-Punch & Cutover (`< 500 ms`):** Both clients simultaneously fire authenticated UDP hole-punch packets to each other's external `IP:Port` (succeeds P2P on ~85% of NATs; optional blind encrypted UDP relay fallback for dual symmetric CGNAT), display a 2-word ZRTP-style Short Authentication String (`"COBALT FALCON"`), and chime **"Encrypted Baffle Line Live — Hang Up Cell Call!"**
   * **Result:** Telecom carrier sees 10 seconds of weird throat-clearing sounds and a hangup; ISP/VPN sees unattributed encrypted UDP with zero SIP server, zero central directory, and `48 kHz` studio Opus audio + live `bf_ops` data multiplexed on the same encrypted stream.

### 4.5 Multi-Physics Out-of-Band Channels & iPhone Sync ("Baffle Pocket")
Yes—combining **Optical TUI Animated QR ("Fountain Codes")** + **Spread-Spectrum / Chirp Acoustic Return** solves the single biggest asymmetry of air-gapped hardware: **screens have huge outbound bandwidth (`~25–40 KB/sec`), while laptop/Pi speakers + mics handle effortless hands-free return ACKs & key unlocks (`~300–500 B/sec`)**—even over an SSH session into your headless Raspberry Pi!

#### The Out-of-Band Physical Channel Matrix

| Physical Channel | Direction | Real Throughput | How `baffle` Implements It | Killer Advantage |
|---|---|---|---|---|
| **1. Animated TUI Fountain-QR (`UR` / Luby Transform)** | **Host TUI $\rightarrow$ iPhone Camera** (even over plain SSH!) | **`15–35 KB/sec`** (`15 fps` Unicode `▀▄█` half-blocks or RGB ANSI color-multiplexed QR) | Renders animated QR frames right inside Ink TUI (`qrcode` + **Fountain / Luby-Transform rateless erasure codes**, like cold-storage hardware wallets `BC-UR`!). Miss frame #4? Doesn't matter—any $N+2$ frames in *any* order reconstructs the `50–200 KB` Zstd-compressed session + `keymap.enc` in **2–5 seconds**! | Works on a **headless Pi over SSH** with **zero speakers, zero Wi-Fi, zero Bluetooth, zero radio emissions**! |
| **2. Apple-Style Particle / Color-Constellation Sync Ring (`Web/Canvas` mode)** | **Screen $\rightarrow$ iPhone Camera** (or Phone Screen $\rightarrow$ Webcam) | **`30–60 KB/sec`** | Like Apple Watch/Apple TV pairing: high-density radially clocked RGB constellation / DataMatrix ring rendered on localhost/Pocket canvas—harder to shoulder-surf from across a room than a blocky QR code because high-frequency color phase blurs past ~1 meter. | Short-range optical proximity enforcement. |
| **3. Direct-Sequence / Chirp Spread-Spectrum Audio (`DSSS` / `CSS` LoRa-in-Audio)** | **Bidirectional** (`Speaker` $\leftrightarrow$ `Mic`) | **`64–400 bps` stealth** (`1.5–4 kbps` audible/near-US OFDM) | Instead of loud 1990s modem beeps, spreads narrow data across `1–14 kHz` using a **pseudo-random PN chip sequence seeded by your Vault PSK** (or LoRa-style Chirp Spread Spectrum)! Sounds like faint room hiss/white-noise (`< 0 dB` SNR—literally below the ambient fan noise floor of your PC!) and **cannot even be detected or despread without the shared PN seed** (**Low Probability of Intercept / LPI**). | Covert, hands-free iPhone $\rightarrow$ PC/Pi return channel (`ACK`s, `keymap.enc` unlock, TOTP) even when your PC has **no webcam**! |
| **4. Phone Torch / Screen Optical Pulse (`OOK` / Manchester Flash)** | **iPhone LED Flash / Screen $\rightarrow$ Webcam / Pi Photo-diode** | **`200 bps – 2 kbps`** | iPhone screen high-contrast 60Hz flicker (or camera torch) read by laptop webcam (`getUserMedia`) when room audio is noisy/muted. | Silent optical return channel in loud environments. |
| **5. BLE Advertisement / NFC NDEF Ephemeral Beacons** *(Optional convenience)* | **Proximity (`< 4 cm` NFC / `< 2 m` BLE)** | `100 B` ticket $\rightarrow$ Wi-Fi Direct / AWDL | Broadcasts rotating 24-byte encrypted BLE manufacturer data or reads an NFC tag on the Pi case to trigger instant two-stage local pull. | 0.2-second tap when full air-gap isn't required. |

#### The Signature Combo: "Optical Downlink + Spread-Spectrum Acoustic Uplink" (`/sync fountain`)
Watch how clean a **100% Air-Gapped, Radio-Off Session Sync** becomes when you combine Channel 1 + Channel 3:
1. **iPhone $\rightarrow$ Host Unlock (`0.8 sec`, Spread-Spectrum Acoustic Chirp):** You type `/sync` in `baffle` TUI (locally on Windows/Mac, or SSH'd into your Pi). You tap **"Unlock & Sync"** on your iPhone **Baffle Pocket** offline PWA. Your iPhone emits a sub-second **PSK-seeded spread-spectrum hiss** carrying its ephemeral X25519 public key + auth nonce.
2. **Host TUI $\rightarrow$ iPhone Bulk Transfer (`3.0 sec`, Animated TUI Fountain-QR):** `baffle` hears the hiss on the mic, encrypts the Zstd-compressed session (`transcript.jsonl` + `keymap.enc` + `meta.json`) to that ephemeral X25519 key, and immediately spins an **animated 15fps Unicode Fountain-QR** right inside your terminal!
3. **Zero-Radio Completion:** Point your iPhone camera at the terminal for 3 seconds—progress bar hits `100%` as fountain blocks accumulate in any order—and your iPhone whispers a 200ms spread-spectrum `ACK` chirp so the TUI automatically clears the QR from screen!
   * **Move to your MacBook / Windows rig:** Point the iPhone screen's animated Fountain-QR at the other machine's webcam (or beam `keymap.enc` via spread-spectrum audio if no webcam) and `--resume` instantly!

* **Zero App-Store Gatekeeping (`src/ui/pocket/` Offline iOS PWA + Optional Swift Shell):**
  * iOS Safari PWA ("Add to Home Screen") natively provides **`jsQR` + `BarcodeDetector` camera scanning**, **raw `WebAudio` mic/speaker (`echoCancellation: false, noiseSuppression: false`)**, **pure-JS `dsss_chirp.js` + `rs_fec.js` (`RS(255,223)` Reed-Solomon FEC)**, and **offline `IndexedDB` + `crypto.subtle` (`AES-256-GCM` + `PBKDF2`) encrypted storage**—100% free, offline forever, zero Apple Developer account or App Store review required.
  * **Field-Verified Single-Chirp Air-Gap Re-Seal (`/sync pickup` $\rightarrow$ `/sync dropoff`):**
    1. **Named Per-Rig Root CA (`pocket_tls.js`, `pocket_server.js`, `sw.js`):** Single-port HTTPS + HTTP mux (`:45959`) mints an Apple-compliant ECDSA P-256 Root CA (`Baffle Pocket Root CA (<rig-name>)`) + 30-day SAN leaf; `/ca.crt` serves `inline` DER over plain `http://` and bypasses `sw.js` (`FetchEvent.respondWith`) so iOS Safari launches the native Configuration Profile installer cleanly.
    2. **Pickup on Rig A (`/sync pickup`):** Packages and sentinel-scrubs all `.baffle`, `.davai`, `.davag`, and `.blenderbot` sessions into an `AES-256-GCM` fleet archive (`0xBF5A`) under a random 256-bit `K_A`, waits for `/api/mic-listening`, and chirps `K_A` (`0xBF59` + `RS(255,223)` FEC, upsampled to bandlimited 48 kHz FL+FR stereo via `ffplay` WASAPI so 4-channel USB interfaces output cleanly). iPhone captures `K_A` over room air and pulls the burn-on-first-read ciphertext.
    3. **Single-Chirp Dropoff on Rig B (`/sync dropoff`):** Rig B generates a fresh 256-bit `K_B` and beams it in its acoustic dropoff beacon (`Rig B speaker -> iPhone mic`). As soon as the iPhone hears `K_B`, `reencryptFleetArchiveWeb()` decrypts under `K_A` and re-seals under `K_B` in RAM via WebCrypto `AES-256-GCM` (`~40 ms`), then POSTs the re-sealed ciphertext (`x-baffle-reencrypted: 1`). Rig B unlocks immediately—**neither `K_A` nor `K_B` ever crosses Wi-Fi/LAN, and zero iPhone speaker chirp or PC microphone is required on Rig B!**

---

## 5. Ephemeral Modal + HuggingFace Worker (`baffle_modal/ephemeral_vllm.py`)

Designed around **explicit spawn & destroy**, not an always-deployed cloud service:

1. **Two-Stage Zero-GPU Weight Pre-Cache + Air-Gapped GPU Boot (`baffle --modal 4xb200` or `/modal spawn`):**
   * **Stage A ($0 GPU CPU Xet Pre-Downloader):** `ensure_model_cached()` runs on an 8-core CPU container (`HF_XET_HIGH_PERFORMANCE=1`, `max_workers=16`) to pull HuggingFace weights into `baffle-hf-cache` (`hf_vol.commit()`) so 4×B200 / 4×H100 GPUs **never** burn credits during cold weight downloads.
   * **Stage B (Air-Gapped Multi-GPU Boot):** `run_ephemeral_worker` mounts `baffle-hf-cache`, sets `HF_HUB_OFFLINE=1` + `TRANSFORMERS_OFFLINE=1`, extracts precompiled JIT kernels (`/cache/jit_caches.tar` $\rightarrow$ local NVMe in `< 0.5s`), launches `vllm serve` on container-private `127.0.0.1:8001`, generates an **in-RAM X25519 keypair**, and opens `modal.forward(8000)` to the E2EE shim.
2. **Real-Time Chunk-Authenticated E2EE Streaming:**
   * Outbound prompts are sealed with `libsodium` `crypto_box_seal` (`X25519` + `XSalsa20-Poly1305`).
   * Inbound SSE tokens (`thinking` + `text` + `usage`) are encrypted per-delta in container RAM using `XChaCha20-Poly1305` under a one-time 32-byte `replyKey` + monotonic sequence AAD (`baffle-stream-seq:<n>`), yielding OpenRouter-identical streaming (`132.5 tok/s`, `1.12s` TTFT measured on `4×B200` with `DeepSeek-V4.1-Flash-1017` `475 GiB`!) while Modal's ingress sees opaque ciphertext.
3. **Triple-Redundant Self-Destruct (`2.49s` Measured Teardown):**
   * `/modal kill` / `Ctrl+C` fires an E2EE `/e2ee/shutdown` RPC (`os._exit(0)`), kills the local child tree, **and** runs `modal app stop -y <appId>` so interrupting mid-boot on Windows never leaves an orphaned cloud container; plus an internal `idle_kill_sec = 300` dead-man timer inside the container.

### 5.1 Field-Verified Modal + vLLM 0.34+ / CUDA 13 Production Learnings
Hard-won lessons from bringing up `DeepSeek-V4.1-Flash-1017` (`475.25 GiB`, MXFP4 MoE + MXFP8 MLA) on `4×H100` & `4×B200`:

1. **Avoid Shadowing `import modal`:** Never name the local package folder `modal/` in a repo with `pyproject.toml` (`pip install -e .`); keep it in `baffle_modal/` and pass `PYTHONUTF8=1` + `PYTHONIOENCODING=utf-8` on Windows so Rich box-drawing logs don't trip `cp1252`.
2. **CUDA 13 Pip Wheel Alignment & Unversioned `.so` Symlinks (`debian_slim`):**
   * `torch 2.14` ships `cuda-toolkit 13.0.x` (`cudart 13.0.96`, `nvrtc 13.0.88`), whereas unpinned `humming-kernels[cu13]` pulls `nvidia-cuda-nvcc 13.5.x` + `cccl 13.3.x`, triggering `#error "CUDA compiler and CUDA toolkit headers are incompatible"` in DeepGEMM `sm_100f`. Always pin `nvidia-cuda-nvcc==13.0.88`, `nvidia-cuda-crt==13.0.88`, `nvidia-nvvm==13.0.88`, and `nvidia-cuda-cccl==13.0.85`.
   * Build `/usr/local/cuda-13.0` copying **only** direct package `bin/`, `include/`, `nvvm/` trees (**never** `rglob("include")`, which flattens `cccl/cuda/std/detail/libcxx/include/math.h` over `/usr/include/math.h` and breaks `FP_NAN`/`__fmaf_rn`), run `ldconfig` so `Worker_TP0..3` find `libnvrtc-builtins.so.13.0`, create **unversioned linker symlinks** (`libcudart.so -> libcudart.so.13`, plus `lib64/stubs/libcuda.so`) so Ninja `c++ -shared -lcudart -lcuda` succeeds, and test with a `$0` CPU `--verify-jit-only` function before booting GPUs!
3. **Eliminate 20+ Minutes of Cold JIT & Autotune:**
   * Bake `flashinfer_cubin-0.7.3` + `flashinfer_jit_cache_sm100a-0.7.3+cu130` + `flashinfer_jit_cache_sm90a-0.7.3+cu130` directly into the Modal Image (eliminates ~14 min of C++ compilation).
   * Pass `--disable-flashinfer-autotune` (saves 13.5 min of bucket micro-benchmarking) and `--max-num-seqs 16` (cuts CUDA graph capture from `102s` $\rightarrow$ `20s`).
   * Archive `/root/.cache/vllm`, `/root/.tilelang`, `/root/.humming`, and `/root/.triton` as a **single contiguous `/cache/jit_caches.tar`** (`< 0.5s` sequential read over Modal's 9P Volume, vs. 90+ seconds for per-file `shutil.copytree()`).
4. **VRAM & Offload Physics (`4×B200` vs `4×H100`):**
   * `DeepSeek-V4.1-Flash` (`475 GiB`) offloads `189 GiB` of Engram tables to pinned DDR5 (`memory=393216` MiB required!) and places `301.1 GiB` (`75.3 GiB/rank` at `TP=4`) on GPU. `4×B200` (`712 GiB` HBM3e) holds it natively with `5.78M` tokens of KV cache. On `4×H100` (`316 GiB` HBM3), `HummingIndexedExperts` reallocates any UVA-offloaded MoE `experts` tensors back onto GPU VRAM during MXFP4 repacking—so `--cpu-offload-params` must target **non-MoE** projections (`q_a_proj`, `q_b_proj`, `kv_a_proj_with_mqa`, `kv_b_proj`, `o_proj`, `embed_tokens`, `lm_head`) with `PYTORCH_CUDA_ALLOC_CONF` unset.
5. **FastAPI + `from __future__ import annotations` + Node 22 `libsodium` Gotchas:**
   * Never annotate nested FastAPI route handlers with locally-imported `req: Request` when `from __future__ import annotations` is active (FastAPI resolves string annotations against module globals and turns `req` into a required `422` query param); use built-in `body: dict` + `response_model=None`.
   * In Node 22 ESM, load `libsodium-wrappers-sumo` via `createRequire(import.meta.url)` (its npm ESM entry is broken), ensuring `sealToPublicKey` always emits `libsodium-seal` (`SealedBox`) compatible with Python `PyNaCl`.
6. **Next Spin-Up Banking Upgrades (Target: `4.5 min` $\rightarrow$ `25–40 sec`):**
   * Pin exact `vllm==0.34.0` in `image` so PyPI releases never bust the cached base layer; add Modal GPU Memory Snapshots (`enable_gpu_snapshot=True` + vLLM `--enable-sleep-mode`, generating the RAM X25519 key *post-restore*) and pre-sliced `--load-format sharded_state` exports per TP degree.

---

## 6. The `bf_ops` Protocol & Interactive Slash Commands

### `bf_ops` Fenced Protocol (No Tool-Calling API)
```bf_ops
{"ops": [
  {"op": "voice.call", "to": "+18005551234", "mandate": "pharmacy_refill", "on_human": "dialog_or_bridge"},
  {"op": "modem.send", "dest": "bt:default", "profile": "acoustic-fsk", "psk": "@vault:modem/psk_home", "payload": "@p1"}
]}
--baffle:p1--
{"cmd":"approve","run":"bf-4410","totp":"492811"}
--baffle:end--
```

### REPL Slash Commands (Extending `davai`'s TUI on Win/Mac/Pi)
| Command | Action |
|---|---|
| `/obfuscate <off \| pii \| full-ast>` | Set live sentinel redaction level (shows live `@sym:*` count in status bar) |
| `/modal <spawn [model] \| status \| kill>` | Explicitly launch or destroy ephemeral E2EE Modal H100 open-weight worker |
| `/shard <on \| off>` | Toggle `ARTEX`-style turn-by-turn rotation across uncorrelated ZDR providers |
| `/chaff <0..4>` | Fire $k$ jittered synthetic decoy prompts per real turn |
| `/sip <listen \| call <num> \| takeover \| hangup>` | Register ephemeral SIP line, place automated call, warm-bridge to local mic/headset, or drop |
| `/rendezvous <init \| join>` | Acoustic speakerphone handshake over a live cell call $\rightarrow$ spawns direct P2P DTLS-SRTP/Opus link |
| `/sync <pickup \| dropoff \| fountain \| pocket \| dsss-tx \| dsss-rx>` | Single-chirp air-gap fleet courier (`pickup`/`dropoff`), animated TUI Fountain-QR (`▀▄█`), and iOS Root CA / PWA onboarding (`pocket`) |
| `/forge <profiles \| dataset \| train \| eval>` | Harvest multi-harness SFT + 5-way DPO trajectories, launch Modal `1×B200` LoRA training, and run `A0`/`A1` ablations |
| `/modem <send \| listen \| devices>` | Send/receive XChaCha20-encrypted AFSK/BPSK/QPSK/acoustic frames on SIP or Bluetooth audio |
| `/vault <unlock \| set <slug> \| list>` | Manage Argon2id secretbox entries (`@vault:slug`) |
| `/tps` · `/context` · `/artifacts` | Inherited directly from `davai` (sentinel-safe token, TTFT & cost telemetry) |

---

## 7. Cross-Platform Repository Layout

```text
baffle/
  bin/
    baffle.js                     # Cross-platform CLI/TUI entry (Win / macOS / Linux / Pi)
  src/
    harness/                      # Adapted from `davai/src/agent/`
      loop.js                     # Ephemeral turn loop + cleanup-on-exit registry (`atexit`)
      parser.js                   # `bf_ops` + `--baffle:NAME--` parser
      planner.js                  # Two-phase batch check + sequential halt at 1st irreversible op
      executor.js                 # Journaled apply + in-RAM `@vault:` & `@sym:` hydration
      policy.js                   # Standing mandates, proof-of-relationship, `$` & minute caps
      audit.js                    # Sentinel-redacted SHA-256 hash-chained receipt log
    baffle/                       # Anti-Scraping & Sentinel Engine
      sanitizer.js                # Bijective PII/NER + AST symbol tokenizer (`@sym:*`)
      keymap.js                   # Per-session `keymap.enc` writer/reader for `--resume` replay
      router.js                   # Turn sharder + OpenRouter `data_collection: "deny"`
      chaff.js                    # Synthetic decoy generator
      injection_guard.js          # Screens untrusted DOM/mail/STT text before context entry
      modal_ephemeral.js          # Spawns, X25519-encrypts to, and terminates Modal Sandbox
    vault/
      secretbox.js                # Pure-WASM `libsodium-wrappers-sumo` Argon2id + XChaCha20
    providers/                    # Ported from `davai/src/providers/` + `modal_e2ee.js` + `ollama.js`
    audio/                        # Cross-Platform OS Audio Abstraction (Zero node-gyp!)
      devices.js                  # Enumerates & streams PCM on Win (WASAPI), Mac (CoreAudio), Linux (PipeWire/ALSA) via FFmpeg/SDL
    channels/
      voice/
        transport.js              # Unified interface over `sip_direct.js` & `asterisk_audiosocket.js`
        sip_direct.js             # Pure-JS ephemeral SIP REGISTER/INVITE + 8kHz G.711 u-law RTP
        sip_srtp_p2p.js           # Pure-JS P2P WebRTC/DTLS-SRTP (`werift`) + XChaCha20-Opus direct voice
        asterisk_audiosocket.js   # Optional bridge to `orata` Pi Asterisk 22 `:9092`
        ivr_hold.js               # DTMF tree cache + zero-token FFT music-on-hold detector
        tts_stt.js                # Streaming STT + harness text veto + 8kHz TTS / local Piper
      modem/
        frame.js                  # `0xBF01` framing, Deflate, XChaCha20-Poly1305, RS(255,223) FEC
        rendezvous.js             # `0xBF52` 64B speakerphone cell-call upgrade + STUN hole-punch + SAS
        fountain_qr.js            # Ink TUI Unicode (`▀▄█`) + RGB animated Luby-Transform Fountain QR
        dsss_chirp.js             # PSK-seeded Direct-Sequence (DSSS) & LoRa-style Chirp Spread Spectrum
        dsp_wasm.js               # Pure-JS/WASM AFSK, BPSK, QPSK, voiced-formant FSK, `ggwave` & `Codec2`
      web/                        # Playwright cross-platform a11y driver (`countervail/spike`)
      email/                      # Catch-all IMAP/SMTP statutory channel (`countervail`)
    ui/                           # Ported from `davai/src/ui/` (Ink TUI + `/sip`, `/modem`, `/sync` panes)
      pocket/                     # Offline-first iOS Safari PWA ("Baffle Pocket"): WebAudio ggwave + WASM libsodium + OPFS vault!
  ios/                            # Optional native SwiftUI + Secure Enclave / FaceID wrapper around `pocket` protocol
  baffle_modal/
    ephemeral_vllm.py             # Self-destructing Modal H100/B200 vLLM Sandbox w/ RAM-only X25519 key + `--enable-lora`
    forge_trainer.py              # Ephemeral Modal `1×B200` "LoRA Without Regret" SFT + 5-way DPO trainer
  maneuvers/                      # Apache-2.0 YAML maneuver definitions
  test/                           # Runs identically via `npm test` on Windows, macOS & Linux/Pi
```

---

## 8. Phased Implementation Plan & Handoff

### Phase 1: Cross-Platform Core, Vault & Sentinel Replay (`davai` $\rightarrow$ `baffle`)
- [ ] Complete `G:\dfstar\baffle` (`"type": "module"`, Node 22+, zero native `node-gyp` dependencies; verify `npm test` on Windows first, CI matrix on `windows-latest`, `macos-latest`, `ubuntu-24.04-arm`).
- [ ] Port `davai` `src/{config,providers,context,session,ui}` and `src/agent/{parser,journal,sandbox}` with `bf_ops` / `--baffle:NAME--` tags and sequential irreversible-op splitting.
- [ ] Implement `vault/secretbox.js` + `baffle/{sanitizer,keymap}.js`:
  * Prove that running a session writes **zero** raw secrets/PII into `transcript.jsonl` (only `@vault:*` and `@sym:*` sentinels), while `baffle --resume <id>` + vault passphrase cleanly re-hydrates the entire session for the agent and operator.
- [ ] Add `router.js` (multi-provider turn rotation + OpenRouter `data_collection: "deny"`) and `modal/ephemeral_vllm.py` (`/modal spawn` $\rightarrow$ X25519 encrypted turns $\rightarrow$ `/modal kill` + `atexit` container destruction).

### Phase 2: Encrypted Modem, Acoustic iPhone "Baffle Pocket" Keyring & Session Sync
- [ ] Implement `channels/modem/frame.js` (`0xBF01` + XChaCha20-Poly1305 PSK + Reed-Solomon `(255,223)` FEC + replay window) and `dsp_wasm.js` (`pstn-qpsk`, `bt-bpsk`, `voiced-formant-fsk`, `ggwave` WASM, and `Codec2` WASM voice compression).
- [ ] Build **`src/ui/pocket/` ("Baffle Pocket" Offline iOS PWA)** + `acoustic_sync.js`:
  * Zero-install offline Home-Screen web app using iOS WebAudio (`echoCancellation: false, noiseSuppression: false, autoGainControl: false`), WASM `ggwave` + `libsodium`, and encrypted `OPFS` / `IndexedDB` storage (plus optional `ios/` SwiftUI Secure Enclave shell).
  * **Pure-Acoustic Key/Keymap Beam:** Chirp `@vault:*` keys and per-session `keymap.enc` (`< 2 KB`) directly between Windows $\leftrightarrow$ iPhone $\leftrightarrow$ Mac/Pi in ~2 seconds with zero network contact!
  * **Two-Stage Bulk Session Sync:** Chirp a 1.2-second `0xBF59` ephemeral X25519 + SHA-256 ticket acoustically, then pull the Zstd-compressed, sentinel-redacted `transcript.jsonl` bundle over local LAN or encrypted zero-knowledge dead-drop—enabling seamless session handoff across PC, Mac, and Pi using your iPhone as the physical cryptographic courier!
- [ ] Implement `audio/devices.js` using FFmpeg (`dshow`/`wasapi` on Windows, `avfoundation` on macOS, `pulse`/`alsa` on Linux/Pi) to route audio to/from any paired Bluetooth speaker (`DCR010`) or headset.

### Phase 3: Ephemeral SIP Voice Line, Speakerphone-to-SRTP Rendezvous & `orata` Bridge
- [ ] Build `channels/voice/sip_direct.js` (pure-JS SIP `REGISTER`/`INVITE`/`BYE` + RFC 2833 DTMF + `8 kHz` $\mu$-law RTP + `Expires: 0` clean unregister on process exit) for instant PSTN voice/modem lines on Win/Mac/Pi.
- [ ] Build **`channels/modem/rendezvous.js` + `sip_srtp_p2p.js` (`werift` pure-JS ICE/STUN/DTLS-SRTP):**
  * Test the **Speakerphone Cellular Call Upgrade**: place a normal cell call, turn on speakerphone on both ends, run `/rendezvous`, exchange 64-byte voiced-formant FSK tickets (~3.5s each way), UDP hole-punch direct P2P `48 kHz` encrypted Opus, verify the 2-word SAS, and hang up the cell call!
- [ ] Add `ivr_hold.js` (cached DTMF menus + zero-token FFT hold-music detector), cascaded STT $\rightarrow$ mandate veto $\rightarrow$ TTS, `/sip takeover`, and `asterisk_audiosocket.js` (`orata` Pi bridge).

### Phase 4: Adversarial Web & Statutory Email Maneuvers (`countervail` Integration)
- [ ] Port `countervail`'s YAML Maneuver + Standing Mandate engine, Playwright accessibility-tree channel, catch-all statutory email channel, and untrusted-input prompt-injection guard (`injection_guard.js`).
- [ ] Ship initial maneuver pack (`cancel-subscription`, `gdpr-ccpa-erasure`, `dispute-junk-fee`, `operator-phone-errand`) with sentinel-scrubbed SHA-256 receipts.

---

## 9. Sovereign Model Tuning, Protocol Hardening & Small-Model Ablation (`baffle forge`)

### 9.1 Why Models Break `bf_ops` / `da_ops` (and Why Small Models Like `Inkling-2-Mini` 26B Are High-ROI Candidates)
Two distinct failure modes cause open-weight models to corrupt in-band protocols (`bf_ops` / `da_ops`) and crash or stall sessions:
1. **Post-Training Tool-Call Attractor Bleed:** Models undergo heavy RL to emit vendor-specific tool tokens (`<｜tool▁calls▁begin｜>`, `<｜DSML｜function_calls>`, `<tool_call>`, or OpenAI-style escaped JSON strings). As context grows (`32k–100k` tokens), attention over the system prompt dilutes and the model snaps back into its post-trained tool format, forgets `--baffle:end--`, or stuffs 80 lines of unescaped code inside JSON instead of `"@p1"` payload references.
2. **Sliding-Window / Sparse Upper-Layer Attention (`SWA`):** Architectures like `DeepSeek-V4.1-Flash` run layers 21–39 on **only the last 128 tokens** (`Decoder SWA bounded replay`), relying on lower layers for distant context. If protocol syntax rules live only at token `0..800`, the upper syntax-generating layers literally cannot attend to them at `60k` tokens!
3. **The Sovereign Small-Model Opportunity (`thinkingmachines/Inkling-2-Mini` 26.4B Looped MoE & `Qwen3.8-27B`):**
   * **`Inkling-2-Mini` Architecture Physics (Thinking Machines, Apache-2.0):** `26.4B` total parameters (`8 of 128` experts) across **24 stored layers** (`6 prelude` + `12 middle looped 3×` + `6 final` = **48 effective work layers**; `3.4B` base active / `5.4B` effective active per token at 3 passes) packaged as a single **`~20 GB` checkpoint** (`NVFP4` layers 1–20 + `MXFP8` layers 21–24), fitting comfortably on a 32GB+ laptop (`llama serve -hf ggml-org/Inkling-2-Mini-GGUF:IQ4_NL`) or booting in `< 12s` on a single `1×B200` / `1×H100`.
   * **Looped KV Cache & SWA Reality:** Because each loop pass keeps its own KV cache (**48 KV caches** up to `1M` context: **8 full-attention** + **40 capped at a `1,024`-token sliding window**), our `SWA_SYNTAX_ANCHOR` tail-injection keeps all 40 sliding-window caches locked onto `bf_ops` syntax while its 3-pass latent loop cuts overt `<think>` token burn by **>50%** (`1,731` vs `3,703` reasoning tokens on GPQA!).
   * **Action-Eagerness & Quantization Mitigations (Implemented in `src/forge/` & `router.js`):**
     1. *Native Weights First:* Prefer native `NVFP4+MXFP8` weights in `vLLM` (`/modal spawn 1xb200 inkling-2-mini`) over aggressive GGUFs that can destabilize recurrent middle-layer loop passes.
     2. *Architect $\rightarrow$ Executor Handoff (`/model pair inkling-2-mini qwen3.8-27b`):* Out of the box, `Inkling-2-Mini` excels at deep diagnosis (`DeepSWE 48.2%`, `SWE-bench Pro Hard 77.9%`, `BrowseComp 79.0%`) while `Qwen3.8-27B` is more eager on raw tool-invocation (`AutomationBench 48.2%` vs `41.8%`). `BaffleRouter` supports pairing `Inkling-2-Mini` as Turn-0 Architect with `Qwen3.8-27B` as Executor—while `baffle forge` DPO explicitly trains out `hesitant-prose-no-op` (`LoRA Without Regret` across all attention + MoE projections) so a single tuned `Inkling-2-Mini` adapter acts decisively on its own!
4. **Post-Dragos / Pivot-to-AI Prompt-Theft & `xorl` Hardening (Implemented in `leak_guard.js`, `sanitizer.js`, `planner.js`, `providers/index.js`):**
   * **Anti-Scraper URL Sentinelization (`@sym:URL_*`):** External/private/presigned URLs are scrubbed before leaving `baffle` so upstream providers (MiniMax / search crawlers) can never scrape secret endpoints days or months later.
   * **Expanded Cloud Secret Scrubbing:** Scrubs AWS `AKIA`/`ASIA` keys, HuggingFace `hf_*` tokens, GitHub PATs, SaaS tokens, JWTs, and PEM private keys before disk or cloud egress.
   * **Anti-`xorl` Coding-Agent Commit Guard:** `planner.js` blocks `write`/`replace` ops containing raw live credentials (requiring `@vault:<slug>`), and `executor.js` scans `git diff --cached` before any `git commit` / `git push`!
   * **Untrusted AI Router Block + Strict ZDR (`allow_fallbacks: false`, `/sovereign on`):** Rejects unverified third-party discount AI router URLs, locks OpenRouter to `zdr: true, data_collection: "deny", allow_fallbacks: false`, and adds `/sovereign on` (`--sovereign`) to block all third-party cloud APIs outright.

### 9.2 Defense-in-Depth Layer 1: Zero-Training Runtime Guards (Immediate Session Crash Immunity)
Before (and alongside) fine-tuning, `baffle` hardens the runtime + vLLM inference layer so a small model **can never crash a session**:

1. **Logit-Level Ban on Native Tool Tokens (`bad_words` in `ephemeral_vllm.py`):**
   * Pass `bad_words: ["<｜tool▁calls▁begin｜>", "<｜tool▁call▁begin｜>", "<｜DSML｜", "<tool_call>", "<function_calls>", "<tool_code>"]` to vLLM. Masking those token IDs to $-\infty$ prevents the model from ever entering its post-trained tool-call state machine.
2. **SWA Tail-Anchored Micro-Reminder (Last-128-Token Rule):**
   * Append a compact 24-token syntax anchor to the **very last line** of every `bf_results` / `da_results` user message so upper SWA layers (`last 128 tokens`) always see the exact envelope + `--baffle:ID-- ... --baffle:end--` contract.
3. **Grammar-Constrained Decoding (`xgrammar` / Guided EBNF in vLLM 0.34):**
   * Optional `--guided-protocol` mode using vLLM's zero-overhead `xgrammar` engine: allows free natural-language prose/reasoning, and the instant ```` ```bf_ops ```` opens, constrains logits strictly to valid `{"ops": [...]}` schema + bijectively matched `--baffle:<id>-- ... --baffle:end--` payload blocks.
4. **Auto-Repairing Parser + Self-Correction Retry (`harness/parser.js`):**
   * Never crash the session on a malformed turn from a small model:
     * Deterministically heal benign 26B quirks (strip trailing JSON commas, auto-close a truncated final `--baffle:end--` if EOF follows, or extract the first block if two were emitted with a warning).
     * On unrecoverable parse failure, feed back a compact `[PROTOCOL_ERROR]` turn (up to `maxProtocolRetries = 2`, pruning the failed assistant turn from context once corrected so poisoned syntax never pollutes subsequent in-context history!).

### 9.3 Defense-in-Depth Layer 2: `baffle forge` — Small-Model Tuning & Ablation Pipeline (`Inkling-2-Mini` 26B)
Built directly on our Modal Volume (`baffle-hf-cache`) + `1×H100` / `1×B200` (for 7B–32B models) and `4×B200` (for frontier MoE LoRAs), `baffle forge` turns your own sentinel-safe `transcript.jsonl` history into custom LoRA adapters hot-loaded via `vllm serve --enable-lora`:

#### Step 1: Curated & Sentinel-Safe Dataset Synthesis (`baffle forge dataset`)
Because `baffle` already logs sessions in sentinel-redacted form (`@vault:*`, `@sym:*`), your own real transcripts are **already privacy-scrubbed training data**:
* **Positive Trajectories (`1,000–2,500` multi-turn slices across `2k`, `16k`, `32k`, and `64k` context lengths):**
  * Distilled from successful frontier runs (`Claude` / `DeepSeek-V4.1` / `GPT`) operating inside `davai` & `baffle`, including **sentinel-heavy prompts** (`@sym:ACCT_01`, `@vault:sip/password`) so the 26B model learns never to mangle or hallucinate sentinel tokens!
  * Explicitly oversample hard edge cases: multi-hunk `replace` with tricky whitespace/tabs, JSON/Markdown files containing nested triple-backticks inside `--baffle:1--` payloads, batching 5+ parallel `read`/`grep` ops, and clean error-recovery after a `[0] replace: FAILED` result.
* **Contrastive Negative Pairs (for DPO / ORPO):**
  * Automatically corrupt each positive turn into realistic small-model failures: (a) native `<tool_call>` XML/JSON, (b) 40-line `\n\"` escaped inline JSON strings instead of `"@1"`, (c) unreferenced or unclosed `--baffle:1--` blocks, (d) hallucinated op fields, and (e) guessing `replace.old` without prior `read`.

#### Step 2: Verifier-Driven RL (`GRPO`) Using the Real `bf_ops` / `da_ops` Harness!
Standard SFT teaches format imitation; **Verifier-GRPO (`TRL` / `veRL` / `Unsloth` on `1×B200` for `Inkling-2-Mini` 26B)** makes protocol compliance rock-solid under long-context pressure because **our parser + sandbox validator is a deterministic, zero-cost reward function**:
* Sample $G = 8$ completions per prompt at `16k–64k` context and score each rollout deterministically:
  * `+0.40` — Valid single fenced `bf_ops` / `da_ops` JSON envelope + valid op schema
  * `+0.30` — Every `@NAME` reference bijectively opened & closed (`--baffle:NAME--` $\dots$ `--baffle:end--`), and all multi-line strings (`> 2` lines) use `@NAME` payloads rather than inline `\n` JSON escaping
  * `+0.30` — `replace.old` matches the workspace file snapshot **byte-for-byte** and occurs uniquely (`1x`)
  * `+0.10` — Preserves `@vault:*` and `@sym:*` sentinels verbatim without corruption
  * `-1.00` — Emits any native tool-call special token, multiple `bf_ops` blocks, invalid JSON, or hallucinated file paths

#### Step 3: Controlled Ablation Matrix (`baffle forge eval`)
Before promoting a tuned adapter, `baffle forge eval` runs a fixed **200-turn Sovereign Protocol & Task Benchmark** across context buckets (`4k`, `16k`, `32k`, `64k`) measuring **Protocol Pass@1**, **Unique `replace` Hit Rate**, **Task Completion %**, **`tok/s`**, and **`$ / 100 tasks`**:

| Ablation Arm | Target Model(s) | Method | What It Isolates | Est. Modal Cost |
|---|---|---|---|---|
| **A0 — Zero-Shot Baseline** | `Inkling-2-Mini` (26B), `Qwen3-32B`, `Gemma-3-27B` | Raw checkpoint + system prompt | Baseline small-model syntax failure modes vs context length | `~$1.50` (`1×B200`) |
| **A1 — Inference Guards Only** | `Inkling-2-Mini` (26B) | `+ bad_words` + SWA tail-anchor + auto-repair retry (`xgrammar` on/off) | How much reliability we get for **$0 training** (also measures if strict `xgrammar` hurts reasoning vs free generation) | `~$1.50` |
| **A2 — LoRA SFT (`r=16` vs `r=64`)** | `Inkling-2-Mini` (26B) | Attention-only vs Attention+MLP LoRA (`2,000` sentinel trajectories, up to `64k` ctx) | Minimum rank & target modules needed to internalize `@NAME` payload blocks without catastrophic forgetting | `~$6–$10` (`~35 min` on `1×B200`) |
| **A3 — SFT + DPO / ORPO** | `Inkling-2-Mini` (26B) | Contrastive preference tuning against synthetic tool-bleed & inline-escaping negatives | Erasing post-trained `<tool_call>` reflexes at `32k–64k` context | `~$8` (`~30 min` on `1×B200`) |
| **A4 — SFT + Verifier-GRPO** | `Inkling-2-Mini` (26B) & `DeepSeek-V4.1` (`4×B200` MLA LoRA) | 150–300 steps of online RL against live `bf_ops` parser + byte-exact `replace` reward | Pushing protocol compliance to `>99.5%` + byte-accurate `replace` spans | `~$15–$25` (`1×B200` for 26B) |
| **A5 — Quantization & Local Export** | Best `Inkling-2-Mini` (26B) adapter | Merge LoRA $\rightarrow$ export `BF16`, `FP8`, `NVFP4` (Modal `1×H100`/`B200`), and `Q4_K_M` / `Q6_K` `GGUF` (`llama.cpp` / Ollama) | Verifying zero protocol degradation when quantized for **100% offline local sovereign inference**! | `~$2` |

#### Verified Production Benchmark (`inkling2_26b_bf_ops_v1` on `1×B200` E2EE)
Trained on `2,847` sentinel-redacted multi-harness SFT trajectories (`712` steps, `r=16, α=32`, `405.1M` params across Attention + all `128` routed experts, final loss `0.4789`) + `150` steps of 5-way DPO (`beta=0.1, lr=1e-5`, `100%` preference accuracy), merged to BF16 and post-quantized via `baffle_modal/inkling_quant.py` into native `18.18 GiB` `NVFP4` (layers `0..19`) + `MXFP8` (layers `20..23`) for `vllm/models/inkling2`:
* **Arm `A2` (SFT-only, `712` steps):** `66.7%` Protocol Pass@1 / Action Eagerness (`1.1/1.1` on `edit-sentinel-config` & `multiline-payload-fn`, `0.0` prose-hesitation on `long-ctx-swa-edit`; mean reward `0.733`).
* **Arm `A3 + A5` (SFT `712` + DPO `150` + Native `NVFP4/MXFP8` `18.18 GiB`):** **`100.0%` Protocol Pass@1 · `100.0%` Action Eagerness · `100.0%` Unique `replace` Hit Rate · `100.0%` Sentinel Hygiene · `1.100 / 1.100` max reward** (`retried: false` on every task) at **`200–224 tok/s`** single-stream (`17.64 GiB` weights VRAM, `141.2 GiB` KV cache).

#### Step 4: Sovereign Tiered Routing Inside `baffle` (`/model` & `router.js`)
Once `Inkling-2-Mini-26B-baffle-v1` passes `>99.5%` protocol compliance in `A4/A5`:
* **Local / `1×GPU` Fast Tier (Default Workhorse):** Routes routine file exploration, multi-file edits, test loops, SIP/IVR scripting, and sentinel maneuvers to `Inkling-2-Mini-26B-baffle` (locally via `llama.cpp` at `$0.00` or on an ephemeral `1×H100`/`1×B200` booting in `~10s` with `--lora-modules bf_ops=/cache/loras/inkling2_26b_v1`).
* **Escalation Tier (`/modal spawn 4xb200`):** Escalates only deep architectural synthesis or 64k+ hard debugging turns to `DeepSeek-V4.1-Flash` (`4×B200` + MLA LoRA)—giving sovereign E2EE privacy across **both** tiers at a fraction of frontier compute burn.

---

## 10. Diagnostics & Verification (`baffle doctor`)

### 10.1 One Command, Two Spellings
Health checks are reachable from the shell and from inside a session under the *same* name, so the operator never has to remember two verbs:

| Invocation | Behavior |
|---|---|
| `baffle doctor` | Read-only environment + security-posture report, exit code `0` when healthy / `1` when any check fails |
| `baffle doctor --json` | Same report as machine-readable JSON (for CI gating and dashboards); exit `1` if any check fails |
| `baffle doctor -C <dir>` | Probe a workspace other than the current directory |
| `baffle doctor --fix` | Print a fix command for each unhealthy check and run it **only** on an explicit `y` |
| `/doctor` | The identical report **plus** live session state (vault, sentinels, SIP, Modal, P2P) |

### 10.2 What It Probes
Every probe is independently guarded — a single missing binary can never abort the report — and the probe is **strictly read-only**: it never unlocks the vault, never creates a session directory, and never spawns a GPU container.

| Check | Passes when |
|---|---|
| `runtime` | Node `>= 22` |
| `platform` | Always informational: `win32`/`darwin`/`linux-arm64` on the pure-JS/WASM path (no `node-gyp`) |
| `home` | `BAFFLE_HOME` (default `~/.baffle`) exists and is writable |
| `vault` | `vault.enc` present (reported as *locked by design*) — warns if you have never initialized one |
| `config` | Which `.env` layers were found (`~/.davai/.env` → `~/.baffle/.env` → `./.env`) |
| `provider` | Resolved provider/model has either a local runtime or a credential |
| `credentials` | Count and names of configured provider keys — **presence only, never values** |
| `posture` | Effective `obfuscate` level, `shard`, `sovereign`, and `chaff` settings |
| `endpoint-trust` | A custom `BAFFLE_BASE_URL` is on the trusted first-party/ZDR list (fails on unvetted resellers) |
| `workspace` / `workspace-write` | `cwd` exists and is writable by the sandbox |
| `bfignore` | Whether a workspace `.bfignore` supplements the built-in ignore list |
| `sessions` | Count of sentinel-redacted sessions, plus the most recent id |
| `audit-chain` | Full SHA-256 receipt-chain verification of the latest session with a chain on disk |
| `audio` | `ffmpeg` / `ffplay` availability for `/modem`, `/sip`, and voice-drop |
| `modal` | Ephemeral runner resolution (`baffle/.venv` → active venv → system `python -m modal` → `modal` CLI) |
| `crypto` | `libsodium-wrappers-sumo` WASM loaded (Argon2id · XChaCha20-Poly1305 · X25519) |
| `tests` | Number of vitest suites discovered |

Warnings (`!`) are advisory; failures (`✗`) carry an inline `→ hint` with the corrective command.

### 10.2.1 Probe Hardening: Inconclusive Is Not Broken
Two rules keep `doctor` from gating your work on its own instrumentation:

1. **A crashing probe reports `warn`, never `fail`.** A probe that throws means *the check could not complete*, which is not evidence of a broken environment. (This is not hypothetical: a cold first `ffplay` spawn on Windows tripped Defender's scan, blew the 3 s budget, and produced a `ffplay=no` warning on a machine where playback worked perfectly. Every subsequent spawn took ~40 ms.)
2. **A timeout is retried, not treated as absence.** `hasBinary()` retries once on `ETIMEDOUT`/`SIGTERM` and only returns `false` immediately for `ENOENT`/`EACCES` — a genuinely missing binary. The audio check also mirrors the real per-platform playback chain (`ffplay` → `afplay` → `aplay` → `win-soundplayer`) and reports which backend will actually be used, probing `powershell` with `exit 0` rather than `-version` (which PowerShell does not have).

### 10.2.2 `--fix`: Printed First, Never Automatic
`baffle doctor --fix` exists so a missing audio backend is one command away, but it is **not** an auto-installer:

- The exact `command` + `argv` is printed verbatim before anything happens.
- Nothing runs without a literal `y`. Anything else — `n`, Enter, `yes`, EOF, Ctrl-C — skips.
- A non-TTY stdin (pipe, redirected, CI) can **never** approve; it skips rather than assuming.
- `-y` is the only way to skip the prompt, and it must be passed explicitly. `--json` and `--fix`/`--yes` are mutually exclusive (a prompt would corrupt the JSON stream) and that combination exits `2`.
- A spawn failure or non-zero exit is reported as such — never rounded up to success.

The reasoning is deliberate: an agent that silently fetches and executes an installer to repair its own environment is the exact supply-chain shape `baffle` is built to defend against. Plus, given rule 1 above, a *false* negative would otherwise trigger an unnecessary privileged install.

Current platform recipes: `winget install --id Gyan.FFmpeg -e` (Windows), `brew install ffmpeg` (macOS), `sudo apt-get install -y ffmpeg` (Linux).

Example:
```text
2 fix(es) available. Nothing runs without an explicit "y".

  [audio] Install FFmpeg (includes ffplay) via winget
    $ winget install --id Gyan.FFmpeg -e --accept-source-agreements --accept-package-agreements
    note: installs Gyan.FFmpeg and adds ffmpeg/ffplay to PATH (new shell required)
    run this? [y/N] n
    skipped
```

```text
baffle doctor — 18 checks · 15 ok · 2 warn · 0 fail · 1 skip
  win32/x64 · home C:\Users\operator\.baffle

  ✓ runtime          node v26.13.1 (>=22 required)
  ✓ platform         win32/x64 · pure-JS/WASM path (no node-gyp)
  ✓ home             C:\Users\operator\.baffle · writable
  ! vault            no vault.enc yet
                     → run `/vault unlock <passphrase>` once to initialize, then `/vault set <slug> <secret>`
  ✓ audit-chain      76 link(s) verified · head 0a0fde6baa93… (session 37e35a40)
  ! audio            ffmpeg=yes · ffplay=no
                     → install ffmpeg (with ffplay) for /modem, /sip and voice-drop audio

✓ environment ready — no blocking issues
```

### 10.3 Test Suite Layout
`npm test` runs every suite identically on Windows, macOS, and Linux/Pi:

| Suite | Scope |
|---|---|
| `test/parser.test.js` | Fence scanning, `@NAME` payload resolution, sentinel pass-through, truncation auto-heal, duplicate-block dedupe |
| `test/sanitizer.test.js` | PII/credential tokenization and bijective hydration, vault-literal scrubbing, `leak_guard`, `injection_guard` |
| `test/vault.test.js` | Argon2id vault lifecycle, `keymap.enc` round-trip (locked-keyring refusal), receipt-chain integrity and tamper detection |
| `test/harness.test.js` | Realpath sandbox jail, `.bfignore`, op classification, NANP toll-fraud guard, planner validation, journal atomic writes |
| `test/doctor.test.js` | Report shape, actionable warn/fail states, and the read-only guarantee (no session dir, vault bytes unchanged) |
| `test/doctor-fix.test.js` | Probe-hardening (inconclusive → warn, not fail) and the `--fix` approval gate: never runs on a pipe, on `n`/Enter/`yes`/EOF, or without an explicit `-y` |
| `test/pocket-ios.test.js` | Named per-rig Apple X.509v3 Root CA + 30-day SAN leaf, single-port HTTPS + HTTP `/ca.crt` mux, ESM `jsQR`, and Service Worker `.crt` bypass |
| `test/sync-handlers.test.js` | Real `/sync pickup` + `/sync dropoff` handlers, single-chirp WebCrypto AES-256-GCM re-seal, RS(255,223) FEC burst recovery, 300 ppm skew, and 16k→48k stereo polyphase upsampler |
| `test/baffle.test.js` | End-to-end: sentinel-only `transcript.jsonl` + `--resume`, DSSS/CSS/PSTN modem, Fountain-QR sync, SRTP rendezvous, Pocket PWA, Modal E2EE wire compat, forge ablations |

Helpers live in `test/helpers/tmp.js` (`isolatedHome()` gives each test a throwaway `BAFFLE_HOME` + workspace so no test can touch the real vault).

### 10.4 Threat → Defense Cross-Reference
The Dragos / Pivot-to-AI failure modes are each answered by a specific, testable guard:

| Threat | Defense | Where |
|---|---|---|
| Provider/router crawlers harvesting secret URLs from logged prompts | Non-loopback URLs replaced with `@sym:URL_*` before disk or egress, rehydrated locally | `baffle/leak_guard.js`, `baffle/sanitizer.js` |
| Front-door AWS/HF/PAT theft at router ingress | Expanded credential scrubbing (AKIA/ASIA, `hf_*`, `ghp_*`, Slack/Stripe/NPM/PyPI, JWT, PEM) | `baffle/sanitizer.js`, `baffle/leak_guard.js` |
| Fake ZDR fallbacks to non-ZDR resellers | `zdr: true`, `data_collection: "deny"`, `allow_fallbacks: false`; `/sovereign` hard-blocks third-party clouds | `providers/index.js`, `baffle/router.js` |
| Unvetted discount router endpoints | `verifyProviderEndpointTrust()` fails closed | `providers/index.js` |
| Coding agent committing a live credential (`xorl`) | `write`/`replace` rejected when it contains a raw credential; `git diff --cached` scanned before publish commands | `harness/planner.js`, `harness/executor.js` |
| Prompt injection via hostile DOM / email / STT | Protocol fences defanged, override + forged-approval patterns flagged, content wrapped in `<untrusted_data>` | `baffle/injection_guard.js` |
| Tampered or selectively edited receipts | SHA-256 hash-chained receipts, verified by `baffle doctor` and `/audit` | `harness/audit.js` |

### 10.5 Verification Commands

```bash
# 1. Health check (same command you'd use inside the REPL as /doctor)
node ./bin/baffle.js doctor
node ./bin/baffle.js doctor --json          # CI gate: exit 1 on any failing check

# 2. Full test matrix (105 tests across 9 suites)
npm test

# 3. Inspect sovereign model profiles (Inkling-2-Mini, varloop, Qwen3.8-27B, DeepSeek-V4.1)
node ./bin/baffle.js forge profiles

# 4. Synthesize sentinel-safe SFT + 5-way DPO data across local + imported sessions
node ./bin/baffle.js forge dataset

# 5. Train "LoRA Without Regret" SFT + DPO adapter on Modal 1xB200 (saves to /cache/loras/<adapter>)
node ./bin/baffle.js forge train --model inkling-2-mini --adapter inkling2_26b_bf_ops_v1 --dry-run
node ./bin/baffle.js forge train --model inkling-2-mini --adapter inkling2_26b_bf_ops_v1 --gpu B200

# 6. Launch locked to sovereign E2EE Modal inference (auto-loads inkling2_26b_bf_ops_v2 @ 256k–1M ctx)
node ./bin/baffle.js --sovereign --modal 1xb200 -m inkling-2-mini

# 7. Enumerate or destroy any active Modal app instances
node ./bin/baffle.js model list
node ./bin/baffle.js model teardown
```

Inside the REPL: `/doctor` · `/status` · `/audit` · `/model pair <architect> <executor>` · `/forge eval A1` · `/modal spawn 1xb200 inkling-2-mini <lora>`.


## 12/12 harden loop

 1. Adversarial VoIP / SIP / Asterisk Switchboard, Cell Forwarding & Agent Thread GUIs

 · Adversarial Perimeter & Cell-Phone Forwarder (src/channels/voice/switchboard.js, sip_direct.js, transport.js):
   · 4-Layer Inbound Shield:
     1. Pre-Answer Blocklist: Drops blocklisted numbers with SIP 603 Decline (or Asterisk Hangup(21)) *before* Answer() so robocallers get zero live-line confirmation and zero mobile push noise.
     2. Caller Books (VIP, Allowlist, Blocklist): VIP & Allowlist callers bypass challenges and forward straight to your cell phone.
     3. Unknown Caller Gate / AI Screener: Supports gate-then-forward (1-digit Press-1 DTMF human verification + auto-allowlist), ai-screen-then-forward (Baffle AI voice screener transcribes name & purpose first),
 strict-allowlist, and forward-all.
     4. Cell-Phone Forwarding & Push Delivery: Forwards cleared calls to your cell via SIP 302 Moved Temporarily (pre-answer), RFC 3515 REFER (post-screening), Asterisk Dial(PJSIP/${BAFFLE_CELL_FORWARD}@voipms_baffle), or
 voip.ms carrier failover — paired with ntfy mobile push and webhook alerts carrying the thread ID. Cell numbers are stored encrypted in @vault:sip/cell_forward and scrubbed from disk thread logs.
   · Persistent Threads & Live Baffle Agent Attachment: Every inbound call, outbound hold-queue human transition, statutory email reply, and maneuver run opens a sentinel-scrubbed thread (~/.baffle/sip/threads/<id>.json).
 Attaching BaffleAgent (attachAgentToThread) streams its turns, <think> summaries, and bf_ops actions directly into the thread timeline.
 · Web GUI (/sip.html + src/server/monitor_server.js) & Ink TUI Pane (src/ui/SipSwitchboardPane.js):
   · /sip.html (served by baffle --port 45960, cross-linked across serve.html, lab.html, and forge.html) provides live SSE thread streaming, filterable thread timelines, 1-click Attach Baffle Agent with mandate presets, caller
 book editing, live SIP/Asterisk line controls, and an interactive install wizard.
   · /sip pane opens the keyboard-driven TUI Switchboard inside the terminal (↑/↓ select thread, a attach Baffle Agent, f forward active call to cell, b block, w allowlist, s cycle screening policy, t simulate test call).
 · Super-Clean Install Flows (src/channels/voice/install_wizard.js):
   · /sip check: 6-step readiness check (Vault, SIP trunk, Cell forward, ntfy/webhook push, Audio/TTS/STT, and 5-point carrier toll-fraud checklist).
   · 1-Step voip.ms + Cell Failover (/sip setup api): Auto-provisions <acct>_baffle, locks international dialing off, probes UDP :5060 RTT across 12 POPs, configures voip.ms addForwarding cell failover on your DID, and stores
 credentials in vault.enc.
   · Non-Clobbering Asterisk 22 / orata Bundle (/sip setup asterisk): Synthesizes pjsip.baffle.conf (POP set across all 4 PJSIP stanzas), extensions.baffle.conf (pre-answer blocklist $\to$ gate/AudioSocket :9092 $\to$ cell
 forward), baffle-sip-notify.sh (non-blocking exit 0 GUI + ntfy bridge), and install-baffle-asterisk.sh (uses #tryinclude so live /etc/asterisk/*.conf secrets are never overwritten).

 ---

 2. Remaining Track 2 Core `baffle.md` Items Completed

 · Voice STT, Fiduciary Mandate Veto, Full-Duplex Takeover & SRTP P2P (tts_stt.js, sip_srtp_p2p.js, transport.js):
   · vetoAgentUtterance() enforces $0.00 spend authority, retentionOffers: 'decline_all', and secret-leak prevention in code before TTS synthesis.
   · transcribePcm8k() skips STT at $0 during silence/hold-music, supports local offline whisper-cli/whisper.cpp (plus opt-in cloud Whisper when --sovereign is off), and screens transcripts through SentinelSanitizer +
 screenUntrustedInput.
   · Automatic cell-phone push/forward alert when an outbound call transitions from hold-music $\to$ speech, cached DTMF IVR tree replay (~/.baffle/ivr_cache.json), full-duplex mic uplink (/sip takeover --mic), and
 SrtpP2pVoiceChannel with a 64-packet sliding anti-replay window + 2-word SAS confirmation (/rendezvous verify-sas).
 · **Phase 4 Web (browse.*), Statutory Email (mail.*) & YAML Maneuvers (maneuver.*):**
   · src/channels/web/browser.js: Ephemeral Playwright accessibility-tree channel (browse.goto/snapshot/find/fill/click/select/press/wait) with pre-click commit-label approval gating (COMMIT_CLICK_RE) and DOM prompt-injection
 defanging.
   · src/channels/email/statutory.js: Per-run catch-all correlation addressing (erasure.<tag>@domain), harness-locked 3-part statutory body assembly (GDPR Art. 15/17, CCPA §1798.105, ROSCA, FCBA §1666), live DNS
 MX/SPF/DMARC/DKIM verifier (/mail dns), zero-dep SMTPS sender, deadline tracker, and SHA-256 regulator complaint bundler (/mail complaint <tag>).
   · src/maneuvers/engine.js + maneuvers/{cancel-subscription,gdpr-ccpa-erasure,dispute-junk-fee,operator-phone-errand}.yaml: Proof-of-relationship anti-abuse gate, per-target 24h rate cap, SHA-256 audit receipts, and
 Switchboard thread integration.
 · Modal Cold-Boot Banking & Cross-Platform CI (ephemeral_vllm.py, vllm_runtime.py, .github/workflows/ci.yml):
   · Added SnapshotE2eeWorker (enable_gpu_snapshot=True + vLLM --enable-sleep-mode, minting fresh RAM-only X25519 keys strictly *post-restore* in @modal.enter(snap=False)) and export_sharded_checkpoint /
 resolve_sharded_state_dir (--load-format sharded_state).
   · Added .github/workflows/ci.yml testing Node 22 + Python parity across windows-latest, macos-latest, ubuntu-latest, and ubuntu-24.04-arm.

 ---

 3. Track 3 Davai REPL UX Parity (`src/session/perf_context.js`, `vault_posture.js`, `App.js`)

 Ported all High- and Medium-value commands with tab completion:
 · /context (segment token breakdown + /context drop-pastes), /compact [targetTokens], /tps (live per-turn TTFT + tok/s table & cross-session disk rollup), /sessions, /stream [turn] (reads hydrated <think> streams from
 streams/turn-N.txt), /keys [provider] [key], /env [profile], /config, and /yolo [on|off].

 ---

 Quick Start Commands

 ─── powershell ───
 # 1. Launch Baffle with the Web Studio & Adversarial SIP Switchboard GUI (/sip.html)
 node .\bin\baffle.js --port 45960

 # 2. Inside the Baffle REPL — 1-step setup, cell forwarding, push alerts & TUI Switchboard
 /vault unlock <passphrase>
 /sip check
 /sip setup api <voipms_email> <api_password> +14155550199
 /sip notify ntfy baffle-private-<random-topic>
 /sip pane

 # 3. Generate non-clobbering Asterisk 22 / orata Pi configs + installer script
 /sip setup asterisk --out ./asterisk-baffle --cell +14155550199 --ntfy baffle-private-<topic>

 # 4. Inspect threads, attach Baffle Agent, or launch an audited maneuver
 /sip simulate +13125550144 "Billing Rep" --press1
 /sip threads
 /sip attach <threadId> Decline any retention offer and record confirmation ID
 /maneuver list
   · artifact #1 (powershell, 18 lines) — ctrl+a to save or copy


# Baffle Home Appliance


 Shipped the persistent 24/7 Baffle Home Appliance stack (baffle appliance), the VS Code + Jupyter + Pi-hole consumer web interface (app.html), pure-JS 2-leg call-whisper cell
 bridging, and both Raspberry Pi 4 and Raspberry Pi 5 1-command & golden-image deployment paths (25/25 test suites, 258 tests passing; tx_64k_v2 SFT is at step 108/240 with its
 step-100 checkpoint saved).

 ---

 1. Consumer Web Interface (`app.html` — Default `/` in Appliance Mode)

 Combines Pi-hole simplicity at the top with a VS Code + Jupyter layout that works on desktop and collapses to a bottom tab bar on mobile:

 · 1-Screen First-Boot Onboarding Card (1 Click to Activate):
   · Zero dropdowns: User enters one passphrase (authenticates LAN UI + unlocks Argon2id vault.enc in RAM), pastes any AI API key (detectProviderFromApiKey auto-detects sk-ant-
 Anthropic, sk-or- OpenRouter w/ ZDR lock, sk- OpenAI, AIza Gemini, xai- Grok, or ollama), and enters their cell phone number (plus optional voip.ms email + API password for 1-click
 hardened sub-account & DID failover).
   · Automatically mints a private ntfy push topic and displays two scannable SVG QR codes (/api/appliance/qr) to pin the Home-Screen app and subscribe to push alerts on their phone.
 · Pi-hole Top KPI Strip: Live counters for *Calls & Alerts Handled*, *Robocalls Dropped Pre-Answer (SIP 603)*, *Calls Forwarded to Cell*, and *Authorized Agent Spend ($0.00 locked
 mandate)*.
 · VS Code Shell + Ctrl+K Command Palette:
   · Left Activity Bar (📥 Inbox & Approvals, ⚡ 1-Click Errands, 🛡️ Shield & Contacts, 🍓 Pi 4/Pi 5 & Encrypted Backup, plus 🔧 tucked at the bottom linking to the engineer
 workbenches sip.html, serve.html, lab.html, forge.html).
   · Sidebar thread explorer with quick filter chips (All, 📲 Cell, 🤖 Agent, ✗ Blocked) and bottom Status Bar (Vault, SIP, Cell Forward, Pi Hardware Tier, Active Model).
 · Jupyter Notebook Thread Stream (In [n]: / Out[n]:):
   · Every call, screening transcript, cell forward, Baffle Agent thought/action, and 1-Tap Approval Cell (✓ Approve / ✗ Decline, with safe-deny timeout per decisions.md) renders as an
  executable notebook cell, with an In [*]: prompt bar at the bottom to steer or attach Baffle Agent in place.

 ---

 2. Both Raspberry Pi 4 & Raspberry Pi 5 Deploy Options (Zero 30-Min Asterisk C Build)

 src/channels/voice/transport.js now includes a pure-JS 2-Leg SIP RTP Hairpin & Call-Whisper Bridge (bridgeToCellWithWhisper: answers unknown caller on Leg A, dials your cell on Leg B,
  whispers caller identity, and bridges audio on Press 1 or hands to Baffle Agent on Press 2 at < 0.2% Pi 4 CPU). Asterisk compilation is completely optional.

 | Hardware Option | Auto-Tuned Profile (src/appliance/hardware.js & scripts/install-pi-appliance.sh) | Recommended Storage |
 |---|---|---|
 | Raspberry Pi 4 (4GB / 8GB) | Lean ~95 MB idle footprint (MemoryMax=1280M, NODE_OPTIONS=--max-old-space-size=512): 24/7 Pure-JS SIP Call Shield, 2-Leg Cell Whisper Forwarding, ntfy
 Push & Catch-All Statutory Email (skips heavy local Chromium by default). | USB 3.0 SSD (warns if mmcblk microSD detected) |
 | Raspberry Pi 5 (8GB / 16GB) | Full local stack (MemoryMax=2560M, --max-old-space-size=1024): hardware AES/SHA + auto-installs system /usr/bin/chromium for local Playwright
 Accessibility-Tree Web Cancellations + local Whisper screening. | PCIe M.2 NVMe HAT or USB 3.0 SSD |

 Both boards support two deploy flows:
 1. 1-Command Stock Raspberry Pi OS (Lite 64-bit) Install (~90s):
    Installs Node 22, ffmpeg, espeak-ng, avahi-daemon (http://baffle.local:8080), logrotate, and hardened systemd units (NoNewPrivileges=yes, ProtectSystem=strict).
 2. 0-SSH Golden Image for Raspberry Pi Imager (scripts/build-pi-image.sh + scripts/baffle-firstboot.sh):
    Wipes personal state/keys so flashed .img.xz drives regenerate unique SSH host keys & machine-id on first boot and open straight into the 1-click browser welcome card.

 ---

 Quick Launch & Pi Deploy Commands

 ─── bash ───
 # Try the Home Appliance UI locally right now (opens http://127.0.0.1:8080/ -> 1-click setup card):
 node ./bin/baffle.js appliance --host 127.0.0.1 --port 8080

 # 1-Command Deploy on Raspberry Pi 4 (USB SSD, lean SIP + Cell Whisper + Statutory Email):
 sudo bash ./scripts/install-pi-appliance.sh --port 8080

 # 1-Command Deploy on Raspberry Pi 5 (NVMe SSD, includes local headless Chromium web agent):
 sudo bash ./scripts/install-pi-appliance.sh --port 8080 --with-chromium

 # Optional: Seal a configured Pi SSD into a clean, 0-SSH Raspberry Pi Imager .img.xz:
 sudo bash ./scripts/build-pi-image.sh --confirm-seal-golden-image
   · artifact #2 (bash, 11 lines) — ctrl+a to save or copy

