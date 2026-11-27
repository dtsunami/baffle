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
  * iOS Safari PWA ("Add to Home Screen") natively provides **60fps `BarcodeDetector` / WASM `zxing` camera scanning**, **raw `WebAudio` mic/speaker (`echoCancellation: false, noiseSuppression: false`)**, **WASM `libsodium` + DSSS/CSS + `ggwave`**, and **offline `OPFS` encrypted storage**—100% free, offline forever, zero Apple Developer account or App Store review required.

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
| `/sync <fountain \| dsss \| chirp \| pocket>` | Animated TUI Fountain-QR (`▀▄█`) + PSK Spread-Spectrum (`DSSS`/`CSS`) acoustic sync with iPhone Pocket PWA |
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
  modal/
    ephemeral_vllm.py             # Self-destructing Modal H100 vLLM Sandbox w/ RAM-only X25519 key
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

#### Step 4: Sovereign Tiered Routing Inside `baffle` (`/model` & `router.js`)
Once `Inkling-2-Mini-26B-baffle-v1` passes `>99.5%` protocol compliance in `A4/A5`:
* **Local / `1×GPU` Fast Tier (Default Workhorse):** Routes routine file exploration, multi-file edits, test loops, SIP/IVR scripting, and sentinel maneuvers to `Inkling-2-Mini-26B-baffle` (locally via `llama.cpp` at `$0.00` or on an ephemeral `1×H100`/`1×B200` booting in `~10s` with `--lora-modules bf_ops=/cache/loras/inkling2_26b_v1`).
* **Escalation Tier (`/modal spawn 4xb200`):** Escalates only deep architectural synthesis or 64k+ hard debugging turns to `DeepSeek-V4.1-Flash` (`4×B200` + MLA LoRA)—giving sovereign E2EE privacy across **both** tiers at a fraction of frontier compute burn.











   · shell: node ./bin/baffle.js forge profiles
   ✓ shell approved: node ./bin/baffle.js forge profiles
   ✓ $ node ./bin/baffle.js forge profiles (exit 0, 203ms)

 思考过程：

 1.  检查工作完成情况：
     · 审查了 baffle 项目现状和 baffle.md。
     · 针对视频 1（Pivot to AI / Dragos HD Moore 200万提示词蜜罐测试报告：AWS 密钥在前门被窃取、AI 路由器无视 ZDR 降级回退、MiniMax 与美国大厂爬虫数周后持续抓取提示词中的私有 URL、Together AI 的 xorl
 编码代理将 HuggingFace 私有凭证提交到公开 Git 仓库）：
         · 新增 baffle/src/baffle/leak_guard.js 并接入 sanitizer.js、planner.js、executor.js、providers/index.js 和 router.js。
         · 实现了外部/私有 URL 自动哨兵化（@sym:URL_*），彻底阻断上游模型/路由器的后台爬虫（保留 127.0.0.1/localhost 可读）。
         · 扩展凭证拦截与擦除：涵盖 AWS AKIA/ASIA、HuggingFace hf_*、GitHub PATs (ghp_*/github_pat_*)、JWT、PEM 私钥等。
         · 反 xorl 护栏：planner.js 拒绝任何将未加密原始密钥硬编码写入文件的 write/replace 操作（强制要求 @vault:<slug>），且 executor.js 在执行 git commit/git push 前自动扫描 git diff --cached。
         · 严格 ZDR 与反野鸡路由器：providers/index.js 默认拦截未经信任的第三方廉价 AI 转售商 baseURL，将 OpenRouter 锁定为 data_collection: "deny", zdr: true, allow_fallbacks: false（杜绝静默回退到非 ZDR
 节点），并新增 /sovereign on（及 --sovereign）物理阻断一切第三方云 API（仅放行本地 ollama/llamacpp 或 E2EE Modal）。
     · 针对视频 2（Sam Witteveen 解析 Thinking Machines Inkling-2-Mini 26.4B Looped MoE 架构）与 baffle.md 第 9 节（baffle forge 下一步启用）：
         · 结合视频揭示的架构细节（26.4B 总参、8/128 专家、24 层存储 = 6 prelude + 12×3 潜空间循环 + 6 final = 48 层等效计算、单检查点 ~20GB NVFP4+MXFP8、48 个 KV cache 中 40 个为 1,024-token SWA 窗口、在
 DeepSWE 48.2% / SWE-bench Pro Hard 77.9% 领先但在工具调用主动性 AutomationBench 41.8% 略逊于 Qwen3.8-27B 且对粗糙 GGUF 量化敏感）：
         · 启用了 第 9.2 节 Layer 1 零训练运行时护栏：
             · SWA_SYNTAX_ANCHOR 尾部语法锚点自动附加在每轮 bf_results 末尾，确保 DeepSeek-V4.1（128-tok SWA）与 Inkling-2-Mini（40 个 1,024-tok SWA 缓存）始终能注意力对齐 bf_ops 语法。
             · parser.js 自动修复小模型截断末尾 --baffle:end-- 的情况；loop.js 在解析重试时自动剪除失败的 assistant 消息，避免错误语法污染后续 KV 缓存。
             · ephemeral_vllm.py 补全 logit 级 bad_words 屏蔽、可选 guided_regex、--lora 热加载、--trust-remote-code 及 --loop-passes 1..5（支持 thinkingmachines/TML-d24-varloop-research），并为 26B–32B
 模型自动匹配 1xb200（64 GiB RAM）单卡预设。
             · 原生支持本地 llamacpp（默认 ggml-org/Inkling-2-Mini-GGUF:IQ4_NL）以及 /model pair <architect> <executor>（Turn 0 由 Inkling-2-Mini 深度诊断规划，后续工具执行轮自动交接给 Qwen3.8-27B）。
         · 启用了 **第 9.3 节 Layer 2 baffle forge 全链路 (src/forge/* + baffle_modal/forge_trainer.py + CLI/TUI /forge)**：
             · verifier.js：精确实现 +0.40 / +0.30 / +0.30 / +0.10 / -1.00 GRPO 确定性奖励函数。
             · dataset.js：从本地全哨兵脱敏的 ~/.baffle/sessions/*/transcript.jsonl 蒸馏 SFT 轨迹与 5 类对比负样本 DPO 数据集（专门加入针对 Inkling-2-Mini “只分析不动手”特性的 hesitant-prose-no-op
 负样本！）。
             · eval.js：实现 A0 vs A1 受控消融评测（统计 protocolPassAt1、actionEagerness、uniqueReplaceHitRate、sentinelPreservationRate 和思考字符压缩率）。
             · forge_trainer.py：基于 Schulman / Thinking Machines 的 *LoRA Without Regret* 策略（同时覆盖 Attention + MoE MLP 投影层，适配循环中间层 7..18），在临时 1xB200 上训练 SFT+DPO 并将适配器直接存入
 baffle-hf-cache:/cache/loras/。
     · 运行了 vitest 全量测试（14/14 全部通过）及 baffle forge profiles CLI 验证。

 2.  组织回复：简洁、工程化汇报完成的防御加固、Section 9 / Inkling-2-Mini 启用细节以及直接可用的命令。Audited baffle, hardened its defenses against every failure mode in the Dragos / Pivot-to-AI report, and
 implemented the baffle.md Section 9 (baffle forge + Inkling-2-Mini 26.4B Looped MoE) runtime and training pipeline. All 14 test suites pass (npm test in baffle/).

 ---

 1. Dragos / Pivot-to-AI Prompt-Theft & `xorl` Defenses Added

 | Threat Vector from Report | Defense Implemented in baffle |
 |---|---|
 | Provider / Router URL Scrapers *(MiniMax & US search endpoints crawling secret URLs days/months later)* | **@sym:URL_* Anti-Scraper Scrubbing (leak_guard.js, sanitizer.js):** Every non-loopback http(s)://
 URL (webhooks, presigned S3 links, internal hosts) is replaced with @sym:URL_01 *before* touching transcript.jsonl or outbound prompts, and re-hydrated locally in RAM at execution. Loopback (127.0.0.1 /
 localhost) stays readable. |
 | Front-Door AWS / HF / PAT Theft *(hundreds of AWS keys stolen at router ingress even on rejected requests)* | Expanded Credential Scrubbing (sanitizer.js) + Untrusted Router Block (providers/index.js):
 Added AWS (AKIA/ASIA), HuggingFace (hf_*), GitHub PAT (ghp_*/github_pat_*), Slack/Stripe/NPM/PyPI tokens, JWTs, and PEM private keys to automatic @sym:KEY_*/@sym:PEM_* scrubbing.
 verifyProviderEndpointTrust() blocks unverified third-party discount AI reseller baseURLs outright. |
 | Fake Zero-Data-Retention Fallbacks *(125 OpenRouter endpoints & 3 providers off-boarded)* | Hardened ZDR Routing (providers/index.js, router.js): OpenRouter calls now inject provider: { data_collection: 
 "deny", zdr: true, allow_fallbacks: false } so requests fail closed instead of silently falling back to non-ZDR resellers. Added /sovereign on (--sovereign) to hard-block *all* third-party cloud providers
 and allow only local (ollama/llamacpp) or E2EE Modal (modal-e2ee). |
 | Together AI xorl Coding-Agent Leak *(agent committed a live HF credential to a public GitHub repo)* | Anti-xorl Plan & Pre-Commit Guard (planner.js, executor.js): planBfBatch() rejects any write or replace
  containing un-vaulted live credentials (requiring @vault:<slug>), and executor.js scans git diff --cached before allowing git commit / git push / gh pr create / npm publish. |

 ---

 2. Section 9 Enabled (`baffle forge` + `Inkling-2-Mini` 26.4B Looped MoE)

 Incorporating the architectural specifics of thinkingmachines/Inkling-2-Mini (26.4B total / 8 of 128 experts, 24 stored layers = 6 prelude + 12×3 latent loop + 6 final = 48 work layers, ~20 GB single
 NVFP4+MXFP8 checkpoint, 48 KV caches where 40 cap at a 1,024-token SWA window, <50% thinking token burn at 3 passes, strong deep diagnosis vs slightly lower raw tool eagerness than Qwen3.8-27B):

 1. Layer 1 Zero-Training Runtime Guards (prompt.js, parser.js, loop.js, ephemeral_vllm.py):
    · SWA Tail-Anchor (SWA_SYNTAX_ANCHOR): Appended to the tail of every bf_results message so both DeepSeek-V4.1 (128-tok SWA) and Inkling-2-Mini (40 × 1,024-tok SWA KV caches) keep the bf_ops +
 --baffle:ID-- contract inside their active window up to 64k–1M context.
    · Auto-Healing Parser & Context-Clean Retry: parser.js auto-closes truncated final --baffle:ID-- payloads at fence end; loop.js prunes failed assistant turns on [PROTOCOL_ERROR] retries so broken syntax
 never pollutes KV caches.
    · Modal 1×B200 / 1×H100 Native-Weight & Variable-Loop Support: modal_ephemeral.js and ephemeral_vllm.py alias inkling-2-mini, inkling-2-varloop (thinkingmachines/TML-d24-varloop-research with
 --loop-passes 1..5), and qwen3.8-27b, auto-selecting 1xb200 (64 GiB RAM, native NVFP4+MXFP8 weights in vLLM rather than loop-fragile GGUFs), logit-banning native <tool_call> tokens, and supporting hot-loaded
  --lora adapters + optional xgrammar guided_regex.
    · Local llama.cpp + Architect $\rightarrow$ Executor Handoff (/model): Added llamacpp provider (http://127.0.0.1:8080/v1, default ggml-org/Inkling-2-Mini-GGUF:IQ4_NL) and /model pair <architect> 
 <executor> in BaffleRouter so Inkling-2-Mini can run Turn-0 deep diagnosis/planning and hand off follow-up tool turns to Qwen3.8-27B.

 2. **Layer 2 baffle forge Dataset, Verifier-GRPO & Modal Trainer (src/forge/*, baffle_modal/forge_trainer.py):**
    · src/forge/verifier.js: Deterministic rollout scorer (+0.40 envelope/schema, +0.30 @NAME payload discipline, +0.30 byte-exact unique replace, +0.10 @vault:*/@sym:* preservation, -1.00 tool-token bleed or
  raw secret leak).
    · src/forge/dataset.js: Harvests sentinel-safe ~/.baffle/sessions/*/transcript.jsonl trajectories into sft_trajectories.jsonl and generates 5-way contrastive dpo_pairs.jsonl—explicitly including
 hesitant-prose-no-op negatives to cure Inkling-2-Mini's tendency to over-analyze in prose instead of emitting bf_ops.
    · src/forge/eval.js: Runs controlled A0 (raw) vs A1 (guards + SWA anchor + retry) benchmarks tracking protocolPassAt1, actionEagerness, uniqueReplaceHitRate, sentinelPreservationRate, and thinking token
 compression.
    · baffle_modal/forge_trainer.py: Ephemeral 1×B200 SFT + DPO trainer applying Thinking Machines' *LoRA Without Regret* recipe (rank 32 across all attention + MoE gate/up/down projections across all 24
 layers) and saving directly to /cache/loras/<name> on baffle-hf-cache.

 ---

 Quick Commands to Use Now

 ─── bash ───
 # 1. Inspect sovereign model profiles (Inkling-2-Mini, varloop, Qwen3.8-27B, DeepSeek-V4.1)
 node ./baffle/bin/baffle.js forge profiles

 # 2. Synthesize sentinel-safe SFT + 5-way DPO dataset from your local sessions
 node ./baffle/bin/baffle.js forge dataset

 # 3. Launch baffle locked strictly to sovereign inference (blocks all 3rd-party cloud APIs)
 #    Option A: E2EE Modal 1xB200 running native NVFP4+MXFP8 Inkling-2-Mini
 node ./baffle/bin/baffle.js --sovereign --modal 1xb200 -m inkling-2-mini

 #    Option B: 100% offline local llama.cpp server (http://127.0.0.1:8080/v1)
 node ./baffle/bin/baffle.js --sovereign --provider llamacpp

 # 4. Inside the REPL: pair Inkling-2-Mini (Architect) -> Qwen3.8-27B (Executor), or run ablation eval
 #    /model pair ollama:inkling-2-mini ollama:qwen3.8-27b
 #    /forge eval A1

 # 5. Train a custom bf_ops LoRA adapter on Modal 1xB200 and hot-load it:
 #    modal run baffle/baffle_modal/forge_trainer.py --sft-file ~/.baffle/forge_data/sft_trajectories.jsonl --dpo-file ~/.baffle/forge_data/dpo_pairs.jsonl
 #    /modal spawn 1xb200 inkling-2-mini inkling2_26b_bf_ops_v1
   · artifact #1 (bash, 20 lines) — ctrl+a to save or copy