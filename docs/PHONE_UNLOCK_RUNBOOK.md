# Phone Unlock Runbook — Mac mini + iPhone

Status: **Implemented, tests green (29/29), native iOS app build pending on Mac mini.**

Phone unlock lets you unlock `vault.enc` from your iPhone with Face ID / Touch ID / device passcode instead of typing the passphrase. The passphrase is sealed to a one-time rig key (P-256 ECDH + HKDF-SHA256 + AES-256-GCM) and never sent in plaintext, never written to `transcript.jsonl`, and never shown to the LLM.

## How it works

1. Rig creates a one-time challenge (ephemeral P-256 keypair, **10-second TTL**).
2. Phone scans the QR, authenticates (Face ID / Touch ID / passcode in the native app; typed passphrase in the PWA fallback).
3. Phone seals the passphrase to the rig public key and POSTs the envelope.
4. Rig decrypts in RAM, calls `Vault.unlock()`, zeroes the buffer, and grants a **10-minute reveal/admin window**.

States: **Locked** (redacted) → **Unlocked** (redacted by default) → **Reveal/Admin** (unredacted, timed). `/vault lock` or window expiry re-redacts immediately.

## Prerequisites

- Node 22+ on the Mac mini: `node --version`
- Repo cloned and dependencies installed: `npm install`
- Xcode (free, from the Mac App Store) — only needed for the native iOS app build.
- iPhone with Face ID / Touch ID and the vault passphrase memorized.
- Mac mini and iPhone on the same Wi-Fi/LAN for the first unlock (Pocket server is LAN-only).

## Step 1 — Verify the code on the Mac mini

```bash
cd ~/baffle   # or wherever you cloned it
node --version          # >= 22
npm install
npx vitest run test/phone-unlock.test.js test/vault.test.js test/monitor-server.test.js test/gaps-2-to-6.test.js
```

Expected: **29 passed**.

## Step 2 — Initialize the vault (first time only)

```bash
node ./bin/baffle.js
```

In the TUI:

```text
/vault unlock <your-passphrase>     # creates vault.enc on first run
/vault set sip/password <secret>   # optional smoke entry
/vault list
```

## Step 3 — Build the native iOS app (one-time)

There is no `.xcodeproj` in the repo yet — create it once:

1. Open Xcode → **File → New → Project → iOS → App**.
2. Product name: `BafflePocket`, Interface: **SwiftUI**, Language: **Swift**, Storage: **None**.
3. Add `ios/BafflePocketApp.swift` to the target (drag into the project navigator, check the app target).
4. Add the Pocket bundle: drag `src/ui/pocket/` into the project as a **folder reference** (blue folder, not group) named `pocket` — the Swift code loads `Bundle.main.url(forResource: "index", withExtension: "html", subdirectory: "pocket")`.
5. Signing: select your Apple ID under **Signing & Capabilities** (free personal team, no $99 account needed). Bundle ID: `com.yourname.bafflepocket`.
6. Plug in the iPhone, select it as the run destination, press **⌘R**.

If the build fails on a missing resource, double-check the `pocket` folder reference and that `index.html`, `pocket.js`, `pocket.css`, `sw.js`, `manifest.json`, and `icon.svg` are inside it.

## Step 4 — Enroll the passphrase in the app (one-time)

1. Open **Baffle Pocket** on the iPhone → **Vault** tab.
2. Enter the vault passphrase → **Unlock**. This seals the passphrase into the Secure Enclave (Face ID / Touch ID / passcode protected).
3. Tap **Face ID** to confirm the sealed unwrap works. The button only appears when a sealed passphrase exists.

## Step 5 — Smoke test: TUI phone unlock

On the Mac mini:

```bash
node ./bin/baffle.js
```

```text
/vault unlock phone
```

1. A QR code prints in the TUI (10-second window — run it again if it expires).
2. On the iPhone: **Baffle Pocket → Vault → 📷 Scan Unlock QR**.
3. Face ID / Touch ID / passcode prompt → tap to confirm.
4. TUI prints: `✓ Phone-unlocked ... reveal/admin until <time>`.

Verify:

```text
/vault list
```

## Step 6 — Smoke test: GUI phone unlock

```bash
node ./bin/baffle.js --web --open
```

1. Click **📱 Unlock** in the header of `agent.html`.
2. Scan the QR with the iPhone (same as Step 5).
3. The **👁 reveal** pill appears with a countdown. While active, `/api/agent/state` hydrates unredacted and `/api/vault/secrets?reveal=1` returns values.
4. After 10 minutes (or `/vault lock`), the pill disappears and views re-redact.

## Step 7 — Smoke test: previous sessions + admin gate

With a reveal window active:

```bash
# Previous-session transcript (hydrated via keymap.enc in RAM only)
curl -s -H "Authorization: Bearer <web-key>" "http://127.0.0.1:45960/api/sessions/<id>/transcript?reveal=1"
```

Admin actions (backup export/import, DDNS) return **403** without an admin grant and succeed during the window.

## Troubleshooting

| Symptom | Fix |
|---|---|
| QR expires before scan | Re-run `/vault unlock phone` or click 📱 Unlock again (10s TTL by design). |
| Face ID button missing | Enroll first: Vault tab → enter passphrase → Unlock. |
| Camera blocked | Open Pocket over HTTPS (install the Root CA from `baffle --pocket` QR [2], then trust it in Settings → General → About → Certificate Trust Settings). |
| `Challenge not found or expired` | The challenge was consumed or expired — start a new one. |
| Wrong passphrase sealed | Re-enroll: Vault tab → enter correct passphrase → Unlock (re-seals). |
| PWA fallback only | Without the native app, the phone prompts for the typed passphrase — still sealed to the rig, just not biometric. |

## Security notes

- Challenges are single-use and expire in 10 seconds; expired/replayed submissions are rejected with a uniform error.
- The passphrase never appears in `transcript.jsonl`, logs, or LLM context. Hydration happens only in RAM at execution time.
- Reveal/admin windows are server-side timers (default 10 minutes); `/vault lock` clears them immediately.
- Apple Watch tap-tap is a macOS OS feature with no app API — it unlocks the Mac login only; the vault still needs the phone (or passphrase) step.

## Files

| File | Role |
|---|---|
| `src/vault/phone_unlock.js` | Broker, P-256 seal/open, QR payload, reveal/admin grants |
| `src/server/monitor_server.js` | `/api/vault/phone-unlock/*`, reveal-gated secrets/transcripts, admin-gated backup/DDNS |
| `src/server/pocket_server.js` | Pocket-side challenge status/submit, `/shared/phone_unlock.js` |
| `src/ui/commands/vault_posture.js` | `/vault unlock phone` |
| `src/ui/pocket/pocket.js` + `index.html` | Scan Unlock QR card, sealed submit |
| `agent.html` | 📱 Unlock button, QR modal, reveal countdown |
| `ios/BafflePocketApp.swift` | Secure Enclave shell, `.deviceOwnerAuthentication` (Face ID / Touch ID / passcode) |
| `test/phone-unlock.test.js` | Seal/open, expiry/replay, QR round-trip, vault unlock + grants, monitor gating |
