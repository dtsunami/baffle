# Phone Unlock & Native iOS Build Runbook — Mac mini + iPhone

Status: **Implemented, tests green, 1-command Xcode staging ready (`npm run ios:stage`).**

Phone unlock lets you unlock `vault.enc` from your iPhone with **Face ID / Touch ID / device passcode** instead of typing the passphrase. The passphrase is sealed in hardware via the iPhone Secure Enclave and encrypted to a one-time rig challenge key (`P-256 ECDH + HKDF-SHA256 + AES-256-GCM`); it is never sent in plaintext, never written to `transcript.jsonl`, and never shown to the LLM.

> **Note — Two ways to install on iPhone:**
> - **Option A — Native iOS App (Face ID / Touch ID Secure Enclave):** Compile once via Xcode on your Mac mini using your free Apple ID (no $99 developer account needed). Instructions below.
> - **Option B — Zero-Compile Offline PWA (`node ./bin/baffle.js --pocket`):** Scan the terminal QR in iPhone Safari → *Share → Add to Home Screen* (uses typed passphrase fallback instead of Face ID).

---

## Prerequisites (Native iOS App)

- **Mac mini:** Node 22+ (`node --version`), dependencies installed (`npm install`), and **Xcode** installed from the Mac App Store (open Xcode once to accept the license & install the iOS platform SDK if prompted).
- **iPhone:** USB-C / Lightning cable connected to the Mac mini, same Wi-Fi/LAN as the Mac mini, and **Developer Mode** enabled on the iPhone (*Settings → Privacy & Security → Developer Mode → On*).

---

## Step 1 — Stage the iOS Bundle & Generate the Xcode Project

From `baffle/`:

```bash
cd /Users/dfstar/davi/baffle
npm run ios:stage -- --bundle-id com.yourname.bafflepocket
```

*(Replace `com.yourname.bafflepocket` with any unique reverse-DNS string — free Apple ID signing requires a globally unique Bundle ID.)*

This stages `ios/PocketBundle/` (`index.html`, `pocket.js`, `pocket.css`, and all `/shared/*` pure-JS DSSS/Fountain/TOTP/P-256/jsQR ES modules) and generates `ios/BafflePocket.xcodeproj` wired to `ios/BafflePocketApp.swift` and `ios/Info.plist` (Camera, Microphone, Face ID, and LAN networking permissions).

---

## Step 2 — Sign & Install onto Your iPhone in Xcode

```bash
open ios/BafflePocket.xcodeproj
```

1. In Xcode's left navigator, click the top **`BafflePocket`** project icon → select the **`BafflePocket`** target → open the **Signing & Capabilities** tab.
2. Check **Automatically manage signing** and select your **Team** (if none is listed, click *Add an Account…* and sign in with your regular Apple ID — free Personal Team).
3. Plug in and unlock your iPhone (tap **Trust This Computer** on the iPhone if prompted), then select **your iPhone** in Xcode's top device dropdown (instead of an iOS Simulator).
4. Press **⌘R** (Product → Run) to compile and install **Baffle Pocket** onto the iPhone.
5. **First-run free Apple ID trust on iPhone:** If iOS says *"Untrusted Developer"* on first launch, open iPhone **Settings → General → VPN & Device Management → Developer App → \<Your Apple ID\> → Trust**. Then launch **Baffle Pocket**.

*(Note: Free Apple ID personal-team signatures expire after 7 days; just plug in and press **⌘R** in Xcode to refresh without losing your vault data.)*

---

## Step 3 — Initialize the Mac mini Vault & Enroll Face ID (One-Time)

1. **On the Mac mini** (if `~/.baffle/vault.enc` doesn't exist yet):
   ```bash
   node ./bin/baffle.js
   ```
   Inside the Baffle REPL:
   ```text
   /vault unlock <your-passphrase>
   /vault set smoke/test hello-baffle
   /vault lock
   ```
2. **On the iPhone:**
   - Open **Baffle Pocket → Vault** tab.
   - Enter the exact same `<your-passphrase>` → tap **Unlock** (approving the Face ID / passcode prompt). This seals the passphrase into the iPhone's hardware Secure Enclave (`kSecAttrTokenIDSecureEnclave`).
   - A **Face ID** button now appears whenever the Pocket vault is locked.

---

## Step 4 — Smoke Test: Terminal QR Phone Unlock

On the Mac mini inside `node ./bin/baffle.js`:

```text
/vault unlock phone
```

1. A high-contrast QR code prints in the terminal (**10-second single-use TTL** — re-run `/vault unlock phone` if it expires).
2. On the iPhone: **Baffle Pocket → Vault → 📷 Scan Unlock QR** → point at the terminal QR.
3. Confirm Face ID → the Mac mini terminal prints:
   `✓ Phone-unlocked argon2id vault (... reveal/admin until <time>)`.

---

## Step 5 — Smoke Test: Web Workbench (`agent.html`) Phone Unlock

Bind `--host 0.0.0.0` so your iPhone on the same Wi-Fi LAN can reach the workbench's one-time unlock endpoint (ephemeral 256-bit Web GUI key authentication stays active automatically):

```bash
node ./bin/baffle.js --web --host 0.0.0.0 --open
```

1. Click **📱 Unlock** in the top header of `agent.html`.
2. Scan the QR code with **Baffle Pocket → Vault → 📷 Scan Unlock QR** and confirm Face ID.
3. The **👁 reveal** pill activates with a 10-minute countdown; `/vault lock` clears it immediately.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| *Untrusted Developer* on iPhone | iPhone *Settings → General → VPN & Device Management → Trust* your Apple ID. |
| *Developer Mode Required* (iOS 16+) | iPhone *Settings → Privacy & Security → Developer Mode → On* (reboots once). |
| *Bundle Identifier is not available* in Xcode | Change **Bundle Identifier** under *Signing & Capabilities* to `com.<your-handle>.bafflepocket`. |
| QR expires before scan | Re-run `/vault unlock phone` or click **📱 Unlock** again (10s TTL by design). |
| Web GUI QR scan says *Load failed / timed out* | Make sure `baffle --web` was launched with `--host 0.0.0.0` and Mac + iPhone are on the same Wi-Fi subnet. |
| Wrong passphrase sealed in Face ID | Open *Vault* tab → type the new passphrase → tap *Unlock* (overwrites the Secure Enclave ciphertext). |