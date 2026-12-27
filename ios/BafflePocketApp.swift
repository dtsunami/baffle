/**
 * Optional Native SwiftUI + Secure Enclave / FaceID Companion Shell (`ios/BafflePocketApp.swift`).
 *
 * Wraps the offline `ui/pocket/` bundle in a native `WKWebView` while adding:
 *   1. Hardware-backed Apple Secure Enclave (`kSecAttrTokenIDSecureEnclave`) ECDSA/ECIES P-256 +
 *      Face ID / Touch ID / device passcode (`LAContext` + `.deviceOwnerAuthentication`) vault passphrase sealing & unwrapping via
 *      `window.webkit.messageHandlers.baffleSecureEnclave`.
 *   2. `AVAudioSession.Mode.measurement` (zero Apple Voice Isolation / AGC / high-pass DSP!) for
 *      maximum DSSS / CSS acoustic spread-spectrum SNR.
 *
 * Note: You do NOT need Xcode or a $99 Apple Developer account to use Baffle Pocket —
 * `baffle --pocket` (or `/sync pocket`) installs the full offline PWA straight to iOS Home Screen!
 * This file is ready if you build locally via Xcode free personal signing.
 */
import SwiftUI
import WebKit
import AVFoundation
import LocalAuthentication
import Security

enum SecureEnclaveError: LocalizedError {
    case unavailable(String)
    case cryptoFailed(String)

    var errorDescription: String? {
        switch self {
        case .unavailable(let msg), .cryptoFailed(let msg):
            return msg
        }
    }
}

/// Hardware-bound P-256 Secure Enclave key manager (`eciesEncryptionCofactorVariableIVX963SHA256AESGCM`).
/// Private key material never leaves the Secure Enclave silicon and requires live FaceID/TouchID.
final class PocketSecureEnclaveVault {
    static let shared = PocketSecureEnclaveVault()
    private let keyTag = "sovereign.baffle.pocket.se.v1".data(using: .utf8)!
    private let blobDefaultsKey = "baffle.pocket.se.sealedPassphrase"
    private let cipherAlg: SecKeyAlgorithm = .eciesEncryptionCofactorVariableIVX963SHA256AESGCM

    func hasSealedPassphrase() -> Bool {
        UserDefaults.standard.data(forKey: blobDefaultsKey) != nil
    }

    private func loadOrCreatePrivateKey(context: LAContext) throws -> SecKey {
        let query: [String: Any] = [
            kSecClass as String: kSecClassKey,
            kSecAttrApplicationTag as String: keyTag,
            kSecAttrKeyType as String: kSecAttrKeyTypeECSECPrimeRandom,
            kSecReturnRef as String: true,
            kSecUseAuthenticationContext as String: context,
        ]
        var item: CFTypeRef?
        let status = SecItemCopyMatching(query as CFDictionary, &item)
        if status == errSecSuccess, let existing = item {
            return (existing as! SecKey)
        }

        var accessErr: Unmanaged<CFError>?
        guard let access = SecAccessControlCreateWithFlags(
            kCFAllocatorDefault,
            kSecAttrAccessibleWhenUnlockedThisDeviceOnly,
            [.privateKeyUsage, .userPresence],
            &accessErr
        ) else {
            throw SecureEnclaveError.unavailable(
                accessErr?.takeRetainedValue().localizedDescription ?? "Failed to create Secure Enclave ACL"
            )
        }

        let attrs: [String: Any] = [
            kSecAttrKeyType as String: kSecAttrKeyTypeECSECPrimeRandom,
            kSecAttrKeySizeInBits as String: 256,
            kSecAttrTokenID as String: kSecAttrTokenIDSecureEnclave,
            kSecUseAuthenticationContext as String: context,
            kSecPrivateKeyAttrs as String: [
                kSecAttrIsPermanent as String: true,
                kSecAttrApplicationTag as String: keyTag,
                kSecAttrAccessControl as String: access,
            ],
        ]
        var createErr: Unmanaged<CFError>?
        guard let privKey = SecKeyCreateRandomKey(attrs as CFDictionary, &createErr) else {
            throw SecureEnclaveError.unavailable(
                createErr?.takeRetainedValue().localizedDescription ?? "Secure Enclave unavailable on this device"
            )
        }
        return privKey
    }

    func sealPassphrase(_ passphrase: String) throws {
        let ctx = LAContext()
        ctx.localizedReason = "Bind Baffle Pocket Vault key to Face ID Secure Enclave"
        let privKey = try loadOrCreatePrivateKey(context: ctx)
        guard let pubKey = SecKeyCopyPublicKey(privKey),
              SecKeyIsAlgorithmSupported(pubKey, .encrypt, cipherAlg) else {
            throw SecureEnclaveError.cryptoFailed("Secure Enclave public key does not support ECIES-AES-GCM")
        }
        var encErr: Unmanaged<CFError>?
        guard let ct = SecKeyCreateEncryptedData(
            pubKey,
            cipherAlg,
            Data(passphrase.utf8) as CFData,
            &encErr
        ) as Data? else {
            throw SecureEnclaveError.cryptoFailed(
                encErr?.takeRetainedValue().localizedDescription ?? "Secure Enclave seal failed"
            )
        }
        UserDefaults.standard.set(ct, forKey: blobDefaultsKey)
    }

    func unwrapPassphrase(completion: @escaping (Result<String, Error>) -> Void) {
        guard let ct = UserDefaults.standard.data(forKey: blobDefaultsKey) else {
            completion(.failure(SecureEnclaveError.unavailable("No passphrase sealed in Secure Enclave yet")))
            return
        }
        let ctx = LAContext()
        ctx.localizedReason = "Unlock Baffle Pocket Vault"
        ctx.evaluatePolicy(.deviceOwnerAuthentication, localizedReason: ctx.localizedReason) { ok, authErr in
            if !ok {
                completion(.failure(authErr ?? SecureEnclaveError.unavailable("Face ID authentication cancelled")))
                return
            }
            do {
                let privKey = try self.loadOrCreatePrivateKey(context: ctx)
                var decErr: Unmanaged<CFError>?
                guard let pt = SecKeyCreateDecryptedData(
                    privKey,
                    self.cipherAlg,
                    ct as CFData,
                    &decErr
                ) as Data?,
                let pass = String(data: pt, encoding: .utf8) else {
                    throw SecureEnclaveError.cryptoFailed(
                        decErr?.takeRetainedValue().localizedDescription ?? "Secure Enclave decrypt failed"
                    )
                }
                completion(.success(pass))
            } catch {
                completion(.failure(error))
            }
        }
    }

    func wipe() {
        UserDefaults.standard.removeObject(forKey: blobDefaultsKey)
        let query: [String: Any] = [
            kSecClass as String: kSecClassKey,
            kSecAttrApplicationTag as String: keyTag,
        ]
        SecItemDelete(query as CFDictionary)
    }
}

/// Bridges `window.webkit.messageHandlers.baffleSecureEnclave.postMessage({ id, op, passphrase? })`
/// back to `window.__baffleSeResolve(id, payload)` inside the offline Pocket WebView.
final class SecureEnclaveBridgeCoordinator: NSObject, WKScriptMessageHandler {
    weak var webView: WKWebView?

    func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage) {
        guard message.name == "baffleSecureEnclave",
              let body = message.body as? [String: Any],
              let reqId = body["id"] as? String,
              let op = body["op"] as? String else { return }

        switch op {
        case "status":
            reply(reqId, ["ok": true, "enrolled": PocketSecureEnclaveVault.shared.hasSealedPassphrase()])
        case "seal":
            guard let pass = body["passphrase"] as? String, !pass.isEmpty else {
                reply(reqId, ["ok": false, "error": "Missing passphrase"])
                return
            }
            do {
                try PocketSecureEnclaveVault.shared.sealPassphrase(pass)
                reply(reqId, ["ok": true, "enrolled": true])
            } catch {
                reply(reqId, ["ok": false, "error": error.localizedDescription])
            }
        case "unwrap":
            PocketSecureEnclaveVault.shared.unwrapPassphrase { res in
                switch res {
                case .success(let pass):
                    self.reply(reqId, ["ok": true, "passphrase": pass])
                case .failure(let err):
                    self.reply(reqId, ["ok": false, "error": err.localizedDescription])
                }
            }
        case "wipe":
            PocketSecureEnclaveVault.shared.wipe()
            reply(reqId, ["ok": true, "enrolled": false])
        default:
            reply(reqId, ["ok": false, "error": "Unknown Secure Enclave op: \(op)"])
        }
    }

    private func reply(_ reqId: String, _ payload: [String: Any]) {
        guard let data = try? JSONSerialization.data(withJSONObject: payload),
              let json = String(data: data, encoding: .utf8),
              let idData = try? JSONSerialization.data(withJSONObject: [reqId]),
              let idArr = String(data: idData, encoding: .utf8) else { return }
        DispatchQueue.main.async {
            self.webView?.evaluateJavaScript("window.__baffleSeResolve && window.__baffleSeResolve((\(idArr))[0], \(json));")
        }
    }
}

@main
struct BafflePocketApp: App {
    init() {
        configureRawMeasurementAudio()
    }

    var body: some Scene {
        WindowGroup {
            PocketWebContainer()
                .ignoresSafeArea()
                .preferredColorScheme(.dark)
        }
    }

    /// Put iPhone microphone into `.measurement` mode so iOS disables AGC, Voice Isolation, and high-pass filtering!
    private func configureRawMeasurementAudio() {
        let session = AVAudioSession.sharedInstance()
        try? session.setCategory(.playAndRecord, mode: .measurement, options: [.defaultToSpeaker, .allowBluetooth])
        try? session.setPreferredSampleRate(16_000)
        try? session.setActive(true)
    }
}

struct PocketWebContainer: UIViewRepresentable {
    func makeCoordinator() -> SecureEnclaveBridgeCoordinator {
        SecureEnclaveBridgeCoordinator()
    }

    func makeUIView(context: Context) -> WKWebView {
        let cfg = WKWebViewConfiguration()
        cfg.allowsInlineMediaPlayback = true
        cfg.mediaTypesRequiringUserActionForPlayback = []
        cfg.userContentController.add(context.coordinator, name: "baffleSecureEnclave")
        let webView = WKWebView(frame: .zero, configuration: cfg)
        context.coordinator.webView = webView
        if let indexURL = Bundle.main.url(forResource: "index", withExtension: "html", subdirectory: "pocket") {
            webView.loadFileURL(indexURL, allowingReadAccessTo: indexURL.deletingLastPathComponent())
        }
        return webView
    }

    func updateUIView(_ uiView: WKWebView, context: Context) {}
}