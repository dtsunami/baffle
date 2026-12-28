// Optional Native SwiftUI + Secure Enclave / FaceID Companion Shell (`ios/BafflePocketApp.swift`).
//
// Wraps the offline `PocketBundle/` (`src/ui/pocket/` + `/shared/...`) in a native `WKWebView` served
// over an in-process `127.0.0.1` loopback socket (`window.isSecureContext === true` for WebCrypto,
// IndexedDB persistence, ES modules, Camera QR, and Raw Mic) while adding:
//   1. Hardware-backed Apple Secure Enclave (`kSecAttrTokenIDSecureEnclave`) ECDSA/ECIES P-256 +
//      Face ID / Touch ID / device passcode (`LAContext` + `.deviceOwnerAuthentication`) vault passphrase sealing & unwrapping via
//      `window.webkit.messageHandlers.baffleSecureEnclave`.
//   2. `AVAudioSession.Mode.measurement` (zero Apple Voice Isolation / AGC / high-pass DSP!) for
//      maximum DSSS / CSS acoustic spread-spectrum SNR.
//
// Quick build on macOS:
//   cd baffle && npm run ios:stage && open ios/BafflePocket.xcodeproj
import SwiftUI
import UIKit
import WebKit
import AVFoundation
import LocalAuthentication
import Network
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

        #if targetEnvironment(simulator)
        let attrs: [String: Any] = [
            kSecAttrKeyType as String: kSecAttrKeyTypeECSECPrimeRandom,
            kSecAttrKeySizeInBits as String: 256,
            kSecPrivateKeyAttrs as String: [
                kSecAttrIsPermanent as String: true,
                kSecAttrApplicationTag as String: keyTag,
            ],
        ]
        #else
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
        #endif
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

/// Ephemeral in-process `127.0.0.1` HTTP static server for `PocketBundle/`.
/// Gives `WKWebView` a persistent Potentially Trustworthy Origin (`http://127.0.0.1:45958`)
/// so `window.isSecureContext`, WebCrypto (`crypto.subtle`), `IndexedDB`, ES Modules (`/shared/*`),
/// Camera QR, and Raw Mic work 100% offline with Airplane Mode ON!
final class PocketLoopbackServer {
    static let shared = PocketLoopbackServer()
    private let queue = DispatchQueue(label: "sovereign.baffle.pocket.loopback")
    private var listener: NWListener?
    private(set) var port: UInt16 = 0
    private var readyCallbacks: [(URL) -> Void] = []

    private var bundleRoot: URL? {
        if let base = Bundle.main.resourceURL {
            for folder in ["PocketBundle", "pocket"] {
                let dir = base.appendingPathComponent(folder)
                if FileManager.default.fileExists(atPath: dir.appendingPathComponent("index.html").path) {
                    return dir
                }
            }
            if FileManager.default.fileExists(atPath: base.appendingPathComponent("index.html").path) {
                return base
            }
        }
        return nil
    }

    func ensureStarted(completion: @escaping (URL) -> Void) {
        queue.async {
            if self.port != 0, let url = URL(string: "http://127.0.0.1:\(self.port)/index.html") {
                DispatchQueue.main.async { completion(url) }
                return
            }
            self.readyCallbacks.append(completion)
            if self.listener != nil { return }
            self.startListener(preferredPort: 45958)
        }
    }

    private func startListener(preferredPort: UInt16) {
        let params = NWParameters.tcp
        params.allowLocalEndpointReuse = true
        if let nwPort = NWEndpoint.Port(rawValue: preferredPort) {
            params.requiredLocalEndpoint = .hostPort(host: "127.0.0.1", port: nwPort)
        }
        guard let l = try? NWListener(using: params) else {
            if preferredPort != 0 { startListener(preferredPort: 0) }
            return
        }
        self.listener = l
        l.newConnectionHandler = { [weak self] conn in
            self?.handleConnection(conn)
        }
        l.stateUpdateHandler = { [weak self] state in
            guard let self = self else { return }
            switch state {
            case .ready:
                if let actualPort = l.port?.rawValue {
                    self.port = actualPort
                    let url = URL(string: "http://127.0.0.1:\(actualPort)/index.html")!
                    let cbs = self.readyCallbacks
                    self.readyCallbacks.removeAll()
                    DispatchQueue.main.async { cbs.forEach { $0(url) } }
                }
            case .failed:
                l.cancel()
                self.listener = nil
                if preferredPort != 0 {
                    self.startListener(preferredPort: 0)
                }
            default:
                break
            }
        }
        l.start(queue: queue)
    }

    private func handleConnection(_ conn: NWConnection) {
        conn.start(queue: queue)
        conn.receive(minimumIncompleteLength: 1, maximumLength: 65536) { [weak self] data, _, _, _ in
            guard let self = self,
                  let data = data,
                  let reqText = String(data: data, encoding: .utf8),
                  let firstLine = reqText.split(separator: "\r\n", maxSplits: 1).first else {
                conn.cancel()
                return
            }
            let parts = firstLine.split(separator: " ")
            let rawTarget = parts.count >= 2 ? String(parts[1]) : "/"
            let pathname = rawTarget.split(separator: "?", maxSplits: 1).first.map(String.init) ?? "/"

            if pathname.hasPrefix("/api/") {
                let body = Data("{\"ok\":true,\"native\":true}".utf8)
                self.sendResponse(conn, status: "200 OK", mime: "application/json; charset=utf-8", body: body)
                return
            }

            guard let root = self.bundleRoot else {
                self.sendResponse(conn, status: "500 Internal Server Error", mime: "text/plain; charset=utf-8", body: Data("PocketBundle missing".utf8))
                return
            }

            let rel = pathname == "/" ? "index.html" : String(pathname.drop(while: { $0 == "/" }))
            let rootStd = root.standardizedFileURL
            let target = rootStd.appendingPathComponent(rel).standardizedFileURL
            guard target.path.hasPrefix(rootStd.path + "/") || target.path == rootStd.path,
                  let fileBytes = try? Data(contentsOf: target) else {
                self.sendResponse(conn, status: "404 Not Found", mime: "text/plain; charset=utf-8", body: Data("Not Found".utf8))
                return
            }

            let mime: String
            switch target.pathExtension.lowercased() {
            case "html": mime = "text/html; charset=utf-8"
            case "js", "mjs": mime = "text/javascript; charset=utf-8"
            case "css": mime = "text/css; charset=utf-8"
            case "svg": mime = "image/svg+xml"
            case "json": mime = "application/json; charset=utf-8"
            default: mime = "application/octet-stream"
            }
            self.sendResponse(conn, status: "200 OK", mime: mime, body: fileBytes)
        }
    }

    private func sendResponse(_ conn: NWConnection, status: String, mime: String, body: Data) {
        let header =
            "HTTP/1.1 \(status)\r\n" +
            "Content-Type: \(mime)\r\n" +
            "Content-Length: \(body.count)\r\n" +
            "Cache-Control: no-cache\r\n" +
            "Access-Control-Allow-Origin: *\r\n" +
            "Connection: close\r\n\r\n"
        var packet = Data(header.utf8)
        packet.append(body)
        conn.send(content: packet, completion: .contentProcessed { _ in
            conn.cancel()
        })
    }
}

/// Bridges `window.webkit.messageHandlers.baffleSecureEnclave.postMessage({ id, op, passphrase? })`
/// back to `window.__baffleSeResolve(id, payload)` inside the offline Pocket WebView.
final class SecureEnclaveBridgeCoordinator: NSObject, WKScriptMessageHandler, WKUIDelegate {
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

    @available(iOS 15.0, *)
    func webView(
        _ webView: WKWebView,
        requestMediaCapturePermissionFor origin: WKSecurityOrigin,
        initiatedByFrame frame: WKFrameInfo,
        type: WKMediaCaptureType,
        decisionHandler: @escaping (WKPermissionDecision) -> Void
    ) {
        if origin.host == "127.0.0.1" || origin.host == "localhost" {
            decisionHandler(.grant)
        } else {
            decisionHandler(.prompt)
        }
    }

    func webView(
        _ webView: WKWebView,
        runJavaScriptAlertPanelWithMessage message: String,
        initiatedByFrame frame: WKFrameInfo,
        completionHandler: @escaping () -> Void
    ) {
        guard let scene = UIApplication.shared.connectedScenes.first as? UIWindowScene,
              let root = scene.windows.first(where: { $0.isKeyWindow })?.rootViewController else {
            completionHandler()
            return
        }
        let alert = UIAlertController(title: "Baffle Pocket", message: message, preferredStyle: .alert)
        alert.addAction(UIAlertAction(title: "OK", style: .default) { _ in completionHandler() })
        root.present(alert, animated: true)
    }

    func webView(
        _ webView: WKWebView,
        runJavaScriptTextInputPanelWithPrompt prompt: String,
        defaultText: String?,
        initiatedByFrame frame: WKFrameInfo,
        completionHandler: @escaping (String?) -> Void
    ) {
        guard let scene = UIApplication.shared.connectedScenes.first as? UIWindowScene,
              let root = scene.windows.first(where: { $0.isKeyWindow })?.rootViewController else {
            completionHandler(nil)
            return
        }
        let alert = UIAlertController(title: "Baffle Pocket", message: prompt, preferredStyle: .alert)
        alert.addTextField { tf in
            tf.text = defaultText
            tf.isSecureTextEntry = prompt.localizedCaseInsensitiveContains("passphrase")
        }
        alert.addAction(UIAlertAction(title: "Cancel", style: .cancel) { _ in completionHandler(nil) })
        alert.addAction(UIAlertAction(title: "OK", style: .default) { _ in
            completionHandler(alert.textFields?.first?.text)
        })
        root.present(alert, animated: true)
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

    /// Put iPhone microphone into `.measurement` mode off the main thread so iOS disables AGC/Voice Isolation without stalling UI boot.
    private func configureRawMeasurementAudio() {
        DispatchQueue.global(qos: .userInitiated).async {
            let session = AVAudioSession.sharedInstance()
            try? session.setCategory(.playAndRecord, mode: .measurement, options: [.defaultToSpeaker, .allowBluetooth])
            try? session.setPreferredSampleRate(16_000)
            try? session.setActive(true)
        }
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
        webView.uiDelegate = context.coordinator
        webView.isOpaque = false
        webView.backgroundColor = UIColor(red: 7/255, green: 11/255, blue: 16/255, alpha: 1)
        context.coordinator.webView = webView

        PocketLoopbackServer.shared.ensureStarted { indexURL in
            webView.load(URLRequest(url: indexURL))
        }
        return webView
    }

    func updateUIView(_ uiView: WKWebView, context: Context) {}
}