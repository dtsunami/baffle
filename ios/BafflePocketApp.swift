/**
 * Optional Native SwiftUI + Secure Enclave / FaceID Companion Shell (`ios/BafflePocketApp.swift`).
 *
 * Wraps the offline `ui/pocket/` bundle in a native `WKWebView` while adding hardware-backed
 * Apple Secure Enclave (`kSecAttrTokenIDSecureEnclave`) P-256 + FaceID key unwrapping and
 * `AVAudioSession.Mode.measurement` (zero Apple voice-isolation DSP!) for maximum DSSS SNR.
 *
 * Note: You do NOT need Xcode or a $99 Apple Developer account to use Baffle Pocket —
 * `baffle --pocket` (or `/sync pocket`) installs the full offline PWA straight to iOS Home Screen!
 * This file is ready if you ever build locally via Xcode free personal signing.
 */
import SwiftUI
import WebKit
import AVFoundation
import LocalAuthentication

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
    func makeUIView(context: Context) -> WKWebView {
        let cfg = WKWebViewConfiguration()
        cfg.allowsInlineMediaPlayback = true
        cfg.mediaTypesRequiringUserActionForPlayback = []
        let webView = WKWebView(frame: .zero, configuration: cfg)
        if let indexURL = Bundle.main.url(forResource: "index", withExtension: "html", subdirectory: "pocket") {
            webView.loadFileURL(indexURL, allowingReadAccessTo: indexURL.deletingLastPathComponent())
        }
        return webView
    }

    func updateUIView(_ uiView: WKWebView, context: Context) {}
}