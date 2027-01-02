#!/usr/bin/env node
/**
 * Stage self-contained web assets (`ios/PocketBundle/`) and Xcode project (`ios/BafflePocket.xcodeproj`)
 * for the native iPhone Secure Enclave companion app (`ios/BafflePocketApp.swift`).
 *
 * Usage:
 *   node ./scripts/stage-ios-pocket.js [--bundle-id com.yourname.bafflepocket]
 */
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(HERE, '..');
const POCKET_SRC = path.join(REPO_ROOT, 'src', 'ui', 'pocket');
const MODEM_DIR = path.join(REPO_ROOT, 'src', 'channels', 'modem');
const IOS_DIR = path.join(REPO_ROOT, 'ios');
const OUT_BUNDLE = path.join(IOS_DIR, 'PocketBundle');
const OUT_SHARED = path.join(OUT_BUNDLE, 'shared');
const XCODEPROJ_DIR = path.join(IOS_DIR, 'BafflePocket.xcodeproj');
const requireCjs = createRequire(import.meta.url);

let bundleId = process.env.BAFFLE_IOS_BUNDLE_ID || 'com.local.bafflepocket';
for (let i = 2; i < process.argv.length; i++) {
  if (process.argv[i] === '--bundle-id' && process.argv[i + 1]) {
    bundleId = process.argv[++i];
  }
}

function buildJsQrEsm() {
  const entry = requireCjs.resolve('jsqr');
  const umd = fs.readFileSync(entry, 'utf8');
  return (
    `// ESM wrapper around pure-JS jsQR for offline WKWebView QR scanning\n` +
    `const __cjs = { exports: {} };\n` +
    `(function(module, exports) {\n${umd}\n})(__cjs, __cjs.exports);\n` +
    `const jsQR = __cjs.exports.default || __cjs.exports;\n` +
    `export default jsQR;\n`
  );
}

function buildDspCrcEsm() {
  return (
    `export function crc16Ccitt(buf) {\n` +
    `  let crc = 0xffff;\n` +
    `  for (let i = 0; i < buf.length; i++) {\n` +
    `    crc ^= buf[i] << 8;\n` +
    `    for (let j = 0; j < 8; j++) crc = (crc & 0x8000) ? ((crc << 1) ^ 0x1021) & 0xffff : (crc << 1) & 0xffff;\n` +
    `  }\n` +
    `  return crc;\n` +
    `}\n`
  );
}

function buildBrowserPhoneUnlockEsm() {
  const raw = fs.readFileSync(path.join(REPO_ROOT, 'src', 'vault', 'phone_unlock.js'), 'utf8');
  return raw
    .replace(/import crypto from 'node:crypto';/, '')
    .replace(
      /export function generateP256Keypair[\s\S]*?export async function sealToP256PublicKeyBrowser/,
      'export async function sealToP256PublicKeyBrowser',
    )
    .replace(/export function sealToP256PublicKey[\s\S]*?export function openP256Sealed/, 'export function openP256Sealed')
    .replace(/export function openP256Sealed[\s\S]*?export class PhoneUnlockBroker/, 'export class PhoneUnlockBroker')
    .replace(/export class PhoneUnlockBroker[\s\S]*?export function buildUnlockQrPayload/, 'export function buildUnlockQrPayload')
    .replace(/export function startPhoneUnlock[\s\S]*$/, '');
}

function buildPbxproj(prodBundleId) {
  return `// !$*UTF8*$!
{
	archiveVersion = 1;
	classes = {
	};
	objectVersion = 56;
	objects = {

/* Begin PBXBuildFile section */
		BF0000010000000000000001 /* BafflePocketApp.swift in Sources */ = {isa = PBXBuildFile; fileRef = BF0000020000000000000001 /* BafflePocketApp.swift */; };
		BF0000010000000000000002 /* PocketBundle in Resources */ = {isa = PBXBuildFile; fileRef = BF0000020000000000000002 /* PocketBundle */; };
/* End PBXBuildFile section */

/* Begin PBXFileReference section */
		BF0000020000000000000001 /* BafflePocketApp.swift */ = {isa = PBXFileReference; lastKnownFileType = sourcecode.swift; path = BafflePocketApp.swift; sourceTree = "<group>"; };
		BF0000020000000000000002 /* PocketBundle */ = {isa = PBXFileReference; lastKnownFileType = folder; path = PocketBundle; sourceTree = "<group>"; };
		BF0000020000000000000003 /* Info.plist */ = {isa = PBXFileReference; lastKnownFileType = text.plist.xml; path = Info.plist; sourceTree = "<group>"; };
		BF0000020000000000000004 /* BafflePocket.app */ = {isa = PBXFileReference; explicitFileType = wrapper.application; includeInIndex = 0; path = BafflePocket.app; sourceTree = BUILT_PRODUCTS_DIR; };
/* End PBXFileReference section */

/* Begin PBXFrameworksBuildPhase section */
		BF0000030000000000000001 /* Frameworks */ = {
			isa = PBXFrameworksBuildPhase;
			buildActionMask = 2147483647;
			files = (
			);
			runOnlyForDeploymentPostprocessing = 0;
		};
/* End PBXFrameworksBuildPhase section */

/* Begin PBXGroup section */
		BF0000040000000000000001 = {
			isa = PBXGroup;
			children = (
				BF0000020000000000000001 /* BafflePocketApp.swift */,
				BF0000020000000000000003 /* Info.plist */,
				BF0000020000000000000002 /* PocketBundle */,
				BF0000040000000000000002 /* Products */,
			);
			sourceTree = "<group>";
		};
		BF0000040000000000000002 /* Products */ = {
			isa = PBXGroup;
			children = (
				BF0000020000000000000004 /* BafflePocket.app */,
			);
			name = Products;
			sourceTree = "<group>";
		};
/* End PBXGroup section */

/* Begin PBXNativeTarget section */
		BF0000050000000000000001 /* BafflePocket */ = {
			isa = PBXNativeTarget;
			buildConfigurationList = BF0000080000000000000002 /* Build configuration list for PBXNativeTarget "BafflePocket" */;
			buildPhases = (
				BF0000090000000000000001 /* Stage PocketBundle */,
				BF0000060000000000000001 /* Sources */,
				BF0000030000000000000001 /* Frameworks */,
				BF0000070000000000000001 /* Resources */,
			);
			buildRules = (
			);
			dependencies = (
			);
			name = BafflePocket;
			productName = BafflePocket;
			productReference = BF0000020000000000000004 /* BafflePocket.app */;
			productType = "com.apple.product-type.application";
		};
/* End PBXNativeTarget section */

/* Begin PBXProject section */
		BF00000A0000000000000001 /* Project object */ = {
			isa = PBXProject;
			attributes = {
				BuildIndependentTargetsInParallel = 1;
				LastSwiftUpdateCheck = 1600;
				LastUpgradeCheck = 1600;
				TargetAttributes = {
					BF0000050000000000000001 = {
						CreatedOnToolsVersion = 16.0;
					};
				};
			};
			buildConfigurationList = BF0000080000000000000001 /* Build configuration list for PBXProject "BafflePocket" */;
			compatibilityVersion = "Xcode 14.0";
			developmentRegion = en;
			hasScannedForEncodings = 0;
			knownRegions = (
				en,
				Base,
			);
			mainGroup = BF0000040000000000000001;
			productRefGroup = BF0000040000000000000002 /* Products */;
			projectDirPath = "";
			projectRoot = "";
			targets = (
				BF0000050000000000000001 /* BafflePocket */,
			);
		};
/* End PBXProject section */

/* Begin PBXResourcesBuildPhase section */
		BF0000070000000000000001 /* Resources */ = {
			isa = PBXResourcesBuildPhase;
			buildActionMask = 2147483647;
			files = (
				BF0000010000000000000002 /* PocketBundle in Resources */,
			);
			runOnlyForDeploymentPostprocessing = 0;
		};
/* End PBXResourcesBuildPhase section */

/* Begin PBXShellScriptBuildPhase section */
		BF0000090000000000000001 /* Stage PocketBundle */ = {
			isa = PBXShellScriptBuildPhase;
			alwaysOutOfDate = 1;
			buildActionMask = 2147483647;
			files = (
			);
			inputFileListPaths = (
			);
			inputPaths = (
			);
			name = "Stage PocketBundle";
			outputFileListPaths = (
			);
			outputPaths = (
			);
			runOnlyForDeploymentPostprocessing = 0;
			shellPath = /bin/sh;
			shellScript = "export PATH=\\"/opt/homebrew/bin:/usr/local/bin:$PATH\\"\\nif command -v node >/dev/null 2>&1; then\\n  node \\"$SRCROOT/../scripts/stage-ios-pocket.js\\" --skip-xcodeproj\\nelif [ ! -f \\"$SRCROOT/PocketBundle/index.html\\" ]; then\\n  echo \\"error: PocketBundle missing; run 'npm run ios:stage' in baffle/ first\\" >&2\\n  exit 1\\nfi\\n";
		};
/* End PBXShellScriptBuildPhase section */

/* Begin PBXSourcesBuildPhase section */
		BF0000060000000000000001 /* Sources */ = {
			isa = PBXSourcesBuildPhase;
			buildActionMask = 2147483647;
			files = (
				BF0000010000000000000001 /* BafflePocketApp.swift in Sources */,
			);
			runOnlyForDeploymentPostprocessing = 0;
		};
/* End PBXSourcesBuildPhase section */

/* Begin XCBuildConfiguration section */
		BF00000B0000000000000001 /* Debug */ = {
			isa = XCBuildConfiguration;
			buildSettings = {
				ALWAYS_SEARCH_USER_PATHS = NO;
				CLANG_ENABLE_MODULES = YES;
				CLANG_ENABLE_OBJC_ARC = YES;
				COPY_PHASE_STRIP = NO;
				DEBUG_INFORMATION_FORMAT = dwarf;
				ENABLE_STRICT_OBJC_MSGSEND = YES;
				ENABLE_TESTABILITY = YES;
				GCC_DYNAMIC_NO_PIC = NO;
				GCC_OPTIMIZATION_LEVEL = 0;
				GCC_PREPROCESSOR_DEFINITIONS = (
					"DEBUG=1",
					"$(inherited)",
				);
				IPHONEOS_DEPLOYMENT_TARGET = 16.0;
				MTL_ENABLE_DEBUG_INFO = INCLUDE_SOURCE;
				ONLY_ACTIVE_ARCH = YES;
				SDKROOT = iphoneos;
				SWIFT_ACTIVE_COMPILATION_CONDITIONS = DEBUG;
				SWIFT_OPTIMIZATION_LEVEL = "-Onone";
			};
			name = Debug;
		};
		BF00000B0000000000000002 /* Release */ = {
			isa = XCBuildConfiguration;
			buildSettings = {
				ALWAYS_SEARCH_USER_PATHS = NO;
				CLANG_ENABLE_MODULES = YES;
				CLANG_ENABLE_OBJC_ARC = YES;
				COPY_PHASE_STRIP = NO;
				DEBUG_INFORMATION_FORMAT = "dwarf-with-dsym";
				ENABLE_NS_ASSERTIONS = NO;
				ENABLE_STRICT_OBJC_MSGSEND = YES;
				IPHONEOS_DEPLOYMENT_TARGET = 16.0;
				MTL_ENABLE_DEBUG_INFO = NO;
				SDKROOT = iphoneos;
				SWIFT_COMPILATION_MODE = wholemodule;
				SWIFT_OPTIMIZATION_LEVEL = "-O";
				VALIDATE_PRODUCT = YES;
			};
			name = Release;
		};
		BF00000B0000000000000003 /* Debug */ = {
			isa = XCBuildConfiguration;
			buildSettings = {
				CODE_SIGN_STYLE = Automatic;
				CURRENT_PROJECT_VERSION = 1;
				ENABLE_USER_SCRIPT_SANDBOXING = NO;
				GENERATE_INFOPLIST_FILE = NO;
				INFOPLIST_FILE = Info.plist;
				IPHONEOS_DEPLOYMENT_TARGET = 16.0;
				LD_RUNPATH_SEARCH_PATHS = (
					"$(inherited)",
					"@executable_path/Frameworks",
				);
				MARKETING_VERSION = 1.0;
				PRODUCT_BUNDLE_IDENTIFIER = "${prodBundleId}";
				PRODUCT_NAME = "$(TARGET_NAME)";
				SUPPORTED_PLATFORMS = "iphoneos iphonesimulator";
				SUPPORTS_MACCATALYST = NO;
				SWIFT_EMIT_LOC_STRINGS = YES;
				SWIFT_VERSION = 5.0;
				TARGETED_DEVICE_FAMILY = 1;
			};
			name = Debug;
		};
		BF00000B0000000000000004 /* Release */ = {
			isa = XCBuildConfiguration;
			buildSettings = {
				CODE_SIGN_STYLE = Automatic;
				CURRENT_PROJECT_VERSION = 1;
				ENABLE_USER_SCRIPT_SANDBOXING = NO;
				GENERATE_INFOPLIST_FILE = NO;
				INFOPLIST_FILE = Info.plist;
				IPHONEOS_DEPLOYMENT_TARGET = 16.0;
				LD_RUNPATH_SEARCH_PATHS = (
					"$(inherited)",
					"@executable_path/Frameworks",
				);
				MARKETING_VERSION = 1.0;
				PRODUCT_BUNDLE_IDENTIFIER = "${prodBundleId}";
				PRODUCT_NAME = "$(TARGET_NAME)";
				SUPPORTED_PLATFORMS = "iphoneos iphonesimulator";
				SUPPORTS_MACCATALYST = NO;
				SWIFT_EMIT_LOC_STRINGS = YES;
				SWIFT_VERSION = 5.0;
				TARGETED_DEVICE_FAMILY = 1;
			};
			name = Release;
		};
/* End XCBuildConfiguration section */

/* Begin XCConfigurationList section */
		BF0000080000000000000001 /* Build configuration list for PBXProject "BafflePocket" */ = {
			isa = XCConfigurationList;
			buildConfigurations = (
				BF00000B0000000000000001 /* Debug */,
				BF00000B0000000000000002 /* Release */,
			);
			defaultConfigurationIsVisible = 0;
			defaultConfigurationName = Release;
		};
		BF0000080000000000000002 /* Build configuration list for PBXNativeTarget "BafflePocket" */ = {
			isa = XCConfigurationList;
			buildConfigurations = (
				BF00000B0000000000000003 /* Debug */,
				BF00000B0000000000000004 /* Release */,
			);
			defaultConfigurationIsVisible = 0;
			defaultConfigurationName = Release;
		};
/* End XCConfigurationList section */
	};
	rootObject = BF00000A0000000000000001 /* Project object */;
}
`;
}

export function stageIosPocket({ skipXcodeproj = false, bundleIdentifier = bundleId } = {}) {
  fs.mkdirSync(OUT_SHARED, { recursive: true });

  // 1. Copy core Pocket UI files
  const coreFiles = ['index.html', 'pocket.css', 'pocket.js', 'icon.svg', 'manifest.json', 'sw.js'];
  for (const f of coreFiles) {
    fs.copyFileSync(path.join(POCKET_SRC, f), path.join(OUT_BUNDLE, f));
  }

  // 2. Stage `/shared/*` pure-JS ES modules identically to `pocket_server.js`
  const copyShared = (name, srcPath) => {
    const src = fs
      .readFileSync(srcPath, 'utf8')
      .replace(/from\s+['"]\.\/dsp_wasm\.js['"]/g, "from './dsp_crc.js'");
    fs.writeFileSync(path.join(OUT_SHARED, name), src, 'utf8');
  };

  copyShared('dsss_chirp.js', path.join(MODEM_DIR, 'dsss_chirp.js'));
  copyShared('rs_fec.js', path.join(MODEM_DIR, 'rs_fec.js'));
  copyShared('fountain_qr.js', path.join(MODEM_DIR, 'fountain_qr.js'));
  copyShared('airgap_bundle.js', path.join(MODEM_DIR, 'airgap_bundle.js'));
  copyShared('totp.js', path.join(REPO_ROOT, 'src', 'baffle', 'totp.js'));
  copyShared('walking_journal.js', path.join(REPO_ROOT, 'src', 'baffle', 'walking_journal.js'));
  fs.writeFileSync(path.join(OUT_SHARED, 'phone_unlock.js'), buildBrowserPhoneUnlockEsm(), 'utf8');
  fs.writeFileSync(path.join(OUT_SHARED, 'dsp_crc.js'), buildDspCrcEsm(), 'utf8');
  fs.writeFileSync(path.join(OUT_SHARED, 'jsqr.js'), buildJsQrEsm(), 'utf8');

  // 3. Generate ready-to-open Xcode project (`ios/BafflePocket.xcodeproj`) unless skipped
  const pbxPath = path.join(XCODEPROJ_DIR, 'project.pbxproj');
  if (!skipXcodeproj && !fs.existsSync(pbxPath)) {
    fs.mkdirSync(XCODEPROJ_DIR, { recursive: true });
    fs.writeFileSync(pbxPath, buildPbxproj(bundleIdentifier), 'utf8');
  }

  return {
    bundleDir: OUT_BUNDLE,
    xcodeproj: XCODEPROJ_DIR,
    files: [...coreFiles, ...fs.readdirSync(OUT_SHARED).map((f) => `shared/${f}`)],
  };
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const skipXcodeproj = process.argv.includes('--skip-xcodeproj');
  const res = stageIosPocket({ skipXcodeproj, bundleIdentifier: bundleId });
  console.log(`✓ Staged ${res.files.length} Pocket assets into ${path.relative(REPO_ROOT, res.bundleDir)}`);
  if (!skipXcodeproj) {
    console.log(`✓ Ready in Xcode: open ${path.relative(REPO_ROOT, res.xcodeproj)}`);
  }
}