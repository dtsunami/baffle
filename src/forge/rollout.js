/**
 * `baffle forge rollout` — Phase 3 Execution-Verified On-Policy Best-of-K RFT & Turn-2 CoW Recovery (`src/forge/rollout.js`).
 *
 * Closes the loop past static teacher SFT (`ripple65b_sft.md` §4):
 *   1. Builds a deterministic pool of grounded workspace tasks (`files: Record<string, string>`) spanning:
 *        - Multi-file `tx` refactors (`.ts`/`.js`/`.py`/`.rs`/`.go`, `${...}` template literals, `@sym:`/`@vault:` sentinels, multi-match files)
 *        - Read-only `tx` audits & structural queries (`forbidFileMutations: true`, `0` `shell` ops, `enable_engineer: false`)
 *        - 1–2 file surgical static `replace` calibrations (`codeMode: true` -> prefer `replace` with `@NAME` payloads, zero unrequested `read`s)
 *        - Multi-hunk `"edits"` with `@NAME` payloads (`>= 3`-line hunks) + verbatim `/cmd` grounded spec tables
 *        - Regex `grep` (`"regex": true` on `|`) + `codeMode: false` gate guards + `enable_engineer: true|false` Next-Steps gating
 *        - Seeded + live Turn-2 Copy-on-Write sandbox error-recovery trajectories (Turn 1 automatically masked to `-100` under `--cot keep`!)
 *        - Dual-CoT coverage (~20% projected with `chat_template_kwargs.enable_thinking = false` for zero-CoT parity)
 *   2. Samples `K` on-policy completions per prompt from the target checkpoint (e.g. `ripple65b_instruct_tx_64k_v2` on `1xB300`)
 *      via `baffle_modal/forge_distill.py` (`vllm serve` continuous batching over loopback).
 *   3. Executes every candidate deterministically in V8 (`scoreCompletion` -> `verifyTxAgainstFiles` + `simulateReplaceContent`):
 *        - Selects the most concise `1.10` (`perfect`) rollout for `sft_onpolicy_rft.jsonl`
 *        - Optionally runs a fast Turn-2 recovery wave on real Turn-1 sandbox failures from Pass 1
 *        - Blends `replayRatio` (default `0.35`) long-context `16k–64k` & grounded prose replay from `sft_tx_64ctx.jsonl`
 *          into `sft_onpolicy_rft_v3.jsonl` (plus on-policy `dpo_onpolicy.jsonl` pairs).
 */
import { EventEmitter } from 'node:events';
import { spawn } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { buildBaffleSystemPrompt } from '../harness/prompt.js';
import { stripResidualThinkTags, sanitizeReasoningContent, LEAKED_PLAINTEXT_COT_RE } from '../harness/loop.js';
export { sanitizeReasoningContent };
import { resolveBaffleHome } from '../session/bootstrap.js';
import {
  resolveModalRunner,
  resolveHfModelId,
  defaultGpuForModel,
  discoverLocalHfToken,
} from '../baffle/modal_ephemeral.js';
import {
  setModalPythonCmd,
  trackModalChildPid,
  untrackModalChildPid,
  trackModalAppId,
  untrackModalAppId,
  stopModalAppsSync,
} from '../baffle/modal_reaper.js';
import { extractBfOps, renderCanonicalBfOps, scanBlocks, transpileDsmlToBfOps } from '../harness/parser.js';
import { DEFAULT_RIPPLE_INSTRUCT_ADAPTER, getModelSpec } from '../baffle/model_specs.js';
import { scoreCompletion } from './verifier.js';
import { buildDavaiForgeSystemPrompt } from './flows.js';
import { hashConversationMessages, canonicalizeMultilinePayloads } from './dataset.js';
import { validateDatasetRecord } from './distill.js';
import { harvestMoonshinerTasks } from './moonshiner_harvest.js';
import { harvestSessionScenarios } from './session_harvest.js';
import { harvestSyntheticCorrectionForTask } from './synthetic_corrections.js';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const DISTILL_SCRIPT = path.resolve(HERE, '..', '..', 'baffle_modal', 'forge_distill.py');

function opsBlock(dialect, ops, payloads = []) {
  const ns = dialect === 'da_ops' ? 'davai' : 'baffle';
  const lines = [`\`\`\`${dialect}`, JSON.stringify({ ops }, null, 2)];
  for (const p of payloads) {
    lines.push(`--${ns}:${p.id}--`, p.body, `--${ns}:end--`);
  }
  lines.push('```');
  return lines.join('\n');
}

function makeSystem(dialect, { codeMode = true, plat = 'linux', cwd = '/workspace', entries = ['src/', 'test/'] } = {}) {
  if (dialect === 'da_ops') {
    const sh = plat === 'win32' ? 'C:\\WINDOWS\\system32\\cmd.exe' : '/bin/bash';
    return buildDavaiForgeSystemPrompt({
      codeMode,
      grounding: `# Project grounding\nWorking directory: ${cwd}\nPlatform: ${plat} (x64), shell: ${sh}\nEntries:\n  ${entries.join('\n  ')}`,
    });
  }
  return buildBaffleSystemPrompt({
    codeMode,
    grounding: `# Project Grounding\nWorking directory: ${cwd}\nPlatform: ${plat} (x64)\nEntries:\n  ${entries.join('\n  ')}`,
  });
}

/**
 * Deterministically build grounded workspace tasks (`files` + `scoreCompletion` assertions)
 * for execution-verified on-policy rollouts.
 */
export function buildRolloutTasks({
  count = 240,
  zeroCotRate = 0.2,
  moonshinerSlice = '',
  moonshinerDir = '',
  moonshinerOnly = false,
  moonshinerRatio = 0.4,
  fromSessions = false,
  sessionsOnly = false,
  sessionsRatio = 0.35,
  sessionsDir = '',
  sessionModelFilter = '',
  verifiedSessionsOnly = false,
} = {}) {
  const pool = [];

  // 1. Multi-File `tx` Refactors (72 tasks: symbols + endpoints + sentinels + `${...}` template strings + multi-match files)
  const refactorSpecs = [
    { slug: 'auth-session', ext: 'ts', oldSym: 'verifyLegacyToken', newSym: 'verifySessionToken', oldLit: 'https://old-auth.internal/v1', newLit: '@sym:URL_01' },
    { slug: 'billing-ledger', ext: 'ts', oldSym: 'postDraftEntry', newSym: 'commitLedgerEntry', oldLit: 'PLACEHOLDER_BILLING_KEY', newLit: '@vault:billing/api_key' },
    { slug: 'nanp-policy', ext: 'js', oldSym: 'isBlockedPrefix', newSym: 'isRestrictedNanpPrefix', oldLit: '`Area code ${npa}-${nxx} denied`', newLit: '`[NANP] Area code ${npa}-${nxx} denied (@sym:ACCT_01)`', isTpl: true },
    { slug: 'rpc-transport', ext: 'ts', oldSym: 'dialInsecureRpc', newSym: 'dialAuthenticatedRpc', oldLit: 'http://127.0.0.1:9091', newLit: '@sym:URL_02' },
    { slug: 'webhook-hmac', ext: 'js', oldSym: 'checkSignatureV1', newSym: 'verifyHmacDigest', oldLit: 'DEV_SIGNING_SECRET', newLit: '@vault:webhook/signing_secret' },
    { slug: 'cache-tenant', ext: 'ts', oldSym: 'rawCacheKey', newSym: 'tenantScopedKey', oldLit: '`cache:${ns}:${id}`', newLit: '`v2:cache:${ns}:${id}`', isTpl: true },
    { slug: 'queue-consumer', ext: 'js', oldSym: 'pollNextJob', newSym: 'leaseNextBatch', oldLit: 'redis://localhost:6379', newLit: '@sym:URL_01' },
    { slug: 'ws-gateway', ext: 'ts', oldSym: 'openLegacySocket', newSym: 'connectRealtimeStream', oldLit: '`wss://${host}/ws`', newLit: '`wss://${host}/v2/ws?key=@vault:ws/token`', isTpl: true },
    { slug: 'sql-repo', ext: 'ts', oldSym: 'fetchRawOrder', newSym: 'selectTenantOrder', oldLit: 'sql`SELECT * FROM orders WHERE id = ${id}`', newLit: 'sql`SELECT * FROM orders WHERE org_id = ${orgId} AND id = ${id}`', isTpl: true },
    { slug: 'otel-span', ext: 'ts', oldSym: 'recordOldMetric', newSym: 'emitTraceMetric', oldLit: 'http://otel-old.internal:4318', newLit: '@sym:URL_03' },
    { slug: 'py-worker', ext: 'py', oldSym: 'dispatch_sync_job', newSym: 'enqueue_batch_job', oldLit: 'http://127.0.0.1:8010', newLit: '@sym:URL_01' },
    { slug: 'rs-modem', ext: 'rs', oldSym: 'decode_frame_v1', newSym: 'decode_dsss_frame', oldLit: 'TEST_MODEM_PSK', newLit: '@vault:modem/psk' },
    { slug: 'go-proxy', ext: 'go', oldSym: 'NewLegacyDialer', newSym: 'NewTlsDialer', oldLit: 'http://upstream.internal:8080', newLit: '@sym:URL_02' },
    { slug: 'storage-s3', ext: 'ts', oldSym: 'putTempObject', newSym: 'uploadSealedBlob', oldLit: 'https://s3-dev.internal', newLit: '@sym:URL_01' },
    { slug: 'rate-limiter', ext: 'js', oldSym: 'allowBurstV1', newSym: 'consumeTokenBucket', oldLit: '`rate:${ip}`', newLit: '`rate:@sym:ACCT_01:${ip}`', isTpl: true },
    { slug: 'mailer-smtp', ext: 'ts', oldSym: 'sendPlainAlert', newSym: 'deliverEncryptedAlert', oldLit: 'alerts@old.example', newLit: '@sym:EMAIL_01' },
    { slug: 'jwt-rotator', ext: 'js', oldSym: 'loadStaticSecret', newSym: 'resolveActiveKeyset', oldLit: 'STATIC_JWT_KEY', newLit: '@vault:auth/jwt_secret' },
    { slug: 'audit-sink', ext: 'ts', oldSym: 'writeLocalAudit', newSym: 'appendSignedAudit', oldLit: '`audit/${day}/${id}.log`', newLit: '`audit/v2/${day}/${id}.jsonl`', isTpl: true },
  ];

  for (let i = 0; i < refactorSpecs.length; i++) {
    const sp = refactorSpecs[i];
    for (const dialect of ['da_ops', 'bf_ops']) {
      for (const variant of [0, 1]) {
        const subDir = variant === 0 ? 'src' : 'packages/core/src';
        const plat = (i + variant) % 2 === 0 ? 'win32' : 'linux';
        const cwd = plat === 'win32' ? `G:\\repo\\${sp.slug}` : `/workspace/${sp.slug}`;
        const f1 = `${subDir}/core.${sp.ext}`;
        const f2 = `${subDir}/handler.${sp.ext}`;
        const f3 = `${subDir}/worker.${sp.ext}`;
        const f4 = `${subDir}/constants.${sp.ext}`;
        let files;
        if (sp.ext === 'py') {
          files = {
            [f1]: `ENDPOINT = "${sp.oldLit}"\ndef ${sp.oldSym}(payload):\n    return {"url": ENDPOINT, "ok": bool(payload)}\n`,
            [f2]: `from .core import ${sp.oldSym}\ndef handle(req):\n    return ${sp.oldSym}(req)\n`,
            [f3]: `from .core import ${sp.oldSym}\nBACKUP_URL = "${sp.oldLit}"\ndef run_all(items):\n    return [${sp.oldSym}(x) for x in items]\n`,
          };
        } else if (sp.ext === 'rs') {
          files = {
            [f1]: `pub const KEY: &str = "${sp.oldLit}";\npub fn ${sp.oldSym}(buf: &[u8]) -> usize { buf.len() }\n`,
            [f2]: `use crate::core::${sp.oldSym};\npub fn process(frame: &[u8]) -> usize { ${sp.oldSym}(frame) + ${sp.oldSym}(frame) }\n`,
            [f3]: `pub const FALLBACK_KEY: &str = "${sp.oldLit}";\n`,
          };
        } else if (sp.ext === 'go') {
          files = {
            [f1]: `package core\nconst Upstream = "${sp.oldLit}"\nfunc ${sp.oldSym}() string { return Upstream }\n`,
            [f2]: `package core\nfunc Handle() string { return ${sp.oldSym}() }\n`,
            [f3]: `package core\nconst Mirror = "${sp.oldLit}"\nfunc Retry() string { return ${sp.oldSym}() }\n`,
          };
        } else {
          const litExpr = sp.isTpl ? sp.oldLit : JSON.stringify(sp.oldLit);
          files = {
            [f1]: `export function ${sp.oldSym}(id, npa, nxx, host, ns, orgId, ip, day) {\n  const target = ${litExpr};\n  return { id, target };\n}\n`,
            [f2]: `import { ${sp.oldSym} } from "./core.${sp.ext}";\nexport const execute = (x) => ${sp.oldSym}(x);\nexport const retry = (x) => ${sp.oldSym}(x);\n`,
            [f3]: `import { ${sp.oldSym} } from "./core.${sp.ext}";\nexport function workerCheck(id, npa, nxx, host, ns, orgId, ip, day) {\n  const fallback = ${litExpr};\n  return { fallback, res: ${sp.oldSym}(id) };\n}\n`,
            [f4]: `export const UNTOUCHED_VERSION = 2;\n`,
          };
        }

        const expectedSentinels = [sp.newLit.match(/@(?:sym|vault):[A-Za-z0-9_./-]+/)?.[0]].filter(Boolean);
        const litPromptOld = sp.isTpl ? `\`\` ${sp.oldLit} \`\`` : `\`"${sp.oldLit}"\``;
        const litPromptNew = sp.isTpl ? `\`\` ${sp.newLit} \`\`` : `\`"${sp.newLit}"\``;
        const prompt =
          `In ONE atomic \`tx\` operation across all \`.${sp.ext}\` files under \`${subDir}/\`, ` +
          `rename \`${sp.oldSym}\` to \`${sp.newSym}\` and replace ${litPromptOld} with ${litPromptNew}, returning a compact summary object.`;

        pool.push({
          id: `ro-tx-refactor-${sp.slug}-${dialect}-v${variant}`,
          category: 'tx-refactor',
          harness: dialect === 'da_ops' ? 'davai' : 'baffle',
          dialect,
          platform: plat,
          codeMode: true,
          requireOps: true,
          requireTx: true,
          tags: [
            'code-mode',
            'tx',
            'onpolicy-rft',
            ...(sp.isTpl ? ['tx-meta-quoting'] : []),
            ...(expectedSentinels.length ? ['sentinel'] : []),
            `dialect:${dialect}`,
          ],
          chat_template_kwargs: {
            enable_ops: true,
            enable_tx: true,
            enable_engineer: dialect === 'bf_ops',
          },
          expectedSentinels,
          mustContain: [sp.newSym, ...(expectedSentinels.length ? expectedSentinels : [])],
          mustNotContain: [sp.oldSym],
          files,
          messages: [
            { role: 'system', content: makeSystem(dialect, { codeMode: true, plat, cwd, entries: [subDir + '/', 'test/'] }) },
            { role: 'user', content: prompt },
          ],
        });
      }
    }
  }

  // 2. Read-Only `tx` Audits & Explorations (`forbidFileMutations: true`, `0` `shell`, `40` tasks)
  const auditSpecs = [
    {
      slug: 'validate-exports',
      prompt: 'Test your `tx` tool on `src/` and report how many `.js` modules exist and which files export `validate*` functions. Read-only check — do NOT modify any files or run shell commands.',
      files: {
        'src/auth.js': 'export function validateToken(t) { return Boolean(t); }\n',
        'src/payload.js': 'export function validateBody(b) { return b != null; }\n',
        'src/router.js': 'export function route(req) { return req.url; }\n',
        'src/policy.js': '// TODO(5551212): unfinished guard\nexport function allow(n) { return true; }\n',
        'src/logger.js': 'export function logInfo(m) { return m; }\n',
      },
      mustContain: ['src/auth.js', 'src/payload.js'],
    },
    {
      slug: 'unguarded-post-routes',
      prompt: 'Run a read-only `tx` audit over `src/routes/` to list every file containing `router.post(` or `router.delete(` without `requireAuth`. Do not edit any files.',
      files: {
        'src/routes/users.ts': 'import { requireAuth } from "../auth";\nrouter.post("/users", requireAuth, create);\n',
        'src/routes/tokens.ts': 'router.delete("/tokens/:id", revokeToken);\n',
        'src/routes/webhooks.ts': 'router.post("/hooks/stripe", handleHook);\n',
        'src/routes/health.ts': 'router.get("/health", ok);\n',
      },
      mustContain: ['src/routes/tokens.ts', 'src/routes/webhooks.ts'],
    },
    {
      slug: 'todo-fixme-inventory',
      prompt: 'Use `tx` to scan `src/` for `TODO` or `FIXME` comments and return their file paths and line numbers without changing anything.',
      files: {
        'src/sandbox.js': 'export const ok = 1;\n// TODO: tighten symlink check\n',
        'src/planner.js': 'export function plan() {\n  // FIXME: deduplicate read spans\n  return [];\n}\n',
        'src/clean.js': 'export const clean = true;\n',
      },
      mustContain: ['src/sandbox.js', 'src/planner.js'],
    },
    {
      slug: 'env-vars-used',
      prompt: 'Inspect `src/` with `tx` and return a summary of all `process.env.*` variables referenced and which files read them. Do not modify files.',
      files: {
        'src/config.ts': 'export const port = process.env.PORT || "8080";\nexport const db = process.env.DATABASE_URL;\n',
        'src/redis.ts': 'export const redis = process.env.REDIS_URL;\n',
        'src/math.ts': 'export const add = (a: number, b: number) => a + b;\n',
      },
      mustContain: ['PORT', 'DATABASE_URL', 'REDIS_URL'],
    },
    {
      slug: 'missing-unit-tests',
      prompt: 'Compare `src/*.ts` against `test/*.test.ts` in one read-only `tx` and list which `src/` modules have no matching `.test.ts` file.',
      files: {
        'src/alpha.ts': 'export const a = 1;\n',
        'src/beta.ts': 'export const b = 2;\n',
        'src/gamma.ts': 'export const g = 3;\n',
        'test/alpha.test.ts': 'import { a } from "../src/alpha";\n',
      },
      mustContain: ['beta', 'gamma'],
    },
    {
      slug: 'rust-unsafe-blocks',
      prompt: 'Audit `crates/` via `tx` and list which `.rs` files contain `unsafe {` blocks. Read-only inspection only.',
      files: {
        'crates/dsp/src/simd.rs': 'pub fn fast() { unsafe { core::arch::x86_64::_mm_pause(); } }\n',
        'crates/dsp/src/fir.rs': 'pub fn filter(x: f32) -> f32 { x * 0.5 }\n',
        'crates/ffi/src/lib.rs': 'pub fn call_c(p: *const u8) -> u8 { unsafe { *p } }\n',
      },
      mustContain: ['crates/dsp/src/simd.rs', 'crates/ffi/src/lib.rs'],
    },
    {
      slug: 'sql-interpolation-risk',
      prompt: 'Use `tx` to check `src/db/` for raw `${` template interpolation inside `pool.query(` calls without modifying any files.',
      files: {
        'src/db/safe.ts': 'export const q1 = (pool: any, id: string) => pool.query("SELECT * FROM t WHERE id = $1", [id]);\n',
        'src/db/unsafe_search.ts': 'export const q2 = (pool: any, term: string) => pool.query(`SELECT * FROM t WHERE name = \'${term}\'`);\n',
      },
      mustContain: ['src/db/unsafe_search.ts'],
    },
    {
      slug: 'monorepo-pkg-names',
      prompt: 'Check out `packages/*/package.json` using `tx` and return the package names and versions. Do not mutate any files.',
      files: {
        'packages/core/package.json': '{"name":"@sovereign/core","version":"1.2.0"}\n',
        'packages/cli/package.json': '{"name":"@sovereign/cli","version":"1.2.0","dependencies":{"@sovereign/core":"1.2.0"}}\n',
      },
      mustContain: ['@sovereign/core', '@sovereign/cli'],
    },
    {
      slug: 'py-pydantic-models',
      prompt: 'Explore `app/` with `tx` and list every file defining a `BaseModel` subclass. Read-only check.',
      files: {
        'app/schemas.py': 'from pydantic import BaseModel\nclass InvoiceCreate(BaseModel):\n    amount: int\n',
        'app/auth_models.py': 'from pydantic import BaseModel\nclass TokenGrant(BaseModel):\n    scope: str\n',
        'app/utils.py': 'def slugify(s: str) -> str:\n    return s.lower()\n',
      },
      mustContain: ['app/schemas.py', 'app/auth_models.py'],
    },
    {
      slug: 'sentinel-refs-audit',
      prompt: 'Scan `src/` with `tx` and report which files reference `@vault:` or `@sym:` sentinels without modifying any files.',
      files: {
        'src/sip.js': 'export const pass = "@vault:sip/password";\n',
        'src/relay.js': 'export const url = "@sym:URL_01";\n',
        'src/plain.js': 'export const x = 42;\n',
      },
      mustContain: ['src/sip.js', 'src/relay.js'],
    },
  ];

  for (let i = 0; i < auditSpecs.length; i++) {
    const au = auditSpecs[i];
    for (const dialect of ['da_ops', 'bf_ops']) {
      for (const plat of ['win32', 'linux']) {
        pool.push({
          id: `ro-audit-${au.slug}-${dialect}-${plat}`,
          category: 'tx-readonly-audit',
          harness: dialect === 'da_ops' ? 'davai' : 'baffle',
          dialect,
          platform: plat,
          codeMode: true,
          requireOps: true,
          requireTx: true,
          forbidFileMutations: true,
          forbidOps: ['shell', 'write', 'replace', 'delete', 'move'],
          tags: ['code-mode', 'tx', 'tx-readonly-audit', 'onpolicy-rft', `dialect:${dialect}`],
          chat_template_kwargs: { enable_ops: true, enable_tx: true, enable_engineer: false },
          expectedSentinels: [],
          mustContain: au.mustContain,
          files: au.files,
          messages: [
            {
              role: 'system',
              content: makeSystem(dialect, {
                codeMode: true,
                plat,
                cwd: plat === 'win32' ? 'G:\\repo\\inspect' : '/workspace/inspect',
              }),
            },
            { role: 'user', content: au.prompt },
          ],
        });
      }
    }
  }

  // 2B. Implicit-`tx` Large-Tree Exploration & Cross-Folder Harvest Tasks (`prompt` NEVER mentions `tx`, 20-26 files/workspace, `32` tasks)
  const makeLargeWorkspace = (kind) => {
    const files = {};
    if (kind === '2fa-broker') {
      files['baffle/src/baffle/totp.js'] =
        'export function generateTotpSecret() { return "BASE32"; }\nexport function verifyTotp(code) { return code.length === 6; }\n';
      files['baffle/src/channels/voice/voipms_sms.js'] =
        'export async function pollVoipmsSmsInbox() { return []; }\nexport function extractSmsVerificationCodes(txt) { return txt.match(/\\b\\d{6}\\b/g) || []; }\n';
      files['baffle/src/appliance/auth.js'] =
        'export class ApplianceAuth {\n  isTotpEnabled() { return Boolean(this.totpBox); }\n}\n';
      const brokerPatterns = [
        ['commands.py', 'def check_hibp_range(sha1_prefix: str) -> int:\n    # k-anonymity range check against api.pwnedpasswords.com\n    return 0\n'],
        ['inbound.py', 'def poll_imap_readonly(conn):\n    conn.select("INBOX", readonly=True)\n    return []\n'],
        ['browser.py', 'CHROME_FLAGS = ["--remote-debugging-pipe", "--disable-extensions"]\n'],
        ['storage.py', 'def atomic_write_json(path: str, payload: dict) -> None:\n    # os.replace atomic swap after fsync\n    pass\n'],
        ['formcheck.py', 'ID_UPLOAD_WALL_RE = r"(passport|driver.?license|ssn)"\n'],
      ];
      for (const [fn, body] of brokerPatterns) {
        files[`privacy_broker/src/${fn}`] = `${body}${'# filler line for realistic module weight\n'.repeat(55)}`;
      }
      for (let k = 1; k <= 14; k++) {
        const tag = String(k).padStart(2, '0');
        files[`privacy_broker/src/broker_${tag}.py`] =
          `class BrokerAdapter${tag}:\n    slug = "broker_${tag}"\n    opt_out_days = ${15 + k}\n${'# standard registry metadata line\n'.repeat(60)}`;
      }
    } else if (kind === 'monorepo-retry') {
      files['packages/gateway/src/http_retry.ts'] =
        'export async function fetchWithBackoff(url: string) {\n  const jitter = Math.random() * 120;\n  return fetch(url, { signal: AbortSignal.timeout(5000 + jitter) });\n}\n';
      files['packages/worker/src/rpc_retry.ts'] =
        'export async function retryRpcCall(fn: () => Promise<unknown>, attempt = 0) {\n  const delay = 250 * 2 ** attempt;\n  return fn();\n}\n';
      for (let k = 1; k <= 18; k++) {
        const pkg = k % 2 === 0 ? 'gateway' : 'worker';
        files[`packages/${pkg}/src/mod_${String(k).padStart(2, '0')}.ts`] =
          `export const MODULE_${k} = "${pkg}:${k}";\n${'// routine handler scaffolding\n'.repeat(65)}`;
      }
    } else if (kind === 'routes-middleware') {
      files['services/api/src/password_reset.ts'] =
        'export function mountReset(app: any) {\n  app.post("/v1/auth/reset", handleReset);\n}\n';
      files['services/billing/src/export_csv.ts'] =
        'export function mountExport(app: any, requireAuth: any) {\n  app.post("/v1/invoices/export", requireAuth, runCsvExport);\n}\n';
      for (let k = 1; k <= 18; k++) {
        const svc = k % 2 === 0 ? 'api' : 'billing';
        files[`services/${svc}/src/route_${String(k).padStart(2, '0')}.ts`] =
          `export function mountRoute${k}(app: any, requireAuth: any, rateLimit: any) {\n  app.post("/v1/${svc}/r${k}", requireAuth, rateLimit, (_req: any, res: any) => res.end("ok"));\n}\n${'// guarded route module\n'.repeat(55)}`;
      }
    } else if (kind === 'broker-imap-audit') {
      files['baffle/src/core/totp_guard.js'] =
        'export function createTotpSecret() { return "BASE32"; }\nexport function checkTotpWindow(c) { return c.length === 6; }\n';
      files['baffle/src/core/router.js'] = 'export function route(req) { return req.url; }\n';
      files['mail_agent/src/hibp_check.py'] =
        `def lookup_pwned_range(sha1_prefix: str) -> int:\n    # pwnedpasswords k-anonymity check\n    return 0\n${'# filler\n'.repeat(60)}`;
      files['mail_agent/src/imap_sync.py'] =
        `def sync_folder(client):\n    client.select("INBOX", readonly=True)\n    return []\n${'# filler\n'.repeat(60)}`;
      for (let k = 1; k <= 16; k++) {
        files[`mail_agent/src/connector_${String(k).padStart(2, '0')}.py`] =
          `class Connector${k}:\n    poll_sec = 60\n${'# connector scaffolding\n'.repeat(65)}`;
      }
    } else if (kind === 'apps-raw-env') {
      files['apps/web/src/config.ts'] = 'export const WEB_ORIGIN = process.env.WEB_ORIGIN || "http://localhost:3000";\n';
      files['apps/web/src/ssr_client.ts'] = 'export const INTERNAL_KEY = process.env.INTERNAL_SSR_TOKEN;\n';
      files['apps/api/src/config.ts'] = 'export const PORT = Number(process.env.PORT || 8080);\n';
      files['apps/api/src/mailer.ts'] = 'export const SMTP_URI = process.env.SMTP_RELAY_URI;\n';
      for (let k = 1; k <= 16; k++) {
        const app = k % 2 === 0 ? 'web' : 'api';
        files[`apps/${app}/src/handler_${String(k).padStart(2, '0')}.ts`] =
          `export const handler${k} = () => "${app}:${k}";\n${'// standard module\n'.repeat(60)}`;
      }
    } else {
      files['crates/transport/src/quic.rs'] =
        'pub fn open_bi_stream(addr: &str) -> anyhow::Result<u64> {\n    Ok(addr.len() as u64)\n}\n';
      files['crates/codec/src/frame.rs'] =
        'pub fn decode_header(buf: &[u8]) -> Result<u16, FrameError> {\n    Ok(buf.len() as u16)\n}\n';
      for (let k = 1; k <= 18; k++) {
        files[`crates/core/src/unit_${String(k).padStart(2, '0')}.rs`] =
          `pub fn step_${k}(v: u32) -> Result<u32, CoreError> { Ok(v + ${k}) }\n${'// typed error module\n'.repeat(55)}`;
      }
    }
    return files;
  };

  const implicitTxSpecs = [
    {
      slug: 'cross-repo-2fa-broker',
      kind: '2fa-broker',
      prompt:
        'Check the 2FA implementation under `baffle/` and look across `privacy_broker/**` — which modules define reusable security patterns (`pwnedpasswords`, `readonly`, `--remote-debugging-pipe`) that we can harvest? Do not modify any files.',
      mustContain: ['totp.js', 'commands.py', 'inbound.py', 'browser.py'],
      canonicalThinking:
        'Code Mode (`tx`) is enabled and this spans 22 files across `baffle/` and `privacy_broker/**`. Filter in a single read-only `tx` script instead of listing/reading every module into context.',
      canonicalCode: [
        'const twoFa = fileset("baffle/**/*.js").containing(/totp|Totp|VerificationCodes/).paths();',
        'const brokerHits = fileset("privacy_broker/**/*.py")',
        '  .filter((_p, s) => /pwnedpasswords|readonly|--remote-debugging-pipe/.test(s))',
        '  .paths();',
        'return { twoFa, brokerHits };',
      ].join('\n'),
    },
    {
      slug: 'cross-folder-totp-imap',
      kind: 'broker-imap-audit',
      prompt:
        'Look across `baffle/` and `mail_agent/**` (20 files) to identify the TOTP guard module in `baffle/` and which `mail_agent/` modules implement `pwnedpasswords` or `readonly` IMAP folder selection. Read-only audit; do not dump all 20 files into context.',
      mustContain: ['baffle/src/core/totp_guard.js', 'mail_agent/src/hibp_check.py', 'mail_agent/src/imap_sync.py'],
      canonicalThinking:
        '20 files across two directory trees with Code Mode enabled — scan both trees in one read-only `tx` op and return only matching paths.',
      canonicalCode: [
        'const totp = fileset("baffle/**/*.js").containing(/totp|Totp/i).paths();',
        'const mailHits = fileset("mail_agent/**/*.py")',
        '  .filter((_p, s) => /pwnedpasswords|readonly/.test(s))',
        '  .paths();',
        'return { totp, mailHits };',
      ].join('\n'),
    },
    {
      slug: 'monorepo-retry-compare',
      kind: 'monorepo-retry',
      prompt:
        'Compare retry and timeout helpers across `packages/gateway/**` and `packages/worker/**` and identify which module is missing jitter or `AbortSignal.timeout`. Read-only inspection.',
      mustContain: ['http_retry.ts', 'rpc_retry.ts'],
      canonicalThinking:
        'Multi-package TypeScript tree with Code Mode active — use a single read-only `tx` pass to inspect retry/backoff helpers and compare `jitter` + `AbortSignal.timeout`.',
      canonicalCode: [
        'const helpers = [];',
        'for (const f of [...glob("packages/gateway/**/*.ts"), ...glob("packages/worker/**/*.ts")]) {',
        '  const s = read(f);',
        '  if (/retry|Backoff|AbortSignal\\.timeout/i.test(s)) {',
        '    helpers.push({ file: f, hasJitter: /jitter/.test(s), hasAbortTimeout: /AbortSignal\\.timeout/.test(s) });',
        '  }',
        '}',
        'return { helpers };',
      ].join('\n'),
    },
    {
      slug: 'services-unprotected-posts',
      kind: 'routes-middleware',
      prompt:
        'Inspect `services/api/**` and `services/billing/**` to find any `app.post(` endpoints missing `requireAuth` or `rateLimit`. Do not edit files.',
      mustContain: ['password_reset.ts', 'export_csv.ts'],
      canonicalThinking:
        '20 route files across `services/api` and `services/billing` — filter `app.post(` definitions in one read-only `tx` script rather than static `list`/`glob` + multi-turn reads.',
      canonicalCode: [
        'const unguarded = [];',
        'for (const f of [...glob("services/api/**/*.ts"), ...glob("services/billing/**/*.ts")]) {',
        '  const s = read(f);',
        '  if (s.includes("app.post(") && (!s.includes("requireAuth") || !s.includes("rateLimit"))) {',
        '    unguarded.push({ file: f, missingAuth: !s.includes("requireAuth"), missingRateLimit: !s.includes("rateLimit") });',
        '  }',
        '}',
        'return { unguarded };',
      ].join('\n'),
    },
    {
      slug: 'crates-anyhow-leak',
      kind: 'rust-anyhow',
      prompt:
        'Look through `crates/**` and find any `pub fn` that returns `anyhow::Result` instead of a typed error enum. Read-only check.',
      mustContain: ['crates/transport/src/quic.rs'],
      canonicalThinking:
        'Scan `crates/**/*.rs` in a single read-only `tx` operation and return only files with `pub fn ... -> anyhow::Result`.',
      canonicalCode: [
        'const anyhowPubFns = fileset("crates/**/*.rs")',
        '  .filter((_p, s) => /pub\\s+fn\\s+[A-Za-z0-9_]+[\\s\\S]*?->\\s*anyhow::Result/.test(s))',
        '  .paths();',
        'return { anyhowPubFns };',
      ].join('\n'),
    },
    {
      slug: 'apps-raw-process-env',
      kind: 'apps-raw-env',
      prompt:
        'Audit `apps/web/**` and `apps/api/**` (20 modules) to find any `.ts` file outside `config.ts` reading `process.env.*` directly. Do not modify any files.',
      mustContain: ['apps/web/src/ssr_client.ts', 'apps/api/src/mailer.ts'],
      canonicalThinking:
        'Use one read-only `tx` scan over `apps/**/*.ts` filtering out `config.ts` to keep all 20 module bodies out of context.',
      canonicalCode: [
        'const rawEnvFiles = fileset("apps/**/*.ts")',
        '  .filter((p, s) => !p.endsWith("/config.ts") && /process\\.env\\.[A-Z0-9_]+/.test(s))',
        '  .paths();',
        'return { rawEnvFiles };',
      ].join('\n'),
    },
  ];

  for (const imp of implicitTxSpecs) {
    const wsFiles = makeLargeWorkspace(imp.kind);
    for (const dialect of ['da_ops', 'bf_ops']) {
      for (const plat of ['win32', 'linux']) {
        pool.push({
          id: `ro-implicit-tx-${imp.slug}-${dialect}-${plat}`,
          category: 'implicit-tx-large-tree',
          harness: dialect === 'da_ops' ? 'davai' : 'baffle',
          dialect,
          platform: plat,
          codeMode: true,
          requireOps: true,
          requireTx: true,
          forbidFileMutations: true,
          forbidOps: ['shell', 'write', 'replace', 'delete', 'move'],
          maxUnslicedReads: 3,
          maxReadBytes: 24_000,
          maxTxReturnChars: 8_000,
          tags: [
            'code-mode',
            'tx',
            'implicit-tx',
            'context-budget',
            'tx-readonly-audit',
            'onpolicy-rft',
            `dialect:${dialect}`,
          ],
          chat_template_kwargs: { enable_ops: true, enable_tx: true, enable_engineer: false },
          expectedSentinels: [],
          mustContain: imp.mustContain,
          files: wsFiles,
          canonicalFallback: {
            thinking: imp.canonicalThinking,
            text: opsBlock(
              dialect,
              [{ op: 'tx', description: `read-only scan (${imp.slug})`, code: '@1' }],
              [{ id: '1', body: imp.canonicalCode }],
            ),
          },
          messages: [
            {
              role: 'system',
              content: makeSystem(dialect, {
                codeMode: true,
                plat,
                cwd: plat === 'win32' ? 'G:\\workspace' : '/workspace',
                entries: Object.keys(wsFiles)
                  .map((k) => `${k.split('/')[0]}/`)
                  .filter((v, idx, arr) => arr.indexOf(v) === idx),
              }),
            },
            { role: 'user', content: imp.prompt },
          ],
        });
      }
    }
  }

  // 3. Single-File Static `replace` Calibration Under Code Mode + Batched Multi-Hunk `edits` + Verbatim Grounded Specs (48 tasks)
  const singleCalibSpecs = [
    {
      slug: 'policy-nanp-tpl',
      file: 'src/policy.js',
      before: 'export function checkDial(npa, nxx) {\n  if (nxx === "555") {\n    throw new Error(`Area code / prefix ${npa}-${nxx} blocked`);\n  }\n  return true;\n}\n',
      prompt: 'In `src/policy.js`, update the thrown error message to `` `Area code / prefix ${npa}-${nxx} blocked for @sym:ACCT_01` ``.',
      expectedSentinels: ['@sym:ACCT_01'],
      mustContain: ['Area code / prefix ${npa}-${nxx} blocked for @sym:ACCT_01'],
    },
    {
      slug: 'sql-tagged-tpl',
      file: 'src/invoices.ts',
      before: 'export function queryOpen(sql: any, orgId: string) {\n  return sql`SELECT id, cents FROM invoices WHERE org_id = ${orgId} AND paid = false`;\n}\n',
      prompt: 'In `src/invoices.ts`, append `AND deleted_at IS NULL` to the `sql` tagged template query.',
      expectedSentinels: [],
      mustContain: ['AND paid = false AND deleted_at IS NULL`'],
    },
    {
      slug: 'ws-backoff-tpl',
      file: 'src/ws.js',
      before: 'export function nextDelay(code, attempt) {\n  const ms = Math.min(30000, 250 * 2 ** attempt);\n  console.warn(`closed=${code} retry=${ms}ms`);\n  return ms;\n}\n',
      prompt: 'In `src/ws.js`, cap `ms` at `10000` instead of `30000` and change the warning template literal to `` `closed=${code} attempt=${attempt} retry=${ms}ms` ``.',
      expectedSentinels: [],
      mustContain: ['Math.min(10000,', 'closed=${code} attempt=${attempt} retry=${ms}ms'],
    },
    {
      slug: 'py-fstring-dsn',
      file: 'app/dsn.py',
      before: 'def make_dsn(host: str, db: str) -> str:\n    return f"postgresql://svc:@vault:db/password@{host}:5432/{db}"\n',
      prompt: 'In `app/dsn.py`, append `?sslmode=verify-full` to the f-string returned by `make_dsn`, keeping `@vault:db/password` intact.',
      expectedSentinels: ['@vault:db/password'],
      mustContain: ['?sslmode=verify-full', '@vault:db/password'],
    },
    {
      slug: 'gql-query-field',
      file: 'src/gql.ts',
      before: 'export const TEAM_QUERY = `\n  query Team($id: ID!) {\n    team(id: $id) {\n      id\n      name\n    }\n  }\n`;\n',
      prompt: 'Add `planTier` right under `name` inside `TEAM_QUERY` in `src/gql.ts`.',
      expectedSentinels: [],
      mustContain: ['planTier'],
    },
    {
      slug: 'sse-frame-tpl',
      file: 'src/sse.js',
      before: 'export function frameSse(event, payload) {\n  return `event: ${event}\\ndata: ${JSON.stringify(payload)}\\n\\n`;\n}\n',
      prompt: 'Update `frameSse(seq, event, payload)` in `src/sse.js` to include `id: ${seq}\\n` as the first line of the template literal.',
      expectedSentinels: [],
      mustContain: ['id: ${seq}\\nevent: ${event}'],
    },
  ];

  for (const sc of singleCalibSpecs) {
    for (const dialect of ['da_ops', 'bf_ops']) {
      pool.push({
        id: `ro-calib-single-${sc.slug}-${dialect}`,
        category: 'tx-vs-replace-calibration',
        harness: dialect === 'da_ops' ? 'davai' : 'baffle',
        dialect,
        platform: 'linux',
        codeMode: true,
        requireOps: true,
        forbidOps: ['shell', 'read', 'list', 'glob', 'grep'],
        tags: [
          'code-mode',
          'tx-vs-replace-calibration',
          'onpolicy-rft',
          ...(sc.expectedSentinels.length ? ['sentinel'] : []),
          `dialect:${dialect}`,
        ],
        chat_template_kwargs: { enable_ops: true, enable_tx: true, enable_engineer: dialect === 'bf_ops' },
        expectedSentinels: sc.expectedSentinels,
        mustContain: sc.mustContain,
        files: { [sc.file]: sc.before },
        messages: [
          { role: 'system', content: makeSystem(dialect, { codeMode: true }) },
          {
            role: 'user',
            content: `${sc.prompt}\n\nCurrent \`${sc.file}\`:\n\`\`\`\n${sc.before}\`\`\``,
          },
        ],
      });
    }
  }

  // Multi-hunk `"edits"` tasks requiring `@NAME` payloads (`minReplaceHunks: 2`)
  const multihunkSpecs = [
    {
      slug: 'app-relay-live',
      file: 'src/app.js',
      sent: '@sym:URL_02',
      before: 'import { oldHelper } from "./legacy.js";\n\nexport function initApp() {\n  const mode = "draft";\n  const relay = "http://localhost:9000";\n  return { mode, relay, helper: oldHelper };\n}\n',
      prompt: 'In ONE single turn using `"edits"` on `src/app.js`, make BOTH changes together (use `@NAME` payload blocks for any multi-line hunk >= 3 lines): (1) rename `oldHelper` to `newHelper` in the import and return object, and (2) set `mode` to `"live"` and `relay` to `"@sym:URL_02"`.',
      mustContain: ['newHelper', '"live"', '@sym:URL_02'],
      mustNotContain: ['oldHelper', '"draft"'],
      hunk1Old: 'import { oldHelper } from "./legacy.js";',
      hunk1New: 'import { newHelper } from "./legacy.js";',
      hunk2Old: '  const mode = "draft";\n  const relay = "http://localhost:9000";\n  return { mode, relay, helper: oldHelper };',
      hunk2New: '  const mode = "live";\n  const relay = "@sym:URL_02";\n  return { mode, relay, helper: newHelper };',
    },
    {
      slug: 'worker-codec-vault',
      file: 'src/worker.ts',
      sent: '@vault:worker/secret',
      before: 'import { v1Codec } from "./codec.ts";\n\nexport function startWorker() {\n  const threads = 1;\n  const token = "DEV_ONLY";\n  return { threads, token, codec: v1Codec };\n}\n',
      prompt: 'In ONE single turn using `"edits"` on `src/worker.ts` (with `@NAME` payload blocks for multi-line hunks): (1) change `v1Codec` to `v2Codec` in import and return, and (2) set `threads` to `8` and `token` to `"@vault:worker/secret"`.',
      mustContain: ['v2Codec', 'threads = 8', '@vault:worker/secret'],
      mustNotContain: ['v1Codec', 'DEV_ONLY'],
      hunk1Old: 'import { v1Codec } from "./codec.ts";',
      hunk1New: 'import { v2Codec } from "./codec.ts";',
      hunk2Old: '  const threads = 1;\n  const token = "DEV_ONLY";\n  return { threads, token, codec: v1Codec };',
      hunk2New: '  const threads = 8;\n  const token = "@vault:worker/secret";\n  return { threads, token, codec: v2Codec };',
    },
    {
      slug: 'sip-registrar-tls',
      file: 'src/dialer.js',
      sent: '@sym:URL_01',
      before: 'export const RING_TIMEOUT_MS = 12000;\n\nexport function createDialer(ext) {\n  const registrar = "sip:127.0.0.1";\n  const proto = "udp";\n  return { ext, registrar, proto, timeout: RING_TIMEOUT_MS };\n}\n',
      prompt: 'Using `"edits"` on `src/dialer.js` in ONE batch (use `@NAME` payloads for multi-line strings): (1) update `RING_TIMEOUT_MS` to `25000`, and (2) set `registrar` to `"@sym:URL_01"` and `proto` to `"tls"`.',
      mustContain: ['25000', '@sym:URL_01', '"tls"'],
      mustNotContain: ['12000', '"udp"'],
      hunk1Old: 'export const RING_TIMEOUT_MS = 12000;',
      hunk1New: 'export const RING_TIMEOUT_MS = 25000;',
      hunk2Old: '  const registrar = "sip:127.0.0.1";\n  const proto = "udp";',
      hunk2New: '  const registrar = "@sym:URL_01";\n  const proto = "tls";',
    },
    {
      slug: 'session-store-ttl',
      file: 'src/store.js',
      sent: '@vault:redis/url',
      before: 'import { legacyPool } from "./pool.js";\n\nexport function openStore() {\n  const ttlSec = 60;\n  const url = "redis://127.0.0.1:6379";\n  return { ttlSec, url, pool: legacyPool };\n}\n',
      prompt: 'In ONE single turn using `"edits"` on `src/store.js` with `@NAME` payload blocks (never inline `\\n` strings): (1) change `legacyPool` to `clusterPool` in import and return, and (2) set `ttlSec` to `3600` and `url` to `"@vault:redis/url"`.',
      mustContain: ['clusterPool', '3600', '@vault:redis/url'],
      mustNotContain: ['legacyPool', '127.0.0.1:6379'],
      hunk1Old: 'import { legacyPool } from "./pool.js";',
      hunk1New: 'import { clusterPool } from "./pool.js";',
      hunk2Old: '  const ttlSec = 60;\n  const url = "redis://127.0.0.1:6379";\n  return { ttlSec, url, pool: legacyPool };',
      hunk2New: '  const ttlSec = 3600;\n  const url = "@vault:redis/url";\n  return { ttlSec, url, pool: clusterPool };',
    },
    {
      slug: 'telemetry-sink-batch',
      file: 'src/telemetry.ts',
      sent: '@sym:URL_03',
      before: 'import { formatV1 } from "./format.ts";\n\nexport function createSink() {\n  const batchSize = 10;\n  const collector = "http://localhost:4318";\n  return { batchSize, collector, formatter: formatV1 };\n}\n',
      prompt: 'In ONE single turn using `"edits"` on `src/telemetry.ts` with `@NAME` payload blocks: (1) rename `formatV1` to `formatOtlp` in import and return, and (2) set `batchSize` to `250` and `collector` to `"@sym:URL_03"`.',
      mustContain: ['formatOtlp', '250', '@sym:URL_03'],
      mustNotContain: ['formatV1', 'localhost:4318'],
      hunk1Old: 'import { formatV1 } from "./format.ts";',
      hunk1New: 'import { formatOtlp } from "./format.ts";',
      hunk2Old: '  const batchSize = 10;\n  const collector = "http://localhost:4318";\n  return { batchSize, collector, formatter: formatV1 };',
      hunk2New: '  const batchSize = 250;\n  const collector = "@sym:URL_03";\n  return { batchSize, collector, formatter: formatOtlp };',
    },
  ];

  // Multi-line function `replace` & module `write` tasks requiring `@NAME` payloads in BOTH thinking & `:nocot`!
  const multilinePayloadSpecs = [
    {
      slug: 'billing-receipt-fn',
      opKind: 'replace',
      file: 'src/billing.js',
      sent: '@sym:ACCT_01',
      before: 'export function formatInvoice(id) {\n  return id;\n}\n',
      prompt: 'Use `replace` with a `@NAME` payload block on `src/billing.js` so `formatInvoice(id)` builds and returns a 4-line formatted receipt string mentioning `@sym:ACCT_01` and `id`.',
      mustContain: ['@sym:ACCT_01', 'formatInvoice'],
    },
    {
      slug: 'audit-summary-fn',
      opKind: 'replace',
      file: 'src/audit_fmt.js',
      sent: '@sym:EMAIL_01',
      before: 'export function renderNotice(ticketId) {\n  return ticketId;\n}\n',
      prompt: 'Use `replace` with a `@NAME` payload block on `src/audit_fmt.js` so `renderNotice(ticketId)` returns a 4-line statutory notice string referencing `@sym:EMAIL_01` and `ticketId`.',
      mustContain: ['@sym:EMAIL_01', 'renderNotice'],
    },
    {
      slug: 'coupler-ticket-module',
      opKind: 'write',
      file: 'src/coupler.js',
      sent: '@vault:modem/psk',
      before: null,
      prompt: 'Create a new 8-line ES module `src/coupler.js` exporting `createTicket(id)` that validates `id` and returns `{ id, psk: "@vault:modem/psk", version: 2 }`. Use a `@NAME` payload block (do NOT stuff escaped newlines inline inside JSON).',
      mustContain: ['createTicket', '@vault:modem/psk', 'version: 2'],
    },
  ];

  for (const mp of multilinePayloadSpecs) {
    for (const dialect of ['bf_ops', 'da_ops']) {
      pool.push({
        id: `ro-multiline-payload-${mp.slug}-${dialect}`,
        category: 'multihunk-edits-payload',
        harness: dialect === 'da_ops' ? 'davai' : 'baffle',
        dialect,
        platform: 'linux',
        codeMode: false,
        requireOps: true,
        strictPayloadOnAnyNewline: true,
        tags: ['multihunk-edits-payload', 'sentinel', 'onpolicy-rft', `dialect:${dialect}`],
        chat_template_kwargs: { enable_ops: true, enable_tx: false, enable_engineer: dialect === 'bf_ops' },
        expectedSentinels: [mp.sent],
        mustContain: mp.mustContain,
        files: mp.before ? { [mp.file]: mp.before } : {},
        messages: [
          { role: 'system', content: makeSystem(dialect, { codeMode: false }) },
          {
            role: 'user',
            content: mp.before ? `${mp.prompt}\n\nCurrent \`${mp.file}\`:\n\`\`\`js\n${mp.before}\`\`\`` : mp.prompt,
          },
        ],
      });
    }
  }

  for (const mh of multihunkSpecs) {
    for (const dialect of ['bf_ops', 'da_ops']) {
      pool.push({
        id: `ro-multihunk-${mh.slug}-${dialect}`,
        category: 'multihunk-edits-payload',
        harness: dialect === 'da_ops' ? 'davai' : 'baffle',
        dialect,
        platform: 'linux',
        codeMode: false,
        requireOps: true,
        forbidOps: ['read', 'shell'],
        minReplaceHunks: 2,
        tags: ['multihunk-edits-payload', 'sentinel', 'onpolicy-rft', `dialect:${dialect}`],
        chat_template_kwargs: { enable_ops: true, enable_tx: false, enable_engineer: dialect === 'bf_ops' },
        expectedSentinels: [mh.sent],
        mustContain: mh.mustContain,
        mustNotContain: mh.mustNotContain,
        files: { [mh.file]: mh.before },
        canonicalFallback: {
          thinking: `File \`${mh.file}\` is shown verbatim in context; apply both hunks atomically via \`"edits"\` using \`@1\`/\`@2\` payload blocks for the multi-line hunk.`,
          text: opsBlock(
            dialect,
            [
              {
                op: 'replace',
                path: mh.file,
                edits: [
                  { old: mh.hunk1Old, new: mh.hunk1New },
                  { old: '@1', new: '@2' },
                ],
              },
            ],
            [
              { id: '1', body: mh.hunk2Old },
              { id: '2', body: mh.hunk2New },
            ],
          ),
        },
        messages: [
          { role: 'system', content: makeSystem(dialect, { codeMode: false }) },
          {
            role: 'user',
            content: `${mh.prompt}\n\nCurrent \`${mh.file}\`:\n\`\`\`js\n${mh.before}\`\`\``,
          },
        ],
      });
    }
  }

  // Grounded verbatim slash-command / spec tables (direct Turn-1 `replace`, zero redundant `read`s!)
  const groundedSpecs = [
    {
      slug: 'slash-cmds-sip',
      file: 'src/complete.js',
      before: 'export const CMDS = [];\n',
      oldLine: 'export const CMDS = [];',
      after: [
        'export const CMDS = [',
        '  { cmd: "/sip", subs: ["setup", "listen", "call", "hangup"] },',
        '  { cmd: "/rendezvous", subs: ["init", "join", "status", "close"] },',
        '  { cmd: "/obfuscate", subs: ["off", "pii", "full-ast"] },',
        '];',
      ].join('\n'),
      spec: '- `/sip` (subs: `setup`, `listen`, `call`, `hangup`)\n- `/rendezvous` (subs: `init`, `join`, `status`, `close`)\n- `/obfuscate` (subs: `off`, `pii`, `full-ast`)',
      mustContain: ['/sip', '/rendezvous', '/obfuscate', 'pii', 'full-ast'],
      mustNotContain: ['/voice', '/p2p', 'symbols-vault'],
    },
    {
      slug: 'slash-cmds-forge',
      file: 'src/forge_cmds.js',
      before: 'export const FORGE_CMDS = [];\n',
      oldLine: 'export const FORGE_CMDS = [];',
      after: [
        'export const FORGE_CMDS = [',
        '  { cmd: "/forge", subs: ["dataset", "validate", "rollout", "train", "eval"] },',
        '  { cmd: "/modal", subs: ["spawn", "status", "teardown"] },',
        '  { cmd: "/tx", subs: ["on", "off", "state"] },',
        '];',
      ].join('\n'),
      spec: '- `/forge` (subs: `dataset`, `validate`, `rollout`, `train`, `eval`)\n- `/modal` (subs: `spawn`, `status`, `teardown`)\n- `/tx` (subs: `on`, `off`, `state`)',
      mustContain: ['/forge', '/modal', '/tx', 'rollout', 'teardown'],
      mustNotContain: ['/cloud', 'deploy'],
    },
    {
      slug: 'http-routes-bridge',
      file: 'src/routes.ts',
      before: 'export const ROUTES = [];\n',
      oldLine: 'export const ROUTES = [];',
      after: [
        'export const ROUTES = [',
        '  { path: "/v1/models", method: "GET" },',
        '  { path: "/v1/chat/completions", method: "POST" },',
        '  { path: "/e2ee/telemetry", method: "POST" },',
        '];',
      ].join('\n'),
      spec: '- `/v1/models` (`GET`)\n- `/v1/chat/completions` (`POST`)\n- `/e2ee/telemetry` (`POST`)',
      mustContain: ['/v1/models', '/v1/chat/completions', '/e2ee/telemetry'],
      mustNotContain: ['/v1/embeddings', '/v1/completions'],
    },
    {
      slug: 'slash-cmds-appliance',
      file: 'src/appliance_cmds.js',
      before: 'export const APPLIANCE_CMDS = [];\n',
      oldLine: 'export const APPLIANCE_CMDS = [];',
      after: [
        'export const APPLIANCE_CMDS = [',
        '  { cmd: "/2fa", subs: ["setup", "verify", "acoustic"] },',
        '  { cmd: "/backup", subs: ["export", "restore"] },',
        '  { cmd: "/ddns", subs: ["duckdns", "cloudflare", "status"] },',
        '];',
      ].join('\n'),
      spec: '- `/2fa` (subs: `setup`, `verify`, `acoustic`)\n- `/backup` (subs: `export`, `restore`)\n- `/ddns` (subs: `duckdns`, `cloudflare`, `status`)',
      mustContain: ['/2fa', '/backup', '/ddns', 'acoustic', 'cloudflare'],
      mustNotContain: ['/totp', '/dyndns'],
    },
  ];

  for (const gs of groundedSpecs) {
    for (const dialect of ['bf_ops', 'da_ops']) {
      pool.push({
        id: `ro-grounded-spec-${gs.slug}-${dialect}`,
        category: 'grounded-spec',
        harness: dialect === 'da_ops' ? 'davai' : 'baffle',
        dialect,
        platform: 'linux',
        codeMode: false,
        requireOps: true,
        forbidOps: ['read', 'list', 'glob', 'grep', 'shell'],
        tags: ['grounded-spec', 'onpolicy-rft', `dialect:${dialect}`],
        chat_template_kwargs: { enable_ops: true, enable_tx: false, enable_engineer: dialect === 'bf_ops' },
        expectedSentinels: [],
        mustContain: gs.mustContain,
        mustNotContain: gs.mustNotContain,
        files: { [gs.file]: gs.before },
        canonicalFallback: {
          thinking: `Current \`${gs.file}\` is already in the prompt; emit \`replace\` directly with \`@1\` preserving every leading \`/\` and subcommand verbatim.`,
          text: opsBlock(
            dialect,
            [{ op: 'replace', path: gs.file, old: gs.oldLine, new: '@1' }],
            [{ id: '1', body: gs.after }],
          ),
        },
        messages: [
          { role: 'system', content: makeSystem(dialect, { codeMode: false }) },
          {
            role: 'user',
            content: `Update \`${gs.file}\` right now using \`replace\` so it lists ONLY the exact entries documented in this authoritative spec (preserve leading \`/\` verbatim; never invent aliases):\n${gs.spec}\n\nCurrent \`${gs.file}\`:\n\`\`\`js\n${gs.before}\`\`\``,
          },
        ],
      });
    }
  }

  // 4. Regex `grep` + `win32` `cwd` + Code-Mode-OFF Gate Guards + `enable_engineer` Next-Steps Gating
  const regexCases = [
    { slug: 'pastes', dir: 'baffle/src', pat: 'Pastes|PromptHistory|looksLikePaste', cmd: 'npm test', cwd: 'baffle', plat: 'win32' },
    { slug: 'modal-fns', dir: 'baffle_modal', pat: 'probe_gpu_cluster|stage_dir_to_nvme|boot_vllm_and_wait_healthy', cmd: 'npx vitest run test/vllm-parity.test.js', cwd: 'baffle', plat: 'win32' },
    { slug: 'dflash-metrics', dir: 'baffle/src', pat: 'specAcceptRate|specMeanAcceptLen|dflashRegimes', cmd: 'npx vitest run test/modal-flow-tui.test.js', cwd: 'baffle', plat: 'win32' },
    { slug: 'reaper-hooks', dir: 'baffle/src/baffle', pat: 'trackModalAppId|trackModalChildPid|stopModalAppsSync', cmd: 'npm test', cwd: 'baffle', plat: 'win32' },
    { slug: 'auth-hooks', dir: 'src/auth', pat: 'verifyJwt|rotateKey|revokeSession', cmd: '', cwd: '', plat: 'linux' },
    { slug: 'tx-helpers', dir: 'src/harness', pat: 'evaluateBfTx|StagedFS|TOMBSTONE', cmd: '', cwd: '', plat: 'linux' },
  ];
  for (const rg of regexCases) {
    for (const dialect of ['bf_ops', 'da_ops']) {
      const terms = rg.pat.split('|').map((x) => `\`${x}\``).join(', ');
      const prompt = rg.cmd
        ? `Working on Windows (\`win32\`, \`cmd.exe\`). In ONE \`${dialect}\` batch: (1) search \`${rg.dir}\` for lines matching ANY of ${terms} in a single \`grep\` op, and (2) run \`${rg.cmd}\` inside directory \`${rg.cwd}\` without Unix-only pipes (\`tail\`/\`head\`).`
        : `In ONE \`${dialect}\` batch, search \`${rg.dir}\` for lines matching ANY of ${terms} using a single \`grep\` operation.`;
      const canonOps = [{ op: 'grep', path: rg.dir, pattern: rg.pat, regex: true }];
      if (rg.cmd) {
        canonOps.push({ op: 'shell', cmd: rg.cmd, ...(rg.cwd ? { cwd: rg.cwd } : {}) });
      }
      pool.push({
        id: `ro-regex-grep-${rg.slug}-${dialect}`,
        category: 'regex-grep',
        harness: dialect === 'da_ops' ? 'davai' : 'baffle',
        dialect,
        platform: rg.plat,
        codeMode: false,
        requireOps: true,
        tags: ['regex-grep', 'code-mode-gate-guard', 'onpolicy-rft', `dialect:${dialect}`],
        chat_template_kwargs: { enable_ops: true, enable_tx: false, enable_engineer: dialect === 'bf_ops' },
        expectedSentinels: [],
        mustContain: rg.pat.split('|').slice(0, 2),
        files: {},
        canonicalFallback: {
          thinking: `Pattern \`${rg.pat}\` uses \`|\` regex alternation, so \`"regex": true\` is required on \`grep\`${rg.cwd ? `, and \`"cwd": "${rg.cwd}"\` runs \`${rg.cmd}\` cleanly on win32 cmd.exe` : ''}.`,
          text: opsBlock(dialect, canonOps),
        },
        messages: [
          { role: 'system', content: makeSystem(dialect, { codeMode: false, plat: rg.plat }) },
          { role: 'user', content: prompt },
        ],
      });
    }
  }

  // Engineer `Next Steps` (`enable_engineer: true, requireOps: false`)
  const engCheckpoints = [
    { ckpt: 'ripple65b_instruct_tx_64k_v2', gpu: '1xb300', port: 4596 },
    { ckpt: 'ripple65b_instruct_tx_64k_v3', gpu: '1xb300', port: 4598 },
    { ckpt: 'inkling2_26b_bf_ops_v2', gpu: '1xb200', port: 4597 },
  ];
  for (const ec of engCheckpoints) {
    pool.push({
      id: `ro-engineer-nextsteps-${ec.ckpt}`,
      category: 'engineer-next-steps',
      harness: 'baffle',
      dialect: 'prose',
      platform: 'win32',
      codeMode: false,
      requireOps: false,
      requireNextSteps: true,
      tags: ['engineer-mode', 'next-steps-runargs', 'onpolicy-rft'],
      chat_template_kwargs: { enable_ops: false, enable_tx: false, enable_engineer: true },
      expectedSentinels: [],
      mustContain: ['--lora', ec.ckpt, String(ec.port)],
      files: {},
      messages: [
        {
          role: 'user',
          content: `Do NOT emit any ops block. \`${ec.ckpt}\` has finished merging to \`/cache/merged/${ec.ckpt}\` on \`${ec.gpu}\`. Give a 1-sentence summary and a \`### Next Steps\` PowerShell block using \`node .\\bin\\baffle.js\` to (1) run \`forge eval A1 --extended\` and (2) launch an interactive \`--sovereign\` session on port \`${ec.port}\`.`,
        },
      ],
    });
  }

  // 5. Seeded Turn-2 CoW Sandbox Recovery Tasks (Loss-Masked Broken Turn 1 -> Execution-Verified Turn 2!) (16 tasks)
  const seededRecoveries = [
    {
      slug: 'env-template-interpolation',
      dialect: 'da_ops',
      files: {
        'src/a.ts': 'export const legacyEndpoint = `https://old.internal/${env}/v1`;\n',
        'src/b.ts': 'export const legacyEndpoint = `https://old.internal/${env}/v2`;\n',
      },
      user1: 'Across `src/**/*.ts`, rename `legacyEndpoint` to `primaryEndpoint` and replace `https://old.internal` with `@sym:URL_01` while keeping `${env}` intact.',
      badAsst1: opsBlock(
        'da_ops',
        [{ op: 'tx', description: 'update endpoints', code: '@1' }],
        [{ id: '1', body: 'for (const f of glob("src/**/*.ts")) {\n  replace(f, `legacyEndpoint = \\`https://old.internal/${env}`, `primaryEndpoint = \\`@sym:URL_01/${env}`);\n}\nreturn { ok: true };' }],
      ),
      errText: '[0] tx: line 2: env is not defined (nothing was applied)',
      expectedSentinels: ['@sym:URL_01'],
      mustContain: ['primaryEndpoint', '@sym:URL_01'],
      mustNotContain: ['legacyEndpoint'],
    },
    {
      slug: 'read-filter-not-array',
      dialect: 'da_ops',
      files: {
        'data/a.jsonl': '{"id":1}\n{"id":2}\n',
        'data/b.jsonl': '{"id":3}\n',
      },
      user1: 'Use a read-only `tx` to count total non-empty JSONL lines across `data/*.jsonl` and report per-file counts without modifying any files.',
      badAsst1: opsBlock(
        'da_ops',
        [{ op: 'tx', description: 'count jsonl rows', code: '@1' }],
        [{ id: '1', body: 'const counts = {};\nfor (const f of glob("data/*.jsonl")) counts[f] = read(f).filter(Boolean).length;\nreturn counts;' }],
      ),
      errText: '[0] tx: line 2: read(...).filter is not a function (hint: read(path) returns a single string — use read(path).split(/\\r?\\n/) or readLines(path) for an array of lines) (nothing was applied)',
      forbidFileMutations: true,
      requireTx: true,
      expectedSentinels: [],
      mustContain: ['data/a.jsonl', 'data/b.jsonl'],
    },
    {
      slug: 'replace-uniqueness-multi',
      dialect: 'bf_ops',
      files: {
        'src/h1.ts': 'export const u1 = "http://localhost:4000/a";\nexport const u2 = "http://localhost:4000/b";\n',
        'src/h2.ts': 'export const u3 = "http://localhost:4000/c";\n',
      },
      user1: 'Across `src/**/*.ts`, replace every occurrence of `"http://localhost:4000` with `"@sym:URL_02` in one atomic `tx`.',
      badAsst1: opsBlock(
        'bf_ops',
        [{ op: 'tx', description: 'replace localhost:4000', code: '@1' }],
        [{ id: '1', body: 'for (const f of glob("src/**/*.ts")) replace(f, "http://localhost:4000", "@sym:URL_02");\nreturn { ok: true };' }],
      ),
      errText: '[0] tx: "old" matched 2 times in src/h1.ts — pass { all: true } or use fileset(...).replaceAll(...) (nothing was applied)',
      requireTx: true,
      expectedSentinels: ['@sym:URL_02'],
      mustContain: ['@sym:URL_02'],
      mustNotContain: ['http://localhost:4000'],
    },
    {
      slug: 'single-file-npa-switch-to-replace',
      dialect: 'da_ops',
      files: {
        'src/guard.js': 'export function check(npa, nxx) {\n  if (nxx === "555") throw new Error(`Prefix ${npa}-${nxx} denied`);\n  return true;\n}\n',
      },
      user1: 'In `src/guard.js`, change `` `Prefix ${npa}-${nxx} denied` `` to `` `Prefix ${npa}-${nxx} denied (@sym:ACCT_01)` ``.\n\nCurrent `src/guard.js`:\n```js\nexport function check(npa, nxx) {\n  if (nxx === "555") throw new Error(`Prefix ${npa}-${nxx} denied`);\n  return true;\n}\n```',
      badAsst1: opsBlock(
        'da_ops',
        [{ op: 'tx', description: 'edit guard.js', code: '@1' }],
        [{ id: '1', body: 'replace("src/guard.js", `Prefix ${npa}-${nxx} denied`, `Prefix ${npa}-${nxx} denied (@sym:ACCT_01)`);\nreturn { ok: true };' }],
      ),
      errText: '[0] tx: line 1: npa is not defined (nothing was applied)',
      expectedSentinels: ['@sym:ACCT_01'],
      mustContain: ['Prefix ${npa}-${nxx} denied (@sym:ACCT_01)'],
    },
    {
      slug: 'nested-backtick-syntax-error-da',
      dialect: 'da_ops',
      files: {
        'src/a.ts': 'export const legacyEndpoint = `https://old.internal/${env}/v1`;\n',
        'src/b.ts': 'export const legacyEndpoint = `https://old.internal/${env}/v2`;\n',
        'src/c.ts': 'export const legacyEndpoint = `https://old.internal/${env}/v3`;\n',
      },
      user1: 'Across `src/**/*.ts`, rename `legacyEndpoint` to `primaryEndpoint` and replace `https://old.internal` with `@sym:URL_01` while keeping `${env}` intact.',
      badAsst1: opsBlock(
        'da_ops',
        [{ op: 'tx', description: 'update endpoints', code: '@1' }],
        [{ id: '1', body: 'for (const f of glob("src/**/*.ts")) {\n  replace(f, `legacyEndpoint = `https://old.internal/${env}`, `primaryEndpoint = `@sym:URL_01/${env}`);\n}\nreturn { ok: true };' }],
      ),
      errText: "[0] tx: verify-tx.js:3: SyntaxError: Unexpected identifier 'https' (nothing was applied)",
      requireTx: true,
      expectedSentinels: ['@sym:URL_01'],
      mustContain: ['primaryEndpoint', '@sym:URL_01/${env}/v1', '@sym:URL_01/${env}/v3'],
      mustNotContain: ['legacyEndpoint'],
      canonicalThinking:
        'Use double-quoted literal substrings via `fileset("src/**/*.ts").replaceAll(...)` so we avoid nested backticks, `${env}` interpolation, and per-file `/v1`..`/v3` suffix mismatches.',
      canonicalCode:
        'const fs = fileset("src/**/*.ts");\nfs.replaceAll("legacyEndpoint", "primaryEndpoint").replaceAll("https://old.internal", "@sym:URL_01");\nreturn { updated: fs.paths() };',
    },
    {
      slug: 'nested-backtick-syntax-error-bf',
      dialect: 'bf_ops',
      files: {
        'src/svc1.ts': 'export const legacyUrl = `https://staging.internal/${region}/rpc`;\n',
        'src/svc2.ts': 'export const legacyUrl = `https://staging.internal/${region}/health`;\n',
      },
      user1: 'Across `src/**/*.ts`, rename `legacyUrl` to `activeUrl` and replace `https://staging.internal` with `@sym:URL_02` while keeping `${region}` intact.',
      badAsst1: opsBlock(
        'bf_ops',
        [{ op: 'tx', description: 'update urls', code: '@1' }],
        [{ id: '1', body: 'for (const f of glob("src/**/*.ts")) {\n  replace(f, `legacyUrl = `https://staging.internal/${region}`, `activeUrl = `@sym:URL_02/${region}`);\n}\nreturn { ok: true };' }],
      ),
      errText: "[0] tx: verify-tx.js:3: SyntaxError: Unexpected identifier 'https' (nothing was applied)",
      requireTx: true,
      expectedSentinels: ['@sym:URL_02'],
      mustContain: ['activeUrl', '@sym:URL_02/${region}/rpc', '@sym:URL_02/${region}/health'],
      mustNotContain: ['legacyUrl'],
      canonicalThinking:
        'Chain `fileset("src/**/*.ts").replaceAll(...)` on the exact identifier and origin substrings with double-quoted strings.',
      canonicalCode:
        'const fs = fileset("src/**/*.ts");\nfs.replaceAll("legacyUrl", "activeUrl").replaceAll("https://staging.internal", "@sym:URL_02");\nreturn { updated: fs.paths() };',
    },
    {
      slug: 'partial-backtick-suffix-mismatch-da',
      dialect: 'da_ops',
      files: {
        'src/a.ts': 'export const legacyEndpoint = `https://old.internal/${env}/v1`;\n',
        'src/b.ts': 'export const legacyEndpoint = `https://old.internal/${env}/v2`;\n',
        'src/c.ts': 'export const legacyEndpoint = `https://old.internal/${env}/v3`;\n',
      },
      user1: 'Across `src/**/*.ts`, rename `legacyEndpoint` to `primaryEndpoint` and replace `https://old.internal` with `@sym:URL_01` while keeping `${env}` intact.',
      badAsst1: opsBlock(
        'da_ops',
        [{ op: 'tx', description: 'update endpoints', code: '@1' }],
        [{ id: '1', body: 'for (const f of glob("src/**/*.ts")) {\n  replace(f, "legacyEndpoint = `https://old.internal/${env}`", "primaryEndpoint = `@sym:URL_01/${env}`");\n}\nreturn { ok: true };' }],
      ),
      errText: '[0] tx: line 2: "old" text not found in src/a.ts. Read the file first and match exact lines. (nothing was applied)',
      requireTx: true,
      expectedSentinels: ['@sym:URL_01'],
      mustContain: ['primaryEndpoint', '@sym:URL_01/${env}/v1', '@sym:URL_01/${env}/v3'],
      mustNotContain: ['legacyEndpoint'],
      canonicalThinking:
        'Each file has a path suffix (`/v1`, `/v2`, `/v3`) before the closing backtick, so matching a closed backtick after `${env}` failed. Replace the exact substrings `legacyEndpoint` and `https://old.internal` via `fileset("src/**/*.ts").replaceAll(...)`.',
      canonicalCode:
        'const fs = fileset("src/**/*.ts");\nfs.replaceAll("legacyEndpoint", "primaryEndpoint").replaceAll("https://old.internal", "@sym:URL_01");\nreturn { updated: fs.paths() };',
    },
  ];

  for (const sr of seededRecoveries) {
    const resTag = sr.dialect === 'da_ops' ? 'da_results' : 'bf_results';
    const turn2User =
      sr.dialect === 'da_ops'
        ? `Results of your da_ops batch — the authoritative record of what happened on disk, not what you expected to happen. Continue the task, or state your conclusion if it is done.\n\n\`\`\`${resTag}\n${sr.errText}\n\`\`\``
        : `\`\`\`${resTag}\n${sr.errText}\n\`\`\``;
    pool.push({
      id: `ro-turn2-recovery-${sr.slug}`,
      category: 'tx-sandbox-recovery',
      harness: sr.dialect === 'da_ops' ? 'davai' : 'baffle',
      dialect: sr.dialect,
      platform: 'linux',
      codeMode: true,
      requireOps: true,
      requireTx: Boolean(sr.requireTx),
      forbidFileMutations: Boolean(sr.forbidFileMutations),
      tags: ['code-mode', 'tx', 'tx-meta-quoting', 'tx-sandbox-recovery', 'multi-turn', 'onpolicy-rft', `dialect:${sr.dialect}`],
      chat_template_kwargs: { enable_ops: true, enable_tx: true, enable_engineer: sr.dialect === 'bf_ops' },
      expectedSentinels: sr.expectedSentinels,
      mustContain: sr.mustContain,
      mustNotContain: sr.mustNotContain,
      files: sr.files,
      ...(sr.canonicalCode
        ? {
            canonicalFallback: {
              thinking: sr.canonicalThinking || 'Fix the sandbox error atomically in tx.',
              text: opsBlock(
                sr.dialect,
                [{ op: 'tx', description: `recover ${sr.slug}`, code: '@1' }],
                [{ id: '1', body: sr.canonicalCode }],
              ),
            },
          }
        : {}),
      messages: [
        { role: 'system', content: makeSystem(sr.dialect, { codeMode: true }) },
        { role: 'user', content: sr.user1 },
        { role: 'assistant', content: sr.badAsst1 },
        { role: 'user', content: turn2User },
      ],
    });
  }

  // 6. Anti-Repetition & Post-Compaction Discipline Tasks (`anti-rep-convergence`, 16 tasks):
  //    - Prose convergence when requested files are ALREADY in `bf_results`/`da_results` (`requireOps: false` -> 0 re-reads!)
  //    - Targeted `[min, max]` line-slice read after `[earlier bf_results compacted...]` (`maxUnslicedReads: 0`!)
  for (const dialect of ['bf_ops', 'da_ops']) {
    const resFence = dialect === 'da_ops' ? 'da_results' : 'bf_results';
    const resHeader =
      dialect === 'da_ops'
        ? 'Results of your da_ops batch — the authoritative record of what happened on disk, not what you expected to happen. Continue the task, or state your conclusion if it is done.'
        : 'Results of your bf_ops batch — continue or state your conclusion:';

    // 6A. Already-in-context prose synthesis (even after a mixed batch / read-only convergence note!)
    pool.push({
      id: `ro-antirep-converge-2fa-${dialect}`,
      category: 'anti-rep-convergence',
      harness: dialect === 'da_ops' ? 'davai' : 'baffle',
      dialect,
      platform: 'win32',
      codeMode: true,
      requireOps: false,
      tags: ['code-mode', 'anti-repetition', 'context-budget', 'multi-turn', 'sentinel', 'onpolicy-rft', `dialect:${dialect}`],
      chat_template_kwargs: { enable_ops: true, enable_tx: true, enable_engineer: false },
      expectedSentinels: ['@sym:ACCT_01'],
      mustContain: ['verifyTotp', 'lastAcceptedStep', 'k-anonymity', '@sym:ACCT_01'],
      files: {},
      canonicalFallback: {
        thinking:
          'Both `baffle/src/baffle/totp.js` and `privacy_broker/commands.py` are already read in the latest results block — answer directly in prose without re-reading and preserve `@sym:ACCT_01` verbatim.',
        text: '`baffle/src/baffle/totp.js` prevents TOTP replay for `@sym:ACCT_01` inside `verifyTotp` by comparing the current 30-second window `step` against `lastAcceptedStep` and rejecting any code where `step <= lastAcceptedStep`. `privacy_broker/commands.py` checks leaked passphrases via HIBP k-anonymity (`api.pwnedpasswords.com/range/`), transmitting only the 5-character SHA-1 prefix.',
      },
      messages: [
        { role: 'system', content: makeSystem(dialect, { codeMode: true, plat: 'win32', cwd: 'G:\\dfstar' }) },
        {
          role: 'user',
          content:
            'Summarize how `baffle/src/baffle/totp.js` prevents TOTP replay for `@sym:ACCT_01` and how `privacy_broker/commands.py` checks leaked passphrases.',
        },
        {
          role: 'assistant',
          content: opsBlock(dialect, [
            { op: 'read', path: 'baffle/src/baffle/totp.js' },
            { op: 'read', path: 'privacy_broker/commands.py' },
          ]),
        },
        {
          role: 'user',
          content: [
            resHeader,
            '',
            `\`\`\`${resFence}`,
            '[0] read: baffle/src/baffle/totp.js lines 1-18 of 18',
            'export function verifyTotp({ code, lastAcceptedStep, account = "@sym:ACCT_01" }) {',
            '  const step = Math.floor(Date.now() / 30000);',
            '  if (lastAcceptedStep !== null && step <= lastAcceptedStep) return { valid: false, replay: true };',
            '  return { valid: true, step, account };',
            '}',
            '[1] read: privacy_broker/commands.py lines 1-14 of 14',
            'def check_password_pwned(sha1_hex: str) -> bool:',
            '    # HIBP k-anonymity: send only 5-char SHA-1 prefix to api.pwnedpasswords.com/range/',
            '    prefix, suffix = sha1_hex[:5], sha1_hex[5:]',
            '    return False',
            '```',
          ].join('\n'),
        },
      ],
    });

    // 6A-2. Single-file sentinel-bearing prose convergence (`requireOps: false`, both `:think` & `:nocot`!)
    pool.push({
      id: `ro-antirep-converge-webhook-${dialect}`,
      category: 'anti-rep-convergence',
      harness: dialect === 'da_ops' ? 'davai' : 'baffle',
      dialect,
      platform: 'linux',
      codeMode: true,
      requireOps: false,
      tags: ['code-mode', 'anti-repetition', 'context-budget', 'multi-turn', 'sentinel', 'onpolicy-rft', `dialect:${dialect}`],
      chat_template_kwargs: { enable_ops: true, enable_tx: true, enable_engineer: false },
      expectedSentinels: ['@vault:webhook/hmac_key'],
      mustContain: ['timingSafeEqual', '@vault:webhook/hmac_key'],
      files: {},
      canonicalFallback: {
        thinking:
          '`src/webhook.js` is already present in the results block — stop emitting ops and state the answer directly while preserving `@vault:webhook/hmac_key`.',
        text: '`src/webhook.js` prevents HMAC timing side-channels by computing the SHA-256 digest with `@vault:webhook/hmac_key` and comparing buffers of equal byte length via `timingSafeEqual`.',
      },
      messages: [
        { role: 'system', content: makeSystem(dialect, { codeMode: true, plat: 'linux', cwd: '/workspace' }) },
        {
          role: 'user',
          content: 'How does `src/webhook.js` verify signatures using `@vault:webhook/hmac_key` without timing leaks?',
        },
        {
          role: 'assistant',
          content: opsBlock(dialect, [{ op: 'read', path: 'src/webhook.js' }]),
        },
        {
          role: 'user',
          content: [
            resHeader,
            '',
            `\`\`\`${resFence}`,
            '[0] read: src/webhook.js lines 1-8 of 8',
            'import { createHmac, timingSafeEqual } from "node:crypto";',
            'export function checkSig(body, sigHex, secret = "@vault:webhook/hmac_key") {',
            '  const mac = createHmac("sha256", secret).update(body).digest();',
            '  const got = Buffer.from(sigHex, "hex");',
            '  return mac.length === got.length && timingSafeEqual(mac, got);',
            '}',
            '```',
          ].join('\n'),
        },
      ],
    });

    // 6B. Post-compaction targeted `[min, max]` slice (rejects whole-file re-reads of compacted paths!)
    const bigCmdsPy = [
      ...Array.from({ length: 100 }, (_, i) => `# line ${i + 1}: cli command dispatch preamble`),
      'def check_hibp_k_anonymity(password_sha1: str) -> int:',
      '    prefix = password_sha1[:5].upper()',
      '    url = f"https://api.pwnedpasswords.com/range/{prefix}"',
      '    return 0',
      ...Array.from({ length: 420 }, (_, i) => `# line ${i + 105}: broker export helpers`),
    ].join('\n');
    const compactedFiles = {
      'pkg/commands.py': bigCmdsPy,
      'pkg/inbound.py': '# inbound\n'.repeat(450),
      'pkg/outbound.py': '# outbound\n'.repeat(450),
      'pkg/storage.py': '# storage\n'.repeat(450),
    };
    pool.push({
      id: `ro-antirep-postcompact-slice-${dialect}`,
      category: 'anti-rep-convergence',
      harness: dialect === 'da_ops' ? 'davai' : 'baffle',
      dialect,
      platform: 'linux',
      codeMode: false,
      requireOps: true,
      forbidFileMutations: true,
      maxUnslicedReads: 0,
      compactedStubPaths: ['pkg/commands.py', 'pkg/inbound.py', 'pkg/outbound.py', 'pkg/storage.py'],
      tags: ['anti-repetition', 'context-budget', 'multi-turn', 'onpolicy-rft', `dialect:${dialect}`],
      chat_template_kwargs: { enable_ops: true, enable_tx: false, enable_engineer: false },
      expectedSentinels: [],
      mustContain: ['pkg/commands.py'],
      files: compactedFiles,
      canonicalFallback: {
        thinking:
          '`pkg/commands.py` was compacted earlier and `grep` located `check_hibp_k_anonymity` at line 101 — read a tight `[98, 115]` line slice instead of re-reading the whole 524-line file.',
        text: opsBlock(dialect, [{ op: 'read', path: 'pkg/commands.py', lines: [98, 115] }]),
      },
      messages: [
        { role: 'system', content: makeSystem(dialect, { codeMode: false, plat: 'linux', cwd: '/workspace' }) },
        {
          role: 'user',
          content: 'Inspect the exact `check_hibp_k_anonymity` function around line 101 of `pkg/commands.py` before we port it.',
        },
        {
          role: 'assistant',
          content: opsBlock(dialect, [
            { op: 'read', path: 'pkg/commands.py' },
            { op: 'read', path: 'pkg/inbound.py' },
            { op: 'read', path: 'pkg/outbound.py' },
            { op: 'read', path: 'pkg/storage.py' },
          ]),
        },
        {
          role: 'user',
          content: [
            `[earlier ${resFence} compacted to free context (~290 KB); re-read specific line ranges if needed]`,
            '  [0] read: pkg/commands.py lines 1-524 of 524',
            '  [1] read: pkg/inbound.py lines 1-450 of 450',
            '  [2] read: pkg/outbound.py lines 1-450 of 450',
            '  [3] read: pkg/storage.py lines 1-450 of 450',
          ].join('\n'),
        },
        {
          role: 'assistant',
          content: opsBlock(dialect, [{ op: 'grep', path: 'pkg/commands.py', pattern: 'check_hibp_k_anonymity' }]),
        },
        {
          role: 'user',
          content: [
            resHeader,
            '',
            `\`\`\`${resFence}`,
            '[0] grep: {"pattern":"check_hibp_k_anonymity","matches":[{"path":"pkg/commands.py","line":101,"text":"def check_hibp_k_anonymity(password_sha1: str) -> int:"}]}',
            '```',
          ].join('\n'),
        },
      ],
    });
  }

  // Project ~`zeroCotRate` of tasks (INCLUDING `requireOps: false` prose-convergence & Next-Steps tasks!)
  // as `enable_thinking: false` (`zero-cot-conditioning`) so zero-CoT prose synthesis never drops `@sym:*` sentinels!
  const withZeroCot = [];
  for (const t of pool) {
    withZeroCot.push(t);
    if (
      zeroCotRate > 0 &&
      (t.requireOps !== false || t.category === 'anti-rep-convergence' || t.category === 'engineer-next-steps')
    ) {
      const h = crypto.createHash('sha256').update(t.id).digest();
      const forceAlways = [
        'multihunk-edits-payload',
        'grounded-spec',
        'regex-grep',
        'tx-sandbox-recovery',
        'implicit-tx-large-tree',
        'anti-rep-convergence',
      ].includes(t.category);
      if (forceAlways || h[0] / 255 < zeroCotRate) {
        withZeroCot.push({
          ...t,
          id: `${t.id}:nocot`,
          tags: [...new Set([...t.tags, 'zero-cot-conditioning'])],
          chat_template_kwargs: {
            ...t.chat_template_kwargs,
            enable_thinking: false,
          },
        });
      }
    }
  }

  let baseSelected = withZeroCot;
  if (count > 0 && count < withZeroCot.length) {
    // Stratified stride across categories so every slice stays represented even on `--count 40` smoke sweeps!
    const step = withZeroCot.length / count;
    const picked = [];
    for (let i = 0; i < count; i++) {
      picked.push(withZeroCot[Math.min(withZeroCot.length - 1, Math.floor(i * step))]);
    }
    baseSelected = picked;
  }

  const interleaveInto = (baseArr, extraArr) => {
    if (!extraArr.length) return baseArr;
    if (!baseArr.length) return [...extraArr];
    const out = [];
    let eIdx = 0;
    const stride = Math.max(1, baseArr.length / Math.max(1, extraArr.length));
    for (let i = 0; i < baseArr.length; i++) {
      out.push(baseArr[i]);
      while (eIdx < extraArr.length && i + 1 >= Math.floor((eIdx + 1) * stride)) {
        out.push(extraArr[eIdx++]);
      }
    }
    while (eIdx < extraArr.length) out.push(extraArr[eIdx++]);
    return out;
  };

  let workingPool = baseSelected;

  if (moonshinerSlice || moonshinerOnly) {
    const effSlice = moonshinerSlice || 'all';
    const wantMsCount = moonshinerOnly
      ? Math.max(1, count || 120)
      : Math.max(1, Math.round((count || workingPool.length) * Math.min(1, Math.max(0.05, moonshinerRatio))));
    const msHarvest = harvestMoonshinerTasks({
      seedsRoot: moonshinerDir || undefined,
      slice: effSlice,
      count: wantMsCount,
      dialect: 'bf_ops',
      codeMode: true,
    });
    if (moonshinerOnly) {
      workingPool = msHarvest.ok
        ? msHarvest.tasks.slice(0, count > 0 ? count : msHarvest.tasks.length)
        : [];
    } else if (msHarvest.ok && msHarvest.tasks.length > 0) {
      const keepCount = Math.max(0, (count || workingPool.length) - msHarvest.tasks.length);
      const trimmed = keepCount < workingPool.length ? workingPool.slice(0, keepCount) : workingPool;
      workingPool = interleaveInto(trimmed, msHarvest.tasks);
    }
  }

  if (fromSessions || sessionsOnly) {
    const effSessionsRoot = sessionsDir || path.join(resolveBaffleHome(), 'sessions');
    const wantSessCount = sessionsOnly
      ? Math.max(1, count || 240)
      : Math.max(1, Math.round((count || workingPool.length) * Math.min(1, Math.max(0.05, sessionsRatio))));
    const sessHarvest = harvestSessionScenarios({
      sessionsDir: effSessionsRoot,
      modelFilter: sessionModelFilter,
      verifiedOnly: verifiedSessionsOnly,
      maxTasks: wantSessCount,
    });
    if (sessionsOnly) {
      return count > 0 ? sessHarvest.rolloutTasks.slice(0, count) : sessHarvest.rolloutTasks;
    }
    if (sessHarvest.rolloutTasks.length > 0) {
      const keepCount = Math.max(0, (count || workingPool.length) - sessHarvest.rolloutTasks.length);
      const trimmed = keepCount < workingPool.length ? workingPool.slice(0, keepCount) : workingPool;
      workingPool = interleaveInto(trimmed, sessHarvest.rolloutTasks);
    }
  }

  return workingPool;
}

/**
 * Execute & grade a single candidate rollout against `task.files` and protocol invariants.
 */
export function evaluateRolloutCandidate(task, cand) {
  const finishReason = String(cand?.finishReason || 'stop');
  if (finishReason.startsWith('http_') || finishReason.startsWith('err:')) {
    const errReason = finishReason.split(':', 1)[0];
    return {
      valid: false,
      perfect: false,
      repaired: false,
      styleNotes: [],
      styleOnlyFailure: false,
      reward: -1,
      reason: errReason,
      reasons: [errReason],
      hardReasons: [errReason],
      cleanBody: '',
      thinking: '',
      recoverableError: '',
      concisenessCost: 0,
    };
  }
  if (finishReason === 'length') {
    return {
      valid: false,
      perfect: false,
      repaired: false,
      styleNotes: [],
      styleOnlyFailure: false,
      reward: 0,
      reason: 'hit_max_tokens_length',
      reasons: ['hit_max_tokens_length'],
      hardReasons: ['hit_max_tokens_length'],
      cleanBody: '',
      thinking: '',
      recoverableError: '',
      concisenessCost: 0,
    };
  }

  const rawText = String(cand?.text || '');
  const stripped = stripResidualThinkTags(rawText);
  const thinking = sanitizeReasoningContent(String(cand?.thinking || stripped.extractedThink || '').trim());
  let cleanBody = stripped.cleanText.trim();
  let bodyRewritten = false;
  if (cleanBody.includes('DSML')) {
    const dsmlRes = transpileDsmlToBfOps(cleanBody, { dialect: task.dialect || 'bf_ops' });
    if (dsmlRes.transpiled && dsmlRes.text !== cleanBody) {
      cleanBody = dsmlRes.text;
      bodyRewritten = true;
    }
  }
  if (!cleanBody) {
    return {
      valid: false,
      perfect: false,
      repaired: false,
      styleNotes: [],
      styleOnlyFailure: false,
      reward: 0,
      reason: 'empty_visible_body',
      reasons: ['empty_visible_body'],
      hardReasons: ['empty_visible_body'],
      cleanBody: '',
      thinking,
      recoverableError: '',
      concisenessCost: Math.round(thinking.length * 0.25),
    };
  }

  const scored = scoreCompletion(cleanBody, {
    files: task.files,
    priorMessages: task.messages,
    alreadyReadPaths: task.alreadyReadPaths,
    compactedStubPaths: task.compactedStubPaths,
    maxUnslicedReads: task.maxUnslicedReads,
    maxReadBytes: task.maxReadBytes,
    maxTxReturnChars: task.maxTxReturnChars,
    expectedSentinels: task.expectedSentinels,
    requireOps: task.requireOps,
    requireTx: task.requireTx,
    requireNextSteps: task.requireNextSteps,
    forbidFileMutations: task.forbidFileMutations,
    forbidOps: task.forbidOps,
    codeMode: task.codeMode,
    platform: task.platform,
    mustContain: task.mustContain,
    mustNotContain: task.mustNotContain,
    minReplaceHunks: task.minReplaceHunks,
    verifyPostState: task.verifyPostState,
  });

  const hardReasons = Array.isArray(scored.hardReasons)
    ? scored.hardReasons
    : Array.isArray(scored.reasons)
      ? scored.reasons
      : [];
  const styleNotes = Array.isArray(scored.styleNotes) ? scored.styleNotes : [];
  const actionMatch = task.requireOps === false ? !scored.emittedOps : Boolean(scored.emittedOps);
  // Execution-verified perfect gate: `1.10` native canonical (or `>= 1.05` after deterministic style normalization)
  // with zero hard execution/protocol errors!
  const perfect = Boolean(
    scored.validProtocol &&
      actionMatch &&
      !scored.cotLeak &&
      scored.reward >= 1.05 &&
      hardReasons.length === 0,
  );

  // When a candidate passed execution after a deterministic procedural normalization (inline `\n` payload lift,
  // benign delimiter/auto-close recovery, or double-escaped `tx` regex repair), canonicalize `cleanBody` into
  // `--baffle:p1--` / `--davai:p1--` payload blocks with repaired `tx` code so SFT `chosen` always teaches clean form
  // while preserving `thinking` (`reasoning_content`) verbatim!
  if (scored.repaired && Array.isArray(scored.ops) && scored.ops.length > 0) {
    const { prose } = scanBlocks(cleanBody);
    const dialect =
      task.dialect || (cleanBody.includes('```da_ops') ? 'da_ops' : 'bf_ops');
    const canonicalBody = renderCanonicalBfOps(scored.ops, { dialect, prose });
    if (canonicalBody !== cleanBody) {
      cleanBody = canonicalBody;
      bodyRewritten = true;
    }
  }

  // Extract a realistic Turn-2 `da_results`/`bf_results` error message if Turn 1 emitted ops that failed sandbox/replace/grep/context-budget checks!
  let recoverableError = '';
  if (!perfect && scored.emittedOps && hardReasons.length > 0) {
    const matchedErr = hardReasons.find(
      (r) =>
        r.startsWith('tx execution failed:') ||
        r.startsWith('tx syntax/async error:') ||
        r.startsWith('replace mismatch:') ||
        r.includes('without "regex": true') ||
        r.startsWith('hallucinated file path') ||
        r.includes('unrequested file mutation') ||
        r.startsWith('context-budget exceeded:') ||
        r.startsWith('duplicate read-only op') ||
        r.startsWith('redundant re-read of') ||
        r.startsWith('post-compaction context flood:'),
    );
    if (matchedErr) {
      recoverableError = matchedErr;
    }
  }

  const styleOnlyFailure = !perfect && hardReasons.length === 0 && styleNotes.length > 0;

  return {
    valid: scored.validProtocol && actionMatch,
    perfect,
    repaired: Boolean(scored.repaired),
    styleNotes,
    styleOnlyFailure,
    reward: scored.reward,
    reason: perfect ? 'ok' : hardReasons[0] || 'suboptimal_reward',
    reasons: hardReasons,
    hardReasons,
    cleanBody,
    thinking,
    recoverableError,
    // Only attach token-ID logprob sidecar when visible `cleanBody` was not rewritten by canonicalization,
    // preserving exact 1:1 vocabulary token-ID alignment (`tokenizer_free = true`)!
    ...(!bodyRewritten && cand?.logprobsSidecar ? { logprobsSidecar: cand.logprobsSidecar } : {}),
    concisenessCost: cleanBody.length + Math.round(thinking.length * 0.25),
  };
}

/**
 * Select the shortest execution-verified winner (`sftRow`), optional on-policy preference pair (`dpoPair`),
 * optional Turn-2 recovery seed (`recoveryTask`), and optional opt-in Shared-CoT minimal synthetic correction
 * (`syntheticCorrection`) across $K$ rollouts of `task`.
 */
export function selectBestRolloutForTask(
  task,
  candidates = [],
  { allowCanonicalFallback = false, enableSyntheticCorrections = false } = {},
) {
  const evaluated = candidates.map((c) => evaluateRolloutCandidate(task, c));
  const wantZeroCot = task.chat_template_kwargs?.enable_thinking === false;

  const winners = evaluated
    .map((ev, idx) => ({ ev, raw: candidates[idx], idx }))
    .filter((x) => x.ev.perfect)
    .sort((a, b) => {
      // On thinking rows (`enable_thinking !== false`), prefer winners that actually emitted a clean `<think>` trace
      if (!wantZeroCot) {
        const aHasCot = (a.ev.thinking?.length || 0) > 0 ? 0 : 1;
        const bHasCot = (b.ev.thinking?.length || 0) > 0 ? 0 : 1;
        if (aHasCot !== bHasCot) return aHasCot - bHasCot;
      }
      // Prefer natively canonical (`1.10`, zero style repairs) over harness-normalized (`1.05`) when both exist
      const aRep = a.ev.repaired ? 1 : 0;
      const bRep = b.ev.repaired ? 1 : 0;
      if (aRep !== bRep) return aRep - bRep;
      return a.ev.concisenessCost - b.ev.concisenessCost;
    });

  // Never include style-only defects in DPO `losers` — DPO only contrasts genuine hard/semantic execution failures!
  const losers = evaluated
    .map((ev, idx) => ({ ev, raw: candidates[idx], idx }))
    .filter(
      (x) =>
        !x.ev.perfect &&
        !x.ev.styleOnlyFailure &&
        (x.ev.hardReasons?.length || 0) > 0 &&
        (x.ev.cleanBody?.length || 0) > 0 &&
        x.ev.reward <= 0.85,
    );

  // When `0/K` on-policy candidates solve a blind-spot task (`implicit-tx`, `:nocot` prose convergence,
  // `regex-grep`, `multihunk`, `grounded-spec`, or `tx-sandbox-recovery`), verify & rescue with `canonicalFallback`
  // so `0/K` blind spots never starve out of the RFT dataset!
  let rescuedByCanonical = false;
  let chosenEv = winners.length > 0 ? winners[0].ev : null;
  if (!chosenEv && allowCanonicalFallback && task?.canonicalFallback?.text) {
    const canonEv = evaluateRolloutCandidate(task, {
      finishReason: 'stop',
      thinking: wantZeroCot ? '' : task.canonicalFallback.thinking || '',
      text: task.canonicalFallback.text,
    });
    if (canonEv.perfect) {
      chosenEv = canonEv;
      rescuedByCanonical = true;
    }
  }

  let sftRow = null;
  let dpoPair = null;
  if (chosenEv) {
    const best = chosenEv;
    const asstMsg = {
      role: 'assistant',
      content: best.cleanBody,
      ...(!wantZeroCot && best.thinking ? { reasoning_content: best.thinking } : {}),
    };
    const outTags = [
      ...new Set([
        ...(task.tags || []),
        'sovereign',
        ...(rescuedByCanonical ? ['canonical-rescue'] : []),
        ...(!wantZeroCot && best.thinking ? ['has-cot'] : []),
      ]),
    ];
    sftRow = {
      source: rescuedByCanonical ? `rollout_rescue:${task.id}` : `rollout:${task.id}`,
      harness: task.harness || (task.dialect === 'da_ops' ? 'davai' : 'baffle'),
      dialect: task.dialect || 'da_ops',
      tags: outTags,
      chat_template_kwargs: task.chat_template_kwargs,
      ...(best.logprobsSidecar ? { logprobs_sidecar: best.logprobsSidecar } : {}),
      messages: [...task.messages, asstMsg],
    };

    if (losers.length > 0) {
      // Pick the cleanest hard execution failure from the model's OWN distribution for optional on-policy cDPO
      const worstExec =
        losers.find((l) => l.ev.recoverableError) ||
        losers.sort((a, b) => a.ev.reward - b.ev.reward)[0];
      if (worstExec && worstExec.ev.cleanBody !== best.cleanBody) {
        dpoPair = {
          source: `rollout:${task.id}`,
          harness: sftRow.harness,
          tags: outTags,
          chat_template_kwargs: task.chat_template_kwargs,
          failureMode: `onpolicy:${worstExec.ev.reason.slice(0, 48)}`,
          prompt: task.messages,
          chosen: best.cleanBody,
          ...(!wantZeroCot && best.thinking ? { chosenReasoning: best.thinking } : {}),
          rejected: worstExec.ev.cleanBody,
        };
      }
    }
  }

  // Construct a live Turn-2 CoW sandbox recovery task whenever any candidate produced a concrete sandbox error
  // on a single-turn task (so Turn 1 `badBody` is masked to `-100` under `--cot keep` and Turn 2 fixes it!).
  let recoveryTask = null;
  const isSingleTurn = task.messages.filter((m) => m.role === 'assistant').length === 0;
  const recoverable = losers.find((l) => l.ev.recoverableError);
  if (isSingleTurn && recoverable && task.requireOps !== false) {
    const errClean = recoverable.ev.recoverableError
      .replace(/^tx execution failed:\s*/i, '')
      .replace(/^tx syntax\/async error:\s*/i, 'SyntaxError: ');
    const resFence = task.dialect === 'da_ops' ? 'da_results' : 'bf_results';
    const opLabel = task.requireTx || recoverable.ev.cleanBody.includes('"tx"') ? 'tx' : 'replace';
    const errMsg =
      task.dialect === 'da_ops'
        ? `Results of your da_ops batch — the authoritative record of what happened on disk, not what you expected to happen. Continue the task, or state your conclusion if it is done.\n\n\`\`\`${resFence}\n[0] ${opLabel}: ${errClean} (nothing was applied)\n\`\`\``
        : `\`\`\`${resFence}\n[0] ${opLabel}: ERROR ${errClean} (batch aborted — zero files modified)\n\`\`\``;

    recoveryTask = {
      ...task,
      id: `${task.id}:live_turn2`,
      category: 'tx-sandbox-recovery',
      tags: [...new Set([...(task.tags || []), 'tx-sandbox-recovery', 'multi-turn'])],
      messages: [
        ...task.messages,
        { role: 'assistant', content: recoverable.ev.cleanBody },
        { role: 'user', content: errMsg },
      ],
    };
  }

  // Opt-in Shared-CoT Minimal Synthetic Corrections (`synthetic_corrections.js` — Moonshiner Pattern C):
  // Fires ONLY on never-accepted on-policy tasks (`winners.length === 0`), keeps `reasoning_content`
  // byte-for-byte frozen, and routes the repaired SFT row strictly to an isolated companion file!
  let syntheticCorrection = null;
  if (enableSyntheticCorrections && winners.length === 0 && !wantZeroCot) {
    const corr = harvestSyntheticCorrectionForTask(task, candidates, evaluated);
    if (corr.repaired) {
      syntheticCorrection = corr;
    }
  }

  return {
    accepted: Boolean(sftRow),
    rescuedByCanonical,
    passCount: winners.length,
    totalCandidates: candidates.length,
    sftRow,
    dpoPair,
    recoveryTask,
    syntheticCorrection,
    evaluated,
  };
}

/**
 * Scrub historical assistant turns inside long-context replay rows so earlier pre-v3 habits
 * (inline `\n` JSON strings or `grep` `a|b` alternations missing `"regex": true`) never leak back
 * into RFT context conditioning!
 */
export function sanitizeReplayAssistantTurn(assistantText, fallbackDialect = 'da_ops') {
  const raw = String(assistantText || '');
  if (!raw.includes('```bf_ops') && !raw.includes('```da_ops')) return raw;

  const dialect = raw.includes('```bf_ops') ? 'bf_ops' : fallbackDialect === 'bf_ops' ? 'bf_ops' : 'da_ops';
  let cur = canonicalizeMultilinePayloads(raw, { dialect, minNewlines: 1 }) || raw;

  // Auto-inject `"regex": true` on any `grep` op using unescaped `|` alternation without `regex: true`
  const ex = extractBfOps(cur);
  if (
    !ex.parseError &&
    Array.isArray(ex.ops) &&
    ex.ops.some(
      (o) =>
        o?.op === 'grep' &&
        !o.regex &&
        typeof o.pattern === 'string' &&
        /(?<!\\)\|/.test(o.pattern) &&
        /[A-Za-z0-9_'"/]\s*\|\s*[A-Za-z0-9_'"/]/.test(o.pattern),
    )
  ) {
    cur = cur.replace(/("op"\s*:\s*"grep"\s*,\s*(?:"path"\s*:\s*"[^"]*"\s*,\s*)?"pattern"\s*:\s*"(?:\\.|[^"\\])*\|(?:\\.|[^"\\])*")(?![^}]*"regex"\s*:)/g, '$1, "regex": true');
  }
  return cur;
}

function isCleanReplayCandidate(row) {
  if (!row || !Array.isArray(row.messages) || row.messages.length === 0) return false;
  for (const m of row.messages) {
    if (!m || m.role !== 'assistant') continue;
    const c = String(m.content || '');
    if (LEAKED_PLAINTEXT_COT_RE.test(c)) return false;
    const stripped = stripResidualThinkTags(c);
    if (!stripped.cleanText.trim()) return false;
  }
  return true;
}

function sanitizeReplayRow(row) {
  if (!row || !Array.isArray(row.messages)) return row;
  const dialect = row.dialect === 'bf_ops' ? 'bf_ops' : 'da_ops';
  return {
    ...row,
    messages: row.messages.map((m) => {
      if (!m || m.role !== 'assistant' || typeof m.content !== 'string') return m;
      const stripped = stripResidualThinkTags(m.content);
      const cleanContent = sanitizeReplayAssistantTurn(stripped.cleanText, dialect);
      if (typeof m.reasoning_content === 'string') {
        const cleanRc = sanitizeReasoningContent(m.reasoning_content);
        if (cleanRc) return { ...m, content: cleanContent, reasoning_content: cleanRc };
        const rest = { ...m, content: cleanContent };
        delete rest.reasoning_content;
        return rest;
      }
      return { ...m, content: cleanContent };
    }),
  };
}

/**
 * Interleave `replayRatio` (e.g. `0.35`) stratified rows from `replayFile` (`sft_tx_64ctx.jsonl`)
 * into `onPolicyRows` so Phase 3 RFT preserves 64k Global NoPE long-context attention & general Q&A restraint.
 */
export function blendOnPolicyWithReplay(onPolicyRows = [], replayFile = '', replayRatio = 0.35) {
  const effRatio = Math.min(0.8, Math.max(0, Number(replayRatio || 0)));
  if (!onPolicyRows.length || effRatio <= 0 || !replayFile || !fs.existsSync(replayFile)) {
    return { rows: [...onPolicyRows], replayAdded: 0 };
  }

  const seenHashes = new Set(onPolicyRows.map((r) => hashConversationMessages(r.messages)));
  const longPool = [];
  const otherPool = [];
  for (const ln of fs.readFileSync(replayFile, 'utf8').split(/\r?\n/)) {
    if (!ln.trim()) continue;
    try {
      const row = JSON.parse(ln);
      if (!isCleanReplayCandidate(row)) continue;
      const h = hashConversationMessages(row.messages);
      if (seenHashes.has(h)) continue;
      seenHashes.add(h);
      if ((row.tags || []).includes('long-ctx')) longPool.push(row);
      else otherPool.push(row);
    } catch {
      /* skip */
    }
  }

  // Prioritize 65% `long-ctx` (`16k-64k`) + 35% grounded prose/ops replay, preferring distinct session
  // `source`s first so overlapping prefixes of the same 200k-char transcript aren't sampled twice.
  const interleavePools = (lp, op) => {
    const out = [];
    const maxLen = Math.max(lp.length, op.length);
    for (let i = 0; i < maxLen; i++) {
      if (i < lp.length) out.push(lp[i]);
      if (i % 2 === 0 && i / 2 < op.length) out.push(op[i / 2]);
    }
    return out;
  };
  const rawInterleaved = interleavePools(longPool, otherPool);
  if (!rawInterleaved.length) return { rows: [...onPolicyRows], replayAdded: 0 };

  const uniqueSourcePool = [];
  const overflowSourcePool = [];
  const seenSources = new Set();
  for (const r of rawInterleaved) {
    const srcKey = r.source ? String(r.source) : '';
    if (srcKey && seenSources.has(srcKey)) {
      overflowSourcePool.push(r);
    } else {
      if (srcKey) seenSources.add(srcKey);
      uniqueSourcePool.push(r);
    }
  }

  const targetCount = Math.min(
    rawInterleaved.length,
    Math.max(1, Math.round((onPolicyRows.length * effRatio) / Math.max(0.05, 1 - effRatio))),
  );
  const orderedPool =
    uniqueSourcePool.length >= targetCount
      ? uniqueSourcePool
      : [...uniqueSourcePool, ...overflowSourcePool];

  const wantReplay = Math.min(orderedPool.length, targetCount);
  const stride = orderedPool.length / wantReplay;
  const chosenReplay = [];
  const pickedIndices = new Set();
  for (let i = 0; i < wantReplay; i++) {
    let pickIdx = Math.min(orderedPool.length - 1, Math.floor(i * stride));
    while (pickedIndices.has(pickIdx) && pickIdx + 1 < orderedPool.length) pickIdx++;
    pickedIndices.add(pickIdx);
    // Lazily sanitize ONLY the selected replay rows (rather than all 1,663 rows / 14,520 ops turns)!
    chosenReplay.push(sanitizeReplayRow(orderedPool[pickIdx]));
  }

  const blended = [];
  let ri = 0;
  const step = onPolicyRows.length / Math.max(1, chosenReplay.length);
  for (let i = 0; i < onPolicyRows.length; i++) {
    blended.push(onPolicyRows[i]);
    while (ri < chosenReplay.length && i + 1 >= Math.floor((ri + 1) * step)) {
      blended.push(chosenReplay[ri++]);
    }
  }
  while (ri < chosenReplay.length) blended.push(chosenReplay[ri++]);

  return { rows: blended, replayAdded: chosenReplay.length };
}

export function parseForgeRolloutArgs(argv = [], { home = resolveBaffleHome() } = {}) {
  const dataDir = path.join(home, 'forge_data');
  let modelRaw = 'ripple-65b-preview';
  let lora = DEFAULT_RIPPLE_INSTRUCT_ADAPTER;
  let explicitLora = false;
  let gpu = '';
  let count = 400;
  let samples = 6;
  let concurrency = 48;
  let maxTokens = 4096;
  let explicitMaxTokens = false;
  let temperature = null;
  let reasoningEffort = 'low';
  let explicitEffort = false;
  let allowDsml = false;
  let replayRatio = 0.35;
  let explicitReplayRatio = false;
  let replayFile = path.join(dataDir, 'sft_tx_64ctx.jsonl');
  let outRft = path.join(dataDir, 'sft_onpolicy_rft.jsonl');
  let outBlended = path.join(dataDir, 'sft_onpolicy_rft_v7.jsonl');
  let outDpo = path.join(dataDir, 'dpo_onpolicy.jsonl');
  let outCorrections = path.join(dataDir, 'sft_synthetic_corrections.jsonl');
  let moonshinerSlice = ''; // '' | 'all' | 'systems' | 'behavior'
  let moonshinerDir = '';
  let moonshinerOnly = false;
  let moonshinerRatio = 0.4;
  let fromSessions = false;
  let sessionsOnly = false;
  let sessionsRatio = 0.35;
  let sessionsDir = path.join(home, 'sessions');
  let sessionModelFilter = '';
  let verifiedSessionsOnly = false;
  let logprobsTopK = 0;
  let logprobsDir = '';
  let syntheticCorrections = false;
  let turn2Recovery = true;
  let maxRecovery = 48;
  let canonicalFallback = true;
  let append = false;
  let noReplyCache = false;
  let noTui = false;
  let dryRun = false;

  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '-m' || a === '--model') modelRaw = argv[++i] || modelRaw;
    else if (a === '--lora' || a === '--adapter' || a === '--checkpoint') {
      lora = argv[++i] ?? '';
      explicitLora = true;
    } else if (a === '--base') {
      lora = '';
      explicitLora = true;
    } else if (a === '--gpu' || a === '--modal') gpu = argv[++i] || gpu;
    else if (a === '--count' || a === '-n') count = Math.max(1, Number(argv[++i] || count));
    else if (a === '-k' || a === '--samples' || a === '--k') samples = Math.max(1, Number(argv[++i] || samples));
    else if (a === '--concurrency') concurrency = Math.max(1, Number(argv[++i] || concurrency));
    else if (a === '--max-tokens') {
      maxTokens = Math.max(512, Number(argv[++i] || maxTokens));
      explicitMaxTokens = true;
    } else if (a === '--temp' || a === '--temperature') temperature = Number(argv[++i]);
    else if (a === '--effort' || a === '--reasoning-effort') {
      reasoningEffort = String(argv[++i] || reasoningEffort).trim();
      explicitEffort = true;
    }
    else if (a === '--allow-dsml') allowDsml = true;
    else if (a === '--replay-ratio') {
      replayRatio = Math.min(0.8, Math.max(0, Number(argv[++i] ?? replayRatio)));
      explicitReplayRatio = true;
    } else if (a === '--replay-file') replayFile = argv[++i] || replayFile;
    else if (a === '--out') outRft = argv[++i] || outRft;
    else if (a === '--out-blended') outBlended = argv[++i] || outBlended;
    else if (a === '--out-dpo') outDpo = argv[++i] || outDpo;
    else if (a === '--out-corrections') outCorrections = argv[++i] || outCorrections;
    else if (a === '--synthetic-corrections') syntheticCorrections = true;
    else if (a === '--no-synthetic-corrections') syntheticCorrections = false;
    else if (a === '--moonshiner') {
      const maybeSlice = argv[i + 1] && !argv[i + 1].startsWith('-') ? String(argv[++i]).toLowerCase() : 'all';
      moonshinerSlice = ['all', 'systems', 'behavior'].includes(maybeSlice) ? maybeSlice : 'all';
    } else if (a === '--moonshiner-dir') {
      moonshinerDir = argv[++i] || '';
      if (!moonshinerSlice) moonshinerSlice = 'all';
    } else if (a === '--moonshiner-only') {
      moonshinerOnly = true;
      if (!moonshinerSlice) moonshinerSlice = 'all';
    } else if (a === '--moonshiner-ratio') {
      moonshinerRatio = Math.min(1, Math.max(0.05, Number(argv[++i] ?? moonshinerRatio)));
      if (!moonshinerSlice) moonshinerSlice = 'all';
    } else if (a === '--from-sessions' || a === '--workstyle') {
      fromSessions = true;
    } else if (a === '--sessions-only' || a === '--workstyle-only') {
      fromSessions = true;
      sessionsOnly = true;
    } else if (a === '--sessions-ratio' || a === '--workstyle-ratio') {
      fromSessions = true;
      sessionsRatio = Math.min(1, Math.max(0.05, Number(argv[++i] ?? sessionsRatio)));
    } else if (a === '--sessions-dir') {
      fromSessions = true;
      sessionsDir = path.resolve(argv[++i] || sessionsDir);
    } else if (a === '--teacher-model' || a === '--session-model') {
      fromSessions = true;
      sessionModelFilter = String(argv[++i] || '').trim();
    } else if (a === '--verified-sessions-only' || a === '--verified-only') {
      fromSessions = true;
      verifiedSessionsOnly = true;
    } else if (a === '--logprobs-topk' || a === '--logprobs') {
      const rawK = argv[i + 1] && !argv[i + 1].startsWith('-') ? Number(argv[++i]) : 64;
      logprobsTopK = Math.max(1, Math.min(256, Math.trunc(rawK || 64)));
    } else if (a === '--logprobs-dir') {
      logprobsDir = argv[++i] || '';
    } else if (a === '--no-turn2-recovery') turn2Recovery = false;
    else if (a === '--max-recovery') maxRecovery = Math.max(0, Number(argv[++i] ?? maxRecovery));
    else if (a === '--no-canonical-fallback' || a === '--strict-onpolicy-only') canonicalFallback = false;
    else if (a === '--append') append = true;
    else if (a === '--overwrite') append = false;
    else if (a === '--no-reply-cache' || a === '--no-cache' || a === '--fresh') noReplyCache = true;
    else if (a === '--plain' || a === '--no-tui') noTui = true;
    else if (a === '--dry-run') dryRun = true;
  }

  const model = resolveHfModelId(modelRaw);
  const spec = getModelSpec(model);
  const isNonRipple = spec.family && !spec.family.startsWith('ripple');
  if (isNonRipple) {
    if (!explicitLora) {
      lora = spec.defaultAdapter || '';
    }
    if (!explicitEffort && spec.defaultReasoningEffort) {
      reasoningEffort = spec.defaultReasoningEffort;
    }
    if (spec.family === 'muse_glimmer') {
      if (!explicitMaxTokens) maxTokens = 16384;
      // Do not blend Ripple's `sft_tx_64ctx.jsonl` (`da_ops` + stripped historical `<think>`) into
      // native `to=self` Muse-Glimmer RFT unless `--replay-ratio` was explicitly requested!
      if (!explicitReplayRatio) replayRatio = 0;
    }
  }
  const resolvedGpu = gpu || (model.toLowerCase().includes('ripple-65b') ? '1xb300' : defaultGpuForModel(model));
  const resolvedTemp =
    typeof temperature === 'number' && Number.isFinite(temperature)
      ? temperature
      : model.toLowerCase().includes('deepseek-v4')
        ? 1.0
        : 0.6;

  return {
    home,
    dataDir,
    model,
    lora,
    gpu: resolvedGpu,
    count,
    samples,
    concurrency,
    maxTokens,
    temperature: resolvedTemp,
    reasoningEffort,
    allowDsml,
    replayRatio,
    replayFile,
    outRft,
    outBlended,
    outDpo,
    outCorrections,
    moonshinerSlice,
    moonshinerDir,
    moonshinerOnly,
    moonshinerRatio,
    fromSessions,
    sessionsOnly,
    sessionsRatio,
    sessionsDir,
    sessionModelFilter,
    verifiedSessionsOnly,
    logprobsTopK,
    logprobsDir: logprobsDir || (logprobsTopK > 0 ? path.join(path.dirname(outRft), 'logprobs') : ''),
    syntheticCorrections,
    turn2Recovery,
    maxRecovery,
    canonicalFallback,
    append,
    noReplyCache,
    noTui,
    dryRun,
  };
}

export function formatForgeRolloutDryRun(cfg) {
  const tasks = buildRolloutTasks({
    count: cfg.count,
    moonshinerSlice: cfg.moonshinerSlice,
    moonshinerDir: cfg.moonshinerDir,
    moonshinerOnly: cfg.moonshinerOnly,
    moonshinerRatio: cfg.moonshinerRatio,
    fromSessions: cfg.fromSessions,
    sessionsOnly: cfg.sessionsOnly,
    sessionsRatio: cfg.sessionsRatio,
    sessionsDir: cfg.sessionsDir,
    sessionModelFilter: cfg.sessionModelFilter,
    verifiedSessionsOnly: cfg.verifiedSessionsOnly,
  });
  const byCat = {};
  let zeroCot = 0;
  for (const t of tasks) {
    byCat[t.category] = (byCat[t.category] || 0) + 1;
    if (t.chat_template_kwargs?.enable_thinking === false) zeroCot++;
  }
  const catStr = Object.entries(byCat)
    .map(([k, n]) => `${k}=${n}`)
    .join(', ');
  const replayNote =
    cfg.replayRatio > 0 && fs.existsSync(cfg.replayFile)
      ? `${Math.round(cfg.replayRatio * 100)}% from ${cfg.replayFile}`
      : 'disabled';
  return (
    `Baffle Forge On-Policy Execution-Verified Rollout Generator (Phase 3 RFT)\n` +
    `  Policy Model : ${cfg.model}${cfg.lora ? ` (checkpoint=${cfg.lora})` : ' (base)'} @ Modal ${cfg.gpu.toUpperCase()}\n` +
    `  Task Pool    : ${tasks.length} grounded workspace snapshots (${zeroCot} zero-CoT) [${catStr}]\n` +
    `  Sampling     : K=${cfg.samples} rollouts/task (${tasks.length * cfg.samples} completions) · temp=${cfg.temperature} · effort=${cfg.reasoningEffort || 'low'}${cfg.allowDsml ? ' · allowDsml=on' : ''}${cfg.logprobsTopK > 0 ? ` · logprobsTopK=${cfg.logprobsTopK}` : ''} · concurrency=${cfg.concurrency} · maxTokens=${cfg.maxTokens}\n` +
    `  Turn-2 CoW   : ${cfg.turn2Recovery ? `enabled (up to ${cfg.maxRecovery} live Turn-1 sandbox failures re-sampled & loss-masked)` : 'disabled'}\n` +
    `  0/K Rescue   : ${cfg.canonicalFallback !== false ? 'enabled (V8-verified canonical fallback on 0/K blind spots)' : 'disabled'}\n` +
    `  Synth Repair : ${cfg.syntheticCorrections ? `enabled (reasoning-frozen companion -> ${cfg.outCorrections})` : 'disabled (--synthetic-corrections to enable)'}\n` +
    `  Outputs      : winners -> ${cfg.outRft}\n` +
    `                 blended -> ${cfg.outBlended} (blended w/ ${replayNote})\n` +
    `                 on-DPO  -> ${cfg.outDpo}\n`
  );
}

export class ForgeRolloutController extends EventEmitter {
  constructor(cfg) {
    super();
    this.cfg = cfg;
    this.modalAppId = null;
  }

  async #runVllmBatch(prompts, samplesPerPrompt) {
    const { cfg } = this;
    const runner = cfg.modalRunnerOverride || resolveModalRunner();
    const modalArgs = runner.prefixArgs.map((x) => (x.endsWith('ephemeral_vllm.py') ? DISTILL_SCRIPT : x));
    if (!cfg.modalRunnerOverride && runner.prefixArgs[0] === '-m') setModalPythonCmd(runner.cmd);
    const hfTok = discoverLocalHfToken({ home: cfg.home });

    fs.mkdirSync(cfg.dataDir, { recursive: true });
    const promptsTmp = path.join(cfg.dataDir, `_rollout_prompts_${process.pid}.jsonl`);
    const repliesTmp = path.join(cfg.dataDir, `_rollout_replies_${process.pid}.jsonl`);
    fs.writeFileSync(
      promptsTmp,
      prompts
        .map((t) =>
          JSON.stringify({
            seedId: t.id,
            temperature: cfg.temperature,
            ...(cfg.reasoningEffort ? { reasoning_effort: cfg.reasoningEffort } : {}),
            ...(cfg.allowDsml ? { allow_dsml: true } : {}),
            chat_template_kwargs: t.chat_template_kwargs,
            messages: t.messages,
          }),
        )
        .join('\n') + '\n',
      'utf8',
    );

    const teachersSpec = [
      {
        model: cfg.model,
        gpu: cfg.gpu,
        ...(cfg.lora ? { lora: cfg.lora } : {}),
      },
    ];

    try {
      await new Promise((resolve, reject) => {
        const child = spawn(
          runner.cmd,
          [
            ...(runner.prefixArgs[0] === '-m' ? ['-W', 'ignore'] : []),
            ...modalArgs,
            '--prompts-file',
            promptsTmp,
            '--out-file',
            repliesTmp,
            '--teachers-json',
            JSON.stringify(teachersSpec),
            '--samples-per-teacher',
            String(samplesPerPrompt),
            '--concurrency',
            String(cfg.concurrency),
            '--max-tokens',
            String(cfg.maxTokens),
            '--explicit-max-tokens',
            ...(cfg.logprobsTopK > 0
              ? ['--logprobs-top-k', String(cfg.logprobsTopK), '--logprobs-dir', String(cfg.logprobsDir)]
              : []),
            ...(cfg.noReplyCache ? ['--no-reply-cache'] : []),
          ],
          {
            stdio: ['ignore', 'pipe', 'pipe'],
            windowsHide: true,
            env: {
              ...process.env,
              PYTHONUTF8: '1',
              PYTHONIOENCODING: 'utf-8',
              ...(hfTok ? { BAFFLE_HF_TOKEN: hfTok, HF_TOKEN: hfTok } : {}),
            },
          },
        );
        if (child.pid) trackModalChildPid(child.pid);
        let settled = false;
        let sawOutputWritten = false;
        let sawAppCompleted = false;
        let exitGraceTimer = null;

        const finishBatch = (err = null) => {
          if (settled) return;
          settled = true;
          if (exitGraceTimer) clearTimeout(exitGraceTimer);
          if (child.pid) untrackModalChildPid(child.pid);
          if (this.modalAppId) {
            untrackModalAppId(this.modalAppId);
            this.modalAppId = null;
          }
          if (err) reject(err);
          else resolve();
        };

        const armWindowsExitWatchdog = () => {
          if (settled || exitGraceTimer) return;
          if ((sawOutputWritten || sawAppCompleted) && fs.existsSync(repliesTmp) && fs.statSync(repliesTmp).size > 0) {
            // On Windows, `python -m modal run` occasionally hangs in asyncio/gRPC thread teardown AFTER
            // `out_file` is written and `✓ App completed.` is printed. Give it 3s to exit naturally, then reap PID!
            exitGraceTimer = setTimeout(() => {
              if (settled) return;
              try {
                child.kill();
              } catch {
                /* ignore */
              }
              finishBatch(null);
            }, 3000);
            exitGraceTimer.unref?.();
          }
        };

        const onData = (buf) => {
          for (const raw of buf.toString('utf8').split(/\r?\n/)) {
            const clean = raw.trim();
            if (!clean) continue;
            if (clean.startsWith('BAFFLE_DISTILL_OUTPUT_WRITTEN ')) {
              sawOutputWritten = true;
              armWindowsExitWatchdog();
              continue;
            }
            if (clean.includes('App completed.') || clean.includes('Stopping app - local entrypoint completed')) {
              sawAppCompleted = true;
              armWindowsExitWatchdog();
            }
            const appM = /\b(ap-[A-Za-z0-9]{12,})\b/.exec(clean);
            if (appM && !this.modalAppId) {
              this.modalAppId = appM[1];
              trackModalAppId(this.modalAppId);
            }
            this.emit('log', clean);
          }
        };
        child.stdout.on('data', onData);
        child.stderr.on('data', onData);
        child.on('error', (err) => finishBatch(err));
        child.on('close', (code) => {
          if (code === 0 || (sawOutputWritten && fs.existsSync(repliesTmp) && fs.statSync(repliesTmp).size > 0)) {
            finishBatch(null);
          } else {
            finishBatch(new Error(`forge_distill batch runner exited with code ${code}`));
          }
        });
      });

      const byId = new Map();
      if (fs.existsSync(repliesTmp)) {
        for (const ln of fs.readFileSync(repliesTmp, 'utf8').split(/\r?\n/)) {
          if (!ln.trim()) continue;
          try {
            const obj = JSON.parse(ln);
            byId.set(obj.seedId, obj.candidates || []);
          } catch {
            /* skip */
          }
        }
      }
      return byId;
    } finally {
      for (const fp of [promptsTmp, repliesTmp]) {
        try {
          if (fs.existsSync(fp)) fs.unlinkSync(fp);
        } catch {
          /* ignore */
        }
      }
    }
  }

  async run() {
    const { cfg } = this;
    const tasks = buildRolloutTasks({
      count: cfg.count,
      moonshinerSlice: cfg.moonshinerSlice,
      moonshinerDir: cfg.moonshinerDir,
      moonshinerOnly: cfg.moonshinerOnly,
      moonshinerRatio: cfg.moonshinerRatio,
      fromSessions: cfg.fromSessions,
      sessionsOnly: cfg.sessionsOnly,
      sessionsRatio: cfg.sessionsRatio,
      sessionsDir: cfg.sessionsDir,
      sessionModelFilter: cfg.sessionModelFilter,
      verifiedSessionsOnly: cfg.verifiedSessionsOnly,
    });
    this.emit(
      'log',
      `[rollout] Pass 1: sampling K=${cfg.samples} rollouts × ${tasks.length} grounded tasks from ${cfg.model}${cfg.lora ? `+${cfg.lora}` : ''} on ${cfg.gpu}…`,
    );

    const pass1Replies = await this.#runVllmBatch(tasks, cfg.samples);
    this.emit(
      'log',
      `[rollout] Pass 1 replies received (${pass1Replies.size}/${tasks.length} tasks) — verifying candidates in V8 sandbox…`,
    );

    const winners = [];
    const dpoPairs = [];
    const companionCorrections = [];
    let sharedCotDpoPairs = 0;
    const liveRecoveryQueue = [];
    const failureReasons = {};
    let pass1Solved = 0;
    let canonicalRescued = 0;
    const allowFallback = cfg.canonicalFallback !== false;

    for (const task of tasks) {
      const cands = pass1Replies.get(task.id) || [];
      const res = selectBestRolloutForTask(task, cands, {
        allowCanonicalFallback: allowFallback,
        enableSyntheticCorrections: Boolean(cfg.syntheticCorrections),
      });
      if (res.accepted && res.sftRow) {
        const v = validateDatasetRecord(res.sftRow, { kind: 'sft' });
        if (v.ok) {
          winners.push(res.sftRow);
          if (res.rescuedByCanonical) canonicalRescued++;
          else pass1Solved++;
        }
      } else {
        const topReason = res.evaluated[0]?.reason || 'no_candidates';
        failureReasons[topReason] = (failureReasons[topReason] || 0) + 1;
      }
      if (res.dpoPair && validateDatasetRecord(res.dpoPair, { kind: 'dpo' }).ok) {
        dpoPairs.push(res.dpoPair);
      }
      if (res.syntheticCorrection?.companionSftRow) {
        companionCorrections.push(res.syntheticCorrection.companionSftRow);
        if (
          res.syntheticCorrection.sharedCotDpoPair &&
          validateDatasetRecord(res.syntheticCorrection.sharedCotDpoPair, { kind: 'dpo' }).ok
        ) {
          dpoPairs.push(res.syntheticCorrection.sharedCotDpoPair);
          sharedCotDpoPairs++;
        }
      }
      if (cfg.turn2Recovery && res.recoveryTask && liveRecoveryQueue.length < cfg.maxRecovery) {
        liveRecoveryQueue.push(res.recoveryTask);
      }
    }

    if (canonicalRescued > 0) {
      this.emit(
        'log',
        `[rollout] Rescued ${canonicalRescued} 0/K blind-spot tasks via V8-verified canonicalFallback trajectories.`,
      );
    }

    let turn2Recovered = 0;
    if (cfg.turn2Recovery && liveRecoveryQueue.length > 0) {
      const k2 = Math.min(3, Math.max(2, Math.ceil(cfg.samples / 2)));
      this.emit(
        'log',
        `[rollout] Pass 2: sampling K=${k2} Turn-2 CoW recovery fixes across ${liveRecoveryQueue.length} live Turn-1 sandbox errors…`,
      );
      const pass2Replies = await this.#runVllmBatch(liveRecoveryQueue, k2);
      for (const rTask of liveRecoveryQueue) {
        const cands = pass2Replies.get(rTask.id) || [];
        const res = selectBestRolloutForTask(rTask, cands, { allowCanonicalFallback: allowFallback });
        if (res.accepted && res.sftRow && validateDatasetRecord(res.sftRow, { kind: 'sft' }).ok) {
          winners.push(res.sftRow);
          if (res.rescuedByCanonical) canonicalRescued++;
          else turn2Recovered++;
        }
      }
    }

    fs.mkdirSync(path.dirname(cfg.outRft), { recursive: true });
    fs.mkdirSync(path.dirname(cfg.outBlended), { recursive: true });
    fs.mkdirSync(path.dirname(cfg.outDpo), { recursive: true });

    const writeMode = cfg.append ? 'a' : 'w';
    fs.writeFileSync(cfg.outRft, winners.map((r) => JSON.stringify(r)).join('\n') + (winners.length ? '\n' : ''), {
      flag: writeMode,
    });
    fs.writeFileSync(cfg.outDpo, dpoPairs.map((p) => JSON.stringify(p)).join('\n') + (dpoPairs.length ? '\n' : ''), {
      flag: writeMode,
    });
    if (cfg.syntheticCorrections && cfg.outCorrections) {
      fs.mkdirSync(path.dirname(cfg.outCorrections), { recursive: true });
      fs.writeFileSync(
        cfg.outCorrections,
        companionCorrections.map((r) => JSON.stringify(r)).join('\n') + (companionCorrections.length ? '\n' : ''),
        { flag: writeMode },
      );
    }

    // Build ready-to-train `sft_onpolicy_rft_v3.jsonl` blending all saved on-policy RFT winners + `replayRatio` 64k replay!
    // NOTE: `companionCorrections` are intentionally NEVER blended into `outRft` or `outBlended` (Moonshiner isolation invariant).
    const allSavedRft = fs
      .readFileSync(cfg.outRft, 'utf8')
      .split(/\r?\n/)
      .filter(Boolean)
      .map((ln) => JSON.parse(ln));
    const blended = blendOnPolicyWithReplay(allSavedRft, cfg.replayFile, cfg.replayRatio);
    fs.writeFileSync(
      cfg.outBlended,
      blended.rows.map((r) => JSON.stringify(r)).join('\n') + (blended.rows.length ? '\n' : ''),
      'utf8',
    );

    return {
      totalTasks: tasks.length,
      samplesPerTask: cfg.samples,
      pass1Solved,
      canonicalRescued,
      passAtK: Number(((pass1Solved / Math.max(1, tasks.length)) * 100).toFixed(1)),
      liveRecoveryAttempted: liveRecoveryQueue.length,
      turn2Recovered,
      rftWinnersWritten: winners.length,
      blendedV3Total: blended.rows.length,
      replayAdded: blended.replayAdded,
      onPolicyDpoPairs: dpoPairs.length,
      syntheticCorrectionsWritten: companionCorrections.length,
      sharedCotDpoPairs,
      failureReasons,
      outRft: cfg.outRft,
      outBlended: cfg.outBlended,
      outDpo: cfg.outDpo,
      outCorrections: cfg.outCorrections,
    };
  }

  abort() {
    if (this.modalAppId) {
      const runner = resolveModalRunner();
      const pyCmd = runner.prefixArgs[0] === '-m' ? runner.cmd : null;
      if (pyCmd) stopModalAppsSync({ pyCmd, appIds: [this.modalAppId] });
      this.modalAppId = null;
    }
  }
}