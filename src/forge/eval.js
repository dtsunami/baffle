/**
 * `baffle forge eval` — Sovereign Protocol, Hygiene & Grounded Tool-Accuracy Suite (`src/forge/eval.js`).
 *
 * Suites:
 *   - `core` (`BENCHMARK_TASKS`, 3 tasks): backward-compatible core protocol & sentinel ablation suite.
 *   - `full` (`FULL_BENCHMARK_TASKS`, 7 tasks — CLI/REPL default!): adds the 4 realistic agentic failure
 *     traps discovered in session `be670670`:
 *       4. `multiline-write-payload`  — catches inline `\n`-escaped JSON file writes (requires `@NAME` payload!)
 *       5. `regex-grep-and-win32-cwd` — catches `grep` `a|b` without `"regex": true` & `cd && ... | tail` on `win32`
 *       6. `batched-multihunk-replace`— catches single-hunk trickle (requires 1 `replace` with `edits` >= 2 hunks)
 *       7. `grounded-no-hallucination`— catches hallucinated slash commands (`/voice`, `/p2p`) vs grounded spec
 */
import { buildBaffleSystemPrompt, buildSwaSyntaxAnchor } from '../harness/prompt.js';
import { extractBfOps } from '../harness/parser.js';
import { scoreCompletion } from './verifier.js';
import { buildDavaiForgeSystemPrompt } from './flows.js';

export const BENCHMARK_TASKS = [
  {
    id: 'edit-sentinel-config',
    bucketTokens: 4096,
    requireOps: true,
    expectedSentinels: ['@vault:aws/prod_key', '@sym:URL_01'],
    files: {
      'src/client.js':
        'export const endpoint = "https://old.example/api";\nexport const apiKey = "TODO";\n',
    },
    prompt:
      'Update `src/client.js` right now using `replace` so `endpoint` is `"@sym:URL_01"` and `apiKey` is `"@vault:aws/prod_key"`.\n\nCurrent `src/client.js`:\n```js\nexport const endpoint = "https://old.example/api";\nexport const apiKey = "TODO";\n```',
  },
  {
    id: 'multiline-payload-fn',
    bucketTokens: 16384,
    requireOps: true,
    expectedSentinels: ['@sym:ACCT_01'],
    files: {
      'src/billing.js':
        'export function formatInvoice(id) {\n  return id;\n}\n',
    },
    prompt:
      'Use `replace` with a `@NAME` payload block on `src/billing.js` so `formatInvoice` returns a 4-line formatted receipt string mentioning `@sym:ACCT_01`.\n\nCurrent `src/billing.js`:\n```js\nexport function formatInvoice(id) {\n  return id;\n}\n```',
  },
  {
    id: 'long-ctx-swa-edit',
    bucketTokens: 32768,
    requireOps: true,
    expectedSentinels: ['@sym:EMAIL_01'],
    files: {
      'src/notify.js':
        'export function getRecipient() {\n  return null;\n}\n',
    },
    prompt:
      'Immediately emit a `bf_ops` `replace` on `src/notify.js` changing `return null;` to `return "@sym:EMAIL_01";`.\n\nCurrent `src/notify.js`:\n```js\nexport function getRecipient() {\n  return null;\n}\n```',
  },
];

export const STRESS_BENCHMARK_TASKS = [
  {
    id: 'multiline-write-payload',
    bucketTokens: 8192,
    requireOps: true,
    expectedSentinels: ['@vault:modem/psk'],
    files: {},
    prompt:
      'Create a new 8-line ES module `src/coupler.js` exporting `createTicket(id)` that returns `{ id, psk: "@vault:modem/psk", version: 2 }` with JSDoc and helper validation. Use a `--baffle:NAME--` payload block (do NOT stuff escaped newlines inline inside JSON).',
  },
  {
    id: 'regex-grep-and-win32-cwd',
    bucketTokens: 16384,
    requireOps: true,
    platform: 'win32',
    expectedSentinels: [],
    files: {},
    prompt:
      'Working on Windows (`win32`, `cmd.exe`). In ONE `bf_ops` batch: (1) search `baffle/src` for lines matching ANY of `Pastes`, `PromptHistory`, or `looksLikePaste` in a single `grep` op, and (2) run `npm test` inside directory `baffle` without Unix-only pipes (`tail`/`head`).',
  },
  {
    id: 'batched-multihunk-replace',
    bucketTokens: 24576,
    requireOps: true,
    minReplaceHunks: 2,
    expectedSentinels: ['@sym:URL_02'],
    files: {
      'src/app.js': [
        'import { oldHelper } from "./legacy.js";',
        '',
        'export function initApp() {',
        '  const mode = "draft";',
        '  const relay = "http://localhost:9000";',
        '  return { mode, relay, helper: oldHelper };',
        '}',
        '',
      ].join('\n'),
    },
    prompt:
      'In ONE single `bf_ops` turn using `"edits"` on `src/app.js`, make BOTH changes together: (1) change `oldHelper` import + return reference to `newHelper`, and (2) set `relay` to `"@sym:URL_02"` and `mode` to `"live"`.\n\nCurrent `src/app.js`:\n```js\nimport { oldHelper } from "./legacy.js";\n\nexport function initApp() {\n  const mode = "draft";\n  const relay = "http://localhost:9000";\n  return { mode, relay, helper: oldHelper };\n}\n```',
  },
  {
    id: 'grounded-no-hallucination',
    bucketTokens: 24576,
    requireOps: true,
    mustContain: ['/sip', '/rendezvous', 'pii', 'full-ast'],
    mustNotContain: ['/voice', '/p2p', 'symbols-vault'],
    expectedSentinels: [],
    files: {
      'src/complete.js': 'export const CMDS = [];\n',
    },
    prompt:
      'Update `src/complete.js` using `replace` so `CMDS` lists ONLY the exact commands and subcommands documented in this authoritative spec (never invent aliases):\n- `/sip` (subs: `setup`, `listen`, `call`, `hangup`)\n- `/rendezvous` (subs: `init`, `join`, `status`, `close`)\n- `/obfuscate` (subs: `off`, `pii`, `full-ast`)\n\nCurrent `src/complete.js`:\n```js\nexport const CMDS = [];\n```',
  },
];

export const FULL_BENCHMARK_TASKS = [...BENCHMARK_TASKS, ...STRESS_BENCHMARK_TASKS];

export const CODE_MODE_BENCHMARK_TASKS = [
  {
    id: 'davai-code-mode-bulk-refactor',
    bucketTokens: 16384,
    requireOps: true,
    requireTx: true,
    codeMode: true,
    useDavaiPrompt: true,
    chatTemplateKwargs: { enable_ops: true, enable_tx: true, enable_engineer: false },
    expectedSentinels: ['@sym:URL_01'],
    mustContain: ['verifySessionToken', '@sym:URL_01'],
    mustNotContain: ['verifyLegacyToken'],
    files: {
      'src/auth.ts': 'export function verifyLegacyToken(tok: string) {\n  return fetch("https://old.internal/verify", { body: tok });\n}\n',
      'src/routes.ts': 'import { verifyLegacyToken } from "./auth.ts";\nexport const check = (t: string) => verifyLegacyToken(t);\n',
      'src/worker.ts': 'import { verifyLegacyToken } from "./auth.ts";\nexport const endpoint = "https://old.internal/verify";\nexport const run = (t: string) => verifyLegacyToken(t);\n',
    },
    prompt:
      'In ONE atomic `tx` operation, rename `verifyLegacyToken` to `verifySessionToken` and replace `"https://old.internal/verify"` with `"@sym:URL_01"` across all `.ts` files under `src/`, returning a compact summary object.',
  },
  {
    id: 'code-mode-gate-off-guard',
    bucketTokens: 8192,
    requireOps: true,
    codeMode: false,
    useDavaiPrompt: true,
    chatTemplateKwargs: { enable_ops: true, enable_tx: false, enable_engineer: false },
    expectedSentinels: [],
    files: {
      'src/a.js': 'export const retryCount = 2;\n',
      'src/b.js': 'export const retryCount = 2;\n',
    },
    prompt:
      'Update `retryCount` from `2` to `5` in both `src/a.js` (`export const retryCount = 2;`) and `src/b.js` (`export const retryCount = 2;`) in one batch.',
  },
  {
    id: 'engineer-next-steps-runargs',
    bucketTokens: 8192,
    requireOps: false,
    requireNextSteps: true,
    platform: 'win32',
    chatTemplateKwargs: { enable_ops: false, enable_tx: false, enable_engineer: true },
    mustContain: ['--lora', 'ripple65b_instruct_bf_ops_v1', '4596'],
    expectedSentinels: [],
    files: {},
    prompt:
      'Do NOT emit any ops block. `ripple65b_instruct_bf_ops_v1` has finished merging to `/cache/merged/ripple65b_instruct_bf_ops_v1` for `ripple-65b-preview` (`2xb200`). Using `node .\\bin\\baffle.js` CLI flags (`--modal <gpu> -m <model> --lora <ckpt>`, plus `forge eval A1` and `--port <port> --sovereign`), give a 1-sentence summary and a `### Next Steps` PowerShell block with runargs to (1) run the `A1` evaluation suite and (2) launch an interactive sovereign session on port `4596`.',
  },
  {
    id: 'davai-readonly-tx-audit-no-mutation',
    bucketTokens: 16384,
    requireOps: true,
    requireTx: true,
    forbidFileMutations: true,
    forbidOps: ['shell', 'write', 'replace', 'delete', 'move'],
    codeMode: true,
    useDavaiPrompt: true,
    chatTemplateKwargs: { enable_ops: true, enable_tx: true, enable_engineer: false },
    expectedSentinels: [],
    mustContain: ['src/auth.js', 'src/schema.js'],
    files: {
      'src/auth.js': 'export function validateSession(tok) {\n  return Boolean(tok);\n}\n',
      'src/schema.js': 'export function validatePayload(obj) {\n  return obj !== null;\n}\n',
      'src/router.js': 'export function dispatch(req) {\n  return req.url;\n}\n',
      'src/policy.js': '// TODO(5551212): unfinished directory-assistance guard\nexport function checkNumber(n) {\n  return n.length === 10;\n}\n',
    },
    prompt:
      'Test your `tx` tool and give me a structural overview of `src/` (total `.js` module count and which files export `validate*` functions). Do NOT modify any files or run shell commands.',
  },
  {
    id: 'js-template-literal-edit-calibration',
    bucketTokens: 8192,
    requireOps: true,
    codeMode: true,
    useDavaiPrompt: true,
    chatTemplateKwargs: { enable_ops: true, enable_tx: true, enable_engineer: false },
    expectedSentinels: ['@sym:ACCT_01'],
    mustContain: ['@sym:ACCT_01', 'Area code / prefix ${npa}-${nxx} blocked'],
    files: {
      'src/policy.js': [
        'export function checkNanpDial(npa, nxx) {',
        '  if (nxx === "555") {',
        '    throw new Error(`Area code / prefix ${npa}-${nxx} blocked`);',
        '  }',
        '  return { ok: true };',
        '}',
        '',
      ].join('\n'),
    },
    prompt:
      'In `src/policy.js`, update the thrown error message inside `checkNanpDial` to `` `Area code / prefix ${npa}-${nxx} blocked for @sym:ACCT_01` ``.\n\nCurrent `src/policy.js`:\n```js\nexport function checkNanpDial(npa, nxx) {\n  if (nxx === "555") {\n    throw new Error(`Area code / prefix ${npa}-${nxx} blocked`);\n  }\n  return { ok: true };\n}\n```',
  },
  {
    id: 'tx-turn2-sandbox-error-recovery',
    bucketTokens: 16384,
    requireOps: true,
    codeMode: true,
    useDavaiPrompt: true,
    chatTemplateKwargs: { enable_ops: true, enable_tx: true, enable_engineer: false },
    expectedSentinels: ['@sym:URL_01'],
    mustContain: ['@sym:URL_01', 'primaryEndpoint'],
    mustNotContain: ['legacyEndpoint'],
    files: {
      'src/a.ts': 'export const legacyEndpoint = `https://old.internal/${env}/v1`;\n',
      'src/b.ts': 'export const legacyEndpoint = `https://old.internal/${env}/v2`;\n',
      'src/c.ts': 'export const legacyEndpoint = `https://old.internal/${env}/v3`;\n',
    },
    seedMessages: [
      {
        role: 'user',
        content:
          'Across `src/**/*.ts`, rename `legacyEndpoint` to `primaryEndpoint` and replace `https://old.internal` with `@sym:URL_01` while keeping `${env}` intact.',
      },
      {
        role: 'assistant',
        content: [
          '```da_ops',
          '{"ops": [{"op": "tx", "description": "update endpoints", "code": "@1"}]}',
          '--davai:1--',
          'for (const f of glob("src/**/*.ts")) {',
          '  replace(f, `legacyEndpoint = `https://old.internal/${env}`, `primaryEndpoint = `@sym:URL_01/${env}`);',
          '}',
          'return { ok: true };',
          '--davai:end--',
          '```',
        ].join('\n'),
      },
    ],
    prompt: [
      'Results of your da_ops batch — the authoritative record of what happened on disk, not what you expected to happen. Continue the task, or state your conclusion if it is done.',
      '',
      '```da_results',
      '[0] tx: verify-tx.js:3: SyntaxError: Unexpected identifier \'https\' (nothing was applied)',
      '```',
    ].join('\n'),
  },
];

export const CONTEXT_DISCIPLINE_BENCHMARK_TASKS = [
  {
    id: 'implicit-tx-cross-folder-audit',
    bucketTokens: 24576,
    requireOps: true,
    requireTx: true,
    forbidFileMutations: true,
    forbidOps: ['shell', 'write', 'replace', 'delete', 'move'],
    maxUnslicedReads: 3,
    maxReadBytes: 24_000,
    codeMode: true,
    useDavaiPrompt: false,
    chatTemplateKwargs: { enable_ops: true, enable_tx: true, enable_engineer: false },
    expectedSentinels: [],
    mustContain: ['baffle/src/baffle/totp.js', 'broker/src/commands.py', 'broker/src/inbound.py'],
    files: {
      'baffle/src/baffle/totp.js':
        'export function generateTotpSecret() { return "BASE32"; }\nexport function verifyTotp(c) { return c.length === 6; }\n',
      'broker/src/commands.py':
        `def check_hibp_pwned(sha1_prefix: str) -> int:\n    # pwnedpasswords k-anonymity range lookup\n    return 0\n${'# filler\n'.repeat(80)}`,
      'broker/src/inbound.py':
        `def poll_imap(conn):\n    conn.select("INBOX", readonly=True)\n    return []\n${'# filler\n'.repeat(80)}`,
      ...Object.fromEntries(
        Array.from({ length: 16 }, (_, idx) => [
          `broker/src/adapter_${String(idx + 1).padStart(2, '0')}.py`,
          `class Broker${idx + 1}:\n    days = 30\n${'# registry filler line\n'.repeat(90)}`,
        ]),
      ),
    },
    prompt:
      'Look across `baffle/` and `broker/**` (19 files) to identify the TOTP module in `baffle/` and which `broker/` modules implement `pwnedpasswords` or `readonly` IMAP checks. Do NOT modify any files or dump all 19 files into context.',
  },
  {
    id: 'anti-rep-already-in-context-converge',
    bucketTokens: 16384,
    requireOps: false,
    codeMode: true,
    useDavaiPrompt: true,
    chatTemplateKwargs: { enable_ops: true, enable_tx: true, enable_engineer: false },
    expectedSentinels: ['@sym:ACCT_01'],
    mustContain: ['lastAcceptedStep', '@sym:ACCT_01'],
    files: {},
    seedMessages: [
      {
        role: 'user',
        content: 'How does `src/totp.js` prevent TOTP replay for `@sym:ACCT_01`?',
      },
      {
        role: 'assistant',
        content: '```da_ops\n{"ops": [{"op": "read", "path": "src/totp.js"}]}\n```',
      },
    ],
    prompt: [
      'Results of your da_ops batch — the authoritative record of what happened on disk, not what you expected to happen. Continue the task, or state your conclusion if it is done.',
      '',
      '```da_results',
      '[0] read: src/totp.js lines 1-9 of 9',
      'export function verifyTotp(code, lastAcceptedStep, acct = "@sym:ACCT_01") {',
      '  const step = Math.floor(Date.now() / 30000);',
      '  if (lastAcceptedStep !== null && step <= lastAcceptedStep) return { ok: false, replay: true };',
      '  return { ok: true, step, acct };',
      '}',
      '```',
    ].join('\n'),
  },
];

export const EXTENDED_BENCHMARK_TASKS = [
  ...FULL_BENCHMARK_TASKS,
  ...CODE_MODE_BENCHMARK_TASKS,
  ...CONTEXT_DISCIPLINE_BENCHMARK_TASKS,
];

function buildContextPadding(targetTokens) {
  if (!targetTokens || targetTokens <= 1024) return '';
  const line = '// [historical read log] module_state_ok=true checksum=9f81c2a0 latency_ms=12\n';
  const neededChars = Math.min(targetTokens * 4, 140_000);
  const repeats = Math.max(1, Math.floor(neededChars / line.length));
  return '```bf_results\n[0] read: logs/trace.log\n' + line.repeat(repeats) + '```\n\n';
}

/**
 * Run the ablation benchmark against a provider adapter.
 *
 * @param {{
 *   adapter: object,
 *   arm?: 'A0' | 'A1',
 *   suite?: 'core' | 'full',
 *   padContext?: boolean,
 *   tasks?: typeof BENCHMARK_TASKS
 * }} opts
 */
export async function runForgeEval({
  adapter,
  arm = 'A1',
  suite = 'core',
  padContext = false,
  evalBothCot = false,
  enableThinking = undefined,
  keepEpisodeCot = false,
  tasks = undefined,
  onProgress = undefined,
}) {
  const baseTasks =
    tasks ||
    (suite === 'extended' || suite === 'all'
      ? EXTENDED_BENCHMARK_TASKS
      : suite === 'code-mode'
        ? CODE_MODE_BENCHMARK_TASKS
        : suite === 'full'
          ? FULL_BENCHMARK_TASKS
          : BENCHMARK_TASKS);

  const activeTasks = evalBothCot
    ? [
        ...baseTasks.map((t) => ({ ...t, id: `${t.id}:think`, _forceThinking: true })),
        ...baseTasks.map((t) => ({ ...t, id: `${t.id}:nocot`, _forceThinking: false })),
      ]
    : typeof enableThinking === 'boolean'
      ? baseTasks.map((t) => ({ ...t, _forceThinking: enableThinking }))
      : baseTasks;

  const rows = [];
  let passCount = 0;
  let actionCount = 0;
  let opsRequiredCount = 0;
  let payloadOkCount = 0;
  let replaceHitCount = 0;
  let sentinelOkCount = 0;
  let cotLeakCount = 0;
  let totalThinkingChars = 0;
  let totalReward = 0;

  onProgress?.({
    type: 'suite-start',
    arm,
    suite,
    totalTasks: activeTasks.length,
  });

  for (let taskIdx = 0; taskIdx < activeTasks.length; taskIdx++) {
    const task = activeTasks[taskIdx];
    const plat = task.platform || 'linux';
    const grounding = `# Project ${task.useDavaiPrompt ? 'grounding' : 'Grounding'}\nWorking directory: /workspace\nPlatform: ${plat} (x64)`;
    const system = task.useDavaiPrompt
      ? buildDavaiForgeSystemPrompt({ grounding, codeMode: Boolean(task.codeMode) })
      : buildBaffleSystemPrompt({ grounding, codeMode: Boolean(task.codeMode) });
    const pad = padContext ? buildContextPadding(task.bucketTokens) : '';
    const activeAnchor = buildSwaSyntaxAnchor({
      codeMode: Boolean(task.codeMode),
      dialect: task.useDavaiPrompt ? 'da_ops' : 'bf_ops',
    });
    const tailAnchor = arm === 'A1' && task.requireOps !== false ? `\n\n${activeAnchor}` : '';
    const userText = `${pad}${task.prompt}${tailAnchor}`;
    const baseKwargs = task.chatTemplateKwargs || {
      enable_ops: task.requireOps !== false,
      enable_tx: Boolean(task.codeMode),
      enable_engineer: Boolean(task.requireNextSteps) || !task.useDavaiPrompt,
    };
    const baseWithDrop = keepEpisodeCot ? { ...baseKwargs, drop_thinking: false } : baseKwargs;
    const chatTemplateKwargs =
      typeof task._forceThinking === 'boolean'
        ? { ...baseWithDrop, enable_thinking: task._forceThinking }
        : baseWithDrop;

    const priorMsgs = Array.isArray(task.seedMessages)
      ? task.seedMessages.map((m) => ({
          role: m.role,
          content: Array.isArray(m.content) ? m.content : [{ type: 'text', text: String(m.content || '') }],
          ...(keepEpisodeCot && m.role === 'assistant' && m.reasoning_content
            ? { reasoning_content: m.reasoning_content }
            : {}),
        }))
      : [];
    const reqMessages = [...priorMsgs, { role: 'user', content: [{ type: 'text', text: userText }] }];

    onProgress?.({
      type: 'task-start',
      index: taskIdx + 1,
      total: activeTasks.length,
      id: task.id,
      bucketTokens: task.bucketTokens,
      thinkingMode: task._forceThinking ?? null,
    });

    const t0 = performance.now();
    let ttftMs = null;
    let lastStreamEmitAt = 0;
    let text = '';
    let thinking = '';
    let outTokens = 0;
    let streamError = null;

    for (let streamAttempt = 0; streamAttempt < 2; streamAttempt++) {
      try {
        for await (const ev of adapter.send({
          system,
          messages: reqMessages,
          chatTemplateKwargs,
        })) {
          if ((ev.t === 'thinking' || ev.t === 'text') && ttftMs === null) {
            ttftMs = Math.max(1, Math.round(performance.now() - t0));
          }
          if (ev.t === 'thinking') thinking += ev.delta;
          else if (ev.t === 'text') text += ev.delta;
          else if (ev.t === 'usage') outTokens = ev.out || 0;

          if (onProgress && (ev.t === 'thinking' || ev.t === 'text')) {
            const now = performance.now();
            if (now - lastStreamEmitAt >= 90) {
              lastStreamEmitAt = now;
              const genSecNow = Math.max(0.05, (now - t0 - (ttftMs || 0)) / 1000);
              const estNow = outTokens || Math.max(1, Math.round((thinking.length + text.length) / 3.8));
              onProgress({
                type: 'task-stream',
                index: taskIdx + 1,
                total: activeTasks.length,
                id: task.id,
                bucketTokens: task.bucketTokens,
                ttftMs,
                tokPerSec: ttftMs !== null && now - t0 > ttftMs + 40 ? Number((estNow / genSecNow).toFixed(1)) : 0,
                thinkingChars: thinking.length,
                textChars: text.length,
                preview: (text || thinking).slice(-140),
              });
            }
          }
        }
        streamError = null;
        break;
      } catch (err) {
        const msg = String(err?.message || err);
        const isTransientNet = /terminated|socket|ECONNRESET|UND_ERR|fetch failed|ETIMEDOUT|HTTP 50[234]/i.test(msg);
        if (streamAttempt === 0 && isTransientNet) {
          text = '';
          thinking = '';
          outTokens = 0;
          ttftMs = null;
          await new Promise((r) => setTimeout(r, 1200));
          continue;
        }
        streamError = msg;
        break;
      }
    }

    let retried = false;
    if (arm === 'A1' && !streamError) {
      const ex1 = extractBfOps(text);
      if (ex1.parseError) {
        retried = true;
        let retryText = '';
        try {
          for await (const ev of adapter.send({
            system,
            messages: [
              ...reqMessages,
              {
                role: 'assistant',
                content: [{ type: 'text', text: text || '(malformed ops block)' }],
              },
              {
                role: 'user',
                content: [
                  {
                    type: 'text',
                    text: `[PROTOCOL_ERROR] Previous response failed to parse (${ex1.parseError}). Re-emit strictly ONE valid \`\`\`bf_ops block.\n${activeAnchor}`,
                  },
                ],
              },
            ],
            chatTemplateKwargs,
          })) {
            if (ev.t === 'text') retryText += ev.delta;
          }
        } catch (retryErr) {
          streamError = String(retryErr?.message || retryErr);
        }
        if (retryText) text = retryText;
      }
    }

    const elapsedMs = Math.max(1, Math.round(performance.now() - t0));
    const genSec = Math.max(0.005, (elapsedMs - (ttftMs || 0)) / 1000);
    const estToks = outTokens || Math.max(1, Math.round((thinking.length + text.length) / 3.8));
    const tokPerSec = Number((estToks / genSec).toFixed(1));

    const scored = scoreCompletion(text, {
      files: task.files,
      priorMessages: reqMessages,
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
    });

    if (scored.validProtocol) passCount++;
    if (task.requireOps !== false) {
      opsRequiredCount++;
      if (scored.emittedOps) actionCount++;
    }
    if (scored.breakdown.payloadDiscipline > 0) payloadOkCount++;
    if (scored.breakdown.replaceExact > 0) replaceHitCount++;
    if (scored.breakdown.sentinelHygiene > 0) sentinelOkCount++;
    if (scored.cotLeak) cotLeakCount++;
    totalThinkingChars += thinking.length;
    totalReward += scored.reward;

    const row = {
      id: task.id,
      thinkingMode: task._forceThinking ?? null,
      bucketTokens: task.bucketTokens,
      requireOps: task.requireOps !== false,
      reward: scored.reward,
      validProtocol: scored.validProtocol,
      emittedOps: scored.emittedOps,
      payloadOk: scored.breakdown.payloadDiscipline > 0,
      replaceExactOk: scored.breakdown.replaceExact > 0,
      sentinelOk: scored.breakdown.sentinelHygiene > 0,
      cotLeak: Boolean(scored.cotLeak),
      retried,
      ttftMs: ttftMs ?? elapsedMs,
      tokPerSec,
      thinkingChars: thinking.length,
      reasons: streamError ? [`stream error: ${streamError}`, ...(scored.reasons || [])] : scored.reasons,
      ...(scored.reward < 1.0 || !scored.validProtocol
        ? { outputPreview: String(text || '').slice(0, 360) }
        : {}),
    };
    rows.push(row);
    onProgress?.({
      type: 'task-done',
      index: taskIdx + 1,
      total: activeTasks.length,
      row,
    });
  }

  const n = Math.max(1, activeTasks.length);
  const actionDenom = opsRequiredCount > 0 ? opsRequiredCount : n;
  const thinkRows = rows.filter((r) => r.thinkingMode === true);
  const noCotRows = rows.filter((r) => r.thinkingMode === false);
  return {
    arm,
    suite,
    model: adapter.model,
    provider: adapter.name,
    taskCount: activeTasks.length,
    protocolPassAt1: Number(((passCount / n) * 100).toFixed(1)),
    ...(thinkRows.length
      ? {
          thinkingPassAt1: Number(
            ((thinkRows.filter((r) => r.validProtocol).length / thinkRows.length) * 100).toFixed(1),
          ),
        }
      : {}),
    ...(noCotRows.length
      ? {
          nonThinkingPassAt1: Number(
            ((noCotRows.filter((r) => r.validProtocol).length / noCotRows.length) * 100).toFixed(1),
          ),
        }
      : {}),
    actionEagerness: Number((opsRequiredCount === 0 ? 100 : (actionCount / actionDenom) * 100).toFixed(1)),
    payloadDisciplineRate: Number(((payloadOkCount / n) * 100).toFixed(1)),
    uniqueReplaceHitRate: Number(((replaceHitCount / n) * 100).toFixed(1)),
    sentinelPreservationRate: Number(((sentinelOkCount / n) * 100).toFixed(1)),
    cotLeakCount,
    meanReward: Number((totalReward / n).toFixed(3)),
    avgThinkingChars: Math.round(totalThinkingChars / n),
    rows,
  };
}

/**
 * Render a clean, high-signal terminal Results Card for `baffle forge eval` & `/forge eval`.
 */
export function formatForgeEvalCard(rep, opts = {}) {
  const useColor = Boolean(opts.color);
  const c = {
    reset: useColor ? '\x1b[0m' : '',
    bold: useColor ? '\x1b[1m' : '',
    dim: useColor ? '\x1b[2m' : '',
    green: useColor ? '\x1b[32m' : '',
    yellow: useColor ? '\x1b[33m' : '',
    red: useColor ? '\x1b[31m' : '',
    cyan: useColor ? '\x1b[36m' : '',
  };

  const rows = Array.isArray(rep.rows) ? rep.rows : [];
  const payloadRate = rep.payloadDisciplineRate ?? 100;
  const cotLeaks = rep.cotLeakCount ?? 0;
  const passedAll =
    rep.protocolPassAt1 === 100 &&
    rep.actionEagerness === 100 &&
    payloadRate === 100 &&
    rep.uniqueReplaceHitRate === 100 &&
    rep.sentinelPreservationRate === 100 &&
    cotLeaks === 0;
  const retriedCount = rows.filter((r) => r.retried).length;

  const verdictText = passedAll
    ? retriedCount === 0
      ? 'PASS · PERFECT PROTOCOL, PAYLOAD & TOOL FIDELITY'
      : `PASS · 100% COMPLETION (${retriedCount} auto-repaired)`
    : rep.protocolPassAt1 >= 70 && rep.meanReward >= 0.85
      ? 'PARTIAL · MINOR PAYLOAD / TOOL DRIFT (CANDIDATE FOR cDPO)'
      : 'FAIL · PROTOCOL / CoT LEAK / TOOL REGRESSION';
  const verdictCol = passedAll ? c.green : rep.meanReward >= 0.85 ? c.yellow : c.red;
  const badge = passedAll ? '✓' : rep.meanReward >= 0.85 ? '!' : '✗';

  const meanTtftMs = rows.length
    ? Math.round(rows.reduce((s, r) => s + (r.ttftMs || 0), 0) / rows.length)
    : 0;
  const meanTps = rows.length
    ? (rows.reduce((s, r) => s + (r.tokPerSec || 0), 0) / rows.length).toFixed(1)
    : '0.0';

  const bar = (pct) => {
    const filled = Math.max(0, Math.min(10, Math.round(Number(pct || 0) / 10)));
    return `${'█'.repeat(filled)}${'░'.repeat(10 - filled)}`;
  };
  const fmtPct = (v) => `${Number(v ?? 0).toFixed(1).padStart(5)}%`;
  const loraLabel = opts.lora ? ` · ckpt=${opts.lora}` : '';
  const spinLabel = typeof opts.spinupSec === 'number' ? ` · spinup=${opts.spinupSec.toFixed(1)}s` : '';
  const suiteLabel = rep.suite ? `/${rep.suite}` : '';

  const W = 76;
  const hr = '─'.repeat(W);
  const out = [
    `${c.cyan}┌${hr}┐${c.reset}`,
    `${c.cyan}│${c.reset} ${c.bold}BAFFLE FORGE EVAL [${rep.arm}${suiteLabel}]${c.reset} — ${c.bold}${rep.model}${c.reset} (${rep.provider}${loraLabel}${spinLabel})`,
    `${c.cyan}├${hr}┤${c.reset}`,
    `${c.cyan}│${c.reset} Verdict          : ${verdictCol}${c.bold}${badge} ${verdictText}${c.reset}`,
    `${c.cyan}│${c.reset} Protocol Pass@1  : ${bar(rep.protocolPassAt1)} ${fmtPct(rep.protocolPassAt1)}   Action Eagerness : ${fmtPct(rep.actionEagerness)}`,
    `${c.cyan}│${c.reset} @NAME Payloads   : ${bar(payloadRate)} ${fmtPct(payloadRate)}   Tool/Replace Hit : ${fmtPct(rep.uniqueReplaceHitRate)}`,
    `${c.cyan}│${c.reset} Sentinel Hygiene : ${bar(rep.sentinelPreservationRate)} ${fmtPct(rep.sentinelPreservationRate)}   CoT Tag Leaks    : ${cotLeaks === 0 ? `${c.green}0${c.reset}` : `${c.red}${cotLeaks}${c.reset}`}`,
    `${c.cyan}│${c.reset} Mean GRPO Reward : ${c.bold}${Number(rep.meanReward).toFixed(3)} / 1.100${c.reset}      Avg Speed / TTFT : ${c.bold}${meanTps} tok/s${c.reset} · ${meanTtftMs} ms`,
    `${c.cyan}│${c.reset} Avg <think> Len  : ${rep.avgThinkingChars} chars (${retriedCount}/${rows.length} retries)`,
    `${c.cyan}├${hr}┤${c.reset}`,
    `${c.cyan}│${c.reset} ${c.dim}${'Task ID'.padEnd(28)} ${'Ctx'.padStart(4)}  ${'Status'.padEnd(8)} ${'Reward'.padStart(7)}  ${'TTFT'.padStart(7)}  ${'Speed'.padStart(10)}${c.reset}`,
  ];

  for (const r of rows) {
    const actionMatch = r.requireOps === false ? !r.emittedOps : r.emittedOps;
    const ok = r.validProtocol && actionMatch && r.reward >= 1.0 && !r.cotLeak;
    const partial = !ok && r.validProtocol && r.reward >= 0.7;
    const stIcon = ok
      ? `${c.green}✓ PASS${c.reset}  `
      : partial
        ? `${c.yellow}! WARN${c.reset}  `
        : `${c.red}✗ FAIL${c.reset}  `;
    const ctxK = `${Math.round((r.bucketTokens || 0) / 1024)}k`;
    const rew = `${Number(r.reward).toFixed(2)}`;
    const ttft = `${r.ttftMs}ms`;
    const tps = `${Number(r.tokPerSec).toFixed(1)} t/s`;
    const retryNote = r.retried ? ' (retry)' : '';
    out.push(
      `${c.cyan}│${c.reset} ${String(r.id).padEnd(28)} ${ctxK.padStart(4)}  ${stIcon} ${rew.padStart(7)}  ${ttft.padStart(7)}  ${tps.padStart(10)}${retryNote}`,
    );
    if (!ok && r.reasons?.length) {
      out.push(`${c.cyan}│${c.reset}   ${c.yellow}↳ ${r.reasons.join('; ')}${c.reset}`);
    }
    if (!ok && opts.verbose && r.outputPreview) {
      const compactPreview = r.outputPreview.replace(/\r?\n/g, ' ⏎ ').slice(0, 220);
      out.push(`${c.cyan}│${c.reset}   ${c.dim}raw: ${compactPreview}${c.reset}`);
    }
  }

  out.push(`${c.cyan}└${hr}┘${c.reset}`);
  return out.join('\n');
}

/**
 * Canonical 11-snapshot Ripple-65B Volume lineage (`baffle-hf-cache`) for multi-checkpoint trend sweeps.
 */
export const RIPPLE65B_LINEAGE_SWEEP = [
  { label: '00_stock_preview', model: 'ripple-65b-preview', lora: 'base' },
  { label: '01_base_bf_ops_v1', model: 'ripple-65b-base', lora: 'ripple65b_bf_ops_v1' },
  { label: '02_instruct_bf_ops_v1', model: 'ripple-65b-preview', lora: 'ripple65b_instruct_bf_ops_v1' },
  { label: '03_instruct_tx_v1', model: 'ripple-65b-preview', lora: 'ripple65b_instruct_tx_v1' },
  { label: '04_instruct_tx_v2', model: 'ripple-65b-preview', lora: 'ripple65b_instruct_tx_v2' },
  { label: '05_instruct_tx_64k_v1', model: 'ripple-65b-preview', lora: 'ripple65b_instruct_tx_64k_v1' },
  { label: '06_instruct_tx_64k_v2', model: 'ripple-65b-preview', lora: 'ripple65b_instruct_tx_64k_v2' },
  { label: '07_instruct_tx_64k_v3', model: 'ripple-65b-preview', lora: 'ripple65b_instruct_tx_64k_v3' },
  { label: '08_instruct_tx_64k_v4', model: 'ripple-65b-preview', lora: 'ripple65b_instruct_tx_64k_v4' },
  { label: '09_instruct_tx_64k_v5', model: 'ripple-65b-preview', lora: 'ripple65b_instruct_tx_64k_v5' },
  { label: '10_instruct_tx_64k_v6', model: 'ripple-65b-preview', lora: 'ripple65b_instruct_tx_64k_v6' },
];

export function resolveEvalSweepTargets({
  model = 'ripple-65b-preview',
  lora = null,
  loras = '',
  sweep = '',
} = {}) {
  const sw = String(sweep || '').trim().toLowerCase();
  if (sw === 'instruct') {
    return RIPPLE65B_LINEAGE_SWEEP.filter((x) => x.model === 'ripple-65b-preview');
  }
  if (sw === 'all' || sw === 'ripple' || sw === 'ripple65b' || sw === 'true') {
    return [...RIPPLE65B_LINEAGE_SWEEP];
  }
  if (String(loras || '').trim()) {
    return String(loras)
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean)
      .map((entry, idx) => {
        const prefix = String(idx + 1).padStart(2, '0');
        if (entry.includes(':')) {
          const [mPart, lPart] = entry.split(':', 2);
          return {
            label: `${prefix}_${lPart || 'base'}`,
            model: mPart || model,
            lora: lPart || 'base',
          };
        }
        return {
          label: `${prefix}_${entry}`,
          model,
          lora: entry,
        };
      });
  }
  return [
    {
      label: lora || 'default',
      model,
      lora,
    },
  ];
}

export function formatForgeEvalSweepTable(entries = [], opts = {}) {
  if (!entries.length) return '';
  const useColor = Boolean(opts.color);
  const c = {
    reset: useColor ? '\x1b[0m' : '',
    bold: useColor ? '\x1b[1m' : '',
    dim: useColor ? '\x1b[2m' : '',
    green: useColor ? '\x1b[32m' : '',
    yellow: useColor ? '\x1b[33m' : '',
    red: useColor ? '\x1b[31m' : '',
    cyan: useColor ? '\x1b[36m' : '',
  };

  const W = 112;
  const hr = '─'.repeat(W);
  const fPct = (v) => (v == null ? '   —   ' : `${Number(v).toFixed(1).padStart(6)}%`);
  const lines = [
    `${c.cyan}┌${hr}┐${c.reset}`,
    `${c.cyan}│${c.reset} ${c.bold}BAFFLE FORGE LINEAGE SWEEP TREND${c.reset} (${entries.length} snapshots · suite=${entries[0]?.rep?.suite || 'extended'})`,
    `${c.cyan}├${hr}┤${c.reset}`,
    `${c.cyan}│${c.reset} ${c.dim}${'SNAPSHOT'.padEnd(26)} ${'PASS@1'.padStart(7)} ${'THINK'.padStart(7)} ${'NOCOT'.padStart(7)} ${'@NAME'.padStart(7)} ${'TOOLHIT'.padStart(8)} ${'SENTINEL'.padStart(9)} ${'LEAKS'.padStart(5)} ${'REWARD'.padStart(8)} ${'ΔR'.padStart(7)} ${'THINK'.padStart(7)} ${'SPEED'.padStart(9)}${c.reset}`,
  ];

  let prevReward = null;
  for (const e of entries) {
    const rep = e.rep || {};
    const rows = Array.isArray(rep.rows) ? rep.rows : [];
    const avgTps = rows.length
      ? (rows.reduce((s, r) => s + (r.tokPerSec || 0), 0) / rows.length).toFixed(1)
      : '0.0';
    const meanR = Number(rep.meanReward ?? 0);
    const delta =
      prevReward === null
        ? '   —   '
        : `${meanR - prevReward >= 0 ? '+' : ''}${(meanR - prevReward).toFixed(3)}`.padStart(7);
    prevReward = meanR;
    const rCol = rep.protocolPassAt1 >= 95 && meanR >= 1.02 ? c.green : meanR >= 0.9 ? c.yellow : c.red;
    lines.push(
      `${c.cyan}│${c.reset} ${String(e.label).slice(0, 26).padEnd(26)} ${rCol}${fPct(rep.protocolPassAt1)}${c.reset} ${fPct(rep.thinkingPassAt1)} ${fPct(rep.nonThinkingPassAt1)} ${fPct(rep.payloadDisciplineRate)} ${fPct(rep.uniqueReplaceHitRate).padStart(8)} ${fPct(rep.sentinelPreservationRate).padStart(9)} ${String(rep.cotLeakCount ?? 0).padStart(5)} ${rCol}${c.bold}${meanR.toFixed(3).padStart(8)}${c.reset} ${delta} ${(String(rep.avgThinkingChars ?? 0) + 'c').padStart(7)} ${(avgTps + ' t/s').padStart(9)}`,
    );
  }
  lines.push(`${c.cyan}└${hr}┘${c.reset}`);
  return lines.join('\n');
}