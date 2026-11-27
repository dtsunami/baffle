/**
 * `baffle forge eval` — Controlled Sovereign Protocol & Small-Model Ablation Suite (`src/forge/eval.js`).
 *
 * Evaluates any `baffle` provider adapter (e.g. `thinkingmachines/Inkling-2-Mini` 26.4B Looped MoE,
 * `Qwen/Qwen3.8-27B`, `DeepSeek-V4.1-Flash`, or local `llama.cpp` GGUF) across context buckets
 * (`4k`, `16k`, `32k`, `64k`) and ablation arms (`A0` raw baseline vs `A1` SWA tail-anchor + auto-repair).
 *
 * Specifically measures:
 *   - `protocolPassAt1` (%)
 *   - `actionEagerness` (%) — catches `Inkling-2-Mini` prose-hesitation when an edit op is required
 *   - `uniqueReplaceHitRate` (%)
 *   - `sentinelPreservationRate` (%)
 *   - `avgThinkingChars` & `tokPerSec` — tracks looped-transformer thinking compression!
 */
import { buildBaffleSystemPrompt, SWA_SYNTAX_ANCHOR } from '../harness/prompt.js';
import { extractBfOps } from '../harness/parser.js';
import { scoreCompletion } from './verifier.js';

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

function buildContextPadding(targetTokens) {
  if (!targetTokens || targetTokens <= 1024) return '';
  // ~4 chars per token synthetic read-history filler to push SWA layers beyond 1,024-token window!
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
 *   padContext?: boolean,
 *   tasks?: typeof BENCHMARK_TASKS
 * }} opts
 */
export async function runForgeEval({
  adapter,
  arm = 'A1',
  padContext = false,
  tasks = BENCHMARK_TASKS,
}) {
  const system = buildBaffleSystemPrompt({
    grounding: '# Project Grounding\nWorking directory: /workspace\nPlatform: linux (x64)',
  });

  const rows = [];
  let passCount = 0;
  let actionCount = 0;
  let replaceHitCount = 0;
  let sentinelOkCount = 0;
  let totalThinkingChars = 0;
  let totalReward = 0;

  for (const task of tasks) {
    const pad = padContext ? buildContextPadding(task.bucketTokens) : '';
    const tailAnchor = arm === 'A1' ? `\n\n${SWA_SYNTAX_ANCHOR}` : '';
    const userText = `${pad}${task.prompt}${tailAnchor}`;

    const t0 = performance.now();
    let ttftMs = null;
    let text = '';
    let thinking = '';
    let outTokens = 0;

    for await (const ev of adapter.send({
      system,
      messages: [{ role: 'user', content: [{ type: 'text', text: userText }] }],
    })) {
      if ((ev.t === 'thinking' || ev.t === 'text') && ttftMs === null) {
        ttftMs = Math.max(1, Math.round(performance.now() - t0));
      }
      if (ev.t === 'thinking') thinking += ev.delta;
      else if (ev.t === 'text') text += ev.delta;
      else if (ev.t === 'usage') outTokens = ev.out || 0;
    }

    // In A1, if first attempt had a parse error, perform 1 auto-repair retry pruning the failed turn!
    let retried = false;
    if (arm === 'A1') {
      const ex1 = extractBfOps(text);
      if (ex1.parseError) {
        retried = true;
        let retryText = '';
        for await (const ev of adapter.send({
          system,
          messages: [
            { role: 'user', content: [{ type: 'text', text: userText }] },
            {
              role: 'user',
              content: [
                {
                  type: 'text',
                  text: `[PROTOCOL_ERROR] Previous response failed to parse (${ex1.parseError}). Re-emit strictly ONE valid \`\`\`bf_ops block.\n${SWA_SYNTAX_ANCHOR}`,
                },
              ],
            },
          ],
        })) {
          if (ev.t === 'text') retryText += ev.delta;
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
      expectedSentinels: task.expectedSentinels,
      requireOps: task.requireOps,
    });

    if (scored.validProtocol) passCount++;
    if (scored.emittedOps) actionCount++;
    if (scored.breakdown.replaceExact > 0) replaceHitCount++;
    if (scored.breakdown.sentinelHygiene > 0) sentinelOkCount++;
    totalThinkingChars += thinking.length;
    totalReward += scored.reward;

    rows.push({
      id: task.id,
      bucketTokens: task.bucketTokens,
      reward: scored.reward,
      validProtocol: scored.validProtocol,
      emittedOps: scored.emittedOps,
      retried,
      ttftMs: ttftMs ?? elapsedMs,
      tokPerSec,
      thinkingChars: thinking.length,
      reasons: scored.reasons,
    });
  }

  const n = Math.max(1, tasks.length);
  return {
    arm,
    model: adapter.model,
    provider: adapter.name,
    taskCount: tasks.length,
    protocolPassAt1: Number(((passCount / n) * 100).toFixed(1)),
    actionEagerness: Number(((actionCount / n) * 100).toFixed(1)),
    uniqueReplaceHitRate: Number(((replaceHitCount / n) * 100).toFixed(1)),
    sentinelPreservationRate: Number(((sentinelOkCount / n) * 100).toFixed(1)),
    meanReward: Number((totalReward / n).toFixed(3)),
    avgThinkingChars: Math.round(totalThinkingChars / n),
    rows,
  };
}