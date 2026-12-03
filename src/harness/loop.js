/**
 * `baffle` Ephemeral Turn Loop (`src/harness/loop.js`).
 *
 * Orchestrates:
 *   1. Sentinel scrubbing (`sanitizer.scrub`) on user input BEFORE it touches `Ledger` or `transcript.jsonl`.
 *   2. Encrypted per-turn `keymap.enc` persistence (`SessionKeymap`) so `--resume` hydrates cleanly.
 *   3. Multi-provider / E2EE Modal / ZDR turn routing (`BaffleRouter`).
 *   4. `bf_ops` extraction, sequential two-phase `executeBfBatch`, and sentinel-safe feedback.
 */
import { EventEmitter } from 'node:events';
import { extractBfOps } from './parser.js';
import { normalizeBfBatch } from './planner.js';
import { executeBfBatch, formatBfResults } from './executor.js';
import { SWA_SYNTAX_ANCHOR } from './prompt.js';

const MAX_STEPS = 48;
const MAX_REPAIRS = 2;
const MAX_NUDGES = 2;
// Soft exploration ceiling: after this many consecutive read-only turns (`read`/`grep`/`glob`/`list` with
// zero mutations), inject a convergence directive so DPO-eager small models synthesize their answer instead
// of reading slices until `MAX_STEPS`!
const READ_ONLY_CONVERGE_SOFT = 12;
const READ_ONLY_CONVERGE_HARD = 18;
const READ_ONLY_OPS = new Set(['read', 'list', 'grep', 'glob', 'voice.status', 'modem.devices']);
// Default context compaction threshold (~160k chars ≈ ~46k tokens), keeping multi-file reads well under
// Modal vLLM's 65,536-token `--max-model-len` ceiling (with 8k–16k generation headroom)!
const DEFAULT_MAX_CONTEXT_CHARS = 160_000;

/**
 * Evict the oldest large `bf_results` payloads from `messages` when accumulated `read`/`grep` outputs
 * approach the model's context ceiling — preserving the initial user goal (`messages[0]`), all assistant
 * reasoning/decisions, and the most recent 2 turns verbatim (`davai/src/context/compact.js` Rule 1!).
 */
export function compactMessagesInPlace(messages, maxChars = DEFAULT_MAX_CONTEXT_CHARS) {
  const measure = () =>
    messages.reduce((sum, m) => sum + (m.content?.[0]?.text?.length || 0), 0);

  const beforeChars = measure();
  if (beforeChars <= maxChars || messages.length <= 4) {
    return { compacted: false, freedChars: 0, evictedCount: 0 };
  }

  const targetChars = Math.floor(maxChars * 0.72);
  const protectedFrom = Math.max(1, messages.length - 4); // protect first user goal + latest 2 exchanges
  let evictedCount = 0;

  for (let i = 1; i < protectedFrom && measure() > targetChars; i++) {
    const m = messages[i];
    const txt = m.content?.[0]?.text || '';
    if (m.role === 'user' && txt.includes('```bf_results') && txt.length > 900) {
      // Extract the header lines (`[0] read: baffle/foo.js lines 1-500...`) so the model still knows WHAT it read!
      const headerLines = txt
        .split('\n')
        .filter((ln) => /^\[\d+\]\s+\w+/.test(ln.trim()))
        .slice(0, 8)
        .map((ln) => `  ${ln.slice(0, 140)}`)
        .join('\n');
      const stub =
        `[earlier bf_results compacted to free context (~${Math.round(txt.length / 1024)} KB); re-read specific line ranges if needed]\n` +
        (headerLines || '  (op results omitted)');
      m.content = [{ type: 'text', text: stub }];
      evictedCount++;
    }
  }

  // Second pass if still over target: trim huge older assistant outputs (> 8 KB) outside the protected tail
  for (let i = 1; i < protectedFrom && measure() > targetChars; i++) {
    const m = messages[i];
    const txt = m.content?.[0]?.text || '';
    if (m.role === 'assistant' && txt.length > 8000) {
      m.content = [
        {
          type: 'text',
          text: `${txt.slice(0, 2000)}\n…[earlier assistant turn truncated by auto-compact]…\n${txt.slice(-1200)}`,
        },
      ];
      evictedCount++;
    }
  }

  const afterChars = measure();
  return {
    compacted: evictedCount > 0,
    freedChars: Math.max(0, beforeChars - afterChars),
    evictedCount,
  };
}

/**
 * Detect premature small-model stalls where the turn emitted ZERO ops (`!extracted.ops`) yet:
 *   1. Ends on an announcement of immediate intent ("I'll scan...", "Let me check..."), OR
 *   2. Drops an unfenced `bf_ops` / `{"ops":[...]}` attempt that `scanBlocks` didn't catch, OR
 *   3. Ends with a solicitation to perform an obvious read-only follow-up ("Want me to run/check/inspect...?").
 */
/**
 * Strip any leaked `<think>...</think>` blocks OR prompt-prefilled `...\n</think>\n` prefixes
 * (including double `</think>` artifacts from Qwen3.5/3.8 / OpenRouter gateways!) so raw CoT
 * NEVER enters `this.messages` multi-turn context and triggers degenerative `<think>` loops!
 *
 * @param {string} rawText
 * @returns {{ cleanText: string, extractedThink: string }}
 */
export function stripResidualThinkTags(rawText) {
  let s = String(rawText || '');
  const extracted = [];

  // Protect code fences, `--<ns>:NAME-- ... --<ns>:end--` payload blocks, and inline `` `...` `` spans
  // so source edits / prose mentioning literal `` `<think>...</think>` `` are NEVER ripped apart!
  const maskedSpans = [];
  const mask = (str) =>
    str
      .replace(/--(?:baffle|davai|davag|blenderbot):[A-Za-z0-9_-]+--[\s\S]*?--(?:baffle|davai|davag|blenderbot):end--/g, (m) => {
        const tok = `\x00SPAN_${maskedSpans.length}\x00`;
        maskedSpans.push(m);
        return tok;
      })
      .replace(/`{3,}[\s\S]*?`{3,}/g, (m) => {
        const tok = `\x00SPAN_${maskedSpans.length}\x00`;
        maskedSpans.push(m);
        return tok;
      })
      .replace(/`[^`\n]+`/g, (m) => {
        const tok = `\x00SPAN_${maskedSpans.length}\x00`;
        maskedSpans.push(m);
        return tok;
      });
  const unmask = (str) => {
    let cur = str;
    while (/\x00SPAN_\d+\x00/.test(cur)) {
      cur = cur.replace(/\x00SPAN_(\d+)\x00/g, (_, idx) => maskedSpans[Number(idx)] ?? '');
    }
    return cur;
  };

  s = mask(s);

  // 1. Strip complete `<think>...</think>` AND Ergo `<ctrl1>...<ctrl2>` spans outside code/payloads
  s = s.replace(/(?:<think>([\s\S]*?)<\/think>|<ctrl1>([\s\S]*?)<ctrl2>)\s*/gi, (_, b1, b2) => {
    const body = unmask(b1 ?? b2 ?? '');
    if (body && body.trim()) extracted.push(body.trim());
    return '';
  });

  // 2. Strip prompt-prefilled CoT where `<think>` / `<ctrl1>` was in the prompt and the output has `...</think>` / `...<ctrl2>`
  const lastCtrl2 = s.lastIndexOf('<ctrl2>');
  if (lastCtrl2 !== -1) {
    const preCtrl = unmask(s.slice(0, lastCtrl2)).trim();
    if (preCtrl) extracted.push(preCtrl);
    s = s.slice(lastCtrl2 + 7).replace(/^\r?\n/, '');
  }
  //    (use `lastIndexOf` so double `...\n</think>\n...\n</think>\n` strips all CoT cleanly up to the real reply!)
  const lastClose = s.lastIndexOf('</think>');
  if (lastClose !== -1) {
    const pre = unmask(s.slice(0, lastClose)).trim();
    if (pre) extracted.push(pre);
    s = s.slice(lastClose + 8).replace(/^\r?\n/, '');
  }

  // 3. Strip dangling unclosed `<think>...` if generation hit max_tokens mid-thought
  const danglingOpen = s.indexOf('<think>');
  if (danglingOpen !== -1) {
    const tailThink = unmask(s.slice(danglingOpen + 7)).trim();
    if (tailThink) extracted.push(tailThink);
    s = s.slice(0, danglingOpen).trimEnd();
  }

  s = unmask(s);

  return {
    cleanText: s,
    extractedThink: extracted.join('\n'),
  };
}

const STALL_INTENT_RE =
  /\b(?:i'?ll|i will|i'?m going to|i am going to|let me|let'?s|first,? i|next,? i|now i'?ll)\b/i;

export function detectPrematureStall(prose) {
  const text = String(prose || '').trim();
  if (!text) return 'empty turn';
  if (/(?:^|\s)(?:bf_ops|da_ops)\s*\{\s*"ops"\s*:/s.test(text) || /--baffle:[A-Za-z0-9_-]+--/.test(text)) {
    return 'unfenced bf_ops attempt';
  }
  const paragraphs = text.split(/\n\s*\n/).map((p) => p.trim()).filter(Boolean);
  const lastPara = paragraphs[paragraphs.length - 1] || text;
  const sentences = lastPara.split(/(?<=[.!?])\s+/).filter((s) => s.trim());
  const tail = sentences[sentences.length - 1] || lastPara;
  if (STALL_INTENT_RE.test(tail) && !tail.endsWith('?')) {
    return 'announced intent without ops';
  }
  return null;
}

export class BaffleAgent extends EventEmitter {
  /**
   * @param {{
   *   cfg: object,
   *   router: import('../baffle/router.js').BaffleRouter,
   *   sanitizer: import('../baffle/sanitizer.js').SentinelSanitizer,
   *   keymap?: import('../baffle/keymap.js').SessionKeymap|null,
   *   vault?: import('../vault/secretbox.js').Vault|null,
   *   audit?: import('./audit.js').AuditChain|null,
   *   voice?: import('../channels/voice/transport.js').VoiceManager|null,
   *   sandbox: import('./sandbox.js').Sandbox,
   *   journal: import('./journal.js').Journal,
   *   systemPrompt: string,
   *   logEvent?: (type: string, data: object) => void
   * }} deps
   */
  constructor(deps) {
    super();
    Object.assign(this, deps);
    this.messages = []; // Sentinel-scrubbed conversation history!
    this.busy = false;
    this.controller = null;
    this.steers = [];
    this.stats = { turns: 0, ops: 0, inTokens: 0, outTokens: 0, cost: 0 };
  }

  steer(text) {
    const scrubbed = this.sanitizer.scrub(text);
    this.steers.push(scrubbed);
    this.emit('steer-queued', { text: scrubbed });
  }

  cancel() {
    this.controller?.abort();
  }

  async #persistKeymap() {
    if (this.keymap && this.vault?.unlocked) {
      await this.keymap.save(this.sanitizer.exportMap()).catch(() => {});
    }
  }

  /**
   * Run an interactive or headless user prompt to completion.
   */
  async run(rawUserInput) {
    if (this.busy) throw new Error('Agent is already busy');
    this.busy = true;
    this.controller = new AbortController();
    const { signal } = this.controller;

    try {
      // 1. Scrub raw user input into `@vault:*` & `@sym:*` sentinels BEFORE logging or sending!
      const safeInput = this.sanitizer.scrub(rawUserInput);
      await this.#persistKeymap();

      this.messages.push({ role: 'user', content: [{ type: 'text', text: safeInput }] });
      this.logEvent?.('user', { text: safeInput });

      let repairs = 0;
      let nudges = 0;
      let consecutiveReadOnlySteps = 0;
      const seenReadRanges = new Set();

      for (let step = 0; step < MAX_STEPS; step++) {
        if (signal.aborted) {
          this.emit('cancelled');
          return;
        }

        // Drain mid-run operator steers
        if (this.steers.length > 0) {
          const combined = this.steers.splice(0).join('\n');
          this.messages.push({
            role: 'user',
            content: [
              {
                type: 'text',
                text: `Operator steer (supersedes prior instruction):\n${combined}`,
              },
            ],
          });
          this.logEvent?.('steered', { text: combined });
        }

        // Auto-compact older multi-file `bf_results` payloads ONLY when approaching ~80% of the active
        // context window (e.g. ~680 KB / ~210k tokens on 256k B200, or ~2.5 MB on `--ctx 1m`!).
        const modalCtxToks = this.router?.modalManager?.isReady()
          ? this.router.modalManager.maxModelLen || 262144
          : 0;
        const maxCtxChars = modalCtxToks > 0
          ? Math.max(48_000, Math.floor((modalCtxToks - Math.min(36_000, Math.floor(modalCtxToks * 0.2))) * 3.1))
          : this.cfg?.maxContextChars || 550_000;
        const comp = compactMessagesInPlace(this.messages, maxCtxChars);
        if (comp.compacted) {
          this.logEvent?.('compact', comp);
          this.emit('compact', comp);
        }

        this.stats.turns++;
        this.emit('turn-start', { turn: this.stats.turns, route: this.router.name, model: this.router.model });

        let fullText = '';
        let fullThinking = '';
        let turnUsage = null;

        try {
          for await (const ev of this.router.send({
            system: this.systemPrompt,
            messages: this.messages,
            signal,
            isFollowUpStep: step > 0,
          })) {
            if (ev.t === 'thinking') {
              fullThinking += ev.delta;
              this.emit('thinking', ev.delta);
            } else if (ev.t === 'text') {
              fullText += ev.delta;
              // Hydrate `@sym:*` (never `@vault:*`!) for live operator TUI display if desired
              this.emit('text', ev.delta);
            } else if (ev.t === 'usage') {
              turnUsage = ev;
              this.stats.inTokens += ev.contextIn || ev.in || 0;
              this.stats.outTokens += ev.out || 0;
              this.emit('usage', ev);
            }
          }
        } catch (err) {
          if (signal.aborted || err?.cancelled || err?.name === 'AbortError') {
            this.logEvent?.('cancelled', {
              step,
              thinkingChars: fullThinking.length,
              partialTextChars: fullText.length,
            });
            this.emit('cancelled');
            return;
          }
          const safeErr = this.sanitizer.scrub(err.message || String(err));
          this.logEvent?.('error', { message: safeErr });
          this.emit('error', { message: safeErr });
          return;
        }

        const stripped = stripResidualThinkTags(fullText);
        if (stripped.extractedThink) {
          fullThinking = fullThinking ? `${fullThinking}\n${stripped.extractedThink}` : stripped.extractedThink;
        }
        const safeAssistantText = this.sanitizer.scrub(stripped.cleanText);
        const safeThinking = fullThinking ? this.sanitizer.scrub(fullThinking) : '';
        this.messages.push({ role: 'assistant', content: [{ type: 'text', text: safeAssistantText }] });
        this.logEvent?.('assistant', {
          text: safeAssistantText,
          ...(safeThinking
            ? {
                thinkingChars: safeThinking.length,
                thinkingTail: safeThinking.slice(-400),
              }
            : {}),
          ...(turnUsage ? { usage: turnUsage } : {}),
        });
        this.emit('turn-end', { text: safeAssistantText, thinking: safeThinking });

        const extracted = extractBfOps(safeAssistantText);
        for (const art of extracted.artifacts) {
          this.emit('artifact', art);
        }

        if (extracted.parseError) {
          if (repairs++ < MAX_REPAIRS) {
            // Prune the malformed assistant turn once we append the compact `[PROTOCOL_ERROR]` prompt
            // so broken small-model syntax never pollutes subsequent in-context KV history (`baffle.md` §9.2)!
            this.messages.pop();
            const msg =
              `[PROTOCOL_ERROR] Your previous bf_ops block failed to parse (${extracted.parseError}). ` +
              `Re-emit strictly ONE valid \`\`\`bf_ops block with \`{"ops":[...]}\` and closed \`--baffle:ID-- ... --baffle:end--\` payloads.`;
            this.messages.push({ role: 'user', content: [{ type: 'text', text: msg }] });
            this.emit('repair', { error: extracted.parseError });
            continue;
          }
          this.emit('error', { message: `bf_ops parse failed: ${extracted.parseError}` });
          return;
        }

        // Remove any transient `[PROTOCOL_ERROR]` or `[STALL_NUDGE]` prompt once a clean turn succeeds
        if (
          this.messages.length >= 2 &&
          this.messages[this.messages.length - 2]?.role === 'user' &&
          (this.messages[this.messages.length - 2]?.content?.[0]?.text?.startsWith('[PROTOCOL_ERROR]') ||
            this.messages[this.messages.length - 2]?.content?.[0]?.text?.startsWith('[STALL_NUDGE]'))
        ) {
          this.messages.splice(this.messages.length - 2, 1);
        }

        // No ops emitted -> check whether the model prematurely stalled (announced intent without
        // emitting a `bf_ops` block, or emitted empty output) before treating it as done!
        if (!extracted.ops) {
          if (this.steers.length > 0) {
            nudges = 0;
            continue;
          }
          const stallReason = detectPrematureStall(extracted.prose || safeAssistantText);
          if (stallReason && nudges++ < MAX_NUDGES) {
            const nudgeMsg =
              `[STALL_NUDGE] Your turn ended without a \`\`\`bf_ops block (${stallReason}). ` +
              `Emit ONE valid \`\`\`bf_ops block now to execute the step, or state your final conclusion plainly if all work is truly finished.`;
            this.messages.push({ role: 'user', content: [{ type: 'text', text: nudgeMsg }] });
            this.emit('nudge', { attempt: nudges, reason: stallReason });
            continue;
          }
          this.emit('done', { stats: this.stats });
          return;
        }
        repairs = 0;
        nudges = 0;

        const norm = normalizeBfBatch(extracted.ops);
        if (norm.errors.length > 0) {
          const errBlock = formatBfResults({ status: 'plan-failed', errors: norm.errors, results: [] });
          this.messages.push({ role: 'user', content: [{ type: 'text', text: errBlock }] });
          this.emit('ops-result', { status: 'plan-failed', errors: norm.errors, results: [] });
          continue;
        }

        this.emit('ops-parsed', norm.ops);

        const outcome = await executeBfBatch(norm.ops, {
          sandbox: this.sandbox,
          journal: this.journal,
          sanitizer: this.sanitizer,
          vault: this.vault,
          audit: this.audit,
          voice: this.voice,
          mandate: this.cfg?.mandate,
          cfg: this.cfg,
          sessionDir: this.sessionDir,
          shellTimeout: this.cfg?.shellTimeout || 120_000,
          signal,
          approve: (req) =>
            new Promise((resolve) => {
              if (this.cfg?.yolo) return resolve({ allow: true });
              this.emit('approval-request', { ...req, respond: resolve });
            }),
        });

        this.stats.ops += outcome.results.filter((r) => r.ok).length;
        await this.#persistKeymap();

        const formatted = formatBfResults(outcome);
        this.logEvent?.('ops-result', { status: outcome.status, results: outcome.results, errors: outcome.errors });
        this.emit('ops-result', outcome);

        const allReadOnly = norm.ops.length > 0 && norm.ops.every((o) => READ_ONLY_OPS.has(o.op));
        let duplicateReadCount = 0;
        for (const o of norm.ops) {
          if (o.op === 'read') {
            const rk = `${o.path}:${o.lines ? `${o.lines[0]}-${o.lines[1]}` : 'ALL'}`;
            if (seenReadRanges.has(rk) || seenReadRanges.has(`${o.path}:ALL`)) {
              duplicateReadCount++;
            }
            seenReadRanges.add(rk);
          }
        }
        if (allReadOnly) {
          consecutiveReadOnlySteps++;
        } else {
          consecutiveReadOnlySteps = 0;
          seenReadRanges.clear(); // file mutations invalidate prior read cache
        }

        // Hard convergence synthesis: if the model spent `READ_ONLY_CONVERGE_HARD` consecutive turns purely
        // reading/grepping (or hit `step === MAX_STEPS - 2`), force a synthesis turn so the run NEVER exits
        // silently at `MAX_STEPS` without delivering its answer!
        const forceSynthesisNow =
          consecutiveReadOnlySteps >= READ_ONLY_CONVERGE_HARD ||
          step >= MAX_STEPS - 2 ||
          (duplicateReadCount > 0 && consecutiveReadOnlySteps >= 6);

        let convergenceHint = '';
        if (forceSynthesisNow) {
          convergenceHint =
            `\n\n[CONVERGENCE_REQUIRED] You have executed ${consecutiveReadOnlySteps} consecutive read-only inspection turns` +
            (duplicateReadCount > 0 ? ' (including duplicate reads of files already in context)' : '') +
            `. Do NOT emit any more \`bf_ops\` blocks — synthesize everything you have gathered and write your complete, concrete answer/plan in prose right now.`;
        } else if (consecutiveReadOnlySteps >= READ_ONLY_CONVERGE_SOFT) {
          convergenceHint =
            `\n\n[Note: ${consecutiveReadOnlySteps} read-only turns elapsed. Batch any final essential reads into at most ONE more turn, or stop emitting \`bf_ops\` and deliver your conclusion now.]`;
        }

        if (outcome.status === 'denied') {
          this.messages.push({
            role: 'user',
            content: [
              {
                type: 'text',
                text: `${formatted}\nStop or ask the operator before retrying.\n${SWA_SYNTAX_ANCHOR}`,
              },
            ],
          });
        } else {
          this.messages.push({
            role: 'user',
            content: [
              {
                type: 'text',
                text:
                  `Results of your bf_ops batch — continue or state your conclusion:\n\n${formatted}\n` +
                  (forceSynthesisNow ? convergenceHint.trimStart() : `${SWA_SYNTAX_ANCHOR}${convergenceHint}`),
              },
            ],
          });
        }
      }

      // Safety net if `MAX_STEPS` is ever reached: surface a clear message instead of exiting silently!
      this.emit('error', {
        message: `Stopped after ${MAX_STEPS} turns without a final prose conclusion (try narrowing the prompt or steering with follow-up instructions).`,
      });
    } finally {
      this.busy = false;
      this.controller = null;
    }
  }
}