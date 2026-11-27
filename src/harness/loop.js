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

const MAX_STEPS = 40;
const MAX_REPAIRS = 2;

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
            this.emit('cancelled');
            return;
          }
          const safeErr = this.sanitizer.scrub(err.message || String(err));
          this.logEvent?.('error', { message: safeErr });
          this.emit('error', { message: safeErr });
          return;
        }

        const safeAssistantText = this.sanitizer.scrub(fullText);
        this.messages.push({ role: 'assistant', content: [{ type: 'text', text: safeAssistantText }] });
        this.logEvent?.('assistant', {
          text: safeAssistantText,
          ...(turnUsage ? { usage: turnUsage } : {}),
        });
        this.emit('turn-end', { text: safeAssistantText, thinking: fullThinking });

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

        // Remove any transient `[PROTOCOL_ERROR]` nudge once a clean turn succeeds
        if (
          this.messages.length >= 2 &&
          this.messages[this.messages.length - 2]?.role === 'user' &&
          this.messages[this.messages.length - 2]?.content?.[0]?.text?.startsWith('[PROTOCOL_ERROR]')
        ) {
          this.messages.splice(this.messages.length - 2, 1);
        }

        // No ops emitted -> model reached its conclusion!
        if (!extracted.ops) {
          this.emit('done', { stats: this.stats });
          return;
        }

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
                text: `Results of your bf_ops batch — continue or state your conclusion:\n\n${formatted}\n${SWA_SYNTAX_ANCHOR}`,
              },
            ],
          });
        }
      }
    } finally {
      this.busy = false;
      this.controller = null;
    }
  }
}