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
import {
  executeBfBatch,
  formatBfResults,
  execShellCommand,
  bindVaultSecretsToShellEnv,
  collapseCarriageReturns,
  truncateMiddle,
} from './executor.js';
import { isRepoPublishCommand, scanForRawSecrets } from '../baffle/leak_guard.js';
import { opBfTx, saveBaffleTxState } from './tx.js';
import { runBoostedTurn } from './boost.js';
import { buildBaffleSystemPrompt, buildSwaSyntaxAnchor } from './prompt.js';
import {
  createCompletionGateStats,
  bumpCompletionGateStat,
  evaluateTurnCompletionGate,
} from './completion_gate.js';
import { isVerificationShellCommand } from '../session/scenario_recorder.js';
import { isTransientStreamError } from '../providers/watchdog.js';
import { resolveMaxContextChars, resolveModelModalities } from '../baffle/model_specs.js';
import {
  extractMediaRefs,
  loadImage,
  loadVideo,
  youtubeRef,
} from '../context/media.js';

const MAX_STEPS = 48;
const MAX_REPAIRS = 2;
const MAX_NUDGES = 2;
// Soft exploration ceiling: after this many consecutive read-only turns (`read`/`grep`/`glob`/`list` with
// zero mutations), inject a convergence directive so DPO-eager small models synthesize their answer instead
// of reading slices until `MAX_STEPS`!
const READ_ONLY_CONVERGE_SOFT = 12;
const READ_ONLY_CONVERGE_HARD = 18;
import fs from 'node:fs';
import path from 'node:path';

const READ_ONLY_OPS = new Set([
  'read',
  'list',
  'grep',
  'glob',
  'shard',
  'voice.status',
  'modem.devices',
  'browse.snapshot',
  'browse.find',
  'mail.status',
  'maneuver.list',
]);
// Default context compaction threshold (~160k chars ≈ ~46k tokens), keeping multi-file reads well under
// Modal vLLM's 65,536-token `--max-model-len` ceiling (with 8k–16k generation headroom)!
const DEFAULT_MAX_CONTEXT_CHARS = 160_000;

/**
 * Evict the oldest large `bf_results` payloads from `messages` when accumulated `read`/`grep` outputs
 * approach the model's context ceiling — preserving the initial user goal (`messages[0]`), all assistant
 * reasoning/decisions, and the most recent 2 turns verbatim (`davai/src/context/compact.js` Rule 1!).
 */
export function isContextOverflowError(err) {
  if (!err || err.cancelled || err.name === 'AbortError') return false;
  const msg = String(err.message || err);
  return /exceeds the maximum|maximum number of tokens|maximum context length|context_length_exceeded|prompt is too long|token count.*exceeds|input_tokens.*exceed/i.test(
    msg,
  );
}

export function compactMessagesInPlace(messages, maxChars = DEFAULT_MAX_CONTEXT_CHARS, opts = {}) {
  const baseChars = Math.max(0, Number(opts?.systemChars) || 0);
  const measure = () =>
    baseChars + messages.reduce((sum, m) => sum + (m.content?.[0]?.text?.length || 0), 0);

  const beforeChars = measure();
  if (beforeChars <= maxChars || messages.length <= 4) {
    return { compacted: false, freedChars: 0, evictedCount: 0, beforeChars, afterChars: beforeChars };
  }

  const targetChars = Math.floor(maxChars * 0.72);
  const protectedFrom = Math.max(1, messages.length - 4); // protect first user goal + latest 2 exchanges
  let evictedCount = 0;

  for (let i = 1; i < protectedFrom && measure() > targetChars; i++) {
    const m = messages[i];
    if (m?._pinned) continue;
    const txt = m.content?.[0]?.text || '';
    if (m.role === 'user' && txt.slice(0, 256).includes('```bf_results') && txt.length > 900) {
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
    if (m?._pinned) continue;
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

  // Third pass if still over target (e.g. paste-heavy / operator-shell / 170-turn medium assistant blocks):
  // trim older paste/shell user payloads > 1.8 KB and assistant blocks > 3.2 KB outside protected tail.
  for (let i = 1; i < protectedFrom && measure() > targetChars; i++) {
    const m = messages[i];
    if (m?._pinned) continue;
    const txt = m.content?.[0]?.text || '';
    if (
      m.role === 'user' &&
      txt.length > 1800 &&
      (m._kind === 'paste' ||
        /^\[paste\s*#\d+\]/i.test(txt) ||
        txt.startsWith('The operator ran a shell command') ||
        txt.startsWith('The operator ran a `tx` script'))
    ) {
      const head = txt.split('\n').slice(0, 6).join('\n').slice(0, 900);
      m.content = [
        {
          type: 'text',
          text: `${head}\n…[earlier operator segment truncated by auto-compact (~${Math.round(txt.length / 1024)} KB)]`,
        },
      ];
      evictedCount++;
    } else if (m.role === 'assistant' && txt.length > 3200) {
      m.content = [
        {
          type: 'text',
          text: `${txt.slice(0, 1200)}\n…[earlier assistant turn truncated by auto-compact]…\n${txt.slice(-800)}`,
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
    beforeChars,
    afterChars,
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

  // 1. Strip complete `<think>...</think>`, Ergo `<ctrl1>...<ctrl2>`, AND NemoChonk `[THINK]...[/THINK]` spans outside code/payloads
  s = s.replace(/(?:<think>([\s\S]*?)<\/think>|<ctrl1>([\s\S]*?)<ctrl2>|\[THINK\]([\s\S]*?)\[\/THINK\])\s*/gi, (_, b1, b2, b3) => {
    const body = unmask(b1 ?? b2 ?? b3 ?? '');
    if (body && body.trim()) extracted.push(body.trim());
    return '';
  });

  // 2. Strip prompt-prefilled CoT where `<think>` / `<ctrl1>` / `[THINK]` was in the prompt and output has closing tag
  const lastCtrl2 = s.lastIndexOf('<ctrl2>');
  if (lastCtrl2 !== -1) {
    const preCtrl = unmask(s.slice(0, lastCtrl2)).trim();
    if (preCtrl) extracted.push(preCtrl);
    s = s.slice(lastCtrl2 + 7).replace(/^\r?\n/, '');
  }
  const lastCloseBracketThink = s.lastIndexOf('[/THINK]');
  if (lastCloseBracketThink !== -1) {
    const preBt = unmask(s.slice(0, lastCloseBracketThink)).trim();
    if (preBt) extracted.push(preBt);
    s = s.slice(lastCloseBracketThink + 8).replace(/^\r?\n/, '');
  }
  //    (use `lastIndexOf` so double `...\n</think>\n...\n</think>\n` strips all CoT cleanly up to the real reply!)
  const lastClose = s.lastIndexOf('</think>');
  if (lastClose !== -1) {
    const pre = unmask(s.slice(0, lastClose)).trim();
    if (pre) extracted.push(pre);
    s = s.slice(lastClose + 8).replace(/^\r?\n/, '');
  }

  // 3. Strip dangling unclosed `<think>...` or `[THINK]...` if generation hit max_tokens mid-thought
  const danglingBracket = s.indexOf('[THINK]');
  if (danglingBracket !== -1) {
    const tailBt = unmask(s.slice(danglingBracket + 7)).trim();
    if (tailBt) extracted.push(tailBt);
    s = s.slice(0, danglingBracket).trimEnd();
  }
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

export const LEAKED_PLAINTEXT_COT_RE = /^\s*(?:Thinking Process|Thought Process|Internal Reasoning)\s*:/i;

const ABORTED_DRAFT_IN_COT_RE =
  /<(?:da_ops|bf_ops|dr_ops|bl_ops|tool_call|function_calls)\b|<｜DSML｜|```(?:da_ops|bf_ops|dr_ops|bl_ops)\b|--(?:davai|baffle|davag|blenderbot):|"ops"\s*:\s*\[/i;
const UNQUOTED_BLEED_IN_COT_RE = /<(?:da_ops|bf_ops|dr_ops|bl_ops|tool_call|function_calls)\b|<｜DSML｜/i;

/**
 * Scrub banked `reasoning_content` / `thinking` traces when a reasoning parser splits on the *last*
 * `</think>` of a double-closed thought (e.g. `Let me check.</think>\n\n<da_ops...`), while keeping
 * legitimate backtick-quoted mentions like `` `<think>` `` intact.
 *
 * @param {string} rawThinking
 * @returns {string}
 */
export function sanitizeReasoningContent(rawThinking) {
  const raw = String(rawThinking || '').trim();
  if (!raw) return '';

  const spans = [];
  const maskCode = (str) =>
    str
      .replace(/`{3,}[\s\S]*?`{3,}/g, (m) => {
        const tok = `\x00CSPAN_${spans.length}\x00`;
        spans.push(m);
        return tok;
      })
      .replace(/`[^`\n]+`/g, (m) => {
        const tok = `\x00CSPAN_${spans.length}\x00`;
        spans.push(m);
        return tok;
      });
  const unmaskCode = (str) => {
    let cur = str;
    while (/\x00CSPAN_\d+\x00/.test(cur)) {
      cur = cur.replace(/\x00CSPAN_(\d+)\x00/g, (_, idx) => spans[Number(idx)] ?? '');
    }
    return cur;
  };

  let s = maskCode(raw).replace(/^(?:<think>|<ctrl1>)\s*/i, '');
  const closeMatch = /<\/think>|<ctrl2>/i.exec(s);
  if (closeMatch) {
    const pre = s.slice(0, closeMatch.index).trim();
    const post = s.slice(closeMatch.index + closeMatch[0].length).trim();
    if (ABORTED_DRAFT_IN_COT_RE.test(unmaskCode(post))) {
      s = pre;
    } else {
      const cleanPost = post.replace(/<\/?think>|<ctrl[12]>/gi, '').trim();
      s = pre && cleanPost ? `${pre}\n${cleanPost}` : pre || cleanPost;
    }
  }
  s = s.replace(/<\/?think>|<ctrl[12]>/gi, '');
  const bleedMatch = UNQUOTED_BLEED_IN_COT_RE.exec(s);
  if (bleedMatch) {
    s = s.slice(0, bleedMatch.index).trim();
  }
  return unmaskCode(s).trim();
}

/**
 * Return true if `rawThinking` contains an unquoted `<think>`/`</think>`/`<ctrl1>`/`<ctrl2>`
 * or aborted ops/tool tag outside backtick code spans.
 */
export function hasUnquotedTagInReasoning(rawThinking) {
  const raw = String(rawThinking || '').trim();
  if (!raw) return false;
  const unquoted = raw
    .replace(/`{3,}[\s\S]*?`{3,}/g, '')
    .replace(/`[^`\n]+`/g, '');
  return /<\/?think>|<ctrl[12]>|<(?:da_ops|bf_ops|dr_ops|bl_ops|tool_call|function_calls)\b|<｜DSML｜/i.test(
    unquoted,
  );
}

const REPEAT_WINDOW = 2048;
const REPEAT_PROBE = 64;
const REPEAT_MAX_PERIOD = 512;
const REPEAT_MIN_REPEATS = 4;
const REPEAT_CHECK_EVERY = 1024;

/**
 * Exact-periodicity tail check for runaway cyclic decoding (`text` or `thinking`).
 * Requires >= 4 verbatim repeats of a `1..512`-char unit filling a `2048`-char window.
 */
export function detectStreamRepetition(text) {
  if (!text || text.length < REPEAT_WINDOW) return null;
  const tail = text.slice(-REPEAT_WINDOW);
  const probe = tail.slice(-REPEAT_PROBE);
  const at = tail.lastIndexOf(probe, tail.length - REPEAT_PROBE - 1);
  if (at < 0) return null;
  const period = tail.length - REPEAT_PROBE - at;
  if (period < 1 || period > REPEAT_MAX_PERIOD) return null;
  if (tail.length / period < REPEAT_MIN_REPEATS) return null;
  if (tail.slice(period) !== tail.slice(0, -period)) return null;
  return { period, repeats: Math.floor(tail.length / period), unit: tail.slice(-period) };
}

const STALL_INTENT_RE =
  /\b(?:i'?ll|i will|i'?m going to|i am going to|let me|let'?s|first,? i|next,? i|now i'?ll)\b/i;

function stripMarkdownCodeForStallCheck(text) {
  return String(text || '')
    .replace(/`{3,}[\s\S]*?`{3,}/g, ' ')
    .replace(/~{3,}[\s\S]*?~{3,}/g, ' ')
    .replace(/`[^`\n]+`/g, ' ');
}

export function detectPrematureStall(prose, opts = {}) {
  const text = String(prose || '').trim();
  if (!text) return 'empty turn';
  if (opts?.afterObservation && /^(?:pong|ping)[.!?]*$/i.test(text)) {
    return 'degenerate single-word echo after bf_results';
  }
  const unquoted = stripMarkdownCodeForStallCheck(text);
  if (
    /(?:^|\s)(?:bf_ops|da_ops)\s*\{\s*"ops"\s*:/s.test(unquoted) ||
    /^[ \t]*--(?:baffle|davai):[A-Za-z0-9_.-]+--[ \t]*\r?$/m.test(unquoted)
  ) {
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
    /** Operator `tx` snippets typed mid-run, applied atomically at the next turn boundary. */
    this.pendingTx = [];
    /** Chronological session log of both agent and operator `tx` REPL executions. */
    this.txHistory = [];
    this.nextTxSeq = 1;
    this.nextApprovalId = 1;
    /** Staged system prompt rebuild when `/tx on|off` is toggled while a turn is in flight. */
    this.pendingSystemPrompt = null;
    this.txState =
      deps.txState && typeof deps.txState === 'object' && !Array.isArray(deps.txState)
        ? deps.txState
        : {};
    if (Array.isArray(deps.txHistory) && deps.txHistory.length) {
      this.txHistory = deps.txHistory.slice(-500);
      const maxSeq = this.txHistory.reduce((m, e) => Math.max(m, Number(e?.seq) || 0), 0);
      this.nextTxSeq = maxSeq + 1;
    }
    this.stats = {
      turns: 0,
      ops: 0,
      inTokens: 0,
      outTokens: 0,
      cost: 0,
      ...createCompletionGateStats(),
    };
    /** Live provider token-density calibration (`chars / promptTokenCount`) so 1M-window sessions compact on time. */
    this.tokenCalibration = {
      charsPerToken: null,
      lastContextTokens: null,
      lastMeasuredChars: 0,
    };
    /** Per-turn TTFT & throughput telemetry for `/tps`. */
    this.perfTurns = [];
    /** Persistent Copy-on-Write runner-up beams across Multi-Trunk KV-Forest boost steps. */
    this.cowBeams = [];
    /** Media attachments (`/image`, `/video`, `/youtube`, or Web GUI uploads) queued before next turn/steer. */
    this.pendingAttachments = [];
    this._activeTurnAbort = null;
    this._inThinkingPhase = false;
    this._preemptReason = null;
    this._skipThinkingOnce = false;
  }

  get inThinkingPhase() {
    return Boolean(this.busy && this._inThinkingPhase);
  }

  totalPromptChars() {
    let sum = (this.systemPrompt || '').length;
    for (const m of this.messages) {
      if (Array.isArray(m?.content)) {
        for (const p of m.content) {
          if (typeof p?.text === 'string') sum += p.text.length;
        }
      }
    }
    return sum;
  }

  /**
   * Resolve multimodal capabilities (`images`, `video`, `nativeYouTubeUrl`) of the active route,
   * including an actively spawning or ready E2EE Modal worker.
   */
  activeModalities() {
    const modalMgr = this.router?.modalManager || null;
    if (modalMgr && (modalMgr.isReady?.() || modalMgr.state === 'spawning')) {
      return resolveModelModalities({
        provider: 'modal-e2ee',
        model: modalMgr.model,
        modalManager: modalMgr,
      });
    }
    const adapter = this.router?.pickAdapter ? this.router.pickAdapter({ isFollowUpStep: false }) : null;
    return resolveModelModalities({
      provider: adapter?.name || this.router?.name || this.cfg?.provider || '',
      model: adapter?.model || this.router?.model || this.cfg?.model || '',
      modalManager: modalMgr,
    });
  }

  /**
   * Commit structured image, local video, or YouTube attachments onto `this.messages` and
   * log metadata-only `attachment` events (raw base64 bytes NEVER touch `transcript.jsonl`).
   */
  commitMediaAttachments(attachments = [], { emitEvent = true } = {}) {
    const committed = [];
    for (const raw of attachments) {
      if (!raw) continue;
      const kind = raw.kind || (raw.uri ? 'youtube' : raw.mediaType?.startsWith('video/') ? 'video' : 'image');
      let part;
      let label;
      if (kind === 'youtube') {
        const safeUri = this.sanitizer ? this.sanitizer.scrub(String(raw.uri || '')) : String(raw.uri || '');
        label = raw.label
          ? this.sanitizer
            ? this.sanitizer.scrub(String(raw.label))
            : String(raw.label)
          : `youtube ${safeUri}`;
        part = {
          type: 'video',
          kind: 'youtube',
          uri: safeUri,
          ...(raw.videoId ? { videoId: raw.videoId } : {}),
          minutes: Number(raw.minutes) || 10,
          assumed: Boolean(raw.assumed),
          tokens: Number(raw.tokens) || 0,
          name: safeUri,
        };
      } else if (kind === 'video') {
        const safeName = this.sanitizer
          ? this.sanitizer.scrub(String(raw.name || 'video.mp4'))
          : String(raw.name || 'video.mp4');
        const bytes = Number(raw.bytes) || 0;
        const mb = (bytes / 1024 / 1024).toFixed(1);
        label = raw.label
          ? this.sanitizer
            ? this.sanitizer.scrub(String(raw.label))
            : String(raw.label)
          : `video ${safeName} (${mb}MB)`;
        part = {
          type: 'video',
          kind: 'video',
          mediaType: raw.mediaType || 'video/mp4',
          data: raw.data,
          bytes,
          tokens: Number(raw.tokens) || 0,
          name: safeName,
        };
      } else {
        const safeName = this.sanitizer
          ? this.sanitizer.scrub(String(raw.name || 'image.png'))
          : String(raw.name || 'image.png');
        const bytes = Number(raw.bytes) || 0;
        const kb = Math.max(1, Math.round(bytes / 1024));
        label = raw.label
          ? this.sanitizer
            ? this.sanitizer.scrub(String(raw.label))
            : String(raw.label)
          : `image ${safeName} (${kb}KB)`;
        part = {
          type: 'image',
          kind: 'image',
          mediaType: raw.mediaType || 'image/png',
          data: raw.data,
          bytes,
          tokens: Number(raw.tokens) || 0,
          name: safeName,
        };
      }

      this.messages.push({
        role: 'user',
        _kind: 'media',
        _mediaKind: kind,
        _mediaLabel: label,
        _mediaTokens: part.tokens,
        _mediaBytes: part.bytes || 0,
        content: [part],
      });

      const meta = {
        kind,
        label,
        name: part.name,
        ...(part.mediaType ? { mediaType: part.mediaType } : {}),
        ...(part.bytes ? { bytes: part.bytes } : {}),
        ...(part.uri ? { uri: part.uri, minutes: part.minutes, assumed: part.assumed } : {}),
        ...(raw.sourcePath
          ? {
              sourcePath: this.sanitizer
                ? this.sanitizer.scrub(String(raw.sourcePath))
                : String(raw.sourcePath),
            }
          : {}),
        tokens: part.tokens,
      };
      this.logEvent?.('attachment', meta);
      if (emitEvent) this.emit('attachment', meta);
      committed.push(meta);
    }
    if (committed.length > 0) {
      void this.#persistKeymap();
    }
    return committed;
  }

  /**
   * Attach media immediately when idle, or queue for the next prompt / steer boundary when busy.
   */
  attachMedia(item, { queueOnly = false, emitEvent = true } = {}) {
    if (!item) return { queued: false, attachment: null };
    if (this.busy || queueOnly) {
      this.pendingAttachments.push(item);
      const safeName = this.sanitizer
        ? this.sanitizer.scrub(String(item.uri || item.name || 'attachment'))
        : String(item.uri || item.name || 'attachment');
      const queuedMeta = {
        kind: item.kind || (item.uri ? 'youtube' : 'image'),
        name: safeName,
        tokens: Number(item.tokens) || 0,
        bytes: Number(item.bytes) || 0,
        minutes: item.minutes,
        assumed: item.assumed,
        queuedCount: this.pendingAttachments.length,
      };
      if (emitEvent) this.emit('attachment-queued', queuedMeta);
      return { queued: true, attachment: queuedMeta };
    }
    const [committed] = this.commitMediaAttachments([item], { emitEvent });
    return { queued: false, attachment: committed || null };
  }

  #extractInlineMedia(rawText) {
    if (!rawText || typeof rawText !== 'string' || !rawText.includes('@')) {
      return { text: String(rawText ?? ''), media: [] };
    }
    const extracted = extractMediaRefs(rawText, this.sandbox);
    const media = [];
    if (!extracted.images.length && !extracted.videos.length && !extracted.youtube.length) {
      return { text: extracted.text, media };
    }
    const caps = this.activeModalities();
    const activeModelLabel = this.router?.model || this.cfg?.model || 'active model';

    for (const imgPath of extracted.images) {
      if (!caps.images) {
        const msg = `${activeModelLabel} does not accept image inputs — ${imgPath} was not attached (switch to Gemini or Muse Glimmer 1.5).`;
        this.emit('attachment-warning', { kind: 'image', ref: imgPath, message: msg });
        continue;
      }
      try {
        media.push(loadImage(imgPath, this.sandbox));
      } catch (err) {
        this.emit('attachment-warning', { kind: 'image', ref: imgPath, message: err.message });
      }
    }

    for (const ytUrl of extracted.youtube) {
      if (!caps.video) {
        const msg = `${activeModelLabel} does not accept video inputs — ${ytUrl} was not attached (switch to Gemini or \`/modal spawn 1xb200 muse-glimmer-1.5-30b\`).`;
        this.emit('attachment-warning', { kind: 'youtube', ref: ytUrl, message: msg });
        continue;
      }
      try {
        media.push(youtubeRef(ytUrl));
      } catch (err) {
        this.emit('attachment-warning', { kind: 'youtube', ref: ytUrl, message: err.message });
      }
    }

    for (const vidPath of extracted.videos) {
      if (!caps.video) {
        const msg = `${activeModelLabel} does not accept video inputs — ${vidPath} was not attached (switch to Gemini or \`/modal spawn 1xb200 muse-glimmer-1.5-30b\`).`;
        this.emit('attachment-warning', { kind: 'video', ref: vidPath, message: msg });
        continue;
      }
      try {
        media.push(loadVideo(vidPath, this.sandbox));
      } catch (err) {
        this.emit('attachment-warning', { kind: 'video', ref: vidPath, message: err.message });
      }
    }

    return { text: extracted.text, media };
  }

  notePromptTokenUsage(contextTokens) {
    const actual = Number(contextTokens || 0);
    if (!Number.isFinite(actual) || actual < 512) return;
    const curChars = this.totalPromptChars();
    const observed = curChars / actual;
    if (Number.isFinite(observed) && observed >= 1.2 && observed <= 6.0) {
      const prev = this.tokenCalibration.charsPerToken;
      this.tokenCalibration.charsPerToken =
        prev == null ? observed : prev * 0.3 + observed * 0.7;
    }
    this.tokenCalibration.lastContextTokens = actual;
    this.tokenCalibration.lastMeasuredChars = curChars;
  }

  /**
   * Append redacted multi-line paste segments to `this.messages` and `transcript.jsonl`.
   */
  commitPastes(pastes = [], { emitEvent = true } = {}) {
    const committed = [];
    for (const p of pastes) {
      if (!p) continue;
      const rawBody = p.redactedText ?? p.text ?? '';
      const redactedText = this.sanitizer ? this.sanitizer.scrub(String(rawBody)) : String(rawBody);
      const lines = Number(p.lines) || redactedText.split(/\r?\n/).length;
      const n = Number(p.n) || 1;
      const sentinel = `[paste #${n}]`;
      const label = `paste #${n} (${lines} lines)`;
      const segText = `${sentinel}\n${redactedText}`;
      this.messages.push({
        role: 'user',
        _kind: 'paste',
        _pasteId: n,
        _pasteLines: lines,
        content: [{ type: 'text', text: segText }],
      });
      const entry = { n, lines, sentinel, label, redactedText, text: segText };
      this.logEvent?.('paste', entry);
      if (emitEvent) this.emit('paste', entry);
      committed.push(entry);
    }
    if (committed.length > 0) {
      void this.#persistKeymap();
    }
    return committed;
  }

  steer(text, { interrupt = false, pastes = null, media = null } = {}) {
    const consumed = Array.isArray(pastes)
      ? { text, pastes }
      : this.pastes && typeof this.pastes.consume === 'function'
        ? this.pastes.consume(text, { sanitizer: this.sanitizer })
        : { text, pastes: [] };
    // Extract `@image`, `@video`, and `@<youtube-url>` BEFORE URL sentinel scrubbing!
    const inlineMedia = this.#extractInlineMedia(consumed.text);
    const queuedMedia = [
      ...this.pendingAttachments.splice(0),
      ...(Array.isArray(media) ? media : []),
      ...inlineMedia.media,
    ];
    const scrubbed = this.sanitizer.scrub(inlineMedia.text);
    const normPastes = (consumed.pastes || []).map((p) => {
      const redactedText = this.sanitizer
        ? this.sanitizer.scrub(String(p.redactedText ?? p.text ?? ''))
        : String(p.redactedText ?? p.text ?? '');
      const lines = Number(p.lines) || redactedText.split(/\r?\n/).length;
      const entry = {
        n: Number(p.n) || 1,
        lines,
        sentinel: `[paste #${Number(p.n) || 1}]`,
        label: `paste #${Number(p.n) || 1} (${lines} lines)`,
        redactedText,
        text: `[paste #${Number(p.n) || 1}]\n${redactedText}`,
      };
      this.emit('paste', entry);
      return entry;
    });
    if (normPastes.length > 0 || queuedMedia.length > 0) void this.#persistKeymap();
    this.steers.push({ text: scrubbed, pastes: normPastes, media: queuedMedia });
    const preempted = Boolean(interrupt && this.busy && this._activeTurnAbort);
    this.emit('steer-queued', { text: scrubbed, pastes: normPastes, mediaCount: queuedMedia.length, interrupt: preempted });
    if (preempted) {
      this._preemptReason = 'steer';
      this._activeTurnAbort.abort();
    }
    return { queued: true, preempted, text: scrubbed, pastes: normPastes, mediaCount: queuedMedia.length };
  }

  /**
   * Cut an active `<think>` stream and transition directly into visible output / `bf_ops`!
   * Uses KV-cached Modal E2EE mid-stream cut when connected to a Modal worker, or aborts
   * and immediately retries with `enable_thinking: false` on standard cloud streams.
   */
  actNow(steerNote = '') {
    const cleanNote = String(steerNote || '').trim();
    if (cleanNote) {
      const scrubbed = this.sanitizer.scrub(cleanNote);
      this.steers.push(scrubbed);
    }
    const modalMgr = this.router?.modalManager;
    if (modalMgr && typeof modalMgr.control === 'function' && modalMgr.activeStreamCtrl?.inThink?.()) {
      const res = modalMgr.control({ action: 'act_now', steerNote: cleanNote });
      if (res?.handledInStream) {
        this.emit('act-now', { handledInStream: true, note: Boolean(cleanNote) });
        return { ok: true, handledInStream: true };
      }
    }
    if (this.busy && this._inThinkingPhase && this._activeTurnAbort) {
      this._preemptReason = 'act-now';
      this._skipThinkingOnce = true;
      this._activeTurnAbort.abort();
      this.emit('act-now', { handledInStream: false, preempted: true, note: Boolean(cleanNote) });
      return { ok: true, handledInStream: false, preempted: true };
    }
    return { ok: false, reason: this.busy ? 'already emitting visible output' : 'idle' };
  }

  /**
   * Nudge the model to take the next concrete step or emit a `bf_ops` batch (works mid-turn
   * by cutting `<think>` / queueing a step-boundary steer, or returns an idle continuation prompt).
   */
  nudge(note = '', opts = {}) {
    const clean = String(note || '').trim();
    const fallbackPrompt =
      'Continue from where you left off: emit the next bf_ops batch to make progress, or state plainly that the work is complete.';
    const effective = clean || fallbackPrompt;
    if (!this.busy) {
      return { ok: false, mode: 'idle', prompt: effective };
    }
    if (opts?.preempt || this.inThinkingPhase) {
      const res = this.actNow(
        clean ||
          'Stop deliberating and take the next concrete step now: emit your bf_ops batch or concise answer.',
      );
      if (res.ok) {
        return {
          ...res,
          mode: res.handledInStream ? 'kv-cut' : 'preempt-think',
          nudged: true,
        };
      }
    }
    const st = this.steer(effective, { interrupt: Boolean(opts?.preempt) });
    return {
      ok: true,
      mode: st.preempted ? 'preempt-stream' : 'queued-step',
      nudged: true,
    };
  }

  /**
   * Execute an operator shell command (`$ <cmd>` / `sh <cmd>`) inside `sandbox.writeRoot`,
   * enforcing anti-`xorl` staged secret checks, hydrating `@vault:*`/`@sym:*` in RAM for execution,
   * and appending sentinel-scrubbed output to the agent conversation context & audit chain!
   */
  async runOperatorShell(rawCmd, { cwd = null, signal = null } = {}) {
    const trimmed = String(rawCmd || '').trim();
    if (!trimmed) throw new Error('empty shell command');
    const targetCwd = cwd ? this.sandbox.resolveForWrite(cwd) : this.sandbox.writeRoot;
    // Hydrate `@sym:*` in RAM, but bind `@vault:*` secrets through ephemeral child env vars
    // (`__BF_V0`, ...) rather than splicing raw credentials into OS process argv!
    const symHydratedCmd = this.sanitizer
      ? this.sanitizer.hydrate(trimmed, { includeVault: false })
      : trimmed;
    const { boundCmd, vaultEnv } = bindVaultSecretsToShellEnv(symHydratedCmd, this.vault);

    if (!this.cfg?.allowSecretWrite && isRepoPublishCommand(symHydratedCmd)) {
      const diffRes = await execShellCommand('git diff --cached', targetCwd, 10_000, signal);
      if (diffRes.exitCode === 0 && diffRes.stdout) {
        const leak = scanForRawSecrets(diffRes.stdout);
        if (!leak.clean) {
          throw new Error(
            `Blocked "${trimmed}": staged git diff contains exposed credential (${leak.findings[0].label}: ${leak.findings[0].preview}). Move it to @vault:<slug> first!`,
          );
        }
      }
    }

    const res = await execShellCommand(boundCmd, targetCwd, this.cfg?.shellTimeout || 120_000, signal, {
      env: vaultEnv,
      displayCmd: symHydratedCmd,
    });
    const safeCmd = this.sanitizer ? this.sanitizer.scrub(trimmed) : trimmed;
    const safeOut = this.sanitizer ? this.sanitizer.scrub(res.stdout || '') : res.stdout || '';
    const safeErr = this.sanitizer ? this.sanitizer.scrub(res.stderr || '') : res.stderr || '';
    const combined = collapseCarriageReturns([safeOut.trimEnd(), safeErr.trimEnd()].filter(Boolean).join('\n'));
    const clipped = truncateMiddle(combined, 16_000).text;

    const ledgerMsg = [
      `The operator ran a shell command in ${this.sandbox.rel(targetCwd) || '.'}:`,
      `\`\`\`sh\n$ ${safeCmd}\n\`\`\``,
      `Exit code: ${res.exitCode} (${res.durationMs}ms)`,
      clipped ? `Output:\n\`\`\`\n${clipped}\n\`\`\`` : '(no output)',
    ].join('\n');

    this.#appendUserMessage(ledgerMsg);
    this.audit?.append('op.operator-shell', { cmd: safeCmd, exitCode: res.exitCode, durationMs: res.durationMs });
    this.scenarioRecorder?.recordShell?.({
      cmd: safeCmd,
      cwd: this.sandbox.rel(targetCwd) || '.',
      exitCode: res.exitCode,
      durationMs: res.durationMs,
      origin: 'operator',
    });
    this.logEvent?.('operator-shell', {
      cmd: safeCmd,
      exitCode: res.exitCode,
      durationMs: res.durationMs,
      output: clipped,
    });
    void this.#persistKeymap();
    return {
      ok: res.exitCode === 0,
      cmd: safeCmd,
      exitCode: res.exitCode,
      durationMs: res.durationMs,
      stdout: res.stdout || '',
      stderr: res.stderr || '',
      safeOutput: clipped,
    };
  }

  cancel() {
    this._preemptReason = null;
    this.controller?.abort();
  }

  /**
   * Toggle LLM Code Mode (`cfg.codeMode`) cleanly: rebuilds `this.systemPrompt` immediately
   * when idle, or stages the rebuild for the next turn boundary when `this.busy` is true so
   * an in-flight turn's cached prefix is never mutated mid-stream.
   */
  #rebuildSystemPrompt() {
    const basePrompt = this.pendingSystemPrompt ?? this.systemPrompt ?? '';
    const groundIdx = basePrompt.indexOf('# Project Grounding');
    const grounding = groundIdx >= 0 ? basePrompt.slice(groundIdx) : '';
    return buildBaffleSystemPrompt({
      grounding,
      codeMode: Boolean(this.cfg?.codeMode),
      agenticMode: this.cfg?.agenticMode || 'solo',
      overwhelm: Boolean(this.cfg?.overwhelm),
    });
  }

  setCodeMode(enabled) {
    const next = Boolean(enabled);
    if (this.cfg) this.cfg.codeMode = next;
    const rebuilt = this.#rebuildSystemPrompt();
    if (this.busy) {
      this.pendingSystemPrompt = rebuilt;
      return { codeMode: next, staged: true, applied: false };
    }
    this.pendingSystemPrompt = null;
    this.systemPrompt = rebuilt;
    return { codeMode: next, staged: false, applied: true, chars: rebuilt.length };
  }

  setOverwhelmMode(enabled) {
    const next = Boolean(enabled);
    if (this.cfg) this.cfg.overwhelm = next;
    const rebuilt = this.#rebuildSystemPrompt();
    if (this.busy) {
      this.pendingSystemPrompt = rebuilt;
      return { overwhelm: next, staged: true, applied: false };
    }
    this.pendingSystemPrompt = null;
    this.systemPrompt = rebuilt;
    return { overwhelm: next, staged: false, applied: true, chars: rebuilt.length };
  }

  setAgenticMode(mode, opts = {}) {
    const norm = ['solo', 'boost', 'shard'].includes(String(mode || '').toLowerCase())
      ? String(mode).toLowerCase()
      : 'solo';
    if (this.cfg) {
      this.cfg.agenticMode = norm;
      if (opts.boostTrunks) this.cfg.boostTrunks = Math.max(1, Math.min(8, Math.trunc(Number(opts.boostTrunks))));
      if (opts.boostLeaves) this.cfg.boostLeaves = Math.max(1, Math.min(32, Math.trunc(Number(opts.boostLeaves))));
      if (opts.boostSynth !== undefined) this.cfg.boostSynth = Boolean(opts.boostSynth);
    }
    if (norm !== 'boost') this.cowBeams = [];
    const rebuilt = this.#rebuildSystemPrompt();
    if (this.busy) {
      this.pendingSystemPrompt = rebuilt;
      return { agenticMode: norm, staged: true, applied: false };
    }
    this.pendingSystemPrompt = null;
    this.systemPrompt = rebuilt;
    return { agenticMode: norm, staged: false, applied: true, chars: rebuilt.length };
  }

  /**
   * Run an operator `tx` REPL snippet immediately when idle, or queue it for atomic
   * application at the next turn/step boundary when a model turn is in flight.
   */
  runOperatorTx(code, opts = {}) {
    const src = String(code || '').trim();
    if (!src) throw new Error('empty tx snippet');
    if (this.busy) {
      this.pendingTx.push({ code: src, description: opts.description, ts: Date.now() });
      const safePreview = this.sanitizer ? this.sanitizer.scrub(src) : src;
      this.emit('tx-queued', { code: safePreview, queued: this.pendingTx.length });
      return { queued: true, position: this.pendingTx.length };
    }
    const entry = this.#execSingleOperatorTx({ code: src, description: opts.description });
    void this.#persistKeymap();
    this.emit('tx-applied', { applied: 1, entries: [entry], immediate: true });
    return { queued: false, entry };
  }

  /**
   * Sentinel-scrubbed snapshot of the shared `tx` REPL transcript and live `state` keys/values.
   */
  txSnapshot() {
    const statePreview = {};
    for (const [k, v] of Object.entries(this.txState || {})) {
      let s;
      try {
        s = typeof v === 'string' ? v : JSON.stringify(v);
      } catch {
        s = String(v);
      }
      if (s === undefined) s = String(v);
      if (this.sanitizer) s = this.sanitizer.scrub(s);
      statePreview[k] = s.length > 400 ? `${s.slice(0, 400)}… (${s.length} chars)` : s;
    }
    return {
      codeMode: Boolean(this.cfg?.codeMode),
      queued: this.pendingTx.map((p, i) => ({
        position: i + 1,
        code: this.sanitizer ? this.sanitizer.scrub(p.code) : p.code,
        description: p.description ? (this.sanitizer ? this.sanitizer.scrub(p.description) : p.description) : null,
        ts: p.ts,
      })),
      stateKeys: Object.keys(this.txState || {}),
      statePreview,
      entries: this.txHistory.slice(-200),
    };
  }

  #recordTxEntry(spec) {
    const entry = {
      seq: this.nextTxSeq++,
      ts: Date.now(),
      ...spec,
    };
    this.txHistory.push(entry);
    if (this.txHistory.length > 500) this.txHistory.shift();
    return entry;
  }

  #appendUserMessage(text) {
    if (!text) return;
    const prev = this.messages[this.messages.length - 1];
    if (
      prev &&
      prev.role === 'user' &&
      prev._kind !== 'paste' &&
      prev._kind !== 'media' &&
      prev.content?.[0]?.type === 'text'
    ) {
      prev.content[0].text = `${prev.content[0].text}\n\n${text}`;
    } else {
      this.messages.push({ role: 'user', content: [{ type: 'text', text }] });
    }
  }

  #execSingleOperatorTx({ code, description }) {
    const started = Date.now();
    const safeCode = this.sanitizer ? this.sanitizer.scrub(code) : code;
    const safeDesc = description
      ? this.sanitizer
        ? this.sanitizer.scrub(description)
        : description
      : null;

    try {
      const { result } = opBfTx(
        { op: 'tx', code: safeCode, description: safeDesc, allowImplicitReturn: true },
        {
          sandbox: this.sandbox,
          journal: this.journal,
          sanitizer: this.sanitizer,
          vault: this.vault,
          cfg: this.cfg,
          txState: this.txState,
          txTimeoutMs: this.cfg?.txTimeoutMs,
          scenarioRecorder: this.scenarioRecorder || null,
        },
      );
      const durationMs = Date.now() - started;
      const safeResult = this.sanitizer ? this.sanitizer.scrubValue(result) : result;
      const entry = this.#recordTxEntry({
        origin: 'operator',
        code: safeCode,
        description: safeDesc,
        ok: true,
        durationMs,
        opsCount: safeResult.opsCount,
        changes: safeResult.changes || [],
        logs: safeResult.logs || [],
        output: safeResult.output,
        note: safeResult.note || null,
      });

      const summaryLines = [
        `The operator ran a \`tx\` script in the shared Code Mode REPL:`,
        '```js',
        safeCode,
        '```',
        `Result: ${(safeResult.changes || []).length} file(s) changed (${safeResult.opsCount} fs ops, ${durationMs}ms)` +
          (safeResult.note ? ` [${safeResult.note}]` : ''),
      ];
      for (const c of safeResult.changes || []) {
        summaryLines.push(`  ${c.path} ${c.action} (${c.delta >= 0 ? '+' : ''}${c.delta} lines)`);
      }
      if (safeResult.logs?.length) summaryLines.push(`logs:\n${safeResult.logs.join('\n')}`);
      if (safeResult.output !== undefined) summaryLines.push(`return:\n${safeResult.output}`);

      const ledgerText = summaryLines.join('\n');
      this.#appendUserMessage(ledgerText);
      this.audit?.append('op.operator-tx', {
        ok: true,
        opsCount: safeResult.opsCount,
        changes: (safeResult.changes || []).length,
      });
      this.logEvent?.('operator-tx', {
        code: safeCode,
        ...(safeDesc ? { description: safeDesc } : {}),
        ok: true,
        durationMs,
        opsCount: safeResult.opsCount,
        changes: safeResult.changes,
        logs: safeResult.logs,
        output: safeResult.output,
        ...(safeResult.note ? { note: safeResult.note } : {}),
        text: ledgerText,
      });
      saveBaffleTxState(this.sessionDir, this.txState, this.sanitizer);
      this.stats.ops += 1;
      return entry;
    } catch (err) {
      const durationMs = Date.now() - started;
      const rawMsg = err?.message || String(err);
      const safeMsg = this.sanitizer ? this.sanitizer.scrub(rawMsg) : rawMsg;
      const entry = this.#recordTxEntry({
        origin: 'operator',
        code: safeCode,
        description: safeDesc,
        ok: false,
        durationMs,
        error: safeMsg,
      });
      const ledgerText = [
        `The operator ran a \`tx\` script in the shared Code Mode REPL, and it threw (no changes written):`,
        '```js',
        safeCode,
        '```',
        `Error: ${safeMsg}`,
      ].join('\n');
      this.#appendUserMessage(ledgerText);
      this.audit?.append('op.operator-tx.error', { error: safeMsg });
      this.logEvent?.('operator-tx', {
        code: safeCode,
        ...(safeDesc ? { description: safeDesc } : {}),
        ok: false,
        error: safeMsg,
        text: ledgerText,
      });
      return entry;
    }
  }

  #applyPendingTx() {
    if (!this.pendingTx.length) return 0;
    const batch = this.pendingTx.splice(0, this.pendingTx.length);
    const entries = [];
    for (const item of batch) {
      entries.push(this.#execSingleOperatorTx(item));
    }
    void this.#persistKeymap();
    this.emit('tx-applied', { applied: entries.length, entries, immediate: false });
    return entries.length;
  }

  #applyPendingSystemPrompt() {
    if (this.pendingSystemPrompt == null) return false;
    this.systemPrompt = this.pendingSystemPrompt;
    this.pendingSystemPrompt = null;
    const result = { applied: true, codeMode: Boolean(this.cfg?.codeMode) };
    this.logEvent?.('prompts-applied', result);
    this.emit('prompts-applied', result);
    return true;
  }

  async #persistKeymap() {
    if (this.keymap && this.vault?.unlocked) {
      await this.keymap.save(this.sanitizer.exportMap()).catch(() => {});
    }
  }

  /**
   * Run an interactive or headless user prompt to completion.
   */
  async run(rawUserInput, opts = {}) {
    if (this.busy) throw new Error('Agent is already busy');
    this.busy = true;
    this.controller = new AbortController();
    const { signal } = this.controller;

    try {
      // Starting a new human episode: prune any intra-episode `reasoning_content` kept during the
      // previous episode so completed tasks' CoT never bloats long-horizon context (matching DeepSeek
      // 1214's `idx < state.last_user` CoT drop while keeping intra-episode CoT alive across `bf_results`!).
      for (const m of this.messages) {
        if (m.role === 'assistant' && m.reasoning_content) {
          delete m.reasoning_content;
        }
      }

      // 1. Consume any numbered multi-line pastes into dedicated redacted `paste` segments while
      //    keeping `[paste #N]` sentinels in the prompt text, then scrub into `@vault:*` & `@sym:*`!
      const consumed = Array.isArray(opts.pastes)
        ? { text: rawUserInput, pastes: opts.pastes }
        : this.pastes && typeof this.pastes.consume === 'function'
          ? this.pastes.consume(rawUserInput, { sanitizer: this.sanitizer })
          : { text: rawUserInput, pastes: [] };
      if (consumed.pastes.length > 0) {
        this.commitPastes(consumed.pastes, { emitEvent: !opts.suppressPasteEmit });
      }
      // Extract inline `@image`, `@video`, and `@<youtube-url>` refs BEFORE `sanitizer.scrub()`
      // tokenizes external URLs into `@sym:URL_*`, and drain any `/image` `/video` `/youtube` attachments!
      const inlineMedia = this.#extractInlineMedia(consumed.text);
      const turnMedia = [
        ...this.pendingAttachments.splice(0),
        ...(Array.isArray(opts.media) ? opts.media : []),
        ...inlineMedia.media,
      ];
      if (turnMedia.length > 0) {
        this.commitMediaAttachments(turnMedia, { emitEvent: !opts.suppressMediaEmit });
      }
      const safeInput = this.sanitizer.scrub(inlineMedia.text);
      await this.#persistKeymap();

      this.#appendUserMessage(safeInput);
      this.logEvent?.('user', { text: safeInput });
      this.scenarioRecorder?.beginEpisode?.({
        prompt: safeInput,
        pastes: consumed.pastes || [],
        provider: this.router?.name || this.cfg?.provider || '',
        model: this.router?.model || this.cfg?.model || '',
        codeMode: Boolean(this.cfg?.codeMode),
        agenticMode: this.cfg?.agenticMode || 'solo',
        reasoningEffort: this.cfg?.reasoningEffort || '',
      });

      let repairs = 0;
      let nudges = 0;
      let episodeAutoContinues = 0;
      let emptyThinkingRetries = 0;
      let forceDisableThinkingNext = false;
      let consecutiveReadOnlySteps = 0;
      let episodeStepTurns = 0;
      let episodeShellRuns = 0;
      let dirtySinceVerify = false;
      let verifiedByShell = false;
      let unresolvedOpError = false;
      let lastShellFailed = false;
      const dirtyFilesSet = new Set();
      let lastFailedOpsSignature = '';
      let duplicateBatchBreaks = 0;
      let forcedSynthesisSent = false;
      const seenReadRanges = new Set();

      for (let step = 0; step < MAX_STEPS; step++) {
        if (signal.aborted) {
          this.emit('cancelled');
          return;
        }

        // Drain mid-run operator `tx` REPL interactions, queued media attachments, steers (with any attached
        // pastes or `@media` refs!), and staged Code-Mode prompt toggles atomically at the turn boundary!
        this.#applyPendingTx();
        if (this.pendingAttachments.length > 0) {
          this.commitMediaAttachments(this.pendingAttachments.splice(0), { emitEvent: true });
        }
        if (this.steers.length > 0) {
          const steerBatch = this.steers.splice(0);
          const steerLines = [];
          for (const item of steerBatch) {
            if (typeof item === 'string') {
              steerLines.push(item);
            } else if (item) {
              if (item.pastes?.length) {
                this.commitPastes(item.pastes, { emitEvent: false });
              }
              if (item.media?.length) {
                this.commitMediaAttachments(item.media, { emitEvent: true });
              }
              if (item.text) steerLines.push(item.text);
            }
          }
          const combined = steerLines.join('\n');
          if (combined) {
            this.#appendUserMessage(`Operator steer (supersedes prior instruction):\n${combined}`);
            this.logEvent?.('steered', { text: combined });
          }
        }
        this.#applyPendingSystemPrompt();

        // Auto-compact older multi-file `bf_results` payloads when approaching ~80% of the active context
        // window, calibrated by the provider's actual `promptTokenCount` (`charsPerToken`, ~2.8 on dense code/JSON!).
        const maxCtxChars = resolveMaxContextChars({
          cfg: this.cfg,
          router: this.router,
          modalManager: this.router?.modalManager,
          charsPerToken: this.tokenCalibration.charsPerToken,
        });
        const comp = compactMessagesInPlace(this.messages, maxCtxChars, {
          systemChars: (this.systemPrompt || '').length,
        });
        if (comp.compacted) {
          this.flight?.note('context:auto-compact', {
            evictedCount: comp.evictedCount,
            freedChars: comp.freedChars,
            maxCtxChars,
          });
          this.logEvent?.('compact', comp);
          this.emit('compact', comp);
        }

        this.stats.turns++;
        const turnNumber = this.stats.turns;
        const turnT0 = performance.now();
        let turnFirstByteAt = 0;
        this.flight?.mark('llm:await-first-byte', {
          turn: turnNumber,
          step,
          route: this.router.name,
          model: this.router.model,
          messages: this.messages.length,
          promptChars: this.totalPromptChars(),
          lastContextTokens: this.tokenCalibration.lastContextTokens,
        });
        this.emit('turn-start', { turn: turnNumber, route: this.router.name, model: this.router.model });

        let fullText = '';
        let fullThinking = '';
        let turnUsage = null;
        let turnStopReason = 'end_turn';
        let degenerateHit = null;
        let checkedTextLen = 0;
        let checkedThinkLen = 0;
        const turnAbort = new AbortController();
        this._activeTurnAbort = turnAbort;
        this._inThinkingPhase = false;
        this._preemptReason = null;
        const onOuterAbort = () => turnAbort.abort();
        signal.addEventListener('abort', onOuterAbort, { once: true });
        const disableThinkingThisTurn =
          forceDisableThinkingNext || this._skipThinkingOnce || this.cfg?.thinkBudget === 0;
        forceDisableThinkingNext = false;
        this._skipThinkingOnce = false;

        const effAgentic = String(this.cfg?.agenticMode || 'solo').toLowerCase();
        const baseTurnTplKw = {
          enable_ops: !forcedSynthesisSent,
          enable_tx: Boolean(this.cfg?.codeMode) && !forcedSynthesisSent,
          enable_engineer: true,
          ...(effAgentic !== 'solo' ? { agentic_mode: effAgentic } : {}),
          ...(this.cfg?.keepEpisodeCot ? { drop_thinking: false } : {}),
          ...(disableThinkingThisTurn ? { enable_thinking: false } : {}),
        };

        let preemptedThisTurn = null;
        try {
          if (effAgentic === 'boost' && !disableThinkingThisTurn && !forcedSynthesisSent) {
            const activeAdapter = this.router.pickAdapter({ isFollowUpStep: step > 0 });
            const boostRes = await runBoostedTurn({
              adapter: activeAdapter,
              model: activeAdapter?.model || this.cfg?.model || '',
              system: this.systemPrompt,
              messages: this.messages,
              cowBeams: this.cowBeams,
              maxTokens: this.cfg?.maxTokens || 0,
              baseTemperature:
                typeof this.cfg?.temperature === 'number' && Number.isFinite(this.cfg.temperature)
                  ? this.cfg.temperature
                  : null,
              baseReasoningEffort: this.cfg?.reasoningEffort || null,
              verifyCtx: {
                sandbox: this.sandbox,
                sanitizer: this.sanitizer,
                vault: this.vault,
                cfg: this.cfg,
                txState: this.txState,
                txTimeoutMs: this.cfg?.txTimeoutMs,
                codeMode: Boolean(this.cfg?.codeMode),
                priorMessages: this.messages,
                platform: process.platform,
                strictPayloads: true,
              },
              maxTrunks: this.cfg?.boostTrunks || 4,
              leavesPerTrunk: this.cfg?.boostLeaves || 4,
              baseChatTemplateKwargs: baseTurnTplKw,
              enableSynthArbiter: Boolean(this.cfg?.boostSynth),
              earlyConsensusCancel: Boolean(this.cfg?.boostEarlyCancel),
              selectCluster:
                this.cfg?.boostSelect === 'tui' && this.listenerCount('boost-select-request') > 0
                  ? (req) =>
                      new Promise((resolve) => {
                        this.emit('boost-select-request', { ...req, respond: resolve });
                      })
                  : null,
              hwTelemetry: this.router?.modalManager?.lastHw || null,
              signal: turnAbort.signal,
              onProgress: (bev) => this.emit('boost-progress', bev),
            });
            turnFirstByteAt = turnT0 + (boostRes.ttftMs || 1);
            this.cowBeams = boostRes.clusterReport?.cowBeams || [];
            if (boostRes.thinking) {
              fullThinking = boostRes.thinking;
              this.emit('thinking', boostRes.thinking);
            }
            if (boostRes.text) {
              fullText = boostRes.text;
              this.emit('text', boostRes.text);
            }
            turnUsage = {
              t: 'usage',
              in: 0,
              out: boostRes.totalOutTokens || 0,
              contextIn: 0,
            };
            this.stats.outTokens += boostRes.totalOutTokens || 0;
            this.emit('usage', turnUsage);
            this.emit('boost-complete', {
              trunks: boostRes.trunkCount,
              leaves: boostRes.leafCount,
              validCount: boostRes.clusterReport?.validCount || 0,
              clusters: boostRes.clusterReport?.clusters?.length || 0,
              consensusRatio: boostRes.clusterReport?.consensusRatio || 0,
              ranSynthArbiter: boostRes.ranSynthArbiter,
              aggregateTokPerSec: boostRes.aggregateTokPerSec,
            });
          } else {
            let streamAttempts = 0;
            let lastLiveStreamFlushAt = 0;
            const flushLiveStreamSnapshot = () => {
              if (!fullThinking || !this.sessionDir) return;
              const nowMs = Date.now();
              if (nowMs - lastLiveStreamFlushAt < 2000) return;
              lastLiveStreamFlushAt = nowMs;
              try {
                const streamsDir = path.join(this.sessionDir, 'streams');
                fs.mkdirSync(streamsDir, { recursive: true });
                fs.writeFileSync(
                  path.join(streamsDir, `turn-${turnNumber}.txt`),
                  this.sanitizer.scrub(fullThinking) + '\n',
                );
              } catch {
                /* non-fatal */
              }
            };
            for (;;) {
              try {
                for await (const ev of this.router.send({
                  system: this.systemPrompt,
                  messages: this.messages,
                  signal: turnAbort.signal,
                  maxTokens: this.cfg?.maxTokens || undefined,
                  isFollowUpStep: step > 0,
                  chatTemplateKwargs: baseTurnTplKw,
                })) {
                  if (ev.t === 'thinking') {
                    if (!turnFirstByteAt) {
                      turnFirstByteAt = performance.now();
                      this.flight?.mark('llm:streaming', {
                        turn: turnNumber,
                        ttftMs: Math.round(turnFirstByteAt - turnT0),
                        channel: 'thinking',
                      });
                    } else {
                      this.flight?.touch();
                    }
                    if (!fullText) this._inThinkingPhase = true;
                    fullThinking += ev.delta;
                    this.emit('thinking', ev.delta);
                    flushLiveStreamSnapshot();
                    if (!degenerateHit && fullThinking.length - checkedThinkLen >= REPEAT_CHECK_EVERY) {
                      checkedThinkLen = fullThinking.length;
                      const rep = detectStreamRepetition(fullThinking);
                      if (rep) {
                        degenerateHit = { channel: 'thinking', ...rep };
                        turnAbort.abort();
                        break;
                      }
                    }
                  } else if (ev.t === 'text') {
                    if (!turnFirstByteAt) {
                      turnFirstByteAt = performance.now();
                      this.flight?.mark('llm:streaming', {
                        turn: turnNumber,
                        ttftMs: Math.round(turnFirstByteAt - turnT0),
                        channel: 'text',
                      });
                    } else {
                      this.flight?.touch();
                    }
                    this._inThinkingPhase = false;
                    fullText += ev.delta;
                    this.emit('text', ev.delta);
                    if (!degenerateHit && fullText.length - checkedTextLen >= REPEAT_CHECK_EVERY) {
                      checkedTextLen = fullText.length;
                      const rep = detectStreamRepetition(fullText);
                      if (rep) {
                        degenerateHit = { channel: 'text', ...rep };
                        turnAbort.abort();
                        break;
                      }
                    }
                  } else if (ev.t === 'usage') {
                    turnUsage = ev;
                    this.stats.inTokens += ev.contextIn || ev.in || 0;
                    this.stats.outTokens += ev.out || 0;
                    this.notePromptTokenUsage(ev.contextIn || ev.in || 0);
                    this.emit('usage', ev);
                  } else if (ev.t === 'stop' && ev.reason) {
                    turnStopReason = ev.reason;
                  }
                }
                break;
              } catch (streamErr) {
                this.flight?.note('llm:stream-error', {
                  turn: turnNumber,
                  attempt: streamAttempts,
                  status: streamErr?.status ?? null,
                  message: streamErr?.message || String(streamErr),
                });
                // Emergency context-overflow recovery: if the provider rejected the prompt for exceeding
                // the model's context window, compact aggressively in-place and retry once immediately!
                if (
                  !signal.aborted &&
                  !this._preemptReason &&
                  !degenerateHit &&
                  !fullText &&
                  !fullThinking &&
                  streamAttempts < 1 &&
                  isContextOverflowError(streamErr)
                ) {
                  const emergencyBudget = Math.max(32_000, Math.floor(this.totalPromptChars() * 0.62));
                  const emComp = compactMessagesInPlace(this.messages, emergencyBudget, {
                    systemChars: (this.systemPrompt || '').length,
                  });
                  if (emComp.compacted) {
                    streamAttempts++;
                    this.logEvent?.('compact', { ...emComp, emergency: true });
                    this.emit('compact', emComp);
                    this.emit('nudge', {
                      attempt: streamAttempts,
                      reason: 'context limit hit — emergency auto-compact applied',
                    });
                    continue;
                  }
                }
                const canRetryClean =
                  !signal.aborted &&
                  !this._preemptReason &&
                  !degenerateHit &&
                  !fullText &&
                  !fullThinking &&
                  streamAttempts < 1 &&
                  isTransientStreamError(streamErr);
                if (!canRetryClean) throw streamErr;
                streamAttempts++;
                const safeReason = this.sanitizer.scrub(streamErr.message || String(streamErr));
                this.flight?.mark('llm:await-first-byte', {
                  turn: turnNumber,
                  step,
                  retry: streamAttempts,
                  route: this.router.name,
                  model: this.router.model,
                });
                this.emit('nudge', { attempt: streamAttempts, reason: `transient stream stall (${safeReason})` });
                await new Promise((r) => setTimeout(r, 750));
              }
            }
          }
        } catch (err) {
          if (fullThinking && this.sessionDir) {
            try {
              const streamsDir = path.join(this.sessionDir, 'streams');
              fs.mkdirSync(streamsDir, { recursive: true });
              fs.writeFileSync(
                path.join(streamsDir, `turn-${turnNumber}.txt`),
                this.sanitizer.scrub(fullThinking) + '\n',
              );
            } catch {
              /* non-fatal */
            }
          }
          if (!signal.aborted && this._preemptReason) {
            preemptedThisTurn = this._preemptReason;
            this._preemptReason = null;
          } else if (!degenerateHit && (signal.aborted || err?.cancelled || err?.name === 'AbortError')) {
            this.logEvent?.('cancelled', {
              step,
              thinkingChars: fullThinking.length,
              partialTextChars: fullText.length,
            });
            this.scenarioRecorder?.finalizeEpisode?.({ endedReason: 'cancelled' });
            this.emit('cancelled');
            return;
          } else if (!degenerateHit) {
            const safeErr = this.sanitizer.scrub(err.message || String(err));
            this.logEvent?.('error', { message: safeErr });
            this.scenarioRecorder?.finalizeEpisode?.({ endedReason: `error:${safeErr.slice(0, 80)}` });
            this.emit('error', { message: safeErr });
            return;
          }
        } finally {
          signal.removeEventListener('abort', onOuterAbort);
          this._activeTurnAbort = null;
          this._inThinkingPhase = false;
        }

        if (!signal.aborted && (preemptedThisTurn || this._preemptReason)) {
          const why = preemptedThisTurn || this._preemptReason;
          this._preemptReason = null;
          this.emit('turn-preempted', { reason: why, thinkingChars: fullThinking.length });
          continue;
        }

        if (degenerateHit) {
          this.logEvent?.('repetition-stop', {
            step,
            channel: degenerateHit.channel,
            period: degenerateHit.period,
            repeats: degenerateHit.repeats,
          });
          if (degenerateHit.channel === 'thinking' && emptyThinkingRetries++ < MAX_NUDGES) {
            forceDisableThinkingNext = true;
            this.messages.push({ role: 'assistant', content: [{ type: 'text', text: '(no output)' }] });
            this.messages.push({
              role: 'user',
              content: [
                {
                  type: 'text',
                  text:
                    '[EMPTY_THINKING_TURN] Your previous reasoning collapsed into a repeating cycle and produced no visible reply. ' +
                    'Skip internal reasoning and emit your visible response or `bf_ops` block directly now.',
                },
              ],
            });
            this.emit('nudge', { attempt: emptyThinkingRetries, reason: 'degenerate thinking cycle' });
            continue;
          }
          const cycMsg =
            `Halted runaway ${degenerateHit.period}-char repetition cycle in ${degenerateHit.channel} ` +
            `(~${degenerateHit.repeats} repeats).`;
          this.logEvent?.('error', { message: cycMsg });
          this.emit('error', { message: cycMsg });
          return;
        }

        const stripped = stripResidualThinkTags(fullText);
        if (stripped.extractedThink) {
          fullThinking = fullThinking ? `${fullThinking}\n${stripped.extractedThink}` : stripped.extractedThink;
        }
        const cleanedText = stripped.cleanText.includes('// [aborted: repeated op]')
          ? stripped.cleanText
              .replace(
                /(?:^|\n)[ \t]*(`{3,}|~{3,})[ \t]*(?:da_ops|bf_ops)[ \t]*\r?\n[\s\S]*?\/\/ \[aborted: repeated op\]\r?\n[ \t]*\1[ \t]*\r?\n(?:[^\n]*\r?\n)?/gi,
                '\n',
              )
              .replace(/^\n+/, '')
          : stripped.cleanText;
        const safeAssistantText = this.sanitizer.scrub(cleanedText);
        const safeThinking = fullThinking ? this.sanitizer.scrub(fullThinking) : '';
        const turnEndAt = performance.now();
        const durationMs = Math.max(1, Math.round(turnEndAt - turnT0));
        const ttftMs = turnFirstByteAt ? Math.max(0, Math.round(turnFirstByteAt - turnT0)) : durationMs;
        const streamSec = Math.max(0.02, (durationMs - ttftMs) / 1000);
        const estOutToks =
          typeof turnUsage?.out === 'number' && turnUsage.out > 0
            ? turnUsage.out
            : Math.ceil((safeAssistantText.length + safeThinking.length) / 3.8);
        const turnTps = +(estOutToks / streamSec).toFixed(1);

        this.perfTurns.push({
          turn: turnNumber,
          at: new Date().toISOString(),
          provider: this.router.name,
          model: this.router.model,
          inTokens: turnUsage?.contextIn || turnUsage?.in || null,
          outTokens: estOutToks,
          ttftMs,
          durationMs,
          tps: turnTps,
        });

        // Persist full sentinel-scrubbed `<think>` stream to `streams/turn-<N>.txt` for `/stream [n]`
        if (safeThinking && this.sessionDir) {
          try {
            const streamsDir = path.join(this.sessionDir, 'streams');
            fs.mkdirSync(streamsDir, { recursive: true });
            fs.writeFileSync(path.join(streamsDir, `turn-${turnNumber}.txt`), safeThinking + '\n');
          } catch {
            /* non-fatal */
          }
        }

        this.messages.push({
          role: 'assistant',
          content: [{ type: 'text', text: safeAssistantText.trim() ? safeAssistantText : '(no output)' }],
          ...(safeThinking ? { _thinking: safeThinking } : {}),
          ...(this.cfg?.keepEpisodeCot && safeThinking ? { reasoning_content: safeThinking } : {}),
        });
        this.logEvent?.('assistant', {
          turn: turnNumber,
          text: safeAssistantText,
          stop: turnStopReason,
          provider: this.router.name,
          model: this.router.model,
          ttftMs,
          durationMs,
          tps: turnTps,
          ...(safeThinking
            ? {
                thinking: safeThinking,
                thinkingChars: safeThinking.length,
                thinkingTail: safeThinking.slice(-400),
              }
            : {}),
          ...(turnUsage ? { usage: turnUsage } : {}),
        });
        this.flight?.mark('llm:stream-done', {
          turn: turnNumber,
          stop: turnStopReason,
          ttftMs,
          durationMs,
          tps: turnTps,
          textChars: safeAssistantText.length,
          thinkingChars: safeThinking.length,
        });
        this.emit('turn-end', {
          text: safeAssistantText,
          thinking: safeThinking,
          stop: turnStopReason,
          ttftMs,
          durationMs,
          tps: turnTps,
        });

        // Dedicated empty-thinking recovery: if the turn streamed internal `<think>` only (0 visible text),
        // retry immediately with `enable_thinking: false` (`<think>\n\n</think>\n` prefill) so the model
        // emits its visible `bf_ops` or prose answer on Token #1 instead of re-entering a `<think>` spiral!
        if (!safeAssistantText.trim() && safeThinking.length > 0) {
          if (emptyThinkingRetries++ < MAX_NUDGES) {
            forceDisableThinkingNext = true;
            const why =
              turnStopReason === 'max_tokens'
                ? 'spent its entire output token budget on internal reasoning'
                : `ended (${turnStopReason}) after streaming internal thinking only`;
            const recMsg =
              `[EMPTY_THINKING_TURN] Your previous turn ${why} (${safeThinking.length.toLocaleString()} chars) with zero visible text. ` +
              `Write your visible response or \`\`\`bf_ops block directly now.`;
            this.messages.push({ role: 'user', content: [{ type: 'text', text: recMsg }] });
            this.emit('nudge', { attempt: emptyThinkingRetries, reason: `empty thinking turn (${turnStopReason})` });
            continue;
          }
          const emptyMsg = `The model returned ${emptyThinkingRetries} thinking-only empty turns in a row (stop: ${turnStopReason}).`;
          this.logEvent?.('error', { message: emptyMsg });
          this.emit('error', { message: emptyMsg });
          return;
        }
        emptyThinkingRetries = 0;

        const extracted = extractBfOps(safeAssistantText);
        for (const art of extracted.artifacts) {
          this.emit('artifact', art);
        }

        if (extracted.parseError) {
          if (repairs++ < MAX_REPAIRS) {
            // Prune the malformed assistant turn once we append the compact `[PROTOCOL_ERROR]` prompt
            // so broken small-model syntax never pollutes subsequent in-context KV history (`baffle.md` §9.2)!
            this.messages.pop();
            this.logEvent?.('turn-dropped', {
              turn: turnNumber,
              reason: 'protocol-repair',
              error: extracted.parseError,
            });
            const msg =
              `[PROTOCOL_ERROR] Your previous bf_ops block failed to parse (${extracted.parseError}). ` +
              `Re-emit strictly ONE valid \`\`\`bf_ops block with \`{"ops":[...]}\` and closed \`--baffle:ID-- ... --baffle:end--\` payloads.`;
            this.messages.push({ role: 'user', content: [{ type: 'text', text: msg }] });
            this.emit('repair', { error: extracted.parseError });
            continue;
          }
          const parseMsg = `bf_ops parse failed: ${extracted.parseError}`;
          this.logEvent?.('error', { message: parseMsg });
          this.emit('error', { message: parseMsg });
          return;
        }

        // Remove any transient `[EMPTY_THINKING_TURN]`, `[PROTOCOL_ERROR]`, `[STALL_NUDGE]`, or `[AUTO_CONTINUE]` prompt once a clean turn succeeds
        const isTransientNudgeText = (t) =>
          typeof t === 'string' &&
          (t.startsWith('[EMPTY_THINKING_TURN]') ||
            t.startsWith('[PROTOCOL_ERROR]') ||
            t.startsWith('[STALL_NUDGE]') ||
            t.startsWith('[AUTO_CONTINUE]'));
        if (
          this.messages.length >= 3 &&
          this.messages[this.messages.length - 3]?.role === 'assistant' &&
          this.messages[this.messages.length - 3]?.content?.[0]?.text === '(no output)' &&
          this.messages[this.messages.length - 2]?.role === 'user' &&
          isTransientNudgeText(this.messages[this.messages.length - 2]?.content?.[0]?.text)
        ) {
          this.messages.splice(this.messages.length - 3, 2);
        } else if (
          this.messages.length >= 2 &&
          this.messages[this.messages.length - 2]?.role === 'user' &&
          isTransientNudgeText(this.messages[this.messages.length - 2]?.content?.[0]?.text)
        ) {
          this.messages.splice(this.messages.length - 2, 1);
        }

        // No ops emitted -> run Solution B (terminal signal contract: `bf_ops` / `"work is complete"` /
        // engineer artifacts) + Solution A (`CompletionSpeculator` 6-slot discrete-diffusion denoiser)!
        if (!extracted.ops) {
          if (this.pendingTx.length > 0 || this.steers.length > 0) {
            nudges = 0;
            continue;
          }
          const stallReason = detectPrematureStall(extracted.prose || safeAssistantText, {
            afterObservation: step > 0,
          });
          this.stats.speculatorChecks = (this.stats.speculatorChecks || 0) + 1;
          const gate = evaluateTurnCompletionGate({
            userGoal: safeInput,
            assistantText: extracted.prose || safeAssistantText,
            thinkingText: safeThinking,
            stallReason,
            stepTurns: episodeStepTurns,
            mutatedFileCount: dirtyFilesSet.size,
            dirtyFiles: [...dirtyFilesSet],
            dirtySinceVerify,
            verifiedByShell,
            unresolvedError: unresolvedOpError,
            lastShellFailed,
            readOnlyTurns: consecutiveReadOnlySteps,
            shellRunCount: episodeShellRuns,
            forcedSynthesisSent,
            autoContinuesUsed: Math.max(nudges, episodeAutoContinues),
            maxAutoContinues: this.cfg?.maxAutoContinues ?? MAX_NUDGES,
            baffleHome: this.cfg?.home,
            speculator: this.completionSpeculator || null,
          });

          if (gate.shouldContinue) {
            nudges++;
            episodeAutoContinues++;
            bumpCompletionGateStat(this.stats, gate.reason, { fromSpeculator: gate.fromSpeculator });
            const nudgePrefix = stallReason ? '[STALL_NUDGE]' : '[AUTO_CONTINUE]';
            const nudgeMsg = stallReason
              ? `[STALL_NUDGE] Your turn ended without a \`\`\`bf_ops block (${stallReason}). ` +
                `Emit ONE valid \`\`\`bf_ops block now to execute the step, or state your final conclusion plainly if all work is truly finished.`
              : gate.repromptText;
            this.scenarioRecorder?.recordAutoContinue?.({
              turn: turnNumber,
              reason: gate.reason,
              fromSpeculator: gate.fromSpeculator,
              speculation: gate.speculation,
              rejectedStopText: safeAssistantText,
              rejectedThinking: safeThinking,
              stepTurns: episodeStepTurns,
              mutatedFileCount: dirtyFilesSet.size,
              dirtyFiles: [...dirtyFilesSet],
              dirtySinceVerify,
              verifiedByShell,
              unresolvedError: unresolvedOpError || lastShellFailed,
              promptMessages: this.messages.slice(0, -1),
            });
            this.logEvent?.('auto-continue', {
              turn: turnNumber,
              attempt: episodeAutoContinues,
              kind: nudgePrefix,
              reason: gate.reason,
              fromSpeculator: gate.fromSpeculator,
              pContinue: gate.speculation?.pContinue ?? null,
              slots: gate.speculation?.slots || null,
            });
            this.messages.push({ role: 'user', content: [{ type: 'text', text: nudgeMsg }] });
            this.emit('nudge', {
              attempt: nudges,
              reason: gate.reason,
              fromSpeculator: gate.fromSpeculator,
              pContinue: gate.speculation?.pContinue ?? null,
            });
            continue;
          }
          this.scenarioRecorder?.finalizeEpisode?.({
            finalText: safeAssistantText,
            finalThinking: safeThinking,
            endedReason: 'done',
          });
          this.emit('done', { stats: this.stats });
          return;
        }
        repairs = 0;
        nudges = 0;

        const norm = normalizeBfBatch(extracted.ops);
        if (norm.errors.length > 0) {
          const errBlock = formatBfResults({ status: 'plan-failed', errors: norm.errors, results: [] });
          this.messages.push({ role: 'user', content: [{ type: 'text', text: errBlock }] });
          this.scenarioRecorder?.commitTurnStep?.({
            turn: turnNumber,
            assistantText: safeAssistantText,
            thinking: safeThinking,
            ops: extracted.ops,
            status: 'plan-failed',
            formattedResults: errBlock,
          });
          this.logEvent?.('ops-result', { status: 'plan-failed', errors: norm.errors, results: [] });
          this.emit('ops-result', { status: 'plan-failed', errors: norm.errors, results: [] });
          continue;
        }

        // Circuit breaker when a model ignores `[CONVERGENCE_REQUIRED]` or repeats an identical all-failing
        // `bf_ops` batch (prevents 40-step degenerated loops on nonexistent paths or OOD context collapse!).
        const curOpsSig = JSON.stringify(norm.ops);
        const batchAllReadOnly = norm.ops.length > 0 && norm.ops.every((o) => READ_ONLY_OPS.has(o.op));
        if ((curOpsSig === lastFailedOpsSignature && lastFailedOpsSignature !== '') || (forcedSynthesisSent && batchAllReadOnly)) {
          duplicateBatchBreaks++;
          if (duplicateBatchBreaks >= 2) {
            const loopMsg =
              'Halted repeated bf_ops loop — model failed to transition to prose synthesis after [CONVERGENCE_REQUIRED].';
            this.logEvent?.('error', { message: loopMsg });
            this.emit('error', { message: loopMsg });
            return;
          }
          this.messages.push({
            role: 'user',
            content: [
              {
                type: 'text',
                text:
                  '[CONVERGENCE_REQUIRED] [DUPLICATE_OPS_BLOCKED] Your `bf_ops` batch repeated a failed operation or ignored `[CONVERGENCE_REQUIRED]`. ' +
                  'Do NOT emit any `bf_ops` code block — answer the user directly in plain prose right now.',
              },
            ],
          });
          continue;
        }

        this.flight?.mark('ops:running', {
          turn: turnNumber,
          count: norm.ops.length,
          ops: norm.ops.map((o) => o.op),
        });
        this.emit('ops-parsed', norm.ops);

        const outcome = await executeBfBatch(norm.ops, {
          sandbox: this.sandbox,
          journal: this.journal,
          router: this.router,
          systemPrompt: this.systemPrompt,
          sanitizer: this.sanitizer,
          vault: this.vault,
          audit: this.audit,
          voice: this.voice,
          web: this.web,
          email: this.email,
          maneuvers: this.maneuvers,
          switchboard: this.switchboard,
          deception: this.deception || null,
          mandate: this.cfg?.mandate,
          cfg: this.cfg,
          txState: this.txState,
          txTimeoutMs: this.cfg?.txTimeoutMs,
          scenarioRecorder: this.scenarioRecorder || null,
          setSessionName: this.setSessionName,
          sessionDir: this.sessionDir,
          shellTimeout: this.cfg?.shellTimeout || 120_000,
          signal,
          approve: (req) => {
            if (signal.aborted) return Promise.resolve({ allow: false, reason: 'cancelled by operator' });
            if (this.cfg?.yolo && !req.forceHumanApproval) return Promise.resolve({ allow: true });
            this.flight?.mark('approval-wait', { turn: turnNumber, op: req.op?.op });
            if (typeof this.approvalHandler === 'function') {
              return Promise.resolve(this.approvalHandler(req)).finally(() => {
                this.flight?.mark('ops:running', { turn: turnNumber, resumedAfterApproval: true });
              });
            }
            const approvalId = `apr_${this.nextApprovalId++}`;
            return new Promise((resolve) => {
              let settled = false;
              const finish = (decision) => {
                if (settled) return;
                settled = true;
                signal.removeEventListener('abort', onAbort);
                this.flight?.mark('ops:running', { turn: turnNumber, resumedAfterApproval: true });
                this.emit('approval-resolved', { id: approvalId, allow: Boolean(decision?.allow) });
                resolve(decision);
              };
              const onAbort = () => finish({ allow: false, reason: 'cancelled by operator' });
              signal.addEventListener('abort', onAbort, { once: true });
              this.emit('approval-request', { ...req, id: approvalId, respond: finish });
            });
          },
        });

        let hadCommittedTx = false;
        for (let i = 0; i < norm.ops.length; i++) {
          if (norm.ops[i].op !== 'tx') continue;
          const res = outcome.results?.find((r) => r.index === i);
          const err = outcome.errors?.find((e) => e.index === i);
          const safeCode = this.sanitizer ? this.sanitizer.scrub(norm.ops[i].code) : norm.ops[i].code;
          const safeDesc = norm.ops[i].description
            ? this.sanitizer
              ? this.sanitizer.scrub(norm.ops[i].description)
              : norm.ops[i].description
            : null;
          if (res?.ok && res.result) {
            hadCommittedTx = true;
            const txEntry = this.#recordTxEntry({
              origin: 'agent',
              turn: this.stats.turns,
              code: safeCode,
              description: safeDesc,
              ok: true,
              opsCount: res.result.opsCount,
              changes: res.result.changes || [],
              logs: res.result.logs || [],
              output: res.result.output,
              note: res.result.note || null,
            });
            this.logEvent?.('agent-tx', {
              turn: txEntry.turn,
              code: txEntry.code,
              ...(txEntry.description ? { description: txEntry.description } : {}),
              ok: true,
              opsCount: txEntry.opsCount,
              changes: txEntry.changes,
              ...(txEntry.logs?.length ? { logs: txEntry.logs } : {}),
              ...(txEntry.output !== undefined ? { output: txEntry.output } : {}),
              ...(txEntry.note ? { note: txEntry.note } : {}),
            });
          } else if (err || outcome.status !== 'ok') {
            const txEntry = this.#recordTxEntry({
              origin: 'agent',
              turn: this.stats.turns,
              code: safeCode,
              description: safeDesc,
              ok: false,
              error:
                err?.message ||
                (outcome.status === 'plan-failed' ? 'batch rejected at plan time' : `batch ${outcome.status}`),
            });
            this.logEvent?.('agent-tx', {
              turn: txEntry.turn,
              code: txEntry.code,
              ...(txEntry.description ? { description: txEntry.description } : {}),
              ok: false,
              error: txEntry.error,
            });
          }
        }
        if (hadCommittedTx) {
          saveBaffleTxState(this.sessionDir, this.txState, this.sanitizer);
        }

        const okOpsCount = outcome.results.filter((r) => r.ok).length;
        this.stats.ops += okOpsCount;
        episodeStepTurns++;
        lastFailedOpsSignature = okOpsCount === 0 && norm.ops.length > 0 ? curOpsSig : '';

        // Update episode mutation / verification / error tracking for `evaluateTurnCompletionGate`
        let batchMutatedFiles = false;
        let batchRanShell = false;
        let batchShellExitOk = false;
        let batchShellFailed = false;
        let batchHadOpError = outcome.status === 'plan-failed' || (outcome.errors?.length || 0) > 0;
        for (let ri = 0; ri < (outcome.results || []).length; ri++) {
          const r = outcome.results[ri];
          const srcOp = norm.ops[r.index ?? ri] || {};
          if (!r.ok) {
            if (r.op !== 'shell' || r.error !== 'denied by operator') batchHadOpError = true;
            continue;
          }
          if (['write', 'replace', 'delete', 'move'].includes(r.op)) {
            batchMutatedFiles = true;
            const p = srcOp.to || srcOp.path || r.result?.path;
            if (p) dirtyFilesSet.add(this.sanitizer ? this.sanitizer.scrub(String(p)) : String(p));
          } else if (r.op === 'tx' && Array.isArray(r.result?.changes) && r.result.changes.length > 0) {
            batchMutatedFiles = true;
            for (const ch of r.result.changes) {
              if (ch?.path) dirtyFilesSet.add(this.sanitizer ? this.sanitizer.scrub(String(ch.path)) : String(ch.path));
            }
          } else if (r.op === 'shell') {
            batchRanShell = true;
            episodeShellRuns++;
            const code = Number(r.result?.exitCode ?? 0);
            if (code === 0) {
              batchShellExitOk = true;
              if (isVerificationShellCommand(srcOp.cmd || r.result?.cmd || '')) {
                verifiedByShell = true;
              }
            } else {
              batchShellFailed = true;
            }
          }
        }
        if (batchMutatedFiles && !batchShellExitOk) {
          dirtySinceVerify = true;
        } else if (batchRanShell && batchShellExitOk) {
          dirtySinceVerify = false;
          lastShellFailed = false;
        }
        if (batchShellFailed) {
          lastShellFailed = true;
        }
        unresolvedOpError = batchHadOpError;
        await this.#persistKeymap();

        const formatted = formatBfResults(outcome);
        this.scenarioRecorder?.commitTurnStep?.({
          turn: turnNumber,
          assistantText: safeAssistantText,
          thinking: safeThinking,
          ops: norm.ops,
          status: outcome.status,
          formattedResults: formatted,
        });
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
          forcedSynthesisSent = true;
          convergenceHint =
            `\n\n[CONVERGENCE_REQUIRED] You have executed ${consecutiveReadOnlySteps} consecutive read-only inspection turns` +
            (duplicateReadCount > 0 ? ' (including duplicate reads of files already in context)' : '') +
            `. Do NOT emit any more \`bf_ops\` blocks — synthesize everything you have gathered and write your complete, concrete answer/plan in prose right now.`;
        } else if (consecutiveReadOnlySteps >= READ_ONLY_CONVERGE_SOFT) {
          convergenceHint =
            `\n\n[Note: ${consecutiveReadOnlySteps} read-only turns elapsed. Batch any final essential reads into at most ONE more turn, or stop emitting \`bf_ops\` and deliver your conclusion now.]`;
        }

        const swaAnchor = buildSwaSyntaxAnchor({ codeMode: Boolean(this.cfg?.codeMode), dialect: 'bf_ops' });
        if (outcome.status === 'denied') {
          this.messages.push({
            role: 'user',
            content: [
              {
                type: 'text',
                text: `${formatted}\nStop or ask the operator before retrying.\n${swaAnchor}`,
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
                  (forceSynthesisNow ? convergenceHint.trimStart() : `${swaAnchor}${convergenceHint}`),
              },
            ],
          });
        }
      }

      // Safety net if `MAX_STEPS` is ever reached: surface a clear message instead of exiting silently!
      const maxStepsMsg = `Stopped after ${MAX_STEPS} turns without a final prose conclusion (try narrowing the prompt or steering with follow-up instructions).`;
      this.logEvent?.('error', { message: maxStepsMsg });
      this.emit('error', { message: maxStepsMsg });
    } finally {
      this.flight?.mark('idle', { turns: this.stats.turns, ops: this.stats.ops });
      this.#applyPendingTx();
      this.#applyPendingSystemPrompt();
      this.busy = false;
      this.controller = null;
    }
  }
}