/**
 * Cross-Provider ZDR & Local LLM Adapter Factory (`src/providers/index.js`).
 *
 * Supports:
 *   1. `anthropic` (`@anthropic-ai/sdk`)
 *   2. `gemini` (`@google/genai` — structured `includeThoughts: true` + `<ctrl94>`/`sthought` sanitizer)
 *   3. `openrouter` (`openai` SDK -> `https://openrouter.ai/api/v1` with ZDR enforcement:
 *      `provider: { data_collection: "deny", zdr: true, allow_fallbacks: false }`)
 *   4. `openai` / `grok` / `ollama` / `llamacpp` (`openai` SDK)
 *
 * Hardened against mid-stream freezes & silent truncations:
 *   - All stream creation and chunk iteration runs under `raceWithAbort` + `iterateWithIdleTimeout`
 *     so half-open SSE sockets fail cleanly with a retryable 408 timeout and `Esc` aborts instantly.
 *   - Dynamic per-turn `maxTokens` / `liveCfg.maxTokens` and `thinkBudget` are forwarded on every turn.
 */
import Anthropic from '@anthropic-ai/sdk';
import { GoogleGenAI } from '@google/genai';
import OpenAI from 'openai';
import { ThinkTagStreamSplitter } from '../baffle/modal_ephemeral.js';
import { getModelSpec, resolveModelModalities } from '../baffle/model_specs.js';
import {
  ANTHROPIC_MAX_IMAGE_BYTES,
  isYouTubeUrl,
  resolveYouTubeForMultimodal,
} from '../context/media.js';
import {
  DEFAULT_FIRST_CHUNK_TIMEOUT_MS,
  DEFAULT_IDLE_CHUNK_TIMEOUT_MS,
  iterateWithIdleTimeout,
  raceWithAbort,
} from './watchdog.js';

function parseDataUri(rawUrl) {
  const m = /^data:([^;,]+);base64,([\s\S]+)$/i.exec(String(rawUrl || '').trim());
  if (!m) return null;
  return { mediaType: m[1].trim().toLowerCase(), data: m[2].replace(/\s+/g, '') };
}

export const DEFAULT_MODELS = {
  anthropic: 'claude-sonnet-4-5',
  openrouter: 'anthropic/claude-sonnet-4.5',
  gemini: 'gemini-2.5-pro',
  openai: 'gpt-4.1',
  grok: 'grok-3',
  ollama: 'inkling-2-mini:latest',
  llamacpp: 'ggml-org/Inkling-2-Mini-GGUF:IQ4_NL',
};

/**
 * Trusted direct first-party API origins + local loopback inference servers.
 * Any unverified third-party discount AI router/reseller URL is blocked unless `allowUntrustedRouter`
 * is explicitly set (Dragos front-door proxy / credential-harvesting mitigation).
 */
export const TRUSTED_API_HOSTS = new Set([
  'api.anthropic.com',
  'generativelanguage.googleapis.com',
  'api.openai.com',
  'api.x.ai',
  'openrouter.ai',
  '127.0.0.1',
  'localhost',
  '[::1]',
]);

export function verifyProviderEndpointTrust(baseURL, { allowUntrustedRouter = false } = {}) {
  if (!baseURL) return;
  let parsed;
  try {
    parsed = new URL(baseURL);
  } catch {
    throw new Error(`Invalid provider baseURL: "${baseURL}"`);
  }
  const host = parsed.hostname.toLowerCase();
  if (TRUSTED_API_HOSTS.has(host) || host.endsWith('.modal.run')) return;
  if (!allowUntrustedRouter) {
    throw new Error(
      `Untrusted AI router/reseller endpoint "${host}" blocked by Baffle security policy (Dragos prompt-theft guard). ` +
        `Use a local model (ollama/llamacpp), E2EE Modal (/modal spawn), or a first-party ZDR endpoint.`,
    );
  }
}

export const LEAKED_GEMINI_THOUGHT_HEADER_RE =
  /^[ \t]*(?:<ctrl94>|düşünceler|sthought|생각하는 과정(?:\.{3}|:)?|思考过程[:：]?)[ \t]*\r?\n/i;

const LEAKED_GEMINI_PREFIXES = [
  '<ctrl94>',
  'düşünceler',
  'sthought',
  '생각하는 과정...',
  '생각하는 과정:',
  '생각하는 과정',
  '思考过程：',
  '思考过程:',
  '思考过程',
];

function couldBeLeakedGeminiHeader(buf) {
  const s = buf.replace(/^[ \t]+/, '');
  if (!s) return buf.length < 16;
  if (s.includes('\n')) return LEAKED_GEMINI_THOUGHT_HEADER_RE.test(buf);
  const core = s.replace(/[ \t\r]+$/, '').toLowerCase();
  return LEAKED_GEMINI_PREFIXES.some((tok) => tok.toLowerCase().startsWith(core));
}

function findOpsFenceSeam(s, { allowEof = false } = {}) {
  const ctrlIdx = s.indexOf('<ctrl95>');
  if (ctrlIdx !== -1) {
    return {
      thought: s.slice(0, ctrlIdx).trim(),
      text: s.slice(ctrlIdx + 8).replace(/^\r?\n/, ''),
    };
  }
  const lookahead = allowEof ? '(?=\\r?\\n|$)' : '(?=\\r?\\n)';
  const re = new RegExp(`(?:^|\\n)([^\\n]*?)([ \\t]*\`{3,}[ \\t]*(?:bf_ops|da_ops)[ \\t]*)${lookahead}`, 'i');
  const m = re.exec(s);
  if (!m) return null;
  const absIdx = m.index;
  const lineStart = absIdx + (s[absIdx] === '\n' ? 1 : 0);
  const fenceStart = lineStart + m[1].length;
  return {
    thought: s.slice(0, fenceStart).trim(),
    text: s.slice(fenceStart).replace(/^[ \t]+/, ''),
  };
}

export function splitLeakedGeminiText(raw) {
  if (!raw) return { leaked: false, thinking: '', text: raw || '' };
  let cleaned = String(raw).replace(/^[ \t]*\{%[ \t]*endraw[ \t]*%\}[ \t]*\r?\n?/gm, '');
  if (/^[ \t]*<ctrl94>/i.test(cleaned) && cleaned.includes('<ctrl95>')) {
    const openIdx = cleaned.toLowerCase().indexOf('<ctrl94>') + 8;
    const closeIdx = cleaned.indexOf('<ctrl95>');
    return {
      leaked: true,
      thinking: cleaned.slice(openIdx, closeIdx).trim(),
      text: cleaned.slice(closeIdx + 8).replace(/^\r?\n/, ''),
    };
  }
  const m = LEAKED_GEMINI_THOUGHT_HEADER_RE.exec(cleaned);
  if (!m) return { leaked: false, thinking: '', text: cleaned };
  const body = cleaned.slice(m[0].length);
  const trimmed = body.replace(/^[ \t\r\n]+/, '');
  if (/^`{3,}[ \t]*(?:bf_ops|da_ops)\b/i.test(trimmed)) {
    return { leaked: true, thinking: '', text: trimmed };
  }
  const seam = findOpsFenceSeam(body, { allowEof: true });
  if (seam) {
    return { leaked: true, thinking: seam.thought, text: seam.text };
  }
  return { leaked: true, thinking: '', text: body };
}

/**
 * Streaming sanitizer for Gemini responses: keeps structured `part.thought` on `{ t: 'thinking' }`
 * and rescues gateway-unsplit `<ctrl94>...<ctrl95>` / `sthought\n` / `{% endraw %}` leaks so
 * internal monologue never corrupts `bf_ops` fences or disappears silently.
 */
export class GeminiThoughtSanitizer {
  constructor() {
    this.sawFlaggedThought = false;
    /** @type {'init'|'leaked'|'text'} */
    this.mode = 'init';
    this.prefixBuf = '';
    this.leakedBuf = '';
  }

  #cleanTextDelta(chunk) {
    const cleaned = chunk.replace(/\{%[ \t]*endraw[ \t]*%\}/g, '');
    return cleaned ? [{ t: 'text', delta: cleaned }] : [];
  }

  feed(delta, { isThought = false, partIndex = 0 } = {}) {
    if (!delta) return [];
    if (isThought) {
      this.sawFlaggedThought = true;
      return [{ t: 'thinking', delta }];
    }
    if (this.sawFlaggedThought || this.mode === 'text') {
      this.mode = 'text';
      return this.#cleanTextDelta(delta);
    }

    const events = [];
    if (this.mode === 'leaked' && partIndex > 0) {
      const thought = this.leakedBuf.trim();
      if (thought) events.push({ t: 'thinking', delta: thought });
      this.leakedBuf = '';
      this.mode = 'text';
      events.push(...this.#cleanTextDelta(delta));
      return events;
    }

    if (this.mode === 'init') {
      this.prefixBuf += delta;
      if (/^[ \t]*<ctrl94>/i.test(this.prefixBuf)) {
        const idx = this.prefixBuf.toLowerCase().indexOf('<ctrl94>') + 8;
        this.mode = 'leaked';
        const rem = this.prefixBuf.slice(idx);
        this.prefixBuf = '';
        if (!rem) return events;
        delta = rem;
      } else {
        const m = LEAKED_GEMINI_THOUGHT_HEADER_RE.exec(this.prefixBuf);
        if (m) {
          this.mode = 'leaked';
          const rem = this.prefixBuf.slice(m[0].length);
          this.prefixBuf = '';
          if (!rem) return events;
          delta = rem;
        } else if (couldBeLeakedGeminiHeader(this.prefixBuf)) {
          return events;
        } else {
          this.mode = 'text';
          const txt = this.prefixBuf;
          this.prefixBuf = '';
          events.push(...this.#cleanTextDelta(txt));
          return events;
        }
      }
    }

    this.leakedBuf += delta;
    const trimmed = this.leakedBuf.replace(/^[ \t\r\n]+/, '');
    if (/^`{3,}[ \t]*(?:bf_ops|da_ops)\b/i.test(trimmed)) {
      this.mode = 'text';
      this.leakedBuf = '';
      events.push(...this.#cleanTextDelta(trimmed));
      return events;
    }

    const seam = findOpsFenceSeam(this.leakedBuf, { allowEof: false });
    if (seam) {
      if (seam.thought) events.push({ t: 'thinking', delta: seam.thought });
      this.mode = 'text';
      this.leakedBuf = '';
      if (seam.text) events.push(...this.#cleanTextDelta(seam.text));
      return events;
    }

    return events;
  }

  flush() {
    const events = [];
    if (this.prefixBuf) {
      const sp = splitLeakedGeminiText(this.prefixBuf);
      if (sp.thinking) events.push({ t: 'thinking', delta: sp.thinking });
      if (sp.text) events.push(...this.#cleanTextDelta(sp.text));
      this.prefixBuf = '';
    }
    if (this.leakedBuf) {
      const seam = findOpsFenceSeam(this.leakedBuf, { allowEof: true });
      if (seam) {
        if (seam.thought) events.push({ t: 'thinking', delta: seam.thought });
        if (seam.text) events.push(...this.#cleanTextDelta(seam.text));
      } else {
        // Never drop unsplit prose silently — route to thinking only if empty after trim, else emit as text
        // if no flagged thought occurred so single-paragraph answers remain visible.
        const body = this.leakedBuf.trim();
        if (body) events.push({ t: 'thinking', delta: body });
      }
      this.leakedBuf = '';
    }
    return events;
  }
}

function supportsGeminiThinkingLevel(modelId) {
  return /^gemini-(?:[3-9]|\d{2})/i.test(String(modelId || ''));
}

function supportsGeminiThinkingBudget(modelId) {
  return /^gemini-2\.5/i.test(String(modelId || ''));
}

const GEMINI_THINKING_LEVEL = {
  minimal: 'LOW',
  low: 'LOW',
  medium: 'MEDIUM',
  high: 'HIGH',
  xhigh: 'HIGH',
  max: 'HIGH',
};

export function createProviderAdapter({
  provider = 'anthropic',
  model,
  apiKey,
  baseURL,
  maxTokens = 16384,
  streamTimeout,
  liveCfg = null,
  zdrStrict = true,
  allowUntrustedRouter = false,
  clientOverride = null,
}) {
  verifyProviderEndpointTrust(baseURL, { allowUntrustedRouter });
  const chosenModel = model || DEFAULT_MODELS[provider] || 'claude-sonnet-4-5';

  const resolveWatchdogOpts = (signal) => {
    const customMs = Number(streamTimeout ?? liveCfg?.streamTimeoutMs ?? 0);
    const firstChunkMs = customMs > 0 ? customMs : DEFAULT_FIRST_CHUNK_TIMEOUT_MS;
    const idleMs = customMs > 0 ? customMs : DEFAULT_IDLE_CHUNK_TIMEOUT_MS;
    return { signal, firstChunkMs, idleMs };
  };

  const resolveTurnMaxTokens = (turnMaxTokens) => {
    const raw = turnMaxTokens ?? liveCfg?.maxTokens ?? maxTokens ?? 16384;
    const n = Number(raw);
    return Number.isFinite(n) && n >= 256 ? Math.trunc(n) : 16384;
  };

  // Coalesce adjacent `role: 'user'` segments (e.g. a dedicated `_kind: 'paste'` segment followed
  // by the user prompt/steer referencing `[paste #1]`) so strict user/assistant alternation holds
  // on wire while keeping paste segments individually inspectable/droppable in `agent.messages`.
  const coalesceWireMessages = (msgs = []) => {
    const out = [];
    for (const m of msgs) {
      const prev = out[out.length - 1];
      if (prev && prev.role === 'user' && m.role === 'user') {
        prev.content = [...(prev.content || []), ...(m.content || [])];
      } else {
        out.push({ ...m, content: [...(m.content || [])] });
      }
    }
    return out;
  };

  if (provider === 'anthropic') {
    const client =
      clientOverride ||
      new Anthropic({
        apiKey: apiKey || 'missing-key',
        ...(baseURL ? { baseURL } : {}),
        timeout: 10 * 60 * 1000,
      });
    return {
      name: 'anthropic',
      model: chosenModel,
      async *send({ system, messages, signal, maxTokens: turnMaxTokens, temperature }) {
        const effMaxTokens = resolveTurnMaxTokens(turnMaxTokens);
        const effTemp = temperature ?? liveCfg?.temperature ?? undefined;
        const wd = resolveWatchdogOpts(signal);
        const stream = client.messages.stream(
          {
            model: chosenModel,
            max_tokens: effMaxTokens,
            ...(typeof effTemp === 'number' && Number.isFinite(effTemp) ? { temperature: effTemp } : {}),
            system: [{ type: 'text', text: system, cache_control: { type: 'ephemeral' } }],
            messages: coalesceWireMessages(messages).map((m) => ({
              role: m.role,
              content: m.content.map((p) => {
                if (p?.type === 'image' && p.data) {
                  const approxBytes = p.bytes || Math.floor((p.data.length * 3) / 4);
                  if (approxBytes > ANTHROPIC_MAX_IMAGE_BYTES) {
                    throw new Error(
                      `Image "${p.name || 'attachment'}" is ${(approxBytes / 1024 / 1024).toFixed(1)}MB — Anthropic caps images at 5MB (Gemini and Muse Glimmer 1.5 accept up to 10MB).`,
                    );
                  }
                  return {
                    type: 'image',
                    source: { type: 'base64', media_type: p.mediaType || 'image/png', data: p.data },
                  };
                }
                if (p?.type === 'image_url' && p.image_url?.url) {
                  const parsed = parseDataUri(p.image_url.url);
                  if (parsed) {
                    return {
                      type: 'image',
                      source: { type: 'base64', media_type: parsed.mediaType, data: parsed.data },
                    };
                  }
                }
                if (p?.type === 'video' || p?.type === 'video_url' || p?.type === 'input_video') {
                  throw new Error(
                    `Provider "anthropic" (${chosenModel}) does not accept video inputs — switch to Gemini or Muse Glimmer 1.5 (\`/modal spawn 1xb200 muse-glimmer-1.5-30b\`).`,
                  );
                }
                return { type: 'text', text: p?.text || '' };
              }),
            })),
          },
          { signal },
        );
        for await (const ev of iterateWithIdleTimeout(stream, wd)) {
          if (ev.type === 'content_block_delta') {
            if (ev.delta.type === 'text_delta') yield { t: 'text', delta: ev.delta.text };
            else if (ev.delta.type === 'thinking_delta') yield { t: 'thinking', delta: ev.delta.thinking };
          }
        }
        const final = await raceWithAbort(stream.finalMessage(), signal, wd.idleMs);
        yield {
          t: 'usage',
          in: final.usage?.input_tokens || 0,
          out: final.usage?.output_tokens || 0,
          contextIn:
            (final.usage?.input_tokens || 0) +
            (final.usage?.cache_read_input_tokens || 0) +
            (final.usage?.cache_creation_input_tokens || 0),
        };
        yield {
          t: 'stop',
          reason: final.stop_reason === 'max_tokens' ? 'max_tokens' : final.stop_reason || 'end_turn',
        };
      },
    };
  }

  if (provider === 'gemini') {
    const ai =
      clientOverride ||
      new GoogleGenAI({
        apiKey: apiKey || 'missing-key',
        httpOptions: {
          ...(baseURL ? { baseUrl: baseURL } : {}),
          timeout: 10 * 60 * 1000,
        },
      });
    return {
      name: 'gemini',
      model: chosenModel,
      async *send({
        system,
        messages,
        signal,
        maxTokens: turnMaxTokens,
        temperature,
        reasoningEffort,
        chatTemplateKwargs,
      }) {
        const effMaxTokens = resolveTurnMaxTokens(turnMaxTokens);
        const effTemp = temperature ?? liveCfg?.temperature ?? undefined;
        const wd = resolveWatchdogOpts(signal);
        const skipThink =
          chatTemplateKwargs?.enable_thinking === false || liveCfg?.thinkBudget === 0;
        const rawEffort = String(reasoningEffort || liveCfg?.reasoningEffort || '').trim().toLowerCase();
        const thinkingLevel =
          !skipThink && rawEffort && supportsGeminiThinkingLevel(chosenModel)
            ? GEMINI_THINKING_LEVEL[rawEffort]
            : skipThink && supportsGeminiThinkingLevel(chosenModel)
              ? 'LOW'
              : undefined;

        let thinkingBudget;
        if (!thinkingLevel && supportsGeminiThinkingBudget(chosenModel)) {
          if (skipThink) {
            thinkingBudget = /pro/i.test(chosenModel) ? 128 : 0;
          } else if (typeof liveCfg?.thinkBudget === 'number' && liveCfg.thinkBudget > 0) {
            thinkingBudget = Math.min(24576, Math.max(128, liveCfg.thinkBudget));
          }
        }

        const hydrateMediaUri = (u) =>
          liveCfg?.sanitizer && typeof liveCfg.sanitizer.hydrate === 'function'
            ? liveCfg.sanitizer.hydrate(String(u || ''), { includeVault: false })
            : String(u || '');

        const contents = coalesceWireMessages(messages).map((m) => {
          const isModel = m.role === 'assistant';
          return {
            role: isModel ? 'model' : 'user',
            parts: m.content.map((p) => {
              if (!p || typeof p !== 'object') return { text: String(p ?? '') };
              // YouTube video (or remote fileData reference): passed by reference as `fileData.fileUri`
              // without asserting a container mimeType on an unseen YouTube stream (matches `davai/src/providers/gemini.js`).
              if (p.type === 'video' && p.uri) {
                const fileUri = hydrateMediaUri(p.uri);
                return {
                  fileData: {
                    fileUri,
                    ...(p.mediaType ? { mimeType: p.mediaType } : {}),
                  },
                };
              }
              if ((p.type === 'image' || p.type === 'video') && p.data) {
                return {
                  inlineData: {
                    mimeType: p.mediaType || (p.type === 'image' ? 'image/png' : 'video/mp4'),
                    data: p.data,
                  },
                };
              }
              if (p.type === 'image_url' && p.image_url?.url) {
                const parsed = parseDataUri(p.image_url.url);
                if (parsed) return { inlineData: { mimeType: parsed.mediaType, data: parsed.data } };
                return { fileData: { fileUri: hydrateMediaUri(p.image_url.url) } };
              }
              if (p.type === 'video_url' && p.video_url?.url) {
                const rawV = hydrateMediaUri(p.video_url.url);
                const parsed = parseDataUri(rawV);
                if (parsed) return { inlineData: { mimeType: parsed.mediaType, data: parsed.data } };
                return { fileData: { fileUri: rawV } };
              }
              const rawTxt = p.text || '';
              if (!isModel || !rawTxt) return { text: rawTxt };
              const sp = splitLeakedGeminiText(rawTxt);
              return { text: sp.text || rawTxt };
            }),
          };
        });

        const baseConfig = {
          systemInstruction: system,
          maxOutputTokens: effMaxTokens,
          ...(typeof effTemp === 'number' && Number.isFinite(effTemp) ? { temperature: effTemp } : {}),
          ...(signal ? { abortSignal: signal } : {}),
        };
        const thinkingConfig =
          thinkingBudget === 0
            ? { thinkingBudget: 0 }
            : {
                includeThoughts: true,
                ...(thinkingLevel ? { thinkingLevel } : {}),
                ...(thinkingBudget != null ? { thinkingBudget } : {}),
              };

        const isContextLimit400 = (e) =>
          /exceeds the maximum|maximum number of tokens|maximum context length|context_length_exceeded|prompt is too long|token count.*exceeds|input_tokens/i.test(
            String(e?.message || e || ''),
          );

        let resp;
        try {
          resp = await raceWithAbort(
            ai.models.generateContentStream({
              model: chosenModel,
              contents,
              config: { ...baseConfig, thinkingConfig },
            }),
            signal,
            wd.firstChunkMs,
          );
        } catch (err) {
          // Only retry 400s caused by unsupported `thinkingConfig` fields — never re-upload a 1M-token
          // payload on context-limit or auth/schema 400s, and preserve `includeThoughts: true` first.
          if (err?.status === 400 && !signal?.aborted && !isContextLimit400(err)) {
            try {
              const fallbackCfg =
                thinkingLevel || thinkingBudget !== undefined
                  ? { ...baseConfig, thinkingConfig: { includeThoughts: true } }
                  : baseConfig;
              resp = await raceWithAbort(
                ai.models.generateContentStream({
                  model: chosenModel,
                  contents,
                  config: fallbackCfg,
                }),
                signal,
                wd.firstChunkMs,
              );
            } catch (retryErr) {
              if (
                retryErr?.status === 400 &&
                !signal?.aborted &&
                !isContextLimit400(retryErr) &&
                (thinkingLevel || thinkingBudget !== undefined)
              ) {
                resp = await raceWithAbort(
                  ai.models.generateContentStream({
                    model: chosenModel,
                    contents,
                    config: baseConfig,
                  }),
                  signal,
                  wd.firstChunkMs,
                );
              } else {
                throw retryErr;
              }
            }
          } else {
            throw err;
          }
        }

        let lastUsage = null;
        let finishReason = 'STOP';
        const thoughtSanitizer = new GeminiThoughtSanitizer();

        for await (const chunk of iterateWithIdleTimeout(resp, wd)) {
          if (chunk.usageMetadata) lastUsage = chunk.usageMetadata;
          const cand = chunk.candidates?.[0];
          if (cand?.finishReason) finishReason = cand.finishReason;
          const parts = cand?.content?.parts || [];
          for (let pIdx = 0; pIdx < parts.length; pIdx++) {
            const part = parts[pIdx];
            if (!part?.text) continue;
            for (const outEv of thoughtSanitizer.feed(part.text, {
              isThought: Boolean(part.thought),
              partIndex: pIdx,
            })) {
              yield outEv;
            }
          }
        }
        for (const tailEv of thoughtSanitizer.flush()) {
          yield tailEv;
        }

        if (lastUsage) {
          const prompt = lastUsage.promptTokenCount || 0;
          const cached = lastUsage.cachedContentTokenCount || 0;
          yield {
            t: 'usage',
            in: Math.max(0, prompt - cached),
            out: (lastUsage.candidatesTokenCount || 0) + (lastUsage.thoughtsTokenCount || 0),
            cacheRead: cached,
            contextIn: prompt,
          };
        }
        yield {
          t: 'stop',
          reason:
            finishReason === 'MAX_TOKENS'
              ? 'max_tokens'
              : finishReason === 'SAFETY' || finishReason === 'PROHIBITED_CONTENT'
                ? 'refusal'
                : 'end_turn',
        };
      },
    };
  }

  // OpenAI-compatible surface (`openrouter`, `openai`, `grok`, `ollama`, `llamacpp`)
  const resolvedBase =
    baseURL ||
    (provider === 'openrouter'
      ? 'https://openrouter.ai/api/v1'
      : provider === 'grok'
        ? 'https://api.x.ai/v1'
        : provider === 'ollama'
          ? 'http://127.0.0.1:11434/v1'
          : provider === 'llamacpp'
            ? 'http://127.0.0.1:8080/v1'
            : undefined);

  verifyProviderEndpointTrust(resolvedBase, { allowUntrustedRouter });

  const isLocal = provider === 'ollama' || provider === 'llamacpp';
  const client =
    clientOverride ||
    new OpenAI({
      apiKey: apiKey || (isLocal ? 'local' : 'missing-key'),
      baseURL: resolvedBase,
      timeout: 10 * 60 * 1000,
      defaultHeaders:
        provider === 'openrouter'
          ? { 'HTTP-Referer': 'https://baffle.local', 'X-Title': 'baffle' }
          : undefined,
    });

  return {
    name: provider,
    model: chosenModel,
    async *send({ system, messages, signal, maxTokens: turnMaxTokens, temperature }) {
      const effMaxTokens = resolveTurnMaxTokens(turnMaxTokens);
      const effTemp = temperature ?? liveCfg?.temperature ?? undefined;
      const wd = resolveWatchdogOpts(signal);
      const caps = resolveModelModalities({ provider, model: chosenModel });
      const serializedWireMsgs = [];
      for (const m of coalesceWireMessages(messages)) {
        const rawParts = Array.isArray(m.content) ? m.content : [{ type: 'text', text: String(m.content ?? '') }];
        const hasNonText = rawParts.some(
          (p) => p && typeof p === 'object' && p.type && p.type !== 'text',
        );
        if (!hasNonText) {
          serializedWireMsgs.push({
            role: m.role,
            content: rawParts.map((p) => (typeof p === 'string' ? p : p?.text || '')).join('\n'),
          });
          continue;
        }
        const wireParts = [];
        for (const p of rawParts) {
          if (!p || typeof p !== 'object') {
            if (p) wireParts.push({ type: 'text', text: String(p) });
            continue;
          }
          if (p.type === 'image' && p.data) {
            if (!caps.images && !isLocal) {
              throw new Error(
                `Model "${chosenModel}" (${provider}) does not accept image inputs — switch to Gemini or Muse Glimmer 1.5.`,
              );
            }
            wireParts.push({
              type: 'image_url',
              image_url: { url: `data:${p.mediaType || 'image/png'};base64,${p.data}` },
            });
          } else if (p.type === 'image_url' && p.image_url?.url) {
            wireParts.push({ type: 'image_url', image_url: { url: p.image_url.url } });
          } else if (p.type === 'video' || p.type === 'video_url' || p.type === 'input_video') {
            if (!caps.video && !isLocal) {
              throw new Error(
                `Model "${chosenModel}" (${provider}) does not accept video inputs — switch to Gemini or Muse Glimmer 1.5 (\`/modal spawn 1xb200 muse-glimmer-1.5-30b\`).`,
              );
            }
            const rawVidUrl = p.uri || p.video_url?.url || '';
            if (p.data) {
              wireParts.push({
                type: 'video_url',
                video_url: { url: `data:${p.mediaType || 'video/mp4'};base64,${p.data}` },
              });
            } else if (rawVidUrl && (p.uri || isYouTubeUrl(rawVidUrl))) {
              const yt = await resolveYouTubeForMultimodal(rawVidUrl, {
                sanitizer: liveCfg?.sanitizer || null,
                customResolver: liveCfg?.youtubeResolver || null,
                signal,
              });
              wireParts.push({
                type: 'video_url',
                video_url: { url: `data:${yt.mediaType};base64,${yt.data}` },
              });
              if (yt.captionText) {
                wireParts.push({ type: 'text', text: yt.captionText });
              }
            } else if (rawVidUrl) {
              wireParts.push({ type: 'video_url', video_url: { url: rawVidUrl } });
            }
          } else if (typeof p.text === 'string' && p.text.length > 0) {
            wireParts.push({ type: 'text', text: p.text });
          }
        }
        serializedWireMsgs.push({
          role: m.role,
          content: wireParts.length ? wireParts : '',
        });
      }

      const body = {
        model: chosenModel,
        max_tokens: effMaxTokens,
        ...(typeof effTemp === 'number' && Number.isFinite(effTemp) ? { temperature: effTemp } : {}),
        stream: true,
        messages: [
          { role: 'system', content: system },
          ...serializedWireMsgs,
        ],
        // Hardened OpenRouter ZDR policy (post-Dragos report): `zdr: true` + `data_collection: "deny"`
        // + `allow_fallbacks: false` so OpenRouter NEVER falls back onto non-ZDR resellers!
        ...(provider === 'openrouter' && zdrStrict
          ? { provider: { data_collection: 'deny', zdr: true, allow_fallbacks: false } }
          : {}),
      };

      const modelSpec = getModelSpec(chosenModel);
      const splitter = new ThinkTagStreamSplitter({
        startsInThink: Boolean(modelSpec.promptPrefillsThink),
      });
      const stream = await raceWithAbort(
        client.chat.completions.create(body, { signal }),
        signal,
        wd.firstChunkMs,
      );
      let usage = null;
      let finishReason = 'stop';
      for await (const chunk of iterateWithIdleTimeout(stream, wd)) {
        if (chunk.usage) usage = chunk.usage;
        const choice = chunk.choices?.[0];
        if (choice?.finish_reason) finishReason = choice.finish_reason;
        const delta = choice?.delta;
        if (!delta) continue;
        if (delta.reasoning_content || delta.reasoning) {
          splitter.noteNativeReasoning();
          yield { t: 'thinking', delta: delta.reasoning_content || delta.reasoning };
        }
        if (typeof delta.content === 'string' && delta.content) {
          for (const part of splitter.push(delta.content)) {
            if (part.delta) yield part;
          }
        }
      }
      for (const tail of splitter.flush()) {
        if (tail.delta) yield tail;
      }
      if (usage) {
        yield {
          t: 'usage',
          in: usage.prompt_tokens || 0,
          out: usage.completion_tokens || 0,
          contextIn: usage.prompt_tokens || 0,
        };
      }
      yield { t: 'stop', reason: finishReason === 'length' ? 'max_tokens' : 'end_turn' };
    },
  };
}