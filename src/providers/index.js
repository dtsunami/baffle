/**
 * Cross-Provider ZDR & Local LLM Adapter Factory (`src/providers/index.js`).
 *
 * Supports:
 *   1. `anthropic` (`@anthropic-ai/sdk`)
 *   2. `gemini` (`@google/genai`)
 *   3. `openrouter` (`openai` SDK -> `https://openrouter.ai/api/v1` with ZDR enforcement:
 *      `provider: { data_collection: "deny" }` injected into extra body!)
 *   4. `openai` / `grok` / `ollama` (`openai` SDK -> `http://127.0.0.1:11434/v1` for zero-cloud local!)
 */
import Anthropic from '@anthropic-ai/sdk';
import { GoogleGenAI } from '@google/genai';
import OpenAI from 'openai';
import { ThinkTagStreamSplitter } from '../baffle/modal_ephemeral.js';
import { getModelSpec } from '../baffle/model_specs.js';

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

export function createProviderAdapter({
  provider = 'anthropic',
  model,
  apiKey,
  baseURL,
  maxTokens = 16384,
  zdrStrict = true,
  allowUntrustedRouter = false,
}) {
  verifyProviderEndpointTrust(baseURL, { allowUntrustedRouter });
  const chosenModel = model || DEFAULT_MODELS[provider] || 'claude-sonnet-4-5';

  if (provider === 'anthropic') {
    const client = new Anthropic({ apiKey: apiKey || 'missing-key' });
    return {
      name: 'anthropic',
      model: chosenModel,
      async *send({ system, messages, signal }) {
        const stream = client.messages.stream(
          {
            model: chosenModel,
            max_tokens: maxTokens,
            system: [{ type: 'text', text: system, cache_control: { type: 'ephemeral' } }],
            messages: messages.map((m) => ({
              role: m.role,
              content: m.content.map((p) => ({ type: 'text', text: p.text || '' })),
            })),
          },
          { signal },
        );
        for await (const ev of stream) {
          if (ev.type === 'content_block_delta') {
            if (ev.delta.type === 'text_delta') yield { t: 'text', delta: ev.delta.text };
            else if (ev.delta.type === 'thinking_delta') yield { t: 'thinking', delta: ev.delta.thinking };
          }
        }
        const final = await stream.finalMessage();
        yield {
          t: 'usage',
          in: final.usage?.input_tokens || 0,
          out: final.usage?.output_tokens || 0,
          contextIn:
            (final.usage?.input_tokens || 0) +
            (final.usage?.cache_read_input_tokens || 0) +
            (final.usage?.cache_creation_input_tokens || 0),
        };
        yield { t: 'stop', reason: final.stop_reason || 'end_turn' };
      },
    };
  }

  if (provider === 'gemini') {
    const ai = new GoogleGenAI({ apiKey: apiKey || 'missing-key' });
    return {
      name: 'gemini',
      model: chosenModel,
      async *send({ system, messages, signal }) {
        const contents = messages.map((m) => ({
          role: m.role === 'assistant' ? 'model' : 'user',
          parts: m.content.map((p) => ({ text: p.text || '' })),
        }));
        const resp = await ai.models.generateContentStream({
          model: chosenModel,
          contents,
          config: {
            systemInstruction: system,
            maxOutputTokens: maxTokens,
            abortSignal: signal,
          },
        });
        let lastUsage = null;
        for await (const chunk of resp) {
          if (chunk.usageMetadata) lastUsage = chunk.usageMetadata;
          const parts = chunk.candidates?.[0]?.content?.parts || [];
          for (const part of parts) {
            if (part.thought && part.text) yield { t: 'thinking', delta: part.text };
            else if (part.text) yield { t: 'text', delta: part.text };
          }
        }
        if (lastUsage) {
          yield {
            t: 'usage',
            in: lastUsage.promptTokenCount || 0,
            out: lastUsage.candidatesTokenCount || 0,
            contextIn: lastUsage.promptTokenCount || 0,
          };
        }
        yield { t: 'stop', reason: 'end_turn' };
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
  const client = new OpenAI({
    apiKey: apiKey || (isLocal ? 'local' : 'missing-key'),
    baseURL: resolvedBase,
    defaultHeaders:
      provider === 'openrouter'
        ? { 'HTTP-Referer': 'https://baffle.local', 'X-Title': 'baffle' }
        : undefined,
  });

  return {
    name: provider,
    model: chosenModel,
    async *send({ system, messages, signal }) {
      const body = {
        model: chosenModel,
        max_tokens: maxTokens,
        stream: true,
        messages: [
          { role: 'system', content: system },
          ...messages.map((m) => ({
            role: m.role,
            content: m.content.map((p) => p.text || '').join('\n'),
          })),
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
      const stream = await client.chat.completions.create(body, { signal });
      let usage = null;
      for await (const chunk of stream) {
        if (chunk.usage) usage = chunk.usage;
        const delta = chunk.choices?.[0]?.delta;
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
      yield { t: 'stop', reason: 'end_turn' };
    },
  };
}