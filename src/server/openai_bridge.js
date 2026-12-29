/**
 * Local OpenAI-Compatible Bridge for E2EE Modal Open-Weights Workers (`src/server/openai_bridge.js`).
 *
 * Lets any OpenAI Chat-Completions client (such as `davai --baffle` or `DAVAI_BASE_URL=http://127.0.0.1:8090/v1`)
 * stream tokens, reasoning (`delta.reasoning_content`), and usage from a `baffle` Modal GPU cluster
 * while keeping Modal's ingress proxy 100% blind (`X25519 SealedBox` + `XChaCha20-Poly1305` NDJSON).
 */
import http from 'node:http';
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { getModelSpec } from '../baffle/model_specs.js';

const LOOPBACK_HOSTS = new Set(['127.0.0.1', '::1', 'localhost']);

export function isLoopbackHost(host) {
  return LOOPBACK_HOSTS.has(String(host || '').trim().toLowerCase());
}

function tokenEquals(expected, given) {
  if (!expected || typeof given !== 'string' || given.length === 0) return false;
  const a = Buffer.from(expected);
  const b = Buffer.from(given);
  if (a.length !== b.length) {
    crypto.timingSafeEqual(a, a);
    return false;
  }
  return crypto.timingSafeEqual(a, b);
}

function extractBearer(req) {
  const auth = req.headers.authorization || '';
  if (auth.startsWith('Bearer ')) return auth.slice(7).trim();
  return '';
}

function readJsonBody(req, maxBytes = 36 * 1024 * 1024) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let total = 0;
    let aborted = false;
    req.on('data', (c) => {
      if (aborted) return;
      total += c.length;
      if (total > maxBytes) {
        aborted = true;
        req.destroy();
        reject(new Error(`Request body exceeds ${maxBytes} bytes`));
        return;
      }
      chunks.push(c);
    });
    req.on('end', () => {
      if (aborted) return;
      try {
        const raw = Buffer.concat(chunks).toString('utf8');
        resolve(raw ? JSON.parse(raw) : {});
      } catch {
        reject(new Error('Invalid JSON request body'));
      }
    });
    req.on('error', reject);
  });
}

function sendJson(res, status, payload) {
  res.writeHead(status, {
    'content-type': 'application/json; charset=utf-8',
    'cache-control': 'no-store',
  });
  res.end(JSON.stringify(payload));
}

export function activeBridgePath(baffleHome) {
  return path.join(baffleHome, 'active_bridge.json');
}

export function writeActiveBridgeFile(baffleHome, info) {
  fs.mkdirSync(baffleHome, { recursive: true });
  const file = activeBridgePath(baffleHome);
  fs.writeFileSync(file, JSON.stringify(info, null, 2) + '\n', { mode: 0o600 });
  return file;
}

export function removeActiveBridgeFile(baffleHome) {
  try {
    const file = activeBridgePath(baffleHome);
    if (fs.existsSync(file)) fs.unlinkSync(file);
  } catch {
    /* ignore cleanup failure */
  }
}

/**
 * Normalize an incoming OpenAI `messages` array into `{ system, messages }` for `ModalEphemeralManager`.
 */
function splitOpenAiMessages(rawMessages = []) {
  if (!Array.isArray(rawMessages) || rawMessages.length === 0) {
    throw new Error('`messages` must be a non-empty array');
  }
  const sysParts = [];
  const chat = [];
  for (const m of rawMessages) {
    if (!m || typeof m !== 'object') continue;
    const text =
      typeof m.content === 'string'
        ? m.content
        : Array.isArray(m.content)
          ? m.content
              .map((p) => (typeof p === 'string' ? p : p?.type === 'text' ? p.text || '' : ''))
              .filter(Boolean)
              .join('\n')
          : '';
    if (m.role === 'system' || m.role === 'developer') {
      if (text) sysParts.push(text);
    } else {
      const parts = Array.isArray(m.content)
        ? m.content
            .map((p) => {
              if (typeof p === 'string') return { type: 'text', text: p };
              if (!p || typeof p !== 'object') return null;
              if (
                p.type === 'image' ||
                p.type === 'image_url' ||
                p.type === 'input_image' ||
                p.type === 'video' ||
                p.type === 'video_url' ||
                p.type === 'input_video'
              ) {
                return p;
              }
              return { type: 'text', text: p.text || '' };
            })
            .filter(Boolean)
        : [{ type: 'text', text }];
      chat.push({
        role: m.role || 'user',
        content: parts.length ? parts : [{ type: 'text', text: '' }],
        ...(m.reasoning_content ? { reasoning_content: m.reasoning_content } : {}),
      });
    }
  }
  return {
    system: sysParts.join('\n\n'),
    messages: chat.length ? chat : [{ role: 'user', content: [{ type: 'text', text: '' }] }],
  };
}

const EMPTY_TURN_RECOVERY_RE =
  /\[EMPTY_THINKING_TURN\]|streaming internal thinking only|spent its entire output budget .* on reasoning|previous turn produced no visible output/i;

/**
 * Detect when an OpenAI client (`davai --baffle` or `baffle`) is retrying immediately after an
 * empty / thinking-only assistant turn so the bridge can prefill `<think>\n\n</think>\n`
 * (`enable_thinking: false`) for that single recovery turn instead of looping in `<think>`.
 */
export function isEmptyThinkingRecovery(messages = []) {
  if (!Array.isArray(messages) || messages.length < 2) return false;
  const last = messages[messages.length - 1];
  const prev = messages[messages.length - 2];
  if (last?.role !== 'user' || prev?.role !== 'assistant') return false;
  const prevText = String(prev.content?.[0]?.text ?? prev.content ?? '').trim();
  const lastText = String(last.content?.[0]?.text ?? last.content ?? '').trim();
  if (prevText !== '' && prevText !== '(no output)') return false;
  return EMPTY_TURN_RECOVERY_RE.test(lastText);
}

/**
 * Start the OpenAI-compatible HTTP bridge backed by a `ModalEphemeralManager`.
 *
 * @param {{
 *   modalManager: import('../baffle/modal_ephemeral.js').ModalEphemeralManager,
 *   host?: string,
 *   port?: number,
 *   apiKey?: string,
 *   modelAlias?: string | null,
 * }} opts
 */
export async function startOpenAiBridge({
  modalManager,
  host = '127.0.0.1',
  port = 8090,
  apiKey = undefined,
  modelAlias = null,
  agenticMode = 'solo',
  boostTrunks = 4,
  boostLeaves = 4,
  boostSynth = false,
  workspaceCwd = null,
  onBoostProgress = null,
}) {
  let bridgeCowBeams = [];
  if (!isLoopbackHost(host) && (!apiKey || !String(apiKey).trim())) {
    throw new Error(
      `Refusing to bind OpenAI bridge on non-loopback host "${host}" without an explicit --api-key.`,
    );
  }
  const requiredKey = apiKey?.trim() || null;

  const buildModelEntries = () => {
    const st = modalManager.status();
    const spec = getModelSpec(st.model);
    const ctx = st.maxModelLen || 65536;
    const maxOut = Number(spec.defaultMaxTokens) > 0 ? Number(spec.defaultMaxTokens) : Math.min(65536, Math.floor(ctx / 2));
    const ids = new Set();
    if (modelAlias) ids.add(modelAlias);
    if (st.model) ids.add(st.model);
    if (st.lora) ids.add(st.lora);

    const created = Math.floor((modalManager.startedAt || Date.now()) / 1000);
    return [...ids].map((id) => ({
      id,
      object: 'model',
      created,
      owned_by: 'baffle-modal-e2ee',
      name: st.lora && id === modelAlias ? `${id} (+${st.lora})` : id,
      context_length: ctx,
      top_provider: {
        context_length: ctx,
        max_completion_tokens: maxOut,
      },
      pricing: { prompt: '0', completion: '0' },
      architecture: {
        input_modalities: Array.isArray(spec.inputModalities) ? spec.inputModalities : ['text'],
        output_modalities: ['text'],
      },
      supported_parameters: ['reasoning', 'include_reasoning', 'temperature', 'max_tokens', 'chat_template_kwargs'],
    }));
  };

  const server = http.createServer(async (req, res) => {
    const url = new URL(req.url || '/', `http://${req.headers.host || '127.0.0.1'}`);
    const pathname = url.pathname.replace(/\/+$/, '') || '/';

    if (req.method === 'GET' && pathname === '/health') {
      const st = modalManager.status();
      return sendJson(res, 200, {
        ok: modalManager.isReady(),
        state: st.state,
        model: st.model,
        modelAlias: modelAlias || st.model,
        lora: st.lora,
        gpu: st.gpu,
        maxModelLen: st.maxModelLen,
        agenticMode,
      });
    }

    if (requiredKey) {
      const given = extractBearer(req);
      if (!tokenEquals(requiredKey, given)) {
        return sendJson(res, 401, {
          error: { message: 'Invalid or missing Bearer token', type: 'invalid_request_error' },
        });
      }
    }

    if (req.method === 'GET' && (pathname === '/v1/models' || pathname === '/models')) {
      return sendJson(res, 200, { object: 'list', data: buildModelEntries() });
    }

    if (req.method === 'POST' && (pathname === '/v1/control' || pathname === '/control')) {
      let body;
      try {
        body = await readJsonBody(req, 256 * 1024);
      } catch (err) {
        return sendJson(res, 400, { error: { message: err.message, type: 'invalid_request_error' } });
      }
      const resCtrl = typeof modalManager.control === 'function' ? modalManager.control(body) : { ok: false };
      return sendJson(res, 200, resCtrl);
    }

    if (req.method === 'POST' && (pathname === '/v1/chat/completions' || pathname === '/chat/completions')) {
      if (!modalManager.isReady()) {
        return sendJson(res, 503, {
          error: { message: 'Modal E2EE worker is not ready', type: 'server_error' },
        });
      }

      let body;
      try {
        body = await readJsonBody(req);
      } catch (err) {
        return sendJson(res, 400, {
          error: { message: err.message, type: 'invalid_request_error' },
        });
      }

      let split;
      try {
        split = splitOpenAiMessages(body.messages);
      } catch (err) {
        return sendJson(res, 400, {
          error: { message: err.message, type: 'invalid_request_error' },
        });
      }

      const maxTokens = body.max_completion_tokens ?? body.max_tokens;
      const temperature = typeof body.temperature === 'number' ? body.temperature : undefined;
      const reasoningEffort =
        typeof body.reasoning_effort === 'string'
          ? body.reasoning_effort
          : typeof body.reasoning?.effort === 'string'
            ? body.reasoning.effort
            : undefined;

      // Support template-level boolean switches (`enable_thinking`, `enable_ops`, `enable_tx`, `enable_engineer`
      // plus aliases) via `chat_template_kwargs` or top-level fields, and auto-derive them when `davai --baffle` connects!
      const rawTplKw = {
        ...(body.extra_body?.chat_template_kwargs && typeof body.extra_body.chat_template_kwargs === 'object'
          ? body.extra_body.chat_template_kwargs
          : {}),
        ...(body.chat_template_kwargs && typeof body.chat_template_kwargs === 'object'
          ? body.chat_template_kwargs
          : {}),
      };
      for (const k of [
        'enable_thinking',
        'drop_thinking',
        'enable_ops',
        'enable_tx',
        'enable_engineer',
        'agentic_mode',
        'tail_turn_mode',
        'turn_role',
        'turn_lens',
        'allow_dsml',
        'enable_da_ops',
        'enable_bf_ops',
        'ops_mode',
        'code_mode',
        'engineer_mode',
        'enable_next_steps',
      ]) {
        if (body[k] !== undefined && rawTplKw[k] === undefined) rawTplKw[k] = body[k];
      }
      const reqAgentic = String(
        body.agentic_mode || rawTplKw.agentic_mode || agenticMode || 'solo',
      )
        .trim()
        .toLowerCase();
      const effBridgeAgentic = ['solo', 'boost', 'shard'].includes(reqAgentic) ? reqAgentic : 'solo';
      if (effBridgeAgentic !== 'solo' && rawTplKw.agentic_mode === undefined) {
        rawTplKw.agentic_mode = effBridgeAgentic;
      }
      const lastUserMsg = split.messages[split.messages.length - 1];
      const lastUserText =
        lastUserMsg?.role === 'user'
          ? String(lastUserMsg.content?.[0]?.text ?? lastUserMsg.content ?? '')
          : '';
      const forceDisableOpsOnConvergence =
        /\[DUPLICATE_READS_SKIPPED\]|\[CONVERGENCE_REQUIRED\]/.test(lastUserText);

      if (
        rawTplKw.enable_ops === undefined &&
        rawTplKw.enable_da_ops === undefined &&
        rawTplKw.enable_bf_ops === undefined &&
        rawTplKw.ops_mode === undefined &&
        /# The (?:da_ops|bf_ops) protocol|```(?:da_ops|bf_ops)\b/.test(split.system)
      ) {
        rawTplKw.enable_ops = !forceDisableOpsOnConvergence;
        if (forceDisableOpsOnConvergence && rawTplKw.enable_tx === undefined && rawTplKw.code_mode === undefined) {
          rawTplKw.enable_tx = false;
        }
      }
      const inferredOps = Boolean(
        rawTplKw.enable_ops ?? rawTplKw.enable_da_ops ?? rawTplKw.enable_bf_ops ?? (rawTplKw.ops_mode && rawTplKw.ops_mode !== 'none'),
      );
      if (rawTplKw.enable_tx === undefined && rawTplKw.code_mode === undefined && inferredOps) {
        rawTplKw.enable_tx = /Code Mode \(`tx` op/.test(split.system);
      }
      if (
        rawTplKw.enable_engineer === undefined &&
        rawTplKw.engineer_mode === undefined &&
        rawTplKw.enable_next_steps === undefined &&
        (inferredOps || Boolean(rawTplKw.enable_tx ?? rawTplKw.code_mode))
      ) {
        rawTplKw.enable_engineer = /Engineer mode:|Next Steps/.test(split.system);
      }
      if (rawTplKw.enable_thinking === undefined) {
        const effSpec = getModelSpec(modalManager.model);
        if (effSpec?.supportsEnableThinking) {
          if (isEmptyThinkingRecovery(split.messages)) {
            rawTplKw.enable_thinking = false;
          } else if (reasoningEffort) {
            const effLow = reasoningEffort.trim().toLowerCase();
            rawTplKw.enable_thinking = effLow !== 'minimal' && effLow !== 'none';
          }
        }
      }
      const chatTemplateKwargs = Object.keys(rawTplKw).length > 0 ? rawTplKw : undefined;

      const wantStream = Boolean(body.stream);
      const includeUsage = body.stream_options?.include_usage !== false;
      const completionId = `chatcmpl-${crypto.randomBytes(12).toString('hex')}`;
      const created = Math.floor(Date.now() / 1000);
      const servedModel = body.model || modelAlias || modalManager.model;

      const ac = new AbortController();
      req.on('close', () => {
        if (!res.writableEnded) ac.abort();
      });

      const adapter = modalManager.asProviderAdapter();
      const useBridgeBoost =
        effBridgeAgentic === 'boost' &&
        !forceDisableOpsOnConvergence &&
        !isEmptyThinkingRecovery(split.messages);

      if (useBridgeBoost) {
        try {
          const { runBoostedTurn } = await import('../harness/boost.js');
          const { Sandbox } = await import('../harness/sandbox.js');
          const verifySandbox =
            workspaceCwd && fs.existsSync(workspaceCwd) ? new Sandbox({ cwd: workspaceCwd }) : null;
          const boostOut = await runBoostedTurn({
            adapter,
            model: modalManager.model || servedModel || '',
            system: split.system,
            messages: split.messages,
            cowBeams: bridgeCowBeams,
            maxTokens: Number(maxTokens) || 0,
            baseTemperature: typeof temperature === 'number' && Number.isFinite(temperature) ? temperature : null,
            baseReasoningEffort: reasoningEffort || null,
            verifyCtx: {
              ...(verifySandbox ? { sandbox: verifySandbox } : {}),
              codeMode: Boolean(rawTplKw.enable_tx ?? true),
              priorMessages: split.messages,
              platform: process.platform,
              strictPayloads: true,
            },
            maxTrunks: Number(body.boost_trunks) || boostTrunks || 4,
            leavesPerTrunk: Number(body.boost_leaves) || boostLeaves || 4,
            baseChatTemplateKwargs: chatTemplateKwargs || {},
            enableSynthArbiter: Boolean(body.boost_synth ?? boostSynth),
            hwTelemetry: modalManager.lastHw || null,
            signal: ac.signal,
            onProgress: typeof onBoostProgress === 'function' ? onBoostProgress : undefined,
          });
          bridgeCowBeams = boostOut.clusterReport?.cowBeams || [];
          const usage = {
            prompt_tokens: 0,
            completion_tokens: boostOut.totalOutTokens || 0,
            total_tokens: boostOut.totalOutTokens || 0,
          };
          if (!wantStream) {
            return sendJson(res, 200, {
              id: completionId,
              object: 'chat.completion',
              created,
              model: servedModel,
              choices: [
                {
                  index: 0,
                  message: {
                    role: 'assistant',
                    content: boostOut.text,
                    ...(boostOut.thinking ? { reasoning_content: boostOut.thinking } : {}),
                  },
                  finish_reason: 'stop',
                },
              ],
              usage,
            });
          }
          res.writeHead(200, {
            'content-type': 'text/event-stream; charset=utf-8',
            'cache-control': 'no-cache, no-transform',
            connection: 'keep-alive',
            'x-accel-buffering': 'no',
          });
          const writeBoostChunk = (payload) => {
            if (!res.writableEnded) res.write(`data: ${JSON.stringify(payload)}\n\n`);
          };
          writeBoostChunk({
            id: completionId,
            object: 'chat.completion.chunk',
            created,
            model: servedModel,
            choices: [{ index: 0, delta: { role: 'assistant' }, finish_reason: null }],
          });
          if (boostOut.thinking) {
            writeBoostChunk({
              id: completionId,
              object: 'chat.completion.chunk',
              created,
              model: servedModel,
              choices: [{ index: 0, delta: { reasoning_content: boostOut.thinking }, finish_reason: null }],
            });
          }
          if (boostOut.text) {
            writeBoostChunk({
              id: completionId,
              object: 'chat.completion.chunk',
              created,
              model: servedModel,
              choices: [{ index: 0, delta: { content: boostOut.text }, finish_reason: null }],
            });
          }
          writeBoostChunk({
            id: completionId,
            object: 'chat.completion.chunk',
            created,
            model: servedModel,
            choices: [{ index: 0, delta: {}, finish_reason: 'stop' }],
          });
          if (includeUsage) {
            writeBoostChunk({
              id: completionId,
              object: 'chat.completion.chunk',
              created,
              model: servedModel,
              choices: [],
              usage,
            });
          }
          if (!res.writableEnded) {
            res.write('data: [DONE]\n\n');
            res.end();
          }
          return;
        } catch (err) {
          return sendJson(res, 502, {
            error: { message: err?.message || String(err), type: 'upstream_error' },
          });
        }
      }

      if (!wantStream) {
        try {
          let text = '';
          let reasoning = '';
          let usage = { prompt_tokens: 0, completion_tokens: 0, total_tokens: 0 };
          let finishReason = 'stop';
          for await (const ev of adapter.send({
            system: split.system,
            messages: split.messages,
            signal: ac.signal,
            maxTokens,
            temperature,
            reasoningEffort,
            chatTemplateKwargs,
          })) {
            if (ev.t === 'thinking') reasoning += ev.delta || '';
            else if (ev.t === 'text') text += ev.delta || '';
            else if (ev.t === 'usage') {
              const p = ev.in || 0;
              const c = ev.out || 0;
              usage = { prompt_tokens: p, completion_tokens: c, total_tokens: p + c };
            } else if (ev.t === 'stop') {
              finishReason = ev.reason === 'max_tokens' ? 'length' : 'stop';
            }
          }
          return sendJson(res, 200, {
            id: completionId,
            object: 'chat.completion',
            created,
            model: servedModel,
            choices: [
              {
                index: 0,
                message: {
                  role: 'assistant',
                  content: text,
                  ...(reasoning ? { reasoning_content: reasoning } : {}),
                },
                finish_reason: finishReason,
              },
            ],
            usage,
          });
        } catch (err) {
          return sendJson(res, 502, {
            error: { message: err?.message || String(err), type: 'upstream_error' },
          });
        }
      }

      res.writeHead(200, {
        'content-type': 'text/event-stream; charset=utf-8',
        'cache-control': 'no-cache, no-transform',
        connection: 'keep-alive',
        'x-accel-buffering': 'no',
      });

      const writeChunk = (payload) => {
        if (!res.writableEnded) {
          res.write(`data: ${JSON.stringify(payload)}\n\n`);
        }
      };

      writeChunk({
        id: completionId,
        object: 'chat.completion.chunk',
        created,
        model: servedModel,
        choices: [{ index: 0, delta: { role: 'assistant' }, finish_reason: null }],
      });

      let lastUsage = null;
      let sentFinish = false;

      try {
        for await (const ev of adapter.send({
          system: split.system,
          messages: split.messages,
          signal: ac.signal,
          maxTokens,
          temperature,
          reasoningEffort,
          chatTemplateKwargs,
        })) {
          if (ev.t === 'thinking' && ev.delta) {
            writeChunk({
              id: completionId,
              object: 'chat.completion.chunk',
              created,
              model: servedModel,
              choices: [{ index: 0, delta: { reasoning_content: ev.delta }, finish_reason: null }],
            });
          } else if (ev.t === 'text' && ev.delta) {
            writeChunk({
              id: completionId,
              object: 'chat.completion.chunk',
              created,
              model: servedModel,
              choices: [{ index: 0, delta: { content: ev.delta }, finish_reason: null }],
            });
          } else if (ev.t === 'usage') {
            const p = ev.in || 0;
            const c = ev.out || 0;
            lastUsage = { prompt_tokens: p, completion_tokens: c, total_tokens: p + c };
          } else if (ev.t === 'stop') {
            sentFinish = true;
            writeChunk({
              id: completionId,
              object: 'chat.completion.chunk',
              created,
              model: servedModel,
              choices: [
                {
                  index: 0,
                  delta: {},
                  finish_reason: ev.reason === 'max_tokens' ? 'length' : 'stop',
                },
              ],
            });
          }
        }

        if (!sentFinish) {
          writeChunk({
            id: completionId,
            object: 'chat.completion.chunk',
            created,
            model: servedModel,
            choices: [{ index: 0, delta: {}, finish_reason: 'stop' }],
          });
        }
        if (includeUsage && lastUsage) {
          writeChunk({
            id: completionId,
            object: 'chat.completion.chunk',
            created,
            model: servedModel,
            choices: [],
            usage: lastUsage,
          });
        }
        if (!res.writableEnded) {
          res.write('data: [DONE]\n\n');
          res.end();
        }
      } catch (err) {
        if (!ac.signal.aborted && !res.writableEnded) {
          writeChunk({
            error: { message: err?.message || String(err), type: 'upstream_error' },
          });
          res.end();
        }
      }
      return;
    }

    return sendJson(res, 404, {
      error: { message: `Unknown route: ${req.method} ${pathname}`, type: 'invalid_request_error' },
    });
  });

  await new Promise((resolve, reject) => {
    server.once('error', reject);
    server.listen(port, host, resolve);
  });

  const addr = server.address();
  const actualPort = typeof addr === 'object' && addr ? addr.port : port;
  const connectHost = host === '0.0.0.0' || host === '::' ? '127.0.0.1' : host;

  return {
    server,
    host,
    port: actualPort,
    baseURL: `http://${connectHost}:${actualPort}/v1`,
    apiKey: requiredKey || 'baffle-local',
    close() {
      server.closeAllConnections?.();
      return new Promise((resolve) => server.close(() => resolve()));
    },
  };
}