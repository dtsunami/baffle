import http from 'node:http';
import { describe, it, expect, afterEach } from 'vitest';
import OpenAI from 'openai';
import { ModalEphemeralManager } from '../src/baffle/modal_ephemeral.js';
import { startOpenAiBridge } from '../src/server/openai_bridge.js';
import {
  generateX25519Keypair,
  openSealed,
  aeadEncrypt,
} from '../src/vault/secretbox.js';

/**
 * Spin up an in-process simulated E2EE Modal FastAPI worker speaking the exact
 * `SealedBox` + `XChaCha20-Poly1305` (`baffle-stream-seq:<n>`) wire protocol.
 */
async function startSimulatedE2eeWorker({ customEvents = null } = {}) {
  const kp = await generateX25519Keypair();
  let lastRequest = null;

  const srv = http.createServer((req, res) => {
    let raw = '';
    req.on('data', (c) => (raw += c));
    req.on('end', async () => {
      const body = JSON.parse(raw);
      const pt = await openSealed(body, kp.publicKey, kp.privateKey);
      const inner = JSON.parse(pt.toString('utf8'));
      lastRequest = inner;

      if (req.url === '/e2ee/heartbeat' || req.url === '/e2ee/shutdown') {
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(JSON.stringify({ ok: true }));
        return;
      }

      if (req.url === '/e2ee/chat/stream') {
        const replyKey = Buffer.from(inner.replyKey, 'base64');
        res.writeHead(200, { 'content-type': 'application/x-ndjson' });
        const events = customEvents || [
          { t: 'thinking', delta: 'Checking workspace files...', itlMs: 4.1 },
          { t: 'text', delta: 'Ready on Modal E2EE!', itlMs: 3.8 },
          { t: 'usage', in: 42, out: 12 },
          { t: 'stop', reason: 'end_turn' },
        ];
        for (let seq = 0; seq < events.length; seq++) {
          const enc = await aeadEncrypt(
            Buffer.from(JSON.stringify(events[seq]), 'utf8'),
            replyKey,
            `baffle-stream-seq:${seq}`,
          );
          res.write(JSON.stringify({ seq, ...enc }) + '\n');
        }
        res.end();
      }
    });
  });

  await new Promise((resolve) => srv.listen(0, '127.0.0.1', resolve));
  const port = srv.address().port;
  return {
    url: `http://127.0.0.1:${port}`,
    pubkeyBase64: Buffer.from(kp.publicKey).toString('base64'),
    getLastRequest: () => lastRequest,
    close: () => {
      srv.closeAllConnections?.();
      return new Promise((resolve) => srv.close(resolve));
    },
  };
}

describe('baffle OpenAI-compatible E2EE bridge', () => {
  const cleanups = [];
  afterEach(async () => {
    while (cleanups.length) {
      await cleanups.pop()();
    }
  });

  it('streams reasoning_content, content, finish_reason, and usage to OpenAI SDK clients (davai)', async () => {
    const worker = await startSimulatedE2eeWorker();
    cleanups.push(() => worker.close());

    const mgr = new ModalEphemeralManager({ defaultModel: 'inkling-2-mini', defaultGpu: '1xb200' });
    mgr.attachEndpoint({
      url: worker.url,
      pubkeyBase64: worker.pubkeyBase64,
      model: 'inkling-2-mini',
      gpu: '1xb200',
    });
    mgr.activeLora = 'inkling2_26b_bf_ops_v2';

    const bridge = await startOpenAiBridge({
      modalManager: mgr,
      host: '127.0.0.1',
      port: 0,
      modelAlias: 'inkling-2-mini',
    });
    cleanups.push(() => bridge.close());

    // 1. Verify /v1/models returns OpenRouter-compatible metadata for davai's refineModel()
    const modelsRes = await fetch(`${bridge.baseURL}/models`);
    expect(modelsRes.status).toBe(200);
    const modelsBody = await modelsRes.json();
    expect(modelsBody.data.map((m) => m.id)).toContain('inkling-2-mini');
    expect(modelsBody.data[0].pricing).toEqual({ prompt: '0', completion: '0' });
    expect(modelsBody.data[0].context_length).toBeGreaterThan(0);

    // 2. Verify streaming via the official `openai` SDK (exact path davai's createOpenAI uses)
    const client = new OpenAI({ apiKey: bridge.apiKey, baseURL: bridge.baseURL });
    const stream = await client.chat.completions.create({
      model: 'inkling-2-mini',
      messages: [
        { role: 'system', content: '# The da_ops protocol\n## Code Mode (`tx` op — enabled)' },
        { role: 'user', content: 'Say hi' },
      ],
      reasoning_effort: 'high',
      temperature: 0.15,
      max_completion_tokens: 1024,
      stream: true,
      stream_options: { include_usage: true },
    });

    let reasoning = '';
    let content = '';
    let finish = null;
    let usage = null;
    for await (const chunk of stream) {
      if (chunk.usage) usage = chunk.usage;
      const choice = chunk.choices?.[0];
      if (!choice) continue;
      if (choice.delta?.reasoning_content) reasoning += choice.delta.reasoning_content;
      if (choice.delta?.content) content += choice.delta.content;
      if (choice.finish_reason) finish = choice.finish_reason;
    }

    expect(reasoning).toBe('Checking workspace files...');
    expect(content).toBe('Ready on Modal E2EE!');
    expect(finish).toBe('stop');
    expect(usage).toMatchObject({ prompt_tokens: 42, completion_tokens: 12, total_tokens: 54 });
    expect(worker.getLastRequest().reasoning_effort).toBe('high');
    expect(worker.getLastRequest().temperature).toBe(0.15);

    // 3. Verify non-streaming completion mode too
    const nonStream = await client.chat.completions.create({
      model: 'inkling-2-mini',
      messages: [{ role: 'user', content: 'Ping' }],
      stream: false,
    });
    expect(nonStream.choices[0].message.content).toBe('Ready on Modal E2EE!');
    expect(nonStream.choices[0].message.reasoning_content).toBe('Checking workspace files...');
  });

  it('refuses non-loopback bind without an explicit apiKey', async () => {
    const mgr = new ModalEphemeralManager();
    await expect(
      startOpenAiBridge({ modalManager: mgr, host: '0.0.0.0', port: 0 }),
    ).rejects.toThrow(/non-loopback/);
  });

  it('runServeCli --help documents single-terminal Ink davai linking and --headless flag', async () => {
    const { runServeCli } = await import('../bin/baffle.js');
    let out = '';
    const code = await runServeCli(['--help'], {
      stdout: { write: (s) => (out += s) },
      stderr: { write: () => {} },
    });
    expect(code).toBe(0);
    expect(out).toContain('SAME terminal');
    expect(out).toContain('--headless');
    expect(out).toContain('--davai');
  });
});