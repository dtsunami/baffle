/**
 * Headless `--print` & `--json` Runner (`src/headless.js`).
 */
import { createBaffleSession } from './session/bootstrap.js';

export async function runBaffleHeadless(input, opts = {}) {
  const session = await createBaffleSession(opts);
  if (opts.lora) session.modalManager.activeLora = opts.lora;
  if (opts.maxModelLen) session.modalManager.configuredMaxModelLen = opts.maxModelLen;
  if (opts.monitorSrv) opts.monitorSrv.attachSession(session);
  const { agent, sanitizer } = session;

  const emitJson = (obj) => {
    if (opts.json) process.stdout.write(JSON.stringify(obj) + '\n');
  };

  let failed = false;

  agent.on('thinking', (delta) => {
    emitJson({ type: 'thinking', delta });
  });
  agent.on('text', (delta) => {
    emitJson({ type: 'text', delta });
    if (!opts.json) {
      process.stdout.write(sanitizer.hydrate(delta, { includeVault: false }));
    }
  });
  agent.on('usage', (u) => {
    emitJson({ type: 'usage', ...u });
  });
  agent.on('turn-end', () => {
    if (!opts.json) process.stdout.write('\n');
  });
  agent.on('ops-parsed', (ops) => {
    emitJson({ type: 'ops', ops });
  });
  agent.on('ops-result', (outcome) => {
    emitJson({ type: 'ops-result', status: outcome.status, errors: outcome.errors });
  });
  agent.on('tx-queued', (ev) => {
    emitJson({ type: 'tx-queued', ...ev });
  });
  agent.on('tx-applied', (ev) => {
    emitJson({ type: 'tx-applied', ...ev });
  });
  agent.on('approval-request', ({ op, respond }) => {
    if (opts.yes || session.cfg.yolo) {
      respond({ allow: true });
    } else {
      respond({ allow: false, reason: 'headless mode without --yes' });
    }
  });
  agent.on('error', (err) => {
    failed = true;
    emitJson({ type: 'error', ...err });
    if (!opts.json) process.stderr.write(`error: ${err.message}\n`);
  });

  const onSig = async (sig) => {
    await session.teardown(`signal:${sig}`);
    process.exit(130);
  };
  process.once('SIGINT', onSig);
  process.once('SIGTERM', onSig);

  try {
    if (opts.modalGpu) {
      await session.modalManager.spawn({
        gpu: opts.modalGpu === 'auto' ? undefined : opts.modalGpu,
        lora: opts.lora,
      });
    }
    await agent.run(input);
  } finally {
    process.off('SIGINT', onSig);
    process.off('SIGTERM', onSig);
    await session.teardown(failed ? 'error' : 'headless-done');
  }

  emitJson({ type: 'done', session: session.id, stats: agent.stats });
  return failed ? 1 : 0;
}