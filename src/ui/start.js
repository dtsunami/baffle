/**
 * Lazy Ink TUI Launcher & Ephemeral Signal Cleanup (`src/ui/start.js`).
 */
import { createBaffleSession } from '../session/bootstrap.js';

export async function startBaffleTui(opts = {}) {
  const [{ default: React }, { render }, { App }] = await Promise.all([
    import('react'),
    import('ink'),
    import('./App.js'),
  ]);

  const session = await createBaffleSession(opts);
  if (opts.lora) session.modalManager.activeLora = opts.lora;
  if (opts.maxModelLen) session.modalManager.configuredMaxModelLen = opts.maxModelLen;
  if (opts.monitorSrv) {
    opts.monitorSrv.attachSession(session);
    session.agent.on('turn-start', (info) => opts.monitorSrv.broadcast({ event: 'agent_turn_start', ...info }));
    session.agent.on('ops-parsed', (ops) => opts.monitorSrv.broadcast({ event: 'agent_ops', count: ops.length }));
    session.agent.on('usage', (u) => opts.monitorSrv.broadcast({ event: 'agent_usage', ...u }));
  }

  const headerRoute = opts.modalGpu
    ? `modal-e2ee(${(opts.modalGpu === 'auto' ? session.modalManager.gpuConfig.gpu : opts.modalGpu).toLowerCase()})/${session.modalManager.model}${session.modalManager.activeLora ? `+${session.modalManager.activeLora}` : ''}`
    : `${session.router.name}/${session.router.model}`;

  process.stdout.write(
    `\n  \x1b[36mbaffle\x1b[0m  \x1b[2mephemeral security repl · ${process.platform}/${process.arch}\x1b[0m\n` +
      `  \x1b[2mrouter → ${headerRoute} · obfuscate=${session.sanitizer.level}\x1b[0m\n` +
      `  \x1b[2mworkspace → ${session.sandbox.writeRoot}\x1b[0m\n` +
      (session.resumed
        ? `  \x1b[32mresumed ${session.resumed.id} (${session.resumed.turns} turns, ${session.resumed.hydratedSymbols} hydrated @sym tokens)\x1b[0m\n`
        : '') +
      `  \x1b[2m/help · /vault unlock · /sip setup · /rendezvous · /sync fountain · /sync pocket\x1b[0m\n\n`,
  );

  const instance = render(
    React.createElement(App, {
      session,
      initialInput: opts.input || '',
      modalAutoSpawn: opts.modalGpu || null,
    }),
    { exitOnCtrlC: false },
  );

  const cleanSignal = async (sig) => {
    await session.teardown(`signal:${sig}`);
    instance.unmount();
    process.exit(0);
  };

  process.on('SIGINT', cleanSignal);
  process.on('SIGTERM', cleanSignal);
  process.on('SIGHUP', cleanSignal);

  try {
    await instance.waitUntilExit();
  } finally {
    process.off('SIGINT', cleanSignal);
    process.off('SIGTERM', cleanSignal);
    process.off('SIGHUP', cleanSignal);
    await session.teardown('tui-exit');
  }

  process.stdout.write(
    `\n[baffle exited cleanly — RAM keys wiped · SIP unregistered · session ${session.id}]\n`,
  );
  return 0;
}