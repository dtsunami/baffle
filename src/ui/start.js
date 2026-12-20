/**
 * Lazy Ink TUI Launcher, Bracketed-Paste/SGR-Mouse Terminal Mode Manager & Crash Recorder (`src/ui/start.js`).
 */
import { EventEmitter } from 'node:events';
import { createBaffleSession } from '../session/bootstrap.js';
import { writeClipboard } from '../context/artifacts.js';
import { glyphs } from './theme.js';

export async function startBaffleTui(opts = {}) {
  const [{ default: React }, { render }, { App }] = await Promise.all([
    import('react'),
    import('ink'),
    import('./App.js'),
  ]);

  const session = await createBaffleSession(opts);
  session.webEvents = new EventEmitter();
  if (opts.lora) session.modalManager.activeLora = opts.lora;
  if (opts.maxModelLen) session.modalManager.configuredMaxModelLen = opts.maxModelLen;

  let urlCopied = false;
  if (opts.monitorSrv) {
    session.monitorSrv = opts.monitorSrv;
    session.monitorUrl = opts.monitorSrv.agentUrl || opts.monitorSrv.url;
    session.monitorAuthUrl = opts.monitorSrv.agentAuthUrl || session.monitorUrl;
    opts.monitorSrv.attachSession(session);
    if (opts.copyWebUrl) {
      try {
        await writeClipboard(session.monitorAuthUrl);
        urlCopied = true;
      } catch {
        /* clipboard helper optional */
      }
    }
  }

  const headerRoute = opts.modalGpu
    ? `modal-e2ee(${(opts.modalGpu === 'auto' ? session.modalManager.gpuConfig.gpu : opts.modalGpu).toLowerCase()})/${session.modalManager.model}${session.modalManager.activeLora ? `+${session.modalManager.activeLora}` : ''}`
    : `${session.router.name}/${session.router.model}`;

  const writeOscTabTitle = (title) => {
    if (process.stdout.isTTY) {
      const safeTitle = String(title || 'baffle').replace(/[\x00-\x1f\x7f]/g, '');
      process.stdout.write(`\x1b]0;${safeTitle}\x07`);
    }
  };
  writeOscTabTitle(session.tabTitle);
  const unsubTabTitle = session.onNameChange?.(({ tabTitle }) => writeOscTabTitle(tabTitle));

  process.stdout.write(
    `\n  \x1b[36mbaffle\x1b[0m  \x1b[2mephemeral security repl · ${process.platform}/${process.arch}\x1b[0m` +
      (session.name ? `  \x1b[36m${glyphs.bullet} ${session.tabTitle}\x1b[0m` : '') +
      (session.cfg?.codeMode ? `  \x1b[35m${glyphs.bullet} code mode (tx)\x1b[0m` : '') +
      `\n  \x1b[2mrouter    ${glyphs.arrow} ${headerRoute} · obfuscate=${session.sanitizer.level}\x1b[0m\n` +
      `  \x1b[2mworkspace ${glyphs.arrow} ${session.sandbox.writeRoot}\x1b[0m\n` +
      (session.monitorAuthUrl
        ? `  \x1b[36mweb gui   ${glyphs.arrow} ${session.monitorAuthUrl}\x1b[0m\x1b[2m${urlCopied ? ' · copied to clipboard' : ' · /web copy | /web rotate'}\x1b[0m\n`
        : '') +
      (session.resumed
        ? `  \x1b[32mresumed   ${glyphs.arrow} ${session.resumed.id} (${session.resumed.turns} turns, ${session.resumed.hydratedSymbols} hydrated @sym tokens)\x1b[0m\n`
        : '') +
      `  \x1b[2m/help · /name <tab> · Ctrl+G $sh · Ctrl+X tx · Ctrl+T tps · Ctrl+K context · Ctrl+A artifacts · Alt+↑/↓ think\x1b[0m\n\n`,
  );

  // Enable DECSET 2004 bracketed paste so multi-line pastes frame cleanly in `\x1b[200~ … \x1b[201~`.
  if (process.stdout.isTTY) {
    process.stdout.write('\x1b[?2004h');
  }

  const resetTerminalModes = () => {
    if (process.stdout.isTTY) {
      process.stdout.write('\x1b[?2004l\x1b[?1000l\x1b[?1006l');
    }
  };

  const instance = render(
    React.createElement(App, {
      session,
      initialInput: opts.input || '',
      modalAutoSpawn: opts.modalGpu || null,
    }),
    { exitOnCtrlC: false },
  );

  const cleanSignal = async (sig) => {
    resetTerminalModes();
    await session.teardown(`signal:${sig}`);
    instance.unmount();
    process.exit(0);
  };

  const onUncaught = async (err) => {
    resetTerminalModes();
    session.audit?.append?.('session.crash', { kind: 'uncaughtException', message: err?.message });
    await session.teardown('crash').catch(() => {});
    process.stderr.write(`\n[baffle crash — session ${session.id}]\n${err?.stack || err}\n`);
    process.exit(1);
  };

  const onUnhandledRejection = (reason) => {
    const msg = reason instanceof Error ? reason.message : String(reason);
    session.audit?.append?.('session.unhandledRejection', { message: msg });
  };

  process.on('SIGINT', cleanSignal);
  process.on('SIGTERM', cleanSignal);
  process.on('SIGHUP', cleanSignal);
  process.on('uncaughtException', onUncaught);
  process.on('unhandledRejection', onUnhandledRejection);

  try {
    await instance.waitUntilExit();
  } finally {
    unsubTabTitle?.();
    resetTerminalModes();
    process.off('SIGINT', cleanSignal);
    process.off('SIGTERM', cleanSignal);
    process.off('SIGHUP', cleanSignal);
    process.off('uncaughtException', onUncaught);
    process.off('unhandledRejection', onUnhandledRejection);
    await session.teardown('tui-exit');
  }

  const s = session.agent.stats;
  process.stdout.write(
    `\n[baffle exited cleanly — ${s.turns} turns · ${s.ops} ops · RAM keys wiped · session ${session.id}]\n`,
  );
  return 0;
}