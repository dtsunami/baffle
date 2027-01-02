/**
 * Walking Journal (`walk.wav` -> `:overwhelm` -> Top-3 Laser Printer) & `:overwhelm` Slash Commands
 * (`src/ui/commands/walking_journal.js`).
 *
 * Commands:
 *   - `/overwhelm [on|off|status|<text>]` : toggle 1-2 sentence `:overwhelm` mode or condense `<text>`
 *   - `/journal` (alias `/walk`)          :
 *       `/journal [status]`               : render active `today.md` Top-3 ANSI card
 *       `/journal distill <audio|text> [--print] [--printer <name>]`
 *       `/journal check <1|2|3|top-1|sec-1>` : toggle checkbox (enforces Top-3 table-stakes lock!)
 *       `/journal print [--dry-run] [--printer <name>]`
 *       `/journal printers`               : list local/LAN laser printers
 *       `/journal pocket [--auto-print] [--printer <name>]` : open iPhone Walking Journal PWA + QR
 */
import fs from 'node:fs';
import path from 'node:path';
import {
  normalizeJournalPlan,
  toggleJournalTask,
  formatJournalMarkdown,
  formatJournalAnsiCard,
  renderPrintableJournalHtml,
} from '../../baffle/walking_journal.js';
import {
  transcribeWalkingAudio,
  distillWalkingJournal,
  runOverwhelmCondenser,
  listSystemPrinters,
  saveAndPrintJournal,
} from '../../channels/journal/printer.js';
import { startPocketServer } from '../../server/pocket_server.js';

function resolveJournalStorePath(session) {
  return path.join(session.cfg.home, 'journal_today.json');
}

function loadActivePlan(session) {
  if (session.walkingJournalPlan) return normalizeJournalPlan(session.walkingJournalPlan);
  const storePath = resolveJournalStorePath(session);
  if (fs.existsSync(storePath)) {
    try {
      const loaded = normalizeJournalPlan(JSON.parse(fs.readFileSync(storePath, 'utf8')));
      session.walkingJournalPlan = loaded;
      return loaded;
    } catch {
      /* ignore corrupt cache */
    }
  }
  return null;
}

function persistActivePlan(session, plan) {
  const norm = normalizeJournalPlan(plan);
  session.walkingJournalPlan = norm;
  try {
    fs.mkdirSync(session.cfg.home, { recursive: true });
    fs.writeFileSync(resolveJournalStorePath(session), JSON.stringify(norm, null, 2) + '\n', 'utf8');
  } catch {
    /* non-fatal */
  }
  const cwdToday = path.join(session.sandbox.writeRoot, 'today.md');
  const homeToday = path.join(session.cfg.home, 'today.md');
  try {
    if (fs.existsSync(cwdToday)) {
      fs.writeFileSync(cwdToday, formatJournalMarkdown(norm), 'utf8');
    }
    fs.writeFileSync(homeToday, formatJournalMarkdown(norm), 'utf8');
    fs.writeFileSync(
      path.join(session.cfg.home, 'today-print.html'),
      renderPrintableJournalHtml(norm, { autoPrint: false }),
      'utf8',
    );
  } catch {
    /* non-fatal */
  }
  return norm;
}

export async function handleWalkingJournalCommand(cmdLower, rest, argStr, deps) {
  const { session, push, openFountainPane } = deps;

  if (cmdLower === '/overwhelm') {
    const sub = (rest[0] || '').toLowerCase();
    if (!sub || sub === 'status') {
      const on = Boolean(session.cfg?.overwhelm);
      push({
        role: 'system',
        text: `:overwhelm mode is ${on ? 'ON (replies capped to 1-2 sentences)' : 'OFF'}. Toggle with \`/overwhelm on|off\` or condense text with \`/overwhelm <text>\`.`,
      });
      return true;
    }
    if (sub === 'on' || sub === 'off') {
      const enabled = sub === 'on';
      const st = session.agent.setOverwhelmMode(enabled);
      push({
        role: 'system',
        text: `✓ :overwhelm mode ${enabled ? 'ENABLED (1-2 sentence max replies)' : 'DISABLED'}${st.staged ? ' (staged for next turn)' : ''}.`,
      });
      return true;
    }
    const res = await runOverwhelmCondenser(argStr, {
      router: session.router,
      sanitizer: session.sanitizer,
    });
    push({
      role: 'system',
      text: `[:overwhelm · ${res.source}]\n${res.summary}`,
    });
    return true;
  }

  if (cmdLower !== '/journal' && cmdLower !== '/walk') return false;

  const sub = (rest[0] || 'status').toLowerCase();

  if (sub === 'status' || sub === 'show' || sub === 'today') {
    const plan = loadActivePlan(session);
    if (!plan) {
      push({
        role: 'system',
        text:
          'No active Walking Journal yet today.\n' +
          '  · Record on iPhone : `/journal pocket [--auto-print]`\n' +
          '  · Distill audio/txt: `/journal distill <walk.wav |rambling notes...> [--print]`',
      });
      return true;
    }
    push({
      role: 'system',
      text: `${formatJournalAnsiCard(plan)}\n  Check off: \`/journal check 1|2|3\` · Print sheet: \`/journal print\``,
    });
    return true;
  }

  if (sub === 'printers') {
    const list = listSystemPrinters();
    push({
      role: 'system',
      text: list.length
        ? `Detected Printers (${list.length}):\n  · ${list.join('\n  · ')}`
        : 'No OS printers reported (check Windows Printers & Scanners or CUPS `lpstat -p`).',
    });
    return true;
  }

  if (sub === 'check' || sub === 'toggle' || sub === 'done') {
    const plan = loadActivePlan(session);
    if (!plan) {
      push({ role: 'error', text: 'No active Walking Journal — run `/journal distill ...` or `/journal pocket` first.' });
      return true;
    }
    const rawTarget = String(rest[1] || '').trim();
    if (!rawTarget) {
      push({ role: 'error', text: 'Usage: `/journal check <1|2|3|top-1|sec-1>`' });
      return true;
    }
    const itemId = /^[123]$/.test(rawTarget) ? `top-${rawTarget}` : rawTarget;
    const toggled = toggleJournalTask(plan, itemId);
    if (!toggled.ok) {
      push({ role: 'error', text: `🔒 ${toggled.reason}` });
      return true;
    }
    const saved = persistActivePlan(session, toggled.plan);
    push({
      role: 'system',
      text: formatJournalAnsiCard(saved),
    });
    return true;
  }

  if (sub === 'distill') {
    let wantPrint = false;
    let dryRun = false;
    let printer = '';
    const tokens = [];
    for (let i = 1; i < rest.length; i++) {
      const a = rest[i];
      if (a === '--print') wantPrint = true;
      else if (a === '--dry-run') dryRun = true;
      else if (a === '--printer' && rest[i + 1]) printer = rest[++i];
      else tokens.push(a);
    }
    const target = tokens.join(' ').trim();
    if (!target) {
      push({
        role: 'error',
        text: 'Usage: `/journal distill <walk.wav | morning ramble text> [--print] [--printer <name>]`',
      });
      return true;
    }

    let transcript = target;
    let sttNote = '';
    const maybeFile = (() => {
      try {
        const p = session.sandbox.resolveForRead(target.replace(/^["']|["']$/g, ''));
        return fs.existsSync(p) && fs.statSync(p).isFile() ? p : null;
      } catch {
        return null;
      }
    })();

    if (maybeFile) {
      if (/\.(wav|mp3|m4a|mp4|webm|ogg|aac|flac)$/i.test(maybeFile)) {
        const stt = await transcribeWalkingAudio(fs.readFileSync(maybeFile), {
          mimeType: path.extname(maybeFile),
          sanitizer: session.sanitizer,
          sovereignOnly: Boolean(session.cfg?.sovereignOnly),
          sttCloudOptIn: Boolean(session.cfg?.sttCloudOptIn),
          openaiApiKey: session.cfg?.keys?.openai || '',
        });
        transcript = stt.transcript;
        sttNote = ` (STT: ${stt.sttBackend})`;
      } else {
        transcript = fs.readFileSync(maybeFile, 'utf8');
      }
    }

    const plan = await distillWalkingJournal(transcript, {
      router: session.router,
      sanitizer: session.sanitizer,
    });
    const saved = persistActivePlan(session, plan);
    const outTodayMd = path.join(session.sandbox.writeRoot, 'today.md');
    fs.writeFileSync(outTodayMd, formatJournalMarkdown(saved), 'utf8');

    let printMsg = `Saved \`today.md\` · Router: ${saved.source}${sttNote}`;
    if (wantPrint || dryRun) {
      const pr = saveAndPrintJournal(saved, {
        markdownPath: outTodayMd,
        htmlPath: path.join(session.cfg.home, 'today-print.html'),
        printer: printer || undefined,
        dryRun,
        sanitizer: session.sanitizer,
        hydrateForPaper: Boolean(session.vault?.unlocked),
      });
      printMsg += pr.printed
        ? ` · 🖨 Printed to ${pr.printer}`
        : pr.dryRun
          ? ` · Dry-run sheet staged (${pr.htmlPath})`
          : ` · ⚠ ${pr.error}`;
    }

    push({
      role: 'system',
      text: `${formatJournalAnsiCard(saved)}\n  ${printMsg}`,
    });
    return true;
  }

  if (sub === 'print') {
    const plan = loadActivePlan(session);
    if (!plan) {
      push({ role: 'error', text: 'No active Walking Journal to print — run `/journal distill ...` first.' });
      return true;
    }
    const dryRun = rest.includes('--dry-run');
    const pIdx = rest.indexOf('--printer');
    const printer = pIdx !== -1 && rest[pIdx + 1] ? rest[pIdx + 1] : '';
    const pr = saveAndPrintJournal(plan, {
      markdownPath: path.join(session.sandbox.writeRoot, 'today.md'),
      htmlPath: path.join(session.cfg.home, 'today-print.html'),
      printer: printer || undefined,
      dryRun,
      sanitizer: session.sanitizer,
      hydrateForPaper: Boolean(session.vault?.unlocked),
    });
    if (!pr.ok) {
      push({ role: 'error', text: `✗ ${pr.error}` });
      return true;
    }
    push({
      role: 'system',
      text: pr.dryRun
        ? `✓ Staged printable Top-3 sheet (dry-run) -> ${pr.htmlPath}`
        : `🖨 Spooled Top-3 Walking Journal sheet to printer "${pr.printer}"!`,
    });
    return true;
  }

  if (sub === 'pocket' || sub === 'iphone' || sub === 'ios') {
    const autoPrint = rest.includes('--auto-print') || rest.includes('--print');
    const pIdx = rest.indexOf('--printer');
    const printer = pIdx !== -1 && rest[pIdx + 1] ? rest[pIdx + 1] : '';
    const openServer =
      deps.startPocketServer ||
      ((opts = {}) =>
        startPocketServer({
          smsInbox: session.smsInbox || null,
          phoneUnlock: session.phoneUnlock || null,
          session,
          autoPrint,
          printer,
          ...opts,
        }));
    const srv = await openServer();
    const walkUrl = `${srv.httpsUrl}/?mode=walk`;
    const { renderDualQrPair } = await import('../../channels/modem/fountain_qr.js');
    const dualQr = renderDualQrPair(
      { title: '[1] iPhone Walking Journal (HTTPS)', subtitle: walkUrl, data: walkUrl },
      { title: `[2] Install iOS CA (${srv.rigName || 'HTTP .crt'})`, subtitle: srv.caUrl, data: srv.caUrl },
      { quiet: 3, invertForDarkTerminal: !openFountainPane, columns: (process.stdout.columns || 100) - 6 },
    );

    const offPlan = srv.onJournalPlan?.(({ plan, printed, printer: usedPrinter }) => {
      persistActivePlan(session, plan);
      push({
        role: 'system',
        text:
          `📱 Received Morning Walk from iPhone (${plan.source})${printed ? ` · 🖨 Auto-printed on ${usedPrinter}` : ''}!\n` +
          formatJournalAnsiCard(plan),
      });
    });

    if (openFountainPane) {
      openFountainPane({
        title: `iPhone Walking Journal & Top-3 Laser Bridge (${session.router.name}/${session.router.model}${autoPrint ? ' · AUTO-PRINT ON' : ''})`,
        subtitle: `Scan [1] on iPhone -> Share -> Add to Home Screen. Walk outside & record; distills via Local/Modal LLM & prints on return!`,
        dualQr,
        awaitClient: false,
        srv,
        stream: null,
        onCleanup: () => {
          offPlan?.();
          return srv.close();
        },
      });
    } else {
      push({
        role: 'system',
        text:
          `iPhone Walking Journal Bridge active (${session.router.name}/${session.router.model}${autoPrint ? ' · AUTO-PRINT ON' : ''}):\n` +
          `  Open on iPhone : ${walkUrl}\n` +
          `  iOS Root CA    : ${srv.caUrl}\n${dualQr}`,
      });
    }
    return true;
  }

  push({
    role: 'error',
    text: 'Usage: `/journal [status | distill <audio|text> [--print] | check <1|2|3> | print [--dry-run] | printers | pocket [--auto-print]]`',
  });
  return true;
}