/**
 * Multi-Mode Tab Completion for Baffle TUI (`src/ui/complete.js`).
 *
 * Ported from `davai/src/ui/complete.js` and extended for Baffle's security sentinels:
 *   - `/command` & subcommand completion (grounded to `SLASH_COMMANDS`)
 *   - `@path/to/file` workspace file completion inside natural-language prompts
 *   - `@vault:<slug>` stored vault handle completion (without revealing secret values!)
 *   - Shell mode (`$` / `sh <cmd>`) `$PATH` executable, `git`/`npm`/`baffle` subcommand,
 *     `package.json` script, and sandbox filesystem path completion.
 */
import fs from 'node:fs';
import path from 'node:path';
import {
  COMMAND_WRAPPERS,
  TOOL_SUBCOMMANDS,
  getPathCommands,
  readPackageScripts,
  resolveShellBaseDir,
} from './shell-env.js';

export const SLASH_COMMANDS = [
  { cmd: '/help', desc: 'command reference' },
  { cmd: '/exit', desc: 'wipe RAM keys, kill GPU & exit' },
  { cmd: '/quit', desc: 'wipe RAM keys, kill GPU & exit' },
  { cmd: '/clear', desc: 'drop in-memory conversation context' },
  { cmd: '/name', desc: 'name session & TUI/GUI tab as baffle-<name>', subs: ['clear'] },
  { cmd: '/rename', desc: 'alias for /name session tab title', subs: ['clear'] },
  { cmd: '/title', desc: 'alias for /name session tab title', subs: ['clear'] },
  { cmd: '/history', desc: 'recent prompts across sessions' },
  { cmd: '/replay', desc: 're-run a prompt from /history' },
  { cmd: '/context', desc: 'interactive context manager & paste inspector', subs: ['pane', 'drop-pastes'] },
  { cmd: '/compact', desc: 'manual context compaction trigger' },
  { cmd: '/tps', desc: 'interactive TTFT, tok/s & context trend pane', subs: ['pane', 'table'] },
  { cmd: '/vllm', desc: 'live Modal vLLM monitor: tok/s, TTFT, spec acceptance, params & logs', subs: ['pane', 'engine', 'spec', 'params', 'logs'] },
  { cmd: '/image', desc: 'attach an image file or clipboard screenshot (Gemini & Muse Glimmer 1.5)' },
  { cmd: '/video', desc: 'attach a local video file (Gemini & Muse Glimmer 1.5)' },
  { cmd: '/youtube', desc: 'attach a YouTube video URL [minutes] (Gemini & Muse Glimmer 1.5)' },
  { cmd: '/artifacts', desc: 'inspect, copy or save fenced code artifacts' },
  { cmd: '/copy', desc: 'copy artifact #N (or latest) to clipboard' },
  { cmd: '/save', desc: 'save artifact #N to a sandbox path' },
  { cmd: '/think', desc: 'set live <think> token budget or toggle visibility', subs: ['off', '512', '1k', '2k', '4k', '8k', '16k', '32k', 'auto', 'show', 'hide'] },
  { cmd: '/budget', desc: 'set thinking & max output token budgets', subs: ['off', '512', '1k', '2k', '4k', '8k', '16k', '32k', 'auto'] },
  { cmd: '/act', desc: 'cut active <think> phase & act immediately from KV cache' },
  { cmd: '/nudge', desc: 'nudge the model to act or continue (works mid-turn or when idle)' },
  { cmd: '/web', desc: 'Agent Web GUI URL, clipboard copy & ephemeral key rotation', subs: ['status', 'copy', 'open', 'rotate', 'start', 'stop'] },
  { cmd: '/sessions', desc: 'list recent sentinel-redacted sessions' },
  { cmd: '/stream', desc: 'read back Turn-N streamed <think> reasoning' },
  { cmd: '/breadcrumbs', desc: 'flight-recorder phase & stall/lag breadcrumbs for this session' },
  { cmd: '/keys', desc: 'configure provider API keys', subs: ['anthropic', 'openrouter', 'gemini', 'openai', 'grok'] },
  { cmd: '/env', desc: 'switch ~/.baffle/.env.<profile>' },
  { cmd: '/config', desc: 'inspect resolved config & posture' },
  { cmd: '/yolo', desc: 'toggle auto-approve on irreversible ops', subs: ['on', 'off'] },
  { cmd: '/doctor', desc: 'environment & security posture check' },
  { cmd: '/status', desc: 'session, vault, router, SIP, Modal & P2P state' },
  { cmd: '/audit', desc: 'verify SHA-256 receipt hash chain' },
  { cmd: '/vault', desc: 'Argon2id secret vault (screen-redacted unlock/set & origin bind)', subs: ['unlock', 'set', 'bind', 'list', 'lock', 'wipe'] },
  {
    cmd: '/2fa',
    desc: 'offline iPhone Pocket TOTP, Acoustic 2FA chirp & voip.ms SMS codes',
    subs: ['setup', 'add', 'code', 'verify', 'sms', 'remove', 'disable', 'help'],
  },
  { cmd: '/totp', desc: 'alias for /2fa authenticator', subs: ['setup', 'add', 'code', 'verify', 'sms', 'remove'] },
  { cmd: '/obfuscate', desc: 'sentinel redaction level', subs: ['off', 'pii', 'full-ast', 'term'] },
  { cmd: '/tx', desc: 'Code Mode JS REPL & toggle', subs: ['on', 'off', 'status', 'state', '--state', '--clear-state', '--prompt'] },
  { cmd: '/repl', desc: 'open Code Mode tx REPL pane', subs: ['on', 'off', 'state', '--clear-state'] },
  { cmd: '/agentic', desc: 'solo (B=1), Multi-Trunk KV-Forest boost (16..128), or shard Map-Reduce', subs: ['solo', 'boost', 'shard', 'tiles', 'status'] },
  { cmd: '/shard', desc: 'ZDR multi-provider turn rotation', subs: ['on', 'off'] },
  { cmd: '/sovereign', desc: 'hard-block 3rd-party clouds', subs: ['on', 'off'] },
  { cmd: '/chaff', desc: 'synthetic decoy queries per turn', subs: ['0', '1', '2', '3', '4'] },
  {
    cmd: '/canary',
    desc: 'Anti-ARTEX & crypto wallet traps, Pi cluster & replay',
    subs: ['status', 'personas', 'plant', 'test', 'tarpit', 'sessions', 'replay', 'cluster', 'unlock'],
  },
  { cmd: '/model', desc: 'switch model, pair, effort, or teardown', subs: ['pair', 'unpair', 'effort', 'teardown'] },
  { cmd: '/modal', desc: 'ephemeral E2EE Modal GPU cluster', subs: ['spawn', 'up', 'status', 'logs', 'bench', 'hf-token', 'spec', 'engine', 'kill', 'down', 'teardown'] },
  { cmd: '/forge', desc: 'sovereign LoRA SFT/cDPO & eval', subs: ['profiles', 'dataset', 'cache', 'inspect', 'train', 'resume', 'merge', 'studio', 'jobs', 'diag', 'ctl', 'eval'] },
  {
    cmd: '/sip',
    desc: 'adversarial SIP shield, cell forwarder & thread UI',
    subs: [
      'pane', 'check', 'setup', 'forward', 'screen', 'notify', 'book', 'books',
      'threads', 'log', 'attach', 'simulate', 'hardening', 'asterisk', 'listen',
      'call', 'say', 'dtmf', 'takeover', 'hangup', 'status',
    ],
  },
  { cmd: '/maneuver', desc: 'Standing-Mandate anti-friction maneuvers', subs: ['list', 'run', 'runs'] },
  { cmd: '/mail', desc: 'catch-all statutory email & deadlines', subs: ['status', 'dns', 'poll', 'complaint'] },
  { cmd: '/rendezvous', desc: 'speakerphone cell-call -> P2P SRTP link', subs: ['init', 'join', 'verify-sas', 'status', 'close'] },
  {
    cmd: '/journal',
    desc: 'Walking Journal -> :overwhelm -> Top-3 laser printer & iPhone Walk app',
    subs: ['status', 'distill', 'check', 'print', 'printers', 'pocket'],
  },
  { cmd: '/walk', desc: 'alias for /journal Walking Journal', subs: ['status', 'distill', 'check', 'print', 'pocket'] },
  { cmd: '/overwhelm', desc: '1-2 sentence :overwhelm condenser & mode toggle', subs: ['on', 'off', 'status'] },
  { cmd: '/sync', desc: 'air-gap iPhone Pocket & Fountain-QR sync', subs: ['pickup', 'dropoff', 'fountain', 'ingest', 'pocket', 'dsss-tx', 'css-tx', 'dsss-rx', 'css-rx'] },
  { cmd: '/modem', desc: 'encrypted AFSK/BPSK/QPSK/DSSS/CSS modem', subs: ['devices', 'test', 'send'] },
];

export function knownSlashCommandNames() {
  return SLASH_COMMANDS.map((c) => c.cmd);
}

/**
 * Backward-compatible slash command completion (preserved for `ux-paste-history.test.js` & direct callers).
 */
export function completeSlashCommand(value, cursor, commands = SLASH_COMMANDS) {
  if (!value.startsWith('/')) return null;
  const typed = value.slice(0, cursor);
  const spaceIdx = typed.indexOf(' ');

  if (spaceIdx === -1) {
    const matches = commands.filter((c) => c.cmd.startsWith(typed));
    if (matches.length === 0) return null;
    if (matches.length === 1) {
      const insert = matches[0].cmd + ' ';
      return { value: insert + value.slice(cursor), cursor: insert.length };
    }
    return {
      value,
      cursor,
      replaceRange: [0, cursor],
      items: matches.map((c) => ({ label: c.cmd, insert: c.cmd + ' ', desc: c.desc })),
    };
  }

  const cmdPart = typed.slice(0, spaceIdx);
  const subPrefix = typed.slice(spaceIdx + 1);
  if (subPrefix.includes(' ')) return null;
  const cmd = commands.find((c) => c.cmd === cmdPart);
  if (!cmd || !cmd.subs) return null;

  const matches = cmd.subs.filter((s) => s.startsWith(subPrefix));
  if (matches.length === 0) return null;
  if (matches.length === 1) {
    const insert = matches[0] + ' ';
    const newValue = value.slice(0, spaceIdx + 1) + insert + value.slice(cursor);
    return { value: newValue, cursor: spaceIdx + 1 + insert.length };
  }
  return {
    value,
    cursor,
    replaceRange: [spaceIdx + 1, cursor],
    items: matches.map((s) => ({ label: s, insert: s + ' ', desc: `${cmd.cmd} subcommand` })),
  };
}

/**
 * Full context-aware completion across composer, shell mode, `sh <cmd>`, `/save <path>`,
 * `@vault:<slug>`, and `@path/to/file`.
 */
export function completeInput(value, cursor, session = {}, opts = {}) {
  const { shellMode = false, mode = 'composer', cwd } = opts;

  if (mode === 'path') {
    const partial = value.slice(0, cursor);
    const res = completePathCandidates(partial, session?.sandbox, { cwd, trailingSpace: false });
    return res ? buildResult(value, [0, cursor], res) : null;
  }

  if (mode === 'shell' || shellMode) {
    return completeShellInput(value, cursor, session, { cwd });
  }

  if (value.startsWith('$ ') && cursor >= 2) {
    const sub = completeShellInput(value.slice(2), cursor - 2, session, { cwd });
    if (!sub) return null;
    const [rs, re] = sub.replaceRange || [0, cursor - 2];
    return {
      ...sub,
      value: '$ ' + sub.value,
      cursor: sub.cursor + 2,
      replaceRange: [rs + 2, re + 2],
    };
  }

  if (value.startsWith('sh ') && cursor >= 3) {
    const sub = completeShellInput(value.slice(3), cursor - 3, session, { cwd });
    if (!sub) return null;
    const [rs, re] = sub.replaceRange || [0, cursor - 3];
    return {
      ...sub,
      value: 'sh ' + sub.value,
      cursor: sub.cursor + 3,
      replaceRange: [rs + 3, re + 3],
    };
  }

  const before = value.slice(0, cursor);

  // `/save <n> <path>`, `/image <path>`, or `/video <path>` filesystem completion
  if (/^\/(?:save|image|video)\s+/i.test(before)) {
    const tailMatch = before.match(/(\S*)$/);
    const partial = tailMatch ? tailMatch[1] : '';
    const tokenStart = cursor - partial.length;
    const isSaveIndex = /^\/save\s+/i.test(before) && /^\d+$/.test(partial);
    if (!isSaveIndex) {
      const res = completePathCandidates(partial, session?.sandbox, { cwd, trailingSpace: false });
      if (res) return buildResult(value, [tokenStart, cursor], res);
    }
  }

  if (before.startsWith('/')) {
    return completeSlashCommand(value, cursor);
  }

  // `@vault:<slug>` or `@path/to/file` token right before cursor
  const at = before.lastIndexOf('@');
  if (at >= 0 && (at === 0 || /\s/.test(before[at - 1])) && !/\s/.test(before.slice(at + 1))) {
    const partial = before.slice(at + 1);

    // `@vault:` completion from unlocked vault slug list
    if ('vault:'.startsWith(partial.toLowerCase()) || partial.toLowerCase().startsWith('vault:')) {
      const slugs = typeof session?.vault?.list === 'function' ? session.vault.list() : [];
      const slugPrefix = partial.toLowerCase().startsWith('vault:') ? partial.slice(6).toLowerCase() : '';
      const vaultItems = slugs
        .filter((sl) => sl.toLowerCase().startsWith(slugPrefix))
        .map((sl) => ({ label: `vault:${sl}`, insert: `vault:${sl} `, desc: 'vault handle' }));
      if (vaultItems.length) {
        return buildResult(value, [at + 1, cursor], { items: vaultItems });
      }
    }

    const res = completePathCandidates(partial, session?.sandbox, { cwd, trailingSpace: false });
    if (!res) return null;
    return buildResult(value, [at + 1, cursor], res);
  }

  return null;
}

export function completeShellInput(value, cursor, session = {}, opts = {}) {
  const before = value.slice(0, cursor);
  const seg = parseShellSegment(before);
  const { words, partial, tokenStart, quote } = seg;

  if (!quote && partial.startsWith('-') && partial.includes('=')) {
    const eq = partial.indexOf('=');
    const valPart = partial.slice(eq + 1);
    const valStart = tokenStart + eq + 1;
    const res = completePathCandidates(valPart, session?.sandbox, {
      cwd: opts.cwd,
      trailingSpace: true,
      quote: '',
    });
    return res ? buildResult(value, [valStart, cursor], res) : null;
  }

  let cmdIdx = 0;
  while (cmdIdx < words.length) {
    const w = words[cmdIdx];
    if (/^[A-Za-z_][A-Za-z0-9_]*=/.test(w)) {
      cmdIdx++;
      continue;
    }
    if (COMMAND_WRAPPERS.has(w)) {
      cmdIdx++;
      while (cmdIdx < words.length && words[cmdIdx].startsWith('-')) cmdIdx++;
      continue;
    }
    break;
  }

  const inCommandPos = cmdIdx >= words.length;
  const looksLikePath =
    partial.includes('/') || partial.includes('\\') || partial.startsWith('.');

  if (inCommandPos && !looksLikePath) {
    if (!partial) return null;
    const { commands } = getPathCommands();
    const cmdMatches = commands
      .filter((c) => c.toLowerCase().startsWith(partial.toLowerCase()))
      .map((c) => ({ label: c, insert: `${c} ` }));
    const pathRes = completePathCandidates(partial, session?.sandbox, {
      cwd: opts.cwd,
      trailingSpace: true,
      quote,
    });
    const seen = new Set(cmdMatches.map((m) => m.label));
    const merged = [
      ...cmdMatches,
      ...(pathRes?.items || []).filter((it) => !seen.has(it.label)),
    ];
    if (!merged.length) return null;
    return buildResult(value, [tokenStart, cursor], { items: merged });
  }

  const baseCmd = !inCommandPos
    ? path.basename(words[cmdIdx]).replace(/\.(exe|cmd|bat|ps1)$/i, '').toLowerCase()
    : '';
  const argWords = !inCommandPos ? words.slice(cmdIdx + 1) : [];

  if (
    !looksLikePath &&
    !quote &&
    (baseCmd === 'npm' || baseCmd === 'pnpm' || baseCmd === 'yarn') &&
    argWords.length === 1 &&
    argWords[0] === 'run'
  ) {
    const scripts = readPackageScripts({ sandbox: session?.sandbox, cwd: opts.cwd });
    const scriptHits = scripts.filter((s) => s.toLowerCase().startsWith(partial.toLowerCase()));
    if (scriptHits.length) {
      return buildWordResult(value, [tokenStart, cursor], scriptHits);
    }
  }

  if (!looksLikePath && !quote && argWords.length === 0 && TOOL_SUBCOMMANDS[baseCmd]) {
    const subs = TOOL_SUBCOMMANDS[baseCmd].filter((s) =>
      s.toLowerCase().startsWith(partial.toLowerCase()),
    );
    if (subs.length) {
      return buildWordResult(value, [tokenStart, cursor], subs);
    }
  }

  const pathRes = completePathCandidates(partial, session?.sandbox, {
    cwd: opts.cwd,
    trailingSpace: true,
    quote,
  });
  if (!pathRes) return null;
  return buildResult(value, [tokenStart, cursor], pathRes);
}

function parseShellSegment(before) {
  let segStart = 0;
  let quote = '';
  for (let i = 0; i < before.length; i++) {
    const ch = before[i];
    if (quote === "'") {
      if (ch === "'") quote = '';
      continue;
    }
    if (quote === '"') {
      if (ch === '\\' && i + 1 < before.length) {
        i++;
        continue;
      }
      if (ch === '"') quote = '';
      continue;
    }
    if (ch === '\\' && i + 1 < before.length) {
      i++;
      continue;
    }
    if (ch === "'" || ch === '"') {
      quote = ch;
      continue;
    }
    if (ch === '|' || ch === ';' || ch === '&' || ch === '(' || ch === '\n') {
      segStart = i + 1;
    }
  }

  const seg = before.slice(segStart);
  const words = [];
  let i = 0;
  let cur = '';
  let curStart = segStart;
  let inTok = false;
  let tokQuote = '';

  while (i < seg.length) {
    const ch = seg[i];
    if (tokQuote) {
      if (ch === '\\' && tokQuote === '"' && i + 1 < seg.length) {
        cur += seg[i + 1];
        i += 2;
        continue;
      }
      if (ch === tokQuote) {
        tokQuote = '';
        i++;
        continue;
      }
      cur += ch;
      i++;
      continue;
    }
    if (/\s/.test(ch)) {
      if (inTok) {
        words.push(cur);
        cur = '';
        inTok = false;
      }
      i++;
      curStart = segStart + i;
      continue;
    }
    if (!inTok) {
      inTok = true;
      curStart = segStart + i;
    }
    if (ch === "'" || ch === '"') {
      tokQuote = ch;
      i++;
      continue;
    }
    if (ch === '\\' && i + 1 < seg.length) {
      cur += seg[i + 1];
      i += 2;
      continue;
    }
    cur += ch;
    i++;
  }

  if (inTok) {
    return {
      words,
      partial: cur,
      tokenStart: tokQuote ? curStart + 1 : curStart,
      quote: tokQuote,
    };
  }
  return { words, partial: '', tokenStart: before.length, quote: '' };
}

function completePathCandidates(partial, sandbox, { cwd, trailingSpace = false, quote = '' } = {}) {
  const useBackslash = partial.includes('\\') && !partial.includes('/');
  const normalized = partial.replace(/\\/g, '/');
  const hasSlash = normalized.includes('/');
  const dirPart = hasSlash ? normalized.slice(0, normalized.lastIndexOf('/')) : '';
  const basePart = hasSlash ? normalized.slice(normalized.lastIndexOf('/') + 1) : normalized;

  const baseDir = resolveShellBaseDir(sandbox, cwd);
  const targetDir = dirPart ? path.resolve(baseDir, dirPart) : baseDir;

  let dirAbs;
  if (typeof sandbox?.resolveForRead === 'function') {
    try {
      dirAbs = sandbox.resolveForRead(targetDir, { allowIgnored: true });
    } catch {
      return null;
    }
  } else if (sandbox && Object.keys(sandbox).length === 0) {
    return null;
  } else {
    dirAbs = targetDir;
  }

  let entries;
  try {
    entries = fs.readdirSync(dirAbs, { withFileTypes: true });
  } catch {
    return null;
  }

  const showDotfiles = basePart.startsWith('.');
  const isIgnored =
    typeof sandbox?.isIgnored === 'function' ? (abs) => sandbox.isIgnored(abs) : () => false;

  const matched = entries
    .filter((e) => (showDotfiles ? true : !e.name.startsWith('.')))
    .filter((e) => e.name.toLowerCase().startsWith(basePart.toLowerCase()))
    .filter((e) => !isIgnored(path.join(dirAbs, e.name)))
    .sort((a, b) => {
      if (a.isDirectory() !== b.isDirectory()) return a.isDirectory() ? -1 : 1;
      return a.name.localeCompare(b.name);
    });

  if (!matched.length) return null;

  const sep = useBackslash ? '\\' : '/';
  const rawPrefix = dirPart ? `${useBackslash ? dirPart.replace(/\//g, '\\') : dirPart}${sep}` : '';

  const items = matched.map((e) => {
    const isDir = e.isDirectory();
    const label = e.name + (isDir ? '/' : '');
    let formattedName = e.name;
    if (!quote && trailingSpace && /\s/.test(formattedName)) {
      formattedName =
        process.platform === 'win32'
          ? `"${formattedName}"`
          : formattedName.replace(/ /g, '\\ ');
    }
    const fullPath = rawPrefix + formattedName + (isDir ? sep : '');
    const suffix = isDir ? '' : quote ? `${quote} ` : trailingSpace ? ' ' : '';
    return {
      label,
      insert: fullPath + suffix,
      rawPath: rawPrefix + e.name + (isDir ? sep : ''),
    };
  });

  return { items };
}

function buildWordResult(value, range, words) {
  const items = words.map((w) => ({ label: w, insert: `${w} ` }));
  return buildResult(value, range, { items });
}

function buildResult(value, [start, end], { items }) {
  if (!items.length) return null;
  const head = value.slice(0, start);
  const tail = value.slice(end);
  const current = value.slice(start, end);

  if (items.length === 1) {
    const ins =
      tail.startsWith(' ') && items[0].insert.endsWith(' ')
        ? items[0].insert.slice(0, -1)
        : items[0].insert;
    const next = head + ins;
    return {
      value: next + tail,
      cursor: next.length,
      items,
      replaceRange: [start, end],
    };
  }

  const rawTargets = items.map((it) => it.rawPath ?? it.label);
  const common = longestCommonPrefix(rawTargets);
  const nextToken = common.length > current.length ? common : current;
  const next = head + nextToken;

  return {
    value: next + tail,
    cursor: next.length,
    hint: formatHint(items.map((it) => it.label)),
    items,
    replaceRange: [start, end],
  };
}

function formatHint(labels, max = 12) {
  return labels.slice(0, max).join('  ') + (labels.length > max ? '  …' : '');
}

function longestCommonPrefix(strings) {
  if (!strings.length) return '';
  let prefix = strings[0];
  for (const s of strings.slice(1)) {
    while (!s.toLowerCase().startsWith(prefix.toLowerCase())) {
      prefix = prefix.slice(0, -1);
      if (!prefix) return '';
    }
  }
  return prefix;
}