/**
 * `baffle` Interactive Ink REPL App (`src/ui/App.js`).
 *
 * OpenRouter-equivalent live streaming UX across ALL providers AND `modal-e2ee(4xh100|4xb200)`:
 *   - Live Thinking / Reasoning Stream Box (`💭 thinking…`, auto-collapsing to summary line on turn end)
 *   - Live Token Streaming + Real-Time `TTFT` & `tok/s` Telemetry
 *   - Live Sentinel Hydration (`@sym:*` hydrated locally for operator; `@vault:*` never shown)
 *   - Irreversible Op Approval Gate + Animated Luby-Transform Fountain-QR Pane
 */
import React, { useState, useEffect, useCallback, useRef } from 'react';
import { Box, Text, Static, useApp, useInput } from 'ink';
import Spinner from 'ink-spinner';
import { handleSlashCommand } from './commands.js';
import { useLineEditor } from './editor.js';
import { FountainQrPane } from './FountainQrPane.js';
import { ForgeTrainPane } from './ForgeTrainPane.js';

const h = React.createElement;
let nextId = 1;

/** Grounded slash command table for tab completion (strictly matches `commands.js` handlers!). */
const SLASH_COMMANDS = [
  { cmd: '/help', desc: 'command reference' },
  { cmd: '/exit', desc: 'wipe RAM keys, kill GPU & exit' },
  { cmd: '/quit', desc: 'wipe RAM keys, kill GPU & exit' },
  { cmd: '/clear', desc: 'drop in-memory conversation context' },
  { cmd: '/history', desc: 'recent prompts across sessions' },
  { cmd: '/replay', desc: 're-run a prompt from /history' },
  { cmd: '/doctor', desc: 'environment & security posture check' },
  { cmd: '/status', desc: 'session, vault, router, SIP, Modal & P2P state' },
  { cmd: '/audit', desc: 'verify SHA-256 receipt hash chain' },
  { cmd: '/vault', desc: 'Argon2id secret vault', subs: ['unlock', 'set', 'list', 'lock', 'wipe'] },
  { cmd: '/obfuscate', desc: 'sentinel redaction level', subs: ['off', 'pii', 'full-ast', 'term'] },
  { cmd: '/shard', desc: 'ZDR multi-provider turn rotation', subs: ['on', 'off'] },
  { cmd: '/sovereign', desc: 'hard-block 3rd-party clouds', subs: ['on', 'off'] },
  { cmd: '/chaff', desc: 'synthetic decoy queries per turn', subs: ['0', '1', '2', '3', '4'] },
  { cmd: '/model', desc: 'switch model, pair, effort, or teardown', subs: ['pair', 'unpair', 'effort', 'teardown'] },
  { cmd: '/modal', desc: 'ephemeral E2EE Modal GPU cluster', subs: ['spawn', 'up', 'status', 'logs', 'bench', 'hf-token', 'kill', 'down', 'teardown'] },
  { cmd: '/forge', desc: 'sovereign LoRA SFT/cDPO & eval', subs: ['profiles', 'dataset', 'cache', 'inspect', 'train', 'resume', 'merge', 'studio', 'jobs', 'diag', 'ctl', 'eval'] },
  { cmd: '/sip', desc: 'ephemeral cross-platform SIP line', subs: ['setup', 'listen', 'call', 'say', 'dtmf', 'takeover', 'hangup', 'status'] },
  { cmd: '/rendezvous', desc: 'speakerphone cell-call -> P2P E2EE link', subs: ['init', 'join', 'status', 'close'] },
  { cmd: '/sync', desc: 'air-gap iPhone Pocket & Fountain-QR sync', subs: ['pickup', 'dropoff', 'fountain', 'pocket', 'dsss-tx', 'css-tx', 'dsss-rx'] },
  { cmd: '/modem', desc: 'encrypted AFSK/BPSK/QPSK/DSSS/CSS modem', subs: ['devices', 'test', 'send'] },
];

/**
 * Tab completion for slash commands and their subcommands.
 * Returns the shape `useLineEditor` expects: null, a single replacement,
 * or a multi-item cycle menu.
 */
export function completeSlashCommand(value, cursor) {
  if (!value.startsWith('/')) return null;
  const typed = value.slice(0, cursor);
  const spaceIdx = typed.indexOf(' ');

  if (spaceIdx === -1) {
    // Top-level command completion.
    const matches = SLASH_COMMANDS.filter((c) => c.cmd.startsWith(typed));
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

  // Subcommand completion.
  const cmdPart = typed.slice(0, spaceIdx);
  const subPrefix = typed.slice(spaceIdx + 1);
  const cmd = SLASH_COMMANDS.find((c) => c.cmd === cmdPart);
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

function ApprovalGate({ request, onRespond }) {
  useInput((input, key) => {
    if (input === 'y' || key.return) onRespond({ allow: true });
    else if (input === 'n' || key.escape) onRespond({ allow: false, reason: 'denied by operator' });
  });

  return h(
    Box,
    { flexDirection: 'column', borderStyle: 'round', borderColor: 'yellow', paddingX: 1, marginTop: 1 },
    h(Text, { bold: true, color: 'yellow' }, `▲ Irreversible Op Approval Required [${request.op.op}]`),
    h(Text, { color: 'white' }, JSON.stringify(request.hydratedPreview || request.op, null, 2)),
    h(Text, { color: 'gray' }, 'Press [y / Enter] to approve · [n / Esc] to deny'),
  );
}

export function App({ session, initialInput, modalAutoSpawn }) {
  const { exit } = useApp();
  const { agent, sanitizer, vault, router, voice, modalManager } = session;

  const [history, setHistory] = useState([]);
  const [liveThinking, setLiveThinking] = useState('');
  const [liveText, setLiveText] = useState('');
  const [busy, setBusy] = useState(false);
  const [approval, setApproval] = useState(null);
  const [fountainState, setFountainState] = useState(null);
  const [forgeController, setForgeController] = useState(null);
  const [modalLogs, setModalLogs] = useState([]);
  const [showModalLogs, setShowModalLogs] = useState(true);
  const [perfSnap, setPerfSnap] = useState({ ttftMs: null, tps: 0 });

  const composerHasTextRef = useRef(false);
  const submitLineRef = useRef(null);

  const pushModalLog = useCallback((rawLine) => {
    const clean = String(rawLine || '')
      .replace(/\x1b\[[0-9;]*[A-Za-z]/g, '')
      .replace(/\r/g, '')
      .trim();
    if (!clean || clean.includes('DeprecationWarning') || clean.includes('WindowsSelectorEventLoopPolicy')) return;
    // Drop decorative Rich traceback box-drawing filler lines (`│   │`, `┌───┐`, `└───┘`) so the
    // actual root-cause Python / vLLM error message is NEVER scrolled off the 8-line overlay!
    if (/^[│┌┐└┘├┤─\s]+$/.test(clean)) return;
    setModalLogs((prev) => [...prev.slice(-15), clean]);
  }, []);
  const [, forceTick] = useState(0);

  const liveRef = useRef('');
  const thinkRef = useRef('');
  const timingRef = useRef({ t0: 0, firstByteAt: 0, streamedChars: 0, lastTps: 0, lastTtft: null });

  const push = useCallback((entry) => {
    setHistory((prev) => [...prev, { id: nextId++, ...entry }]);
  }, []);

  useEffect(() => {
    const onTurnStart = ({ turn, route, model }) => {
      liveRef.current = '';
      thinkRef.current = '';
      timingRef.current = {
        t0: performance.now(),
        firstByteAt: 0,
        streamedChars: 0,
        lastTps: timingRef.current.lastTps,
        lastTtft: timingRef.current.lastTtft,
      };
      setLiveThinking('');
      setLiveText('');
      push({ role: 'dim', text: `── turn ${turn} · ${route}/${model} ──` });
    };

    const recordDeltaPerf = (len) => {
      const now = performance.now();
      const tm = timingRef.current;
      if (!tm.firstByteAt) tm.firstByteAt = now;
      tm.streamedChars += len;
      const genSec = Math.max(0.05, (now - tm.firstByteAt) / 1000);
      const estTokens = tm.streamedChars / 3.8;
      tm.lastTps = estTokens / genSec;
      tm.lastTtft = Math.round(tm.firstByteAt - tm.t0);
      setPerfSnap({ ttftMs: tm.lastTtft, tps: tm.lastTps });
    };

    const onThinking = (delta) => {
      thinkRef.current += delta;
      recordDeltaPerf(delta.length);
      setLiveThinking(thinkRef.current);
    };

    const onText = (delta) => {
      liveRef.current += delta;
      recordDeltaPerf(delta.length);
      setLiveText(liveRef.current);
    };

    const onUsage = (u) => {
      const tm = timingRef.current;
      if (u.out && tm.firstByteAt) {
        const genSec = Math.max(0.05, (performance.now() - tm.firstByteAt) / 1000);
        tm.lastTps = u.out / genSec;
        setPerfSnap({ ttftMs: tm.lastTtft, tps: tm.lastTps });
      }
    };

    const onTurnEnd = ({ text, thinking }) => {
      liveRef.current = '';
      thinkRef.current = '';
      setLiveThinking('');
      setLiveText('');
      if (thinking && thinking.trim()) {
        const preview = sanitizer
          .hydrate(thinking.trim(), { includeVault: false })
          .split('\n')
          .slice(-4)
          .join('\n  ');
        push({
          role: 'thinking',
          text: `💭 thought (${thinking.length} chars):\n  ${preview}`,
        });
      }
      if (text.trim()) {
        const display = sanitizer.hydrate(text, { includeVault: false });
        push({ role: 'assistant', text: display });
      }
    };

    const onOpsParsed = (ops) => {
      push({
        role: 'op',
        text: ops.map((o) => `  · ${o.op} ${o.path || o.to || o.cmd || o.profile || ''}`).join('\n'),
      });
    };
    const onOpsResult = (outcome) => {
      if (outcome.status !== 'ok') {
        for (const e of outcome.errors || []) {
          push({ role: 'error', text: `  ✗ [${e.index}] ${e.op}: ${e.message}` });
        }
      }
      forceTick((t) => t + 1);
    };
    const onApproval = (req) => setApproval(req);
    const onCompact = ({ evictedCount, freedChars }) =>
      push({
        role: 'dim',
        text: `  ⚡ [auto-compact: evicted ${evictedCount} older op-result payload(s), freed ~${Math.round(freedChars / 3.5).toLocaleString()} tokens]`,
      });
    const onNudge = ({ attempt, reason }) =>
      push({ role: 'dim', text: `  ↻ [nudge #${attempt}: ${reason} — continuing…]` });
    const onRepair = ({ error }) =>
      push({ role: 'dim', text: `  ↻ [protocol repair: ${error} — retrying…]` });
    const onError = ({ message }) => push({ role: 'error', text: `Error: ${message}` });
    const onCancelled = () => {
      liveRef.current = '';
      thinkRef.current = '';
      setLiveThinking('');
      setLiveText('');
      push({ role: 'dim', text: '  [cancelled]' });
    };

    agent.on('turn-start', onTurnStart);
    agent.on('thinking', onThinking);
    agent.on('text', onText);
    agent.on('usage', onUsage);
    agent.on('turn-end', onTurnEnd);
    agent.on('ops-parsed', onOpsParsed);
    agent.on('ops-result', onOpsResult);
    agent.on('approval-request', onApproval);
    agent.on('compact', onCompact);
    agent.on('nudge', onNudge);
    agent.on('repair', onRepair);
    agent.on('error', onError);
    agent.on('cancelled', onCancelled);

    return () => {
      agent.off('turn-start', onTurnStart);
      agent.off('thinking', onThinking);
      agent.off('text', onText);
      agent.off('usage', onUsage);
      agent.off('turn-end', onTurnEnd);
      agent.off('ops-parsed', onOpsParsed);
      agent.off('ops-result', onOpsResult);
      agent.off('approval-request', onApproval);
      agent.off('compact', onCompact);
      agent.off('nudge', onNudge);
      agent.off('repair', onRepair);
      agent.off('error', onError);
      agent.off('cancelled', onCancelled);
    };
  }, [agent, push, sanitizer]);

  useInput((ch, key) => {
    if (key.ctrl && ch === 'l' && !approval && !fountainState && !forgeController) {
      setShowModalLogs((v) => !v);
    }
    if (key.ctrl && ch === 'c' && !forgeController) {
      if (busy) {
        agent.cancel();
      } else if (!composerHasTextRef.current) {
        session.teardown('ctrl-c').finally(() => exit());
      }
    }
  });

  const submitLine = useCallback(
    async (line) => {
      const text = line.trim();
      if (!text) return;

      if (text.startsWith('/')) {
        await handleSlashCommand(text, {
          session,
          push,
          pushModalLog,
          toggleModalLogs: () => setShowModalLogs((v) => !v),
          openFountainPane: (st) => setFountainState(st),
          openForgePane: (ctl) => setForgeController(ctl),
          onReplay: (replayText) => submitLineRef.current(replayText),
          exit,
        });
        forceTick((t) => t + 1);
        return;
      }

      // Expand numbered paste placeholders inline and record the prompt to persistent history.
      const { text: expanded, referenced } = session.pastes.expand(text);
      let finalText = expanded;
      for (const p of referenced) {
        finalText = finalText.replace(`[paste#${p.n}]`, p.text);
      }
      // Always sentinel-scrub before writing `~/.baffle/history.jsonl` so zero raw secrets/PII hit disk!
      session.history.add(sanitizer.scrub(text));

      if (busy) {
        agent.steer(finalText);
        push({ role: 'user', text: `[steer] ${sanitizer.scrub(finalText)}` });
        return;
      }

      const scrubbed = sanitizer.scrub(finalText);
      push({
        role: 'user',
        text: scrubbed !== finalText ? `${finalText}\n  ↳ [cloud/log sentinel view]: ${scrubbed}` : finalText,
      });

      setBusy(true);
      try {
        await agent.run(finalText);
      } finally {
        setBusy(false);
        forceTick((t) => t + 1);
      }
    },
    [agent, busy, exit, push, sanitizer, session],
  );
  submitLineRef.current = submitLine;

  const editor = useLineEditor({
    initialHistory: session.history?.all() ?? [],
    isActive: !approval && !fountainState && !forgeController,
    multiline: true,
    enableHistory: true,
    enableSearch: true,
    complete: completeSlashCommand,
    onPaste: (raw, { insert }) => {
      const captured = session.pastes.capture(raw);
      if (captured) {
        insert(captured.placeholder, `paste#${captured.n} stored — expands on submit`);
        return true;
      }
      insert(raw.replace(/[\r\n]+/g, ' ').trimEnd());
      return true;
    },
    onSubmit: (text) => {
      if (!text.trim()) return;
      editor.pushHistory(text);
      editor.setBuffer('', 0);
      submitLine(text);
    },
    onEscape: () => {
      if (busy) agent.cancel();
    },
    onChange: (next) => {
      composerHasTextRef.current = Boolean(next.value.length);
    },
  });

  const ranInit = useRef(false);
  useEffect(() => {
    if (ranInit.current) return;
    ranInit.current = true;
    (async () => {
      if (modalAutoSpawn) {
        const loraSuffix = session.modalManager.activeLora ? ` ${session.modalManager.activeLora}` : '';
        await submitLine(`/modal spawn ${modalAutoSpawn}${loraSuffix ? ` ${session.modalManager.model}${loraSuffix}` : ''}`);
      }
      if (initialInput) {
        await submitLine(initialInput);
      }
    })();
  }, [initialInput, modalAutoSpawn, session.modalManager, submitLine]);

  const vStatus = voice.status();
  const mStatus = modalManager.status();
  const roleColors = {
    user: 'cyan',
    assistant: 'white',
    thinking: 'gray',
    system: 'green',
    op: 'magenta',
    error: 'red',
    info: 'yellow',
    dim: 'gray',
  };

  // Show tail 8 lines of live reasoning stream so huge DeepSeek thought chains stay crisp in TUI
  const thinkingTail = liveThinking
    ? sanitizer
        .hydrate(liveThinking, { includeVault: false })
        .split('\n')
        .slice(-8)
        .join('\n')
    : '';

  return h(
    Box,
    { flexDirection: 'column' },
    h(Static, { items: history }, (item) =>
      h(
        Box,
        { key: item.id, paddingX: 1 },
        h(
          Text,
          { color: roleColors[item.role] || 'white' },
          item.role === 'user' ? `❯ ${item.text}` : item.text,
        ),
      ),
    ),
    thinkingTail
      ? h(
          Box,
          {
            flexDirection: 'column',
            borderStyle: 'single',
            borderColor: 'gray',
            paddingX: 1,
            marginTop: 1,
          },
          h(Text, { color: 'magenta' }, `💭 thinking (${liveThinking.length} chars)…`),
          h(Text, { color: 'gray' }, thinkingTail),
        )
      : null,
    liveText
      ? h(
          Box,
          { paddingX: 1, marginTop: 1 },
          h(Text, { color: 'white' }, sanitizer.hydrate(liveText, { includeVault: false })),
        )
      : null,
    busy && !approval
      ? h(
          Box,
          { paddingX: 1, marginTop: 1 },
          h(
            Text,
            { color: 'cyan' },
            h(Spinner, { type: 'dots' }),
            ` streaming via ${router.name}`,
            perfSnap.tps > 0
              ? ` · ${perfSnap.tps.toFixed(1)} tok/s · TTFT ${perfSnap.ttftMs}ms`
              : '',
            ' (Esc to cancel)…',
          ),
        )
      : null,
    approval
      ? h(ApprovalGate, {
          request: approval,
          onRespond: (decision) => {
            const cb = approval.respond;
            setApproval(null);
            cb(decision);
          },
        })
      : null,
    // Segregated Live Modal Engine Telemetry Overlay (keeps chat scrollback 100% clean; Ctrl+L toggles!)
    showModalLogs && modalLogs.length > 0 && !forgeController
      ? h(
          Box,
          {
            flexDirection: 'column',
            borderStyle: 'round',
            borderColor: mStatus.state === 'ready' ? 'cyan' : mStatus.state === 'spawning' ? 'yellow' : 'red',
            paddingX: 1,
            marginTop: 1,
          },
          h(
            Box,
            { justifyContent: 'space-between' },
            h(
              Text,
              { bold: true, color: mStatus.state === 'ready' ? 'cyan' : mStatus.state === 'spawning' ? 'yellow' : 'red' },
              mStatus.state === 'ready'
                ? `📡 Live Modal Engine Stream · ${mStatus.gpu.toUpperCase()} · ${mStatus.model}${mStatus.lora ? ` [${mStatus.servingMerged ? 'merged:' : 'lora:'}${mStatus.lora}]` : ''}`
                : mStatus.state === 'spawning'
                  ? `⏳ Spawning Modal ${mStatus.gpu.toUpperCase()} · ${mStatus.model}…`
                  : `✗ Modal Worker Stopped (${mStatus.gpu.toUpperCase()}) — Last Container Logs:`,
            ),
            h(Text, { color: 'gray' }, 'Ctrl+L hide/show · /modal logs'),
          ),
          ...modalLogs.slice(mStatus.state === 'ready' ? -4 : -10).map((ln, idx) =>
            h(
              Text,
              { key: idx, color: ln.includes('BAFFLE_VLLM_FATAL') || ln.includes('Error') ? 'red' : 'gray', wrap: 'truncate-end' },
              ln,
            ),
          ),
        )
      : null,
    forgeController
      ? h(ForgeTrainPane, {
          controller: forgeController,
          onClose: () => setForgeController(null),
          onHotSpawn: (adapterName) => {
            const isRipple = String(forgeController.baseModel || '').toLowerCase().includes('ripple');
            const serveGpu = isRipple ? '2xb200' : forgeController.gpu;
            submitLine(`/modal spawn ${serveGpu} ${forgeController.baseModel} ${adapterName}`);
          },
        })
      : null,
    fountainState
      ? h(FountainQrPane, {
          fountainState,
          onClose: () => {
            fountainState.onCleanup?.();
            setFountainState(null);
          },
        })
      : null,
    !approval && !fountainState && !forgeController
      ? h(
          Box,
          { flexDirection: 'column', paddingX: 1, marginTop: 1 },
          h(
            Box,
            {},
            h(Text, { color: busy ? 'yellow' : 'cyan', bold: true }, busy ? 'steer❯ ' : 'baffle❯ '),
            editor.value
              ? h(
                  Text,
                  {},
                  editor.value.slice(0, editor.cursor),
                  h(
                    Text,
                    { inverse: true },
                    editor.value[editor.cursor] || ' ',
                  ),
                  editor.value.slice(editor.cursor + 1),
                )
              : h(Text, { inverse: true }, ' '),
          ),
          editor.search
            ? h(
                Text,
                { color: 'cyan' },
                `bck-i-search: "${editor.search.query}"`
                + (editor.search.matchIndex >= 0 ? '' : ' (no match)')
                + ' · ctrl+r older · tab/→ edit · enter send · esc cancel',
              )
            : null,
          editor.hint ? h(Text, { color: 'gray' }, `  ${editor.hint}`) : null,
          busy && editor.value.trim()
            ? h(Text, { color: 'gray' }, '  enter steers the run in progress')
            : null,
        )
      : null,
    h(
      Box,
      { paddingX: 1, marginTop: 1 },
      h(
        Text,
        { wrap: 'truncate-end' },
        h(Text, { color: vault.unlocked ? 'green' : 'yellow' }, vault.unlocked ? '🔓vault' : '🔒vault'),
        h(Text, { color: 'gray' }, ' · '),
        h(Text, { color: 'cyan' }, `obf:${sanitizer.level}(${sanitizer.symbolCount} @sym)`),
        h(Text, { color: 'gray' }, ' · '),
        h(Text, { color: 'white' }, `${router.name}/${router.model}`),
        router.chaffCount > 0 ? h(Text, { color: 'magenta' }, ` +${router.chaffCount}chaff`) : null,
        mStatus.state === 'ready'
          ? h(Text, { color: 'green' }, ` · modal:${mStatus.gpu.toUpperCase()}[E2EE]`)
          : null,
        vStatus.registered ? h(Text, { color: 'green' }, ' · sip:REG') : null,
        session.p2pSession ? h(Text, { color: 'green' }, ` · P2P[${session.p2pSession.sas}]`) : null,
        perfSnap.tps > 0 ? h(Text, { color: 'cyan' }, ` · ${perfSnap.tps.toFixed(0)} tok/s`) : null,
        h(Text, { color: 'gray' }, ` · ${agent.stats.turns}t ${agent.stats.ops}ops`),
      ),
    ),
  );
}