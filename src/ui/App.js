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
import { Box, Text, Static, useApp, useInput, useStdout } from 'ink';
import Spinner from 'ink-spinner';
import { handleSlashCommand } from './commands.js';
import { useLineEditor } from './editor.js';
import { FountainQrPane } from './FountainQrPane.js';
import { ForgeTrainPane } from './ForgeTrainPane.js';
import {
  ModalFlowPane,
  inferModalPhase,
  extractSubProgress,
  renderProgressBar,
} from './ModalFlowPane.js';
import { TxPane, formatPreviewBlock, truncateInline } from './TxPane.js';
import { SipSwitchboardPane } from './SipSwitchboardPane.js';
import { BoostTilesPane, BoostClusterChoiceGate, reduceBoostGridState } from './BoostTilesPane.js';

const h = React.createElement;
const COMPOSER_RESERVED_CTRL = new Set(['x']);
let nextId = 1;

/** Grounded slash command table for tab completion (strictly matches `commands.js` handlers!). */
const SLASH_COMMANDS = [
  { cmd: '/help', desc: 'command reference' },
  { cmd: '/exit', desc: 'wipe RAM keys, kill GPU & exit' },
  { cmd: '/quit', desc: 'wipe RAM keys, kill GPU & exit' },
  { cmd: '/clear', desc: 'drop in-memory conversation context' },
  { cmd: '/history', desc: 'recent prompts across sessions' },
  { cmd: '/replay', desc: 're-run a prompt from /history' },
  { cmd: '/context', desc: 'token usage breakdown & paste manager', subs: ['drop-pastes'] },
  { cmd: '/compact', desc: 'manual context compaction trigger' },
  { cmd: '/tps', desc: 'per-turn TTFT & tok/s throughput rollup' },
  { cmd: '/sessions', desc: 'list recent sentinel-redacted sessions' },
  { cmd: '/stream', desc: 'read back Turn-N streamed <think> reasoning' },
  { cmd: '/keys', desc: 'configure provider API keys', subs: ['anthropic', 'openrouter', 'gemini', 'openai', 'grok'] },
  { cmd: '/env', desc: 'switch ~/.baffle/.env.<profile>' },
  { cmd: '/config', desc: 'inspect resolved config & posture' },
  { cmd: '/yolo', desc: 'toggle auto-approve on irreversible ops', subs: ['on', 'off'] },
  { cmd: '/doctor', desc: 'environment & security posture check' },
  { cmd: '/status', desc: 'session, vault, router, SIP, Modal & P2P state' },
  { cmd: '/audit', desc: 'verify SHA-256 receipt hash chain' },
  { cmd: '/vault', desc: 'Argon2id secret vault', subs: ['unlock', 'set', 'list', 'lock', 'wipe'] },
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
  { cmd: '/modal', desc: 'ephemeral E2EE Modal GPU cluster', subs: ['spawn', 'up', 'status', 'logs', 'bench', 'hf-token', 'kill', 'down', 'teardown'] },
  { cmd: '/forge', desc: 'sovereign LoRA SFT/cDPO & eval', subs: ['profiles', 'dataset', 'cache', 'inspect', 'train', 'resume', 'merge', 'studio', 'jobs', 'diag', 'ctl', 'eval'] },
  {
    cmd: '/sip',
    desc: 'adversarial SIP shield, cell forwarder & thread UI',
    subs: [
      'pane',
      'check',
      'setup',
      'forward',
      'screen',
      'notify',
      'book',
      'books',
      'threads',
      'log',
      'attach',
      'simulate',
      'hardening',
      'asterisk',
      'listen',
      'call',
      'say',
      'dtmf',
      'takeover',
      'hangup',
      'status',
    ],
  },
  { cmd: '/maneuver', desc: 'Standing-Mandate anti-friction maneuvers', subs: ['list', 'run', 'runs'] },
  { cmd: '/mail', desc: 'catch-all statutory email & deadlines', subs: ['status', 'dns', 'poll', 'complaint'] },
  { cmd: '/rendezvous', desc: 'speakerphone cell-call -> P2P SRTP link', subs: ['init', 'join', 'verify-sas', 'status', 'close'] },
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
  const { stdout } = useStdout();
  const { agent, sanitizer, vault, router, voice, modalManager } = session;

  const [history, setHistory] = useState([]);
  const [liveThinking, setLiveThinking] = useState('');
  const [liveText, setLiveText] = useState('');
  const [busy, setBusy] = useState(false);
  const [approval, setApproval] = useState(null);
  const [boostGrid, setBoostGrid] = useState(null);
  const [boostTilePage, setBoostTilePage] = useState(0);
  const [boostChoiceReq, setBoostChoiceReq] = useState(null);
  const [specPaneOpen, setSpecPaneOpen] = useState(false);
  const [fountainState, setFountainState] = useState(null);
  const [forgeController, setForgeController] = useState(null);
  const [modalFlowStore, setModalFlowStore] = useState(null);
  const [txPaneOpen, setTxPaneOpen] = useState(false);
  const [sipPaneOpen, setSipPaneOpen] = useState(false);
  const [txMode, setTxMode] = useState(false);
  const [modalLogs, setModalLogs] = useState([]);
  const [showModalLogs, setShowModalLogs] = useState(true);
  const [perfSnap, setPerfSnap] = useState({ ttftMs: null, tps: 0 });
  const [specSnap, setSpecSnap] = useState(null);
  const [, setSpawnClockTick] = useState(0);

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

    const onHwTelemetry = (hw) => {
      if (!hw || hw.specAcceptRate == null) return;
      setSpecSnap(hw);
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

    const formatTxSummary = (label, r) => {
      const cols = Math.max(32, (stdout?.columns || 80) - 12);
      const changes = r.changes || [];
      const lines = [
        `  ✓ ${label}: ${changes.length} file(s) changed (${r.opsCount ?? 0} fs ops)${r.note ? ` [${r.note}]` : ''}`,
      ];
      for (const c of changes.slice(0, 6)) {
        const p = sanitizer.hydrate(String(c.path || ''), { includeVault: false });
        lines.push(`      ${truncateInline(p, cols - 20)} ${c.action} (${c.delta >= 0 ? '+' : ''}${c.delta} lines)`);
      }
      if (changes.length > 6) lines.push(`      … +${changes.length - 6} more file(s)`);
      if (r.logs?.length) {
        const logHydrated = sanitizer.hydrate(r.logs.slice(0, 3).join(' | '), { includeVault: false });
        lines.push(`      logs: ${truncateInline(logHydrated, cols - 8)}`);
      }
      if (r.output !== undefined) {
        const outHydrated = sanitizer.hydrate(String(r.output), { includeVault: false });
        const prev = formatPreviewBlock(outHydrated, { maxLines: 4, maxCols: cols - 6 });
        prev.lines.forEach((ln, li) => {
          lines.push(li === 0 ? `      → ${ln}` : `        ${ln}`);
        });
        if (prev.truncated) {
          lines.push(`        … (${prev.totalChars} chars, ${prev.totalLines} lines — /tx for full output)`);
        }
      }
      return lines.join('\n');
    };

    const onOpsParsed = (ops) => {
      push({
        role: 'op',
        text: ops
          .map((o) => {
            if (o.op === 'tx') {
              const first = String(o.description || o.code || '').trim().split(/\r?\n/)[0];
              const label = sanitizer.hydrate(first, { includeVault: false });
              return `  · tx${label ? ` — ${truncateInline(label, 64)}` : ''}`;
            }
            return `  · ${o.op} ${o.path || o.to || o.cmd || o.profile || ''}`;
          })
          .join('\n'),
      });
    };
    const onOpsResult = (outcome) => {
      if (outcome.status === 'ok') {
        for (const r of outcome.results || []) {
          if (r.op === 'tx' && r.ok && r.result) {
            push({ role: 'system', text: formatTxSummary('tx', r.result) });
          }
        }
      } else {
        for (const e of outcome.errors || []) {
          push({ role: 'error', text: `  ✗ [${e.index}] ${e.op}: ${e.message}` });
        }
      }
      forceTick((t) => t + 1);
    };
    const onTxQueued = ({ queued }) => {
      push({
        role: 'info',
        text:
          queued > 1
            ? `  ⏳ tx queued (${queued} waiting) — applied atomically at next turn boundary`
            : '  ⏳ tx queued — applied atomically at next turn boundary',
      });
      forceTick((t) => t + 1);
    };
    const onTxApplied = ({ entries = [], immediate }) => {
      if (!immediate && entries.length) {
        push({
          role: 'info',
          text: `  ⚡ queued operator tx applied at turn boundary (${entries.length})`,
        });
      }
      for (const entry of entries) {
        if (entry.ok) {
          push({ role: 'system', text: formatTxSummary(`tx #${entry.seq}`, entry) });
        } else {
          const msg = sanitizer.hydrate(String(entry.error || 'failed'), { includeVault: false });
          push({ role: 'error', text: `  ✗ tx #${entry.seq} failed (no changes written): ${msg}` });
        }
      }
      forceTick((t) => t + 1);
    };
    const onPromptsApplied = ({ codeMode }) => {
      push({
        role: 'system',
        text: `  ✓ Code Mode (${codeMode ? 'ON' : 'OFF'}) applied at turn boundary — system prompt rebuilt.`,
      });
      forceTick((t) => t + 1);
    };
    const onApproval = (req) => setApproval(req);
    const onBoostProgress = (bev) => {
      if (bev?.type === 'boost-wave-start') setBoostTilePage(0);
      if (bev?.ttftMs != null || bev?.tokPerSec) {
        setPerfSnap((prev) => ({
          ttftMs: bev.ttftMs ?? prev.ttftMs,
          tps: bev.tokPerSec || prev.tps,
        }));
      }
      setBoostGrid((prev) => reduceBoostGridState(prev, bev));
    };
    const onBoostComplete = (info) => {
      setBoostGrid((prev) => (prev ? { ...prev, active: false } : null));
      push({
        role: 'dim',
        text:
          `  🌲 [boost: ${info.validCount}/${info.leaves} verified across ${info.trunks} trunk(s) -> ` +
          `${info.clusters} diff cluster(s), consensus=${(Number(info.consensusRatio || 0) * 100).toFixed(0)}%` +
          `${info.ranSynthArbiter ? ', synth-arbiter=yes' : ''} · ${info.aggregateTokPerSec} tok/s]`,
      });
    };
    const onBoostSelectReq = (req) => setBoostChoiceReq(req);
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
      setBoostGrid(null);
      setBoostChoiceReq(null);
      push({ role: 'dim', text: '  [cancelled]' });
    };

    agent.on('turn-start', onTurnStart);
    agent.on('thinking', onThinking);
    agent.on('text', onText);
    agent.on('usage', onUsage);
    agent.on('turn-end', onTurnEnd);
    agent.on('ops-parsed', onOpsParsed);
    agent.on('ops-result', onOpsResult);
    agent.on('tx-queued', onTxQueued);
    agent.on('tx-applied', onTxApplied);
    agent.on('prompts-applied', onPromptsApplied);
    agent.on('approval-request', onApproval);
    agent.on('boost-progress', onBoostProgress);
    agent.on('boost-complete', onBoostComplete);
    agent.on('boost-select-request', onBoostSelectReq);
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
      agent.off('tx-queued', onTxQueued);
      agent.off('tx-applied', onTxApplied);
      agent.off('prompts-applied', onPromptsApplied);
      agent.off('approval-request', onApproval);
      agent.off('boost-progress', onBoostProgress);
      agent.off('boost-complete', onBoostComplete);
      agent.off('boost-select-request', onBoostSelectReq);
      agent.off('compact', onCompact);
      agent.off('nudge', onNudge);
      agent.off('repair', onRepair);
      agent.off('error', onError);
      agent.off('cancelled', onCancelled);
    };
  }, [agent, push, sanitizer, stdout]);

  useEffect(() => {
    const sb = session.switchboard;
    if (!sb) return undefined;
    const onSbEv = (ev) => {
      if (ev.event === 'sip_notification') {
        push({
          role: 'info',
          text:
            `  🛡️ [SIP Switchboard] ${ev.title}: ${ev.message}` +
            (ev.threadId ? ` (view: \`/sip log ${ev.threadId}\` · attach agent: \`/sip attach ${ev.threadId}\`)` : ''),
        });
      }
    };
    sb.on('event', onSbEv);
    return () => sb.off('event', onSbEv);
  }, [push, session.switchboard]);

  useInput((ch, key) => {
    if (
      key.ctrl &&
      ch === 'l' &&
      !approval &&
      !fountainState &&
      !forgeController &&
      !modalFlowStore &&
      !txPaneOpen &&
      !sipPaneOpen
    ) {
      setShowModalLogs((v) => !v);
    }
    if (boostGrid && busy && !composerHasTextRef.current && (ch === '[' || key.pageUp)) {
      setBoostTilePage((p) => p - 1);
    }
    if (boostGrid && busy && !composerHasTextRef.current && (ch === ']' || key.pageDown)) {
      setBoostTilePage((p) => p + 1);
    }
    if (key.ctrl && ch === 'c' && !forgeController && !modalFlowStore && !txPaneOpen && !sipPaneOpen) {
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

      // Top-level `tx` / `tx <code>`: interactive Code Mode JS REPL (runs now if idle, queues for next boundary if busy!)
      if (text === 'tx' || /^tx[\s\n]/.test(text)) {
        const rawCode = text.slice(2).trim();
        if (!rawCode) {
          setTxPaneOpen(true);
          return;
        }
        const { text: expanded, referenced } = session.pastes.expand(rawCode);
        let finalCode = expanded;
        for (const p of referenced) {
          finalCode = finalCode.replace(`[paste#${p.n}]`, p.text);
        }
        session.history.add(sanitizer.scrub(`tx ${rawCode}`));
        push({ role: 'user', text: `tx ${finalCode}` });
        try {
          agent.runOperatorTx(finalCode);
        } catch (err) {
          push({ role: 'error', text: `tx error: ${err.message}` });
        }
        forceTick((t) => t + 1);
        return;
      }

      if (text.startsWith('/')) {
        await handleSlashCommand(text, {
          session,
          push,
          pushModalLog,
          toggleModalLogs: () => setShowModalLogs((v) => !v),
          openFountainPane: (st) => setFountainState(st),
          openForgePane: (ctl) => setForgeController(ctl),
          openModalFlowPane: (st) => setModalFlowStore(st),
          closeModalFlowPane: () => setModalFlowStore(null),
          openTxPane: () => setTxPaneOpen(true),
          openSipPane: () => setSipPaneOpen(true),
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
    isActive:
      !approval &&
      !boostChoiceReq &&
      !fountainState &&
      !forgeController &&
      !modalFlowStore &&
      !txPaneOpen &&
      !sipPaneOpen,
    multiline: true,
    enableHistory: true,
    enableSearch: true,
    reservedCtrl: COMPOSER_RESERVED_CTRL,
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
      if (txMode && !text.startsWith('/') && text !== 'tx' && !/^tx[\s\n]/.test(text)) {
        submitLine(`tx ${text}`);
        return;
      }
      submitLine(text);
    },
    onEffect: (effect) => {
      if (effect.type === 'ctrl' && effect.key === 'x') {
        setTxMode((m) => !m);
      }
    },
    onEscape: () => {
      if (busy) agent.cancel();
      else if (specPaneOpen) setSpecPaneOpen(false);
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
        const effGpu = modalAutoSpawn === 'auto' ? session.modalManager.gpuConfig.gpu : modalAutoSpawn;
        const loraSuffix = session.modalManager.activeLora ? ` ${session.modalManager.activeLora}` : '';
        await submitLine(`/modal spawn ${effGpu}${loraSuffix ? ` ${session.modalManager.model}${loraSuffix}` : ''}`);
      }
      if (initialInput) {
        await submitLine(initialInput);
      }
    })();
  }, [initialInput, modalAutoSpawn, session.modalManager, submitLine]);

  const vStatus = voice.status();
  const mStatus = modalManager.status();
  const liveSpec = specSnap || mStatus.lastHw || null;

  useEffect(() => {
    if (mStatus.state !== 'spawning') return undefined;
    const t = setInterval(() => setSpawnClockTick((n) => n + 1), 1000);
    t.unref?.();
    return () => clearInterval(t);
  }, [mStatus.state]);

  const fmtElapsed = (sec) => {
    const s = Math.max(0, Math.floor(Number(sec) || 0));
    const m = Math.floor(s / 60);
    return `${m}:${String(s % 60).padStart(2, '0')}`;
  };

  const spawnPhase = mStatus.state === 'spawning' ? inferModalPhase(modalLogs) : '';
  const spawnSubProgress = mStatus.state === 'spawning' ? extractSubProgress(modalLogs) : null;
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
    boostGrid && (boostGrid.active || boostChoiceReq) && session.cfg?.boostTiles !== false
      ? h(BoostTilesPane, {
          grid: boostGrid,
          columns: stdout?.columns || 120,
          page: boostTilePage,
          maxTilesPerPage: 8,
          hydrateFn: (s) => sanitizer.hydrate(s, { includeVault: false }),
        })
      : thinkingTail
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
    busy && !approval && !boostChoiceReq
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
    boostChoiceReq
      ? h(BoostClusterChoiceGate, {
          request: boostChoiceReq,
          onSelect: (decision) => {
            const cb = boostChoiceReq.respond;
            setBoostChoiceReq(null);
            cb(decision);
          },
        })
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
    showModalLogs && modalLogs.length > 0 && !forgeController && !modalFlowStore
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
            mStatus.state === 'spawning'
              ? h(
                  Text,
                  { bold: true, color: 'yellow' },
                  h(Spinner, { type: 'dots' }),
                  ` Spawning Modal ${mStatus.gpu.toUpperCase()} · ${mStatus.model}${mStatus.lora ? `+${mStatus.lora}` : ''} · ${fmtElapsed(mStatus.spawnElapsedSec)} · ${spawnPhase}…`,
                )
              : h(
                  Text,
                  { bold: true, color: mStatus.state === 'ready' ? 'cyan' : 'red' },
                  mStatus.state === 'ready'
                    ? `📡 Live Modal Engine Stream · ${mStatus.gpu.toUpperCase()} · ${mStatus.model}${mStatus.lora ? ` [${mStatus.servingMerged ? 'merged:' : 'lora:'}${mStatus.lora}]` : ''}${mStatus.speculative ? ` · ⚡${mStatus.speculative}` : ''}`
                    : `✗ Modal Worker Stopped (${mStatus.gpu.toUpperCase()}) — Last Container Logs:`,
                ),
            h(Text, { color: 'gray' }, 'Ctrl+L hide/show · /modal logs'),
          ),
          spawnSubProgress && spawnSubProgress.total > 0
            ? h(
                Text,
                { color: 'cyan' },
                `  [${renderProgressBar(spawnSubProgress.done, spawnSubProgress.total, 20)}] ${spawnSubProgress.label}`,
              )
            : null,
          ...modalLogs.slice(mStatus.state === 'ready' ? -4 : -10).map((ln, idx) =>
            h(
              Text,
              { key: idx, color: ln.includes('BAFFLE_VLLM_FATAL') || ln.includes('Error') ? 'red' : 'gray', wrap: 'truncate-end' },
              ln,
            ),
          ),
        )
      : null,
    modalFlowStore
      ? h(ModalFlowPane, {
          store: modalFlowStore,
          onAbort: () => setModalFlowStore(null),
        })
      : null,
    forgeController
      ? h(ForgeTrainPane, {
          controller: forgeController,
          onClose: () => setForgeController(null),
          onHotSpawn: (adapterName) => {
            const isRipple = String(forgeController.baseModel || '').toLowerCase().includes('ripple');
            const trainGpuLow = String(forgeController.gpu || '').toLowerCase();
            const serveGpu = isRipple ? (trainGpuLow.includes('b300') ? '1xb300' : '2xb200') : forgeController.gpu;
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
    txPaneOpen
      ? h(TxPane, {
          session,
          width: stdout?.columns || 80,
          rows: stdout?.rows || 30,
          onClose: () => setTxPaneOpen(false),
          onSubmit: submitLine,
        })
      : null,
    sipPaneOpen
      ? h(SipSwitchboardPane, {
          session,
          onClose: () => setSipPaneOpen(false),
          onAttachThread: (tid) => submitLine(`/sip attach ${tid}`),
        })
      : null,
    liveSpec && liveSpec.specAcceptRate != null && !busy && !approval
      ? h(
          Box,
          { paddingX: 1, marginTop: 1, borderStyle: 'single', borderColor: 'cyan' },
          h(
            Text,
            { color: 'cyan', bold: true },
            `⚡ Speculative Decode (${mStatus.speculative || 'active'}) — Last Turn`,
          ),
          h(
            Text,
            { color: 'white' },
            `  Accept Rate      : ${liveSpec.specAcceptRate.toFixed(1)}%  (${liveSpec.specAcceptedTokens ?? 0} / ${liveSpec.specDraftTokens ?? 0} tokens across ${liveSpec.specDraftSteps ?? 0} draft steps)`,
          ),
          h(
            Text,
            { color: 'white' },
            `  Mean Accept Len  : ${liveSpec.specMeanAcceptLen ?? '—'} tokens emitted per target verification pass`,
          ),
          h(
            Text,
            { color: 'white' },
            `  Prefix Cache Hit : ${(liveSpec.prefixHitPct ?? 0).toFixed(1)}%  ·  KV Pool: ${(liveSpec.kvUsagePct ?? 0).toFixed(1)}%  ·  Preemptions: ${liveSpec.preemptions ?? 0}`,
          ),
          h(Text, { color: 'gray' }, '  (press Esc or run another turn to dismiss)'),
        )
      : null,
    !approval && !boostChoiceReq && !fountainState && !forgeController && !modalFlowStore && !txPaneOpen && !sipPaneOpen
      ? h(
          Box,
          { flexDirection: 'column', paddingX: 1, marginTop: 1 },
          h(
            Box,
            {},
            h(
              Text,
              { color: txMode ? 'magenta' : busy ? 'yellow' : 'cyan', bold: true },
              txMode ? 'tx❯ ' : busy ? 'steer❯ ' : 'baffle❯ ',
            ),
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
          busy && editor.value.trim() && !txMode
            ? h(Text, { color: 'gray' }, '  enter steers the run in progress')
            : null,
          txMode
            ? h(
                Text,
                { color: 'gray' },
                `  tx repl mode — ${busy ? 'queues for next turn boundary' : 'sentinel-safe CoW JS sandbox, added to context'} (ctrl+x to exit, /tx for pane)`,
              )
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
        session.cfg?.codeMode ? h(Text, { color: 'magenta' }, ' · tx') : null,
        session.cfg?.agenticMode === 'boost'
          ? h(
              Text,
              { color: 'cyan' },
              ` · 🌲boost(${session.cfg.boostTrunks || 4}x${session.cfg.boostLeaves || 4}=${(session.cfg.boostTrunks || 4) * (session.cfg.boostLeaves || 4)})`,
            )
          : session.cfg?.agenticMode === 'shard'
            ? h(Text, { color: 'cyan' }, ' · 🗺shard')
            : null,
        h(Text, { color: 'gray' }, ' · '),
        mStatus.state === 'spawning'
          ? h(
              Text,
              { color: 'yellow' },
              `modal-e2ee(${mStatus.gpu})[spawning…]/${mStatus.model}${mStatus.lora ? `+${mStatus.lora}` : ''}`,
            )
          : h(Text, { color: 'white' }, `${router.name}/${router.model}`),
        router.chaffCount > 0 ? h(Text, { color: 'magenta' }, ` +${router.chaffCount}chaff`) : null,
        mStatus.state === 'ready'
          ? h(Text, { color: 'green' }, ` · modal:${mStatus.gpu.toUpperCase()}[E2EE]`)
          : null,
        vStatus.registered ? h(Text, { color: 'green' }, ' · sip:REG') : null,
        session.p2pSession ? h(Text, { color: 'green' }, ` · P2P[${session.p2pSession.sas}]`) : null,
        perfSnap.tps > 0 ? h(Text, { color: 'cyan' }, ` · ${perfSnap.tps.toFixed(0)} tok/s`) : null,
        liveSpec?.specAcceptRate != null
          ? h(
              Text,
              { color: liveSpec.specAcceptRate >= 0.35 ? 'green' : 'yellow' },
              ` · spec:${liveSpec.specAcceptRate.toFixed(1)}%` +
                (liveSpec.specMeanAcceptLen != null ? `(${liveSpec.specMeanAcceptLen}t/pass)` : ''),
            )
          : null,
        h(Text, { color: 'gray' }, ` · ${agent.stats.turns}t ${agent.stats.ops}ops`),
      ),
    ),
  );
}