/**
 * `baffle` Interactive Ink TUI App (`src/ui/App.js`).
 *
 * Pure ESM (`React.createElement` — zero JSX compiler needed!), combining:
 *   1. All `baffle` Security & Multi-Modal Panes:
 *      - Sentinel Hydration (`@sym:*` local, `@vault:*` protected)
 *      - Modal E2EE KV-Forest 128-Thread CoT Tiles (`BoostTilesPane` + `BoostClusterChoiceGate`)
 *      - `ModalFlowPane`, `ForgeTrainPane`, `SipSwitchboardPane`, `FountainQrPane`, `TxPane`
 *   2. Full `davai` Terminal UX Polish:
 *      - ANSI Markdown + `cli-highlight` code blocks (`renderMarkdown`) in `<Static>` scrollback
 *      - Live `HighlightedInput` composer (Fish/Zsh `$PATH` & file-existence validation, `@path`,
 *        `@vault:<slug>`, `@sym:<ID>`, `[[paste#N]]`, and `/slash` command coloring)
 *      - Persistent `$` Shell Mode (`Ctrl+G` or `$` / `sh`) & one-shot `sh <cmd>` / `$ <cmd>`
 *      - Live `PerfHud` (`▁▂▃▄▅▆▇█` sparkline, live/avg/peak `tok/s`, `TTFT`, `⚡spec`)
 *      - Collapsible `ThinkingBox` (`Ctrl+O` expand/collapse, `Alt+A` KV-cached `act_now` cut,
 *        `Alt+↑/↓` / `Alt+=/Alt+-` / modified mouse wheel live `<think>` & output budget stepping)
 *      - Interactive `ApprovalPane` with `[e]` inline command editing & `[a]` session YOLO
 *      - Interactive `ThroughputPane` (`Ctrl+T`), `ContextPane` (`Ctrl+K`), `ArtifactPane` (`Ctrl+A`),
 *        `ModelPane` (`/model`), `KeyPane` (`/keys`), and `EnvPane` (`/env`)
 *      - Mid-stream `! <steer>` immediate interrupt steering vs normal queued steering
 */
import fs from 'node:fs';
import path from 'node:path';
import React, { useState, useEffect, useCallback, useRef } from 'react';
import { Box, Text, Static, useApp, useInput, useStdout } from 'ink';
import Spinner from 'ink-spinner';
import { handleSlashCommand, isSensitiveSlashCommand } from './commands.js';
import { useLineEditor } from './editor.js';
import { FountainQrPane } from './FountainQrPane.js';
import { ForgeTrainPane } from './ForgeTrainPane.js';
import {
  ModalFlowPane,
  inferModalPhase,
  extractSubProgress,
  renderProgressBar,
} from './ModalFlowPane.js';
import {
  TxPane,
  formatPreviewBlock,
  safeSlice,
  sanitizeTerminalLine,
  truncateInline,
} from './TxPane.js';
import { SipSwitchboardPane } from './SipSwitchboardPane.js';
import { BoostTilesPane, BoostClusterChoiceGate, reduceBoostGridState } from './BoostTilesPane.js';
import { PerfHud } from './PerfHud.js';
import { ThinkingBox } from './ThinkingBox.js';
import { StatusBar } from './StatusBar.js';
import { ApprovalPane } from './ApprovalPane.js';
import { ThroughputPane } from './ThroughputPane.js';
import { VllmMonitorPane } from './VllmMonitorPane.js';
import { ContextPane } from './ContextPane.js';
import { ArtifactPane } from './ArtifactPane.js';
import { ModelPane, KeyPane, EnvPane, SecretPromptPane } from './ConfigPanes.js';
import { HighlightedInput } from './highlight.js';
import { renderMarkdown } from './markdown.js';
import { stripBfOpsForDisplay } from '../harness/parser.js';
import { extractMediaRefs } from '../context/media.js';
import { colors, glyphs } from './theme.js';

/** Coalesce streaming token deltas to ~30fps so fast SSE bursts never saturate Ink/V8 on the main thread. */
const STREAM_FRAME_MS = 33;
import {
  SLASH_COMMANDS,
  completeInput,
  completeSlashCommand,
} from './complete.js';
import {
  applyBaffleBudgetControl,
  formatOutBudget,
  formatThinkBudget,
  stepOutBudget,
  stepThinkBudget,
} from './budgets.js';

export { SLASH_COMMANDS, completeSlashCommand };

const h = React.createElement;

/** Ctrl keys intercepted as TUI mode/pane toggles rather than text editing actions. */
const COMPOSER_RESERVED_CTRL = new Set(['x', 'g', 't', 'k', 'o', 'v']);

let nextId = 1;

function renderStaticItem(item) {
  if (item.role === 'user') {
    const isShell = item.kind === 'shell';
    const isTx = item.kind === 'tx';
    const prefix = isShell ? '$ ' : isTx ? 'tx❯ ' : `${glyphs.prompt} `;
    const col = isShell ? colors.ok : isTx ? colors.op : colors.user;
    return h(
      Box,
      { key: item.id, paddingX: 1, marginTop: 1 },
      h(Text, { color: col, bold: true }, prefix),
      h(Text, { color: 'white', bold: true }, item.text),
    );
  }
  if (item.role === 'assistant') {
    return h(
      Box,
      { key: item.id, paddingX: 1, marginTop: 1, flexDirection: 'column' },
      h(Text, {}, renderMarkdown(item.text)),
    );
  }
  if (item.role === 'paste') {
    const previewLines = String(item.text || '').split(/\r?\n/);
    const clipped =
      previewLines.length > 8
        ? `${previewLines.slice(0, 8).join('\n')}\n… (+${previewLines.length - 8} more redacted lines)`
        : previewLines.join('\n');
    return h(
      Box,
      { key: item.id, paddingX: 1, marginTop: 1, flexDirection: 'column' },
      h(Text, { color: colors.op, bold: true }, `  📋 ${item.sentinel || `[paste #${item.n}]`} (${item.lines} lines · redacted)`),
      clipped ? h(Text, { color: colors.dim }, `    ${clipped.replace(/\n/g, '\n    ')}`) : null,
    );
  }
  if (item.role === 'shell') {
    return h(
      Box,
      { key: item.id, paddingX: 1, flexDirection: 'column' },
      h(
        Text,
        { color: item.ok ? colors.dim : colors.err },
        `  ${item.ok ? glyphs.ok : glyphs.err} exit ${item.exitCode} (${item.durationMs}ms)`,
      ),
      item.text
        ? h(Text, { color: item.ok ? 'white' : colors.warn }, `  ${item.text.replace(/\n/g, '\n  ')}`)
        : null,
    );
  }

  const roleColors = {
    thinking: colors.dim,
    system: colors.ok,
    op: colors.op,
    error: colors.err,
    info: colors.warn,
    dim: colors.dim,
  };
  return h(
    Box,
    { key: item.id, paddingX: 1 },
    h(Text, { color: roleColors[item.role] || 'white' }, item.text),
  );
}

function loadResumedScrollback(session) {
  if (!session?.resumed || !session?.dir) return [];
  try {
    const tf = path.join(session.dir, 'transcript.jsonl');
    if (!fs.existsSync(tf)) return [];
    const hyd = (s) =>
      session.sanitizer ? session.sanitizer.hydrate(String(s ?? ''), { includeVault: false }) : String(s ?? '');
    const items = [];
    let asstTurn = 0;
    const raw = fs.readFileSync(tf, 'utf8');
    for (const ln of raw.split(/\r?\n/).filter(Boolean)) {
      let ev;
      try {
        ev = JSON.parse(ln);
      } catch {
        continue;
      }
      if (ev.type === 'attachment') {
        const icon = ev.kind === 'youtube' ? '📺' : ev.kind === 'video' ? '🎬' : '🖼';
        items.push({
          id: nextId++,
          role: 'info',
          text: `  ${icon} [attached ${hyd(ev.label || ev.name || ev.kind)} · ~${Number(ev.tokens || 0).toLocaleString()} tok]`,
        });
      } else if (ev.type === 'paste') {
        const pNum = Number(ev.n) || 1;
        const body = String(ev.redactedText ?? ev.text ?? '').replace(/^\[paste\s*#\d+\]\r?\n?/i, '');
        const pLines = Number(ev.lines) || (body ? body.split(/\r?\n/).length : 0);
        items.push({
          id: nextId++,
          role: 'paste',
          n: pNum,
          lines: pLines,
          sentinel: ev.sentinel || `[paste #${pNum}]`,
          text: body,
        });
      } else if (ev.type === 'user' && ev.text) {
        items.push({ id: nextId++, role: 'user', text: hyd(ev.text) });
      } else if (ev.type === 'steered' && ev.text) {
        items.push({ id: nextId++, role: 'info', text: `  ⚡ [steer] ${hyd(ev.text)}` });
      } else if (ev.type === 'cwd-changed' && ev.cwd) {
        items.push({
          id: nextId++,
          role: 'system',
          text: `  ✓ Workspace updated on resume → ${hyd(ev.cwd)}${ev.from ? ` (was ${hyd(ev.from)})` : ''}`,
        });
      } else if (ev.type === 'assistant') {
        asstTurn++;
        const thinkBody = String(ev.thinking || ev.thinkingTail || '').trim();
        if (thinkBody) {
          const cleanTail = hyd(thinkBody.length > 2000 ? thinkBody.slice(-2000) : thinkBody);
          const lineCount = thinkBody.split('\n').length;
          const preview = cleanTail.split('\n').slice(-3).join(' ').slice(0, 180);
          items.push({
            id: nextId++,
            role: 'thinking',
            text: `💭 thought (${ev.thinkingChars || thinkBody.length} chars, ${lineCount}L · /stream ${asstTurn}): ${preview}${lineCount > 3 ? '…' : ''}`,
          });
        }
        const cleanProse = stripBfOpsForDisplay(hyd(ev.text || ''));
        if (cleanProse) {
          items.push({ id: nextId++, role: 'assistant', text: cleanProse });
        }
      } else if (ev.type === 'turn-dropped') {
        while (
          items.length &&
          (items[items.length - 1].role === 'assistant' || items[items.length - 1].role === 'thinking')
        ) {
          items.pop();
        }
      } else if (ev.type === 'operator-shell' && ev.cmd) {
        items.push({ id: nextId++, role: 'user', kind: 'shell', text: hyd(ev.cmd) });
        items.push({
          id: nextId++,
          role: 'shell',
          ok: (ev.exitCode ?? 0) === 0,
          exitCode: ev.exitCode ?? 0,
          durationMs: ev.durationMs ?? 0,
          text: hyd(ev.output || '').slice(0, 6000),
        });
      } else if (ev.type === 'operator-tx') {
        items.push({ id: nextId++, role: 'user', kind: 'tx', text: hyd(ev.code || '') });
      }
    }
    return items.slice(-160);
  } catch {
    return [];
  }
}

export function App({ session, initialInput, modalAutoSpawn }) {
  const { exit } = useApp();
  const { stdout } = useStdout();
  const { agent, sanitizer, modalManager, throughput, artifacts } = session;

  const [history, setHistory] = useState(() => loadResumedScrollback(session));
  const [liveThinking, setLiveThinking] = useState('');
  const [liveText, setLiveText] = useState('');
  const [thinkingExpanded, setThinkingExpanded] = useState(false);
  const [showThinking, setShowThinking] = useState(true);
  const [inThinking, setInThinking] = useState(false);
  const [statusLabel, setStatusLabel] = useState('working');
  const [busy, setBusy] = useState(false);
  const [shellMode, setShellMode] = useState(false);
  const [txMode, setTxMode] = useState(false);
  const [activePane, setActivePane] = useState(null); // 'tps' | 'vllm' | 'context' | 'artifacts' | 'tx' | 'sip' | 'model' | 'keys' | 'env' | null
  const [approval, setApproval] = useState(null);
  const [boostGrid, setBoostGrid] = useState(null);
  const [boostTilePage, setBoostTilePage] = useState(0);
  const [boostChoiceReq, setBoostChoiceReq] = useState(null);
  const [fountainState, setFountainState] = useState(null);
  const [forgeController, setForgeController] = useState(null);
  const [modalFlowStore, setModalFlowStore] = useState(null);
  const [secretPromptReq, setSecretPromptReq] = useState(null);
  const [modalLogs, setModalLogs] = useState([]);
  const [showModalLogs, setShowModalLogs] = useState(true);
  const [perfSnap, setPerfSnap] = useState({ ttftMs: null, tps: 0 });
  const [specSnap, setSpecSnap] = useState(null);
  const [, setSpawnClockTick] = useState(0);
  const [, forceTick] = useState(0);

  const composerHasTextRef = useRef(false);
  const submitLineRef = useRef(null);

  const push = useCallback((entry) => {
    setHistory((prev) => [...prev, { id: nextId++, ...entry }]);
  }, []);

  const pushModalLog = useCallback((rawLine) => {
    const clean = String(rawLine || '')
      .replace(/\x1b\[[0-9;]*[A-Za-z]/g, '')
      .replace(/\r/g, '')
      .trim();
    if (!clean || clean.includes('DeprecationWarning') || clean.includes('WindowsSelectorEventLoopPolicy')) return;
    if (/^[│┌┐└┘├┤─\s]+$/.test(clean)) return;
    setModalLogs((prev) => [...prev.slice(-15), clean]);
  }, []);

  const liveRef = useRef('');
  const thinkRef = useRef('');
  const frameTimerRef = useRef(null);
  const timingRef = useRef({ t0: 0, firstByteAt: 0, streamedChars: 0, lastTps: 0, lastTtft: null });

  useEffect(() => {
    const cancelPendingFrame = () => {
      if (frameTimerRef.current) {
        clearTimeout(frameTimerRef.current);
        frameTimerRef.current = null;
      }
    };

    const clearLiveStreamUi = () => {
      cancelPendingFrame();
      liveRef.current = '';
      thinkRef.current = '';
      setLiveThinking('');
      setLiveText('');
      setInThinking(false);
    };

    const scheduleStreamFrame = () => {
      if (frameTimerRef.current) return;
      frameTimerRef.current = setTimeout(() => {
        frameTimerRef.current = null;
        const tm = timingRef.current;
        setLiveThinking(thinkRef.current);
        setLiveText(liveRef.current);
        if (tm.firstByteAt) {
          setPerfSnap({ ttftMs: tm.lastTtft, tps: tm.lastTps });
        }
      }, STREAM_FRAME_MS);
      frameTimerRef.current.unref?.();
    };

    const onTurnStart = ({ turn, route, model }) => {
      clearLiveStreamUi();
      timingRef.current = {
        t0: performance.now(),
        firstByteAt: 0,
        streamedChars: 0,
        lastTps: timingRef.current.lastTps,
        lastTtft: timingRef.current.lastTtft,
      };
      setStatusLabel(`thinking via ${route}`);
      throughput?.startTurn({ turn, provider: route, model });
      push({ role: 'dim', text: `── turn ${turn} · ${route}/${model} ──` });
    };

    const recordDeltaPerf = (kind, delta) => {
      const now = performance.now();
      const tm = timingRef.current;
      if (!tm.firstByteAt) tm.firstByteAt = now;
      tm.streamedChars += delta.length;
      const genSec = Math.max(0.05, (now - tm.firstByteAt) / 1000);
      const estTokens = tm.streamedChars / 3.8;
      tm.lastTps = estTokens / genSec;
      tm.lastTtft = Math.round(tm.firstByteAt - tm.t0);
      throughput?.record(kind, delta);
    };

    const onThinking = (delta) => {
      const firstThinkChunk = !thinkRef.current && !liveRef.current;
      thinkRef.current += delta;
      if (firstThinkChunk) {
        setInThinking(true);
        setStatusLabel(`thinking via ${session.router.name}`);
      }
      recordDeltaPerf('thinking', delta);
      scheduleStreamFrame();
    };

    const onText = (delta) => {
      const firstTextChunk = !liveRef.current;
      liveRef.current += delta;
      if (firstTextChunk) {
        setInThinking(false);
        setStatusLabel(`streaming via ${session.router.name}`);
      }
      recordDeltaPerf('text', delta);
      scheduleStreamFrame();
    };

    const onUsage = (u) => {
      throughput?.reconcileUsage(u);
      const tm = timingRef.current;
      if (u.out && tm.firstByteAt) {
        const genSec = Math.max(0.05, (performance.now() - tm.firstByteAt) / 1000);
        tm.lastTps = u.out / genSec;
        setPerfSnap({ ttftMs: tm.lastTtft, tps: tm.lastTps });
      }
    };

    const onTurnEnd = ({ text, thinking, ttftMs, durationMs, tps }) => {
      throughput?.applyTiming({ ttftMs, durationMs });
      throughput?.endTurn();
      if (tps) setPerfSnap({ ttftMs, tps });
      clearLiveStreamUi();

      if (thinking && thinking.trim()) {
        const trimmedThink = thinking.trim();
        let lineCount = 1;
        for (let i = 0; i < trimmedThink.length; i++) {
          if (trimmedThink.charCodeAt(i) === 10) lineCount++;
        }
        const tailSlice = trimmedThink.length > 2000 ? trimmedThink.slice(-2000) : trimmedThink;
        const cleanTail = sanitizer.hydrate(tailSlice, { includeVault: false });
        const preview = cleanTail.split('\n').slice(-3).join(' ').slice(0, 180);
        push({
          role: 'thinking',
          text: `💭 thought (${thinking.length} chars, ${lineCount}L · /stream ${agent.stats.turns}): ${preview}${lineCount > 3 ? '…' : ''}`,
        });
      }

      // Payload-aware `bf_ops`/`da_ops` stripping so `--baffle:ID--` payloads containing inner ``` fences
      // never terminate a regex early and dump raw test/template code into `<Static>` scrollback!
      const cleanProse = stripBfOpsForDisplay(
        sanitizer.hydrate(text || '', { includeVault: false }),
      );
      if (cleanProse) {
        push({ role: 'assistant', text: cleanProse });
      }
    };

    const onTurnPreempted = ({ reason }) => {
      throughput?.endTurn();
      clearLiveStreamUi();
      push({
        role: 'info',
        text:
          reason === 'act-now'
            ? '  ⚡ Preempted <think> stream — issuing immediate action pass!'
            : '  ⚡ Interrupted active turn with live operator steer!',
      });
    };

    const onArtifact = (art) => {
      if (!artifacts) return;
      const saved = artifacts.add(art);
      push({
        role: 'dim',
        text: `  📎 artifact #${saved.n} [${saved.lang}] (${saved.lines} lines · Ctrl+A or /copy ${saved.n})`,
      });
    };

    const formatTxSummary = (label, r) => {
      const cols = Math.max(32, (stdout?.columns || 80) - 12);
      const changes = r.changes || [];
      const lines = [
        `  ${glyphs.ok} ${label}: ${changes.length} file(s) changed (${r.opsCount ?? 0} fs ops)${r.note ? ` [${r.note}]` : ''}`,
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
          lines.push(li === 0 ? `      ${glyphs.arrow} ${ln}` : `        ${ln}`);
        });
        if (prev.truncated) {
          lines.push(`        … (${prev.totalChars} chars, ${prev.totalLines} lines — /tx for full output)`);
        }
      }
      return lines.join('\n');
    };

    const onOpsParsed = (ops) => {
      setStatusLabel(`running ${ops.length} op${ops.length === 1 ? '' : 's'}`);
      throughput?.startOps({ ops: ops.length });
      push({
        role: 'op',
        text: ops
          .map((o) => {
            if (o.op === 'tx') {
              const first = String(o.description || o.code || '').trim().split(/\r?\n/)[0];
              const label = sanitizer.hydrate(first, { includeVault: false });
              return `  ${glyphs.bullet} tx${label ? ` — ${truncateInline(label, 64)}` : ''}`;
            }
            const target = sanitizer.hydrate(String(o.path || o.to || o.cmd || o.profile || ''), {
              includeVault: false,
            });
            return `  ${glyphs.bullet} ${o.op}${target ? ` ${truncateInline(target, 72)}` : ''}`;
          })
          .join('\n'),
      });
    };

    const onOpsResult = (outcome) => {
      throughput?.endOps();
      setStatusLabel(`thinking via ${session.router.name}`);
      if (outcome.status === 'ok') {
        for (const r of outcome.results || []) {
          if (r.op === 'tx' && r.ok && r.result) {
            push({ role: 'system', text: formatTxSummary('tx', r.result) });
          }
        }
      } else {
        for (const e of outcome.errors || []) {
          push({ role: 'error', text: `  ${glyphs.err} [${e.index}] ${e.op}: ${e.message}` });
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
          push({ role: 'error', text: `  ${glyphs.err} tx #${entry.seq} failed (no changes written): ${msg}` });
        }
      }
      forceTick((t) => t + 1);
    };

    const onPromptsApplied = ({ codeMode }) => {
      push({
        role: 'system',
        text: `  ${glyphs.ok} Code Mode (${codeMode ? 'ON' : 'OFF'}) applied at turn boundary — system prompt rebuilt.`,
      });
      forceTick((t) => t + 1);
    };

    const onApproval = (req) => {
      setStatusLabel(`awaiting approval (${req.op?.op})`);
      setApproval(req);
    };

    const onApprovalResolved = ({ id } = {}) => {
      setApproval((prev) => (prev && prev.id === id ? null : prev));
    };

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
    const onPasteCommitted = (entry) => {
      push({
        role: 'paste',
        n: entry.n,
        lines: entry.lines,
        sentinel: entry.sentinel,
        text: entry.redactedText,
      });
    };
    const onAttachmentCommitted = (meta) => {
      const icon = meta.kind === 'youtube' ? '📺' : meta.kind === 'video' ? '🎬' : '🖼';
      const label = sanitizer.hydrate(String(meta.label || meta.name || meta.kind), { includeVault: false });
      push({
        role: 'dim',
        text: `  ${icon} [attached ${label} · ~${Number(meta.tokens || 0).toLocaleString()} tokens]`,
      });
    };
    const onAttachmentWarning = ({ message }) => {
      push({
        role: 'info',
        text: `  ⚠ ${sanitizer.hydrate(String(message || ''), { includeVault: false })}`,
      });
    };
    const onError = ({ message }) => {
      throughput?.endTurn();
      throughput?.endOps();
      clearLiveStreamUi();
      setApproval(null);
      setBoostGrid(null);
      setBoostChoiceReq(null);
      push({ role: 'error', text: `Error: ${sanitizer.hydrate(message, { includeVault: false })}` });
    };
    const onCancelled = () => {
      throughput?.endTurn();
      throughput?.endOps();
      clearLiveStreamUi();
      setApproval(null);
      setBoostGrid(null);
      setBoostChoiceReq(null);
      push({ role: 'dim', text: '  [cancelled]' });
    };

    agent.on('turn-start', onTurnStart);
    agent.on('thinking', onThinking);
    agent.on('text', onText);
    agent.on('usage', onUsage);
    agent.on('turn-end', onTurnEnd);
    agent.on('turn-preempted', onTurnPreempted);
    agent.on('artifact', onArtifact);
    agent.on('paste', onPasteCommitted);
    agent.on('attachment', onAttachmentCommitted);
    agent.on('attachment-warning', onAttachmentWarning);
    agent.on('ops-parsed', onOpsParsed);
    agent.on('ops-result', onOpsResult);
    agent.on('tx-queued', onTxQueued);
    agent.on('tx-applied', onTxApplied);
    agent.on('prompts-applied', onPromptsApplied);
    agent.on('approval-request', onApproval);
    agent.on('approval-resolved', onApprovalResolved);
    agent.on('boost-progress', onBoostProgress);
    agent.on('boost-complete', onBoostComplete);
    agent.on('boost-select-request', onBoostSelectReq);
    agent.on('compact', onCompact);
    agent.on('nudge', onNudge);
    agent.on('repair', onRepair);
    agent.on('error', onError);
    agent.on('cancelled', onCancelled);

    return () => {
      cancelPendingFrame();
      agent.off('turn-start', onTurnStart);
      agent.off('thinking', onThinking);
      agent.off('text', onText);
      agent.off('usage', onUsage);
      agent.off('turn-end', onTurnEnd);
      agent.off('turn-preempted', onTurnPreempted);
      agent.off('artifact', onArtifact);
      agent.off('paste', onPasteCommitted);
      agent.off('attachment', onAttachmentCommitted);
      agent.off('attachment-warning', onAttachmentWarning);
      agent.off('ops-parsed', onOpsParsed);
      agent.off('ops-result', onOpsResult);
      agent.off('tx-queued', onTxQueued);
      agent.off('tx-applied', onTxApplied);
      agent.off('prompts-applied', onPromptsApplied);
      agent.off('approval-request', onApproval);
      agent.off('approval-resolved', onApprovalResolved);
      agent.off('boost-progress', onBoostProgress);
      agent.off('boost-complete', onBoostComplete);
      agent.off('boost-select-request', onBoostSelectReq);
      agent.off('compact', onCompact);
      agent.off('nudge', onNudge);
      agent.off('repair', onRepair);
      agent.off('error', onError);
      agent.off('cancelled', onCancelled);
    };
  }, [agent, artifacts, push, sanitizer, session.router, stdout, throughput]);

  // Listen to Web GUI / sidecar events mirrored via `session.webMirror` when `--web` / `--port` is active!
  useEffect(() => {
    if (!session.webEvents) return undefined;
    const onWebMsg = (ev) => {
      if (ev?.role && ev?.text) push(ev);
    };
    session.webEvents.on('transcript', onWebMsg);
    return () => session.webEvents.off('transcript', onWebMsg);
  }, [push, session.webEvents]);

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

  const modalOverlayActive = Boolean(
    approval ||
      boostChoiceReq ||
      fountainState ||
      forgeController ||
      modalFlowStore ||
      secretPromptReq ||
      activePane,
  );

  // Opt-in terminal SGR mouse capture (`BAFFLE_MOUSE=1` while busy, or `BAFFLE_WHEEL_ALWAYS=1`
  // continuously) so native console/VS Code scrollback is untouched by default while modifier+wheel
  // budget stepping works whenever opted in (matching `davai/src/ui/App.jsx`).
  const wheelAlways = Boolean(
    process.env.BAFFLE_WHEEL_ALWAYS && !/^(?:0|false|off)$/i.test(process.env.BAFFLE_WHEEL_ALWAYS),
  );
  const mouseEnv = process.env.BAFFLE_MOUSE;
  const mouseEnabled =
    wheelAlways ||
    (mouseEnv !== undefined
      ? !/^(?:0|false|off)$/i.test(mouseEnv.trim()) && Boolean(mouseEnv.trim())
      : Boolean(session.cfg?.mouse));
  useEffect(() => {
    if (!mouseEnabled || !stdout?.isTTY || typeof stdout.write !== 'function') return undefined;
    const enableMouse = !modalOverlayActive && (busy || wheelAlways);
    if (!enableMouse) return undefined;
    stdout.write('\x1b[?1000h\x1b[?1006h');
    return () => {
      stdout.write('\x1b[?1000l\x1b[?1006l');
    };
  }, [busy, modalOverlayActive, mouseEnabled, stdout, wheelAlways]);

  useInput((ch, key) => {
    if (key.ctrl && ch === 'l' && !modalOverlayActive) {
      setShowModalLogs((v) => !v);
    }
    if (key.ctrl && ch === 'a' && !composerHasTextRef.current && !modalOverlayActive) {
      setActivePane('artifacts');
    }
    if (boostGrid && busy && !composerHasTextRef.current && (ch === '[' || key.pageUp)) {
      setBoostTilePage((p) => p - 1);
    }
    if (boostGrid && busy && !composerHasTextRef.current && (ch === ']' || key.pageDown)) {
      setBoostTilePage((p) => p + 1);
    }
    if (key.ctrl && ch === 'c' && !forgeController && !modalFlowStore && !activePane) {
      if (busy) {
        agent.cancel();
      } else if (!composerHasTextRef.current) {
        session.teardown('ctrl-c').finally(() => exit());
      }
    }
  });

  const runDirectShell = useCallback(
    async (rawCmd) => {
      const clean = rawCmd.trim();
      if (!clean) return;
      session.history.add(sanitizer.scrub(`$ ${clean}`));
      push({ role: 'user', kind: 'shell', text: clean });
      throughput?.startOps({ ops: 1 });
      try {
        const res = await agent.runOperatorShell(clean);
        const combined = [res.stdout?.trimEnd(), res.stderr?.trimEnd()].filter(Boolean).join('\n');
        const hydrated = sanitizer ? sanitizer.hydrate(combined, { includeVault: false }) : combined;
        const clipped = hydrated.length > 6000 ? `${hydrated.slice(0, 6000)}\n…[truncated]` : hydrated;
        push({
          role: 'shell',
          ok: res.ok,
          exitCode: res.exitCode,
          durationMs: res.durationMs,
          text: clipped,
        });
      } catch (err) {
        push({ role: 'error', text: `shell blocked: ${err.message}` });
      } finally {
        throughput?.endOps();
        forceTick((t) => t + 1);
      }
    },
    [agent, push, sanitizer, session.history, throughput],
  );

  const submitLine = useCallback(
    async (line) => {
      const text = line.trim();
      if (!text) return;

      // Bare `$` or `sh` toggles persistent `$sh` Shell Mode!
      if ((text === '$' || text === 'sh') && !txMode) {
        setShellMode((m) => {
          const next = !m;
          push({
            role: 'info',
            text: next
              ? '  🐚 Shell mode ON ($sh) — commands execute in sandbox & append to agent context (Ctrl+G or Esc to exit).'
              : '  🐚 Shell mode OFF — returned to Baffle prompt.',
          });
          return next;
        });
        return;
      }

      const normalizedCmd = /^\.(?:yolo|help|exit|quit|clear|name|rename|title|status|web|copy|save|act|nudge|compact|tps|sessions|doctor|audit)(?:\s|$)/i.test(
        text,
      )
        ? `/${text.slice(1)}`
        : text;

      // Slash (and dot-alias) commands always take priority (even when `$sh` or `tx` mode is active).
      if (normalizedCmd.startsWith('/')) {
        await handleSlashCommand(normalizedCmd, {
          session,
          push,
          pushModalLog,
          setShowThinking,
          toggleModalLogs: () => setShowModalLogs((v) => !v),
          openFountainPane: (st) => setFountainState(st),
          openForgePane: (ctl) => setForgeController(ctl),
          openModalFlowPane: (st) => setModalFlowStore(st),
          closeModalFlowPane: () => setModalFlowStore(null),
          openTxPane: () => setActivePane('tx'),
          openSipPane: () => setActivePane('sip'),
          openThroughputPane: () => setActivePane('tps'),
          openVllmPane: () => setActivePane('vllm'),
          openContextPane: () => setActivePane('context'),
          openArtifactPane: () => setActivePane('artifacts'),
          openModelPane: () => setActivePane('model'),
          openKeyPane: () => setActivePane('keys'),
          openEnvPane: () => setActivePane('env'),
          promptMaskedSecret: (req) => setSecretPromptReq(req),
          onReplay: (replayText) => submitLineRef.current(replayText),
          exit,
        });
        forceTick((t) => t + 1);
        return;
      }

      // Direct shell command (`$ <cmd>`, `sh <cmd>`, or persistent `shellMode`)
      if (shellMode || text.startsWith('$ ') || text.startsWith('sh ')) {
        if (busy) {
          push({
            role: 'info',
            text: '  ⏳ Agent turn is active — wait for turn end (or press Esc) before running a shell command.',
          });
          return;
        }
        const rawCmd = shellMode
          ? text
          : text.startsWith('$ ')
            ? text.slice(2).trim()
            : text.slice(3).trim();
        await runDirectShell(rawCmd);
        return;
      }

      // Top-level `tx` / `tx <code>`: interactive Code Mode JS REPL
      if (text === 'tx' || /^tx[\s\n]/.test(text)) {
        const rawCode = text.slice(2).trim();
        if (!rawCode) {
          setActivePane('tx');
          return;
        }
        const { text: expanded, referenced } = session.pastes.expand(rawCode);
        let finalCode = expanded;
        for (const p of referenced) {
          finalCode = finalCode.replace(`[paste#${p.n}]`, p.text);
        }
        session.history.add(sanitizer.scrub(`tx ${rawCode}`));
        push({ role: 'user', kind: 'tx', text: finalCode });
        try {
          agent.runOperatorTx(finalCode);
        } catch (err) {
          push({ role: 'error', text: `tx error: ${err.message}` });
        }
        forceTick((t) => t + 1);
        return;
      }

      // Live steering while agent is running (`! <note>` preempts immediately; plain text queues at boundary; bare `!` triggers `actNow`!)
      // Both prompts and steers keep `[paste #N]` sentinels inline and commit redacted paste segments identically!
      if (busy && text === '!') {
        const cut = agent.actNow();
        push({
          role: 'info',
          text: cut.ok
            ? '  ⚡ Cut active <think> phase — transitioning to action!'
            : `  (${cut.reason || 'already emitting visible output'})`,
        });
        return;
      }

      const consumed = session.pastes.consume(text, { sanitizer });
      const promptWithSentinels = consumed.text;
      session.history.add(sanitizer.scrub(promptWithSentinels));

      if (busy) {
        const interrupt = promptWithSentinels.startsWith('!');
        const steerBody = interrupt ? promptWithSentinels.slice(1).trim() : promptWithSentinels;
        const res = agent.steer(steerBody, { interrupt, pastes: consumed.pastes });
        push({
          role: 'user',
          text: `${res.preempted ? '[!steer:interrupt]' : '[steer]'} ${res.text}`,
        });
        return;
      }

      const wirePreviewInput = extractMediaRefs(promptWithSentinels, session.sandbox).text;
      const scrubbed = sanitizer.scrub(wirePreviewInput);
      push({
        role: 'user',
        text:
          scrubbed !== promptWithSentinels
            ? `${promptWithSentinels}\n  ↳ [cloud/log sentinel view]: ${scrubbed}`
            : promptWithSentinels,
      });

      setBusy(true);
      try {
        await agent.run(promptWithSentinels, { pastes: consumed.pastes });
      } finally {
        setBusy(false);
        forceTick((t) => t + 1);
      }
    },
    [agent, busy, exit, push, pushModalLog, runDirectShell, sanitizer, session, shellMode, txMode],
  );
  submitLineRef.current = submitLine;

  const completeComposer = useCallback(
    (val, cur) => completeInput(val, cur, session, { shellMode }),
    [session, shellMode],
  );

  const handleBudgetStep = useCallback(
    (target, dir) => {
      const mSt = modalManager.status();
      if (target === 'out') {
        const curOut = mSt.maxTokensOverride ?? session.cfg?.maxTokens ?? 16384;
        const nextOut = stepOutBudget(curOut, dir);
        const ctrl = applyBaffleBudgetControl(session, { action: 'set_budgets', maxTokens: nextOut });
        push({
          role: 'dim',
          text: `  🎚 max_output budget → ${formatOutBudget(nextOut)}${ctrl.handledInStream ? ' (applied live to Modal E2EE stream)' : ''}`,
        });
      } else {
        const curThink = mSt.thinkBudgetTokens !== undefined ? mSt.thinkBudgetTokens : (session.cfg?.thinkBudget ?? null);
        const nextThink = stepThinkBudget(curThink, dir);
        const ctrl = applyBaffleBudgetControl(session, { action: 'set_budgets', thinkBudget: nextThink });
        push({
          role: 'dim',
          text: `  🎚 <think> budget → ${formatThinkBudget(nextThink)}${ctrl.handledInStream ? ' (applied live to Modal E2EE stream)' : ''}`,
        });
      }
      forceTick((t) => t + 1);
    },
    [modalManager, push, session],
  );

  const editor = useLineEditor({
    initialHistory: session.history?.all() ?? [],
    isActive: !modalOverlayActive,
    multiline: true,
    enableHistory: true,
    enableSearch: true,
    reservedCtrl: COMPOSER_RESERVED_CTRL,
    complete: completeComposer,
    onPaste: (raw, { insert }) => {
      const captured = session.pastes.capture(raw, { sanitizer });
      if (captured) {
        insert(captured.sentinel, `paste #${captured.n} (${captured.lines} lines, redacted) — expands on submit`);
        return true;
      }
      insert(raw.replace(/[\r\n]+/g, ' ').trimEnd());
      return true;
    },
    onSubmit: (text) => {
      if (!text.trim()) return;
      if (!isSensitiveSlashCommand(text)) {
        editor.pushHistory(text);
      }
      editor.setBuffer('', 0);
      if (txMode && !text.startsWith('/') && text !== 'tx' && !/^tx[\s\n]/.test(text)) {
        submitLine(`tx ${text}`);
        return;
      }
      submitLine(text);
    },
    onEffect: (effect) => {
      if (effect.type === 'ctrl') {
        if (effect.key === 'x') {
          setShellMode(false);
          setTxMode((m) => !m);
        } else if (effect.key === 'g') {
          setTxMode(false);
          setShellMode((m) => !m);
        } else if (effect.key === 't') {
          setActivePane((p) => (p === 'tps' ? null : 'tps'));
        } else if (effect.key === 'v') {
          setActivePane((p) => (p === 'vllm' ? null : 'vllm'));
        } else if (effect.key === 'k') {
          setActivePane((p) => (p === 'context' ? null : 'context'));
        } else if (effect.key === 'o') {
          setThinkingExpanded((v) => !v);
        }
      } else if (effect.type === 'budgetStep') {
        handleBudgetStep(effect.target, effect.dir);
      } else if (effect.type === 'actNow') {
        const res = agent.actNow();
        if (res.ok) {
          push({
            role: 'info',
            text: res.handledInStream
              ? '  ⚡ Alt+A: Cut active <think> stream in-place on Modal E2EE KV cache!'
              : '  ⚡ Alt+A: Preempted <think> phase — transitioning to action!',
          });
        }
      }
    },
    onEscape: () => {
      if (busy) agent.cancel();
      else if (shellMode) setShellMode(false);
      else if (txMode) setTxMode(false);
      else if (specSnap) setSpecSnap(null);
    },
    onChange: (next) => {
      composerHasTextRef.current = Boolean(next.value.length);
      throughput?.recordKeystroke();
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
  const effThinkBudget = mStatus.thinkBudgetTokens ?? session.cfg?.thinkBudget ?? null;

  const promptPrefix = shellMode
    ? h(Text, { color: colors.ok, bold: true }, '$ ')
    : txMode
      ? h(Text, { color: colors.op, bold: true }, 'tx❯ ')
      : busy
        ? h(Text, { color: colors.warn, bold: true }, 'steer❯ ')
        : h(Text, { color: colors.accent, bold: true }, `baffle${glyphs.prompt} `);

  const liveView = liveText
    ? formatLiveWindow(sanitizer.hydrate(liveText, { includeVault: false }), {
        width: stdout?.columns || 80,
        rows: stdout?.rows || 30,
      })
    : null;

  return h(
    Box,
    { flexDirection: 'column' },
    h(Static, { items: history }, renderStaticItem),

    // Live Multi-Trunk KV-Forest CoT Tiles OR Collapsible ThinkingBox
    boostGrid && (boostGrid.active || boostChoiceReq) && session.cfg?.boostTiles !== false
      ? h(BoostTilesPane, {
          grid: boostGrid,
          columns: stdout?.columns || 120,
          page: boostTilePage,
          maxTilesPerPage: 8,
          hydrateFn: (s) => sanitizer.hydrate(s, { includeVault: false }),
        })
      : liveThinking
        ? h(ThinkingBox, {
            text: liveThinking,
            expanded: thinkingExpanded,
            visible: showThinking,
            thinkBudget: effThinkBudget,
            sanitizer,
          })
        : null,

    // Live Streaming Markdown Response (viewport-bounded so 50KB+ multi-file turns never freeze Ink)
    liveView
      ? h(
          Box,
          { paddingX: 1, marginTop: 1, flexDirection: 'column' },
          liveView.hiddenLines > 0
            ? h(Text, { color: colors.dim }, `… +${liveView.hiddenLines} earlier lines streaming`)
            : null,
          h(Text, {}, renderMarkdown(liveView.text)),
        )
      : null,

    // Real-Time PerfHud (tok/s sparkline, TTFT, elapsed, Alt+A / Alt+↑↓ hints)
    !approval && !boostChoiceReq && !modalOverlayActive
      ? h(PerfHud, {
          tracker: throughput,
          busy,
          statusText: statusLabel,
          inThinking,
          specSnap: liveSpec,
        })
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
      ? h(ApprovalPane, {
          request: approval,
          session,
          onRespond: (decision) => {
            const cb = approval.respond;
            setApproval(null);
            if (decision.enabledYolo) {
              push({ role: 'info', text: '  ⚠ YOLO mode enabled for the remainder of this session (/yolo off to disable).' });
            }
            cb(decision);
          },
        })
      : null,

    // Segregated Live Modal Engine Telemetry Overlay (`Ctrl+L` toggles)
    showModalLogs && modalLogs.length > 0 && !forgeController && !modalFlowStore && !activePane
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

    activePane === 'tps'
      ? h(ThroughputPane, {
          session,
          width: stdout?.columns || 96,
          onClose: () => setActivePane(null),
        })
      : null,

    activePane === 'vllm'
      ? h(VllmMonitorPane, {
          session,
          width: stdout?.columns || 96,
          onClose: () => setActivePane(null),
          onNotice: (msg) => push({ role: 'system', text: `  ${msg}` }),
        })
      : null,

    activePane === 'context'
      ? h(ContextPane, {
          session,
          onClose: () => setActivePane(null),
          onNotice: (msg) => push({ role: 'system', text: `  ${msg}` }),
        })
      : null,

    activePane === 'artifacts'
      ? h(ArtifactPane, {
          session,
          onClose: () => setActivePane(null),
          onNotice: (msg) => push({ role: 'system', text: `  ${msg}` }),
        })
      : null,

    activePane === 'model'
      ? h(ModelPane, {
          session,
          onClose: () => setActivePane(null),
          onNotice: (msg) => push({ role: 'system', text: `  ${msg}` }),
        })
      : null,

    activePane === 'keys'
      ? h(KeyPane, {
          session,
          onClose: () => setActivePane(null),
          onNotice: (msg) => push({ role: 'system', text: `  ${msg}` }),
        })
      : null,

    activePane === 'env'
      ? h(EnvPane, {
          session,
          onClose: () => setActivePane(null),
          onNotice: (msg) => push({ role: 'system', text: `  ${msg}` }),
        })
      : null,

    activePane === 'tx'
      ? h(TxPane, {
          session,
          width: stdout?.columns || 80,
          rows: stdout?.rows || 30,
          onClose: () => setActivePane(null),
          onSubmit: submitLine,
        })
      : null,

    activePane === 'sip'
      ? h(SipSwitchboardPane, {
          session,
          onClose: () => setActivePane(null),
          onAttachThread: (tid) => submitLine(`/sip attach ${tid}`),
        })
      : null,

    secretPromptReq
      ? h(SecretPromptPane, {
          promptReq: secretPromptReq,
          onClose: () => setSecretPromptReq(null),
          onError: (err) => push({ role: 'error', text: `✗ Vault error: ${err.message}` }),
        })
      : null,

    // Syntax-Highlighted Multi-Line Composer
    !modalOverlayActive
      ? h(
          Box,
          { flexDirection: 'column', paddingX: 1, marginTop: 1 },
          h(HighlightedInput, {
            value: editor.value,
            cursor: editor.cursor,
            shellMode,
            txMode,
            sandbox: session.sandbox,
            prefix: promptPrefix,
            continuationPrefix: shellMode ? '… ' : `  ${glyphs.bullet} `,
          }),
          editor.search
            ? h(
                Text,
                { color: colors.accent },
                `bck-i-search: "${editor.search.query}"` +
                  (editor.search.matchIndex >= 0 ? '' : ' (no match)') +
                  ' · Ctrl+R older · Tab/→ edit · Enter send · Esc cancel',
              )
            : null,
          editor.hint ? h(Text, { color: colors.dim }, `  ${editor.hint}`) : null,
          busy && editor.value.trim() && !txMode && !shellMode
            ? h(
                Text,
                { color: colors.dim },
                editor.value.trim().startsWith('!')
                  ? '  Enter interrupts active stream immediately (!steer)'
                  : '  Enter queues steer for next turn boundary (prefix with ! to interrupt now)',
              )
            : null,
          shellMode
            ? h(
                Text,
                { color: colors.dim },
                `  shell mode ($sh) — runs in ${session.sandbox.writeRoot} with staged-secret leak guard & adds output to context (Ctrl+G or Esc to exit)`,
              )
            : null,
          txMode
            ? h(
                Text,
                { color: colors.dim },
                `  tx repl mode — ${busy ? 'queues for next turn boundary' : 'sentinel-safe CoW JS sandbox, added to context'} (Ctrl+X or Esc to exit, /tx for pane)`,
              )
            : null,
        )
      : null,

    h(StatusBar, {
      session,
      shellMode,
      txMode,
      perfSnap,
      liveSpec,
    }),
  );
}

/**
 * Bound the live streaming region in both lines and visual rows so Ink's dynamic
 * repaint stays O(viewport) instead of O(turn_size) and never grows taller than
 * `stdout.rows`. Full untruncated markdown is committed to `<Static>` on `onTurnEnd`.
 */
export function formatLiveWindow(raw, { width = 80, rows = 30 } = {}) {
  const innerCols = Math.max(20, width - 4);
  const maxVisualRows = Math.max(8, Math.min(40, rows - 10));
  const TAIL_CHARS = Math.max(4096, innerCols * maxVisualRows * 4);
  let skippedNewlines = 0;
  let tail = String(raw || '');
  if (tail.length > TAIL_CHARS) {
    const cut = tail.indexOf('\n', tail.length - TAIL_CHARS);
    if (cut > 0) {
      for (let i = 0; i <= cut; i++) {
        if (tail.charCodeAt(i) === 10) skippedNewlines++;
      }
      tail = tail.slice(cut + 1);
    }
  }

  const lines = tail.replace(/\r\n?/g, '\n').split('\n');
  const maxLineChars = innerCols * 3;
  const kept = [];
  let usedRows = 0;
  let i = lines.length - 1;
  for (; i >= 0; i--) {
    let clean = sanitizeTerminalLine(lines[i]);
    if (clean.length > maxLineChars) {
      const keep = Math.max(1, maxLineChars - glyphs.ellipsis.length);
      clean = `${safeSlice(clean, keep)}${glyphs.ellipsis}`;
    }
    const visualRows = Math.max(1, Math.ceil((clean.length || 1) / innerCols));
    if (kept.length > 0 && usedRows + visualRows > maxVisualRows) break;
    kept.push(clean);
    usedRows += visualRows;
  }
  kept.reverse();

  let fenceCount = 0;
  let firstFenceLang = '';
  for (const l of kept) {
    const m = l.match(/^\s*(`{3,}|~{3,})\s*([\w+-]*)\s*$/);
    if (m) {
      if (fenceCount === 0) firstFenceLang = m[2] || '';
      fenceCount++;
    }
  }
  const hiddenLines = skippedNewlines + (i + 1);
  if (hiddenLines > 0 && fenceCount % 2 === 1 && !firstFenceLang) {
    kept.unshift('```');
  }

  return {
    text: kept.join('\n'),
    hiddenLines,
  };
}