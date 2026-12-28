/**
 * Live Modal vLLM Monitor Pane (`src/ui/VllmMonitorPane.js`).
 *
 * Pure ESM (`React.createElement`), opened with `Ctrl+V` or `/vllm` while an E2EE Modal
 * worker is running. Four tabs (Tab to cycle):
 *   - `engine` : gen/prompt tok/s, TTFT, context fill, KV cache, prefix hits, SM/HBM/VRAM/power
 *   - `spec`   : cumulative + ~12s window + post-tweak regime speculative acceptance (rate, E[L], drafts)
 *   - `params` : live sampling meta-params (E2EE `/e2ee/spec_control`) + staged vLLM engine params
 *                (boot-time only — applied on next `/modal spawn`)
 *   - `logs`   : live Modal container log feed (same ring the TUI overlay shows)
 *
 * Telemetry is polled via `ModalEphemeralManager.sampleHardwareTelemetry()` (sealed
 * `/e2ee/telemetry`) and falls back to `status().lastHw` between polls.
 */
import React, { useEffect, useRef, useState } from 'react';
import { Box, Text, useInput } from 'ink';
import { colors, glyphs, formatTokens } from './theme.js';
import { renderSparkline } from './throughput.js';
import { inferModalPhase } from './ModalFlowPane.js';

const h = React.createElement;

const EFFORTS = ['low', 'medium', 'high', 'xhigh', 'minimal', 'none'];
const KV_DTYPES = [null, 'fp8', 'fp8_e4m3', 'bf16', 'float16'];

function pad(s, n) {
  const t = String(s ?? '');
  return t.length > n ? t.slice(0, n - 1) + glyphs.ellipsis : t.padEnd(n);
}

function barStr(fraction, width) {
  const filled = Math.max(0, Math.min(width, Math.round((fraction || 0) * width)));
  return glyphs.barFull.repeat(filled) + glyphs.barEmpty.repeat(width - filled);
}

function fmtPct(v, digits = 1) {
  if (v == null || !Number.isFinite(Number(v))) return '—';
  const n = Number(v);
  return `${(n > 1 ? n : n * 100).toFixed(digits)}%`;
}

function fmtRate(v) {
  if (v == null || !Number.isFinite(Number(v))) return '—';
  return `${Number(v).toFixed(1)} tok/s`;
}

function fmtMs(v) {
  if (v == null || !Number.isFinite(Number(v))) return '—';
  return Number(v) < 1000 ? `${Math.round(v)}ms` : `${(Number(v) / 1000).toFixed(2)}s`;
}

function tile(k, v, d, vColor) {
  return h(
    Box,
    { flexDirection: 'column', width: 26, marginRight: 1, marginBottom: 1 },
    h(Text, { color: colors.dim }, k),
    h(Text, { bold: true, color: vColor || colors.accent }, v),
    d ? h(Text, { color: colors.dim }, d) : null,
  );
}

export function VllmMonitorPane({ session, width = 96, onClose, onNotice }) {
  const mgr = session?.modalManager || null;
  const [view, setView] = useState('engine');
  const [hw, setHw] = useState(null);
  const [history, setHistory] = useState([]);
  const [sel, setSel] = useState(0);
  const [draft, setDraft] = useState({});
  const [flash, setFlash] = useState('');
  const [applying, setApplying] = useState(false);
  const lastTsRef = useRef(0);

  useEffect(() => {
    const id = setInterval(() => {
      if (!mgr?.isReady?.()) return;
      mgr
        .sampleHardwareTelemetry()
        .then((snap) => {
          if (!snap) return;
          setHw(snap);
          if (snap.ts && snap.ts !== lastTsRef.current) {
            lastTsRef.current = snap.ts;
            const tps = snap.genWindowTokPerSec ?? snap.specRegimeTokPerSec ?? 0;
            setHistory((prev) => [...prev.slice(-47), tps]);
          }
        })
        .catch(() => {});
    }, 1000);
    id.unref?.();
    return () => clearInterval(id);
  }, [mgr]);

  const st = mgr?.status?.() || null;
  const live = hw || st?.lastHw || null;
  const snap = session?.throughput?.snapshot?.(Date.now()) || null;
  const specParams = st?.specParams || null;
  const engineParams = st?.engineParams || null;
  const ready = Boolean(mgr?.isReady?.());

  const fields = [];
  if (specParams?.effective) {
    const e = specParams.effective;
    fields.push(
      { group: 'sampling', key: 'temperature', label: 'temperature', kind: 'num', value: e.temperature, min: 0, max: 2, step: 0.05, fmt: (v) => Number(v).toFixed(2) },
      { group: 'sampling', key: 'topP', label: 'top_p', kind: 'num', value: e.topP, min: 0.05, max: 1, step: 0.02, fmt: (v) => Number(v).toFixed(2) },
      { group: 'sampling', key: 'topK', label: 'top_k', kind: 'num', value: e.topK, min: -1, max: 512, step: 1, fmt: (v) => (Number(v) <= 0 ? 'full' : String(Math.trunc(v))) },
      { group: 'sampling', key: 'minP', label: 'min_p', kind: 'num', value: e.minP, min: 0, max: 0.5, step: 0.005, fmt: (v) => Number(v).toFixed(3) },
      { group: 'sampling', key: 'typicalP', label: 'typical_p', kind: 'num', value: e.typicalP, min: 0.05, max: 1, step: 0.02, fmt: (v) => Number(v).toFixed(2) },
      { group: 'sampling', key: 'presencePenalty', label: 'presence_penalty', kind: 'num', value: e.presencePenalty, min: -2, max: 2, step: 0.05, fmt: (v) => Number(v).toFixed(2) },
      { group: 'sampling', key: 'repetitionPenalty', label: 'repetition_penalty', kind: 'num', value: e.repetitionPenalty, min: 0.5, max: 2, step: 0.02, fmt: (v) => Number(v).toFixed(2) },
      { group: 'sampling', key: 'reasoningEffort', label: 'reasoning_effort', kind: 'cycle', value: e.reasoningEffort, options: EFFORTS },
    );
  }
  if (engineParams) {
    fields.push(
      { group: 'engine', key: 'gpuMemoryUtilization', label: 'gpu_memory_utilization', kind: 'num', value: engineParams.gpuMemoryUtilization, min: 0.5, max: 0.99, step: 0.01, fmt: (v) => (v == null ? 'auto' : Number(v).toFixed(2)) },
      { group: 'engine', key: 'maxNumSeqs', label: 'max_num_seqs', kind: 'num', value: engineParams.maxNumSeqs, min: 1, max: 512, step: 1, fmt: (v) => (v == null ? 'auto' : String(Math.trunc(v))) },
      { group: 'engine', key: 'maxNumBatchedTokens', label: 'max_num_batched_tokens', kind: 'num', value: engineParams.maxNumBatchedTokens, min: 256, max: 65536, step: 256, fmt: (v) => (v == null ? 'auto' : String(Math.trunc(v))) },
      { group: 'engine', key: 'kvCacheDtype', label: 'kv_cache_dtype', kind: 'cycle', value: engineParams.kvCacheDtype, options: KV_DTYPES, fmt: (v) => v || 'auto' },
      { group: 'engine', key: 'enablePrefixCaching', label: 'enable_prefix_caching', kind: 'bool', value: engineParams.enablePrefixCaching },
      { group: 'engine', key: 'enforceEager', label: 'enforce_eager', kind: 'bool', value: engineParams.enforceEager },
      { group: 'engine', key: 'maxModelLen', label: 'max_model_len', kind: 'num', value: st?.maxModelLen, min: 4096, max: 2097152, step: 16384, fmt: (v) => (v == null ? 'auto' : formatTokens(v)) },
    );
  }
  const effSel = Math.min(sel, Math.max(0, fields.length - 1));

  const adjust = (dir) => {
    const f = fields[effSel];
    if (!f) return;
    const cur = draft[f.key] !== undefined ? draft[f.key] : f.value;
    let next;
    if (f.kind === 'num') {
      const base = cur == null ? (f.key === 'maxModelLen' ? 65536 : f.min) : Number(cur);
      next = Math.max(f.min, Math.min(f.max, Math.round((base + dir * f.step) * 10000) / 10000));
    } else if (f.kind === 'bool') {
      next = !Boolean(cur);
    } else {
      const idx = f.options.indexOf(cur);
      next = f.options[(idx + dir + f.options.length) % f.options.length];
    }
    setDraft((d) => ({ ...d, [f.key]: next }));
  };

  const applyDraft = async () => {
    if (!Object.keys(draft).length || applying) return;
    setApplying(true);
    try {
      const sampling = {};
      const engine = {};
      for (const [k, v] of Object.entries(draft)) {
        const f = fields.find((x) => x.key === k);
        if (f?.group === 'sampling') sampling[k] = v;
        else if (f?.group === 'engine') engine[k] = v;
      }
      if (Object.keys(sampling).length && mgr) await mgr.updateSpecControl(sampling);
      if (Object.keys(engine).length && mgr) {
        const r = mgr.updateEngineParams(engine);
        setFlash(r.pending ? 'engine params staged — apply on next /modal spawn' : 'engine params applied');
      } else if (Object.keys(sampling).length) {
        setFlash('sampling applied live');
      }
      setDraft({});
      onNotice?.(flash || 'vLLM params updated');
    } catch (err) {
      setFlash(`apply failed: ${err.message}`);
    } finally {
      setApplying(false);
    }
  };

  useInput((input, key) => {
    if (key.escape || input === 'q' || (key.ctrl && input === 'v')) {
      onClose();
      return;
    }
    if (key.tab) {
      setView((v) => (v === 'engine' ? 'spec' : v === 'spec' ? 'params' : v === 'params' ? 'logs' : 'engine'));
      setSel(0);
      return;
    }
    if (view !== 'params') return;
    if (key.upArrow || input === 'k') setSel((s) => Math.max(0, s - 1));
    else if (key.downArrow || input === 'j') setSel((s) => Math.min(fields.length - 1, s + 1));
    else if (key.leftArrow || input === 'h') adjust(-1);
    else if (key.rightArrow || input === 'l') adjust(1);
    else if (key.return) applyDraft();
    else if (input === 'r' && mgr) {
      mgr.updateSpecControl({ resetBaseline: true }).catch(() => {});
      setFlash('spec regime baseline reset');
    } else if (input === 'c' && mgr) {
      mgr.updateSpecControl({ clearAll: true }).catch(() => {});
      setDraft({});
      setFlash('sampling overrides cleared');
    }
  });

  const header = h(
    Box,
    { justifyContent: 'space-between' },
    h(
      Text,
      { bold: true, color: colors.accent },
      `vLLM Monitor ${glyphs.bullet} ${view}`,
      st ? h(Text, { color: colors.dim }, `  ${st.gpu?.toUpperCase() || ''} ${glyphs.bullet} ${st.model || ''}${st.speculative ? ` ${glyphs.bullet} ⚡${st.speculative}` : ''}`) : null,
    ),
    h(Text, { color: ready ? colors.ok : colors.warn }, ready ? `● live · TP=${st?.tensorParallel ?? 1} · ctx ${formatTokens(st?.maxModelLen)}` : `○ ${st?.state || 'no worker'}`),
  );

  let body = null;
  if (view === 'engine') {
    const ctxFill = snap?.contextTokens && st?.maxModelLen ? snap.contextTokens / st.maxModelLen : null;
    body = h(
      Box,
      { flexDirection: 'column', marginTop: 1 },
      h(
        Box,
        { flexWrap: 'wrap' },
        tile('GEN TOK/S', fmtRate(live?.genWindowTokPerSec ?? live?.specRegimeTokPerSec), `prompt ${fmtRate(live?.promptWindowTokPerSec)}`),
        tile('TTFT', fmtMs(snap?.ttftMs), `avg ${fmtRate(snap?.avgTps)} · peak ${fmtRate(snap?.peakTps)}`),
        tile('CONTEXT', snap?.contextTokens ? formatTokens(snap.contextTokens) : '—', `of ${formatTokens(st?.maxModelLen)}${ctxFill != null ? ` · ${barStr(ctxFill, 10)}` : ''}`),
        tile('KV CACHE', live?.kvUsagePct != null ? `${live.kvUsagePct.toFixed(1)}%` : '—', `prefix hit ${live?.prefixHitPct != null ? `${live.prefixHitPct.toFixed(1)}%` : '—'}`),
        tile('SEQS', `${live?.runningReqs ?? 0} run`, `${live?.waitingReqs ?? 0} waiting · ${live?.preemptions ?? 0} preempt`),
        tile('GPU', live?.smUtilPct != null ? `${live.smUtilPct}% SM` : '—', `HBM ${live?.hbmBwUtilPct ?? '—'}% · ${live?.vramUsedGiB ?? '—'}/${live?.vramTotalGiB ?? '—'} GiB`),
        tile('POWER', live?.powerW != null ? `${live.powerW} W` : '—', `uptime ${st?.uptimeSec ?? 0}s`),
        tile('TOKENS', snap ? `${snap.totalTokens}` : '—', snap ? `${(snap.durationMs / 1000).toFixed(1)}s turn` : ''),
      ),
      history.length > 1
        ? h(Text, { color: colors.accent }, `gen tok/s  ${renderSparkline(history, { width: Math.max(20, Math.min(64, width - 14)) })}`)
        : h(Text, { color: colors.dim }, 'gen tok/s history appears after the first telemetry polls…'),
      !ready
        ? h(Text, { color: colors.warn }, 'No Modal worker — spawn one with `/modal spawn 1xb200 <model>` (engine params can still be staged in the params tab).')
        : null,
    );
  } else if (view === 'spec') {
    const hasSpec = live && (live.specDraftSteps > 0 || live.specWindowDraftSteps > 0);
    body = h(
      Box,
      { flexDirection: 'column', marginTop: 1 },
      hasSpec
        ? h(
            Box,
            { flexWrap: 'wrap' },
            tile('WINDOW ACCEPT', fmtPct(live.specWindowAcceptRate ?? live.specAcceptRate), `E[L] ${live.specWindowAcceptLen ?? live.specMeanAcceptLen ?? '—'} tok/pass`),
            tile('REGIME ACCEPT', fmtPct(live.specRegimeAcceptRate), `E[L] ${live.specRegimeAcceptLen ?? '—'} · ${live.specRegimeDraftSteps ?? 0} drafts`),
            tile('CUMULATIVE', fmtPct(live.specAcceptRate), `E[L] ${live.specMeanAcceptLen ?? '—'} · ${live.specDraftSteps ?? 0} drafts`),
            tile('TOKENS', `${live.specAcceptedTokens ?? 0} acc`, `of ${live.specDraftTokens ?? 0} drafted`),
            tile('REGIME TOK/S', fmtRate(live.specRegimeTokPerSec), `gen ${fmtRate(live.genWindowTokPerSec)}`),
            tile('ACCEPT BAR', barStr((live.specWindowAcceptRate ?? live.specAcceptRate ?? 0) > 1 ? (live.specWindowAcceptRate ?? live.specAcceptRate) / 100 : (live.specWindowAcceptRate ?? live.specAcceptRate ?? 0), 16), 'window accept rate'),
          )
        : h(Text, { color: colors.dim }, ready ? 'No speculative decode steps yet — acceptance stats appear once the drafter/MTP starts verifying.' : 'No Modal worker — spawn one to see speculative acceptance stats.'),
      h(Text, { color: colors.dim }, 'Window = ~12s sliding · Regime = since last params tweak (r in params tab resets it).'),
    );
  } else if (view === 'params') {
    let lastGroup = '';
    const rows = [];
    fields.forEach((f, i) => {
      if (f.group !== lastGroup) {
        lastGroup = f.group;
        rows.push(
          h(
            Text,
            { key: `g-${f.group}`, bold: true, color: f.group === 'sampling' ? colors.ok : colors.warn },
            f.group === 'sampling' ? 'SAMPLING — live (E2EE /e2ee/spec_control)' : 'ENGINE — staged for next spawn (boot-time only)',
          ),
        );
      }
      const val = draft[f.key] !== undefined ? draft[f.key] : f.value;
      const shown = f.kind === 'bool' ? String(Boolean(val)) : f.fmt ? f.fmt(val) : String(val ?? '—');
      rows.push(
        h(
          Box,
          { key: `f-${f.key}` },
          h(Text, { color: i === effSel ? colors.accent : colors.dim }, i === effSel ? '❯ ' : '  '),
          h(Text, { color: i === effSel ? 'white' : undefined, bold: i === effSel }, pad(f.label, 26)),
          h(Text, { color: draft[f.key] !== undefined ? colors.warn : colors.accent, bold: draft[f.key] !== undefined }, shown),
          draft[f.key] !== undefined ? h(Text, { color: colors.dim }, ' (staged)') : null,
        ),
      );
    });
    body = h(
      Box,
      { flexDirection: 'column', marginTop: 1 },
      ...rows,
      h(
        Text,
        { color: colors.dim },
        `↑/↓ select ${glyphs.bullet} ←/→ adjust ${glyphs.bullet} Enter apply ${glyphs.bullet} r reset regime ${glyphs.bullet} c clear sampling${applying ? ' · applying…' : ''}${flash ? ` · ${flash}` : ''}`,
      ),
    );
  } else {
    const logs = (st?.recentLogs || []).slice(-20);
    body = h(
      Box,
      { flexDirection: 'column', marginTop: 1 },
      h(Text, { color: colors.dim }, `phase: ${inferModalPhase(logs.map((l) => l.line))}`),
      logs.length
        ? logs.map((l, i) =>
            h(Text, { key: i, color: /Error|FATAL/i.test(l.line) ? colors.err : colors.dim, wrap: 'truncate-end' }, l.line),
          )
        : h(Text, { color: colors.dim }, 'No container logs yet — spawn a worker with `/modal spawn`.'),
    );
  }

  return h(
    Box,
    { flexDirection: 'column', borderStyle: 'round', borderColor: colors.accent, paddingX: 1, marginTop: 1 },
    header,
    body,
    h(Text, { color: colors.dim }, `Tab engine/spec/params/logs ${glyphs.bullet} Ctrl+V or Esc close`),
  );
}