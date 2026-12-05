/**
 * Interactive 3DGS-Style Live LoRA SFT + DPO Training Studio Overlay (`src/ui/ForgeTrainPane.js`).
 *
 * Modeled on `blenderbot` 3DGS Splat Telemetry & Live Mid-Run Control:
 *   - Real-time Unicode Loss / EMA / DPO Reward Margin Sparklines (`▁▂▃▄▅▆▇█`)
 *   - Live Progress Bar, ETA, `ms/step`, VRAM gauge (`GiB / Total`), and running `$` GPU burn
 *   - Segregated scrolling container log viewport (zero TUI scrollback pollution!)
 *   - Live Single-Key Mid-Train Controls (`modal.Dict("baffle-forge-ctl")`):
 *       [p] Pause / Resume · [c] Save Checkpoint Now · [s] Stop Early & Save Adapter
 *       [n] Finish SFT -> Jump to DPO · [ [ / ] ] Scale LR 0.5x / 1.5x · [K] Hard Kill
 */
import React, { useState, useEffect } from 'react';
import { Box, Text, useInput } from 'ink';
import Spinner from 'ink-spinner';

const h = React.createElement;
const SPARK_GLYPHS = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];

export function renderSparkline(values, width = 36) {
  if (!values || !values.length) return '·'.repeat(Math.min(width, 16));
  const tail = values.slice(-width);
  const lo = Math.min(...tail);
  const hi = Math.max(...tail);
  const span = hi - lo;
  return tail
    .map((v) => {
      if (span < 1e-9) return SPARK_GLYPHS[3];
      const idx = Math.max(0, Math.min(7, Math.round(((v - lo) / span) * 7)));
      return SPARK_GLYPHS[idx];
    })
    .join('');
}

function renderBar(done, total, width = 26) {
  const frac = total > 0 ? Math.max(0, Math.min(1, done / total)) : 0;
  const filled = Math.round(frac * width);
  return '█'.repeat(filled) + '░'.repeat(Math.max(0, width - filled));
}

function fmtSec(sec) {
  if (!Number.isFinite(sec) || sec < 0) return '—';
  const s = Math.round(sec);
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${m}m${String(rem).padStart(2, '0')}s`;
}

export function ForgeTrainPane({ controller, onClose, onHotSpawn }) {
  const [snap, setSnap] = useState(() => controller.snapshot());

  useEffect(() => {
    const onUp = (next) => setSnap({ ...next });
    controller.on('update', onUp);
    return () => controller.off('update', onUp);
  }, [controller]);

  useInput((input, key) => {
    const finished = snap.state === 'done' || snap.state === 'error';
    if (finished) {
      if (input === 'h' && snap.doneMeta && onHotSpawn) {
        const name = snap.doneMeta.adapterName;
        onClose();
        onHotSpawn(name);
        return;
      }
      if (key.escape || input === 'q' || key.return) {
        onClose();
      }
      return;
    }

    if (input === 'p') {
      controller.togglePause().catch(() => {});
    } else if (input === 'c') {
      controller.saveCheckpoint().catch(() => {});
    } else if (input === 's') {
      controller.stopEarlyAndSave().catch(() => {});
    } else if (input === 'n') {
      controller.skipCurrentPhase().catch(() => {});
    } else if (input === '[') {
      controller.scaleLr(0.7).catch(() => {});
    } else if (input === ']') {
      controller.scaleLr(1.4).catch(() => {});
    } else if (input === 'K' || (key.ctrl && input === 'c')) {
      controller.hardKill().finally(() => onClose());
    } else if (key.escape) {
      // Detach overlay into background without killing GPU, or close if finished
      onClose();
    }
  });

  const isDpo = snap.stage.startsWith('dpo') || (snap.dpoTicks.length > 0 && snap.stage === 'done');
  // cDPO warmup: the phase flips before the first DPO tick (TRL re-tokenizes pairs, then step 1 ~= 60s). Keep
  // the finished SFT step/bar on screen instead of rendering a 0/0 bar with no ETA and $0.000 burn.
  const dpoWarmup = isDpo && snap.dpoTicks.length === 0;
  const ticks = isDpo && snap.dpoTicks.length ? snap.dpoTicks : snap.sftTicks;
  const last = ticks[ticks.length - 1] || null;
  const step = last?.step || 0;
  const total = last?.total_steps || snap.smokeSteps || 0;
  const pct = total > 0 ? ((step / total) * 100).toFixed(1) : '0.0';

  // Steady-state step duration (skipping step 1 JIT compile spike if >1 steps available)
  const steadyTicks = ticks.length > 1 ? ticks.slice(1) : ticks;
  const avgStepSec = steadyTicks.length
    ? steadyTicks.reduce((acc, t) => acc + (t.step_ms || 0) / 1000, 0) / steadyTicks.length
    : 0;
  const etaSec = total > step && avgStepSec > 0 ? (total - step) * avgStepSec : null;

  const sftLossSpark = renderSparkline(snap.sftTicks.map((t) => t.loss_ema ?? t.loss), 34);
  const dpoMarginSpark = renderSparkline(snap.dpoTicks.map((t) => t.reward_margin ?? -t.loss), 34);
  const probeTicks = (snap.probeTicks || []).filter((p) => !p.error);
  const probeSpark = renderSparkline(probeTicks.map((p) => p.protocol_ok_rate ?? 0), 34);
  const lastProbe = probeTicks[probeTicks.length - 1] || null;

  const borderColor =
    snap.state === 'done'
      ? 'green'
      : snap.state === 'error'
        ? 'red'
        : snap.paused
          ? 'yellow'
          : 'cyan';

  return h(
    Box,
    {
      flexDirection: 'column',
      borderStyle: 'round',
      borderColor,
      paddingX: 1,
      marginTop: 1,
    },
    // Header Row
    h(
      Box,
      { justifyContent: 'space-between' },
      h(
        Text,
        { bold: true, color: borderColor },
        snap.state === 'done'
          ? `✓ Baffle Forge Complete — ${snap.adapterName}`
          : snap.state === 'error'
            ? `✗ Baffle Forge Error — ${snap.error}`
            : snap.paused
              ? `⏸ PAUSED · Baffle Forge Studio [${snap.jobId}]`
              : ['⚡ ', h(Spinner, { key: 'sp', type: 'dots' }), ` Baffle Forge Live Studio · ${snap.adapterName}`],
      ),
      h(
        Text,
        { color: 'gray' },
        `${snap.gpuInfo?.name || snap.gpu.toUpperCase()}` +
          (snap.gpuInfo?.vramGiB ? ` (${snap.lastAnyTick?.vram_gib ?? last?.vram_gib ?? snap.modelInfo?.reservedGiB ?? 0}/${snap.gpuInfo.vramGiB} GiB)` : '') +
          ` · $${(snap.doneMeta?.costUsd ?? snap.lastAnyTick?.cost_usd ?? last?.cost_usd ?? 0).toFixed(3)}`,
      ),
    ),

    // Stage & Progress Bar
    h(
      Box,
      { marginTop: 0 },
      h(
        Text,
        { color: 'white' },
        `Phase: `,
        h(Text, { bold: true, color: 'magenta' }, snap.stage.toUpperCase()),
        total > 0
          ? `  [${renderBar(step, total, 24)}] ${step}/${total} (${pct}%)` +
              (avgStepSec > 0 ? ` · ${avgStepSec.toFixed(1)}s/it` : '') +
              (etaSec !== null ? ` · ETA ${fmtSec(etaSec)}` : '') +
              (dpoWarmup ? ' · DPO warmup (building preference pairs)' : '')
          : '',
        snap.modelInfo
          ? ` · LoRA ${(snap.modelInfo.trainableParams / 1e6).toFixed(1)}M (${snap.loraRank}r${snap.modelInfo.resumed ? ', RESUMED' : ''})`
          : '',
      ),
    ),

    // Live Metrics + Sparklines
    snap.sftTicks.length > 0
      ? h(
          Text,
          { color: 'cyan' },
          `  SFT Loss : ${sftLossSpark}  raw=${snap.sftTicks[snap.sftTicks.length - 1].loss.toFixed(4)} ` +
            `ema=${snap.sftTicks[snap.sftTicks.length - 1].loss_ema.toFixed(4)} ` +
            `‖∇‖=${snap.sftTicks[snap.sftTicks.length - 1].grad_norm} ` +
            `lr=${snap.sftTicks[snap.sftTicks.length - 1].lr.toExponential(2)}` +
            (snap.lrScale !== 1.0 ? ` (${snap.lrScale}×)` : ''),
        )
      : null,
    snap.dpoTicks.length > 0
      ? h(
          Text,
          { color: 'green' },
          `  DPO Pref : ${dpoMarginSpark}  loss=${snap.dpoTicks[snap.dpoTicks.length - 1].loss.toFixed(4)} ` +
            `margin=${snap.dpoTicks[snap.dpoTicks.length - 1].reward_margin ?? '—'} ` +
            `acc=${((snap.dpoTicks[snap.dpoTicks.length - 1].reward_acc ?? 0) * 100).toFixed(0)}%`,
        )
      : null,

    // Zero-Gradient In-Loop Protocol Probe (`--probe-every N`).
    // Structural subset of `forge eval` — reads optimistically high, so track the TREND not the value.
    lastProbe
      ? h(
          Text,
          { color: 'magenta' },
          `  Probe ok : ${probeSpark}  proto=${((lastProbe.protocol_ok_rate ?? 0) * 100).toFixed(0)}% ` +
            `payload=${((lastProbe.payload_ok_rate ?? 0) * 100).toFixed(0)}% ` +
            `sent=${((lastProbe.sentinel_ok_rate ?? 0) * 100).toFixed(0)}%` +
            (lastProbe.bleed_count ? ` bleed=${lastProbe.bleed_count}` : '') +
            ` @${lastProbe.step} (n=${lastProbe.n})`,
        )
      : null,

    // Done Summary Banner
    snap.doneMeta
      ? h(
          Box,
          { flexDirection: 'column', marginTop: 1 },
          h(
            Text,
            { color: 'green' },
            `  Saved -> /cache/loras/${snap.doneMeta.adapterName}` +
              (snap.doneMeta.mergedPath ? ` + merged 16-bit (${snap.doneMeta.mergedPath})` : '') +
              ` · ${snap.doneMeta.elapsedSec}s ($${snap.doneMeta.costUsd})`,
          ),
        )
      : null,

    // Segregated Scrolling Container Log Viewport (last 6 lines)
    snap.logs.length > 0
      ? h(
          Box,
          {
            flexDirection: 'column',
            borderStyle: 'single',
            borderColor: 'gray',
            paddingX: 1,
            marginTop: 1,
          },
          ...snap.logs.slice(-6).map((ln, idx) =>
            h(Text, { key: idx, color: 'gray', wrap: 'truncate-end' }, ln),
          ),
        )
      : null,

    // Interactive Control Bar
    h(
      Box,
      { marginTop: 0 },
      snap.state === 'done' || snap.state === 'error'
        ? h(
            Text,
            { color: 'yellow' },
            snap.doneMeta && onHotSpawn
              ? '[h] Hot-Spawn Tuned Adapter on E2EE Modal Now · [Enter / Esc / q] Close Studio'
              : '[Enter / Esc / q] Close Studio',
          )
        : h(
            Text,
            { color: 'yellow' },
            '[p] Pause/Resume · [c] Save Ckpt · [n] Next Phase (SFT→DPO) · [s] Stop Early & Save · [ / ] LR ± · [Esc] Hide Overlay · [Shift+K] Abort',
          ),
    ),
  );
}