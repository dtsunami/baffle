/**
 * Two-Row High-Density Terminal Status Bar (`src/ui/StatusBar.js`).
 *
 * Combines `davai/src/ui/StatusBar.jsx`'s context utilization meter, live `think`/`out` token
 * budget readout, and shortcut hints with `baffle`'s Vault lock state, Sentinel `@sym` counter,
 * Modal E2EE GPU status, Speculative Decode rate, SIP Switchboard, and P2P SAS!
 */
import React from 'react';
import { Box, Text } from 'ink';
import { bar, colors, formatTokens, glyphs, usageColor } from './theme.js';
import { summarizeSessionContextMeter } from '../session/perf_context.js';
import { formatOutBudget, formatThinkBudget } from './budgets.js';

const h = React.createElement;

export function StatusBar({
  session,
  shellMode = false,
  txMode = false,
  perfSnap = null,
  liveSpec = null,
}) {
  const { vault, sanitizer, router, voice, modalManager, agent, cfg, artifacts } = session;
  const ctx = summarizeSessionContextMeter(session);
  const pct = Math.min(100, Math.round(ctx.usagePct || 0));
  const mStatus = modalManager.status();
  const vStatus = voice.status();

  const effThink = mStatus.thinkBudgetTokens ?? cfg?.thinkBudget ?? null;
  const effOut = mStatus.maxTokensOverride ?? cfg?.maxTokens ?? 16384;
  const artCount = artifacts?.items?.length || 0;

  return h(
    Box,
    { flexDirection: 'column', paddingX: 1, marginTop: 1 },
    // Row 1: Security Posture + Active Route/GPU + Context Meter + Budgets
    h(
      Box,
      { justifyContent: 'space-between' },
      h(
        Text,
        { wrap: 'truncate-end' },
        h(Text, { color: vault.unlocked ? colors.ok : colors.warn, bold: true }, vault.unlocked ? '🔓vault' : '🔒vault'),
        session.name
          ? h(Text, { color: colors.accent, bold: true }, ` ${glyphs.bullet} ${session.tabTitle}`)
          : null,
        h(Text, { color: colors.dim }, ` ${glyphs.bullet} `),
        h(Text, { color: colors.accent }, `obf:${sanitizer.level}(${sanitizer.symbolCount} @sym)`),
        cfg?.sovereignOnly ? h(Text, { color: colors.ok, bold: true }, ` ${glyphs.bullet} SOVEREIGN`) : null,
        cfg?.codeMode ? h(Text, { color: colors.op }, ` ${glyphs.bullet} tx`) : null,
        shellMode ? h(Text, { color: colors.ok, bold: true }, ` ${glyphs.bullet} $sh`) : null,
        txMode ? h(Text, { color: colors.op, bold: true }, ` ${glyphs.bullet} tx-repl`) : null,
        cfg?.yolo ? h(Text, { color: colors.warn, bold: true }, ` ${glyphs.bullet} YOLO`) : null,
        cfg?.agenticMode === 'boost'
          ? h(
              Text,
              { color: colors.accent },
              ` ${glyphs.bullet} 🌲boost(${cfg.boostTrunks || 4}x${cfg.boostLeaves || 4})`,
            )
          : cfg?.agenticMode === 'shard'
            ? h(Text, { color: colors.accent }, ` ${glyphs.bullet} 🗺shard`)
            : null,
        h(Text, { color: colors.dim }, ` ${glyphs.bullet} `),
        mStatus.state === 'spawning'
          ? h(
              Text,
              { color: colors.warn },
              `modal-e2ee(${mStatus.gpu})[spawning…]/${mStatus.model}${mStatus.lora ? `+${mStatus.lora}` : ''}`,
            )
          : h(Text, { bold: true }, `${router.name}/${router.model}`),
        mStatus.state === 'ready'
          ? h(Text, { color: colors.ok }, ` [E2EE:${mStatus.gpu.toUpperCase()}]`)
          : null,
        router.chaffCount > 0 ? h(Text, { color: colors.op }, ` +${router.chaffCount}chaff`) : null,
        vStatus.registered ? h(Text, { color: colors.ok }, ` ${glyphs.bullet} sip:REG`) : null,
        session.p2pSession ? h(Text, { color: colors.ok }, ` ${glyphs.bullet} P2P[${session.p2pSession.sas}]`) : null,
      ),
      h(
        Text,
        { wrap: 'truncate-end' },
        h(Text, { color: colors.op }, `think:${formatThinkBudget(effThink)}`),
        h(Text, { color: colors.dim }, ` out:${formatOutBudget(effOut)} `),
        h(Text, { color: usageColor(pct) }, bar(pct / 100, 10)),
        h(
          Text,
          { color: colors.dim },
          ` ${formatTokens(ctx.totalTokens)}/${formatTokens(ctx.windowTokens)} (${pct}%)`,
        ),
      ),
    ),
    // Row 2: Live Perf + Shortcut Ribbon
    h(
      Box,
      { justifyContent: 'space-between' },
      h(
        Text,
        { color: colors.dim, wrap: 'truncate-end' },
        `${agent.stats.turns}t ${agent.stats.ops}ops`,
        agent.stats.autoContinues > 0
          ? h(Text, { color: colors.warn }, ` ${glyphs.bullet} ↻${agent.stats.autoContinues}cont`)
          : null,
        perfSnap?.tps > 0
          ? h(Text, { color: colors.accent }, ` ${glyphs.bullet} ${perfSnap.tps.toFixed(0)} tok/s`)
          : null,
        liveSpec?.specAcceptRate != null
          ? h(
              Text,
              { color: (liveSpec.specAcceptRate > 1 ? liveSpec.specAcceptRate : liveSpec.specAcceptRate * 100) >= 35 ? colors.ok : colors.warn },
              ` ${glyphs.bullet} ⚡spec:${(liveSpec.specAcceptRate > 1 ? liveSpec.specAcceptRate : liveSpec.specAcceptRate * 100).toFixed(0)}%` +
                (liveSpec.specMeanAcceptLen != null ? `(${liveSpec.specMeanAcceptLen}t/p)` : ''),
            )
          : null,
        artCount > 0 ? h(Text, { color: colors.accent }, ` ${glyphs.bullet} ${artCount} art`) : null,
        agent.pendingTx?.length > 0
          ? h(Text, { color: colors.op }, ` ${glyphs.bullet} ${agent.pendingTx.length} tx queued`)
          : null,
        session.monitorUrl
          ? h(
              Text,
              { color: colors.ok },
              ` ${glyphs.bullet} web:${session.monitorUrl}${session.monitorSrv?.webAuthEnabled ? '🔒' : ''}`,
            )
          : null,
      ),
      h(
        Text,
        { color: colors.dim, wrap: 'truncate-end' },
        `Ctrl+G $sh ${glyphs.bullet} Ctrl+X tx ${glyphs.bullet} Ctrl+T tps ${glyphs.bullet} Ctrl+K ctx ${glyphs.bullet} Ctrl+A art ${glyphs.bullet} Alt+↑/↓ think`,
      ),
    ),
  );
}