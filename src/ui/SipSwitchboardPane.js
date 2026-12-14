/**
 * Interactive Ink TUI Adversarial SIP Switchboard, Thread Log Viewer & Agent Attacher
 * (`src/ui/SipSwitchboardPane.js`).
 *
 * Keyboard controls:
 *   - `↑` / `↓`       : Navigate call / notification / maneuver threads
 *   - `Enter` / `Tab` : Toggle expanded event log for selected thread
 *   - `a`             : Attach live Baffle Agent to selected thread
 *   - `f`             : Forward active SIP call to configured cell phone
 *   - `b` / `w`       : Add selected thread's number to Blocklist (`b`) or Allowlist (`w`)
 *   - `s`             : Cycle adversarial screening mode
 *   - `t`             : Simulate an inbound test call through the shield
 *   - `Esc` / `q`     : Close Switchboard pane
 */
import React, { useState, useEffect } from 'react';
import { Box, Text, useInput } from 'ink';
import { SCREENING_MODES } from '../channels/voice/switchboard.js';
import { checkSipInstallReadiness } from '../channels/voice/install_wizard.js';

const h = React.createElement;

export function SipSwitchboardPane({ session, onClose, onAttachThread }) {
  const { voice, switchboard, vault } = session;
  const [, setTick] = useState(0);
  const [selectedIdx, setSelectedIdx] = useState(0);
  const [showLog, setShowLog] = useState(true);
  const [banner, setBanner] = useState('');

  useEffect(() => {
    if (!switchboard) return undefined;
    const onEv = () => setTick((t) => t + 1);
    switchboard.on('event', onEv);
    return () => switchboard.off('event', onEv);
  }, [switchboard]);

  const threads = switchboard ? switchboard.listThreads({ limit: 20 }) : [];
  const clampedIdx = Math.max(0, Math.min(selectedIdx, Math.max(0, threads.length - 1)));
  const selectedSummary = threads[clampedIdx] || null;
  const selectedFull = selectedSummary && switchboard ? switchboard.getThread(selectedSummary.id) : null;
  const vStatus = voice.status();
  const sbCfg = switchboard ? switchboard.publicConfig() : {};
  const readiness = checkSipInstallReadiness({ vault, switchboard });

  useInput((input, key) => {
    if (key.escape || input === 'q') {
      onClose?.();
      return;
    }
    if (key.upArrow) {
      setSelectedIdx((i) => Math.max(0, i - 1));
      return;
    }
    if (key.downArrow) {
      setSelectedIdx((i) => Math.min(Math.max(0, threads.length - 1), i + 1));
      return;
    }
    if (key.return || key.tab) {
      setShowLog((v) => !v);
      return;
    }
    if (input === 'a' && selectedSummary && switchboard) {
      setBanner(`Attaching Baffle Agent to ${selectedSummary.id}…`);
      if (onAttachThread) {
        onClose?.();
        onAttachThread(selectedSummary.id);
      } else {
        switchboard
          .attachAgentToThread(selectedSummary.id, { session })
          .then(() => setBanner(`✓ Baffle Agent attached to ${selectedSummary.id}`))
          .catch((e) => setBanner(`✗ Attach failed: ${e.message}`));
      }
      return;
    }
    if (input === 'b' && selectedSummary?.remote && switchboard) {
      try {
        switchboard.updateBook('blocklist', selectedSummary.remote, { label: selectedSummary.callerName || 'Blocked from TUI' });
        setBanner(`✓ Blocked ${selectedSummary.remote} (pre-answer SIP 603)`);
        setTick((t) => t + 1);
      } catch (e) {
        setBanner(`✗ ${e.message}`);
      }
      return;
    }
    if (input === 'w' && selectedSummary?.remote && switchboard) {
      try {
        switchboard.updateBook('allowlist', selectedSummary.remote, { name: selectedSummary.callerName || 'Allowed from TUI' });
        setBanner(`✓ Allowlisted ${selectedSummary.remote}`);
        setTick((t) => t + 1);
      } catch (e) {
        setBanner(`✗ ${e.message}`);
      }
      return;
    }
    if (input === 's' && switchboard) {
      const idx = SCREENING_MODES.indexOf(sbCfg.screeningMode);
      const nextMode = SCREENING_MODES[(idx + 1) % SCREENING_MODES.length];
      switchboard
        .updateConfig({ screeningMode: nextMode })
        .then(() => {
          setBanner(`✓ Screening policy → ${nextMode}`);
          setTick((t) => t + 1);
        })
        .catch((e) => setBanner(`✗ ${e.message}`));
      return;
    }
    if (input === 'f') {
      voice
        .forwardToCell()
        .then((r) => setBanner(`✓ Forwarded call ${r.callId} to cell (${r.method})`))
        .catch((e) => setBanner(`✗ ${e.message}`));
      return;
    }
    if (input === 't' && switchboard) {
      switchboard
        .evaluateInboundCall({
          from: '+14155550142',
          callerName: 'Simulated Caller',
          dtmfDigit: '1',
          source: 'simulated',
        })
        .then((res) => {
          setBanner(`✓ Simulated call → ${res.action} (thread ${res.threadId})`);
          setSelectedIdx(0);
          setTick((t) => t + 1);
        })
        .catch((e) => setBanner(`✗ ${e.message}`));
    }
  });

  const books = switchboard ? switchboard.listBooks() : { blocklist: [], allowlist: [], vip: [] };

  return h(
    Box,
    {
      flexDirection: 'column',
      borderStyle: 'round',
      borderColor: 'cyan',
      paddingX: 1,
      marginTop: 1,
    },
    h(
      Box,
      { justifyContent: 'space-between' },
      h(
        Text,
        { bold: true, color: 'cyan' },
        `🛡️ Baffle Adversarial SIP Switchboard & Cell Forwarder (${readiness.completedCount}/${readiness.totalCount} setup checks ok)`,
      ),
      h(Text, { color: 'gray' }, '[↑/↓] select · [a] attach agent · [b] block · [w] allow · [s] mode · [t] test · [Esc] close'),
    ),
    h(
      Text,
      { color: 'white' },
      `  Trunk: ${vStatus.mode}${vStatus.registered ? ` REGISTERED @ ${vStatus.server}` : ' (ephemeral idle)'} · ` +
        `Shield: ${sbCfg.screeningMode || 'gate-then-forward'} · ` +
        `Cell Forward: ${sbCfg.cellForwardEnabled && sbCfg.cellNumberMasked ? `ON → ${sbCfg.cellNumberMasked}` : 'OFF (/sip forward <cell>)'} · ` +
        `Push: ${sbCfg.ntfyEnabled ? 'ntfy ON' : sbCfg.webhookUrl ? 'webhook ON' : 'off'} · ` +
        `Books: ${books.vip.length} VIP / ${books.allowlist.length} allow / ${books.blocklist.length} blocked`,
    ),
    banner ? h(Text, { color: 'yellow' }, `  ${banner}`) : null,
    h(
      Box,
      { flexDirection: 'column', marginTop: 1 },
      h(Text, { bold: true, color: 'cyan' }, `  Threads (${threads.length}):`),
      ...(threads.length === 0
        ? [
            h(
              Text,
              { key: 'empty', color: 'gray' },
              '    No call or notification threads yet — press [t] to test-simulate an inbound call or run `/sip setup`.',
            ),
          ]
        : threads.slice(0, 8).map((thr, idx) => {
            const active = idx === clampedIdx;
            const badge =
              thr.status === 'blocked' || thr.status === 'rejected'
                ? '✗'
                : thr.forwardedToCell
                  ? '📲'
                  : thr.agentAttached
                    ? '🤖'
                    : '📞';
            return h(
              Text,
              {
                key: thr.id,
                color: active ? 'cyan' : thr.status === 'blocked' ? 'red' : 'white',
                bold: active,
              },
              `  ${active ? '❯' : ' '} ${badge} ${thr.id.padEnd(18)} [${String(thr.status).padEnd(17)}] ${String(thr.subject || thr.remote).slice(0, 36).padEnd(36)} (${thr.eventCount} ev${thr.agentAttached ? ` · agent:${thr.agentState}` : ''})`,
            );
          })),
    ),
    showLog && selectedFull
      ? h(
          Box,
          {
            flexDirection: 'column',
            borderStyle: 'single',
            borderColor: 'gray',
            paddingX: 1,
            marginTop: 1,
          },
          h(
            Text,
            { bold: true, color: 'green' },
            `Thread Log: ${selectedFull.id} · ${selectedFull.kind} · ${selectedFull.remote} (${selectedFull.callerName || 'unknown'})` +
              (selectedFull.forwardedToCell ? ' · FORWARDED TO CELL' : '') +
              (selectedFull.agentAttached ? ` · AGENT ${String(selectedFull.agentState).toUpperCase()}` : ''),
          ),
          ...(selectedFull.events || []).slice(-8).map((ev) =>
            h(
              Text,
              { key: ev.seq, color: ev.type?.includes('blocked') || ev.type?.includes('error') ? 'red' : 'gray', wrap: 'truncate-end' },
              `  #${String(ev.seq).padStart(2)} ${String(ev.ts).slice(11, 19)} [${ev.type}] ${ev.detail || ev.title || ''}`,
            ),
          ),
        )
      : null,
  );
}