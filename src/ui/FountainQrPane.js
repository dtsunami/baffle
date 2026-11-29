/**
 * Live Animated TUI Luby-Transform Fountain-QR & Connection-Aware Pocket Onboarding Pane (`src/ui/FountainQrPane.js`).
 *
 * Pure ESM `React.createElement` (zero transpiler / zero `esbuild` binary dependency!).
 *
 * Supports three flows:
 *   1. `dualQr` (`/sync pocket`): displays BOTH the Pocket HTTPS QR and Optional iOS Root CA QR,
 *      with a live green indicator the moment the phone connects.
 *   2. `awaitClient` + `stream` (`/sync` / `/sync fountain`): displays the Pocket onboarding QR
 *      until the phone actually opens Baffle Pocket (`/api/client-ready`), then AUTOMATICALLY
 *      switches in-place to the animated Luby-Transform Fountain-QR stream (or Space/Enter to
 *      skip straight to streaming if Pocket is already open offline!).
 *   3. `awaitClient` + `onConnectedProceed` (`/sync pickup` / `/sync dropoff`): displays the
 *      Pocket QR until the phone connects (or Space/Enter), then triggers the acoustic beam!
 */
import React, { useState, useEffect } from 'react';
import { Box, Text, useInput } from 'ink';

const h = React.createElement;

export function FountainQrPane({ fountainState, onClose }) {
  const needsConnect = Boolean(fountainState.awaitClient && fountainState.srv);
  const needsMic = Boolean(fountainState.awaitMic && fountainState.srv);
  const [phase, setPhase] = useState(() => {
    if (needsConnect) {
      return fountainState.srv.clientCount > 0 && needsMic ? 'await-mic' : 'await-client';
    }
    if (needsMic) return 'await-mic';
    return fountainState.stream ? 'streaming' : 'static';
  });
  const [clientInfo, setClientInfo] = useState(() =>
    fountainState.srv?.clientCount > 0 ? { mode: 'connected', secure: true, ua: '' } : null,
  );
  const [completedInfo, setCompletedInfo] = useState(null);
  const [frame, setFrame] = useState(() => (fountainState.stream ? fountainState.stream.nextFrame() : null));

  // Subscribe to phone connection (`/api/client-ready`), live mic capture (`/api/mic-listening`),
  // and Fountain 100% completion (`/api/fountain-complete`)
  useEffect(() => {
    const srv = fountainState.srv;
    if (!srv) return undefined;
    let proceeded = false;
    const fireProceed = (payload) => {
      if (proceeded || !fountainState.onConnectedProceed) return;
      proceeded = true;
      setTimeout(() => fountainState.onConnectedProceed(payload), 0);
    };

    const advanceOnConnect = (info) => {
      setClientInfo(info);
      setPhase((cur) => {
        if (cur !== 'await-client') return cur;
        if (needsMic) return 'await-mic';
        if (fountainState.onConnectedProceed) {
          fireProceed(info);
          return cur;
        }
        return fountainState.stream ? 'streaming' : cur;
      });
    };

    if (srv.clientCount > 0) {
      advanceOnConnect({ mode: 'connected', secure: true, ua: '' });
    }
    if (needsMic && srv.micListeningCount > 0) {
      fireProceed({ micLive: true });
    }

    const offClient = srv.onClientReady?.(advanceOnConnect);
    const offMic = needsMic
      ? srv.onMicListening?.((micInfo) => {
          fireProceed({ ...micInfo, micLive: true });
        })
      : null;

    const offDone = srv.onFountainComplete?.((done) => {
      setCompletedInfo(done);
      fountainState.onFountainDone?.(done);
    });

    return () => {
      offClient?.();
      offMic?.();
      offDone?.();
    };
  }, [fountainState, needsMic, phase]);

  // Animate Fountain-QR frames at ~4.2 fps (`240ms`) so phone camera rolling shutter never catches torn frames
  useEffect(() => {
    if (phase !== 'streaming' || !fountainState.stream || completedInfo) return undefined;
    const timer = setInterval(() => {
      setFrame(fountainState.stream.nextFrame());
    }, 240);
    return () => clearInterval(timer);
  }, [phase, fountainState, completedInfo]);

  useInput((input, key) => {
    if (key.escape || input === 'q' || (key.ctrl && input === 'c')) {
      fountainState.onCancel?.();
      onClose();
      return;
    }
    // Allow skipping the onboarding QR / mic beacon wait if Pocket is running in offline/Airplane mode
    if ((phase === 'await-client' || phase === 'await-mic') && (input === ' ' || key.return)) {
      if (fountainState.onConnectedProceed) {
        fountainState.onConnectedProceed({ skipped: true });
      } else if (fountainState.stream) {
        setPhase('streaming');
      }
    }
  });

  // 1. Waiting for phone to scan Pocket QR & (for acoustic coupler) arm its microphone
  if (phase === 'await-client' || phase === 'await-mic' || phase === 'static') {
    const qrText = fountainState.dualQr || fountainState.staticQr || '';
    const borderColor = phase === 'await-mic' || clientInfo ? 'green' : 'cyan';
    const btnName = fountainState.micButtonLabel || 'Acoustic Sync';
    return h(
      Box,
      { flexDirection: 'column', borderStyle: 'round', borderColor, paddingX: 1, marginTop: 1 },
      h(
        Text,
        { bold: true, color: borderColor },
        phase === 'await-mic'
          ? `Step 2/2 · Phone Connected — Tap "${btnName}" on Phone Now!`
          : fountainState.title || 'Baffle Pocket — Scan QR with Phone Camera',
      ),
      fountainState.subtitle ? h(Text, { color: 'gray' }, fountainState.subtitle) : null,
      phase === 'await-mic'
        ? h(
            Text,
            { bold: true, color: 'green' },
            `✓ Page loaded (${clientInfo?.secure !== false ? 'HTTPS Secure Context' : 'HTTP — tap Open HTTPS on phone first!'}) · Waiting for you to tap "${btnName}" (& Allow Mic) — Rig will chirp the instant mic starts listening!`,
          )
        : clientInfo
          ? h(
              Text,
              { bold: true, color: 'green' },
              `✓ Phone connected (${clientInfo.secure ? 'HTTPS Secure Context' : 'HTTP — tap Open HTTPS on phone'})!`,
            )
          : phase === 'await-client'
            ? h(
                Text,
                { color: 'yellow' },
                '⏳ Waiting for phone to open Baffle Pocket…',
              )
            : null,
      h(Box, { marginY: 1 }, h(Text, { color: 'black', backgroundColor: 'white' }, qrText)),
      h(
        Text,
        { color: 'yellow' },
        phase === 'await-mic'
          ? `Keeping Rig A's tab or Offline on phone? Tap "${btnName}" on phone FIRST, then press [Space / Enter] here to chirp · [Esc / q] to cancel`
          : phase === 'await-client'
            ? `Keeping Rig A's tab or Offline on phone? Tap "${btnName}" on phone FIRST, then press [Space / Enter] here to chirp · [Esc / q] to cancel`
            : 'Press [Esc / q] to close server',
      ),
    );
  }

  // 2. Active Animated Luby-Transform Fountain-QR Stream (solid white paper background, black QR ink!)
  return h(
    Box,
    {
      flexDirection: 'column',
      borderStyle: 'round',
      borderColor: completedInfo ? 'green' : 'magenta',
      paddingX: 1,
      marginTop: 1,
    },
    h(
      Text,
      { bold: true, color: completedInfo ? 'green' : 'magenta' },
      completedInfo
        ? `✓ Fountain-QR Sync 100% Complete on Phone (${completedInfo.bytes} B received)!`
        : `Animated Fountain-QR Optical Downlink · Tag #${fountainState.stream.tag} · ${fountainState.stream.totalBytes} B (${fountainState.stream.K} slices)`,
    ),
    h(
      Text,
      { color: clientInfo ? 'green' : 'gray' },
      completedInfo
        ? 'Encrypted bundle stored in Baffle Pocket — press [Esc / q] to close.'
        : clientInfo
          ? `✓ Phone connected! Tap "Start Camera Scan" on phone — any ${fountainState.stream.K + 2} droplets completes transfer.`
          : `Point Baffle Pocket phone camera at terminal — any ${fountainState.stream.K + 2} droplets completes transfer.`,
    ),
    !completedInfo && frame
      ? h(Text, { color: 'cyan' }, `Droplet #${frame.seq} · QR ${frame.qrSize}×${frame.qrSize}`)
      : null,
    !completedInfo && frame
      ? h(Box, { marginY: 1 }, h(Text, { color: 'black', backgroundColor: 'white' }, frame.ascii))
      : null,
    h(Text, { color: 'yellow' }, 'Press [Esc / q] to close'),
  );
}