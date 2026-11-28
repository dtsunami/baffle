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
  const [phase, setPhase] = useState(() => (needsConnect ? 'await-client' : fountainState.stream ? 'streaming' : 'static'));
  const [clientInfo, setClientInfo] = useState(null);
  const [completedInfo, setCompletedInfo] = useState(null);
  const [frame, setFrame] = useState(() => (fountainState.stream ? fountainState.stream.nextFrame() : null));

  // Subscribe to phone connection (`/api/client-ready`) & Fountain 100% completion (`/api/fountain-complete`)
  useEffect(() => {
    const srv = fountainState.srv;
    if (!srv) return undefined;

    const advanceOnConnect = (info) => {
      setClientInfo(info);
      setPhase((cur) => {
        if (cur !== 'await-client') return cur;
        if (fountainState.onConnectedProceed) {
          setTimeout(() => fountainState.onConnectedProceed(info), 0);
          return cur;
        }
        return fountainState.stream ? 'streaming' : cur;
      });
    };

    if (srv.clientCount > 0) {
      advanceOnConnect({ mode: 'connected', secure: true, ua: '' });
    }

    const offClient = srv.onClientReady?.(advanceOnConnect);

    const offDone = srv.onFountainComplete?.((done) => {
      setCompletedInfo(done);
      fountainState.onFountainDone?.(done);
    });

    return () => {
      offClient?.();
      offDone?.();
    };
  }, [fountainState, phase]);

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
    // Allow skipping the onboarding QR wait if Pocket is already open offline on the phone
    if (phase === 'await-client' && (input === ' ' || key.return)) {
      if (fountainState.onConnectedProceed) {
        fountainState.onConnectedProceed({ skipped: true });
      } else if (fountainState.stream) {
        setPhase('streaming');
      }
    }
  });

  // 1. Waiting for phone to scan Pocket QR before starting sync (or static `/sync pocket` dual-QR)
  if (phase === 'await-client' || phase === 'static') {
    const qrText = fountainState.dualQr || fountainState.staticQr || '';
    const borderColor = clientInfo ? 'green' : 'cyan';
    return h(
      Box,
      { flexDirection: 'column', borderStyle: 'round', borderColor, paddingX: 1, marginTop: 1 },
      h(
        Text,
        { bold: true, color: borderColor },
        fountainState.title || 'Baffle Pocket — Scan QR with Phone Camera',
      ),
      fountainState.subtitle ? h(Text, { color: 'gray' }, fountainState.subtitle) : null,
      clientInfo
        ? h(
            Text,
            { bold: true, color: 'green' },
            `✓ Phone connected (${clientInfo.secure ? 'HTTPS Secure Context' : 'HTTP — tap Open HTTPS on phone'})!`,
          )
        : phase === 'await-client'
          ? h(
              Text,
              { color: 'yellow' },
              '⏳ Waiting for phone to open Baffle Pocket… (auto-continues on connect!)',
            )
          : null,
      h(Box, { marginY: 1 }, h(Text, { color: 'black', backgroundColor: 'white' }, qrText)),
      h(
        Text,
        { color: 'yellow' },
        phase === 'await-client'
          ? 'Already open on phone? Press [Space / Enter] to start now · [Esc / q] to cancel'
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