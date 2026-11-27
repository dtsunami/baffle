/**
 * Live Animated TUI Luby-Transform Fountain-QR Pane (`src/ui/FountainQrPane.js`).
 *
 * Pure ESM `React.createElement` (zero transpiler / zero `esbuild` binary dependency!)
 * so Ink TUI works everywhere even under strict `npm --ignore-scripts` security policies!
 */
import React, { useState, useEffect } from 'react';
import { Box, Text, useInput } from 'ink';

const h = React.createElement;

export function FountainQrPane({ fountainState, onClose }) {
  const [frame, setFrame] = useState(() =>
    fountainState.staticQr ? null : fountainState.stream.nextFrame(),
  );

  useEffect(() => {
    if (fountainState.staticQr) return undefined;
    const timer = setInterval(() => {
      setFrame(fountainState.stream.nextFrame());
    }, 110);
    return () => clearInterval(timer);
  }, [fountainState]);

  useInput((input, key) => {
    if (key.escape || input === 'q' || (key.ctrl && input === 'c')) {
      onClose();
    }
  });

  if (fountainState.staticQr) {
    return h(
      Box,
      { flexDirection: 'column', borderStyle: 'round', borderColor: 'cyan', paddingX: 1, marginTop: 1 },
      h(Text, { bold: true, color: 'cyan' }, `Baffle Pocket Onboarding QR · ${fountainState.title}`),
      h(Text, { color: 'gray' }, fountainState.subtitle),
      h(Box, { marginY: 1 }, h(Text, { color: 'white', backgroundColor: 'black' }, fountainState.staticQr)),
      h(Text, { color: 'yellow' }, 'Press Esc or q to close (shuts down ephemeral onboarding server)'),
    );
  }

  return h(
    Box,
    { flexDirection: 'column', borderStyle: 'round', borderColor: 'magenta', paddingX: 1, marginTop: 1 },
    h(
      Text,
      { bold: true, color: 'magenta' },
      `Animated Fountain-QR Optical Downlink · Tag #${fountainState.stream.tag} · ${fountainState.stream.totalBytes} B (${fountainState.stream.K} slices)`,
    ),
    h(
      Text,
      { color: 'gray' },
      `Point Baffle Pocket iPhone camera at terminal — any ${fountainState.stream.K + 2} droplets in any order completes transfer!`,
    ),
    h(Text, { color: 'cyan' }, `Droplet #${frame.seq} · QR ${frame.qrSize}×${frame.qrSize}`),
    h(Box, { marginY: 1 }, h(Text, { color: 'white', backgroundColor: 'black' }, frame.ascii)),
    h(Text, { color: 'yellow' }, 'Press Esc or q when iPhone hits 100%'),
  );
}