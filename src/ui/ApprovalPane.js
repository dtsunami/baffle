/**
 * Interactive Irreversible Op Approval Pane with Inline Command Editing (`src/ui/ApprovalPane.js`).
 *
 * Pure ESM (`React.createElement`), ported from `davai/src/ui/ApprovalPane.jsx`:
 *   - `[y / Enter]` approve & execute in causal sequence
 *   - `[n / Esc]` deny with optional reason
 *   - `[a]` approve AND enable YOLO mode for the rest of this session
 *   - `[e]` inline syntax-highlighted command editor (for `shell` ops!) with full Tab completion
 */
import React, { useState, useCallback } from 'react';
import { Box, Text, useInput } from 'ink';
import { colors, glyphs } from './theme.js';
import { useLineEditor } from './editor.js';
import { HighlightedInput } from './highlight.js';
import { completeShellInput } from './complete.js';

const h = React.createElement;

export function ApprovalPane({ request, session, onRespond }) {
  const [editing, setEditing] = useState(false);
  const previewOp = request.hydratedPreview || request.op || {};
  const isShell = request.op?.op === 'shell';
  const rawCmd = String(request.op?.cmd || '');
  const vd = request.vaultDisclosure || null;
  const crossOriginVault = Boolean(vd?.escalatedCrossOrigin);

  const completeEdit = useCallback(
    (val, cur) => completeShellInput(val, cur, session, { cwd: request.op?.cwd }),
    [request.op?.cwd, session],
  );

  const editEditor = useLineEditor({
    initialValue: rawCmd,
    isActive: editing,
    multiline: false,
    enableHistory: false,
    complete: completeEdit,
    onSubmit: (val) => {
      const trimmed = val.trim();
      if (!trimmed) {
        onRespond({ allow: false, reason: 'emptied command during edit' });
      } else {
        onRespond({
          allow: true,
          editedOp: { ...request.op, cmd: trimmed },
        });
      }
    },
    onEscape: () => setEditing(false),
  });

  useInput(
    (input, key) => {
      if (editing) return;
      if (key.return || input === 'y' || input === 'Y') {
        onRespond({ allow: true });
      } else if (key.escape || input === 'n' || input === 'N') {
        onRespond({ allow: false, reason: 'denied by operator' });
      } else if ((input === 'a' || input === 'A') && !crossOriginVault) {
        if (session?.cfg) session.cfg.yolo = true;
        onRespond({ allow: true, enabledYolo: true });
      } else if ((input === 'e' || input === 'E') && isShell) {
        editEditor.setBuffer(rawCmd, rawCmd.length);
        setEditing(true);
      }
    },
    { isActive: !editing },
  );

  return h(
    Box,
    {
      flexDirection: 'column',
      borderStyle: 'round',
      borderColor: crossOriginVault ? colors.err : colors.warn,
      paddingX: 1,
      marginTop: 1,
    },
    h(
      Text,
      { bold: true, color: crossOriginVault ? colors.err : colors.warn },
      crossOriginVault
        ? `${glyphs.warn} Cross-Origin Vault Secret Disclosure Approval [${request.op?.op}]`
        : `${glyphs.warn} Irreversible Op Approval Required [${request.op?.op}]`,
      request.op?.cwd ? h(Text, { color: colors.dim }, ` (cwd: ${request.op.cwd})`) : null,
    ),
    vd
      ? h(
          Box,
          { flexDirection: 'column', marginTop: 1 },
          h(
            Text,
            { color: crossOriginVault ? colors.err : colors.warn, bold: true },
            `  🔑 Hydrates ${vd.slugs.map((s) => `@vault:${s}`).join(', ')} → ${vd.targetOrigin}` +
              (crossOriginVault ? ' (UNBOUND / MISMATCHED ORIGIN)' : ''),
          ),
          ...(vd.reasons || []).map((r, ri) => h(Text, { key: ri, color: colors.dim }, `     ↳ ${r}`)),
        )
      : null,
    editing
      ? h(
          Box,
          { flexDirection: 'column', marginTop: 1 },
          h(HighlightedInput, {
            value: editEditor.value,
            cursor: editEditor.cursor,
            mode: 'shell',
            sandbox: session?.sandbox,
            cwd: request.op?.cwd,
            prefix: h(Text, { color: colors.warn, bold: true }, 'edit$ '),
          }),
          editEditor.hint ? h(Text, { color: colors.dim }, `  ${editEditor.hint}`) : null,
          h(
            Text,
            { color: colors.dim },
            `Enter run edited command ${glyphs.bullet} Tab complete ${glyphs.bullet} Esc back`,
          ),
        )
      : h(
          Box,
          { flexDirection: 'column', marginTop: 1 },
          isShell
            ? h(HighlightedInput, {
                value: String(previewOp.cmd || ''),
                hideCursor: true,
                mode: 'shell',
                sandbox: session?.sandbox,
                cwd: request.op?.cwd,
                prefix: h(Text, { color: colors.dim }, '  $ '),
              })
            : h(Text, { color: 'white' }, JSON.stringify(previewOp, null, 2)),
          h(
            Box,
            { marginTop: 1 },
            h(
              Text,
              { color: colors.dim },
              `[y / Enter] run ${glyphs.bullet} [n / Esc] deny`,
              isShell ? ` ${glyphs.bullet} [e] edit command` : '',
              crossOriginVault ? '' : ` ${glyphs.bullet} [a] approve & enable YOLO for session`,
            ),
          ),
        ),
  );
}