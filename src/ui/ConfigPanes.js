/**
 * Interactive Model, API Key & `.env` Profile Panes (`src/ui/ConfigPanes.js`).
 *
 * Pure ESM (`React.createElement`), ported from `davai/src/ui/{ModelPane,KeyPane,EnvPane}.jsx`
 * and wired to Baffle's sovereign open-weight models (`ripple-65b-preview`, `inkling-2-mini`,
 * `arex-2`, `ergo-preview`, `deepseek-v3.2`) + ZDR cloud providers!
 */
import React, { useState } from 'react';
import { Box, Text, useInput } from 'ink';
import { colors, glyphs } from './theme.js';
import { createProviderAdapter, DEFAULT_MODELS } from '../providers/index.js';
import {
  PROVIDER_ENV_VARS,
  applyEnvProfile,
  listEnvProfiles,
  setProviderKeyInEnv,
} from '../session/perf_context.js';
import { useLineEditor } from './editor.js';
import { HighlightedInput } from './highlight.js';

const h = React.createElement;

const QUICK_MODELS = [
  { label: 'modal:ripple-65b-preview', desc: 'Modal E2EE 2xB200 · Ripple-65B-Preview (+ bf_ops LoRA)', modal: 'ripple-65b-preview' },
  { label: 'modal:inkling-2-mini', desc: 'Modal E2EE 1xB200 · Inkling-2-Mini 26B (479+ tok/s)', modal: 'inkling-2-mini' },
  { label: 'modal:arex-2', desc: 'Modal E2EE 1xB200 · Arex-2 MoE', modal: 'arex-2' },
  { label: 'modal:ergo-preview', desc: 'Modal E2EE 4xB200 · Ergo-Preview', modal: 'ergo-preview' },
  { label: 'anthropic:claude-sonnet-4-5', provider: 'anthropic', model: 'claude-sonnet-4-5', desc: 'Anthropic Claude Sonnet 4.5 (ZDR)' },
  { label: 'anthropic:claude-opus-4-5', provider: 'anthropic', model: 'claude-opus-4-5', desc: 'Anthropic Claude Opus 4.5 (ZDR)' },
  { label: 'openai:gpt-5.2', provider: 'openai', model: 'gpt-5.2', desc: 'OpenAI GPT-5.2' },
  { label: 'gemini:gemini-2.5-pro', provider: 'gemini', model: 'gemini-2.5-pro', desc: 'Google Gemini 2.5 Pro' },
  { label: 'openrouter:deepseek/deepseek-v3.2', provider: 'openrouter', model: 'deepseek/deepseek-v3.2', desc: 'OpenRouter DeepSeek V3.2' },
  { label: 'ollama:qwen3-coder:30b', provider: 'ollama', model: 'qwen3-coder:30b', desc: 'Local Ollama (Sovereign)' },
];

export function ModelPane({ session, onClose, onNotice }) {
  const [cursor, setCursor] = useState(0);

  useInput((input, key) => {
    if (key.escape || input === 'q') {
      onClose();
      return;
    }
    if (key.upArrow) setCursor((c) => Math.max(0, c - 1));
    else if (key.downArrow) setCursor((c) => Math.min(QUICK_MODELS.length - 1, c + 1));
    else if (key.return) {
      const item = QUICK_MODELS[cursor];
      if (!item) return;
      if (item.modal) {
        session.modalManager.model = item.modal;
        onNotice?.(
          session.modalManager.isReady()
            ? `Active Modal worker is running ${session.modalManager.model}; run /modal kill && /modal spawn to switch GPU weights.`
            : `Selected Modal target "${item.modal}" — run /modal spawn to launch E2EE GPU worker.`,
        );
        onClose();
        return;
      }
      try {
        const adapter = createProviderAdapter({
          provider: item.provider,
          model: item.model,
          apiKey: session.cfg.keys?.[item.provider],
          maxTokens: session.cfg?.maxTokens,
          streamTimeout: session.cfg?.streamTimeoutMs,
          liveCfg: session.cfg,
        });
        session.cfg.provider = item.provider;
        session.cfg.model = item.model;
        session.router.setPrimary(adapter);
        onNotice?.(`${glyphs.ok} Switched active route ${glyphs.arrow} ${item.provider}/${item.model}`);
        onClose();
      } catch (err) {
        onNotice?.(`Switch failed: ${err.message}`);
      }
    }
  });

  return h(
    Box,
    {
      flexDirection: 'column',
      borderStyle: 'round',
      borderColor: colors.accent,
      paddingX: 1,
      marginTop: 1,
    },
    h(
      Box,
      { justifyContent: 'space-between' },
      h(Text, { bold: true, color: colors.accent }, 'Model & Sovereign Route Picker'),
      h(Text, { color: colors.dim }, `active: ${session.router.name}/${session.router.model}`),
    ),
    h(
      Box,
      { flexDirection: 'column', marginTop: 1 },
      ...QUICK_MODELS.map((m, idx) => {
        const active = idx === cursor;
        const hasKey = m.modal || m.provider === 'ollama' || Boolean(session.cfg.keys?.[m.provider]);
        return h(
          Box,
          { key: m.label },
          h(Text, { color: active ? colors.accent : colors.dim }, active ? `${glyphs.prompt} ` : '  '),
          h(Text, { color: hasKey ? colors.ok : colors.warn }, hasKey ? `${glyphs.ok} ` : '· '),
          h(Text, { bold: active }, m.label.padEnd(36)),
          h(Text, { color: colors.dim }, m.desc),
        );
      }),
    ),
    h(
      Box,
      { marginTop: 1 },
      h(
        Text,
        { color: colors.dim },
        `↑/↓ select ${glyphs.bullet} Enter activate ${glyphs.bullet} /model <provider:id> custom ${glyphs.bullet} Esc close`,
      ),
    ),
  );
}

export function KeyPane({ session, onClose, onNotice }) {
  const providers = Object.keys(PROVIDER_ENV_VARS);
  const [cursor, setCursor] = useState(0);
  const [editing, setEditing] = useState(false);

  const curProv = providers[cursor];
  const editor = useLineEditor({
    initialValue: '',
    isActive: editing,
    multiline: false,
    onSubmit: (val) => {
      const trimmed = val.trim();
      if (!trimmed) {
        setEditing(false);
        return;
      }
      try {
        const saved = setProviderKeyInEnv(session, curProv, trimmed);
        onNotice?.(`${glyphs.ok} Saved ${saved.envVar} (0600) for ${saved.provider}`);
      } catch (err) {
        onNotice?.(`Failed saving key: ${err.message}`);
      }
      editor.setBuffer('', 0);
      setEditing(false);
    },
    onEscape: () => {
      editor.setBuffer('', 0);
      setEditing(false);
    },
  });

  useInput(
    (input, key) => {
      if (editing) return;
      if (key.escape || input === 'q') {
        onClose();
        return;
      }
      if (key.upArrow) setCursor((c) => Math.max(0, c - 1));
      else if (key.downArrow) setCursor((c) => Math.min(providers.length - 1, c + 1));
      else if (key.return || input === 'e') {
        editor.setBuffer('', 0);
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
      borderColor: colors.accent,
      paddingX: 1,
      marginTop: 1,
    },
    h(Text, { bold: true, color: colors.accent }, 'Provider API Key Manager (~/.baffle/.env · 0600)'),
    h(
      Box,
      { flexDirection: 'column', marginTop: 1 },
      ...providers.map((p, idx) => {
        const active = idx === cursor;
        const present = Boolean(session.cfg.keys?.[p]);
        return h(
          Box,
          { key: p },
          h(Text, { color: active ? colors.accent : colors.dim }, active ? `${glyphs.prompt} ` : '  '),
          h(Text, { bold: active }, p.padEnd(14)),
          h(Text, { color: colors.dim }, PROVIDER_ENV_VARS[p].padEnd(22)),
          h(Text, { color: present ? colors.ok : colors.warn }, present ? `${glyphs.ok} configured` : '· not set'),
        );
      }),
    ),
    editing
      ? h(
          Box,
          { flexDirection: 'column', marginTop: 1 },
          h(HighlightedInput, {
            value: '•'.repeat(editor.value.length),
            cursor: editor.cursor,
            mode: 'plain',
            prefix: h(Text, { color: colors.warn, bold: true }, `Set ${PROVIDER_ENV_VARS[curProv]}: `),
          }),
          h(Text, { color: colors.dim }, `Paste key & press Enter (input masked) ${glyphs.bullet} Esc cancel`),
        )
      : h(
          Box,
          { marginTop: 1 },
          h(Text, { color: colors.dim }, `↑/↓ select ${glyphs.bullet} Enter set/rotate key ${glyphs.bullet} Esc close`),
        ),
  );
}

export function EnvPane({ session, onClose, onNotice }) {
  const profiles = listEnvProfiles(session.cfg.home);
  const [cursor, setCursor] = useState(
    Math.max(0, profiles.indexOf(session.cfg.envProfile || 'default')),
  );

  useInput((input, key) => {
    if (key.escape || input === 'q') {
      onClose();
      return;
    }
    if (key.upArrow) setCursor((c) => Math.max(0, c - 1));
    else if (key.downArrow) setCursor((c) => Math.min(profiles.length - 1, c + 1));
    else if (key.return) {
      const picked = profiles[cursor];
      if (!picked) return;
      try {
        const applied = applyEnvProfile(session, picked);
        onNotice?.(`${glyphs.ok} Activated env profile "${applied.profile}" (${applied.provider}/${applied.model})`);
        onClose();
      } catch (err) {
        onNotice?.(`Profile switch failed: ${err.message}`);
      }
    }
  });

  return h(
    Box,
    {
      flexDirection: 'column',
      borderStyle: 'round',
      borderColor: colors.accent,
      paddingX: 1,
      marginTop: 1,
    },
    h(Text, { bold: true, color: colors.accent }, `Environment Profiles (${session.cfg.home})`),
    h(
      Box,
      { flexDirection: 'column', marginTop: 1 },
      ...profiles.map((p, idx) => {
        const active = idx === cursor;
        const current = (session.cfg.envProfile || 'default') === p;
        return h(
          Box,
          { key: p },
          h(Text, { color: active ? colors.accent : colors.dim }, active ? `${glyphs.prompt} ` : '  '),
          h(Text, { color: current ? colors.ok : colors.dim }, current ? `${glyphs.ok} ` : '  '),
          h(Text, { bold: active }, p),
          h(Text, { color: colors.dim }, p === 'default' ? ' (~/.baffle/.env)' : ` (~/.baffle/.env.${p})`),
        );
      }),
    ),
    h(
      Box,
      { marginTop: 1 },
      h(
        Text,
        { color: colors.dim },
        `↑/↓ select ${glyphs.bullet} Enter apply ${glyphs.bullet} default models: ${DEFAULT_MODELS[session.cfg.provider] || ''} ${glyphs.bullet} Esc close`,
      ),
    ),
  );
}

/**
 * Screen-redacted modal prompt for `/vault unlock` and `/vault set <slug>`.
 * Renders zero character echo and hides exact secret length so screen captures / recordings
 * cannot observe passphrases or secrets.
 */
export function SecretPromptPane({ promptReq, onClose, onError }) {
  const [submitting, setSubmitting] = useState(false);

  const editor = useLineEditor({
    initialValue: '',
    isActive: !submitting,
    multiline: false,
    enableHistory: false,
    enableSearch: false,
    onSubmit: async (val) => {
      const secret = String(val ?? '').trim();
      editor.setBuffer('', 0);
      if (!secret) {
        onClose();
        return;
      }
      setSubmitting(true);
      try {
        await promptReq.onSubmit(secret);
      } catch (err) {
        onError?.(err);
      } finally {
        onClose();
      }
    },
    onEscape: () => {
      editor.setBuffer('', 0);
      onClose();
    },
  });

  const hasChars = editor.value.length > 0;

  return h(
    Box,
    {
      flexDirection: 'column',
      borderStyle: 'round',
      borderColor: colors.warn,
      paddingX: 1,
      marginTop: 1,
    },
    h(
      Box,
      {},
      h(Text, { color: colors.warn, bold: true }, promptReq.label || '🔒 Secret (screen-redacted): '),
      submitting
        ? h(Text, { color: colors.accent }, 'verifying…')
        : hasChars
          ? h(Text, { color: colors.ok }, '[screen-redacted input ready]', h(Text, { inverse: true }, ' '))
          : h(Text, { color: colors.dim }, h(Text, { inverse: true }, ' '), ' (typing hidden)'),
    ),
    h(
      Text,
      { color: colors.dim },
      promptReq.hint || `Type secret & press Enter (hidden from screencap & history) ${glyphs.bullet} Esc cancel`,
    ),
  );
}