/**
 * In-loop zero-gradient protocol probe (`baffle_modal/forge_probe.py`) + host-side telemetry wiring.
 *
 * The probe scorer is Python (runs inside the Modal training container), so we exercise it via a
 * subprocess. The host-side `summarizeForgeTelemetry` probe aggregation is tested directly.
 */
import { describe, it, expect } from 'vitest';
import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { summarizeForgeTelemetry } from '../src/forge/client.js';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO = path.resolve(HERE, '..');

function runPy(code) {
  for (const py of ['python', 'python3', 'py']) {
    const r = spawnSync(py, ['-c', code], { cwd: REPO, encoding: 'utf8' });
    if (r.error) continue;
    return r;
  }
  return null;
}

const PY = runPy('import sys; print(sys.version)');
const hasPython = PY && PY.status === 0;

describe.skipIf(!hasPython)('forge_probe structural scorer', () => {
  const score = (text, sentinels = []) => {
    const code = [
      'import json',
      'from baffle_modal.forge_probe import score_protocol_structural',
      `text = json.loads(${JSON.stringify(JSON.stringify(text))})`,
      `sent = json.loads(${JSON.stringify(JSON.stringify(sentinels))})`,
      'print(json.dumps(score_protocol_structural(text, sent)))',
    ].join('\n');
    const r = runPy(code);
    expect(r.status, r.stderr).toBe(0);
    return JSON.parse(r.stdout.trim().split('\n').pop());
  };

  it('accepts a canonical payload-block completion', () => {
    const good = [
      'Writing it now.',
      '',
      '```bf_ops',
      '{"ops": [{"op": "write", "path": "src/a.js", "text": "@1"}]}',
      '--baffle:1--',
      'export const a = 1;',
      'export const b = 2;',
      '--baffle:end--',
      '```',
    ].join('\n');
    const s = score(good);
    expect(s.fenced).toBe(true);
    expect(s.envelope_ok).toBe(true);
    expect(s.ops_emitted).toBe(true);
    expect(s.payload_ok).toBe(true);
    expect(s.reason).toBe('ok');
  });

  it('flags inline escaped multi-line strings as payload failures', () => {
    const inline = [
      '```bf_ops',
      '{"ops": [{"op": "write", "path": "src/a.js", "text": "l1\\nl2\\nl3"}]}',
      '```',
    ].join('\n');
    const s = score(inline);
    expect(s.envelope_ok).toBe(true);
    expect(s.payload_ok).toBe(false);
    expect(s.reason).toBe('inline_escaped_multiline');
  });

  it('rejects an unresolved @NAME payload reference', () => {
    const bad = ['```bf_ops', '{"ops": [{"op": "write", "path": "a.js", "text": "@nope"}]}', '```'].join('\n');
    const s = score(bad);
    expect(s.payload_ok).toBe(false);
    expect(s.reason).toContain('unresolved_payload_ref');
  });

  it('detects vendor tool-call and role-delimiter bleed', () => {
    expect(score('<tool_call>{}</tool_call>').bleed).toBe(true);
    expect(score('hi <|im_start|>user').bleed).toBe(true);
  });

  it('detects missing mandated sentinels', () => {
    const noSentinel = [
      '```bf_ops',
      '{"ops": [{"op": "write", "path": "c.js", "text": "@1"}]}',
      '--baffle:1--',
      'const host = "localhost";',
      '--baffle:end--',
      '```',
    ].join('\n');
    const s = score(noSentinel, ['@sym:URL_01']);
    expect(s.sentinel_ok).toBe(false);
    expect(s.reason).toBe('missing_sentinel');

    const withSentinel = noSentinel.replace('localhost', '@sym:URL_01');
    expect(score(withSentinel, ['@sym:URL_01']).sentinel_ok).toBe(true);
  });

  it('rejects prose with no bf_ops fence', () => {
    const s = score('I would start by reading the file.');
    expect(s.fenced).toBe(false);
    expect(s.reason).toBe('no_bf_ops_fence');
  });

  it('never raises on malformed envelopes', () => {
    const s = score('```bf_ops\n{"ops": [ broken\n```');
    expect(s.envelope_ok).toBe(false);
    expect(s.reason).toBe('envelope_parse_error');
  });

  it('ships 4 held-out probe prompts disjoint from the training seed set', () => {
    const r = runPy(
      'import json; from baffle_modal.forge_probe import default_probe_prompts; ' +
        'print(json.dumps([p["id"] for p in default_probe_prompts()]))',
    );
    expect(r.status, r.stderr).toBe(0);
    const ids = JSON.parse(r.stdout.trim().split('\n').pop());
    expect(ids.length).toBe(4);
    // Must not collide with `buildSeedPositiveExamples()` ids, which all start with `seed-`.
    for (const id of ids) expect(id.startsWith('probe-')).toBe(true);
  });
});

describe('in-loop probe training-mode & gradient-checkpointing restoration guard', () => {
  it('restores FastModel.for_training + gradient_checkpointing + nested use_cache=False after model.generate()', () => {
    const trainerSrc = fs.readFileSync(
      path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'baffle_modal', 'forge_trainer.py'),
      'utf8',
    );
    expect(trainerSrc).toContain('FastModel.for_training(model, use_gradient_checkpointing="unsloth")');
    expect(trainerSrc).toContain('_mod.gradient_checkpointing = True');
    expect(trainerSrc).toContain('getattr(_cfg, "language_config", None)');
  });
});

describe('summarizeForgeTelemetry probe aggregation', () => {
  it('aggregates probe events alongside sft/dpo ticks', () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'baffle-probe-'));
    const lines = [
      { event: 'telemetry', phase: 'sft', step: 1, loss: 2.0, loss_ema: 2.0, step_ms: 100, grad_norm: 1 },
      { event: 'probe', phase: 'sft', step: 50, n: 4, protocol_ok_rate: 0.25, payload_ok_rate: 0.5, sentinel_ok_rate: 0.75, bleed_count: 1, probe_ms: 1800 },
      { event: 'telemetry', phase: 'sft', step: 2, loss: 1.5, loss_ema: 1.8, step_ms: 100, grad_norm: 1 },
      { event: 'probe', phase: 'sft', step: 100, n: 4, protocol_ok_rate: 0.75, payload_ok_rate: 1.0, sentinel_ok_rate: 1.0, bleed_count: 0, probe_ms: 1750 },
    ];
    fs.writeFileSync(path.join(dir, 'telemetry.jsonl'), lines.map((l) => JSON.stringify(l)).join('\n') + '\n');

    const sum = summarizeForgeTelemetry(dir);
    expect(sum.sft.steps).toBe(2);
    expect(sum.probe).not.toBeNull();
    expect(sum.probe.count).toBe(2);
    expect(sum.probe.firstProtocolOk).toBe(0.25);
    expect(sum.probe.lastProtocolOk).toBe(0.75);
    expect(sum.probe.bestProtocolOk).toBe(0.75);
    expect(sum.probe.totalBleed).toBe(1);
    expect(sum.probe.lastStep).toBe(100);
    fs.rmSync(dir, { recursive: true, force: true });
  });

  it('reports null probe series when no probes ran', () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'baffle-noprobe-'));
    fs.writeFileSync(
      path.join(dir, 'telemetry.jsonl'),
      JSON.stringify({ event: 'telemetry', phase: 'sft', step: 1, loss: 2, loss_ema: 2, step_ms: 90, grad_norm: 1 }) + '\n',
    );
    expect(summarizeForgeTelemetry(dir).probe).toBeNull();
    fs.rmSync(dir, { recursive: true, force: true });
  });
});