import { describe, expect, it } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { DISTILL_DATASET_PRESETS } from '../src/forge/distill.js';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const FIX = path.join(HERE, 'fixtures', 'dataset-schemas');

const readFixture = (slug) => JSON.parse(fs.readFileSync(path.join(FIX, `${slug}.json`), 'utf8'));

describe('distill dataset schema contracts', () => {
  // These fixtures are REAL first-rows pulled from HuggingFace, not hand-written. They exist so a
  // normalizer refactor cannot silently start dropping an entire corpus: `pathclear` proves a repo
  // resolves, but says nothing about whether we can parse it.
  it('Toucan-1.5M ships `messages` as a JSON-encoded string, not a list', () => {
    const { rows } = readFixture('agent_ark_toucan_1_5m');
    expect(typeof rows[0].messages).toBe('string');
    const decoded = JSON.parse(rows[0].messages);
    expect(Array.isArray(decoded)).toBe(true);
    expect(decoded.some((t) => t.role === 'user')).toBe(true);
  });

  it('ZeroSearch_dataset ships `prompt` as a chat list plus a separate `question`', () => {
    const { rows } = readFixture('alibaba_nlp_zerosearch_dataset');
    expect(Array.isArray(rows[0].prompt)).toBe(true);
    expect(typeof rows[0].question).toBe('string');
    expect(rows[0].question.length).toBeGreaterThan(0);
  });

  it('every staged agentic_xl repo has a captured schema fixture', () => {
    const manifest = JSON.parse(fs.readFileSync(path.join(FIX, '_manifest.json'), 'utf8'));
    const probed = new Set(manifest.filter((m) => m.ok).map((m) => m.repo));
    for (const src of DISTILL_DATASET_PRESETS.agentic_xl) {
      expect(probed.has(src.repo), `${src.repo} has no verified schema fixture`).toBe(true);
    }
  });

  it('agentic_xl weights sum to 1.0 and every entry declares config + split', () => {
    const total = DISTILL_DATASET_PRESETS.agentic_xl.reduce((a, s) => a + s.weight, 0);
    expect(Math.abs(total - 1)).toBeLessThan(1e-9);
    for (const src of DISTILL_DATASET_PRESETS.agentic_xl) {
      expect(src).toHaveProperty('config');
      expect(typeof src.split).toBe('string');
      expect(src.split.length).toBeGreaterThan(0);
    }
  });

  it('excludes datasets proven unusable during the 2026-12-02 pathclear session', () => {
    const all = Object.values(DISTILL_DATASET_PRESETS).flat().map((s) => s.repo);
    // zen-agentic-dataset: repo holds only docs/CI, no data files.
    expect(all).not.toContain('zenlm/zen-agentic-dataset');
    // SWE-chat: gated + 11 relational parquet tables, no streamable `train` split.
    expect(all).not.toContain('SALT-NLP/SWE-chat');
  });
});