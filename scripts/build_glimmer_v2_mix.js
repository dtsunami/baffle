#!/usr/bin/env node
/**
 * Builds `~/.baffle/forge_data/sft_glimmer_v2_mix.jsonl` for `muse_glimmer_30b_bf_ops_v2` by combining:
 *   1. `~/.baffle/forge_data/sft_onpolicy_rft_v7.jsonl` (Phase 3 RFT winners + 64k replay)
 *   2. `eval_sweep/ultraterminal/ut_sft_trajectories.jsonl` (UltraTerminal knowledge-work winners)
 *   3. `eval_sweep/ultraterminal/ut_sft_mimo_rtl_winners.jsonl` (UltraTerminal MiMo-code + RTL hard winners)
 *
 * Also repairs any odd-backslash `\@sym:` / `\@vault:` JSON escape sequences introduced when
 * raw `\<email>` substrings in container outputs were sentinel-scrubbed after JSON stringification.
 */
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const BAFFLE_ROOT = path.resolve(HERE, '..');
const FORGE_DATA_DIR = path.join(os.homedir(), '.baffle', 'forge_data');

const outPath = process.argv[2]
  ? path.resolve(process.argv[2])
  : path.join(FORGE_DATA_DIR, 'sft_glimmer_v2_mix.jsonl');

const sources = [
  { label: 'rft_v7_plus_64k', file: path.join(FORGE_DATA_DIR, 'sft_onpolicy_rft_v7.jsonl') },
  { label: 'ut_rl_prime', file: path.join(BAFFLE_ROOT, 'eval_sweep', 'ultraterminal', 'ut_sft_trajectories.jsonl') },
  { label: 'ut_mimo_rtl_hard', file: path.join(BAFFLE_ROOT, 'eval_sweep', 'ultraterminal', 'ut_sft_mimo_rtl_winners.jsonl') },
];

function repairOddSentinelBackslashes(line) {
  return line.replace(/(^|[^\\])(\\\\)*\\(@(?:sym|vault):)/g, '$1$2\\\\$3');
}

const rows = [];
const seenHashes = new Set();
let totalRepaired = 0;
let totalDeduped = 0;

for (const src of sources) {
  if (!fs.existsSync(src.file)) {
    console.warn(`  [skip] Missing source: ${src.file}`);
    continue;
  }
  const lines = fs.readFileSync(src.file, 'utf8').split(/\r?\n/).filter(Boolean);
  let kept = 0;
  let repaired = 0;

  for (let i = 0; i < lines.length; i++) {
    let ln = lines[i];
    let parsed;
    try {
      parsed = JSON.parse(ln);
    } catch {
      ln = repairOddSentinelBackslashes(ln);
      parsed = JSON.parse(ln);
      repaired++;
      totalRepaired++;
    }

    const msgHash = crypto
      .createHash('sha256')
      .update(JSON.stringify(parsed.messages || []))
      .digest('hex');
    if (seenHashes.has(msgHash)) {
      totalDeduped++;
      continue;
    }
    seenHashes.add(msgHash);
    rows.push(ln);
    kept++;
  }

  console.log(`  ✓ ${src.label.padEnd(18)} : ${String(kept).padStart(4)} rows${repaired ? ` (${repaired} \\@sym JSON escape(s) repaired)` : ''}`);
}

fs.mkdirSync(path.dirname(outPath), { recursive: true });
fs.writeFileSync(outPath, rows.join('\n') + '\n', 'utf8');
console.log(`\n✓ Wrote ${rows.length} valid deduplicated rows (${totalRepaired} repaired, ${totalDeduped} deduped) -> ${outPath}`);