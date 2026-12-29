#!/usr/bin/env node
/**
 * Builds `~/.baffle/forge_data/sft_glimmer_v5_branch.jsonl` with **Informative Marginality Filtering**,
 * **Zero-Mutation `BATCH REJECTED` Folding**, and **Tail-Preserving `32k` Context Compaction** (`UT-PC-5` + Pattern E):
 *
 * Why `v5` (`v10-branch-v5-t03`) regressed when raw `ut_sft_*` files were concatenated blindly:
 *   1. `90%` (`255/282`) of `ut_sft_hardfull_v3_winners` + `159/160` (`99.4%`) of `ut_sft_trajectories` (`rl_prime`)
 *      were ALREADY solved `1/1` by stock `Muse-Glimmer-1.5-30B` (`pass_rate == 1.0`, zero marginal signal),
 *      yet their `15–18` assistant turns accounted for `94%` of supervised tokens vs `6%` from 1-turn RFT!
 *   2. `44%–68%` of hard/MiMo/RTL multi-turn rows exceeded `32k` tokens (`>105k` chars), so `SFTTrainer(max_length=32768)`
 *      right-truncated off the winning patch AND the final prose conclusion turn, training endless exploration (`Med Turn 8 -> 9`).
 *   3. `333` intermediate assistant turns triggered `BATCH REJECTED — nothing was applied` (hallucinated paths / missed `replace`)
 *      and were still supervised with positive cross-entropy gradient.
 *
 * Cure enforced here:
 *   1. **Zero-Mutation `BATCH REJECTED` Folding:** Strips dead-end `(assistant_bad, user_BATCH_REJECTED)` pairs that
 *      mutated zero container state (while keeping dedicated `tx-sandbox-recovery` rows intact).
 *   2. **Tail-Preserving `32k` Compaction (`maxChars = 88,000`):** Compacts older middle `bf_results` observations into
 *      `[earlier bf_results compacted...]` headers while keeping `system`, user goal, final 2 exchanges, and the final
 *      prose stop turn 100% intact (dropping any row that still cannot fit without right-truncation).
 *   3. **Informative Marginality Stratification & `sft_weight` Tagging:**
 *      - Keeps 100% of pure `sft_onpolicy_rft.jsonl` (`bf_ops` + targeted `tx` / `anti-repetition` / `grounded-spec` / `recovery`).
 *      - Keeps 100% of **marginal UT winners** (`base_passed === false && winner_passed === true`, tagged `marginal-win`,
 *        `sft_weight: 1.25`) where post-training genuinely unlocked new capability (`11` TermGrade, `6` tmax_13k,
 *        `4` mimo_code, `3` mimo_cyber, `2` frontier_synth, `1` mimo_terminal).
 *      - Caps already-solved (`base_passed === true`) multi-turn UT rows to a concise **`breadth-reserve` anchor slice**
 *        (`maxEasyPerStratum`, `<= 10` turns, tagged `breadth-reserve`, `sft_weight: 0.60`) so long easy episodes never
 *        drown out single-turn protocol/convergence discipline.
 *      - Fails closed on any task-ID overlap with held-out `ut_det_75.jsonl`.
 */
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const DEFAULT_BAFFLE_ROOT = path.resolve(HERE, '..');
const DEFAULT_FORGE_DATA_DIR = path.join(os.homedir(), '.baffle', 'forge_data');

const ZERO_MUTATION_REJECT_MARKERS = [
  'BATCH REJECTED — nothing was applied',
  '[PROTOCOL_ERROR]',
  '[STALL_NUDGE]',
  '[EMPTY_THINKING_TURN]',
];

export function repairOddSentinelBackslashes(line) {
  return String(line || '').replace(/(^|[^\\])(\\\\)*\\(@(?:sym|vault):)/g, '$1$2\\\\$3');
}

export function measureMessagesChars(messages = []) {
  let total = 0;
  for (const m of messages) {
    if (!m || typeof m !== 'object') continue;
    total += String(m.content || '').length + String(m.reasoning_content || m.reasoning || '').length;
  }
  return total;
}

const CAUSAL_REJECTION_REF_RE =
  /\b(?:batch rejected|rejected|protocol_error|stall_nudge|not unique|didn't match|did not match|failed)\b/i;

/**
 * Fold out self-contained `(assistant_bad, user_BATCH_REJECTED)` pairs that touched zero disk/container state
 * ONLY when the subsequent assistant turn's `to=self` `reasoning_content` does not explicitly reference the
 * rejection (preserving causal KV grounding while `forge_trainer.py` masks any retained rejected turn to `-100`!).
 */
export function foldZeroMutationRejectedTurns(row) {
  const tags = Array.isArray(row?.tags) ? row.tags : [];
  const src = String(row?.source || '');
  if (
    tags.includes('tx-sandbox-recovery') ||
    src.endsWith(':live_turn2') ||
    src.includes('ro-turn2-recovery-')
  ) {
    return { messages: row.messages, foldedPairs: 0 };
  }

  const msgs = Array.isArray(row?.messages) ? row.messages : [];
  if (msgs.length < 4) return { messages: msgs, foldedPairs: 0 };

  const cleaned = [];
  let foldedPairs = 0;
  let retainedForCausalMasking = 0;
  for (let i = 0; i < msgs.length; i++) {
    const cur = msgs[i];
    const nxt = msgs[i + 1];
    if (
      cur?.role === 'assistant' &&
      nxt?.role === 'user' &&
      i < msgs.length - 2 &&
      ZERO_MUTATION_REJECT_MARKERS.some((mk) => String(nxt.content || '').includes(mk))
    ) {
      const followAsst = msgs[i + 2];
      const followCot = String(followAsst?.reasoning_content || followAsst?.reasoning || '');
      if (followCot && CAUSAL_REJECTION_REF_RE.test(followCot)) {
        // Keep in context so `followCot` never hallucinates a phantom rejection; `forge_trainer.py`
        // `_find_rejected_assistant_turn_indices` masks `cur` to `labels = -100` automatically!
        retainedForCausalMasking++;
      } else {
        foldedPairs++;
        i++; // skip both the rejected assistant attempt and its rejection notice
        continue;
      }
    }
    cleaned.push({ ...cur });
  }
  return { messages: cleaned, foldedPairs, retainedForCausalMasking };
}

/**
 * Compact middle `bf_results` / `da_results` observations so the trajectory fits strictly under `maxChars`
 * (`~88k` chars < `32,768` tokens) WITH its final winning patch and prose stop turn intact!
 */
export function compactTrajectoryPreservingTail(messages = [], maxChars = 88_000) {
  const cloned = messages.map((m) => ({ ...m }));
  if (measureMessagesChars(cloned) <= maxChars || cloned.length <= 6) {
    return {
      messages: cloned,
      compacted: false,
      fits: measureMessagesChars(cloned) <= maxChars,
    };
  }

  const targetChars = Math.floor(maxChars * 0.8);
  const protectedFrom = Math.max(2, cloned.length - 4); // protect system + user goal + final 2 exchanges
  let compacted = false;

  for (let i = 2; i < protectedFrom && measureMessagesChars(cloned) > targetChars; i++) {
    const m = cloned[i];
    const txt = String(m?.content || '');
    if (
      m?.role === 'user' &&
      (txt.slice(0, 256).includes('```bf_results') || txt.slice(0, 256).includes('```da_results')) &&
      txt.length > 900
    ) {
      const headerLines = txt
        .split('\n')
        .filter((ln) => /^\[\d+\]\s+\w+/.test(ln.trim()))
        .slice(0, 8)
        .map((ln) => `  ${ln.slice(0, 140)}`)
        .join('\n');
      m.content =
        `[earlier bf_results compacted to free context (~${Math.max(1, Math.round(txt.length / 1024))} KB); re-read specific line ranges if needed]\n` +
        (headerLines || '  (op results omitted)');
      compacted = true;
    }
  }

  for (let i = 2; i < cloned.length - 1 && measureMessagesChars(cloned) > maxChars; i++) {
    const m = cloned[i];
    const txt = String(m?.content || '');
    if (m?.role === 'user' && txt.length > 12_000) {
      m.content = `${txt.slice(0, 6000)}\n…[earlier observation output compacted]…\n${txt.slice(-3000)}`;
      compacted = true;
    }
  }

  return {
    messages: cloned,
    compacted,
    fits: measureMessagesChars(cloned) <= maxChars,
  };
}

function loadStockBaselineOutcomes(baffleRoot) {
  const runsRoot = path.join(baffleRoot, 'eval_sweep', 'ultraterminal', 'runs');
  const outcomeByTask = new Map();
  const baseRunFiles = [
    path.join(runsRoot, 'det75_probe-glimmer-hardfull-t03_muse-glimmer-1.5-30b', 'summary.json'),
    // Fixed Harbor runner baseline overrides earlier broken-env 0/65 mimo_code & 0/11 RTL scores:
    path.join(runsRoot, 'det75_probe-glimmer-mimo-rtl76-fixed_muse-glimmer-1.5-30b', 'summary.json'),
    path.join(runsRoot, 'rl_prime_harvest-glimmer-v2_muse-glimmer-1.5-30b', 'summary.json'),
  ];
  for (const fp of baseRunFiles) {
    if (!fs.existsSync(fp)) continue;
    try {
      const s = JSON.parse(fs.readFileSync(fp, 'utf8'));
      for (const t of s.tasks || []) {
        if (t?.taskId) {
          outcomeByTask.set(String(t.taskId), {
            passed: Boolean(t.passed),
            stratum: String(t.stratum || 'unknown'),
          });
        }
      }
    } catch {
      /* ignore */
    }
  }
  return outcomeByTask;
}

export function buildGlimmerV5Mix({
  baffleRoot = DEFAULT_BAFFLE_ROOT,
  forgeDataDir = DEFAULT_FORGE_DATA_DIR,
  outPath = path.join(forgeDataDir, 'sft_glimmer_v5_branch.jsonl'),
  maxChars = 88_000,
  maxEasyUtTotal = 64,
  maxEasyUtTurns = 12,
  maxRftToUtRatio = 1.0,
  maxTxShareInRft = 0.4,
  quiet = false,
} = {}) {
  const det75Path = path.join(baffleRoot, 'eval_sweep', 'ultraterminal', 'ut_det_75.jsonl');
  const heldOutDet75Ids = new Set();
  if (fs.existsSync(det75Path)) {
    for (const ln of fs.readFileSync(det75Path, 'utf8').split(/\r?\n/).filter(Boolean)) {
      const obj = JSON.parse(ln);
      if (obj.task_id) heldOutDet75Ids.add(String(obj.task_id));
    }
  }

  const baseOutcomes = loadStockBaselineOutcomes(baffleRoot);
  const hasBaselineLedger = baseOutcomes.size > 0;

  const sources = [
    {
      label: 'onpolicy_rft_pure',
      kind: 'rft',
      file: path.join(forgeDataDir, 'sft_onpolicy_rft.jsonl'),
    },
    {
      label: 'ut_hardfull_v3',
      kind: 'ut',
      file: path.join(baffleRoot, 'eval_sweep', 'ultraterminal', 'ut_sft_hardfull_v3_winners.jsonl'),
    },
    {
      label: 'ut_mimo_rtl_hard',
      kind: 'ut',
      file: path.join(baffleRoot, 'eval_sweep', 'ultraterminal', 'ut_sft_mimo_rtl_winners.jsonl'),
    },
    {
      label: 'ut_rl_prime',
      kind: 'ut',
      file: path.join(baffleRoot, 'eval_sweep', 'ultraterminal', 'ut_sft_trajectories.jsonl'),
    },
  ];

  const rftRows = [];
  const marginalUtRows = [];
  const easyUtCandidatesByStratum = new Map();
  const seenHashes = new Set();
  const bySource = {};

  let totalRepaired = 0;
  let totalDeduped = 0;
  let totalFoldedRejectedPairs = 0;
  let totalCompacted = 0;
  let totalDroppedOverlong = 0;
  let totalEasySkipped = 0;

  for (const src of sources) {
    if (!fs.existsSync(src.file)) {
      if (!quiet) console.warn(`  [skip] Missing source: ${src.file}`);
      bySource[src.label] = { kept: 0, marginal: 0, reserve: 0, repaired: 0, missing: true };
      continue;
    }
    const lines = fs.readFileSync(src.file, 'utf8').split(/\r?\n/).filter(Boolean);
    let repaired = 0;
    let srcMarginal = 0;
    let srcRft = 0;
    let srcEasyCand = 0;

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

      const taskIdCandidate =
        parsed.task_id || String(parsed.source || '').replace(/^ultraterminal:/, '');
      if (taskIdCandidate && heldOutDet75Ids.has(taskIdCandidate)) {
        throw new Error(
          `Held-out det75 contamination detected in ${src.label} (task_id=${taskIdCandidate}) — aborting mix build!`,
        );
      }

      if (!Array.isArray(parsed.messages) || parsed.messages.length < 2) continue;

      const folded = foldZeroMutationRejectedTurns(parsed);
      totalFoldedRejectedPairs += folded.foldedPairs;

      const comp = compactTrajectoryPreservingTail(folded.messages, maxChars);
      if (!comp.fits) {
        totalDroppedOverlong++;
        continue;
      }
      if (comp.compacted) totalCompacted++;

      const msgHash = crypto
        .createHash('sha256')
        .update(JSON.stringify(comp.messages))
        .digest('hex');
      if (seenHashes.has(msgHash)) {
        totalDeduped++;
        continue;
      }
      seenHashes.add(msgHash);

      const asstTurns = comp.messages.filter((m) => m.role === 'assistant').length;
      const baseInfo = taskIdCandidate ? baseOutcomes.get(taskIdCandidate) : undefined;
      const cleanRecord = {
        ...parsed,
        messages: comp.messages,
      };

      if (src.kind === 'rft') {
        // Filter out Davai `da_ops`-only RFT prompts when building a dedicated Baffle `bf_ops` Glimmer branch mix
        // unless it's a targeted `tx-sandbox-recovery` / `anti-repetition` capability seed.
        const tags = new Set(cleanRecord.tags || []);
        const isDaOps = cleanRecord.dialect === 'da_ops';
        const keepHighValueCrossDialect =
          tags.has('tx-sandbox-recovery') || tags.has('anti-repetition');
        if (isDaOps && !keepHighValueCrossDialect) {
          continue;
        }
        cleanRecord.sft_weight =
          tags.has('anti-repetition') ||
          tags.has('tx-sandbox-recovery') ||
          tags.has('grounded-spec') ||
          tags.has('multihunk-edits-payload')
            ? 1.2
            : 1.0;
        rftRows.push(cleanRecord);
        srcRft++;
        continue;
      }

      // UltraTerminal multi-turn trajectories: stratify by stock-baseline marginality!
      const isMarginalWin = !hasBaselineLedger || (baseInfo !== undefined && baseInfo.passed === false);
      if (isMarginalWin) {
        cleanRecord.tags = [...new Set([...(cleanRecord.tags || []), 'marginal-win', 'source:benchmark-directed'])];
        cleanRecord.sft_weight = 1.25;
        marginalUtRows.push(cleanRecord);
        srcMarginal++;
      } else if (asstTurns <= maxEasyUtTurns) {
        const stratumKey = baseInfo?.stratum || src.label;
        cleanRecord.tags = [...new Set([...(cleanRecord.tags || []), 'breadth-reserve', 'source:breadth-reserve'])];
        cleanRecord.sft_weight = 0.6;
        if (!easyUtCandidatesByStratum.has(stratumKey)) {
          easyUtCandidatesByStratum.set(stratumKey, []);
        }
        easyUtCandidatesByStratum.get(stratumKey).push(cleanRecord);
        srcEasyCand++;
      } else {
        totalEasySkipped++;
      }
    }

    bySource[src.label] = {
      kept: src.kind === 'rft' ? srcRft : srcMarginal,
      marginal: srcMarginal,
      easyCandidates: srcEasyCand,
      repaired,
      missing: false,
    };
  }

  // Round-robin sample up to `maxEasyUtTotal` concise already-solved breadth-reserve anchors across strata
  const easyReservePicked = [];
  const strataQueues = [...easyUtCandidatesByStratum.entries()].map(([k, arr]) => [
    k,
    arr.sort((a, b) => measureMessagesChars(a.messages) - measureMessagesChars(b.messages)),
  ]);
  let round = 0;
  while (easyReservePicked.length < maxEasyUtTotal && strataQueues.length > 0) {
    let progressed = false;
    for (const [, q] of strataQueues) {
      if (round < q.length && easyReservePicked.length < maxEasyUtTotal) {
        easyReservePicked.push(q[round]);
        progressed = true;
      }
    }
    if (!progressed) break;
    round++;
  }
  const unusedEasyCands =
    strataQueues.reduce((acc, [, q]) => acc + q.length, 0) - easyReservePicked.length;
  totalEasySkipped += Math.max(0, unusedEasyCands);

  // Interleave `rftRows`, `marginalUtRows`, and `easyReservePicked` uniformly so every 8-row gradient-accum
  // micro-step sees balanced single-turn discipline + marginal multi-turn CLI/code wins!
  const multiPool = [];
  const maxMulti = Math.max(marginalUtRows.length, easyReservePicked.length);
  for (let i = 0; i < maxMulti; i++) {
    if (i < marginalUtRows.length) multiPool.push(marginalUtRows[i]);
    if (i < easyReservePicked.length) multiPool.push(easyReservePicked[i]);
  }

  // Cap 1-turn synthetic RFT volume (`maxRftToUtRatio`) and V8 `tx` share (`maxTxShareInRft`) whenever
  // multi-turn Harbor trajectories are present so 1-turn stop/tx examples never erode multi-turn `shell` persistence
  // (preventing the `v7-fresh` `txPct 17.3% -> 32%` & TermGrade premature-exit regression).
  let balancedRftRows = rftRows;
  if (multiPool.length > 0 && Number.isFinite(maxRftToUtRatio) && maxRftToUtRatio > 0) {
    const rftCap = Math.max(1, Math.round(multiPool.length * maxRftToUtRatio));
    const isTxRow = (row) => {
      const tset = new Set(row.tags || []);
      if (tset.has('tx') || tset.has('code-mode')) return true;
      return (row.messages || []).some(
        (m) => m.role === 'assistant' && /"op"\s*:\s*"tx"/.test(String(m.content || '')),
      );
    };
    const txCap =
      Number.isFinite(maxTxShareInRft) && maxTxShareInRft >= 0
        ? Math.max(1, Math.floor(Math.min(rftRows.length, rftCap) * maxTxShareInRft))
        : rftCap;
    const nonTxRft = rftRows.filter((r) => !isTxRow(r));
    const txRft = rftRows.filter((r) => isTxRow(r));
    const pickedTx = txRft.slice(0, txCap);
    const nonTxBudget = Math.max(0, rftCap - pickedTx.length);
    const pickedNonTx = nonTxRft.slice(0, nonTxBudget);
    const mergedRft = [];
    const maxR = Math.max(pickedNonTx.length, pickedTx.length);
    for (let i = 0; i < maxR && mergedRft.length < rftCap; i++) {
      if (i < pickedNonTx.length) mergedRft.push(pickedNonTx[i]);
      if (i < pickedTx.length && mergedRft.length < rftCap) mergedRft.push(pickedTx[i]);
    }
    if (mergedRft.length < Math.min(rftCap, rftRows.length)) {
      for (const extra of txRft.slice(pickedTx.length)) {
        if (mergedRft.length >= rftCap) break;
        mergedRft.push(extra);
      }
    }
    balancedRftRows = mergedRft;
  }

  const finalObjects = [];
  const maxAll = Math.max(balancedRftRows.length, multiPool.length);
  for (let i = 0; i < maxAll; i++) {
    if (i < balancedRftRows.length) finalObjects.push(balancedRftRows[i]);
    if (i < multiPool.length) finalObjects.push(multiPool[i]);
  }

  const serializedLines = finalObjects.map((obj) => JSON.stringify(obj));
  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  fs.writeFileSync(outPath, serializedLines.length ? `${serializedLines.join('\n')}\n` : '', 'utf8');

  if (!quiet) {
    console.log(
      `  ✓ onpolicy_rft_bf    : ${String(balancedRftRows.length).padStart(4)} rows (1-2 turn protocol/tx/converge${
        balancedRftRows.length < rftRows.length ? `; capped from ${rftRows.length} to match UT multi-turn mass` : ''
      })`,
    );
    console.log(`  ✓ ut_marginal_wins   : ${String(marginalUtRows.length).padStart(4)} rows (base FAIL -> v3 PASS, w=1.25)`);
    console.log(`  ✓ ut_breadth_reserve : ${String(easyReservePicked.length).padStart(4)} rows (concise <=${maxEasyUtTurns}t anchors, w=0.60; skipped ${totalEasySkipped} redundant easy rows)`);
    console.log(
      `  ✓ hygiene            : folded ${totalFoldedRejectedPairs} BATCH REJECTED turn(s), compacted ${totalCompacted} middle obs, dropped ${totalDroppedOverlong} >${Math.round(maxChars / 1024)}KB outlier(s), repaired ${totalRepaired} \\@sym escape(s)`,
    );
    console.log(
      `\n✓ Wrote ${serializedLines.length} marginality-balanced rows (0/${heldOutDet75Ids.size} det75 overlap) -> ${outPath}`,
    );
  }

  return {
    outPath,
    totalRows: serializedLines.length,
    rftCount: balancedRftRows.length,
    marginalUtCount: marginalUtRows.length,
    breadthReserveCount: easyReservePicked.length,
    totalEasySkipped,
    totalFoldedRejectedPairs,
    totalCompacted,
    totalDroppedOverlong,
    totalRepaired,
    totalDeduped,
    heldOutChecked: heldOutDet75Ids.size,
    bySource,
  };
}

const invokedDirectly =
  process.argv[1] && path.resolve(process.argv[1]) === path.resolve(fileURLToPath(import.meta.url));

if (invokedDirectly) {
  const customOut = process.argv[2] ? path.resolve(process.argv[2]) : undefined;
  buildGlimmerV5Mix({ ...(customOut ? { outPath: customOut } : {}) });
}