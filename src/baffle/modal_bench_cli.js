#!/usr/bin/env node
/**
 * Live Modal `4xh100` vs `4xb200` Spin-Up, TTFT & Teardown Stopwatch (`npm run bench:modal`).
 *
 * Runs every requested GPU config cleanly (even if one config errors, continues to the next
 * and prints a side-by-side comparison summary at the end!).
 */
import { ModalEphemeralManager } from './modal_ephemeral.js';

const rawArgs = process.argv.slice(2);
let cliModel = null;
const targets = [];
for (let i = 0; i < rawArgs.length; i++) {
  const a = rawArgs[i];
  if (a === '-m' || a === '--model') cliModel = rawArgs[++i] || null;
  else if (!a.startsWith('-')) targets.push(a);
}
const gpus = targets.length ? targets : ['rtx-pro-6000'];
const model = cliModel || process.env.BAFFLE_MODAL_MODEL || 'deepseek-v4.1-flash-1017';
const summary = [];

let activeMgr = null;
const cleanSig = async () => {
  process.stdout.write('\n[Ctrl+C — stopping remote Modal app & freeing GPUs…]\n');
  if (activeMgr) await activeMgr.kill().catch(() => {});
  process.exit(130);
};
process.once('SIGINT', cleanSig);
process.once('SIGTERM', cleanSig);

for (let idx = 0; idx < gpus.length; idx++) {
  const gpu = gpus[idx];
  if (idx > 0) {
    // Allow Modal control plane 6s to fully release the previous 4 GPUs so workspace stays <= 4/10 GPUs!
    process.stdout.write(`\n  [cooldown 6s so Modal releases previous cluster GPUs below 10-GPU cap…]\n`);
    await new Promise((r) => setTimeout(r, 6000));
  }
  process.stdout.write(`\n── Benchmarking ${gpu.toUpperCase()} · ${model} ──\n`);
  const mgr = new ModalEphemeralManager({ defaultModel: model, defaultGpu: gpu });
  activeMgr = mgr;
  try {
    const r = await mgr.benchmarkLifecycle({
      gpu,
      model,
      onLog: (l) => process.stdout.write(`  ${l}\n`),
    });
    summary.push({ ok: true, ...r });
    process.stdout.write(
      `\nResults [${r.gpuLabel}]:\n` +
        (mgr.timings.coldPrepMs
          ? `  CPU Weight Prep : ${(mgr.timings.coldPrepMs / 1000).toFixed(2)}s ($0 GPU · preCached=${mgr.timings.wasPreCached})\n`
          : '') +
        `  GPU Spin-Up     : ${r.spinupTotalMs} ms (${(r.spinupTotalMs / 1000).toFixed(2)}s) [HF_HUB_OFFLINE=${r.cachedOffline}]\n` +
        `    ├─ GPU Alloc  : ${r.containerAllocMs} ms\n` +
        `    ├─ Vol Mount  : ${r.hfCacheMs} ms\n` +
        `    └─ vLLM TP=4  : ${r.vllmInitMs} ms\n` +
        `  First Turn TTFT : ${r.firstTurnTtftMs} ms · ${r.tokPerSec} tok/s\n` +
        `  Teardown Total  : ${r.teardownTotalMs} ms (RPC ${r.shutdownRpcMs} ms + proc exit ${r.procExitMs} ms)\n`,
    );
  } catch (err) {
    await mgr.kill().catch(() => {});
    summary.push({ ok: false, gpu, error: err.message });
    process.stderr.write(`\n✗ [${gpu.toUpperCase()}] failed: ${err.message}\n`);
  }
}

if (summary.length > 1) {
  process.stdout.write(`\n══ Summary (${model}) ══\n`);
  for (const s of summary) {
    if (s.ok) {
      process.stdout.write(
        `  ✓ ${s.gpu.toUpperCase().padEnd(7)}  spinup=${(s.spinupTotalMs / 1000).toFixed(1)}s (vllm=${(s.vllmInitMs / 1000).toFixed(1)}s)  TTFT=${s.firstTurnTtftMs}ms  speed=${s.tokPerSec} tok/s  teardown=${s.teardownTotalMs}ms\n`,
      );
    } else {
      process.stdout.write(`  ✗ ${s.gpu.toUpperCase().padEnd(7)}  ERROR: ${s.error}\n`);
    }
  }
}