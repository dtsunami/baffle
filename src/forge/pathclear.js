/**
 * `baffle forge pathclear` — HuggingFace Teacher & Dataset Reachability Probe (`src/forge/pathclear.js`).
 *
 * WHY THIS EXISTS:
 *   `baffle_modal/forge_distill.py::fetch_hf_seed_prompts` wraps each dataset stream in a bare
 *   `except Exception: print(warning)` and continues. A renamed, gated, or nonexistent dataset repo
 *   therefore contributes ZERO seeds while the run reports success — and because quotas are computed
 *   per-source from `weight`, the surviving sources silently absorb the shortfall. You end up training
 *   on a mixture that is not the mixture you specified, with no error anywhere.
 *
 *   Teacher repos fail later and more expensively: `ensure_teacher_cached` is dispatched to a Modal
 *   CPU container before anything validates that the repo resolves.
 *
 * This probe hits the public HF HTTP API directly (no `huggingface_hub` dependency, no Modal, no GPU)
 * and reports resolved revision, gating status, and size for every teacher + dataset the current
 * config would touch. Exits non-zero on any miss so it can gate a pipeline.
 */
import { SOVEREIGN_TEACHER_POOLS, DISTILL_DATASET_PRESETS } from './distill.js';
import { MODAL_MODEL_ALIASES, SOVEREIGN_MODEL_PROFILES, resolveHfModelId } from '../baffle/model_specs.js';
import { discoverLocalHfToken } from '../baffle/modal_ephemeral.js';

const HF_API = 'https://huggingface.co/api';

/**
 * Probe a single HF repo (`models` or `datasets`) for existence, gating, and revision.
 *
 * Status values:
 *   `ok`       — resolvable AND readable with the current credentials (includes gated repos whose
 *                gate this token has already cleared)
 *   `gated`    — a gate exists and this token canNOT read through it
 *   `missing`  — 404, repo does not exist under that exact id
 *   `error`    — network/transport failure; INCONCLUSIVE, not a proof of absence
 */
/**
 * Resolve-time gate check: ask for the first few bytes of a real file in the repo.
 *
 * HF reports `gated: true | "auto" | "manual"` in metadata for ANY repo that has a gate attached,
 * regardless of whether the caller has been granted access. The only reliable way to know if a token
 * can actually read a gated repo is to attempt a content fetch — a token with `canReadGatedRepos`
 * and an accepted licence gets 200/206, otherwise 401/403.
 */
async function probeGatedAccess(repoId, kind, headers, timeoutMs) {
  const prefix = kind === 'dataset' ? 'datasets/' : '';
  const url = `https://huggingface.co/${prefix}${encodeURI(repoId)}/resolve/main/README.md`;
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), timeoutMs);
  try {
    const res = await fetch(url, {
      headers: { ...headers, range: 'bytes=0-64' },
      signal: ctl.signal,
      redirect: 'follow',
    });
    return { ok: res.status === 200 || res.status === 206, httpStatus: res.status };
  } catch {
    // Inconclusive — fall back to "gate exists, could not verify".
    return { ok: false, httpStatus: null };
  } finally {
    clearTimeout(timer);
  }
}

export async function probeHfRepo(repoId, { kind = 'model', token = '', timeoutMs = 12000 } = {}) {
  const base = kind === 'dataset' ? `${HF_API}/datasets` : `${HF_API}/models`;
  const url = `${base}/${encodeURI(repoId)}`;
  const headers = { accept: 'application/json', 'user-agent': 'baffle-forge-pathclear' };
  if (token) headers.authorization = `Bearer ${token}`;

  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), timeoutMs);
  const t0 = Date.now();
  try {
    const res = await fetch(url, { headers, signal: ctl.signal, redirect: 'follow' });
    const ms = Date.now() - t0;
    if (res.status === 200) {
      const j = await res.json().catch(() => ({}));
      const base = {
        repo: repoId,
        kind,
        gated: j.gated || false,
        private: Boolean(j.private),
        sha: typeof j.sha === 'string' ? j.sha.slice(0, 12) : null,
        downloads: j.downloads ?? null,
        likes: j.likes ?? null,
        lastModified: j.lastModified || null,
        ms,
      };
      // A truthy `gated` field (`true` | `"auto"` | `"manual"`) means the repo HAS a gate — NOT that
      // we are blocked by it. HF enforces gating at resolve-time, so metadata alone cannot tell us
      // whether this token has been granted access. Probe an actual byte range to find out.
      if (j.gated) {
        const access = await probeGatedAccess(repoId, kind, headers, timeoutMs);
        return { ...base, status: access.ok ? 'ok' : 'gated', gateCleared: access.ok, gateHttp: access.httpStatus };
      }
      return { ...base, status: 'ok' };
    }
    if (res.status === 401 || res.status === 403) {
      return { repo: repoId, kind, status: 'gated', gated: true, httpStatus: res.status, ms };
    }
    if (res.status === 404) {
      return { repo: repoId, kind, status: 'missing', httpStatus: 404, ms };
    }
    return { repo: repoId, kind, status: 'error', httpStatus: res.status, ms };
  } catch (err) {
    return {
      repo: repoId,
      kind,
      status: 'error',
      error: err?.name === 'AbortError' ? `timeout after ${timeoutMs}ms` : String(err?.message || err).slice(0, 160),
      ms: Date.now() - t0,
    };
  } finally {
    clearTimeout(timer);
  }
}

/**
 * Collect every distinct HF id the current forge configuration can reach:
 *   - teachers from every `SOVEREIGN_TEACHER_POOLS` entry (or an explicit `--teachers` list)
 *   - base/profile models from `SOVEREIGN_MODEL_PROFILES` + `MODAL_MODEL_ALIASES`
 *   - dataset repos from every `DISTILL_DATASET_PRESETS` entry (or explicit `--preset`)
 */
export function collectPathclearTargets({ preset = '', teachers = '', datasets: extraDatasets = '', includeProfiles = true } = {}) {
  const models = new Map();
  const datasets = new Map();

  const addModel = (id, usedBy) => {
    if (!id) return;
    const cur = models.get(id) || { repo: id, usedBy: [] };
    if (!cur.usedBy.includes(usedBy)) cur.usedBy.push(usedBy);
    models.set(id, cur);
  };
  const addDataset = (id, usedBy) => {
    if (!id) return;
    const cur = datasets.get(id) || { repo: id, usedBy: [] };
    if (!cur.usedBy.includes(usedBy)) cur.usedBy.push(usedBy);
    datasets.set(id, cur);
  };

  if (teachers) {
    for (const entry of teachers.split(',').map((s) => s.trim()).filter(Boolean)) {
      addModel(resolveHfModelId(entry.split('@')[0]), 'teachers:explicit');
    }
  } else {
    for (const [poolName, pool] of Object.entries(SOVEREIGN_TEACHER_POOLS)) {
      for (const t of pool) addModel(t.model, `pool:${poolName}`);
    }
  }

  if (includeProfiles) {
    for (const [k, p] of Object.entries(SOVEREIGN_MODEL_PROFILES)) addModel(p.id, `profile:${k}`);
    for (const id of new Set(Object.values(MODAL_MODEL_ALIASES))) addModel(id, 'alias');
  }

  // Explicit `--datasets a,b,c` probes arbitrary repos WITHOUT touching the configured presets,
  // so candidate datasets can be vetted before anything is wired into DISTILL_DATASET_PRESETS.
  if (extraDatasets) {
    for (const d of extraDatasets.split(',').map((s) => s.trim()).filter(Boolean)) {
      addDataset(d, 'candidate:--datasets');
    }
  } else {
    const presetsToCheck = preset
      ? { [preset]: DISTILL_DATASET_PRESETS[preset] || [] }
      : DISTILL_DATASET_PRESETS;
    for (const [pName, sources] of Object.entries(presetsToCheck)) {
      for (const s of sources || []) addDataset(s.repo, `preset:${pName}`);
    }
  }

  return { models: [...models.values()], datasets: [...datasets.values()] };
}

/**
 * Run the full probe with bounded concurrency.
 */
export async function runForgePathclear({
  preset = '',
  teachers = '',
  datasets: extraDatasets = '',
  includeProfiles = true,
  token = '',
  concurrency = 8,
  timeoutMs = 12000,
} = {}) {
  const { models, datasets } = collectPathclearTargets({ preset, teachers, datasets: extraDatasets, includeProfiles });
  const jobs = [
    ...models.map((m) => ({ ...m, kind: 'model' })),
    ...datasets.map((d) => ({ ...d, kind: 'dataset' })),
  ];

  const results = new Array(jobs.length);
  let cursor = 0;
  const workers = Array.from({ length: Math.min(concurrency, jobs.length || 1) }, async () => {
    for (;;) {
      const idx = cursor++;
      if (idx >= jobs.length) return;
      const job = jobs[idx];
      const probe = await probeHfRepo(job.repo, { kind: job.kind, token, timeoutMs });
      results[idx] = { ...probe, usedBy: job.usedBy };
    }
  });
  await Promise.all(workers);

  const modelResults = results.filter((r) => r.kind === 'model');
  const datasetResults = results.filter((r) => r.kind === 'dataset');
  const tally = (arr, s) => arr.filter((r) => r.status === s).length;

  return {
    authenticated: Boolean(token),
    models: modelResults,
    datasets: datasetResults,
    summary: {
      total: results.length,
      ok: tally(results, 'ok'),
      gated: tally(results, 'gated'),
      missing: tally(results, 'missing'),
      error: tally(results, 'error'),
      missingModels: modelResults.filter((r) => r.status === 'missing').map((r) => r.repo),
      missingDatasets: datasetResults.filter((r) => r.status === 'missing').map((r) => r.repo),
    },
  };
}

const GLYPH = { ok: '✓', gated: '🔒', missing: '✗', error: '?' };

export function formatPathclearReport(rep) {
  const lines = [];
  lines.push(
    `Baffle Forge Path-Clear — HuggingFace Reachability Probe${rep.authenticated ? ' [authenticated]' : ' [anonymous]'}\n`,
  );

  const section = (title, rows) => {
    if (!rows.length) return;
    lines.push(`  ${title}`);
    for (const r of rows.sort((a, b) => a.repo.localeCompare(b.repo))) {
      const g = GLYPH[r.status] || '?';
      let detail;
      if (r.status === 'ok') {
        const dl = r.downloads != null ? `${r.downloads.toLocaleString()} dl` : '';
        detail = [r.sha ? `@${r.sha}` : '', dl, r.gateCleared ? 'gate cleared' : ''].filter(Boolean).join(' · ');
      } else if (r.status === 'gated') {
        detail =
          r.gateHttp === 401 || r.gateHttp === 403
            ? `gated — token cannot read it (HTTP ${r.gateHttp}); accept the licence on the repo page`
            : 'gated — access could not be verified (content probe failed)';
      } else if (r.status === 'missing') {
        detail = 'NOT FOUND (404)';
      } else {
        detail = `probe failed: ${r.error || `HTTP ${r.httpStatus}`} — INCONCLUSIVE`;
      }
      lines.push(`    ${g} ${r.repo.padEnd(46)} ${detail}`);
      if (r.status === 'missing' || r.status === 'gated') {
        lines.push(`      used by: ${r.usedBy.join(', ')}`);
      }
    }
    lines.push('');
  };

  section('Teacher / base models', rep.models);
  section('Seed datasets', rep.datasets);

  const s = rep.summary;
  lines.push(
    `  Summary: ${s.ok} ok · ${s.gated} gated · ${s.missing} missing · ${s.error} probe-error (of ${s.total})`,
  );
  if (s.missing > 0) {
    lines.push('');
    lines.push('  ⚠ MISSING REPOS WILL FAIL SILENTLY.');
    if (s.missingDatasets.length) {
      lines.push(
        `    fetch_hf_seed_prompts swallows dataset errors — these contribute 0 seeds and your`,
      );
      lines.push(`    mixture is silently reweighted: ${s.missingDatasets.join(', ')}`);
    }
    if (s.missingModels.length) {
      lines.push(`    These teachers will fail after Modal dispatch: ${s.missingModels.join(', ')}`);
    }
  }
  if (s.error > 0) {
    lines.push('');
    lines.push('  Note: `probe-error` means the check itself failed (network/DNS/timeout).');
    lines.push('        It is NOT evidence the repo is absent — re-run before concluding anything.');
  }
  return lines.join('\n') + '\n';
}

export function parsePathclearArgs(argv = []) {
  let preset = '';
  let teachers = '';
  let datasets = '';
  let includeProfiles = true;
  let json = false;
  let timeoutMs = 12000;
  let useToken = true;
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--preset') preset = String(argv[++i] || '').toLowerCase();
    else if (a === '--datasets' || a === '-d') datasets = argv[++i] || '';
    else if (a === '--teachers' || a === '--models' || a === '-m') teachers = argv[++i] || '';
    else if (a === '--no-profiles') includeProfiles = false;
    else if (a === '--json') json = true;
    else if (a === '--timeout') timeoutMs = Math.max(1000, Number(argv[++i] || timeoutMs));
    else if (a === '--anon' || a === '--no-token') useToken = false;
  }
  return { preset, teachers, datasets, includeProfiles, json, timeoutMs, useToken };
}

export async function forgePathclearCli(argv = [], { home } = {}) {
  const opts = parsePathclearArgs(argv);
  const token = opts.useToken ? discoverLocalHfToken({ home }) : '';
  const rep = await runForgePathclear({ ...opts, token });
  if (opts.json) {
    process.stdout.write(JSON.stringify(rep, null, 2) + '\n');
  } else {
    process.stdout.write(formatPathclearReport(rep));
  }
  return rep.summary.missing > 0 ? 1 : 0;
}