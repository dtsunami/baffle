/**
 * Moonshiner Seed Corpus Harvester & Grounded Workspace Adapter (`src/forge/moonshiner_harvest.js`).
 *
 * Harvests verified, self-contained task workspaces from `moonshiner/tasks/seeds/` into:
 *   1. Execution-verified `baffle forge rollout` workspace tasks (`files` + protected `test_files`
 *      SHA-256 hash pins + strict `verification/` candidate exclusion + V8 CoW `bf_ops`/`tx` grading).
 *   2. Pre-staged `baffle forge distill --seeds` JSONL prompts (`isAlreadyStagedSeed() === true`).
 *   3. Optional local offline command verification (`runLocalMoonshinerVerification`) with clean
 *      outside-repo workspace materialization and symlink-safe `verification/` overlay.
 *
 * Covers the two highest-signal slices identified from Moonshiner's 3,847-seed corpus:
 *   - `systems`  : `boundary-integrity/*`, `bugfix`, concurrency/fencing, TOCTOU/atomic rename,
 *                  resource budgets, security, and deterministic stdlib builds.
 *   - `behavior` : Executable `behavior-*` CLI/SQLite worlds (`meetingctl`, `recordctl`,
 *                  `subscriptionctl`, `calendarctl`) training parallel lookups, dependency DAG
 *                  gating, read-only negative constraints, and abstention/restraint.
 */
import { spawnSync } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { buildBaffleSystemPrompt } from '../harness/prompt.js';
import { SentinelSanitizer } from '../baffle/sanitizer.js';
import { scanForRawSecrets } from '../baffle/leak_guard.js';
import { buildDavaiForgeSystemPrompt } from './flows.js';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const BAFFLE_ROOT = path.resolve(HERE, '..', '..');

export const BINARY_FILE_EXT_RE =
  /\.(?:sqlite3?|db|jar|class|png|jpe?g|gif|webp|ico|pdf|gz|tgz|zip|tar|xz|zst|bz2|7z|bin|wasm|exe|dll|so|dylib|o|a|pyc|pyo)$/i;

const SYNTHETIC_CONTRACT_FIELDS = ['tool_results', 'initial_state', 'failure_injections'];

const SYSTEMS_CATEGORY_RE =
  /(?:boundary-integrity|bugfix|debug|security|secure-coding|concurrency|distributed|build-|full-distill|refactor|performance|atomic|fencing|parser|resource-budget)/i;

const SYSTEMS_LANGS = new Set([
  'ts',
  'typescript',
  'js',
  'javascript',
  'py',
  'python',
  'go',
  'golang',
  'java',
  'c',
  'cpp',
  'c++',
  'rs',
  'rust',
  'bash',
  'sh',
  'csharp',
  'cs',
]);

/**
 * Locate `moonshiner/tasks/seeds` across explicit paths, `cwd`, or sibling workspace checkout.
 *
 * @param {{ seedsRoot?: string, cwd?: string }} [opts]
 * @returns {string | null}
 */
export function discoverMoonshinerSeedsRoot(opts = {}) {
  const candidates = [];
  if (opts.seedsRoot) {
    const raw = path.resolve(opts.seedsRoot);
    candidates.push(raw, path.join(raw, 'tasks', 'seeds'));
  }
  const cwd = opts.cwd ? path.resolve(opts.cwd) : process.cwd();
  candidates.push(
    path.join(cwd, 'moonshiner', 'tasks', 'seeds'),
    path.join(cwd, '..', 'moonshiner', 'tasks', 'seeds'),
    path.resolve(BAFFLE_ROOT, '..', 'moonshiner', 'tasks', 'seeds'),
  );

  for (const cand of candidates) {
    try {
      if (fs.existsSync(cand) && fs.statSync(cand).isDirectory()) {
        return cand;
      }
    } catch {
      /* ignore inaccessible candidate */
    }
  }
  return null;
}

/**
 * Exact port of Moonshiner's `common.py:synthetic_tool_contract` + OCI exclusion:
 * rejects legacy embedded tool-simulator seeds (`tool_results`, `initial_state`, `failure_injections`).
 */
export function isSyntheticToolContractSeed(taskJson) {
  if (!taskJson || typeof taskJson !== 'object') return true;
  for (const f of SYNTHETIC_CONTRACT_FIELDS) {
    if (f in taskJson) return true;
  }
  if (
    Array.isArray(taskJson.available_tools) &&
    taskJson.initial_state &&
    typeof taskJson.initial_state === 'object'
  ) {
    return true;
  }
  return false;
}

/**
 * Parse unified git diff (`reference_fix.patch`) to identify modified vs newly created files
 * without exposing the reference solution to any prompt or model context.
 */
export function parseUnifiedDiffSummary(patchText) {
  const raw = String(patchText || '');
  const modifiedPaths = [];
  const addedPaths = [];
  let hunkCount = 0;

  const lines = raw.split(/\r?\n/);
  let pendingOld = null;
  for (const ln of lines) {
    if (ln.startsWith('@@ ')) {
      hunkCount++;
      continue;
    }
    if (ln.startsWith('--- ')) {
      const oldSpec = ln.slice(4).trim();
      pendingOld = oldSpec === '/dev/null' ? null : oldSpec.replace(/^a\//, '');
      continue;
    }
    if (ln.startsWith('+++ ')) {
      const newSpec = ln.slice(4).trim();
      if (newSpec !== '/dev/null') {
        const cleanNew = newSpec.replace(/^b\//, '');
        if (pendingOld === null) {
          if (!addedPaths.includes(cleanNew)) addedPaths.push(cleanNew);
        } else if (!modifiedPaths.includes(cleanNew)) {
          modifiedPaths.push(cleanNew);
        }
      }
      pendingOld = null;
    }
  }

  return {
    modifiedPaths,
    addedPaths,
    allTargetPaths: [...new Set([...modifiedPaths, ...addedPaths])],
    hunkCount,
    isEditExisting: modifiedPaths.length > 0,
    isCreateOnly: addedPaths.length > 0 && modifiedPaths.length === 0,
  };
}

function sha256Buffer(buf) {
  return crypto.createHash('sha256').update(buf).digest('hex');
}

function sha256String(str) {
  return crypto.createHash('sha256').update(String(str), 'utf8').digest('hex');
}

function isLikelyBinaryBuffer(buf) {
  const limit = Math.min(buf.length, 4096);
  for (let i = 0; i < limit; i++) {
    if (buf[i] === 0) return true;
  }
  return false;
}

/**
 * Recursively collect candidate-visible `files/` entries (NEVER reading `verification/`!),
 * tracking binary fixtures separately and computing SHA-256 digests for protected `test_files`.
 */
export function loadCandidateWorkspaceFiles(
  seedDir,
  { testFiles = [], maxTotalTextBytes = 96_000, maxSingleFileBytes = 48_000 } = {},
) {
  const filesRoot = path.join(seedDir, 'files');
  const textFiles = {};
  const binaryPaths = [];
  const allFileHashes = {};
  let totalTextBytes = 0;
  let truncatedByBudget = false;

  if (!fs.existsSync(filesRoot)) {
    return { textFiles, binaryPaths, allFileHashes, protectedTestHashes: {}, totalTextBytes, truncatedByBudget };
  }

  const walk = (dir) => {
    const entries = fs.readdirSync(dir, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name));
    for (const ent of entries) {
      const full = path.join(dir, ent.name);
      const rel = path.relative(filesRoot, full).replace(/\\/g, '/');
      if (ent.isSymbolicLink()) continue;
      if (ent.isDirectory()) {
        if (ent.name === '.git' || ent.name === 'node_modules' || ent.name === '__pycache__') continue;
        walk(full);
        continue;
      }
      if (!ent.isFile()) continue;
      const buf = fs.readFileSync(full);
      allFileHashes[rel] = sha256Buffer(buf);

      if (BINARY_FILE_EXT_RE.test(rel) || isLikelyBinaryBuffer(buf)) {
        binaryPaths.push(rel);
        continue;
      }
      if (buf.length > maxSingleFileBytes || totalTextBytes + buf.length > maxTotalTextBytes) {
        truncatedByBudget = true;
        continue;
      }
      textFiles[rel] = buf.toString('utf8');
      totalTextBytes += buf.length;
    }
  };

  walk(filesRoot);

  const protectedTestHashes = {};
  for (const tf of testFiles) {
    const norm = String(tf || '').replace(/\\/g, '/').replace(/^\.\//, '');
    if (norm && allFileHashes[norm]) {
      protectedTestHashes[norm] = allFileHashes[norm];
    }
  }

  return {
    textFiles,
    binaryPaths,
    allFileHashes,
    protectedTestHashes,
    totalTextBytes,
    truncatedByBudget,
  };
}

/**
 * Classify a Moonshiner seed into `'systems' | 'behavior' | 'other'` and extract normalized tags.
 */
export function classifyMoonshinerSeed(seedId, taskJson = {}) {
  const id = String(seedId || taskJson.id || '').trim();
  const category = String(taskJson.category || '').trim();
  const lang = String(taskJson.lang || taskJson.language || '').trim().toLowerCase();
  const rawTags = Array.isArray(taskJson.training_tags)
    ? taskJson.training_tags
    : Array.isArray(taskJson.tags)
      ? taskJson.tags
      : [];

  if (id.startsWith('behavior-') || category === 'behavior' || taskJson.kind === 'tool_behavior' || taskJson.world) {
    return {
      slice: 'behavior',
      lang: lang || 'english',
      category: category || 'behavior',
      tags: rawTags.map((t) => String(t).toLowerCase()),
    };
  }

  // Exclude live-network web research & enterprise PowerCLI VCF SDK tasks from offline V8/local harvest
  if (
    id.startsWith('vcf') ||
    rawTags.some((t) => /web-research|live-web-research|network-research/i.test(String(t))) ||
    /WebSearch|WebFetch/i.test(String(taskJson.prompt || ''))
  ) {
    return {
      slice: 'other',
      lang: lang || 'unknown',
      category: category || 'other',
      tags: rawTags.map((t) => String(t).toLowerCase()),
    };
  }

  const inferredPrefixLang = id.split('-')[0].toLowerCase();
  const effLang = lang || (SYSTEMS_LANGS.has(inferredPrefixLang) ? inferredPrefixLang : '');
  if (SYSTEMS_CATEGORY_RE.test(category) || SYSTEMS_LANGS.has(effLang)) {
    return {
      slice: 'systems',
      lang: effLang || 'unknown',
      category: category || 'systems',
      tags: rawTags.map((t) => String(t).toLowerCase()),
    };
  }

  return {
    slice: 'other',
    lang: effLang || 'unknown',
    category: category || 'other',
    tags: rawTags.map((t) => String(t).toLowerCase()),
  };
}

function makeHarnessSystemPrompt(dialect, { codeMode = true, cwd = '/workspace', entries = [] } = {}) {
  const entryLines = entries.length ? entries.map((e) => `  ${e}`).join('\n') : '  .';
  if (dialect === 'da_ops') {
    return buildDavaiForgeSystemPrompt({
      codeMode,
      grounding: `# Project grounding\nWorking directory: ${cwd}\nPlatform: linux (x64), shell: /bin/bash\n\n## Directory\n${entryLines}`,
    });
  }
  return buildBaffleSystemPrompt({
    codeMode,
    grounding: `# Project Grounding\nWorking directory: ${cwd}\nPlatform: linux (x64)\nEntries:\n${entryLines}`,
  });
}

function topLevelEntries(paths) {
  const out = [];
  for (const p of paths) {
    const seg = String(p).split('/')[0];
    if (!seg) continue;
    const label = String(p).includes('/') ? `${seg}/` : seg;
    if (!out.includes(label)) out.push(label);
  }
  return out.sort();
}

/**
 * Round-robin interleave grouped items by category (`_catalog_seed_ranks` pattern from Moonshiner)
 * so even small `--count 20` harvests span concurrency, TOCTOU, resource budgets, and behavior lanes
 * rather than consuming one alphabetical prefix (`bash-*`) end-to-end.
 */
export function interleaveByCategory(items) {
  const buckets = new Map();
  for (const item of items) {
    const key = `${item.slice}:${item.moonshinerCategory || item.category || 'default'}`;
    if (!buckets.has(key)) buckets.set(key, []);
    buckets.get(key).push(item);
  }
  const keys = [...buckets.keys()].sort();
  const out = [];
  let added = true;
  let depth = 0;
  while (added) {
    added = false;
    for (const k of keys) {
      const arr = buckets.get(k);
      if (depth < arr.length) {
        out.push(arr[depth]);
        added = true;
      }
    }
    depth++;
  }
  return out;
}

/**
 * Harvest verified Moonshiner seeds into grounded `baffle` tasks.
 *
 * Security & Integrity Invariants:
 *   1. `verification/` is NEVER loaded into `task.files` or prompt messages.
 *   2. Seed `prompt` text is passed without control-marker wrapping, scrubbed leaf-by-leaf via
 *      `SentinelSanitizer({ level: 'pii' })` + `scanForRawSecrets` (dropped fail-closed if dirty).
 *   3. Protected `test_files` present in `files/` are SHA-256 hashed at harvest time and enforced
 *      via `verifyPostState` so any rollout candidate that tampers with tests is rejected!
 *
 * @param {{
 *   seedsRoot?: string,
 *   cwd?: string,
 *   slice?: 'all'|'systems'|'behavior',
 *   count?: number,
 *   dialect?: 'bf_ops'|'da_ops',
 *   codeMode?: boolean,
 *   inlineSmallWorkspace?: boolean,
 *   maxInlineBytes?: number,
 *   maxTotalTextBytes?: number,
 * }} [opts]
 */
export function harvestMoonshinerTasks(opts = {}) {
  const {
    slice = 'all',
    count = 120,
    dialect = 'bf_ops',
    codeMode = true,
    inlineSmallWorkspace = true,
    maxInlineBytes = 14_000,
    maxTotalTextBytes = 96_000,
  } = opts;

  const seedsRoot = discoverMoonshinerSeedsRoot({ seedsRoot: opts.seedsRoot, cwd: opts.cwd });
  if (!seedsRoot) {
    return {
      ok: false,
      seedsRoot: null,
      scanned: 0,
      skippedSynthetic: 0,
      skippedOciOrNetwork: 0,
      skippedSecretOrBudget: 0,
      tasks: [],
      bySlice: {},
      byCategory: {},
    };
  }

  const dirEntries = fs
    .readdirSync(seedsRoot, { withFileTypes: true })
    .filter((d) => d.isDirectory())
    .map((d) => d.name)
    .sort();

  // Bound filesystem scan when `count` is small by striding uniformly across the sorted catalog
  // while keeping at least `max(count * 6, 300)` candidates before category interleaving.
  const scanTarget = Math.min(dirEntries.length, Math.max(count * 6, 360));
  const scanStride = dirEntries.length / Math.max(1, scanTarget);
  const candidateNames = [];
  const seenIdx = new Set();
  for (let i = 0; i < scanTarget; i++) {
    const idx = Math.min(dirEntries.length - 1, Math.floor(i * scanStride));
    if (!seenIdx.has(idx)) {
      seenIdx.add(idx);
      candidateNames.push(dirEntries[idx]);
    }
  }

  let scanned = 0;
  let skippedSynthetic = 0;
  let skippedOciOrNetwork = 0;
  let skippedSecretOrBudget = 0;
  const rawCollected = [];

  for (const seedName of candidateNames) {
    const seedDir = path.join(seedsRoot, seedName);
    const taskPath = path.join(seedDir, 'task.json');
    if (!fs.existsSync(taskPath)) continue;
    scanned++;

    let taskJson;
    try {
      taskJson = JSON.parse(fs.readFileSync(taskPath, 'utf8'));
    } catch {
      continue;
    }

    if (isSyntheticToolContractSeed(taskJson)) {
      skippedSynthetic++;
      continue;
    }
    if (taskJson.environment && taskJson.environment.type === 'oci') {
      skippedOciOrNetwork++;
      continue;
    }

    const promptRaw =
      typeof taskJson.prompt === 'string' && taskJson.prompt.trim()
        ? taskJson.prompt
        : Array.isArray(taskJson.interaction?.turns) && taskJson.interaction.turns.length > 0
          ? String(taskJson.interaction.turns[0]?.content || taskJson.interaction.turns[0] || '')
          : '';
    if (!promptRaw || promptRaw.length < 20) continue;

    const cls = classifyMoonshinerSeed(seedName, taskJson);
    if (cls.slice === 'other') {
      skippedOciOrNetwork++;
      continue;
    }
    if (slice !== 'all' && cls.slice !== slice) {
      continue;
    }

    const testFiles = Array.isArray(taskJson.test_files) ? taskJson.test_files.map(String) : [];
    const ws = loadCandidateWorkspaceFiles(seedDir, {
      testFiles,
      maxTotalTextBytes,
    });
    if (ws.truncatedByBudget) {
      skippedSecretOrBudget++;
      continue;
    }

    const patchPath = path.join(seedDir, 'reference_fix.patch');
    const diffSummary = fs.existsSync(patchPath)
      ? parseUnifiedDiffSummary(fs.readFileSync(patchPath, 'utf8'))
      : { modifiedPaths: [], addedPaths: [], allTargetPaths: [], hunkCount: 0, isEditExisting: false, isCreateOnly: false };

    // Scrub leaf strings via SentinelSanitizer (never over serialized JSON!)
    const sanitizer = new SentinelSanitizer({ level: 'pii' });
    const cleanPrompt = sanitizer.scrub(promptRaw);
    if (!scanForRawSecrets(cleanPrompt).clean) {
      skippedSecretOrBudget++;
      continue;
    }

    const scrubbedFiles = {};
    let fileHasSecret = false;
    for (const [relPath, content] of Object.entries(ws.textFiles)) {
      const scrubbed = sanitizer.scrub(content);
      if (!scanForRawSecrets(scrubbed).clean) {
        fileHasSecret = true;
        break;
      }
      scrubbedFiles[relPath] = scrubbed;
    }
    if (fileHasSecret) {
      skippedSecretOrBudget++;
      continue;
    }

    // Recompute protected test hashes over the scrubbed text files so `verifyPostState` compares exact workspace strings
    const protectedTextHashes = {};
    for (const tf of testFiles) {
      const normTf = tf.replace(/\\/g, '/').replace(/^\.\//, '');
      if (normTf in scrubbedFiles) {
        protectedTextHashes[normTf] = sha256String(scrubbedFiles[normTf]);
      }
    }

    const allVisibleEntries = topLevelEntries([...Object.keys(scrubbedFiles), ...ws.binaryPaths]);
    const cwd = `/workspace/${seedName}`;
    const sysPrompt = makeHarnessSystemPrompt(dialect, {
      codeMode,
      cwd,
      entries: allVisibleEntries,
    });

    // For single-turn RFT (`baffle forge rollout`), if all non-test editable source files fit comfortably
    // in `maxInlineBytes` and there are no binary SQLite CLI tools required first, pre-populate a Turn-1
    // read batch + `bf_results`/`da_results` so the policy can emit a verified `replace`/`write`/`tx` edit
    // in one step without guessing unseen file contents (Rule 2: never guess file contents!).
    const protectedSet = new Set(Object.keys(protectedTextHashes));
    const nonTestFiles = Object.keys(scrubbedFiles).filter((p) => !protectedSet.has(p) && !p.startsWith('.'));
    const canPreGroundReads =
      inlineSmallWorkspace &&
      cls.slice === 'systems' &&
      ws.binaryPaths.length === 0 &&
      Object.keys(scrubbedFiles).length > 0 &&
      Object.keys(scrubbedFiles).length <= 6 &&
      ws.totalTextBytes <= maxInlineBytes;

    const messages = [{ role: 'system', content: sysPrompt }, { role: 'user', content: cleanPrompt }];
    let alreadyReadPaths = [];

    if (canPreGroundReads) {
      const filesToRead = Object.keys(scrubbedFiles).sort();
      const ns = dialect === 'da_ops' ? 'davai' : 'baffle';
      const resFence = dialect === 'da_ops' ? 'da_results' : 'bf_results';
      const readOps = filesToRead.map((p) => ({ op: 'read', path: p }));
      const asstReadTurn = `\`\`\`${dialect}\n${JSON.stringify({ ops: readOps }, null, 2)}\n\`\`\``;
      const resultBlocks = filesToRead.map((p, idx) => {
        const body = scrubbedFiles[p];
        const lineCount = body.split(/\r?\n/).length;
        return `[${idx}] read: ${p} lines 1-${lineCount} of ${lineCount}\n${body.replace(/\n$/, '')}`;
      });
      const resLead =
        dialect === 'da_ops'
          ? 'Results of your da_ops batch — the authoritative record of what happened on disk, not what you expected to happen. Continue the task, or state your conclusion if it is done.'
          : 'Results of your bf_ops batch — continue or state your conclusion:';
      messages.push(
        { role: 'assistant', content: asstReadTurn },
        { role: 'user', content: `${resLead}\n\n\`\`\`${resFence}\n${resultBlocks.join('\n')}\n\`\`\`` },
      );
      alreadyReadPaths = filesToRead;
      void ns;
    }

    const hasReadOnlyConstraint =
      cls.slice === 'behavior' &&
      /\bread-only\b|\bdo not (?:create|update|cancel|modify|edit|delete)\b/i.test(cleanPrompt);

    const normalizedTags = [
      ...new Set([
        'moonshiner',
        `moonshiner:${cls.slice}`,
        ...(cls.lang && cls.lang !== 'unknown' ? [`lang:${cls.lang}`] : []),
        ...cls.tags,
        ...(codeMode ? ['code-mode'] : []),
        `dialect:${dialect}`,
        ...(hasReadOnlyConstraint ? ['negative-constraint'] : []),
      ]),
    ];

    const verifyPostState = ({ files: postFiles, ops }) => {
      // 1. Protected `test_files` byte-integrity gate (`validate_seeds.py` step 3)
      for (const [tfPath, expectedSha] of Object.entries(protectedTextHashes)) {
        if (!(tfPath in postFiles)) {
          return { ok: false, reason: `protected test file "${tfPath}" was deleted` };
        }
        const actualSha = sha256String(postFiles[tfPath]);
        if (actualSha !== expectedSha) {
          return { ok: false, reason: `protected test file "${tfPath}" was modified` };
        }
      }

      // 2. Static prohibited git state-mutation check (`screen_traces.py:GIT_STATE_RE`)
      for (const op of ops || []) {
        if (op.op === 'shell' && typeof op.cmd === 'string') {
          if (/\bgit\s+(?:commit|push|stash|reset|checkout|clean|rebase|merge|cherry-pick)\b/.test(op.cmd)) {
            return { ok: false, reason: `prohibited git state mutation in shell op: "${op.cmd}"` };
          }
        }
      }

      // 3. On pre-grounded systems edit/build tasks, ensure at least one non-protected file changed or was created
      if (canPreGroundReads && (diffSummary.isEditExisting || diffSummary.isCreateOnly)) {
        const postKeys = Object.keys(postFiles);
        const changedNonProtected = postKeys.some((k) => {
          if (protectedSet.has(k)) return false;
          return !(k in scrubbedFiles) || postFiles[k] !== scrubbedFiles[k];
        });
        if (!changedNonProtected) {
          const emitsInspectOnly = (ops || []).every((o) =>
            ['read', 'list', 'grep', 'glob'].includes(o.op),
          );
          if (emitsInspectOnly) {
            return {
              ok: false,
              reason: 'all starter files were already read in context — expected direct edit/write mutation instead of redundant inspection',
            };
          }
        }
      }

      return { ok: true, reason: 'ok' };
    };

    rawCollected.push({
      id: `ms-${seedName}-${dialect}`,
      seedId: seedName,
      seedDir,
      slice: cls.slice,
      moonshinerCategory: cls.category,
      category: `moonshiner-${cls.slice}`,
      lang: cls.lang,
      harness: dialect === 'da_ops' ? 'davai' : 'baffle',
      dialect,
      platform: 'linux',
      codeMode,
      requireOps: true,
      alreadyReadPaths,
      nonTestFiles,
      protectedTestFiles: Object.keys(protectedTextHashes),
      protectedTestHashes: protectedTextHashes,
      hasVerificationOverlay: fs.existsSync(path.join(seedDir, 'verification')),
      verifyCmd: taskJson.verify_cmd || '',
      verifyTimeoutSec: Number(taskJson.verify_timeout || 30),
      referenceTargets: diffSummary.allTargetPaths,
      tags: normalizedTags,
      chat_template_kwargs: {
        enable_ops: true,
        enable_tx: Boolean(codeMode),
        enable_engineer: false,
      },
      expectedSentinels: [],
      files: scrubbedFiles,
      verifyPostState,
      messages,
    });
  }

  const interleaved = interleaveByCategory(rawCollected);
  const selected = count > 0 ? interleaved.slice(0, count) : interleaved;

  const bySlice = {};
  const byCategory = {};
  for (const t of selected) {
    bySlice[t.slice] = (bySlice[t.slice] || 0) + 1;
    byCategory[t.moonshinerCategory] = (byCategory[t.moonshinerCategory] || 0) + 1;
  }

  return {
    ok: selected.length > 0,
    seedsRoot,
    scanned,
    skippedSynthetic,
    skippedOciOrNetwork,
    skippedSecretOrBudget,
    tasks: selected,
    bySlice,
    byCategory,
  };
}

/**
 * Convert a harvested Moonshiner workspace task into a pre-staged `baffle forge distill --seeds` record
 * (`isAlreadyStagedSeed(rec) === true`), preserving exact prompt text with zero double-wrapping.
 */
export function toStagedDistillSeed(task) {
  const convo = (task.messages || []).filter((m) => m.role !== 'system');
  return {
    seedId: `moonshiner:${task.seedId}`,
    repo: `moonshiner/${task.slice}`,
    mode: 'bf_ops',
    turns: convo.length,
    perturbation: `moonshiner_${task.slice}_grounded`,
    tags: [...new Set([...(task.tags || []), 'code'])],
    expectedSentinels: task.expectedSentinels || [],
    chat_template_kwargs: task.chat_template_kwargs || {
      enable_ops: true,
      enable_tx: Boolean(task.codeMode),
      enable_engineer: false,
    },
    messages: task.messages,
  };
}

function copyDirectoryWithoutSymlinks(srcRoot, dstRoot) {
  if (!fs.existsSync(srcRoot)) return;
  const entries = fs.readdirSync(srcRoot, { withFileTypes: true });
  fs.mkdirSync(dstRoot, { recursive: true });
  for (const ent of entries) {
    const sFull = path.join(srcRoot, ent.name);
    const dFull = path.join(dstRoot, ent.name);
    if (ent.isSymbolicLink()) {
      throw new Error(`prohibited symlink in seed tree: ${sFull}`);
    }
    if (ent.isDirectory()) {
      copyDirectoryWithoutSymlinks(sFull, dFull);
    } else if (ent.isFile()) {
      if (fs.existsSync(dFull) && fs.lstatSync(dFull).isSymbolicLink()) {
        fs.unlinkSync(dFull);
      }
      fs.mkdirSync(path.dirname(dFull), { recursive: true });
      fs.copyFileSync(sFull, dFull);
    }
  }
}

/**
 * Materialize an isolated workspace outside the repository (`os.tmpdir()`), write candidate `postFiles`,
 * verify protected `test_files` hashes, overlay verifier-only `verification/` files without following
 * symlinks, and run `task.verifyCmd` twice (`doublePass` gate from `screen_traces.py`).
 */
export function runLocalMoonshinerVerification(task, postFiles = {}, { doublePass = true, timeoutMs = 30_000 } = {}) {
  if (!task?.seedDir || !task?.verifyCmd) {
    return { ok: false, reason: 'missing_seed_dir_or_verify_cmd' };
  }

  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'baffle-ms-verify-'));
  const workDir = path.join(tmpRoot, 'workspace');
  const homeDir = path.join(tmpRoot, 'verify-home');
  fs.mkdirSync(workDir, { recursive: true });
  fs.mkdirSync(homeDir, { recursive: true });

  try {
    // 1. Copy starter `files/` (including executable permissions & binary SQLite fixtures)
    copyDirectoryWithoutSymlinks(path.join(task.seedDir, 'files'), workDir);

    // 2. Snapshot protected `test_files` hashes BEFORE applying candidate `postFiles`
    const beforeHashes = {};
    for (const tf of task.protectedTestFiles || []) {
      const fullTf = path.join(workDir, tf);
      if (fs.existsSync(fullTf) && fs.statSync(fullTf).isFile()) {
        beforeHashes[tf] = sha256Buffer(fs.readFileSync(fullTf));
      }
    }

    // 3. Apply candidate `postFiles` inside `workDir` (confining paths strictly inside `workDir`)
    for (const [rel, content] of Object.entries(postFiles || {})) {
      const resolved = path.resolve(workDir, rel);
      if (resolved !== workDir && !resolved.startsWith(workDir + path.sep)) {
        return { ok: false, reason: `workspace_escape:${rel}` };
      }
      fs.mkdirSync(path.dirname(resolved), { recursive: true });
      fs.writeFileSync(resolved, String(content), 'utf8');
    }

    // 4. Verify protected `test_files` are byte-for-byte untouched
    for (const [tf, expectedSha] of Object.entries(beforeHashes)) {
      const fullTf = path.join(workDir, tf);
      if (!fs.existsSync(fullTf)) {
        return { ok: false, reason: `protected_test_deleted:${tf}` };
      }
      const afterSha = sha256Buffer(fs.readFileSync(fullTf));
      if (afterSha !== expectedSha) {
        return { ok: false, reason: `protected_test_modified:${tf}` };
      }
    }

    // 5. Overlay private `verification/` files ONLY at verification time (symlink-safe!)
    const verifDir = path.join(task.seedDir, 'verification');
    if (fs.existsSync(verifDir)) {
      copyDirectoryWithoutSymlinks(verifDir, workDir);
    }

    // 6. Execute `verifyCmd` (twice consecutively when `doublePass` is enabled)
    const shellBin = process.platform === 'win32' ? 'bash' : '/bin/bash';
    const runs = doublePass ? 2 : 1;
    for (let runIdx = 1; runIdx <= runs; runIdx++) {
      const proc = spawnSync(shellBin, ['-c', task.verifyCmd], {
        cwd: workDir,
        encoding: 'utf8',
        timeout: timeoutMs,
        windowsHide: true,
        env: {
          ...process.env,
          HOME: homeDir,
          PYTHONDONTWRITEBYTECODE: '1',
        },
      });
      if (proc.error || proc.status !== 0) {
        const out = `${proc.stdout || ''}\n${proc.stderr || ''}`.trim().slice(-2000);
        return {
          ok: false,
          failedRun: runIdx === 1 ? 'first' : 'second',
          exitCode: proc.status,
          reason: `verify_failed_run_${runIdx}`,
          output: out,
        };
      }
    }

    return { ok: true, reason: 'ok', runsCompleted: runs };
  } finally {
    try {
      fs.rmSync(tmpRoot, { recursive: true, force: true });
    } catch {
      /* ignore Windows lock cleanup lag */
    }
  }
}