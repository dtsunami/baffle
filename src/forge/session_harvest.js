/**
 * Daily-Driver Session Scenario & Rollout Harvester (`src/forge/session_harvest.js`).
 *
 * Extracts personalized, execution-verifiable engineering scenarios and multi-turn `bf_ops`/`tx`
 * SFT trajectories from local Baffle (and imported sibling) sessions — regardless of which
 * daily-driver model (`Claude`, `Gemini`, `DeepSeek-1214`, `Muse-Glimmer-1.5`, `Qwen4`, `Ripple`)
 * originally drove the session!
 *
 * Supports two complementary extraction sources:
 *   1. Native `scenarios/episodes.jsonl` + `scenarios/blobs/<sha>.txt` recorded automatically by
 *      `SessionScenarioRecorder` (exact pre-images, file stats, per-turn diffs, shell test exit codes,
 *      `t=0` replay AND `ff` fast-forward to any decisive edit turn `k`).
 *   2. Retroactive `transcript.jsonl` reconstruction for older pre-recorder sessions (rebuilds initial
 *      `baseFiles` & `postFiles` directly from full-file `read` observations + `write` / `replace` ops!).
 *
 * Produces:
 *   - Grounded `rollout.js`-compatible workspace tasks (`files` + `messages` + `verifyPostState` +
 *     `canonicalFallback`) ready for `baffle forge rollout --from-sessions` Best-of-K on-policy RFT!
 *   - Clean workstyle SFT trajectories (`sft_workstyle.jsonl`) with transient `BATCH REJECTED` errors
 *     either filtered or converted into Turn-2 recovery trajectories.
 */
import fs from 'node:fs';
import path from 'node:path';
import { buildBaffleSystemPrompt, buildSwaSyntaxAnchor } from '../harness/prompt.js';
import { extractBfOps } from '../harness/parser.js';
import { normalizeBfBatch, simulateReplaceContent } from '../harness/planner.js';
import { stripResidualThinkTags, sanitizeReasoningContent } from '../harness/loop.js';
import { scanForRawSecrets } from '../baffle/leak_guard.js';
import { materializeScenarioWorkspace, buildUnifiedDiff } from '../session/scenario_recorder.js';
import { extractSentinelTokens } from './distill.js';
import { canonicalizeMultilinePayloads } from './dataset.js';

export const DEFAULT_HARVEST_FF_MAX_CHARS = 160_000;

function normalizeRel(p) {
  return String(p || '')
    .trim()
    .replace(/\\/g, '/')
    .replace(/^\.\//, '');
}

/**
 * Bound multi-turn fast-forward (`ff`) rollout prompt size so 30+ turn daily-driver sessions
 * (`ws-*_ep-*-ff32`) never overflow batch vLLM `--max-model-len` while preserving `system`,
 * the initial user goal, and the most recent 2 exchanges verbatim.
 */
export function compactHarvestPrefixMessages(messages, maxChars = DEFAULT_HARVEST_FF_MAX_CHARS) {
  const cloned = JSON.parse(JSON.stringify(Array.isArray(messages) ? messages : []));
  const measure = () =>
    cloned.reduce(
      (sum, m) =>
        sum +
        String(m?.content || '').length +
        (typeof m?.reasoning_content === 'string' ? m.reasoning_content.length : 0),
      0,
    );

  if (measure() <= maxChars || cloned.length <= 6) {
    return cloned;
  }

  const targetChars = Math.floor(maxChars * 0.72);
  const protectedFrom = Math.max(2, cloned.length - 4); // protect system + first user goal + latest 2 exchanges

  for (let i = 2; i < protectedFrom && measure() > targetChars; i++) {
    const m = cloned[i];
    const txt = String(m?.content || '');
    if (m?.role === 'user' && txt.slice(0, 256).includes('```bf_results') && txt.length > 900) {
      const headerLines = txt
        .split('\n')
        .filter((ln) => /^\[\d+\]\s+\w+/.test(ln.trim()))
        .slice(0, 8)
        .map((ln) => `  ${ln.slice(0, 140)}`)
        .join('\n');
      m.content =
        `[earlier bf_results compacted to free context (~${Math.round(txt.length / 1024)} KB); re-read specific line ranges if needed]\n` +
        (headerLines || '  (op results omitted)');
    }
  }

  for (let i = 2; i < protectedFrom && measure() > targetChars; i++) {
    const m = cloned[i];
    if (m?.role === 'assistant') {
      if (typeof m.reasoning_content === 'string' && m.reasoning_content.length > 0) {
        delete m.reasoning_content;
      }
      const txt = String(m.content || '');
      if (txt.length > 8000) {
        m.content = `${txt.slice(0, 2000)}\n…[earlier assistant turn truncated by auto-compact]…\n${txt.slice(-1200)}`;
      }
    }
  }

  for (let i = 2; i < protectedFrom && measure() > targetChars; i++) {
    const m = cloned[i];
    const txt = String(m?.content || '');
    if (m?.role === 'user' && txt.length > 1800) {
      m.content = `${txt.slice(0, 1200)}\n…[earlier observation truncated by auto-compact]…\n${txt.slice(-400)}`;
    }
  }

  return cloned;
}

/**
 * Build a deterministic `verifyPostState` function from an episode's before -> after file map
 * so `baffle forge rollout --from-sessions` grades candidate open-weight rollouts against the
 * engineer's actual accepted workspace outcome!
 */
export function buildScenarioPostStateVerifier({ baseFiles = {}, expectedPostFiles = {}, strictExact = false } = {}) {
  const mutatedPaths = [];
  const deletedPaths = [];
  const untouchedPaths = [];

  const allPaths = new Set([...Object.keys(baseFiles), ...Object.keys(expectedPostFiles)]);
  for (const rel of allPaths) {
    const b = baseFiles[rel];
    const p = expectedPostFiles[rel];
    if (b !== undefined && p === undefined) {
      deletedPaths.push(rel);
    } else if (p !== undefined && b !== p) {
      mutatedPaths.push(rel);
    } else if (b !== undefined && p === b) {
      untouchedPaths.push(rel);
    }
  }

  // Precompute key added/removed non-trivial lines per mutated file for semantic diff equivalence
  const diffAnchors = new Map();
  for (const rel of mutatedPaths) {
    const bLines = new Set(String(baseFiles[rel] ?? '').replace(/\r\n/g, '\n').split('\n').map((l) => l.trim()).filter(Boolean));
    const pLines = String(expectedPostFiles[rel] ?? '').replace(/\r\n/g, '\n').split('\n').map((l) => l.trim()).filter(Boolean);
    const pSet = new Set(pLines);
    const added = pLines.filter((l) => !bLines.has(l) && l.length >= 4 && !/^[/#*{}]/.test(l)).slice(0, 12);
    const removed = [...bLines].filter((l) => !pSet.has(l) && l.length >= 4 && !/^[/#*{}]/.test(l)).slice(0, 8);
    diffAnchors.set(rel, { added, removed });
  }

  return ({ files: candidateFiles }) => {
    for (const delRel of deletedPaths) {
      if (Object.prototype.hasOwnProperty.call(candidateFiles, delRel)) {
        return { ok: false, reason: `expected "${delRel}" to be deleted` };
      }
    }

    for (const keepRel of untouchedPaths) {
      if (candidateFiles[keepRel] !== baseFiles[keepRel]) {
        return { ok: false, reason: `unrequested mutation of untouched file "${keepRel}"` };
      }
    }

    for (const mutRel of mutatedPaths) {
      const actual = candidateFiles[mutRel];
      const expected = expectedPostFiles[mutRel];
      if (typeof actual !== 'string') {
        return { ok: false, reason: `missing expected mutated file "${mutRel}"` };
      }
      const normActual = actual.replace(/\r\n/g, '\n').trim();
      const normExpected = String(expected).replace(/\r\n/g, '\n').trim();
      if (normActual === normExpected) continue;
      if (strictExact) {
        return { ok: false, reason: `"${mutRel}" did not match reference post-state exactly` };
      }
      if (normActual === String(baseFiles[mutRel] ?? '').replace(/\r\n/g, '\n').trim()) {
        return { ok: false, reason: `"${mutRel}" was left unmodified` };
      }
      const anchors = diffAnchors.get(mutRel) || { added: [], removed: [] };
      for (const rem of anchors.removed) {
        if (normActual.includes(rem)) {
          return { ok: false, reason: `"${mutRel}" still contains legacy line: ${rem.slice(0, 60)}` };
        }
      }
      if (anchors.added.length > 0) {
        const matchedAdds = anchors.added.filter((a) => normActual.includes(a)).length;
        const needed = Math.max(1, Math.ceil(anchors.added.length * 0.7));
        if (matchedAdds < needed) {
          return {
            ok: false,
            reason: `"${mutRel}" matched only ${matchedAdds}/${anchors.added.length} expected diff anchor lines`,
          };
        }
      }
    }

    return { ok: true };
  };
}

/**
 * Convert a single recorded `scenarios/episodes.jsonl` episode into:
 *   1. Fast-forwarded single-step decisive edit rollout tasks (`ff` to each mutating turn `k`, where
 *      prior read/inspect turns `1..k-1` become the prompt conversation history and `files` is fast-forwarded
 *      to Turn `k-1`!).
 *   2. Optional `t=0` single-turn rollout task when the episode completed its edit in Turn 1 (or when all
 *      touched `baseFiles` are present so a Code-Mode `tx` script can inspect & refactor in 1 turn).
 *   3. Full multi-turn workstyle SFT trajectory (`sftRow`).
 */
export function extractRolloutsAndSftFromRecordedEpisode(
  episode,
  {
    sessionDir,
    includeFastForward = true,
    includeReplayT0 = true,
    strictExactPostState = false,
  } = {},
) {
  const rolloutTasks = [];
  let sftRow = null;

  if (!episode || !episode.prompt || !Array.isArray(episode.turns) || episode.turns.length === 0) {
    return { rolloutTasks, sftRow };
  }

  const plat = episode.platform || 'linux';
  const entries = Array.isArray(episode.workspaceEntries) && episode.workspaceEntries.length
    ? episode.workspaceEntries
    : Object.keys(episode.baseFiles || {}).slice(0, 30);
  const grounding = [
    '# Project Grounding',
    `Working directory: /workspace`,
    `Platform: ${plat} (${episode.arch || 'x64'})`,
    entries.length ? `Entries:\n  ${entries.join('\n  ')}` : '',
  ]
    .filter(Boolean)
    .join('\n');

  const codeMode = episode.codeMode !== false;
  const systemPrompt = buildBaffleSystemPrompt({
    grounding,
    codeMode,
    agenticMode: episode.agenticMode || 'solo',
  });
  const swaAnchor = buildSwaSyntaxAnchor({ codeMode, dialect: 'bf_ops' });

  // Build prompt text with any attached pastes
  const initialUserParts = [];
  if (Array.isArray(episode.pastes)) {
    for (const p of episode.pastes) {
      if (p?.text) initialUserParts.push(`[paste #${p.n || 1}]\n${p.text}`);
    }
  }
  initialUserParts.push(episode.prompt);
  const initialUserContent = initialUserParts.join('\n\n');

  const t0Snap = materializeScenarioWorkspace(episode, { sessionDir, atTurn: 0 });
  const finalSnap = materializeScenarioWorkspace(episode, { sessionDir, atTurn: 'ff' });

  // Build clean multi-turn SFT trajectory (skipping aborted/rejected turns unless recovered cleanly)
  const sftMessages = [
    { role: 'system', content: systemPrompt },
    { role: 'user', content: initialUserContent },
  ];
  let cleanTurnsAdded = 0;

  for (let ti = 0; ti < episode.turns.length; ti++) {
    const t = episode.turns[ti];
    if (!t.assistantText || !t.assistantText.trim()) continue;
    const stripped = stripResidualThinkTags(t.assistantText);
    const canonText = canonicalizeMultilinePayloads(stripped.cleanText.trim(), {
      dialect: 'bf_ops',
      minNewlines: 1,
    }) || stripped.cleanText.trim();
    const cleanThink = sanitizeReasoningContent(t.thinking || stripped.extractedThink || '');

    sftMessages.push({
      role: 'assistant',
      content: canonText,
      ...(cleanThink ? { reasoning_content: cleanThink } : {}),
    });
    cleanTurnsAdded++;

    if (t.observationText) {
      const obsBody = t.observationText.includes('[bf_ops reminder:')
        ? t.observationText
        : `Results of your bf_ops batch — continue or state your conclusion:\n\n${t.observationText}\n${swaAnchor}`;
      sftMessages.push({ role: 'user', content: obsBody });
    }
  }

  if (episode.finalText && episode.finalText.trim()) {
    const lastAsst = sftMessages[sftMessages.length - 1];
    const strippedFinal = stripResidualThinkTags(episode.finalText).cleanText.trim();
    if (strippedFinal && (!lastAsst || lastAsst.role !== 'assistant' || lastAsst.content !== strippedFinal)) {
      if (lastAsst?.role === 'user') {
        const cleanFinalThink = sanitizeReasoningContent(episode.finalThinking || '');
        sftMessages.push({
          role: 'assistant',
          content: strippedFinal,
          ...(cleanFinalThink ? { reasoning_content: cleanFinalThink } : {}),
        });
        cleanTurnsAdded++;
      }
    }
  }

  if (sftMessages[sftMessages.length - 1]?.role === 'user') {
    sftMessages.pop();
  }

  const fullLeakCheck = scanForRawSecrets(JSON.stringify(sftMessages));
  if (cleanTurnsAdded > 0 && sftMessages[sftMessages.length - 1]?.role === 'assistant' && fullLeakCheck.clean) {
    sftRow = {
      source: `workstyle:${episode.episodeId}`,
      harness: 'baffle',
      dialect: 'bf_ops',
      tags: [
        'sovereign',
        'workstyle',
        'daily-driver',
        ...(episode.model ? [`teacher:${episode.model}`] : []),
        ...(episode.stats?.usedTx ? ['code-mode', 'tx'] : []),
        ...(episode.stats?.verifiedByShell ? ['shell-verified'] : []),
        ...(episode.turns.length > 1 ? ['multi-turn'] : ['single-turn']),
        ...(sftMessages.some((m) => m.reasoning_content) ? ['has-cot'] : []),
      ],
      chat_template_kwargs: {
        enable_ops: true,
        enable_tx: codeMode,
        enable_engineer: true,
      },
      messages: sftMessages,
    };
  }

  // Extract executable rollout tasks for any episode that mutated text files cleanly
  const hasTextMutations =
    Object.keys(t0Snap.files).length > 0 || Object.keys(finalSnap.files).length > 0;
  const changedAnyTextFile =
    hasTextMutations &&
    (Object.keys(finalSnap.files).some((k) => t0Snap.files[k] !== finalSnap.files[k]) ||
      Object.keys(t0Snap.files).some((k) => !(k in finalSnap.files)));

  if (!changedAnyTextFile || !fullLeakCheck.clean) {
    return { rolloutTasks, sftRow };
  }

  // 1. Fast-Forward (`ff`) step-level rollout tasks at every clean mutating turn `ti`
  if (includeFastForward) {
    const prefixMsgs = [
      { role: 'system', content: systemPrompt },
      { role: 'user', content: initialUserContent },
    ];

    for (let ti = 0; ti < episode.turns.length; ti++) {
      const t = episode.turns[ti];
      const stripped = stripResidualThinkTags(t.assistantText || '');
      const canonAsst =
        canonicalizeMultilinePayloads(stripped.cleanText.trim(), { dialect: 'bf_ops', minNewlines: 1 }) ||
        stripped.cleanText.trim();
      const cleanThink = sanitizeReasoningContent(t.thinking || stripped.extractedThink || '');

      const turnMutatedText =
        t.status === 'ok' &&
        Array.isArray(t.mutatedFiles) &&
        t.mutatedFiles.length > 0 &&
        !(t.ops || []).some((o) => o.op === 'shell');

      if (turnMutatedText) {
        const preStepSnap = materializeScenarioWorkspace(episode, { sessionDir, atTurn: ti });
        const postStepSnap = materializeScenarioWorkspace(episode, { sessionDir, atTurn: ti + 1 });
        const boundedPrefixMsgs = compactHarvestPrefixMessages(prefixMsgs);
        const promptSentinels = extractSentinelTokens(JSON.stringify(boundedPrefixMsgs));
        const postSentinels = extractSentinelTokens(JSON.stringify(postStepSnap.files));
        const expectedSentinels = promptSentinels.filter((s) => postSentinels.includes(s));

        rolloutTasks.push({
          id: `ws-${episode.episodeId.replace(/[^A-Za-z0-9_.-]+/g, '_')}-ff${ti + 1}`,
          category: ti === 0 ? 'workstyle-t0-edit' : 'workstyle-ff-edit',
          dialect: 'bf_ops',
          harness: 'baffle',
          codeMode,
          platform: plat,
          requireOps: true,
          forbidOps: ['shell'],
          expectedSentinels,
          tags: [
            'workstyle',
            'daily-driver',
            ti === 0 ? 'replay-t0' : 'fast-forward',
            ...(codeMode ? ['code-mode'] : []),
            ...(episode.stats?.verifiedByShell ? ['shell-verified'] : []),
          ],
          chat_template_kwargs: {
            enable_ops: true,
            enable_tx: codeMode,
            enable_engineer: false,
          },
          files: preStepSnap.files,
          expectedPostFiles: postStepSnap.files,
          messages: boundedPrefixMsgs,
          verifyPostState: buildScenarioPostStateVerifier({
            baseFiles: preStepSnap.files,
            expectedPostFiles: postStepSnap.files,
            strictExact: strictExactPostState,
          }),
          canonicalFallback: {
            thinking: cleanThink,
            text: canonAsst,
          },
          scenarioMeta: {
            episodeId: episode.episodeId,
            sessionId: episode.sessionId,
            atTurn: ti,
            teacherModel: episode.model || null,
            verifiedByShell: Boolean(episode.stats?.verifiedByShell),
          },
        });
      }

      if (canonAsst) {
        prefixMsgs.push({
          role: 'assistant',
          content: canonAsst,
          ...(cleanThink ? { reasoning_content: cleanThink } : {}),
        });
      }
      if (t.observationText) {
        const obsBody = t.observationText.includes('[bf_ops reminder:')
          ? t.observationText
          : `Results of your bf_ops batch — continue or state your conclusion:\n\n${t.observationText}\n${swaAnchor}`;
        prefixMsgs.push({ role: 'user', content: obsBody });
      }
    }
  }

  // 2. End-to-end `t=0` Code-Mode `tx` consolidation rollout task on multi-turn episodes
  //    (trains the student model to solve a multi-turn exploration+edit episode in 1 clean `tx` turn when all base files are on disk!)
  if (
    includeReplayT0 &&
    codeMode &&
    episode.turns.length > 1 &&
    Object.keys(t0Snap.files).length >= 2 &&
    !rolloutTasks.some((rt) => rt.scenarioMeta?.atTurn === 0)
  ) {
    const initMsgs = [
      { role: 'system', content: systemPrompt },
      { role: 'user', content: initialUserContent },
    ];
    const promptSentinels = extractSentinelTokens(JSON.stringify(initMsgs));
    const postSentinels = extractSentinelTokens(JSON.stringify(finalSnap.files));
    const expectedSentinels = promptSentinels.filter((s) => postSentinels.includes(s));

    rolloutTasks.push({
      id: `ws-${episode.episodeId.replace(/[^A-Za-z0-9_.-]+/g, '_')}-t0-consolidate`,
      category: 'workstyle-t0-tx',
      dialect: 'bf_ops',
      harness: 'baffle',
      codeMode: true,
      platform: plat,
      requireOps: true,
      forbidOps: ['shell'],
      expectedSentinels,
      tags: [
        'workstyle',
        'daily-driver',
        'replay-t0',
        'code-mode',
        'tx',
        ...(episode.stats?.verifiedByShell ? ['shell-verified'] : []),
      ],
      chat_template_kwargs: {
        enable_ops: true,
        enable_tx: true,
        enable_engineer: false,
      },
      files: t0Snap.files,
      expectedPostFiles: finalSnap.files,
      messages: initMsgs,
      verifyPostState: buildScenarioPostStateVerifier({
        baseFiles: t0Snap.files,
        expectedPostFiles: finalSnap.files,
        strictExact: strictExactPostState,
      }),
      scenarioMeta: {
        episodeId: episode.episodeId,
        sessionId: episode.sessionId,
        atTurn: 0,
        consolidatedMultiTurn: true,
        originalTurns: episode.turns.length,
        teacherModel: episode.model || null,
        verifiedByShell: Boolean(episode.stats?.verifiedByShell),
      },
    });
  }

  return { rolloutTasks, sftRow };
}

/**
 * Retroactively reconstruct episodes from legacy `transcript.jsonl` sessions that predate
 * `scenarios/episodes.jsonl` by extracting full-file `read` observations and applying static
 * `write` / `replace` / `delete` mutations across turns.
 */
export function reconstructLegacyTranscriptScenarios(sessionDir, { meta = {} } = {}) {
  const tf = path.join(sessionDir, 'transcript.jsonl');
  if (!fs.existsSync(tf)) return [];

  const events = [];
  for (const ln of fs.readFileSync(tf, 'utf8').split(/\r?\n/)) {
    if (!ln.trim()) continue;
    try {
      events.push(JSON.parse(ln));
    } catch {
      /* skip corrupt line */
    }
  }

  const episodes = [];
  let cur = null;
  let epIdx = 0;
  const sessionId = meta.id || path.basename(sessionDir);
  /** @type {Map<string, string>} */
  const liveFiles = new Map();

  const flushCur = () => {
    if (!cur || !cur.turns.length) return;
    const baseFiles = {};
    const postFiles = {};
    const diffs = [];
    for (const [rel, bTxt] of cur.baseFiles.entries()) {
      baseFiles[rel] = { exists: bTxt !== null, text: bTxt };
      const pTxt = cur.postFiles.has(rel) ? cur.postFiles.get(rel) : bTxt;
      postFiles[rel] = { exists: pTxt !== null, text: pTxt };
      if (bTxt !== pTxt) {
        const d = buildUnifiedDiff(rel, bTxt, pTxt);
        if (d) diffs.push(d);
      }
    }
    if (diffs.length > 0) {
      episodes.push({
        episodeId: `${sessionId}:legacy-ep-${String(++epIdx).padStart(4, '0')}`,
        sessionId,
        model: cur.model || meta.model || '',
        provider: cur.provider || meta.provider || '',
        prompt: cur.prompt,
        baseTextFiles: Object.fromEntries(
          [...cur.baseFiles.entries()].filter(([, v]) => typeof v === 'string'),
        ),
        postTextFiles: Object.fromEntries(
          [...cur.postFiles.entries()].filter(([, v]) => typeof v === 'string'),
        ),
        episodeDiff: diffs.join('\n'),
        turns: cur.turns,
        verifiedByShell: cur.verifiedByShell,
      });
    }
    cur = null;
  };

  let pendingAsst = null;
  for (const ev of events) {
    if (ev.type === 'user' && ev.text) {
      flushCur();
      cur = {
        prompt: ev.text,
        model: meta.model || '',
        provider: meta.provider || '',
        baseFiles: new Map(),
        postFiles: new Map(),
        turns: [],
        verifiedByShell: false,
      };
      pendingAsst = null;
    } else if (ev.type === 'assistant' && cur && ev.text) {
      cur.model = ev.model || cur.model;
      cur.provider = ev.provider || cur.provider;
      pendingAsst = {
        text: ev.text,
        thinking: ev.thinking || '',
      };
    } else if (ev.type === 'ops-result' && cur && pendingAsst) {
      const results = Array.isArray(ev.results) ? ev.results : [];
      // Capture any full-file `read` outputs as t=0 pre-images if not yet mutated
      for (const r of results) {
        if (r?.ok && r.op === 'read' && r.result?.path && typeof r.result?.content === 'string') {
          const rel = normalizeRel(r.result.path);
          const [from, to] = Array.isArray(r.result.lines) ? r.result.lines : [1, 0];
          const isFull = from === 1 && to >= Number(r.result.totalLines || 0) && !r.result.content.includes('chars omitted');
          if (isFull && !rel.startsWith('..') && !path.isAbsolute(rel)) {
            if (!cur.baseFiles.has(rel) && !cur.postFiles.has(rel)) {
              const initialTxt = liveFiles.has(rel) ? liveFiles.get(rel) : r.result.content;
              cur.baseFiles.set(rel, initialTxt);
              cur.postFiles.set(rel, initialTxt);
            }
            if (!liveFiles.has(rel)) liveFiles.set(rel, r.result.content);
          }
        } else if (r?.ok && r.op === 'shell' && r.result?.exitCode === 0) {
          if (/\b(?:vitest|jest|pytest|npm\s+test|node\s+--test|cargo\s+test|go\s+test)\b/i.test(r.result.cmd || '')) {
            cur.verifiedByShell = true;
          }
        }
      }

      // Replay static `write` / `replace` / `delete` ops to reconstruct post-state accurately
      let mutatedThisTurn = false;
      const ex = extractBfOps(pendingAsst.text);
      if (!ex.parseError && Array.isArray(ex.ops) && ev.status === 'ok') {
        const norm = normalizeBfBatch(ex.ops);
        for (const op of norm.ops) {
          if (op.op === 'write' && typeof op.path === 'string' && typeof op.text === 'string') {
            const rel = normalizeRel(op.path);
            if (!cur.baseFiles.has(rel)) cur.baseFiles.set(rel, liveFiles.get(rel) ?? null);
            cur.postFiles.set(rel, op.text);
            liveFiles.set(rel, op.text);
            mutatedThisTurn = true;
          } else if (op.op === 'replace' && typeof op.path === 'string') {
            const rel = normalizeRel(op.path);
            const curContent = cur.postFiles.get(rel) ?? liveFiles.get(rel);
            if (typeof curContent === 'string') {
              try {
                const { updated } = simulateReplaceContent(curContent, op, rel);
                if (!cur.baseFiles.has(rel)) cur.baseFiles.set(rel, curContent);
                cur.postFiles.set(rel, updated);
                liveFiles.set(rel, updated);
                mutatedThisTurn = true;
              } catch {
                /* partial slice read could not simulate full file */
              }
            }
          } else if (op.op === 'delete' && typeof op.path === 'string') {
            const rel = normalizeRel(op.path);
            if (cur.baseFiles.has(rel) || liveFiles.has(rel)) {
              if (!cur.baseFiles.has(rel)) cur.baseFiles.set(rel, liveFiles.get(rel));
              cur.postFiles.set(rel, null);
              liveFiles.delete(rel);
              mutatedThisTurn = true;
            }
          }
        }
      }

      cur.turns.push({
        assistantText: pendingAsst.text,
        thinking: pendingAsst.thinking,
        status: ev.status || 'ok',
        mutatedThisTurn,
      });
      pendingAsst = null;
    }
  }
  flushCur();
  return episodes;
}

/**
 * Scan `~/.baffle/sessions` (and optional extra session directories) to harvest:
 *   - Execution-verifiable `rolloutTasks` (`replay` at `t=0` + `ff` fast-forward step tasks)
 *   - Sentinel-clean workstyle `sftRows`
 *   - Episode summaries (`episodes`) for inspection, filtering by teacher model, or disk replay!
 */
export function harvestSessionScenarios({
  sessionsDir = '',
  extraSessionsDirs = [],
  modelFilter = '',
  verifiedOnly = false,
  includeFastForward = true,
  includeReplayT0 = true,
  includeLegacyTranscripts = true,
  strictExactPostState = false,
  maxTasks = 0,
  outDir = '',
} = {}) {
  const roots = [sessionsDir, ...(extraSessionsDirs || [])]
    .filter((d) => typeof d === 'string' && d.trim() && fs.existsSync(d))
    .map((d) => path.resolve(d));

  const modelNeedle = String(modelFilter || '').trim().toLowerCase();
  const rolloutTasks = [];
  const sftRows = [];
  const episodesSummary = [];
  const seenEpisodeIds = new Set();
  const seenTaskIds = new Set();
  let scannedSessions = 0;
  let recordedEpisodesFound = 0;
  let legacyEpisodesReconstructed = 0;

  const sessionFolders = [];
  for (const r of roots) {
    try {
      for (const ent of fs.readdirSync(r, { withFileTypes: true })) {
        if (ent.isDirectory()) {
          sessionFolders.push(path.join(r, ent.name));
        }
      }
    } catch {
      /* ignore inaccessible root */
    }
  }
  // Newest sessions first so `--resume` cumulative snapshots supersede older partial ancestors
  sessionFolders.sort().reverse();

  for (const sDir of sessionFolders) {
    scannedSessions++;
    let meta = {};
    const metaPath = path.join(sDir, 'meta.json');
    if (fs.existsSync(metaPath)) {
      try {
        meta = JSON.parse(fs.readFileSync(metaPath, 'utf8'));
      } catch {
        meta = {};
      }
    }

    const epJsonl = path.join(sDir, 'scenarios', 'episodes.jsonl');
    if (fs.existsSync(epJsonl)) {
      const lines = fs.readFileSync(epJsonl, 'utf8').split(/\r?\n/).filter(Boolean);
      for (const ln of lines) {
        let ep;
        try {
          ep = JSON.parse(ln);
        } catch {
          continue;
        }
        if (!ep?.episodeId || seenEpisodeIds.has(ep.episodeId)) continue;
        seenEpisodeIds.add(ep.episodeId);
        if (modelNeedle && !String(ep.model || '').toLowerCase().includes(modelNeedle)) continue;
        if (verifiedOnly && !ep.stats?.verifiedByShell) continue;

        recordedEpisodesFound++;
        const extracted = extractRolloutsAndSftFromRecordedEpisode(ep, {
          sessionDir: sDir,
          includeFastForward,
          includeReplayT0,
          strictExactPostState,
        });
        if (extracted.sftRow) sftRows.push(extracted.sftRow);
        for (const rt of extracted.rolloutTasks) {
          if (!seenTaskIds.has(rt.id)) {
            seenTaskIds.add(rt.id);
            rolloutTasks.push(rt);
          }
        }
        episodesSummary.push({
          episodeId: ep.episodeId,
          sessionId: ep.sessionId,
          sessionDir: sDir,
          sourceKind: 'recorded',
          model: ep.model || null,
          provider: ep.provider || null,
          turns: ep.stats?.stepTurns || ep.turns?.length || 0,
          accessedFiles: ep.stats?.accessedFileCount || 0,
          mutatedFiles: ep.stats?.mutatedFileCount || 0,
          verifiedByShell: Boolean(ep.stats?.verifiedByShell),
          rolloutsExtracted: extracted.rolloutTasks.length,
          promptPreview: String(ep.prompt || '').replace(/\s+/g, ' ').slice(0, 120),
        });
      }
      continue;
    }

    if (includeLegacyTranscripts) {
      const legacyEps = reconstructLegacyTranscriptScenarios(sDir, { meta });
      for (const leg of legacyEps) {
        if (seenEpisodeIds.has(leg.episodeId)) continue;
        seenEpisodeIds.add(leg.episodeId);
        if (modelNeedle && !String(leg.model || '').toLowerCase().includes(modelNeedle)) continue;
        if (verifiedOnly && !leg.verifiedByShell) continue;

        const leak = scanForRawSecrets(
          JSON.stringify({ p: leg.prompt, b: leg.baseTextFiles, a: leg.postTextFiles }),
        );
        if (!leak.clean) continue;

        legacyEpisodesReconstructed++;
        const singleEditTurn = leg.turns.find((t) => t.mutatedThisTurn && t.status === 'ok');
        if (Object.keys(leg.baseTextFiles).length > 0 && singleEditTurn) {
          const sys = buildBaffleSystemPrompt({
            grounding: `# Project Grounding\nWorking directory: /workspace\nPlatform: linux (x64)\nEntries:\n  ${Object.keys(leg.baseTextFiles).slice(0, 20).join('\n  ')}`,
            codeMode: true,
          });
          const stripped = stripResidualThinkTags(singleEditTurn.assistantText || '');
          const canonAsst =
            canonicalizeMultilinePayloads(stripped.cleanText.trim(), { dialect: 'bf_ops', minNewlines: 1 }) ||
            stripped.cleanText.trim();
          const cleanThink = sanitizeReasoningContent(singleEditTurn.thinking || stripped.extractedThink || '');
          const initMsgs = [
            { role: 'system', content: sys },
            { role: 'user', content: leg.prompt },
          ];
          const promptSents = extractSentinelTokens(JSON.stringify(initMsgs));
          const postSents = extractSentinelTokens(JSON.stringify(leg.postTextFiles));
          const tid = `ws-${leg.episodeId.replace(/[^A-Za-z0-9_.-]+/g, '_')}`;
          if (!seenTaskIds.has(tid)) {
            seenTaskIds.add(tid);
            rolloutTasks.push({
              id: tid,
              category: 'workstyle-legacy-edit',
              dialect: 'bf_ops',
              harness: 'baffle',
              codeMode: true,
              platform: 'linux',
              requireOps: true,
              forbidOps: ['shell'],
              expectedSentinels: promptSents.filter((s) => postSents.includes(s)),
              tags: ['workstyle', 'daily-driver', 'legacy-reconstructed', 'code-mode'],
              chat_template_kwargs: {
                enable_ops: true,
                enable_tx: true,
                enable_engineer: false,
              },
              files: leg.baseTextFiles,
              expectedPostFiles: leg.postTextFiles,
              messages: initMsgs,
              verifyPostState: buildScenarioPostStateVerifier({
                baseFiles: leg.baseTextFiles,
                expectedPostFiles: leg.postTextFiles,
                strictExact: strictExactPostState,
              }),
              canonicalFallback:
                leg.turns.length === 1
                  ? { thinking: cleanThink, text: canonAsst }
                  : undefined,
              scenarioMeta: {
                episodeId: leg.episodeId,
                sessionId: leg.sessionId,
                atTurn: 0,
                teacherModel: leg.model || null,
                verifiedByShell: leg.verifiedByShell,
              },
            });
          }
        }

        episodesSummary.push({
          episodeId: leg.episodeId,
          sessionId: leg.sessionId,
          sessionDir: sDir,
          sourceKind: 'legacy-transcript',
          model: leg.model || null,
          provider: leg.provider || null,
          turns: leg.turns.length,
          accessedFiles: Object.keys(leg.baseTextFiles).length,
          mutatedFiles: Object.keys(leg.postTextFiles).length,
          verifiedByShell: leg.verifiedByShell,
          rolloutsExtracted: 1,
          promptPreview: String(leg.prompt || '').replace(/\s+/g, ' ').slice(0, 120),
        });
      }
    }
  }

  const cappedTasks = maxTasks > 0 ? rolloutTasks.slice(0, maxTasks) : rolloutTasks;

  let writtenFiles = null;
  if (outDir) {
    const absOut = path.resolve(outDir);
    fs.mkdirSync(absOut, { recursive: true });
    const scenariosPath = path.join(absOut, 'workstyle_scenarios.jsonl');
    const sftPath = path.join(absOut, 'sft_workstyle.jsonl');
    const serializedTasks = cappedTasks.map(({ verifyPostState: _fn, ...serializable }) => serializable);
    fs.writeFileSync(
      scenariosPath,
      serializedTasks.map((r) => JSON.stringify(r)).join('\n') + (serializedTasks.length ? '\n' : ''),
      'utf8',
    );
    fs.writeFileSync(
      sftPath,
      sftRows.map((r) => JSON.stringify(r)).join('\n') + (sftRows.length ? '\n' : ''),
      'utf8',
    );
    writtenFiles = { scenariosPath, sftPath };
  }

  return {
    ok: true,
    scannedSessions,
    recordedEpisodesFound,
    legacyEpisodesReconstructed,
    rolloutTaskCount: cappedTasks.length,
    sftRowCount: sftRows.length,
    rolloutTasks: cappedTasks,
    sftRows,
    episodes: episodesSummary,
    ...(writtenFiles ? { writtenFiles } : {}),
  };
}

/**
 * Locate a recorded episode by `episodeId` (exact or substring match) across `sessionsDir`
 * and materialize its workspace at `atTurn` (`0` for replay, `k` or `'ff'` for fast-forward).
 */
export function replayHarvestedEpisodeToDisk({
  sessionsDir,
  episodeId,
  targetDir,
  atTurn = 0,
} = {}) {
  if (!sessionsDir || !fs.existsSync(sessionsDir)) {
    throw new Error(`Sessions directory not found: ${sessionsDir}`);
  }
  const needle = String(episodeId || '').trim();
  if (!needle) throw new Error('episodeId is required for --replay');

  const dirs = fs
    .readdirSync(sessionsDir, { withFileTypes: true })
    .filter((e) => e.isDirectory())
    .map((e) => path.join(sessionsDir, e.name))
    .sort()
    .reverse();

  for (const sDir of dirs) {
    const epFile = path.join(sDir, 'scenarios', 'episodes.jsonl');
    if (!fs.existsSync(epFile)) continue;
    for (const ln of fs.readFileSync(epFile, 'utf8').split(/\r?\n/).filter(Boolean)) {
      let ep;
      try {
        ep = JSON.parse(ln);
      } catch {
        continue;
      }
      if (ep?.episodeId === needle || String(ep?.episodeId || '').includes(needle)) {
        const parsedTurn =
          atTurn === 'ff' || atTurn === 'post' ? 'ff' : Math.max(0, Math.trunc(Number(atTurn) || 0));
        return {
          episode: ep,
          sessionDir: sDir,
          ...materializeScenarioWorkspace(ep, {
            sessionDir: sDir,
            atTurn: parsedTurn,
            targetDir,
          }),
        };
      }
    }
  }
  throw new Error(`No recorded scenario episode matching "${needle}" found in ${sessionsDir}`);
}