/**
 * Isomorphic Walking Journal, `:overwhelm` Condenser, Top-3 Gated Checklist & Print Sheet Engine
 * (`src/baffle/walking_journal.js`).
 *
 * Pure-JS zero-Node-dependency module shared between:
 *   1. `baffle` Desktop / Pi / Modal harness (`src/channels/journal/printer.js`, `/journal`, `journal.*` ops)
 *   2. iPhone `Baffle Pocket` PWA & native `BafflePocketApp.swift` (`PocketBundle/shared/walking_journal.js`)
 *   3. `baffle forge` SFT + contrastive cDPO post-training flows (`src/forge/flows.js`)
 *
 * Implements Dr. J's 2027 Walking Journal + `:overwhelm` workflow:
 *   - `:overwhelm` mode: shrinks sprawling transcripts or LLM walls of text down to 1-2 crisp sentences.
 *   - Top-3 Table-Stakes Extraction: isolates the 3 highest-priority "keep the roof over our heads /
 *     don't get fired / overdue bill or medical test" tasks with big checkboxes (`0/3 -> 3/3`), gating
 *     all secondary backlog items until `3/3` table-stakes tasks are checked off ("or else the day didn't day").
 *   - Unblocking Notes: captures personnel/architecture realizations surfaced while walking in motion.
 *   - Printable Physical Sheet + CP437/TUI ANSI card + `today.md` Markdown serialization.
 */

export const WALKING_JOURNAL_SYSTEM_PROMPT = [
  'You are the Baffle Walking Journal & `:overwhelm` distiller.',
  'Given a raw morning-walk voice transcript (or rambling notes), extract a focused daily plan as strict JSON (no markdown fences around the JSON, no preamble):',
  '{',
  '  "overwhelm": "1 to 2 crisp, zero-fluff sentences summarizing the core intent of the walk (max 2 sentences).",',
  '  "topThree": ["Task 1", "Task 2", "Task 3"],',
  '  "secondary": ["Later item 1", "Later item 2"],',
  '  "unblocks": ["Key realization or personnel/design unblock surfaced while moving"]',
  '}',
  'Rules:',
  '1. `overwhelm` MUST be at most 2 concise sentences (`<= 240` chars).',
  '2. `topThree` MUST contain 1 to 3 concrete, imperative table-stakes actions (roof/job/bills/health/shipping) that must finish BEFORE anything else today.',
  '3. `secondary` holds lower-priority ideas mentioned on the walk (gated behind Top 3 completion).',
  '4. Preserve any `@sym:*` or `@vault:*` security sentinels verbatim.',
].join('\n');

export const OVERWHELM_SYSTEM_PROMPT = [
  'You are operating in `:overwhelm` mode.',
  'Shrink the input or answer down to AT MOST 2 short, concrete sentences. Skip all preamble, bullet walls, and hedging. Preserve any `@sym:*` or `@vault:*` sentinels verbatim.',
].join('\n');

const FILLER_PREFIX_RE =
  /^(?:so|um+|uh+|like|you know|i mean|honestly|basically|anyway|alright|okay|ok|well|and then|also)[,\s]+/i;

const URGENCY_RULES = [
  { re: /\b(fire[d]?|roof|rent|mortgage|payroll|deadline|production|outage|tax|irs|court|statutory)\b/i, w: 45 },
  { re: /\b(bill|pay|invoice|overdue|bank|renew|cancel|insurance|claim)\b/i, w: 36 },
  { re: /\b(blood\s*test|doctor|lab|medical|dentist|appointment|schedule|book|prescription|health)\b/i, w: 34 },
  { re: /\b(need\s+to|got\s+to|gotta|have\s+to|must|critical|important|table\s+stakes|first\s+thing|top\s+three)\b/i, w: 28 },
  { re: /\b(ship|finish|fix|merge|deploy|publish|record|grow|send|call|email|unblock|review)\b/i, w: 20 },
  { re: /\b(dragging\s+my\s+heels|putting\s+off|procrastinat|overdue|waiting\s+on)\b/i, w: 22 },
];

const UNBLOCK_RE =
  /\b(unblock(?:ed|ing)?|realiz(?:ed|ation)|revelation|figured\s+out|personnel|talk(?:ing)?\s+to|approach|instead\s+of|what\s+clicked)\b/i;

const ACTION_EXTRACTOR_RES = [
  /\b(?:i\s+)?(?:really\s+)?(?:need\s+to|got\s+to|gotta|have\s+to|must|should|want\s+to|going\s+to|gonna)\s+([^.!?;,\n]{4,95})/i,
  /\b(?:is\s+there\s+a|got\s+a|have\s+a)\s+([^.!?;,\n]{3,65}?)\s+(?:i\s+(?:got\s+to|gotta|have\s+to|need\s+to)\s+[a-z]+(?:\s+[a-z]+)?)/i,
  /^(?:pay|book|schedule|call|ship|finish|fix|write|record|review|send|cancel|deploy|build|grow|clean|check|follow\s+up)\b[^.!?;,\n]{2,90}/i,
];

/**
 * Split prose into clean sentences without breaking `@sym:PERSON_01`, decimals (`20.42`), or `Dr. J`.
 *
 * @param {string} text
 * @returns {string[]}
 */
export function splitSentences(text) {
  const raw = String(text || '')
    .replace(/\r\n/g, '\n')
    .replace(/\b(Dr|Mr|Mrs|Ms|St|vs|etc)\.\s+/gi, '$1\u0000 ')
    .trim();
  if (!raw) return [];
  const parts = raw
    .split(/(?<=[.!?])\s+|\n+/)
    .map((s) => s.replace(/\u0000/g, '.').replace(/^[\s\-*•\d.)]+/, '').trim())
    .filter(Boolean);
  return parts;
}

/**
 * Deterministic `:overwhelm` condenser fallback (and post-validator for LLM `:overwhelm` replies):
 * enforces at most `maxSentences` (default `2`) crisp sentences (`<= maxChars`).
 *
 * @param {string} text
 * @param {{ maxSentences?: number, maxChars?: number }} [opts]
 * @returns {string}
 */
export function condenseOverwhelm(text, opts = {}) {
  const maxSentences = Math.max(1, Math.min(3, Number(opts.maxSentences) || 2));
  const maxChars = Math.max(60, Number(opts.maxChars) || 260);
  const sentences = splitSentences(text);
  if (sentences.length === 0) return '';

  const scored = sentences.map((s, idx) => {
    const clean = s.replace(FILLER_PREFIX_RE, '').trim();
    let score = idx === 0 ? 12 : 0;
    for (const r of URGENCY_RULES) {
      if (r.re.test(clean)) score += r.w;
    }
    if (UNBLOCK_RE.test(clean)) score += 15;
    if (clean.length >= 18 && clean.length <= 150) score += 10;
    if (clean.length > 200) score -= 12;
    return { idx, clean, score };
  });

  const picked = [...scored]
    .sort((a, b) => b.score - a.score || a.idx - b.idx)
    .slice(0, maxSentences)
    .sort((a, b) => a.idx - b.idx)
    .map((x) => {
      const c = x.clean.charAt(0).toUpperCase() + x.clean.slice(1);
      return /[.!?]$/.test(c) ? c : `${c}.`;
    });

  let joined = picked.join(' ');
  if (joined.length > maxChars) {
    joined = `${joined.slice(0, maxChars - 1).replace(/\s+\S*$/, '')}…`;
  }
  return joined;
}

function normalizeActionPhrase(raw) {
  let s = String(raw || '')
    .replace(FILLER_PREFIX_RE, '')
    .replace(/^(?:to\s+|that\s+|and\s+)/i, '')
    .replace(/\s+/g, ' ')
    .replace(/[.!?,;:]+$/, '')
    .trim();
  if (!s) return '';

  // Turn "a bill I gotta pay" -> "Pay the bill", "a blood test I have to go and have done" -> "Schedule blood test"
  const billMatch = /\bbill\b.*\bpay\b/i.exec(s);
  if (billMatch && !/^pay\b/i.test(s)) s = 'Pay the bill';
  const bloodMatch = /\bblood\s*test\b/i.exec(s);
  if (bloodMatch && !/^(?:book|schedule|get|complete)\b/i.test(s)) s = 'Book blood test';

  // Trim trailing conversational clauses ("you know", "because...", "and I'm just dragging my heels...")
  s = s
    .replace(/\s+(?:you\s+know|right\s+now|or\s+whatever|and\s+i(?:'m|\s+am)\s+just\b[\s\S]*)$/i, '')
    .trim();

  if (s.length > 78) {
    s = `${s.slice(0, 75).replace(/\s+\S*$/, '')}…`;
  }
  return s ? s.charAt(0).toUpperCase() + s.slice(1) : '';
}

/**
 * Deterministic offline extractor when no LLM / Modal / local Ollama endpoint is reachable
 * (e.g., iPhone in Airplane Mode mid-walk!).
 *
 * @param {string} transcript
 * @param {{ date?: string, title?: string }} [opts]
 */
export function extractWalkingJournalOffline(transcript, opts = {}) {
  const cleanTranscript = String(transcript || '').trim();
  const date = opts.date || new Date().toISOString().slice(0, 10);
  const sentences = splitSentences(cleanTranscript);

  const candidates = [];
  const unblocks = [];
  const seenKeys = new Set();

  for (let i = 0; i < sentences.length; i++) {
    const sent = sentences[i];
    if (UNBLOCK_RE.test(sent)) {
      const cleanUnblock = sent.replace(FILLER_PREFIX_RE, '').trim();
      if (cleanUnblock && unblocks.length < 4) {
        unblocks.push(cleanUnblock);
      }
    }

    // Split compound clauses ("pay the electric bill, book my blood test, and finish the video")
    const clauses = sent.split(/\s*(?:,\s+(?:and\s+)?|\band\s+(?=(?:i\s+)?(?:need|got|gotta|have|must|pay|book|schedule|ship|finish|fix|call|grow)\b)|;)\s*/i);
    for (const clause of clauses) {
      let extracted = '';
      for (const rx of ACTION_EXTRACTOR_RES) {
        const m = rx.exec(clause);
        if (m) {
          extracted = normalizeActionPhrase(m[1] || m[0]);
          break;
        }
      }
      if (!extracted) {
        for (const r of URGENCY_RULES.slice(0, 3)) {
          if (r.re.test(clause) && clause.length <= 95) {
            extracted = normalizeActionPhrase(clause);
            break;
          }
        }
      }
      if (!extracted || extracted.length < 4) continue;
      const dedupeKey = extracted.toLowerCase().replace(/[^a-z0-9@:_-]+/g, ' ').trim();
      if (seenKeys.has(dedupeKey)) continue;
      seenKeys.add(dedupeKey);

      let score = Math.max(0, 12 - i);
      for (const r of URGENCY_RULES) {
        if (r.re.test(clause) || r.re.test(extracted)) score += r.w;
      }
      candidates.push({ text: extracted, score, idx: i });
    }
  }

  // Fallback if transcript had pure thoughts without modal verbs
  if (candidates.length === 0 && sentences.length > 0) {
    for (let i = 0; i < Math.min(5, sentences.length); i++) {
      const norm = normalizeActionPhrase(sentences[i]);
      if (norm) candidates.push({ text: norm, score: 10 - i, idx: i });
    }
  }

  candidates.sort((a, b) => b.score - a.score || a.idx - b.idx);
  const topThree = candidates.slice(0, 3).map((c, i) => ({
    id: `top-${i + 1}`,
    text: c.text,
    done: false,
  }));
  const secondary = candidates.slice(3, 10).map((c, i) => ({
    id: `sec-${i + 1}`,
    text: c.text,
    done: false,
  }));

  return normalizeJournalPlan(
    {
      date,
      title: opts.title || 'Walking Journal',
      overwhelm: condenseOverwhelm(cleanTranscript, { maxSentences: 2 }),
      topThree,
      secondary,
      unblocks,
      transcript: cleanTranscript,
      source: 'offline-deterministic',
    },
    opts,
  );
}

/**
 * Parse an LLM JSON response (tolerating fenced ```json wrappers or leading `<think>` blocks)
 * into a validated, normalized Walking Journal plan object.
 *
 * @param {string|object} raw
 * @param {{ transcript?: string, date?: string, title?: string, source?: string }} [opts]
 */
export function parseJournalPlanFromLlm(raw, opts = {}) {
  if (raw && typeof raw === 'object' && !Array.isArray(raw)) {
    return normalizeJournalPlan({ ...raw, transcript: opts.transcript ?? raw.transcript }, opts);
  }
  let txt = String(raw || '').trim();
  txt = txt.replace(/<think>[\s\S]*?<\/think>\s*/gi, '').trim();
  const fenceMatch = /```(?:json)?\s*([\s\S]*?)```/i.exec(txt);
  if (fenceMatch) txt = fenceMatch[1].trim();
  const firstBrace = txt.indexOf('{');
  const lastBrace = txt.lastIndexOf('}');
  if (firstBrace !== -1 && lastBrace > firstBrace) {
    txt = txt.slice(firstBrace, lastBrace + 1);
  }
  const parsed = JSON.parse(txt);
  return normalizeJournalPlan(
    {
      ...parsed,
      transcript: opts.transcript ?? parsed.transcript ?? '',
      source: opts.source || 'llm',
    },
    opts,
  );
}

/**
 * Normalize and enforce the Top-3 table-stakes gating invariant:
 * secondary items CANNOT be marked `done: true` while any `topThree` item remains unchecked!
 */
export function normalizeJournalPlan(plan = {}, opts = {}) {
  const date = String(plan.date || opts.date || new Date().toISOString().slice(0, 10)).slice(0, 10);
  const title = String(plan.title || opts.title || 'Walking Journal').trim() || 'Walking Journal';
  const rawOverwhelm = String(plan.overwhelm || '').trim();
  const overwhelm = rawOverwhelm
    ? condenseOverwhelm(rawOverwhelm, { maxSentences: 2, maxChars: 280 })
    : condenseOverwhelm(plan.transcript || '', { maxSentences: 2, maxChars: 280 });

  const toItems = (arr, prefix, cap) =>
    (Array.isArray(arr) ? arr : [])
      .map((item, idx) => {
        if (typeof item === 'string') {
          const t = item.trim();
          return t ? { id: `${prefix}-${idx + 1}`, text: t, done: false } : null;
        }
        if (item && typeof item === 'object' && typeof item.text === 'string' && item.text.trim()) {
          return {
            id: String(item.id || `${prefix}-${idx + 1}`),
            text: item.text.trim(),
            done: Boolean(item.done),
          };
        }
        return null;
      })
      .filter(Boolean)
      .slice(0, cap);

  const topThree = toItems(plan.topThree, 'top', 3);
  const topDoneCount = topThree.filter((t) => t.done).length;
  const topComplete = topThree.length > 0 && topDoneCount === topThree.length;

  // Enforce Dr. J's table-stakes rule: secondary items stay gated until Top 3 are 100% done!
  const secondary = toItems(plan.secondary, 'sec', 12).map((item) => ({
    ...item,
    done: topComplete ? item.done : false,
  }));

  const unblocks = (Array.isArray(plan.unblocks) ? plan.unblocks : [])
    .map((u) => String(u || '').trim())
    .filter(Boolean)
    .slice(0, 6);

  return {
    id: String(plan.id || `wj-${date}-${Math.random().toString(36).slice(2, 7)}`),
    date,
    title,
    overwhelm,
    topThree,
    topDoneCount,
    topTotal: topThree.length,
    topComplete,
    secondaryUnlocked: topComplete,
    secondary,
    unblocks,
    transcript: String(plan.transcript ?? ''),
    source: String(plan.source || opts.source || 'offline-deterministic'),
    createdAt: plan.createdAt || new Date().toISOString(),
  };
}

/**
 * Toggle a task checkbox on a normalized plan while enforcing the Top-3 table-stakes lock.
 *
 * @param {object} plan
 * @param {string} itemId
 * @returns {{ ok: boolean, plan: object, gated?: boolean, reason?: string }}
 */
export function toggleJournalTask(plan, itemId) {
  const norm = normalizeJournalPlan(plan);
  const topIdx = norm.topThree.findIndex((t) => t.id === itemId);
  if (topIdx !== -1) {
    const nextTop = norm.topThree.map((t, idx) => (idx === topIdx ? { ...t, done: !t.done } : t));
    return { ok: true, plan: normalizeJournalPlan({ ...norm, topThree: nextTop }) };
  }

  const secIdx = norm.secondary.findIndex((s) => s.id === itemId);
  if (secIdx !== -1) {
    if (!norm.topComplete) {
      return {
        ok: false,
        gated: true,
        reason: `Finish all Top ${norm.topTotal} table-stakes tasks first (${norm.topDoneCount}/${norm.topTotal} done) — or else the day didn't day!`,
        plan: norm,
      };
    }
    const nextSec = norm.secondary.map((s, idx) => (idx === secIdx ? { ...s, done: !s.done } : s));
    return { ok: true, plan: normalizeJournalPlan({ ...norm, secondary: nextSec }) };
  }

  return { ok: false, reason: `Task "${itemId}" not found`, plan: norm };
}

/**
 * Render `today.md` Markdown representation of the Walking Journal.
 */
export function formatJournalMarkdown(plan) {
  const p = normalizeJournalPlan(plan);
  const lines = [
    `# ${p.title} — ${p.date}`,
    '',
    `> **\`:overwhelm\`** · ${p.overwhelm || 'Move first, talk it out, finish the Top 3.'}`,
    '',
    `## Top Three (${p.topDoneCount}/${p.topTotal})${p.topComplete ? ' — DANG, DUDE. ALL DONE.' : ' — Table Stakes (finish before anything else)'}`,
    '',
  ];
  if (p.topThree.length === 0) {
    lines.push('- [ ] *(No Top-3 tasks extracted yet)*');
  } else {
    for (const item of p.topThree) {
      lines.push(`- [${item.done ? 'x' : ' '}] **${item.text}**`);
    }
  }

  if (p.secondary.length > 0) {
    lines.push(
      '',
      `## Secondary Backlog ${p.secondaryUnlocked ? '(Unlocked)' : '(🔒 Gated until Top 3 are 3/3)'}`,
      '',
    );
    for (const item of p.secondary) {
      lines.push(`- [${item.done ? 'x' : ' '}] ${item.text}`);
    }
  }

  if (p.unblocks.length > 0) {
    lines.push('', '## Motion Unblocks & Realizations', '');
    for (const u of p.unblocks) {
      lines.push(`- ${u}`);
    }
  }

  return lines.join('\n') + '\n';
}

/**
 * Render Dr. J `jvim` / `bbt437` TUI box card for terminal display (`/journal` & `journal.plan`).
 */
export function formatJournalAnsiCard(plan, { width = 62 } = {}) {
  const p = normalizeJournalPlan(plan);
  const inner = Math.max(44, width - 4);
  const pad = (s) => {
    const str = String(s || '');
    return str.length > inner ? `${str.slice(0, inner - 1)}…` : str.padEnd(inner, ' ');
  };
  const bar = '═'.repeat(inner + 2);
  const thin = '─'.repeat(inner + 2);
  const statusBanner = p.topComplete
    ? 'DANG, DUDE. I DID ALL THAT.'
    : `Top three${' '.repeat(Math.max(1, inner - 13))}${p.topDoneCount}/${p.topTotal}`;

  const rows = [
    `╔${bar}╗`,
    `║ ${pad(`1:overwhelm  2:walk.wav  3:today.md  [${p.date}]`)} ║`,
    `╠${bar}╣`,
    `║ ${pad(statusBanner)} ║`,
    `╟${thin}╢`,
  ];

  for (const t of p.topThree) {
    const box = t.done ? '[✓]' : '[ ]';
    rows.push(`║ ${pad(`${box} ${t.text}`)} ║`);
  }
  if (p.topThree.length === 0) {
    rows.push(`║ ${pad('[ ] (No tasks yet)')} ║`);
  }

  if (p.overwhelm) {
    rows.push(`╟${thin}╢`);
    const words = p.overwhelm.split(/\s+/);
    let cur = ':overwhelm ';
    for (const w of words) {
      if ((cur + w).length > inner) {
        rows.push(`║ ${pad(cur.trimEnd())} ║`);
        cur = '  ' + w + ' ';
      } else {
        cur += w + ' ';
      }
    }
    if (cur.trim()) rows.push(`║ ${pad(cur.trimEnd())} ║`);
  }

  if (p.secondary.length > 0) {
    rows.push(`╟${thin}╢`);
    const gateLabel = p.secondaryUnlocked ? 'Backlog (UNLOCKED)' : 'Backlog (LOCKED until Top 3 = 3/3)';
    rows.push(`║ ${pad(gateLabel)} ║`);
    for (const s of p.secondary) {
      const box = !p.secondaryUnlocked ? ' · ' : s.done ? '[x]' : '[ ]';
      rows.push(`║ ${pad(`  ${box} ${s.text}`)} ║`);
    }
  }

  rows.push(`╚${bar}╝`);
  return rows.join('\n');
}

function escapeHtml(s) {
  return String(s ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

/**
 * Render a high-contrast physical laser-printer sheet (HTML/CSS with `@page` & oversized
 * kinesthetic Top-3 checkboxes at the top, gated smaller checklist below, zero ink waste)
 * Works identically for:
 *   - iPhone AirPrint (`window.print()` / print iframe in `Baffle Pocket`)
 *   - Desktop/Pi physical printer spooling (`src/channels/journal/printer.js`)
 */
export function renderPrintableJournalHtml(plan, { autoPrint = false } = {}) {
  const p = normalizeJournalPlan(plan);
  const topHtml = p.topThree
    .map(
      (item, idx) => `
      <div class="top-item">
        <div class="big-box">${item.done ? '&#10003;' : ''}</div>
        <div class="top-text">
          <span class="top-num">0${idx + 1}</span>
          <span class="top-label">${escapeHtml(item.text)}</span>
        </div>
      </div>`,
    )
    .join('\n');

  const secHtml = p.secondary.length
    ? `
    <section class="sec-block">
      <div class="sec-head">
        <span>AFTER TOP THREE (LOCKED UNTIL 3/3 CHECKED ABOVE)</span>
        <span>${p.secondary.length} ITEMS</span>
      </div>
      <div class="sec-grid">
        ${p.secondary
          .map(
            (s) => `
          <div class="sec-item">
            <span class="sm-box">${s.done ? '&#10003;' : ''}</span>
            <span>${escapeHtml(s.text)}</span>
          </div>`,
          )
          .join('')}
      </div>
    </section>`
    : '';

  const unblockHtml = p.unblocks.length
    ? `
    <section class="unblock-block">
      <div class="sec-head"><span>WALKING UNBLOCKS &amp; NOTES</span></div>
      <ul>${p.unblocks.map((u) => `<li>${escapeHtml(u)}</li>`).join('')}</ul>
    </section>`
    : '';

  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>${escapeHtml(p.title)} — ${escapeHtml(p.date)}</title>
<style>
  @page { size: letter portrait; margin: 0.55in; }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    padding: 24px;
    font-family: 'JetBrains Mono', 'SF Mono', Menlo, Consolas, monospace;
    color: #000;
    background: #fff;
  }
  .sheet {
    max-width: 720px;
    margin: 0 auto;
    border: 3px solid #000;
    padding: 22px 24px;
  }
  .hdr {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    border-bottom: 3px solid #000;
    padding-bottom: 10px;
    margin-bottom: 16px;
  }
  .hdr h1 {
    margin: 0;
    font-size: 24px;
    letter-spacing: -0.02em;
    text-transform: uppercase;
  }
  .hdr .meta {
    font-size: 14px;
    font-weight: 700;
  }
  .overwhelm {
    border: 2px solid #000;
    background: #f5f5f5;
    padding: 10px 13px;
    margin-bottom: 20px;
    font-size: 13.5px;
    line-height: 1.45;
  }
  .overwhelm b {
    text-transform: uppercase;
    letter-spacing: 0.05em;
  }
  .top-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 15px;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 12px;
  }
  .top-item {
    display: flex;
    align-items: center;
    gap: 18px;
    padding: 14px 12px;
    border: 2.5px solid #000;
    margin-bottom: 12px;
  }
  .big-box {
    width: 38px;
    height: 38px;
    border: 3.5px solid #000;
    flex-shrink: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 26px;
    font-weight: 900;
  }
  .top-text {
    display: flex;
    align-items: baseline;
    gap: 10px;
    font-size: 19px;
    font-weight: 700;
    line-height: 1.25;
  }
  .top-num {
    font-size: 13px;
    font-weight: 800;
    border: 1.5px solid #000;
    padding: 1px 5px;
  }
  .rule-banner {
    font-size: 11.5px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    text-align: center;
    padding: 6px;
    border-top: 2px dashed #000;
    border-bottom: 2px dashed #000;
    margin: 18px 0;
  }
  .sec-head {
    display: flex;
    justify-content: space-between;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 0.05em;
    margin-bottom: 10px;
  }
  .sec-grid {
    display: grid;
    grid-template-columns: 1fr;
    gap: 7px;
  }
  .sec-item {
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 13.5px;
  }
  .sm-box {
    width: 16px;
    height: 16px;
    border: 2px solid #000;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    font-size: 12px;
    font-weight: 800;
  }
  .unblock-block {
    margin-top: 18px;
    padding-top: 12px;
    border-top: 2px solid #000;
    font-size: 12.5px;
    line-height: 1.45;
  }
  .unblock-block ul {
    margin: 6px 0 0 18px;
    padding: 0;
  }
  .ftr {
    margin-top: 20px;
    padding-top: 8px;
    border-top: 1.5px solid #000;
    display: flex;
    justify-content: space-between;
    font-size: 10.5px;
  }
  @media print {
    body { padding: 0; }
    .no-print { display: none !important; }
  }
</style>
</head>
<body>
  <div class="sheet">
    <div class="hdr">
      <h1>TOP THREE // ${escapeHtml(p.title)}</h1>
      <div class="meta">${escapeHtml(p.date)} &middot; [ ${p.topDoneCount} / ${p.topTotal} ]</div>
    </div>

    <div class="overwhelm">
      <b>:overwhelm &rarr;</b> ${escapeHtml(p.overwhelm || 'Finish the Top 3 before touching anything else.')}
    </div>

    <div class="top-head">
      <span>Table Stakes (Finish First)</span>
      <span>0${p.topDoneCount} / 0${p.topTotal}</span>
    </div>
    ${topHtml}

    <div class="rule-banner">
      Rule: Finish all 3 table-stakes boxes above before touching the list below &mdash; or the day didn't day.
    </div>

    ${secHtml}
    ${unblockHtml}

    <div class="ftr">
      <span>BAFFLE POCKET // SOVEREIGN WALKING JOURNAL</span>
      <span>SOURCE: ${escapeHtml(p.source.toUpperCase())}</span>
    </div>
  </div>
  ${autoPrint ? '<script>window.onload=function(){setTimeout(function(){window.print();},120);};</script>' : ''}
</body>
</html>`;
}