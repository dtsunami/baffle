/**
 * Sovereign Walking Journal Pipeline & Cross-Platform Laser Printer Spooler
 * (`src/channels/journal/printer.js`).
 *
 * Bridges iPhone `Baffle Pocket` voice walks (`walk.wav` / `.webm` / `.m4a` or live transcript)
 * to:
 *   1. Local / Sovereign Audio Transcription (`whisper.cpp` / `faster-whisper` / `ffmpeg` -> `16 kHz` WAV,
 *      with opt-in cloud Whisper gated strictly by `!sovereignOnly && sttCloudOptIn`).
 *   2. Local (`ollama` / `llamacpp`), Ephemeral E2EE Modal (`ModalEphemeralManager`), or ZDR `BaffleRouter`
 *      distillation into `:overwhelm` (1-2 sentences) + Top-3 Table-Stakes Checklist + Motion Unblocks,
 *      with deterministic offline fallback (`extractWalkingJournalOffline`).
 *   3. Physical Laser Printer Output across Windows (`PowerShell Out-Printer`), macOS (`lp`), and
 *      Linux / Raspberry Pi CUPS (`lp` / `lpr`), plus `today.md` + printable HTML sheet archival.
 */
import { execFileSync, spawnSync } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { hasBinary } from '../../audio/devices.js';
import { detectLocalSttBinary, detectLocalWhisperModel } from '../voice/tts_stt.js';
import { screenUntrustedInput } from '../../baffle/injection_guard.js';
import {
  WALKING_JOURNAL_SYSTEM_PROMPT,
  OVERWHELM_SYSTEM_PROMPT,
  condenseOverwhelm,
  extractWalkingJournalOffline,
  parseJournalPlanFromLlm,
  normalizeJournalPlan,
  formatJournalMarkdown,
  formatJournalAnsiCard,
  renderPrintableJournalHtml,
} from '../../baffle/walking_journal.js';

/**
 * Transcode arbitrary iPhone audio (`audio/mp4`, `audio/webm`, `audio/x-m4a`, `audio/wav`)
 * to `16 kHz` 16-bit mono PCM WAV and run local Whisper CLI (or injected `transcriber`).
 *
 * @param {Buffer|Uint8Array} audioBytes
 * @param {{
 *   mimeType?: string,
 *   sanitizer?: import('../../baffle/sanitizer.js').SentinelSanitizer|null,
 *   transcriber?: ((wavBuf: Buffer, meta: object) => Promise<string>|string)|null,
 *   sovereignOnly?: boolean,
 *   sttCloudOptIn?: boolean,
 *   openaiApiKey?: string,
 *   whisperModelPath?: string,
 *   fetchImpl?: typeof fetch
 * }} [opts]
 */
export async function transcribeWalkingAudio(audioBytes, opts = {}) {
  const buf = Buffer.from(audioBytes || []);
  if (buf.length < 32) {
    throw new Error('Audio payload is empty or too short');
  }

  const ext =
    /mp4|m4a|aac/i.test(opts.mimeType || '')
      ? '.m4a'
      : /webm|ogg|opus/i.test(opts.mimeType || '')
        ? '.webm'
        : '.wav';
  const id = crypto.randomBytes(5).toString('hex');
  const rawTmp = path.join(os.tmpdir(), `baffle-walk-in-${id}${ext}`);
  const wavTmp = path.join(os.tmpdir(), `baffle-walk-16k-${id}.wav`);

  let rawText = '';
  let sttBackend = 'none';

  try {
    fs.writeFileSync(rawTmp, buf);
    let wavBuf = buf;
    const isAlreadyRiff = buf.length > 44 && buf.toString('ascii', 0, 4) === 'RIFF';

    if (!isAlreadyRiff) {
      if (!hasBinary('ffmpeg')) {
        throw new Error('Transcoding non-WAV mobile audio requires `ffmpeg` on PATH');
      }
      execFileSync(
        'ffmpeg',
        ['-hide_banner', '-loglevel', 'error', '-i', rawTmp, '-ac', '1', '-ar', '16000', '-c:a', 'pcm_s16le', '-y', wavTmp],
        { timeout: 30_000, windowsHide: true },
      );
      wavBuf = fs.readFileSync(wavTmp);
    } else {
      fs.writeFileSync(wavTmp, buf);
    }

    if (typeof opts.transcriber === 'function') {
      rawText = String((await opts.transcriber(wavBuf, { mimeType: opts.mimeType || 'audio/wav' })) || '').trim();
      sttBackend = 'custom';
    } else {
      const localBin = detectLocalSttBinary();
      const resolvedModel = detectLocalWhisperModel(opts.whisperModelPath);
      if (localBin) {
        const base = path.basename(localBin).toLowerCase();
        const args =
          base.includes('faster-whisper') || base === 'whisper'
            ? [wavTmp, '--language', 'en', '--output_format', 'txt']
            : resolvedModel
              ? ['-m', resolvedModel, '-f', wavTmp, '-nt', '-np']
              : ['-f', wavTmp, '-nt'];
        const out = execFileSync(localBin, args, {
          encoding: 'utf8',
          timeout: 90_000,
          stdio: ['ignore', 'pipe', 'ignore'],
          windowsHide: true,
        });
        rawText = String(out || '').trim();
        sttBackend = `local:${localBin}`;
      }

      if (!rawText && !opts.sovereignOnly && opts.sttCloudOptIn && opts.openaiApiKey) {
        const fetchFn = opts.fetchImpl || fetch;
        const form = new FormData();
        form.append('file', new Blob([wavBuf], { type: 'audio/wav' }), 'walk.wav');
        form.append('model', 'whisper-1');
        const res = await fetchFn('https://api.openai.com/v1/audio/transcriptions', {
          method: 'POST',
          headers: { Authorization: `Bearer ${opts.openaiApiKey}` },
          body: form,
          signal: AbortSignal.timeout(45_000),
        });
        if (res.ok) {
          const data = await res.json();
          rawText = String(data?.text || '').trim();
          sttBackend = 'cloud:whisper';
        }
      }
    }
  } finally {
    for (const f of [rawTmp, wavTmp]) {
      try {
        if (fs.existsSync(f)) fs.unlinkSync(f);
      } catch {
        /* ignore */
      }
    }
  }

  let transcript = rawText;
  if (transcript && opts.sanitizer) {
    transcript = opts.sanitizer.scrub(transcript);
  }
  if (transcript) {
    transcript = screenUntrustedInput(transcript, { source: 'walking-journal-stt' }).sanitizedText;
  }

  return { transcript, sttBackend };
}

/**
 * Distill a Walking Journal transcript through the active `BaffleRouter` (Local `ollama`/`llamacpp`,
 * Ephemeral E2EE Modal `ModalEphemeralManager`, or configured ZDR provider) with automatic fallback
 * to `extractWalkingJournalOffline`.
 *
 * @param {string} transcript
 * @param {{
 *   router?: import('../../baffle/router.js').BaffleRouter|null,
 *   sanitizer?: import('../../baffle/sanitizer.js').SentinelSanitizer|null,
 *   date?: string,
 *   title?: string,
 *   signal?: AbortSignal
 * }} [opts]
 */
export async function distillWalkingJournal(transcript, opts = {}) {
  const raw = String(transcript || '').trim();
  if (!raw) {
    throw new Error('Walking journal transcript is empty');
  }
  const safeTranscript = opts.sanitizer ? opts.sanitizer.scrub(raw) : raw;

  if (opts.router && typeof opts.router.send === 'function') {
    try {
      let llmText = '';
      for await (const ev of opts.router.send({
        system: WALKING_JOURNAL_SYSTEM_PROMPT,
        messages: [
          {
            role: 'user',
            content: [{ type: 'text', text: `Morning walk transcript (${opts.date || new Date().toISOString().slice(0, 10)}):\n\n${safeTranscript}` }],
          },
        ],
        signal: opts.signal,
        maxTokens: 1024,
        temperature: 0.2,
        chatTemplateKwargs: {
          enable_ops: false,
          enable_tx: false,
          enable_engineer: false,
          enable_thinking: false,
        },
      })) {
        if (ev.t === 'text' && ev.delta) llmText += ev.delta;
      }
      if (llmText.trim()) {
        const routeLabel = `${opts.router.name}/${opts.router.model}`;
        return parseJournalPlanFromLlm(llmText, {
          transcript: safeTranscript,
          date: opts.date,
          title: opts.title,
          source: routeLabel,
        });
      }
    } catch {
      /* gracefully fall back to deterministic offline extractor when offline / no keys */
    }
  }

  return extractWalkingJournalOffline(safeTranscript, {
    date: opts.date,
    title: opts.title,
  });
}

/**
 * Run `:overwhelm` 1-2 sentence compression through `BaffleRouter` (Local / Modal / ZDR) or offline fallback.
 */
export async function runOverwhelmCondenser(text, opts = {}) {
  const raw = String(text || '').trim();
  if (!raw) return { summary: '', source: 'empty' };
  const safeText = opts.sanitizer ? opts.sanitizer.scrub(raw) : raw;

  if (opts.router && typeof opts.router.send === 'function') {
    try {
      let out = '';
      for await (const ev of opts.router.send({
        system: OVERWHELM_SYSTEM_PROMPT,
        messages: [{ role: 'user', content: [{ type: 'text', text: safeText }] }],
        signal: opts.signal,
        maxTokens: 256,
        temperature: 0.15,
        chatTemplateKwargs: {
          enable_ops: false,
          enable_tx: false,
          enable_engineer: false,
          enable_thinking: false,
        },
      })) {
        if (ev.t === 'text' && ev.delta) out += ev.delta;
      }
      const condensed = condenseOverwhelm(out, { maxSentences: 2, maxChars: 280 });
      if (condensed) {
        return {
          summary: condensed,
          source: `${opts.router.name}/${opts.router.model}`,
        };
      }
    } catch {
      /* fall through to deterministic condenser */
    }
  }

  return {
    summary: condenseOverwhelm(safeText, { maxSentences: 2, maxChars: 280 }),
    source: 'offline-deterministic',
  };
}

/**
 * Format clean plain-text physical laser-printer page (`80` columns, big `[ ]` boxes) for direct OS spooling.
 */
export function formatPlainTextPrintSheet(plan) {
  const p = normalizeJournalPlan(plan);
  const hr = '='.repeat(68);
  const dash = '-'.repeat(68);
  const lines = [
    hr,
    `TOP THREE // ${p.title.toUpperCase()} (${p.date})`.padEnd(56) + `[ ${p.topDoneCount} / ${p.topTotal} ]`,
    hr,
    '',
    `:overwhelm -> ${p.overwhelm || 'Finish the Top 3 before anything else.'}`,
    '',
    dash,
    'TABLE STAKES (FINISH ALL 3 BEFORE TOUCHING ANYTHING ELSE TODAY)',
    dash,
    '',
  ];

  p.topThree.forEach((item, idx) => {
    const box = item.done ? '[ X ]' : '[   ]';
    lines.push(`  ${box}  0${idx + 1}. ${item.text}`);
    lines.push('');
  });

  if (p.secondary.length > 0) {
    lines.push(dash);
    lines.push('SECONDARY BACKLOG (LOCKED UNTIL ALL 3 BOXES ABOVE ARE CHECKED)');
    lines.push(dash);
    for (const s of p.secondary) {
      lines.push(`   ${s.done ? '[x]' : '[ ]'} ${s.text}`);
    }
    lines.push('');
  }

  if (p.unblocks.length > 0) {
    lines.push(dash);
    lines.push('WALKING UNBLOCKS & NOTES');
    lines.push(dash);
    for (const u of p.unblocks) {
      lines.push(`  * ${u}`);
    }
    lines.push('');
  }

  lines.push(hr);
  return lines.join(os.EOL) + os.EOL;
}

/**
 * Enumerate available local/network printers across Windows, macOS, and Linux/Pi.
 */
export function listSystemPrinters({ platform = process.platform, execImpl = spawnSync } = {}) {
  try {
    if (platform === 'win32') {
      const r = execImpl(
        'powershell.exe',
        ['-NoProfile', '-NonInteractive', '-Command', 'Get-Printer | Select-Object -ExpandProperty Name'],
        { encoding: 'utf8', timeout: 6000, windowsHide: true },
      );
      if (r.status === 0 && r.stdout) {
        return r.stdout
          .split(/\r?\n/)
          .map((s) => s.trim())
          .filter(Boolean);
      }
      return [];
    }
    const r = execImpl('lpstat', ['-p'], { encoding: 'utf8', timeout: 4000 });
    if (r.status === 0 && r.stdout) {
      return r.stdout
        .split(/\r?\n/)
        .map((l) => /^printer\s+(\S+)/i.exec(l.trim())?.[1] || '')
        .filter(Boolean);
    }
  } catch {
    /* printer subsystem optional */
  }
  return [];
}

/**
 * Write `today.md` + `today-print.html` and optionally spool the physical Top-3 sheet to a laser printer.
 *
 * Hydrates `@sym:*` sentinels ONLY in RAM for the physical paper sheet (if `vault.unlocked` & `sanitizer`
 * provided), while keeping on-disk session logs sentinel-safe!
 *
 * @param {object} plan
 * @param {{
 *   outDir?: string,
 *   markdownPath?: string,
 *   htmlPath?: string,
 *   printer?: string,
 *   dryRun?: boolean,
 *   spool?: boolean,
 *   sanitizer?: import('../../baffle/sanitizer.js').SentinelSanitizer|null,
 *   hydrateForPaper?: boolean,
 *   platform?: string,
 *   execImpl?: typeof spawnSync
 * }} [opts]
 */
export function saveAndPrintJournal(plan, opts = {}) {
  const norm = normalizeJournalPlan(plan);
  const platform = opts.platform || process.platform;
  const execImpl = opts.execImpl || spawnSync;

  let mdWritten = null;
  let htmlWritten = null;

  if (opts.outDir || opts.markdownPath) {
    const mdFile = opts.markdownPath || path.join(opts.outDir, 'today.md');
    fs.mkdirSync(path.dirname(mdFile), { recursive: true });
    fs.writeFileSync(mdFile, formatJournalMarkdown(norm), 'utf8');
    mdWritten = mdFile;
  }

  if (opts.outDir || opts.htmlPath) {
    const htmlFile = opts.htmlPath || path.join(opts.outDir, 'today-print.html');
    fs.mkdirSync(path.dirname(htmlFile), { recursive: true });
    fs.writeFileSync(htmlFile, renderPrintableJournalHtml(norm, { autoPrint: false }), 'utf8');
    htmlWritten = htmlFile;
  }

  if (opts.dryRun || opts.spool === false) {
    return {
      ok: true,
      printed: false,
      dryRun: Boolean(opts.dryRun),
      printer: opts.printer || 'default',
      markdownPath: mdWritten,
      htmlPath: htmlWritten,
      ansiCard: formatJournalAnsiCard(norm),
    };
  }

  // Hydrate `@sym:*` (never `@vault:*`) in RAM if authorized so physical paper reads naturally
  const paperPlan =
    opts.hydrateForPaper && opts.sanitizer
      ? normalizeJournalPlan(
          JSON.parse(
            opts.sanitizer.hydrate(JSON.stringify(norm), {
              includeVault: false,
            }),
          ),
        )
      : norm;

  const plainSheet = formatPlainTextPrintSheet(paperPlan);
  const tmpTxt = path.join(os.tmpdir(), `baffle-top3-${crypto.randomBytes(4).toString('hex')}.txt`);

  try {
    fs.writeFileSync(tmpTxt, plainSheet, 'utf8');
    let res;
    if (platform === 'win32') {
      const printerArg = opts.printer
        ? `Out-Printer -Name '${String(opts.printer).replace(/'/g, "''")}'`
        : 'Out-Printer';
      const psCmd = `Get-Content -LiteralPath '${tmpTxt.replace(/'/g, "''")}' -Encoding UTF8 | ${printerArg}`;
      res = execImpl('powershell.exe', ['-NoProfile', '-NonInteractive', '-Command', psCmd], {
        encoding: 'utf8',
        timeout: 20_000,
        windowsHide: true,
      });
    } else {
      const lpArgs = opts.printer ? ['-d', String(opts.printer), tmpTxt] : [tmpTxt];
      res = execImpl('lp', lpArgs, { encoding: 'utf8', timeout: 15_000 });
    }

    if (res.error || (typeof res.status === 'number' && res.status !== 0)) {
      const errMsg = res.error?.message || String(res.stderr || `exit ${res.status}`).trim();
      return {
        ok: false,
        printed: false,
        error: `Printer spool failed: ${errMsg}`,
        printer: opts.printer || 'default',
        markdownPath: mdWritten,
        htmlPath: htmlWritten,
        ansiCard: formatJournalAnsiCard(norm),
      };
    }

    return {
      ok: true,
      printed: true,
      printer: opts.printer || 'default',
      markdownPath: mdWritten,
      htmlPath: htmlWritten,
      ansiCard: formatJournalAnsiCard(norm),
    };
  } finally {
    try {
      if (fs.existsSync(tmpTxt)) fs.unlinkSync(tmpTxt);
    } catch {
      /* ignore */
    }
  }
}