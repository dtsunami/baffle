/**
 * Multimodal Image, Video & YouTube Input Pipeline (`src/context/media.js`).
 *
 * Unifies `davai`-compatible multimodal UX (`/image`, `/video`, `/youtube`, and inline
 * `@path/to/img.png`, `@clip.mp4`, `@<youtube-url>` references) across BOTH:
 *   1. Cloud Gemini (`@google/genai`):
 *      - Images & local videos -> `{ inlineData: { mimeType, data } }`
 *      - YouTube URLs -> zero-upload by-reference `{ fileData: { fileUri } }` (mimeType omitted)
 *   2. E2EE Modal & Local Open-Weight Models (`meta-models/Muse-Glimmer-1.5-30B` on vLLM):
 *      - Images -> OpenAI `{ type: 'image_url', image_url: { url: 'data:image/...;base64,...' } }` (`<|patch|>`)
 *      - Local videos -> `{ type: 'video_url', video_url: { url: 'data:video/...;base64,...' } }` (`<|video|>`)
 *      - YouTube URLs -> resolved locally via `yt-dlp` (compact `<=480p` MP4 stream + auto-captions,
 *        optional `ffmpeg` 360p/1fps downsampling when oversized, screened via `screenUntrustedInput`
 *        because Muse Glimmer 1.5's 1.8B ViT-G/14 perception encoder is vision-only with no audio encoder),
 *        cached in RAM per video ID, and sealed end-to-end to the offline Modal GPU container.
 *
 * Security invariants:
 *   - `@vault:*` and `@sym:*` security sentinels are NEVER treated as `@file` media references.
 *   - Raw base64 media payloads NEVER touch `transcript.jsonl`; disk logs record only scrubbed metadata.
 *   - Untrusted YouTube titles & subtitle tracks pass through `screenUntrustedInput` before entering context.
 */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execFile, spawnSync } from 'node:child_process';
import { promisify } from 'node:util';
import { screenUntrustedInput } from '../baffle/injection_guard.js';

const execFileAsync = promisify(execFile);

export const IMAGE_MEDIA_TYPES = Object.freeze({
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.gif': 'image/gif',
  '.webp': 'image/webp',
});

export const VIDEO_MEDIA_TYPES = Object.freeze({
  '.mp4': 'video/mp4',
  '.mpeg': 'video/mpeg',
  '.mpg': 'video/mpg',
  '.mov': 'video/mov',
  '.avi': 'video/avi',
  '.webm': 'video/webm',
  '.wmv': 'video/wmv',
  '.3gp': 'video/3gpp',
  '.flv': 'video/x-flv',
  '.mkv': 'video/x-matroska',
});

export const IMAGE_EXTENSIONS = Object.freeze(Object.keys(IMAGE_MEDIA_TYPES));
export const VIDEO_EXTENSIONS = Object.freeze(Object.keys(VIDEO_MEDIA_TYPES));

/** Per-image inline ceiling (10 MB; Anthropic's stricter 5 MB limit is checked in its adapter). */
export const MAX_IMAGE_BYTES = 10 * 1024 * 1024;
export const ANTHROPIC_MAX_IMAGE_BYTES = 5 * 1024 * 1024;

/** Inline video ceiling (18 MB leaves headroom under Gemini's 20 MB total inline request cap). */
export const MAX_VIDEO_BYTES = 18 * 1024 * 1024;

/** Heuristic token-cost constants (reconciled against provider `usage` after Turn 1). */
const VIDEO_BYTES_PER_SECOND = 187_500; // ~1.5 Mbit/s compressed video
export const VIDEO_TOKENS_PER_SECOND = 295; // ~263 visual + ~32 audio/caption
export const DEFAULT_YOUTUBE_MINUTES = 10;
const MAX_YOUTUBE_CAPTION_CHARS = 24_000;

const YOUTUBE_RE =
  /^https?:\/\/(?:www\.|m\.|music\.)?(?:youtube\.com\/(?:watch\?(?:[^&\s]*&)*v=|embed\/|shorts\/|live\/)|youtu\.be\/)([\w-]{11})(?:[?&#/][^\s"']*)?$/i;

export function estimateImageTokens(bytes) {
  // Muse Glimmer 1.5 caps at 4,096 visual tokens per image; Anthropic/Gemini typically 85..1600+.
  return Math.min(4096, Math.max(85, Math.round(Math.max(0, Number(bytes) || 0) / 750)));
}

export function estimateVideoTokens(bytes) {
  const seconds = Math.max(0, Number(bytes) || 0) / VIDEO_BYTES_PER_SECOND;
  return Math.max(VIDEO_TOKENS_PER_SECOND, Math.round(seconds * VIDEO_TOKENS_PER_SECOND));
}

export function isImagePath(p) {
  if (!p || typeof p !== 'string') return false;
  return path.extname(p).toLowerCase() in IMAGE_MEDIA_TYPES;
}

export function isVideoPath(p) {
  if (!p || typeof p !== 'string') return false;
  return path.extname(p).toLowerCase() in VIDEO_MEDIA_TYPES;
}

export function isYouTubeUrl(s) {
  return YOUTUBE_RE.test(String(s || '').trim());
}

export function extractYouTubeVideoId(s) {
  const m = YOUTUBE_RE.exec(String(s || '').trim());
  return m ? m[1] : null;
}

/**
 * Build a by-reference YouTube video descriptor.
 *
 * @param {string} url
 * @param {{ minutes?: number }} [opts]
 */
export function youtubeRef(url, { minutes } = {}) {
  const clean = String(url || '').trim();
  const videoId = extractYouTubeVideoId(clean);
  if (!videoId) {
    throw new Error(`${clean || url}: not a YouTube URL`);
  }
  const numMins = Number(minutes);
  const assumed = !Number.isFinite(numMins) || numMins <= 0;
  const mins = assumed ? DEFAULT_YOUTUBE_MINUTES : numMins;
  return {
    kind: 'youtube',
    uri: clean,
    videoId,
    tokens: Math.round(mins * 60 * VIDEO_TOKENS_PER_SECOND),
    minutes: mins,
    assumed,
    name: clean,
  };
}

/**
 * Load a sandbox-validated local image file into a base64 descriptor.
 */
export function loadImage(filePath, sandbox, { maxBytes = MAX_IMAGE_BYTES } = {}) {
  const abs = sandbox.resolveForRead(filePath);
  const ext = path.extname(abs).toLowerCase();
  const mediaType = IMAGE_MEDIA_TYPES[ext];
  if (!mediaType) {
    throw new Error(
      `${sandbox.rel(abs)}: not a supported image type (${IMAGE_EXTENSIONS.join(', ')})`,
    );
  }
  const stat = fs.statSync(abs);
  if (!stat.isFile()) {
    throw new Error(`${sandbox.rel(abs)}: not a regular file`);
  }
  if (stat.size > maxBytes) {
    throw new Error(
      `${sandbox.rel(abs)} is ${(stat.size / 1024 / 1024).toFixed(1)}MB; image limit is ${(maxBytes / 1024 / 1024).toFixed(0)}MB. Resize or compress it before attaching.`,
    );
  }
  const data = fs.readFileSync(abs).toString('base64');
  const relName = sandbox.rel(abs);
  return {
    kind: 'image',
    mediaType,
    data,
    bytes: stat.size,
    tokens: estimateImageTokens(stat.size),
    name: relName,
    sourcePath: relName,
  };
}

/**
 * Load a sandbox-validated local video file into a base64 descriptor.
 */
export function loadVideo(filePath, sandbox, { maxBytes = MAX_VIDEO_BYTES } = {}) {
  const abs = sandbox.resolveForRead(filePath);
  const ext = path.extname(abs).toLowerCase();
  const mediaType = VIDEO_MEDIA_TYPES[ext];
  if (!mediaType) {
    throw new Error(
      `${sandbox.rel(abs)}: not a supported video type (${VIDEO_EXTENSIONS.join(', ')})`,
    );
  }
  const stat = fs.statSync(abs);
  if (!stat.isFile()) {
    throw new Error(`${sandbox.rel(abs)}: not a regular file`);
  }
  if (stat.size > maxBytes) {
    throw new Error(
      `${sandbox.rel(abs)} is ${(stat.size / 1024 / 1024).toFixed(1)}MB; inline video is capped at ${(maxBytes / 1024 / 1024).toFixed(0)}MB. Trim or downscale it first.`,
    );
  }
  const data = fs.readFileSync(abs).toString('base64');
  const relName = sandbox.rel(abs);
  return {
    kind: 'video',
    mediaType,
    data,
    bytes: stat.size,
    tokens: estimateVideoTokens(stat.size),
    name: relName,
    sourcePath: relName,
  };
}

/**
 * Construct a validated image or video attachment from raw base64 bytes (used by Web GUI paste/drop/picker).
 */
export function buildMediaFromBase64({
  name = 'attachment',
  mediaType = '',
  dataBase64 = '',
  maxImageBytes = MAX_IMAGE_BYTES,
  maxVideoBytes = MAX_VIDEO_BYTES,
} = {}) {
  const cleanMime = String(mediaType || '').trim().toLowerCase();
  const strippedB64 = String(dataBase64 || '')
    .replace(/^data:[^;,]+;base64,/i, '')
    .replace(/\s+/g, '');
  if (!strippedB64) {
    throw new Error('Empty media payload');
  }
  const bytes = Buffer.from(strippedB64, 'base64').length;
  if (bytes <= 0) {
    throw new Error('Invalid base64 media payload');
  }

  const ext = path.extname(String(name || '')).toLowerCase();
  const resolvedMime =
    cleanMime ||
    IMAGE_MEDIA_TYPES[ext] ||
    VIDEO_MEDIA_TYPES[ext] ||
    '';

  const isImg =
    resolvedMime.startsWith('image/') &&
    Object.values(IMAGE_MEDIA_TYPES).includes(resolvedMime);
  const isVid =
    resolvedMime.startsWith('video/') &&
    (Object.values(VIDEO_MEDIA_TYPES).includes(resolvedMime) || resolvedMime === 'video/quicktime');

  if (!isImg && !isVid) {
    throw new Error(
      `Unsupported media type "${resolvedMime || ext || 'unknown'}". Supported images: ${IMAGE_EXTENSIONS.join(', ')}; videos: ${VIDEO_EXTENSIONS.join(', ')}.`,
    );
  }

  const normMime = resolvedMime === 'video/quicktime' ? 'video/mov' : resolvedMime;
  if (isImg && bytes > maxImageBytes) {
    throw new Error(
      `${name} is ${(bytes / 1024 / 1024).toFixed(1)}MB; image limit is ${(maxImageBytes / 1024 / 1024).toFixed(0)}MB.`,
    );
  }
  if (isVid && bytes > maxVideoBytes) {
    throw new Error(
      `${name} is ${(bytes / 1024 / 1024).toFixed(1)}MB; inline video limit is ${(maxVideoBytes / 1024 / 1024).toFixed(0)}MB.`,
    );
  }

  return {
    kind: isImg ? 'image' : 'video',
    mediaType: normMime,
    data: strippedB64,
    bytes,
    tokens: isImg ? estimateImageTokens(bytes) : estimateVideoTokens(bytes),
    name: String(name || (isImg ? 'pasted-image.png' : 'uploaded-video.mp4')).slice(0, 120),
  };
}

/**
 * Pull an image off the OS clipboard (`/image` with no path argument).
 * Supports Windows PowerShell `System.Windows.Forms.Clipboard`, macOS `osascript`, and Linux `wl-paste` / `xclip`.
 */
export function clipboardImage(tmpDir = os.tmpdir()) {
  const out = path.join(tmpDir, `baffle-clip-${process.pid}-${Date.now()}.png`);
  try {
    if (process.platform === 'win32') {
      const escapedOut = out.replace(/'/g, "''");
      const script =
        'Add-Type -AssemblyName System.Windows.Forms;' +
        '$i=[System.Windows.Forms.Clipboard]::GetImage();' +
        `if($i){$i.Save('${escapedOut}');Write-Output 'ok'}else{Write-Output 'none'}`;
      const res = spawnSync(
        'powershell.exe',
        ['-NoProfile', '-STA', '-NonInteractive', '-Command', script],
        { encoding: 'utf8', timeout: 10_000, windowsHide: true },
      );
      if (res.error || !/\bok\b/.test(res.stdout || '') || !fs.existsSync(out)) return null;
    } else if (process.platform === 'darwin') {
      const escapedOut = out.replace(/"/g, '\\"');
      const osa = `try\nset imgData to the clipboard as «class PNGf»\nset fp to open for access POSIX file "${escapedOut}" with write permission\nset eof fp to 0\nwrite imgData to fp\nclose access fp\nreturn "ok"\non error\nreturn "none"\nend try`;
      const res = spawnSync('osascript', ['-e', osa], { encoding: 'utf8', timeout: 8000 });
      if (res.error || !/\bok\b/.test(res.stdout || '') || !fs.existsSync(out)) return null;
    } else if (process.platform === 'linux') {
      let wrote = false;
      const wl = spawnSync('wl-paste', ['--type', 'image/png'], { timeout: 5000, maxBuffer: MAX_IMAGE_BYTES + 1024 });
      if (!wl.error && wl.status === 0 && wl.stdout?.length > 0) {
        fs.writeFileSync(out, wl.stdout);
        wrote = true;
      } else {
        const xc = spawnSync('xclip', ['-selection', 'clipboard', '-t', 'image/png', '-o'], {
          timeout: 5000,
          maxBuffer: MAX_IMAGE_BYTES + 1024,
        });
        if (!xc.error && xc.status === 0 && xc.stdout?.length > 0) {
          fs.writeFileSync(out, xc.stdout);
          wrote = true;
        }
      }
      if (!wrote || !fs.existsSync(out)) return null;
    } else {
      return null;
    }

    const stat = fs.statSync(out);
    if (stat.size <= 0 || stat.size > MAX_IMAGE_BYTES) return null;
    const data = fs.readFileSync(out).toString('base64');
    return {
      kind: 'image',
      mediaType: 'image/png',
      data,
      bytes: stat.size,
      tokens: estimateImageTokens(stat.size),
      name: 'clipboard image',
    };
  } catch {
    return null;
  } finally {
    try {
      fs.rmSync(out, { force: true });
    } catch {
      /* ignore */
    }
  }
}

const TRAILING_PUNCT = /[.,;:!?)\]}]+$/;

function splitTrailingPunct(token) {
  const m = TRAILING_PUNCT.exec(token);
  if (!m) return { ref: token, suffix: '' };
  return { ref: token.slice(0, -m[0].length), suffix: m[0] };
}

/**
 * Extract inline `@path/to/image.png`, `@path/to/video.mp4`, and `@<youtube-url>`
 * references from a user prompt or steer.
 *
 * Preserves `@vault:*` and `@sym:*` sentinels untouched, and requires `@` before YouTube URLs
 * (matching `davai`) so pasting a bare URL in prose discusses the link without silently billing
 * tens of thousands of video tokens.
 *
 * @param {string} input
 * @param {{ resolveForRead?: (p: string) => string } | null} sandbox
 * @returns {{ text: string, images: string[], videos: string[], youtube: string[] }}
 */
export function extractMediaRefs(input, sandbox) {
  const images = [];
  const videos = [];
  const youtube = [];
  const raw = String(input ?? '');
  if (!raw.includes('@')) {
    return { text: raw, images, videos, youtube };
  }

  const text = raw.replace(
    /(^|(?<=\s))@(?:"([^"]+)"|'([^']+)'|([^\s"']+))/g,
    (match, _lead, dq, sq, bare) => {
      if (dq != null || sq != null) {
        const quoted = dq ?? sq;
        if (/^(?:vault|sym):/i.test(quoted)) return match;
        if (isYouTubeUrl(quoted)) {
          youtube.push(quoted);
          return `[video: ${quoted}]`;
        }
        if (isImagePath(quoted) && sandbox?.resolveForRead) {
          try {
            sandbox.resolveForRead(quoted);
            images.push(quoted);
            return `[image: ${quoted}]`;
          } catch {
            return match;
          }
        }
        if (isVideoPath(quoted) && sandbox?.resolveForRead) {
          try {
            sandbox.resolveForRead(quoted);
            videos.push(quoted);
            return `[video: ${quoted}]`;
          } catch {
            return match;
          }
        }
        return match;
      }

      if (/^(?:vault|sym):/i.test(bare)) return match;
      const { ref, suffix } = splitTrailingPunct(bare);

      const ytCandidate = isYouTubeUrl(ref) ? ref : isYouTubeUrl(bare) ? bare : null;
      if (ytCandidate) {
        const trail = ytCandidate === ref ? suffix : '';
        youtube.push(ytCandidate);
        return `[video: ${ytCandidate}]${trail}`;
      }

      const imgCandidate = isImagePath(bare) ? bare : isImagePath(ref) ? ref : null;
      if (imgCandidate && sandbox?.resolveForRead) {
        const trail = imgCandidate === ref ? suffix : '';
        try {
          sandbox.resolveForRead(imgCandidate);
          images.push(imgCandidate);
          return `[image: ${imgCandidate}]${trail}`;
        } catch {
          return match;
        }
      }

      const vidCandidate = isVideoPath(bare) ? bare : isVideoPath(ref) ? ref : null;
      if (vidCandidate && sandbox?.resolveForRead) {
        const trail = vidCandidate === ref ? suffix : '';
        try {
          sandbox.resolveForRead(vidCandidate);
          videos.push(vidCandidate);
          return `[video: ${vidCandidate}]${trail}`;
        } catch {
          return match;
        }
      }

      return match;
    },
  );

  return { text, images, videos, youtube };
}

/**
 * Parse WebVTT / SRT subtitle text into a compact, deduplicated transcript.
 * Collapses rolling-window duplicate lines produced by YouTube auto-captions.
 */
export function parseWebVttTranscript(rawVtt, { maxChars = MAX_YOUTUBE_CAPTION_CHARS } = {}) {
  if (!rawVtt || typeof rawVtt !== 'string') return '';
  const rawLines = rawVtt.replace(/\r\n?/g, '\n').split('\n');
  const out = [];
  let prevLine = '';

  for (const rawLn of rawLines) {
    const ln = rawLn.trim();
    if (!ln) continue;
    if (/^(?:WEBVTT|Kind:|Language:|NOTE\b|STYLE\b)/i.test(ln)) continue;
    if (/^\d+$/.test(ln)) continue;
    if (/^(?:\d{1,2}:)?\d{2}:\d{2}[.,]\d{3}\s*-->\s*(?:\d{1,2}:)?\d{2}:\d{2}[.,]\d{3}/.test(ln)) {
      continue;
    }
    const cleaned = ln
      .replace(/<\d{2}:\d{2}:\d{2}\.\d{3}>/g, '')
      .replace(/<\/?[A-Za-z0-9_.-]+(?:\s[^>]*)?>/g, '')
      .replace(/&nbsp;/gi, ' ')
      .replace(/&amp;/gi, '&')
      .replace(/&lt;/gi, '<')
      .replace(/&gt;/gi, '>')
      .replace(/&#39;/g, "'")
      .replace(/&quot;/g, '"')
      .replace(/\s+/g, ' ')
      .trim();
    if (!cleaned || cleaned === prevLine) continue;
    // Rolling YouTube auto-captions frequently emit prefix-extended lines ("hello", "hello world")
    if (prevLine && cleaned.startsWith(prevLine) && out.length > 0) {
      out[out.length - 1] = cleaned;
    } else {
      out.push(cleaned);
    }
    prevLine = cleaned;
  }

  const joined = out.join(' ').replace(/\s+/g, ' ').trim();
  if (joined.length <= maxChars) return joined;
  const half = Math.floor((maxChars - 64) / 2);
  return `${joined.slice(0, half)} … [transcript middle truncated] … ${joined.slice(-half)}`;
}

function detectYtDlpRunner() {
  const direct = spawnSync('yt-dlp', ['--version'], {
    encoding: 'utf8',
    timeout: 4000,
    windowsHide: true,
  });
  if (!direct.error && direct.status === 0) {
    return { cmd: 'yt-dlp', prefixArgs: [] };
  }
  for (const py of process.platform === 'win32' ? ['python', 'py', 'python3'] : ['python3', 'python']) {
    const res = spawnSync(py, ['-m', 'yt_dlp', '--version'], {
      encoding: 'utf8',
      timeout: 4000,
      windowsHide: true,
    });
    if (!res.error && res.status === 0) {
      return { cmd: py, prefixArgs: ['-m', 'yt_dlp'] };
    }
  }
  return null;
}

function hasFfmpegBinary() {
  const res = spawnSync('ffmpeg', ['-version'], {
    encoding: 'utf8',
    timeout: 4000,
    windowsHide: true,
  });
  return !res.error && res.status === 0;
}

// Default process-level LRU cache (max 4 resolved YouTube videos) wiped on session teardown.
const DEFAULT_YOUTUBE_MEDIA_CACHE = new Map();

export function clearResolvedYouTubeCache(cache = DEFAULT_YOUTUBE_MEDIA_CACHE) {
  cache?.clear?.();
}

/**
 * Resolve a YouTube URL into an inline MP4 stream + screened caption transcript for
 * vision+video models without native Google YouTube URL resolution (e.g. `Muse-Glimmer-1.5-30B`
 * on E2EE Modal or local vLLM).
 *
 * Runs locally on the operator host (avoiding datacenter IP bot blocks and keeping Modal GPU
 * containers 100% airgapped `HF_HUB_OFFLINE=1`), caches per YouTube video ID across turns,
 * and strips audio / downsamples to 360p 1fps via `ffmpeg` if the raw stream exceeds `maxBytes`.
 *
 * @param {string} url
 * @param {{
 *   cache?: Map<string, object>,
 *   maxBytes?: number,
 *   timeoutMs?: number,
 *   sanitizer?: { scrub: (s: string) => string, hydrate?: (s: string, opts?: object) => string } | null,
 *   customResolver?: ((url: string, ctx: { videoId: string, workDir: string }) => Promise<object>) | null,
 *   signal?: AbortSignal,
 * }} [opts]
 */
export async function resolveYouTubeForMultimodal(url, opts = {}) {
  const {
    cache = DEFAULT_YOUTUBE_MEDIA_CACHE,
    maxBytes = MAX_VIDEO_BYTES,
    timeoutMs = 180_000,
    sanitizer = null,
    customResolver = null,
    signal,
  } = opts;

  const hydratedUrl =
    sanitizer && typeof sanitizer.hydrate === 'function'
      ? sanitizer.hydrate(String(url || '').trim(), { includeVault: false })
      : String(url || '').trim();

  const videoId = extractYouTubeVideoId(hydratedUrl);
  if (!videoId) {
    throw new Error(`Cannot resolve non-YouTube URL for multimodal video input: "${url}"`);
  }

  if (cache && cache.has(videoId)) {
    const hit = cache.get(videoId);
    const captionText = hit.rawCaptionBlock
      ? sanitizer
        ? sanitizer.scrub(hit.rawCaptionBlock)
        : hit.rawCaptionBlock
      : '';
    return { ...hit, captionText };
  }

  const workDir = fs.mkdtempSync(path.join(os.tmpdir(), 'bf-yt-'));
  try {
    let resolvedRaw;
    if (typeof customResolver === 'function') {
      resolvedRaw = await customResolver(hydratedUrl, { videoId, workDir });
    } else {
      const runner = detectYtDlpRunner();
      if (!runner) {
        const installHint =
          process.platform === 'win32'
            ? '`winget install yt-dlp.yt-dlp` or `pip install yt-dlp`'
            : process.platform === 'darwin'
              ? '`brew install yt-dlp` or `pip install yt-dlp`'
              : '`pip install yt-dlp` or `apt install yt-dlp`';
        throw new Error(
          `Resolving YouTube video (${videoId}) for non-Gemini multimodal model requires \`yt-dlp\` on your local PATH (${installHint}). ` +
            `Gemini models fetch YouTube URLs server-side, while E2EE Modal / vLLM models receive locally resolved MP4 frames + captions.`,
        );
      }

      const outTpl = path.join(workDir, 'clip.%(ext)s');
      // Prefer H.264 (`vcodec^=avc1`) MP4 streams first: YouTube's unconstrained `best[ext=mp4]`
      // frequently selects AV1 (`av01`), which `opencv-python-headless` (`cv2.VideoCapture`) inside
      // slim Linux GPU containers cannot decode without system `libdav1d`/`ffmpeg`.
      const ytFormatSelector = [
        'best[ext=mp4][vcodec^=avc1][height<=480][filesize<18M]',
        'best[ext=mp4][vcodec^=avc1][height<=360][filesize<18M]',
        'bestvideo[ext=mp4][vcodec^=avc1][height<=480][filesize<18M]',
        'best[ext=mp4][vcodec^=avc1][height<=480]',
        'best[ext=mp4][height<=480][filesize<18M]',
        'best[ext=mp4][height<=360][filesize<18M]',
        'bestvideo[ext=mp4][height<=480][filesize<18M]',
        'best[ext=mp4][height<=480]',
        'best[height<=480]',
        'best',
      ].join('/');
      const ytArgs = [
        ...runner.prefixArgs,
        '--no-playlist',
        '--no-warnings',
        '--no-progress',
        '-f',
        ytFormatSelector,
        '--write-subs',
        '--write-auto-subs',
        '--sub-langs',
        'en.*,en',
        '--sub-format',
        'vtt',
        '--print-json',
        '-o',
        outTpl,
        '--',
        hydratedUrl,
      ];

      const { stdout } = await execFileAsync(runner.cmd, ytArgs, {
        timeout: timeoutMs,
        maxBuffer: 16 * 1024 * 1024,
        windowsHide: true,
        signal,
      });

      let meta = {};
      const firstBrace = (stdout || '').indexOf('{');
      if (firstBrace !== -1) {
        const firstLine = stdout.slice(firstBrace).split(/\r?\n/)[0];
        try {
          meta = JSON.parse(firstLine);
        } catch {
          meta = {};
        }
      }

      const files = fs.readdirSync(workDir);
      const vidFileName = files.find((f) => /\.(?:mp4|webm|mkv|mov)$/i.test(f));
      if (!vidFileName) {
        throw new Error(`yt-dlp finished without producing a video file for ${videoId}`);
      }
      let finalVideoPath = path.join(workDir, vidFileName);
      let finalMime = VIDEO_MEDIA_TYPES[path.extname(vidFileName).toLowerCase()] || 'video/mp4';
      let stat = fs.statSync(finalVideoPath);
      const rawVcodec = String(meta.vcodec || '').trim().toLowerCase();
      const needsAvcTranscode =
        stat.size > maxBytes ||
        !['.mp4', '.webm'].includes(path.extname(vidFileName).toLowerCase()) ||
        rawVcodec.startsWith('av01') ||
        (path.extname(vidFileName).toLowerCase() === '.webm' && Boolean(rawVcodec));

      // Downsample/transcode via ffmpeg if oversized, AV1/WebM-encoded, or in a non-MP4 container (strips audio
      // with `-an` since Muse Glimmer 1.5 has a vision-only perception encoder, fitting 30+ min @ 360p 1fps under 16 MB).
      if (needsAvcTranscode && hasFfmpegBinary()) {
        const compactMp4 = path.join(workDir, 'compact.mp4');
        await execFileAsync(
          'ffmpeg',
          [
            '-y',
            '-i',
            finalVideoPath,
            '-vf',
            'scale=-2:360,fps=1',
            '-an',
            '-c:v',
            'libx264',
            '-preset',
            'ultrafast',
            '-crf',
            '30',
            '-movflags',
            '+faststart',
            '-fs',
            String(Math.max(1024 * 1024, maxBytes - 1024 * 1024)),
            compactMp4,
          ],
          { timeout: timeoutMs, windowsHide: true, signal },
        );
        if (fs.existsSync(compactMp4)) {
          finalVideoPath = compactMp4;
          finalMime = 'video/mp4';
          stat = fs.statSync(finalVideoPath);
        }
      }

      if (stat.size > maxBytes) {
        throw new Error(
          `YouTube video ${videoId} downloaded at ${(stat.size / 1024 / 1024).toFixed(1)}MB, exceeding the ${(maxBytes / 1024 / 1024).toFixed(0)}MB inline E2EE video cap (install \`ffmpeg\` for automatic 360p/1fps downsampling).`,
        );
      }

      const vttName = files.find((f) => /\.vtt$/i.test(f));
      const rawVtt = vttName ? fs.readFileSync(path.join(workDir, vttName), 'utf8') : '';
      const transcript = parseWebVttTranscript(rawVtt);

      resolvedRaw = {
        mediaType: finalMime,
        data: fs.readFileSync(finalVideoPath).toString('base64'),
        bytes: stat.size,
        title: String(meta.title || '').trim(),
        durationSec: Number(meta.duration) || 0,
        transcript,
      };
    }

    const screenedTitle = resolvedRaw.title
      ? screenUntrustedInput(resolvedRaw.title, { source: 'youtube-title' }).sanitizedText
      : '';
    const screenedTranscript = resolvedRaw.transcript
      ? screenUntrustedInput(resolvedRaw.transcript, { source: 'youtube-captions' }).sanitizedText
      : '';

    const metaLines = [];
    if (screenedTitle) metaLines.push(`Title: ${screenedTitle}`);
    if (resolvedRaw.durationSec > 0) {
      const m = Math.floor(resolvedRaw.durationSec / 60);
      const s = Math.round(resolvedRaw.durationSec % 60);
      metaLines.push(`Duration: ${m}m${String(s).padStart(2, '0')}s`);
    }
    if (screenedTranscript) {
      metaLines.push(`Captions/Audio Transcript (screened): ${screenedTranscript}`);
    }
    const rawCaptionBlock = metaLines.length
      ? `[YouTube Video Metadata & Captions (${videoId})]\n${metaLines.join('\n')}`
      : '';

    const entry = {
      videoId,
      mediaType: resolvedRaw.mediaType || 'video/mp4',
      data: resolvedRaw.data,
      bytes: Number(resolvedRaw.bytes) || Buffer.from(resolvedRaw.data || '', 'base64').length,
      title: screenedTitle,
      durationSec: Number(resolvedRaw.durationSec) || 0,
      rawCaptionBlock,
    };

    if (cache) {
      if (cache.size >= 4) {
        const oldest = cache.keys().next().value;
        if (oldest !== undefined) cache.delete(oldest);
      }
      cache.set(videoId, entry);
    }

    const captionText = rawCaptionBlock
      ? sanitizer
        ? sanitizer.scrub(rawCaptionBlock)
        : rawCaptionBlock
      : '';

    return { ...entry, captionText };
  } finally {
    try {
      fs.rmSync(workDir, { recursive: true, force: true });
    } catch {
      /* ignore */
    }
  }
}

/**
 * Inspect whether a `messages` array contains any multimodal image or video blocks.
 */
export function inspectMessageModalities(messages = []) {
  let hasImages = false;
  let hasVideos = false;
  let hasYouTube = false;
  for (const m of messages || []) {
    if (!m || !Array.isArray(m.content)) continue;
    for (const p of m.content) {
      if (!p || typeof p !== 'object') continue;
      if (p.type === 'image' || p.type === 'image_url' || p.type === 'input_image') {
        hasImages = true;
      } else if (p.type === 'video' || p.type === 'video_url' || p.type === 'input_video') {
        hasVideos = true;
        if (p.uri || p.kind === 'youtube') hasYouTube = true;
      }
    }
  }
  return { hasImages, hasVideos, hasYouTube, isMultimodal: hasImages || hasVideos };
}