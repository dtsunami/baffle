/**
 * Anti-`xorl` Credential Leak & Scraper-Target Guard (`src/baffle/leak_guard.js`).
 *
 * Addresses the Dragos / Pivot-to-AI prompt-theft & coding-agent leak findings:
 *   1. Detects live cloud/API credentials (AWS `AKIA`/`ASIA` keys, HuggingFace `hf_*` tokens,
 *      GitHub PATs, OpenAI/Anthropic/OpenRouter/Google/xAI keys, Slack/Stripe/NPM/PyPI tokens,
 *      JWTs, and PEM private keys) BEFORE an agent can hardcode them via `write`/`replace` or
 *      leak them via `git commit` / `git push` (the Together AI `xorl` failure mode).
 *   2. Identifies sensitive/crawlable URLs (`https?://...`) so `SentinelSanitizer` can replace
 *      them with `@sym:URL_*` sentinels before upstream providers or routers can scrape them.
 */

import { isRegisteredBaffleCanaryToken } from './artex_baffle.js';

export const SECRET_PATTERNS = [
  {
    id: 'aws-access-key',
    label: 'AWS Access Key ID',
    re: /\b(?:AKIA|ASIA|ABIA|ACCA)[0-9A-Z]{16}\b/g,
  },
  {
    id: 'hf-token',
    label: 'HuggingFace Access Token',
    re: /\bhf_[A-Za-z0-9]{20,}\b/g,
  },
  {
    id: 'github-pat',
    label: 'GitHub Personal/Fine-Grained Token',
    re: /\b(?:(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{24,}|github_pat_[A-Za-z0-9_]{22,})\b/g,
  },
  {
    id: 'llm-api-key',
    label: 'AI Provider API Key',
    re: /\b(?:sk-or-v1-|sk-ant-|sk-proj-|sk-[A-Za-z0-9]{8,}-|xai-|AIza)[A-Za-z0-9_-]{16,}\b/g,
  },
  {
    id: 'openai-legacy-key',
    label: 'OpenAI/Bearer Secret Key',
    re: /\bsk-[A-Za-z0-9]{32,}\b/g,
  },
  {
    id: 'saas-service-token',
    label: 'Cloud/SaaS Service Token (Slack/Stripe/NPM/PyPI/SendGrid)',
    re: /\b(?:xox[baprs]-[A-Za-z0-9-]{12,}|(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,}|npm_[A-Za-z0-9]{24,}|pypi-[A-Za-z0-9_-]{24,}|SG\.[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,})\b/g,
  },
  {
    id: 'jwt-bearer',
    label: 'Signed JWT Token',
    re: /\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b/g,
  },
  {
    id: 'pem-private-key',
    label: 'PEM Private Key Block',
    re: /-----BEGIN (?:RSA |EC |OPENSSH |DSA |ENCRYPTED )?PRIVATE KEY-----[\s\S]{16,}?-----END (?:RSA |EC |OPENSSH |DSA |ENCRYPTED )?PRIVATE KEY-----/g,
  },
  {
    id: 'aws-secret-assignment',
    label: 'Assigned Cloud Secret Key',
    re: /\b(?:AWS_SECRET_ACCESS_KEY|SECRET_ACCESS_KEY|HF_TOKEN|BAFFLE_HF_TOKEN)\s*[:=]\s*['"]?([A-Za-z0-9/+=_-]{28,})['"]?/g,
  },
];

/**
 * Loopback hosts that cannot be reached by external AI provider web scrapers.
 */
const LOOPBACK_HOSTS = new Set(['localhost', '127.0.0.1', '0.0.0.0', '[::1]', 'baffle.local']);

/**
 * Scan text for un-vaulted raw credentials (excluding `@vault:*` and `@sym:*` sentinels and
 * obvious placeholder examples like `AKIAIOSFODNN7EXAMPLE`).
 *
 * @param {string} text
 * @returns {{ clean: boolean, findings: { id: string, label: string, preview: string }[] }}
 */
export function scanForRawSecrets(text) {
  if (typeof text !== 'string' || !text) return { clean: true, findings: [] };

  const findings = [];
  for (const pat of SECRET_PATTERNS) {
    const re = new RegExp(pat.re.source, pat.re.flags);
    let m;
    while ((m = re.exec(text)) !== null) {
      const hit = m[0];
      // Ignore official AWS documentation example placeholder key or Baffle's own registered honey-canaries
      if (
        hit === 'AKIAIOSFODNN7EXAMPLE' ||
        hit.includes('EXAMPLE') ||
        isRegisteredBaffleCanaryToken(hit) ||
        (m[1] && isRegisteredBaffleCanaryToken(m[1]))
      ) {
        continue;
      }
      const preview =
        hit.length > 14 ? `${hit.slice(0, 7)}…${hit.slice(-4)}` : `${hit.slice(0, 4)}…`;
      findings.push({ id: pat.id, label: pat.label, preview });
    }
  }

  return { clean: findings.length === 0, findings };
}

/**
 * Determine whether a URL in outbound prompt context could be scraped/crawled by an upstream
 * AI provider or router (as documented in Dragos's MiniMax & US search-endpoint findings).
 *
 * Loopback URLs (`http://127.0.0.1:...`) are ignored so local dev logs stay readable; all
 * external/private/presigned/webhook URLs are flagged for `@sym:URL_*` sentinelization!
 *
 * @param {string} rawUrl
 * @returns {boolean}
 */
export function isScrapeableExternalUrl(rawUrl) {
  try {
    const u = new URL(rawUrl);
    if (u.protocol !== 'http:' && u.protocol !== 'https:') return false;
    const host = u.hostname.toLowerCase();
    if (LOOPBACK_HOSTS.has(host)) return false;
    return true;
  } catch {
    return false;
  }
}

/**
 * Check if a shell command performs a git commit/push or remote upload where accidental
 * credential staging (`xorl`-class bug) is catastrophic.
 */
export function isRepoPublishCommand(cmd) {
  const s = String(cmd || '');
  return /\b(?:git\s+(?:commit|push)|gh\s+(?:pr\s+create|gist\s+create|release\s+create)|npm\s+publish)\b/i.test(
    s,
  );
}