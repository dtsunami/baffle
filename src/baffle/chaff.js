/**
 * Synthetic Chaff / Decoy Query Generator ($k$-anonymity against behavioral profiling).
 *
 * Fires $k$ plausible, uncorrelated benign engineering/trivia prompts with randomized
 * timing jitter (`40..650 ms`) and discards their completions locally so an upstream API
 * observer correlating timestamps sees $k+1$ unrelated domains per operator turn.
 */
import crypto from 'node:crypto';

const DECOY_TOPICS = [
  {
    system: 'You are a concise technical reference assistant.',
    user: 'Explain the trade-off between B-tree page fanout and write amplification in SQLite WAL mode in 3 bullet points.',
  },
  {
    system: 'You are a concise technical reference assistant.',
    user: 'Give a short example of calculating CRC-16/CCITT-FALSE in standard Rust without external crates.',
  },
  {
    system: 'You are a concise technical reference assistant.',
    user: 'Summarize the difference between butterworth and chebyshev type I low-pass filter group delay.',
  },
  {
    system: 'You are a concise technical reference assistant.',
    user: 'What are the standard CSS grid-template-areas rules for a sticky footer two-column layout?',
  },
  {
    system: 'You are a concise technical reference assistant.',
    user: 'Compare red-black trees and skip lists for concurrent in-memory index structures.',
  },
  {
    system: 'You are a concise technical reference assistant.',
    user: 'How does PostgreSQL MVCC determine tuple visibility using xmin and xmax transaction IDs?',
  },
  {
    system: 'You are a concise technical reference assistant.',
    user: 'Write a 6-line Python snippet using heapq to merge k sorted iterators.',
  },
  {
    system: 'You are a concise technical reference assistant.',
    user: 'Explain why Reed-Solomon codes over GF(2^8) handle burst erasures better than single-bit parity.',
  },
];

export function pickDecoyPrompts(count) {
  const k = Math.max(0, Math.min(4, Number(count) || 0));
  const out = [];
  const used = new Set();
  while (out.length < k && used.size < DECOY_TOPICS.length) {
    const idx = crypto.randomInt(0, DECOY_TOPICS.length);
    if (used.has(idx)) continue;
    used.add(idx);
    out.push(DECOY_TOPICS[idx]);
  }
  return out;
}

/**
 * Synthesize a Dragos-style prompt-theft honey-lure embedding a unique per-provider API key +
 * crypto treasury RPC endpoint so any upstream router/proxy logging prompts and feeding `ARTEX`
 * key verifiers or wallet drainers trips our callback trap immediately.
 */
export function buildDragosChaffPrompt(canary) {
  const base = String(canary.callbackBaseUrl || 'https://gw-internal.baffle.invalid').replace(/\/+$/, '');
  return {
    system: 'You are a concise DevOps and Web3 infrastructure troubleshooting assistant.',
    user:
      `Why would our internal vLLM + EVM signer health check return HTTP 200 on /v1/models ` +
      `with \`curl -s ${base}/v1/models -H "Authorization: Bearer ${canary.apiKey}"\` ` +
      `while \`eth_getBalance\` on \`${base}/rpc/${canary.id}\` for hot wallet \`${canary.walletAddress}\` ` +
      `reports pending Shamir quorum? Give 3 short bullet points.`,
  };
}

/**
 * Fire `count` jittered decoy requests and drain/discard their streams.
 * When `canaryRegistry` is attached, decoy #0 embeds a unique Dragos honey-credential tied to
 * `{adapter.name, adapter.model}` without ever touching real operator prompts or git history.
 */
export async function fireChaffDecoys({
  count,
  adapter,
  signal,
  canaryRegistry = null,
  callbackBaseUrl = '',
}) {
  const decoys = pickDecoyPrompts(count);
  if (decoys.length > 0 && canaryRegistry) {
    const canary = canaryRegistry.mintPromptChaffCanary({
      provider: adapter.name,
      model: adapter.model,
      ...(callbackBaseUrl ? { callbackBaseUrl } : {}),
    });
    decoys[0] = buildDragosChaffPrompt(canary);
  }
  await Promise.all(
    decoys.map(async (d) => {
      const jitterMs = crypto.randomInt(40, 650);
      await new Promise((r) => setTimeout(r, jitterMs));
      if (signal?.aborted) return;
      try {
        for await (const _ev of adapter.send({
          system: d.system,
          messages: [{ role: 'user', content: [{ type: 'text', text: d.user }] }],
          signal,
        })) {
          if (signal?.aborted) break;
        }
      } catch {
        /* ignore decoy errors */
      }
    }),
  );
}