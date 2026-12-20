/**
 * Stream Idle-Stall Watchdog & Instant Abort Race (`src/providers/watchdog.js`).
 *
 * Prevents half-open SSE / chunked HTTP sockets (common on 150k+ token prompts across
 * `@google/genai`, OpenRouter, NAT gateways, and Modal tunnels) from suspending
 * `for await (const chunk of stream)` indefinitely, and guarantees `Esc` / `actNow()`
 * settles pending SDK `.next()` / connection promises immediately.
 */

export const DEFAULT_FIRST_CHUNK_TIMEOUT_MS = 180_000;
export const DEFAULT_IDLE_CHUNK_TIMEOUT_MS = 180_000;

export function makeAbortError(message = 'Request was aborted.') {
  const err = new Error(message);
  err.name = 'AbortError';
  err.cancelled = true;
  return err;
}

export function makeStallError(ms, sawChunk) {
  const secs = Math.max(1, Math.round(ms / 1000));
  const where = sawChunk
    ? `stream stalled with no data for ${secs}s mid-response`
    : `no response bytes received after ${secs}s`;
  const err = new Error(`stream timeout: ${where}`);
  err.name = 'StreamTimeoutError';
  err.status = 408;
  err.retryable = true;
  return err;
}

export function isTransientStreamError(err) {
  if (!err || err.cancelled || err.name === 'AbortError') return false;
  if (err.retryable || err.status === 408 || err.status === 429 || (err.status >= 500 && err.status <= 599)) {
    return true;
  }
  const msg = String(err.message || err);
  return /stream timeout|terminated|ECONNRESET|ETIMEDOUT|UND_ERR_SOCKET|socket hang up|fetch failed|premature close/i.test(
    msg,
  );
}

/**
 * Race an initial request / stream-open promise against `AbortSignal` (and optional
 * connection timeout) so `Esc`, `Ctrl+C`, and `actNow()` never block on stalled TTFT.
 *
 * @template T
 * @param {Promise<T>|T} promise
 * @param {AbortSignal} [signal]
 * @param {number} [timeoutMs]
 * @returns {Promise<T>}
 */
export function raceWithAbort(promise, signal, timeoutMs = 0) {
  if (!signal && !(timeoutMs > 0)) return Promise.resolve(promise);
  if (signal?.aborted) {
    Promise.resolve(promise).catch(() => {});
    return Promise.reject(makeAbortError());
  }

  let onAbort = null;
  let timer = null;
  const guards = [];

  if (signal) {
    guards.push(
      new Promise((_, reject) => {
        onAbort = () => reject(makeAbortError());
        signal.addEventListener('abort', onAbort, { once: true });
      }),
    );
  }
  if (timeoutMs > 0 && Number.isFinite(timeoutMs)) {
    guards.push(
      new Promise((_, reject) => {
        timer = setTimeout(() => reject(makeStallError(timeoutMs, false)), timeoutMs);
        timer.unref?.();
      }),
    );
  }

  const guarded = Promise.resolve(promise);
  guarded.catch(() => {});

  return Promise.race([guarded, ...guards]).finally(() => {
    if (timer) clearTimeout(timer);
    if (signal && onAbort) signal.removeEventListener('abort', onAbort);
  });
}

/**
 * Wrap an async/sync iterable so neither a half-open TCP stream nor an unresponsive SDK
 * iterator can hang `for await` forever.
 *
 * @template T
 * @param {AsyncIterable<T>|Iterable<T>} iterable
 * @param {{
 *   signal?: AbortSignal,
 *   firstChunkMs?: number,
 *   idleMs?: number,
 * }} [opts]
 * @returns {AsyncGenerator<T>}
 */
export async function* iterateWithIdleTimeout(
  iterable,
  {
    signal,
    firstChunkMs = DEFAULT_FIRST_CHUNK_TIMEOUT_MS,
    idleMs = DEFAULT_IDLE_CHUNK_TIMEOUT_MS,
  } = {},
) {
  if (signal?.aborted) throw makeAbortError();

  const asyncFn = iterable?.[Symbol.asyncIterator];
  const syncFn = iterable?.[Symbol.iterator];
  if (!asyncFn && !syncFn) {
    throw new Error('Provider stream is not iterable');
  }
  const iter = asyncFn ? asyncFn.call(iterable) : syncFn.call(iterable);

  let sawChunk = false;
  const closeIter = () => {
    try {
      const ret = iter.return?.();
      if (ret && typeof ret.catch === 'function') ret.catch(() => {});
    } catch {
      /* ignore teardown errors on dead sockets */
    }
  };

  try {
    for (;;) {
      if (signal?.aborted) {
        closeIter();
        throw makeAbortError();
      }

      const budgetMs = sawChunk ? idleMs : firstChunkMs;
      let timer = null;
      let onAbort = null;

      const nextPromise = Promise.resolve(iter.next());
      nextPromise.catch(() => {});

      const guards = [];
      if (budgetMs > 0 && Number.isFinite(budgetMs)) {
        guards.push(
          new Promise((_, reject) => {
            timer = setTimeout(() => {
              closeIter();
              reject(makeStallError(budgetMs, sawChunk));
            }, budgetMs);
            timer.unref?.();
          }),
        );
      }
      if (signal) {
        guards.push(
          new Promise((_, reject) => {
            onAbort = () => {
              closeIter();
              reject(makeAbortError());
            };
            if (signal.aborted) onAbort();
            else signal.addEventListener('abort', onAbort, { once: true });
          }),
        );
      }

      let step;
      try {
        step = guards.length ? await Promise.race([nextPromise, ...guards]) : await nextPromise;
      } finally {
        if (timer) clearTimeout(timer);
        if (signal && onAbort) signal.removeEventListener('abort', onAbort);
      }

      if (step.done) break;
      sawChunk = true;
      yield step.value;
    }
  } finally {
    closeIter();
  }
}