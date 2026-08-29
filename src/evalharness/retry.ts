/**
 * Internal retry/backoff and Usage arithmetic. Not re-exported from the
 * package surface: everything here is harness plumbing, and each name on the
 * public index is a semver commitment.
 */
import type { Usage } from '../provider/index.js';

export function zeroUsage(): Usage {
  return { promptTokens: 0, completionTokens: 0, totalTokens: 0, reasoningTokens: 0 };
}

export function addUsage(total: Usage, one: Usage): void {
  total.promptTokens += one.promptTokens;
  total.completionTokens += one.completionTokens;
  total.totalTokens += one.totalTokens;
  total.reasoningTokens += one.reasoningTokens;
}

/**
 * retry calls fn until it succeeds or attempts (a TOTAL, not retries after
 * the first) is exhausted, backing off between tries: 1s doubling, capped at
 * 30s — the usual failure is rate limiting, and unbounded doubling would
 * stall a long benchmark for minutes on one job.
 */
export async function retry(
  signal: AbortSignal | undefined,
  attempts: number,
  fn: (attempt: number) => Promise<void>,
): Promise<void> {
  let last: Error | undefined;

  for (let attempt = 1; attempt <= attempts; attempt++) {
    if (signal?.aborted) {
      throw withLast(new Error('llmkit/evalharness: cancelled'), last);
    }
    try {
      await fn(attempt);
      return;
    } catch (err) {
      last = err instanceof Error ? err : new Error(String(err));
    }
    if (attempt === attempts) break;
    // Cancelled mid-wait: abandon rather than sleep out the backoff and then
    // spend another call on a signal that is already dead.
    const aborted = await sleepOrAbort(backoffDelay(attempt), signal);
    if (aborted) {
      throw withLast(new Error('llmkit/evalharness: cancelled'), last);
    }
  }
  throw last ?? new Error('llmkit/evalharness: retry exhausted without an error');
}

function withLast(err: Error, last: Error | undefined): Error {
  if (last === undefined) return err;
  return new Error(`${err.message} (last failure: ${last.message})`, { cause: last });
}

export function backoffDelay(attempt: number): number {
  const base = 1000;
  const max = 30_000;
  if (attempt < 1) return base;
  if (attempt > 5) return max; // 1<<5 already exceeds the cap
  const d = base * 2 ** (attempt - 1);
  return d < max ? d : max;
}

function sleepOrAbort(ms: number, signal: AbortSignal | undefined): Promise<boolean> {
  return new Promise((resolve) => {
    if (signal?.aborted) {
      resolve(true);
      return;
    }
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort);
      resolve(false);
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      resolve(true);
    };
    signal?.addEventListener('abort', onAbort, { once: true });
  });
}
