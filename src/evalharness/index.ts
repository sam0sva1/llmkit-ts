/**
 * evalharness runs a fixed set of cases against one or more models and
 * reports how they compare.
 *
 * It owns the mechanics that are the same everywhere — resumable persistence,
 * bounded concurrency, retries, the summary report, the judging pass — and
 * owns none of the domain. What a case contains, how a response is scored,
 * what the judge is asked: all of that stays in the project, supplied as
 * functions and type parameters.
 *
 * No database dependency of any kind: persistence is JSON files under
 * resultsDir. TypeScript port of the Go evalharness; the persisted Result
 * JSON shape matches the Go library field-for-field, but run directories are
 * per-language (paramsFingerprint float formatting differs — see
 * fingerprint.ts).
 */
import { join } from 'node:path';

import { cost, label, type Priced, type Ref } from '../model/index.js';
import type { Provider, Request, Response as ProviderResponse, Usage } from '../provider/index.js';
import { configFromEnv, withDefaults, type Config, type ResolvedConfig } from './env.js';
import { isSafePathSegment, jobFileName, jobKey, paramsFingerprint } from './fingerprint.js';
import { runJudge } from './judge.js';
import { renderMarkdown, summarize } from './report.js';
import { Store, writeFileAtomic, REPORT_FILE } from './store.js';

export { configFromEnv, withDefaults, type Config };
export {
  jobKey,
  jobFileName,
  paramsFingerprint,
  sanitizeSegment,
  isSafePathSegment,
} from './fingerprint.js';
export { summarize, sameRef, percentile, resultsForCase, renderMarkdown } from './report.js';
export { verdictKey } from './judge.js';
export { writeFileAtomic, Store, type Manifest, type VerdictRecord } from './store.js';

/**
 * Case is one fixture. Both methods are required rather than optional: an
 * absent fingerprint would silently disable stale-result detection, which is
 * the exact defect this package exists to fix (validate() additionally
 * rejects empty return values).
 */
export interface Case {
  /** A stable identity — readable file names, duplicate rejection. */
  id(): string;
  /**
   * A hash of the case's CONTENT. Editing a fixture must change it, or a
   * resumed run serves the previous content's paid result.
   */
  fingerprint(): string;
}

/** Logger receives progress lines. undefined → discarded. */
export interface Logger {
  logf(message: string): void;
}

const discardLogger: Logger = { logf: () => {} };

/**
 * Result is one case measured against one model. Persisted as JSON; both C
 * and R must survive a JSON round-trip (the project should assert that on its
 * real types).
 */
export interface Result<C extends Case, R> {
  model: Priced;
  case: C;

  /**
   * The parsed answer. Score is recomputed from this on load — which is what
   * lets quality criteria be edited without paying for the calls again.
   * null when the job errored.
   */
  response: R | null;

  /** The provider's unparsed content, kept for audit only. */
  raw: string;

  /**
   * The SUCCESSFUL attempt's latency (or the last one's when the job failed).
   * Deliberately not a total across retries: percentiles answer "how fast
   * does this model answer", and retry waits would make a model that was
   * rate-limited once look permanently slow.
   */
  latencyMs: number;

  /**
   * Totals across EVERY attempt, including failed ones: a call that reached
   * the provider and came back unparseable was still billed.
   */
  usage: Usage;
  costUsd: number;

  /** Total calls this job took. 0 = stored before this field existed. */
  attempts: number;

  /** What score() reported; empty means the response passed. */
  issues: string[];

  /** What observe() reported. Never counts as a failure. */
  observations?: string[];

  /** Set when the call itself failed (as opposed to a low-quality answer). */
  errMsg: string;
}

/** passed: the call succeeded and score found nothing wrong. Observations do not affect it. */
export function passed<C extends Case, R>(r: Result<C, R>): boolean {
  return r.errMsg === '' && r.issues.length === 0;
}

/** What one Run invocation produced. raw must be set whenever the provider answered — it carries the billing. */
export interface RunOutcome<R> {
  parsed?: R;
  raw?: ProviderResponse;
  /** Set (or thrown by Run) when the attempt failed. */
  error?: unknown;
}

export interface JudgeConfig<C extends Case, R> {
  /** Priced, not a bare Ref: judging is a paid pass of its own. */
  model: Priced;
  /** Renders the judging request — domain knowledge, supplied by the project. */
  prompt(c: C, rs: Result<C, R>[]): string;
}

/** Suite is one comparison run: these cases, against these models. */
export interface Suite<C extends Case, R> {
  /** Names the run directory; must be a single safe path segment. */
  name: string;
  cases: C[];
  candidates: Priced[];

  /**
   * MUST be constructed with maxRetries: 0. SDK-level retries multiply with
   * attempts and distort the comparison: a model the SDK quietly retried
   * looks more reliable than it is.
   */
  provider: Provider;

  resultsDir: string;
  config?: Config;

  /** Performs one call. The project owns it because it owns the prompt. */
  run(provider: Provider, c: C, m: Ref, opts: { signal?: AbortSignal }): Promise<RunOutcome<R>>;

  /**
   * What is wrong with a response; empty means it passed. Pure and cheap —
   * recomputed on every load.
   */
  score(c: C, r: R | null): string[];

  /**
   * Findings worth reporting that must not fail the result. Same contract as
   * score. undefined disables it.
   */
  observe?(c: C, r: R | null): string[];

  /** Renders the per-case report section. undefined = summary table only. */
  renderCase?(c: C, rs: Result<C, R>[]): string;

  /** Enables the judging pass. undefined disables it. */
  judge?: JudgeConfig<C, R>;

  /**
   * Hashes everything about the request the library cannot see: the prompt
   * template, the response schema, and every sampling parameter run() sets —
   * temperature, max_tokens, and the reasoning budget (the easiest to forget
   * and the most costly). Change it and cached results are correctly stale.
   */
  suiteFingerprint: string;

  /** The declared version of run()'s logic. Raise by hand when it changes. */
  runVersion: string;
}

export interface ModelSummary {
  model: Priced;
  passed: number;
  failed: number;
  errors: number;
  /** Results carrying ≥1 observation. Overlaps passed/failed on purpose. */
  observed: number;
  /** Results that needed more than one attempt. */
  retried: number;
  totalCost: number;
  p50Latency: number;
  p95Latency: number;
}

export interface Report<C extends Case, R> {
  runId: string;
  summaries: ModelSummary[];
  results: Result<C, R>[];
  verdicts: Record<string, string>;
  /** What the judging pass itself consumed — separate from candidates, but reported. */
  judgeUsage: Usage;
  judgeCostUsd: number;
  markdown: string;
}

/** Thrown by execute() on a fatal failure; carries the partial report — the run already paid for it. */
export class ExecuteError<C extends Case, R> extends Error {
  constructor(
    message: string,
    readonly report: Report<C, R>,
    options?: ErrorOptions,
  ) {
    super(message, options);
    this.name = 'ExecuteError';
  }
}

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
 * validate rejects a suite that cannot produce a trustworthy report — before
 * the first paid call, because two of these mistakes (duplicate case ID,
 * empty fingerprint) would never be discovered at all, just quietly corrupt
 * the result.
 */
export function validate<C extends Case, R>(s: Suite<C, R>): void {
  const required = (field: string, why: string) =>
    new Error(`llmkit/evalharness: Suite.${field} is required — ${why}`);

  if (s.name === '') throw required('name', 'it names the run directory, so runs would collide');
  if (!isSafePathSegment(s.name)) {
    throw new Error(
      `llmkit/evalharness: Suite.name "${s.name}" must be a single safe path segment: it becomes a directory name`,
    );
  }
  if (s.cases.length === 0) throw required('cases', 'there is nothing to run');
  if (s.candidates.length === 0) throw required('candidates', 'there is nothing to compare');
  if (s.provider === undefined || s.provider === null)
    throw required('provider', 'there is nothing to call');
  if (typeof s.run !== 'function')
    throw required('run', 'the library does not know how to call the model for this domain');
  if (typeof s.score !== 'function')
    throw required('score', 'without it every answer would count as passing');
  if (s.resultsDir === '') {
    throw required(
      'resultsDir',
      'results would have nowhere to be persisted, and a killed run would lose every paid call',
    );
  }
  if (s.suiteFingerprint === '') {
    throw required(
      'suiteFingerprint',
      "stale-result detection would be disabled: editing the prompt, schema or sampling parameters would silently reuse the previous version's paid results",
    );
  }
  if (s.runVersion === '')
    throw required('runVersion', 'editing run() would not invalidate cached results');

  if (s.judge !== undefined) {
    if (typeof s.judge.prompt !== 'function') {
      throw required(
        'judge.prompt',
        'the judging prompt is domain knowledge and has to come from the project',
      );
    }
    if (s.judge.model.slug === '') {
      throw required('judge.model.slug', 'there is no model to judge with');
    }
  }

  const seen = new Set<string>();
  s.cases.forEach((c, i) => {
    const id = c.id();
    if (id === '') {
      throw new Error(
        `llmkit/evalharness: cases[${i}].id() is empty; IDs identify result files and detect duplicates`,
      );
    }
    if (c.fingerprint() === '') {
      throw new Error(
        `llmkit/evalharness: cases[${i}] ("${id}") has an empty fingerprint(); editing the fixture would silently reuse the old result`,
      );
    }
    if (seen.has(id)) {
      throw new Error(
        `llmkit/evalharness: duplicate case ID "${id}"; each case needs a unique ID or their results overwrite each other`,
      );
    }
    seen.add(id);
  });

  s.candidates.forEach((m, i) => {
    if (m.slug === '') throw new Error(`llmkit/evalharness: candidates[${i}] has no slug`);
  });
}

/**
 * observingProvider forwards every call and remembers the sampling parameters
 * the first one carried. It observes rather than controls: the project's run
 * is often the same function production uses, and routing the benchmark
 * around it would compare models on an imitation of the production call.
 */
class ObservingProvider implements Provider {
  observed = '';
  mismatch = false;

  constructor(
    private inner: Provider,
    private expected: string,
    public onMismatch: (() => void) | undefined,
  ) {}

  complete(req: Request, opts?: { signal?: AbortSignal }): Promise<ProviderResponse> {
    if (this.observed === '') {
      this.observed = paramsFingerprint(req);
      if (this.expected !== '' && this.observed !== this.expected) {
        this.mismatch = true;
        this.onMismatch?.();
      }
    }
    return this.inner.complete(req, opts);
  }
}

interface Job<C extends Case> {
  model: Priced;
  kase: C;
  file: string;
  index: number;
}

export interface ExecuteOptions {
  log?: Logger;
  signal?: AbortSignal;
}

/**
 * execute runs every case against every candidate and returns the comparison.
 *
 * Results are persisted per job the instant that job completes, so an
 * interrupted run loses nothing: re-running with the same runId reuses what
 * succeeded and retries only what failed. On a fatal failure it throws
 * ExecuteError carrying the partial report.
 */
export async function execute<C extends Case, R>(
  s: Suite<C, R>,
  opts: ExecuteOptions = {},
): Promise<Report<C, R>> {
  const log = opts.log ?? discardLogger;
  validate(s);
  const cfg = withDefaults(s.config ?? {});

  if (cfg.runId !== '' && !isSafePathSegment(cfg.runId)) {
    // runId arrives from the environment — the one value a user can point
    // outside resultsDir.
    throw new Error(`llmkit/evalharness: runId "${cfg.runId}" must be a single safe path segment`);
  }
  const runId = cfg.runId !== '' ? cfg.runId : timestampRunId();

  const st = await Store.create(join(s.resultsDir, `${s.name}_${runId}`));
  const { manifest: stored } = await st.readManifest();
  await st.checkManifest({
    suiteName: s.name,
    suiteFingerprint: s.suiteFingerprint,
    runVersion: s.runVersion,
    observedParams: stored.observedParams,
    createdAt: stored.createdAt,
  });

  const jobs: Job<C>[] = [];
  for (const m of s.candidates) {
    for (const c of s.cases) {
      const key = jobKey(m, s.suiteFingerprint, s.runVersion, c);
      jobs.push({ model: m, kase: c, file: jobFileName(m, c, key), index: jobs.length });
    }
  }

  // Slot per job: concurrent workers write to disjoint elements and the
  // report keeps a deterministic order regardless of completion order.
  const slots: (Result<C, R> | undefined)[] = new Array(jobs.length).fill(undefined);
  const pending: Job<C>[] = [];
  for (const j of jobs) {
    const { found, value } = await st.load(j.file);
    if (!found) {
      pending.push(j);
      continue;
    }
    const storedResult = normalizeStored<C, R>(value);
    if (storedResult.errMsg !== '' && !cfg.skipErrors) {
      pending.push(j);
      continue;
    }
    slots[j.index] = refresh(s, j, storedResult);
  }

  log.logf(
    `${s.name}/${runId}: ${jobs.length} job(s), ${jobs.length - pending.length} reused from disk, ` +
      `${pending.length} to run (concurrency ${cfg.concurrency}, up to ${cfg.attempts} attempt(s) each)`,
  );

  const observer = new ObservingProvider(s.provider, stored.observedParams ?? '', undefined);
  const observed: Suite<C, R> = { ...s, provider: observer };

  const fatal = await dispatch(observed, cfg, st, log, pending, slots, observer, opts.signal);

  const results = slots.filter((r): r is Result<C, R> => r !== undefined);
  const report: Report<C, R> = {
    runId,
    results,
    summaries: summarize(s.candidates, results),
    verdicts: {},
    judgeUsage: zeroUsage(),
    judgeCostUsd: 0,
    markdown: '',
  };

  // The partial report travels with the error: a run killed halfway still
  // paid for what it completed.
  if (fatal !== undefined) {
    throw new ExecuteError(fatal.message, report, { cause: fatal });
  }

  if (observer.mismatch) {
    throw new ExecuteError(
      `llmkit/evalharness: run directory ${st.dir} was built with different sampling parameters ` +
        `(recorded ${short(stored.observedParams ?? '')}, this run sent ${short(observer.observed)}) while ` +
        'suiteFingerprint is unchanged, so its cached results were produced under other settings. Fold ' +
        'temperature, token caps and the reasoning budget into suiteFingerprint, or start a fresh run by unsetting RUN_ID',
      report,
    );
  }
  if (observer.observed !== '' && (stored.observedParams ?? '') === '') {
    try {
      await st.writeManifest({
        suiteName: s.name,
        suiteFingerprint: s.suiteFingerprint,
        runVersion: s.runVersion,
        observedParams: observer.observed,
        createdAt: stored.createdAt,
      });
    } catch (err) {
      log.logf(`could not record the observed sampling parameters: ${String(err)}`);
    }
  }

  if (opts.signal?.aborted) {
    throw new ExecuteError(`llmkit/evalharness: run ${runId} was cancelled`, report);
  }

  if (s.judge !== undefined && !cfg.noJudge) {
    const { verdicts, usage } = await runJudge(s, cfg, st, log, results, opts.signal);
    report.verdicts = verdicts;
    report.judgeUsage = usage;
    report.judgeCostUsd = cost(s.judge.model, usage);
  }

  report.markdown = renderMarkdown(s, report);
  try {
    await writeFileAtomic(join(st.dir, REPORT_FILE), report.markdown);
  } catch (err) {
    // The report is derivable from what is on disk; failing to write it must
    // not discard a run's paid results.
    log.logf(`could not write ${REPORT_FILE}: ${String(err)}`);
  }

  return report;
}

/**
 * normalizeStored zero-fills fields a stored result may lack — the exact
 * tolerance Go gets from json.Unmarshal into a struct. The load-bearing
 * cases: a missing errMsg must not classify a paid cached job as errored
 * (which would silently re-run it at full cost), and a missing usage must
 * not crash the cost recomputation. Everything else refresh() re-derives.
 */
function normalizeStored<C extends Case, R>(value: unknown): Result<C, R> {
  const v = (typeof value === 'object' && value !== null ? value : {}) as Partial<Result<C, R>>;
  return {
    model: v.model as Priced, // overwritten from memory by refresh()
    case: v.case as C, // overwritten from memory by refresh()
    response: v.response ?? null,
    raw: v.raw ?? '',
    latencyMs: v.latencyMs ?? 0,
    usage: v.usage ?? zeroUsage(),
    costUsd: v.costUsd ?? 0,
    attempts: v.attempts ?? 0,
    issues: v.issues ?? [],
    observations: v.observations,
    errMsg: v.errMsg ?? '',
  };
}

/**
 * refresh re-derives everything cheap from a persisted result. Score and
 * pricing are recomputed rather than trusted from disk — editing quality
 * criteria or a price list is free.
 */
function refresh<C extends Case, R>(s: Suite<C, R>, j: Job<C>, stored: Result<C, R>): Result<C, R> {
  const out: Result<C, R> = {
    ...stored,
    case: j.kase,
    model: j.model,
    costUsd: cost(j.model, stored.usage),
  };
  if (out.errMsg === '') {
    out.issues = s.score(j.kase, out.response);
    out.observations = s.observe?.(j.kase, out.response) ?? undefined;
  }
  return out;
}

async function dispatch<C extends Case, R>(
  s: Suite<C, R>,
  cfg: ResolvedConfig,
  st: Store,
  log: Logger,
  pending: Job<C>[],
  slots: (Result<C, R> | undefined)[],
  observer: ObservingProvider,
  signal: AbortSignal | undefined,
): Promise<Error | undefined> {
  if (pending.length === 0) return undefined;

  const runCtl = new AbortController();
  const onOuterAbort = () => runCtl.abort();
  signal?.addEventListener('abort', onOuterAbort, { once: true });
  // One call is enough to know the parameters changed; stopping there beats
  // re-running a whole matrix against results that cannot be compared to it.
  observer.onMismatch = () => runCtl.abort();

  let fatal: Error | undefined;
  let next = 0;

  const worker = async () => {
    for (;;) {
      if (runCtl.signal.aborted) return;
      const j = pending[next++];
      if (j === undefined) return;

      const res = await runJob(s, j.model, j.kase, cfg.attempts, runCtl.signal);

      // Persist BEFORE exposing the slot. A result that exists only in memory
      // is what an earlier incident lost an entire batch of paid calls to.
      try {
        await st.save(j.file, serializeResult(res));
      } catch (err) {
        if (fatal === undefined) {
          fatal = new Error(
            `llmkit/evalharness: cannot persist a result, stopping before spending more: ${(err as Error).message}`,
            { cause: err },
          );
        }
        runCtl.abort();
        return;
      }

      slots[j.index] = res;
      if (res.errMsg !== '') {
        log.logf(`  ${label(j.model)} / ${j.kase.id()}: error: ${res.errMsg}`);
      } else {
        log.logf(
          `  ${label(j.model)} / ${j.kase.id()}: ${res.latencyMs}ms, ${res.issues.length} issue(s)`,
        );
      }
    }
  };

  const workers = Math.min(cfg.concurrency, pending.length);
  await Promise.all(Array.from({ length: workers }, () => worker()));

  signal?.removeEventListener('abort', onOuterAbort);
  return fatal;
}

/** JSON shape parity with the Go library: attempts omitted when 0, observations when empty. */
function serializeResult<C extends Case, R>(r: Result<C, R>): unknown {
  return {
    model: r.model,
    case: r.case,
    response: r.response,
    raw: r.raw,
    latencyMs: r.latencyMs,
    usage: r.usage,
    costUsd: r.costUsd,
    ...(r.attempts > 0 ? { attempts: r.attempts } : {}),
    issues: r.issues,
    ...(r.observations !== undefined && r.observations.length > 0
      ? { observations: r.observations }
      : {}),
    errMsg: r.errMsg,
  };
}

/**
 * runJob performs one (model, case) job, retrying up to attempts times. A
 * failure is recorded in the Result rather than thrown: which models fail is
 * exactly what the report is for.
 */
async function runJob<C extends Case, R>(
  s: Suite<C, R>,
  m: Priced,
  c: C,
  attempts: number,
  signal: AbortSignal,
): Promise<Result<C, R>> {
  const res: Result<C, R> = {
    model: m,
    case: c,
    response: null,
    raw: '',
    latencyMs: 0,
    usage: zeroUsage(),
    costUsd: 0,
    attempts: 0,
    issues: [],
    observations: undefined,
    errMsg: '',
  };

  try {
    await retry(signal, attempts, async (attempt) => {
      res.attempts = attempt;

      const start = Date.now();
      let outcome: RunOutcome<R>;
      try {
        outcome = await s.run(s.provider, c, m, { signal });
      } catch (err) {
        // A throwing run() is billed only if it managed to attach the raw
        // response to the error; the deliberate contract is to RETURN
        // {raw, error} instead of throwing when the provider answered.
        outcome = { error: err };
      }
      res.latencyMs = Date.now() - start;

      // Bill first, judge second: a response that arrived and then failed to
      // parse was still paid for.
      if (outcome.raw !== undefined) {
        addUsage(res.usage, outcome.raw.usage);
        res.costUsd = cost(m, res.usage);
      }
      if (outcome.error !== undefined) {
        throw outcome.error instanceof Error ? outcome.error : new Error(String(outcome.error));
      }

      res.response = outcome.parsed ?? null;
      res.raw = outcome.raw?.content ?? '';
      res.issues = s.score(c, res.response);
      res.observations = s.observe?.(c, res.response) ?? undefined;
    });
  } catch (err) {
    // A partially-filled result would report a passing score for a call that
    // never landed. Usage and costUsd stay: the money was spent regardless.
    res.response = null;
    res.issues = [];
    res.observations = undefined;
    res.raw = '';
    res.errMsg = err instanceof Error ? err.message : String(err);
  }
  return res;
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

function timestampRunId(): string {
  const d = new Date();
  const pad = (n: number) => String(n).padStart(2, '0');
  return (
    `${d.getUTCFullYear()}${pad(d.getUTCMonth() + 1)}${pad(d.getUTCDate())}` +
    `_${pad(d.getUTCHours())}${pad(d.getUTCMinutes())}${pad(d.getUTCSeconds())}`
  );
}

function short(digest: string): string {
  if (digest.length > 12) return digest.slice(0, 12);
  return digest === '' ? 'nothing' : digest;
}
