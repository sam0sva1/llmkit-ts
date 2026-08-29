/**
 * Config and its environment reader.
 *
 * Defaults from experience: Concurrency=2 (higher trips per-provider rate
 * limiting, and a rate-limited call looks like a model failure in the
 * report), Attempts=3 (a TOTAL, not retries-after-the-first — the two
 * readings differ by a factor multiplied by a paid API call).
 */

const DEFAULT_CONCURRENCY = 2;
const DEFAULT_ATTEMPTS = 3;
const DEFAULT_ENV_PREFIX = 'BENCHMARK';

export interface Config {
  /** Skips the cross-model judging pass. The judge is on by default. */
  noJudge?: boolean;
  /** Caps simultaneous in-flight calls. undefined/0 means the default (2). */
  concurrency?: number;
  /**
   * Resumes an existing results directory: completed jobs are skipped,
   * previously-errored ones retried. Empty starts a fresh run.
   */
  runId?: string;
  /** Re-aggregates from disk without retrying jobs that previously errored. */
  skipErrors?: boolean;
  /** TOTAL tries per job; 1 means call once. undefined/0 means the default (3). */
  attempts?: number;
}

export interface ResolvedConfig {
  noJudge: boolean;
  concurrency: number;
  runId: string;
  skipErrors: boolean;
  attempts: number;
}

/** withDefaults makes {} a usable value rather than a suite that deadlocks on zero workers. */
export function withDefaults(c: Config): ResolvedConfig {
  return {
    noJudge: c.noJudge ?? false,
    concurrency:
      c.concurrency !== undefined && c.concurrency > 0 ? c.concurrency : DEFAULT_CONCURRENCY,
    runId: c.runId ?? '',
    skipErrors: c.skipErrors ?? false,
    attempts: c.attempts !== undefined && c.attempts > 0 ? c.attempts : DEFAULT_ATTEMPTS,
  };
}

/**
 * configFromEnv reads <prefix>_NO_JUDGE, _CONCURRENCY, _RUN_ID, _SKIP_ERRORS,
 * _ATTEMPTS. Empty prefix means "BENCHMARK". A malformed value is an error
 * rather than a silent fallback: someone who writes NO_JUDGE=yes expecting to
 * skip the judge would otherwise be billed for every judge call.
 */
export function configFromEnv(
  prefix = '',
  env: Record<string, string | undefined> = process.env,
): Config {
  const p = prefix === '' ? DEFAULT_ENV_PREFIX : prefix;

  const cfg: Config = { ...withDefaults({}) };

  const noJudge = envBool(env, `${p}_NO_JUDGE`);
  if (noJudge !== undefined) cfg.noJudge = noJudge;

  const skipErrors = envBool(env, `${p}_SKIP_ERRORS`);
  if (skipErrors !== undefined) cfg.skipErrors = skipErrors;

  const concurrency = envPositiveInt(env, `${p}_CONCURRENCY`);
  if (concurrency !== undefined) cfg.concurrency = concurrency;

  const attempts = envPositiveInt(env, `${p}_ATTEMPTS`);
  if (attempts !== undefined) cfg.attempts = attempts;

  cfg.runId = env[`${p}_RUN_ID`] ?? '';
  return cfg;
}

function envBool(env: Record<string, string | undefined>, key: string): boolean | undefined {
  const raw = env[key];
  if (raw === undefined || raw === '') return undefined;
  // The full strconv.ParseBool vocabulary — this env contract mirrors Go's.
  if (['1', 't', 'T', 'true', 'True', 'TRUE'].includes(raw)) return true;
  if (['0', 'f', 'F', 'false', 'False', 'FALSE'].includes(raw)) return false;
  throw new Error(`llmkit/evalharness: ${key}="${raw}" is not a boolean (use 1/0, true/false)`);
}

function envPositiveInt(env: Record<string, string | undefined>, key: string): number | undefined {
  const raw = env[key];
  if (raw === undefined || raw === '') return undefined;
  // Decimal digits only, like Go's strconv.Atoi: Number() would quietly
  // accept '1e2', '0x10', ' 5' — malformed values must be loud, not lucky.
  if (!/^[+-]?\d+$/.test(raw)) {
    throw new Error(`llmkit/evalharness: ${key}="${raw}" is not an integer`);
  }
  const v = Number(raw);
  if (v < 1) {
    // An explicit 0 is not a request for the default: zero workers never
    // finishes and zero attempts never calls; guessing an intent would hide
    // the mistake.
    throw new Error(`llmkit/evalharness: ${key}=${v} must be at least 1`);
  }
  return v;
}
