/**
 * The one call sequence: send a request, parse the structured answer into a
 * typed value, optionally retry once against a second model.
 *
 * It exists so that production code, an eval suite, and a benchmark harness
 * all go through the same path. When each of those had its own copy of "call,
 * then decode", prompt tuning stopped reflecting what production actually did
 * — which is the drift this package is meant to make impossible.
 *
 * The Go original's Options.Lenient is deliberately not ported: it existed
 * for consumers migrating off a permissive json.Unmarshal, and no such legacy
 * exists here. Decode strictness is guaranteed by schema.response, which
 * requires strict zod objects.
 */

import { applyRef, type Ref } from '../model/index.js';
import { extractJson } from '../parse/index.js';
import {
  truncated,
  type Provider,
  type Request,
  type Response,
  type ResponseSchema,
} from '../provider/index.js';

/**
 * RunError is how every failure in this package surfaces.
 *
 * `response` is set whenever an answer was actually received — a response
 * that failed to parse was still billed, and callers persist which model
 * answered and what the call cost. Losing it on the error path would make a
 * failed run look free. `usedFallback` reports whether the fallback attempt
 * had been reached when the failure happened.
 */
export class RunError extends Error {
  readonly response?: Response;
  readonly usedFallback: boolean;

  constructor(
    message: string,
    opts: { response?: Response; usedFallback?: boolean; cause?: unknown } = {},
  ) {
    super(message, opts.cause === undefined ? undefined : { cause: opts.cause });
    this.name = 'RunError';
    this.response = opts.response;
    this.usedFallback = opts.usedFallback ?? false;
  }
}

export interface RunOptions {
  /** Cooperative cancellation, passed through to the provider. */
  signal?: AbortSignal;
}

/** The structured context handed to runWithFallback's warn callback. */
export interface FallbackWarnEvent {
  message: string;
  primaryModel: string;
  fallbackModel: string;
  error: unknown;
}

export interface RunWithFallbackOptions extends RunOptions {
  /**
   * warn is called when the primary fails and the fallback is about to be
   * tried. Structured rather than a flat string so the transition is
   * diagnosable, not just audible.
   */
  warn?: (event: FallbackWarnEvent) => void;
}

/**
 * run sends req and decodes the answer via req.responseSchema, rejecting
 * undeclared fields (schema.response builds decoders that do).
 *
 * It resolves to both the decoded value and the raw response: callers persist
 * which model actually answered and what the call cost, and this is the only
 * place holding both at once.
 */
export async function run<T>(
  p: Provider,
  req: Request & { responseSchema: ResponseSchema<T> },
  opts: RunOptions = {},
): Promise<{ value: T; response: Response }> {
  // The explicit annotation collapses the Request & {...} intersection to the
  // typed schema, so decode's return type stays T rather than unknown.
  const schema: ResponseSchema<T> = req.responseSchema;
  // The type demands a schema, but a cast or a plain-JS caller can still omit
  // it — and sending no schema would leave the output unconstrained while
  // every call site still looked correct. Failing here costs nothing; failing
  // there costs a paid call and a confusing parse error.
  if (schema === undefined || schema === null) {
    throw new RunError(
      'llmkit/run: request.responseSchema is missing; build one with schema.response(zodType, name)',
    );
  }

  let response: Response;
  try {
    response = await p.complete(req, { signal: opts.signal });
  } catch (cause) {
    throw new RunError(`llmkit/run: model "${req.model}" failed: ${describe(cause)}`, { cause });
  }
  if (response === undefined || response === null) {
    // A provider resolving to nothing violates the contract, but crashing on
    // it inside a worker loses an entire run's paid results. A named error is
    // recoverable; a crash is not.
    throw new RunError(
      `llmkit/run: provider returned no response and no error for model "${req.model}"`,
    );
  }

  let value: T;
  try {
    const raw = extractJson(response.content, rootsFor(schema));
    value = schema.decode(JSON.parse(raw));
  } catch (cause) {
    // A response cut off at the token limit is never valid JSON, and the
    // parse error alone ("no complete JSON value") sends you looking at the
    // wrong thing. Name the real cause instead. Checked after parsing rather
    // than before, so a response that happens to be complete still succeeds.
    if (truncated(response)) {
      throw new RunError(
        `llmkit/run: model "${req.model}" hit the token limit and the answer is incomplete: ${describe(cause)}`,
        { response, cause },
      );
    }
    throw new RunError(
      `llmkit/run: model "${req.model}" returned an answer that does not fit schema "${schema.name}": ${describe(cause)}`,
      { response, cause },
    );
  }

  return { value, response };
}

/**
 * runWithFallback tries primary and, only if that outright fails, retries
 * once against fallback. It reports which one answered.
 *
 * This is a reliability measure, not a quality one: the common case still
 * costs exactly one call. usedFallback is reported explicitly rather than
 * inferred by comparing response.model against primary.slug — providers
 * answer with a more specific, dated identifier, so that comparison would
 * report a fallback on every normal response.
 */
export async function runWithFallback<T>(
  p: Provider,
  req: Request & { responseSchema: ResponseSchema<T> },
  primary: Ref,
  fallback: Ref,
  opts: RunWithFallbackOptions = {},
): Promise<{ value: T; response: Response; usedFallback: boolean }> {
  let primaryErr: unknown;
  try {
    const result = await run(p, applyRef(primary, req), opts);
    return { ...result, usedFallback: false };
  } catch (cause) {
    primaryErr = cause;
  }

  // A dead caller context dooms the second call too, so spending it buys
  // nothing but latency. Gating on the SIGNAL's state rather than on the
  // error's type is deliberate: an adapter with its own per-attempt timeout
  // can surface an abort-shaped error while the caller's context is still
  // healthy, and that case genuinely deserves the fallback.
  if (opts.signal?.aborted === true) {
    throw new RunError(
      `llmkit/run: primary model "${primary.slug}" failed and the context is done, so the fallback would fail too: ${describe(primaryErr)}`,
      { cause: primaryErr, usedFallback: false },
    );
  }

  opts.warn?.({
    message: 'primary model failed, trying fallback',
    primaryModel: primary.slug,
    fallbackModel: fallback.slug,
    error: primaryErr,
  });

  try {
    const result = await run(p, applyRef(fallback, req), opts);
    return { ...result, usedFallback: true };
  } catch (cause) {
    // The fallback's error is what actually ended the attempt, so it is the
    // one carried as the cause; the primary's is already reported to warn and
    // travels along in the text.
    const response = cause instanceof RunError ? cause.response : undefined;
    throw new RunError(
      `llmkit/run: both models failed (primary "${primary.slug}": ${describe(primaryErr)}): ${describe(cause)}`,
      { cause, response, usedFallback: true },
    );
  }
}

/** rootsFor derives extractJson's root delimiters from the schema's root type. */
function rootsFor(schema: ResponseSchema<unknown>): string {
  const s = schema.schema;
  if (typeof s === 'object' && s !== null) {
    const t = (s as Record<string, unknown>)['type'];
    if (t === 'object') {
      return '{';
    }
    if (t === 'array') {
      return '[';
    }
  }
  // A schema that cannot say which root to expect accepts either — guessing
  // one would silently fail on half the valid inputs.
  return '{[';
}

function describe(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}
