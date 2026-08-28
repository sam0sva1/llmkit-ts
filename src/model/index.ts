/**
 * Describes which model to call and, separately, what it costs.
 *
 * The split into Ref and Priced is deliberate. Calling a model needs its
 * identifier and routing; reporting on a benchmark needs prices and a label.
 * A single combined type would force the call path to carry per-million token
 * rates it has no use for — rates that go stale independently of everything
 * else.
 */

import type { Request, Usage } from '../provider/index.js';

/** Ref identifies a model for the purpose of calling it. */
export interface Ref {
  /** The provider's model identifier, used verbatim. */
  slug: string;

  /**
   * providerOrder pins which upstream backends may serve this model, instead
   * of leaving the choice to the router's defaults. undefined means no
   * pinning.
   */
  providerOrder?: string[];
}

/**
 * applyRef returns req with this model's identity and routing set, leaving
 * every other field untouched.
 *
 * Returning a copy rather than mutating in place is what makes it safe to
 * build one Request and try it against several candidates — which is exactly
 * what runWithFallback does. providerOrder is assigned unconditionally: a ref
 * without routing clears the request's routing rather than inheriting it.
 *
 * The copy is shallow: responseSchema, reasoning and messages are shared with
 * the original. Nothing in this library mutates through them, and callers
 * should not either — treat a Request as read-only once built.
 */
export function applyRef<R extends Request>(ref: Ref, req: R): R {
  // Generic over the request type so a Request carrying a typed
  // responseSchema keeps that type through the copy — run() call sites need
  // no cast. The spread preserves every field of R; only the two identity
  // fields are overwritten, which the cast below states.
  return { ...req, model: ref.slug, providerOrder: ref.providerOrder } as R;
}

/** Priced is a Ref plus the metadata a comparison report needs. */
export interface Priced extends Ref {
  /** A human label for reports, distinct from slug. */
  name?: string;

  /**
   * USD per million tokens. These live here rather than in Ref because they
   * are report data, not call data: a provider can change rates without the
   * model identity changing at all, so code that only calls a model should
   * not have to carry — or trust — them.
   */
  priceInPerM: number;
  priceOutPerM: number;
}

/** cost returns the USD cost of the given token usage at this candidate's rates. */
export function cost(p: Priced, u: Usage): number {
  const perMillion = 1_000_000;
  return (
    (u.promptTokens / perMillion) * p.priceInPerM +
    (u.completionTokens / perMillion) * p.priceOutPerM
  );
}

/**
 * label returns name when set, falling back to slug — report output should
 * never be blank just because a candidate was declared without a friendly
 * name.
 */
export function label(p: Priced): string {
  return p.name !== undefined && p.name !== '' ? p.name : p.slug;
}
