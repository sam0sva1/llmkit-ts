/**
 * Cache identities: the job key (which persisted result belongs to which
 * (model, case) job) and the params fingerprint (which sampling parameters a
 * request actually carried).
 */
import { createHash } from 'node:crypto';

import type { Ref } from '../model/index.js';
import type { Request } from '../provider/index.js';
import type { Case } from './index.js';

/**
 * jobKey is the cache identity of one (model, case) job: two jobs share a
 * persisted result if and only if they share this key.
 *
 * The digest is deliberately not truncated — this is a cache key, not a
 * display label; a collision means one job silently reading another job's
 * paid result.
 *
 * Sampling parameters are deliberately NOT in the key: the library never sees
 * the Request (the project's Run builds it) and the key must exist before the
 * call. They are the project's to declare via suiteFingerprint — the same
 * division that applies to the prompt text itself.
 */
export function jobKey(m: Ref, suiteFingerprint: string, runVersion: string, c: Case): string {
  const order = m.providerOrder ?? [];
  const parts = [
    m.slug,
    // The element count is part of the input, so dropping a provider is
    // distinguishable from renaming one.
    String(order.length),
    ...order,
    suiteFingerprint,
    runVersion,
    c.id(),
    c.fingerprint(),
  ];
  return lengthPrefixedSha256(parts);
}

/**
 * paramsFingerprint digests the sampling parameters a request actually
 * carried. Model and provider order are excluded on purpose: those vary per
 * candidate by design and are already in the job key.
 *
 * NOTE on floats: Go formats with strconv 'g',-1; String(v) in JS is not
 * byte-identical in exotic cases. Digests are therefore per-language — do not
 * share a run directory between the Go and TS harnesses.
 */
export function paramsFingerprint(req: Request): string {
  const parts = [
    'temperature',
    optNumber(req.temperature),
    'max_tokens',
    optNumber(req.maxTokens),
    'allow_fallbacks',
    optBool(req.allowFallbacks),
  ];
  const r = req.reasoning;
  if (r !== undefined) {
    parts.push(
      'reasoning.effort',
      r.effort ?? '',
      'reasoning.max_tokens',
      optNumber(r.maxTokens),
      'reasoning.enabled',
      optBool(r.enabled),
      'reasoning.exclude',
      String(r.exclude ?? false),
    );
  } else {
    parts.push('reasoning', 'unset');
  }
  return lengthPrefixedSha256(parts);
}

/**
 * Length-prefixed, not separator-joined: plain concatenation maps ("ab","c")
 * and ("a","bc") to the same input; a separator byte only moves the problem.
 */
export function lengthPrefixedSha256(parts: string[]): string {
  const h = createHash('sha256');
  for (const p of parts) {
    h.update(String(Buffer.byteLength(p, 'utf8')));
    h.update(':');
    h.update(p, 'utf8');
  }
  return h.digest('hex');
}

function optNumber(v: number | undefined): string {
  return v === undefined ? 'unset' : String(v);
}

function optBool(v: boolean | undefined): string {
  return v === undefined ? 'unset' : String(v);
}

/**
 * maxReadablePart bounds each human-facing segment of a job file name. Two
 * segments plus a 64-character key, separators and ".json" stay well inside
 * the 255-byte filename limit of APFS and ext4.
 */
const MAX_READABLE_PART = 60;

/** jobFileName: readable prefix for eyes, full key for uniqueness. */
export function jobFileName(m: Ref, c: Case, key: string): string {
  return `${sanitizeSegment(m.slug)}__${sanitizeSegment(c.id())}__${key}.json`;
}

/**
 * sanitizeSegment reduces arbitrary text to a conservative filename-safe
 * form. Free to be lossy — the full key next to it carries the uniqueness.
 */
export function sanitizeSegment(s: string): string {
  let out = '';
  for (const ch of s) {
    out += /[a-zA-Z0-9\-_.]/.test(ch) ? ch : '-';
  }
  if (out.length > MAX_READABLE_PART) {
    out = out.slice(0, MAX_READABLE_PART);
  }
  out = out.replace(/^\.+/, '');
  return out === '' ? 'unnamed' : out;
}

/**
 * isSafePathSegment rejects anything that would escape the results directory
 * when used as one path component.
 */
export function isSafePathSegment(v: string): boolean {
  if (v === '' || v === '.' || v === '..' || v.startsWith('.')) {
    return false;
  }
  return !v.includes('/') && !v.includes('\\') && !v.includes('..');
}
