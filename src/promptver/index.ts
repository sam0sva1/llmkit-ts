/**
 * Derives short, stable version tags for prompts and schemas.
 *
 * The point is traceability: every stored analysis result should say which
 * exact prompt and schema produced it, so a change in output quality can be
 * attributed instead of guessed at. A hand-maintained "v3" constant does not
 * achieve that — it gets forgotten. Hashing the actual text does.
 *
 * `hash` is byte-for-byte compatible with the Go implementation
 * (github.com/sam0sva1/llmkit/promptver): the same prompt text yields the
 * same tag in both languages. `hashJson` is NOT cross-language compatible —
 * key order in the JSON encoding differs between languages — so treat schema
 * tags as per-language artifacts.
 */

import { createHash } from 'node:crypto';

/**
 * SHORT_LEN is how many hex characters a version tag carries.
 *
 * Eight, matching the Go original and the consumer databases that already
 * store tags of that width: a stored "a3f9c1d2" keeps meaning the same prompt.
 */
export const SHORT_LEN = 8;

/**
 * hash derives a version tag from every literal part of a prompt.
 *
 * Pass ALL of them — the main template plus every conditionally-spliced
 * section. The reason is a real bug this replaces: a consumer hashed only its
 * main template, so editing the wording of a clarification section changed
 * what the model saw while the recorded version stayed identical.
 *
 * Parts are length-prefixed before hashing (8-byte big-endian length of the
 * UTF-8 BYTES, then the bytes), so ("ab","c") and ("a","bc") give different
 * results. A plain separator or naive concatenation would collide, which
 * would silently mean "the prompt did not change".
 */
export function hash(...parts: string[]): string {
  const h = createHash('sha256');
  const lenBuf = Buffer.alloc(8);
  for (const p of parts) {
    const body = Buffer.from(p, 'utf8');
    lenBuf.writeBigUInt64BE(BigInt(body.length));
    h.update(lenBuf);
    h.update(body);
  }
  return h.digest('hex').slice(0, SHORT_LEN);
}

/**
 * hashJson derives a version tag from a value's JSON encoding.
 *
 * Used for schemas. It hashes the encoding rather than the in-memory value
 * because the encoding is what reaches the provider: renaming a key changes
 * the schema the model sees.
 *
 * Throws when the value has no JSON representation (undefined, a function, a
 * circular structure) — that is a programming error that should surface at
 * startup, not a runtime condition to handle. There is no separate
 * "must" variant: unlike Go, this function already throws.
 */
export function hashJson(v: unknown): string {
  const encoded = JSON.stringify(v);
  if (encoded === undefined) {
    throw new Error('llmkit/promptver: hashJson: value has no JSON representation');
  }
  return createHash('sha256').update(encoded, 'utf8').digest('hex').slice(0, SHORT_LEN);
}
