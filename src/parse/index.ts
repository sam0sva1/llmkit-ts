/**
 * Turns an LLM's raw text answer into the JSON it contains.
 *
 * It exists because models do not reliably return bare JSON even under strict
 * structured output: they wrap it in markdown fences, prefix it with a
 * sentence, or append an explanation.
 *
 * Unlike the Go original, decoding into a typed value is not here: the typed
 * decode lives on ResponseSchema.decode (normally a zod parse built by
 * `@sam0sva1/llmkit/schema`), and `run` wires the two together. This package
 * only finds the value's boundary.
 */

export type ScanResult =
  { kind: 'complete'; end: number } | { kind: 'truncated' } | { kind: 'notValue' };

// Control-flow sentinels for the tokenizer. The distinction they carry is the
// whole point of hand-writing it: a legal JSON prefix that ran out of input is
// a truncated answer (stop and say so), while an illegal character means this
// candidate never was a value (keep scanning). Collapsing the two would either
// present a fragment as the whole answer or discard a real answer hiding
// behind a decoy bracket.
const TRUNCATED: unique symbol = Symbol('truncated');
const NOT_VALUE: unique symbol = Symbol('notValue');

/**
 * scanJsonValue reports whether a complete JSON value starts at `start`, and
 * where it ends.
 *
 * The boundary comes from a real tokenizer, not from counting brackets: a
 * brace inside a string literal would defeat counting. Validity of the value's
 * innards (number grammar, escape sequences) is deliberately left to
 * JSON.parse at the call site — the tokenizer answers "where does this value
 * end", and a boundary that JSON.parse then rejects is treated as
 * not-a-value.
 */
export function scanJsonValue(s: string, start: number): ScanResult {
  try {
    return { kind: 'complete', end: parseValue(s, start) };
  } catch (e) {
    if (e === TRUNCATED) {
      return { kind: 'truncated' };
    }
    if (e === NOT_VALUE) {
      return { kind: 'notValue' };
    }
    throw e;
  }
}

function isWs(c: string): boolean {
  return c === ' ' || c === '\t' || c === '\n' || c === '\r';
}

function skipWs(s: string, i: number): number {
  while (i < s.length && isWs(s[i]!)) {
    i++;
  }
  return i;
}

// Each parse* takes the index of the value's first character and returns the
// index just past its last one. EOF mid-value throws TRUNCATED; a character
// that cannot continue the grammar throws NOT_VALUE.
function parseValue(s: string, i: number): number {
  if (i >= s.length) {
    throw TRUNCATED;
  }
  const c = s[i]!;
  if (c === '{') {
    return parseObject(s, i);
  }
  if (c === '[') {
    return parseArray(s, i);
  }
  if (c === '"') {
    return parseString(s, i);
  }
  if (c === '-' || (c >= '0' && c <= '9')) {
    return parseNumber(s, i);
  }
  if (c === 't') {
    return parseLiteral(s, i, 'true');
  }
  if (c === 'f') {
    return parseLiteral(s, i, 'false');
  }
  if (c === 'n') {
    return parseLiteral(s, i, 'null');
  }
  throw NOT_VALUE;
}

function parseObject(s: string, i: number): number {
  i = skipWs(s, i + 1);
  if (i >= s.length) {
    throw TRUNCATED;
  }
  if (s[i] === '}') {
    return i + 1;
  }
  for (;;) {
    if (s[i] !== '"') {
      throw NOT_VALUE;
    }
    i = parseString(s, i);
    i = skipWs(s, i);
    if (i >= s.length) {
      throw TRUNCATED;
    }
    if (s[i] !== ':') {
      throw NOT_VALUE;
    }
    i = skipWs(s, i + 1);
    i = parseValue(s, i);
    i = skipWs(s, i);
    if (i >= s.length) {
      throw TRUNCATED;
    }
    if (s[i] === '}') {
      return i + 1;
    }
    if (s[i] !== ',') {
      throw NOT_VALUE;
    }
    i = skipWs(s, i + 1);
    if (i >= s.length) {
      throw TRUNCATED;
    }
  }
}

function parseArray(s: string, i: number): number {
  i = skipWs(s, i + 1);
  if (i >= s.length) {
    throw TRUNCATED;
  }
  if (s[i] === ']') {
    return i + 1;
  }
  for (;;) {
    i = parseValue(s, i);
    i = skipWs(s, i);
    if (i >= s.length) {
      throw TRUNCATED;
    }
    if (s[i] === ']') {
      return i + 1;
    }
    if (s[i] !== ',') {
      throw NOT_VALUE;
    }
    i = skipWs(s, i + 1);
    if (i >= s.length) {
      throw TRUNCATED;
    }
  }
}

function parseString(s: string, i: number): number {
  // i points at the opening quote.
  i++;
  for (;;) {
    if (i >= s.length) {
      throw TRUNCATED;
    }
    const c = s[i]!;
    if (c === '"') {
      return i + 1;
    }
    if (c === '\\') {
      // Skipping exactly one escaped character is enough for boundary
      // detection: only an unescaped quote can terminate the string, and
      // escape validity is JSON.parse's job.
      i += 2;
      if (i > s.length) {
        throw TRUNCATED;
      }
      continue;
    }
    i++;
  }
}

function parseNumber(s: string, i: number): number {
  if (s[i] === '-') {
    i++;
  }
  if (i >= s.length) {
    throw TRUNCATED;
  }
  const first = s[i]!;
  if (first < '0' || first > '9') {
    throw NOT_VALUE;
  }
  // Greedy over number characters; internal grammar (e.g. "1.2.3") is left to
  // JSON.parse, whose rejection turns this candidate into not-a-value.
  while (i < s.length) {
    const c = s[i]!;
    if ((c >= '0' && c <= '9') || c === '.' || c === 'e' || c === 'E' || c === '+' || c === '-') {
      i++;
      continue;
    }
    break;
  }
  return i;
}

function parseLiteral(s: string, i: number, word: string): number {
  for (let k = 0; k < word.length; k++) {
    if (i + k >= s.length) {
      throw TRUNCATED;
    }
    if (s[i + k] !== word[k]) {
      throw NOT_VALUE;
    }
  }
  return i + word.length;
}

/**
 * stripFences removes a leading ``` (with an optional language tag) and a
 * trailing ```, handling both the multi-line and single-line forms.
 */
function stripFences(s: string): string {
  const fence = '```';
  if (!s.startsWith(fence)) {
    return s;
  }

  s = s.slice(fence.length);

  // A language tag runs to the first newline — but only if that first line
  // carries no JSON itself, which is what distinguishes "```json\n{...}" from
  // the single-line "```{...}```".
  const nl = s.indexOf('\n');
  if (nl !== -1) {
    const first = s.slice(0, nl);
    if (!first.includes('{') && !first.includes('[')) {
      s = s.slice(nl + 1);
    }
  }

  const end = s.lastIndexOf(fence);
  if (end !== -1) {
    s = s.slice(0, end);
  }

  return s.trim();
}

/**
 * extractJson returns the first complete JSON value found in text whose root
 * delimiter is in `roots` ("{", "[", or the default "{[").
 *
 * It strips markdown fences (including the single-line form), skips any
 * preamble, and ignores trailing prose after the value ends.
 *
 * Restricting the root matters more than it looks: returning the first
 * syntactically valid value found anywhere makes `[1] explanation
 * {"answer":42}` yield `[1]` — and that is not a contrived input: one
 * consumer's prompt numbers its tokens as `[0] word(lang)`, so a model
 * echoing that numbering before its answer would silently hand back the
 * citation instead. `run` derives the roots from the response schema's root
 * type.
 *
 * Candidate start positions are tried in order rather than committing to the
 * first one — the first bracket may not begin valid JSON at all, and stopping
 * there would discard the real answer that follows.
 */
export function extractJson(text: string, roots: string = '{['): string {
  const s = stripFences(text.trim());

  for (let i = 0; i < s.length; i++) {
    if (!roots.includes(s[i]!)) {
      continue;
    }

    const scan = scanJsonValue(s, i);

    if (scan.kind === 'complete') {
      const candidate = s.slice(i, scan.end).trim();
      try {
        JSON.parse(candidate);
      } catch {
        // The tokenizer found a boundary but the innards are not valid JSON —
        // this bracket did not begin a value. Keep looking.
        continue;
      }
      return candidate;
    }

    if (scan.kind === 'truncated') {
      // A value that began here and ran out of input is a truncated answer,
      // not a false start. Continuing would descend into it and return some
      // complete inner object — a fragment presented as the whole answer.
      throw new Error(
        `llmkit/parse: extractJson: JSON value starting at index ${i} is incomplete (the answer was cut off)`,
      );
    }

    // notValue: this bracket did not begin a value — keep looking.
  }

  throw new Error('llmkit/parse: extractJson: no complete JSON value found in text');
}
