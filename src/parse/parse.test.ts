import { describe, expect, it } from 'vitest';

import { extractJson, scanJsonValue } from './index.js';

// Ported verbatim from the Go table (parse_test.go TestExtractJSON) — every
// form observed in practice. Count must not shrink below the original's.
describe('extractJson', () => {
  const good: Array<[string, string, string]> = [
    ['bare object', `{"a":1}`, `{"a":1}`],
    ['bare array', `[1,2]`, `[1,2]`],
    ['fence with language', '```json\n{"a":1}\n```', `{"a":1}`],
    ['fence without language', '```\n{"a":1}\n```', `{"a":1}`],
    // The cxs implementation only stripped fences when the split produced
    // >=3 lines, so this shape leaked trailing backticks and failed.
    ['single-line fence', '```{"a":1}```', `{"a":1}`],
    ['preamble before the value', `Вот ответ: {"a":1}`, `{"a":1}`],
    // Handing everything after the first brace to the JSON parser — what the
    // old implementation did — fails here.
    ['trailing prose', `{"a":1}` + '\nи ещё пояснение', `{"a":1}`],
    ['bracket in the preamble', `Смотри: [1,2] вот`, `[1,2]`],
    // The decisive case: the FIRST bracket does not begin valid JSON.
    // Stopping there loses the real value.
    ['invalid bracket before the real value', `см. [черновик], ответ {"a":1}`, `{"a":1}`],
    // Why the boundary must come from a real tokenizer rather than bracket
    // counting.
    ['brace inside a string', `{"a":"}"}`, `{"a":"}"}`],
    ['two values, first wins', `{"a":1} {"b":2}`, `{"a":1}`],
    [
      'nested structures inside a fence',
      '```json\n' + `{"outer":{"inner":[1,{"deep":"}"}]}}` + '\n```',
      `{"outer":{"inner":[1,{"deep":"}"}]}}`,
    ],
    // Beyond the Go table (external review W3): the bracket opens a candidate
    // that is NEVER closed and whose contents are not JSON. An illegal
    // character inside a candidate means "not a value here — keep scanning",
    // not "the answer was cut off".
    ['unclosed decoy bracket before the real value', `см. [черновик, ответ {"a":1}`, `{"a":1}`],
  ];
  it.each(good)('%s', (_name, input, want) => {
    expect(extractJson(input)).toBe(want);
  });

  const bad: Array<[string, string]> = [
    ['no JSON at all', `совсем никакого json`],
    ['empty input', ``],
    ['unterminated object', `{"a":`],
    ['brackets but never valid', `[[[[`],
  ];
  it.each(bad)('rejects %s', (_name, input) => {
    expect(() => extractJson(input)).toThrow();
  });

  // A model that hits maxTokens returns truncated JSON. Extraction must fail
  // rather than hand a partial value to the caller.
  it('rejects a truncated response', () => {
    expect(() => extractJson(`{"intent":"он пошёл в магазин","target":[{"hanzi":"我"`)).toThrow(
      /cut off/,
    );
  });

  // A truncated answer must be reported as truncated, not silently reduced
  // to whichever nested object happens to be complete.
  it('does not reduce a truncated outer value to a complete inner one', () => {
    expect(() => extractJson(`{"outer":"x","inner":{"b":1}`)).toThrow(/incomplete/);
  });

  it('names its operation on failure', () => {
    expect(() => extractJson('no json here')).toThrow(/extractJson/);
  });
});

// Root restriction: what keeps a bracketed citation in the prose from being
// mistaken for the answer. In Go this came from reflecting on T; here the
// caller passes the roots (run derives them from the response schema).
describe('extractJson with restricted roots', () => {
  it.each([
    [`[1] explanation {"answer":42}`],
    [`См. [2] и [3]. Ответ: {"answer":42}`],
    ['```json\n[0] пояснение\n{"answer":42}\n```'],
  ])('object root ignores bracketed prose: %s', (input) => {
    expect(extractJson(input, '{')).toBe(`{"answer":42}`);
  });

  it('default roots return the first value of either kind', () => {
    expect(extractJson(`[1] explanation {"answer":42}`)).toBe(`[1]`);
  });

  it('an array root is still found when that is what the caller asks for', () => {
    expect(extractJson(`Here you go: [1,2,3] — hope that helps`, '[')).toBe(`[1,2,3]`);
  });
});

// Direct tokenizer coverage (external review): this is net-new code with no
// battle-tested Go counterpart, so the boundary logic is exercised
// independently of the extraction table.
describe('scanJsonValue', () => {
  const complete = (s: string, start = 0) => {
    const r = scanJsonValue(s, start);
    expect(r.kind).toBe('complete');
    return r.kind === 'complete' ? s.slice(start, r.end) : '';
  };

  it('scans numbers in all JSON forms', () => {
    expect(complete('-1.5e+10 rest')).toBe('-1.5e+10');
    expect(complete('0,')).toBe('0');
    expect(complete('42')).toBe('42');
  });

  it('scans literals', () => {
    expect(complete('true, x')).toBe('true');
    expect(complete('false]')).toBe('false');
    expect(complete('null}')).toBe('null');
  });

  it('scans strings with escapes and brackets inside', () => {
    expect(complete('"a\\"}" tail')).toBe('"a\\"}"');
    expect(complete('"скобки {[]} внутри" x')).toBe('"скобки {[]} внутри"');
    expect(complete('"\\u0041bc" x')).toBe('"\\u0041bc"');
  });

  it('scans nested arrays and objects with whitespace', () => {
    expect(complete('[1, [2, {"a": [3]}], 4] tail')).toBe('[1, [2, {"a": [3]}], 4]');
    expect(complete('{ "a" : { "b" : [ ] } } tail')).toBe('{ "a" : { "b" : [ ] } }');
    expect(complete('{}')).toBe('{}');
    expect(complete('[]')).toBe('[]');
  });

  it('reports a legal-but-unfinished prefix as truncated', () => {
    for (const s of ['{"a":', '"abc', 'tru', '[1,', '{"a":{"b":1}', '-']) {
      expect(scanJsonValue(s, 0)).toEqual({ kind: 'truncated' });
    }
  });

  it('reports an illegal character as not-a-value, not truncation', () => {
    for (const s of ['черновик', 'trx', '-x', '[черновик', '{"a" 1}', "{'a':1}"]) {
      expect(scanJsonValue(s, 0)).toEqual({ kind: 'notValue' });
    }
  });

  it('honours the start offset', () => {
    expect(complete('xx{"a":1}yy', 2)).toBe('{"a":1}');
  });
});
