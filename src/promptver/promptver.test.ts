import { describe, expect, it } from 'vitest';

import { SHORT_LEN, hash, hashJson } from './index.js';

describe('hash', () => {
  it('is SHORT_LEN hex characters', () => {
    expect(SHORT_LEN).toBe(8);
    expect(hash('anything')).toMatch(/^[0-9a-f]{8}$/);
  });

  it('is sensitive to every part', () => {
    const base = hash('шаблон', 'подсказка');
    expect(hash('шаблон изменён', 'подсказка')).not.toBe(base);
    expect(hash('шаблон', 'подсказка изменена')).not.toBe(base);
  });

  it('is sensitive to part order', () => {
    expect(hash('a', 'b')).not.toBe(hash('b', 'a'));
  });

  it('length-prefixes parts, so ("ab","c") differs from ("a","bc")', () => {
    expect(hash('ab', 'c')).not.toBe(hash('a', 'bc'));
  });

  // Byte-for-byte parity with the Go implementation: the SAME prompt text must
  // produce the SAME stored version tag in both languages, or a service
  // migrating between them would see every historical tag change meaning.
  // Reference values generated from llmkit-go promptver.Hash on 2026-08-29.
  it.each([
    [['ab', 'c'], '601d5476'],
    [['a', 'bc'], '3fafa1cf'],
    // Non-ASCII is the trap: the length prefix covers BYTES of UTF-8, not
    // UTF-16 code units — "привет" is 6 characters but 12 bytes.
    [['привет'], '2037f5f8'],
    [[''], 'af5570f5'],
    [[], 'e3b0c442'],
    [['шаблон', 'подсказка', ''], 'a2e094c7'],
  ] as Array<[string[], string]>)('matches the Go digest for %j', (parts, want) => {
    expect(hash(...parts)).toBe(want);
  });
});

describe('hashJson', () => {
  it('changes when a key is renamed', () => {
    expect(hashJson({ a: 1 })).not.toBe(hashJson({ b: 1 }));
  });

  it('is SHORT_LEN hex characters', () => {
    expect(hashJson({ a: 1 })).toMatch(/^[0-9a-f]{8}$/);
  });

  // JSON.stringify(undefined) returns undefined instead of throwing; without
  // an explicit check the digest would be a confusing TypeError deep inside.
  it('rejects values JSON cannot represent', () => {
    expect(() => hashJson(undefined)).toThrow(/hashJson/);
    expect(() => hashJson(() => 1)).toThrow(/hashJson/);
  });

  it('throws on circular values', () => {
    const v: Record<string, unknown> = {};
    v.self = v;
    expect(() => hashJson(v)).toThrow();
  });
});
