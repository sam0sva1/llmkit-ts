import { describe, expect, it } from 'vitest';

import {
  MAX_REASONING_TOKENS,
  imagePart,
  isEmpty,
  strictEnabled,
  system,
  textPart,
  truncated,
  user,
  userText,
  validateReasoning,
  type Part,
  type Reasoning,
  type Response,
} from './index.js';

describe('part constructors', () => {
  it('textPart carries text', () => {
    expect(textPart('hi')).toEqual({ kind: 'text', text: 'hi' });
  });

  it('imagePart carries a URL', () => {
    expect(imagePart('data:image/png;base64,AAAA')).toEqual({
      kind: 'image',
      imageUrl: 'data:image/png;base64,AAAA',
    });
  });

  // Go allows Part{} to exist and catches it via IsZero at the adapter; the
  // constructors here are the only public way to build a Part, so they can be
  // stricter and refuse emptiness outright.
  it('textPart rejects an empty string', () => {
    expect(() => textPart('')).toThrow(/empty/);
  });

  it('imagePart rejects an empty URL', () => {
    expect(() => imagePart('')).toThrow(/empty/);
  });
});

describe('isEmpty', () => {
  it('is false for constructor-built parts', () => {
    expect(isEmpty(textPart('x'))).toBe(false);
    expect(isEmpty(imagePart('u'))).toBe(false);
  });

  // The constructors cannot prevent a cast: adapters must still have one named
  // check for the "neither text nor image" invariant, like Go's Part.IsZero.
  it('is true for a cast-constructed empty part', () => {
    expect(isEmpty({ kind: 'text', text: '' } as Part)).toBe(true);
    expect(isEmpty({ kind: 'image', imageUrl: '' } as Part)).toBe(true);
    expect(isEmpty({} as Part)).toBe(true);
  });
});

describe('message constructors', () => {
  it('system builds a single-text system message', () => {
    expect(system('be careful')).toEqual({
      role: 'system',
      parts: [{ kind: 'text', text: 'be careful' }],
    });
  });

  it('userText builds a single-text user message', () => {
    expect(userText('question')).toEqual({
      role: 'user',
      parts: [{ kind: 'text', text: 'question' }],
    });
  });

  it('user builds a multimodal message from parts', () => {
    expect(user(textPart('what is this?'), imagePart('https://x/i.png'))).toEqual({
      role: 'user',
      parts: [
        { kind: 'text', text: 'what is this?' },
        { kind: 'image', imageUrl: 'https://x/i.png' },
      ],
    });
  });
});

describe('validateReasoning', () => {
  const ok: Array<[string, Reasoning | undefined]> = [
    ['undefined reasoning', undefined],
    ['empty reasoning', {}],
    ['effort alone', { effort: 'minimal' }],
    ['effort none is a level, not absence', { effort: 'none' }],
    ['maxTokens alone', { maxTokens: 1024 }],
    ['enabled true alone', { enabled: true }],
    ['enabled false alone', { enabled: false }],
    ['exclude alone', { exclude: true }],
    ['exclude with effort', { effort: 'high', exclude: true }],
    ['exclude with maxTokens', { maxTokens: 5000, exclude: true }],
    ['exclude with enabled', { enabled: true, exclude: true }],
  ];
  it.each(ok)('accepts %s', (_name, r) => {
    expect(() => validateReasoning(r)).not.toThrow();
  });

  const bad: Array<[string, Reasoning, RegExp]> = [
    ['effort + maxTokens', { effort: 'low', maxTokens: 100 }, /mutually exclusive/],
    ['effort + enabled', { effort: 'low', enabled: true }, /mutually exclusive/],
    ['maxTokens + enabled', { maxTokens: 100, enabled: true }, /mutually exclusive/],
    [
      'all three',
      { effort: 'low', maxTokens: 100, enabled: true },
      /effort and maxTokens and enabled/,
    ],
    // The mutual-exclusion message must name the offending fields.
    ['effort + maxTokens names fields', { effort: 'low', maxTokens: 100 }, /effort and maxTokens/],
    [
      'unknown effort level',
      { effort: 'extreme' as Reasoning['effort'] },
      /none, minimal, low, medium, high, xhigh, max/,
    ],
    ['zero maxTokens', { maxTokens: 0 }, /must be positive/],
    ['negative maxTokens', { maxTokens: -5 }, /must be positive/],
  ];
  it.each(bad)('rejects %s', (_name, r, msg) => {
    expect(() => validateReasoning(r)).toThrow(msg);
  });

  it('exposes the router token ceiling for adapters to enforce', () => {
    expect(MAX_REASONING_TOKENS).toBe(128_000);
  });
});

describe('truncated', () => {
  const resp = (finishReason: string): Response => ({
    content: 'x',
    model: 'm',
    usage: { promptTokens: 0, completionTokens: 0, totalTokens: 0, reasoningTokens: 0 },
    finishReason,
    provider: '',
    reasoning: '',
  });

  it('is true only for finish_reason "length"', () => {
    expect(truncated(resp('length'))).toBe(true);
    expect(truncated(resp('stop'))).toBe(false);
    expect(truncated(resp(''))).toBe(false);
    expect(truncated(undefined)).toBe(false);
  });
});

describe('strictEnabled', () => {
  const schema = (strict?: boolean) => ({
    name: 'n',
    schema: {},
    strict,
    decode: (v: unknown) => v,
  });

  // Strict defaults to TRUE: a caller who forgot the field must get
  // constrained output, not silently unconstrained output.
  it('defaults to true', () => {
    expect(strictEnabled(undefined)).toBe(true);
    expect(strictEnabled(schema())).toBe(true);
  });

  it('honours an explicit value', () => {
    expect(strictEnabled(schema(false))).toBe(false);
    expect(strictEnabled(schema(true))).toBe(true);
  });
});
