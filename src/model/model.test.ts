import { describe, expect, it } from 'vitest';

import { userText, type Request } from '../provider/index.js';
import { applyRef, cost, label, type Priced, type Ref } from './index.js';

describe('applyRef', () => {
  const base: Request = {
    model: 'original/model',
    messages: [userText('q')],
    providerOrder: ['Old'],
    temperature: 0,
  };

  it('sets model and providerOrder, leaving everything else untouched', () => {
    const ref: Ref = { slug: 'vendor/new', providerOrder: ['Alpha', 'Beta'] };
    const got = applyRef(ref, base);
    expect(got.model).toBe('vendor/new');
    expect(got.providerOrder).toEqual(['Alpha', 'Beta']);
    expect(got.temperature).toBe(0);
    expect(got.messages).toBe(base.messages);
  });

  // Returning a copy is what makes it safe to build one Request and try it
  // against several candidates — exactly what runWithFallback does.
  it('does not mutate the input request', () => {
    applyRef({ slug: 'vendor/new' }, base);
    expect(base.model).toBe('original/model');
    expect(base.providerOrder).toEqual(['Old']);
  });

  // Go's Apply assigns ProviderOrder unconditionally, nil included: a ref
  // without routing CLEARS the request's routing rather than inheriting it.
  it('a ref without providerOrder clears the request routing', () => {
    const got = applyRef({ slug: 'vendor/new' }, base);
    expect(got.providerOrder).toBeUndefined();
  });
});

describe('cost', () => {
  const priced: Priced = {
    slug: 'vendor/m',
    name: 'M',
    priceInPerM: 2.5,
    priceOutPerM: 10,
  };
  const usage = (promptTokens: number, completionTokens: number) => ({
    promptTokens,
    completionTokens,
    totalTokens: promptTokens + completionTokens,
    reasoningTokens: 0,
  });

  it('prices per million tokens', () => {
    // 1M prompt at $2.5 + 0.5M completion at $10 = 2.5 + 5.
    expect(cost(priced, usage(1_000_000, 500_000))).toBeCloseTo(7.5, 10);
  });

  it('zero usage costs zero', () => {
    expect(cost(priced, usage(0, 0))).toBe(0);
  });
});

describe('label', () => {
  it('prefers the human name', () => {
    expect(label({ slug: 's', name: 'Friendly', priceInPerM: 0, priceOutPerM: 0 })).toBe(
      'Friendly',
    );
  });

  // Report output should never be blank just because a candidate was declared
  // without a friendly name.
  it('falls back to the slug', () => {
    expect(label({ slug: 'vendor/model', priceInPerM: 0, priceOutPerM: 0 })).toBe('vendor/model');
  });
});
