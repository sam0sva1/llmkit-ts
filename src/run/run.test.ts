import { describe, expect, it } from 'vitest';

import type { Ref } from '../model/index.js';
import {
  userText,
  type CompleteOptions,
  type Provider,
  type Request,
  type Response,
  type ResponseSchema,
} from '../provider/index.js';
import { RunError, run, runWithFallback, type FallbackWarnEvent } from './index.js';

interface Answer {
  answer: number;
}

const answerSchema = (over?: Partial<ResponseSchema<Answer>>): ResponseSchema<Answer> => ({
  name: 'answer',
  schema: { type: 'object', properties: { answer: { type: 'number' } }, required: ['answer'] },
  decode: (value: unknown): Answer => {
    if (
      typeof value !== 'object' ||
      value === null ||
      typeof (value as Record<string, unknown>)['answer'] !== 'number' ||
      Object.keys(value).length !== 1
    ) {
      throw new Error('does not look like Answer');
    }
    return value as unknown as Answer;
  },
  ...over,
});

const okResponse = (content: string, over?: Partial<Response>): Response => ({
  content,
  model: 'vendor/model-2026-01-01',
  usage: { promptTokens: 10, completionTokens: 5, totalTokens: 15, reasoningTokens: 0 },
  finishReason: 'stop',
  provider: 'Alpha',
  reasoning: '',
  ...over,
});

/** A scripted provider: each call shifts the next behavior off the queue. */
function fakeProvider(script: Array<Response | Error | undefined>) {
  const calls: Request[] = [];
  const provider: Provider = {
    complete(req: Request, _opts?: CompleteOptions): Promise<Response> {
      calls.push(req);
      const next = script.shift();
      if (next instanceof Error) {
        return Promise.reject(next);
      }
      // undefined models a contract-violating provider.
      return Promise.resolve(next as Response);
    },
  };
  return { provider, calls };
}

const baseReq = (schema: ResponseSchema<Answer> = answerSchema()) =>
  ({
    model: 'vendor/model',
    messages: [userText('q')],
    responseSchema: schema,
  }) as Request & { responseSchema: ResponseSchema<Answer> };

describe('run', () => {
  it('rejects a missing responseSchema BEFORE calling the provider', async () => {
    const { provider, calls } = fakeProvider([okResponse('{"answer":42}')]);
    const req = { model: 'm', messages: [userText('q')] } as Request & {
      responseSchema: ResponseSchema<Answer>;
    };
    await expect(run(provider, req)).rejects.toThrow(/schema\.response/);
    expect(calls).toHaveLength(0);
  });

  it('extracts, parses and decodes the answer, returning the raw response too', async () => {
    const { provider } = fakeProvider([okResponse('Вот ответ:\n```json\n{"answer":42}\n```')]);
    const { value, response } = await run(provider, baseReq());
    expect(value).toEqual({ answer: 42 });
    expect(response.model).toBe('vendor/model-2026-01-01');
    expect(response.usage.totalTokens).toBe(15);
  });

  // Root delimiters come from the schema's root type: an object schema must
  // ignore a bracketed citation in the preamble.
  it('an object schema ignores bracketed prose before the answer', async () => {
    const { provider } = fakeProvider([okResponse('[1] пояснение {"answer":42}')]);
    const { value } = await run(provider, baseReq());
    expect(value).toEqual({ answer: 42 });
  });

  it('an array schema finds an array root', async () => {
    const listSchema: ResponseSchema<number[]> = {
      name: 'list',
      schema: { type: 'array', items: { type: 'number' } },
      decode: (v) => v as number[],
    };
    const { provider } = fakeProvider([okResponse('Here you go: [1,2,3] — hope that helps')]);
    const req = {
      model: 'm',
      messages: [userText('q')],
      responseSchema: listSchema,
    } as Request & { responseSchema: ResponseSchema<number[]> };
    const { value } = await run(provider, req);
    expect(value).toEqual([1, 2, 3]);
  });

  it('a schema without a root type accepts either root', async () => {
    const anySchema: ResponseSchema<unknown> = {
      name: 'any',
      schema: { anyOf: [{ type: 'object' }, { type: 'array' }] },
      decode: (v) => v,
    };
    const { provider } = fakeProvider([okResponse('[1] then {"answer":42}')]);
    const req = {
      model: 'm',
      messages: [userText('q')],
      responseSchema: anySchema,
    } as Request & { responseSchema: ResponseSchema<unknown> };
    const { value } = await run(provider, req);
    expect(value).toEqual([1]);
  });

  // A response cut off at the token limit is never valid JSON, and the parse
  // error alone sends you looking at the wrong thing. Name the real cause —
  // and keep the response: the caller persists usage for billed failures.
  it('names the token limit when a truncated response fails to parse', async () => {
    const { provider } = fakeProvider([okResponse('{"answer":4', { finishReason: 'length' })]);
    const err = await run(provider, baseReq()).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(RunError);
    const runErr = err as RunError;
    expect(runErr.message).toMatch(/token limit/);
    expect(runErr.message).toMatch(/vendor\/model/);
    expect(runErr.response?.usage.totalTokens).toBe(15);
  });

  // Truncation is checked AFTER parsing: a response that happens to be
  // complete still succeeds even with finishReason "length".
  it('finishReason length with complete JSON still succeeds', async () => {
    const { provider } = fakeProvider([okResponse('{"answer":42}', { finishReason: 'length' })]);
    const { value } = await run(provider, baseReq());
    expect(value).toEqual({ answer: 42 });
  });

  it('a decode mismatch names the schema and carries the response', async () => {
    const { provider } = fakeProvider([okResponse('{"answer":"not a number"}')]);
    const err = (await run(provider, baseReq()).catch((e: unknown) => e)) as RunError;
    expect(err).toBeInstanceOf(RunError);
    expect(err.message).toMatch(/does not fit schema "answer"/);
    expect(err.message).toMatch(/vendor\/model/);
    expect(err.response).toBeDefined();
  });

  it('a provider error is wrapped with the model name and no response', async () => {
    const { provider } = fakeProvider([new Error('boom')]);
    const err = (await run(provider, baseReq()).catch((e: unknown) => e)) as RunError;
    expect(err).toBeInstanceOf(RunError);
    expect(err.message).toMatch(/vendor\/model.*failed/);
    expect(err.response).toBeUndefined();
    expect(err.cause).toBeInstanceOf(Error);
  });

  // A provider resolving to nothing violates the contract, but crashing on it
  // inside a worker would lose an entire run's paid results.
  it('a provider that resolves to nothing produces a named error, not a crash', async () => {
    const { provider } = fakeProvider([undefined]);
    const err = (await run(provider, baseReq()).catch((e: unknown) => e)) as RunError;
    expect(err).toBeInstanceOf(RunError);
    expect(err.message).toMatch(/no response and no error/);
  });
});

describe('runWithFallback', () => {
  const primary: Ref = { slug: 'vendor/primary', providerOrder: ['Alpha'] };
  const fallback: Ref = { slug: 'vendor/fallback' };

  it('costs one call in the common case', async () => {
    const { provider, calls } = fakeProvider([okResponse('{"answer":1}')]);
    const { value, usedFallback } = await runWithFallback(provider, baseReq(), primary, fallback);
    expect(value).toEqual({ answer: 1 });
    expect(usedFallback).toBe(false);
    expect(calls).toHaveLength(1);
    expect(calls[0]?.model).toBe('vendor/primary');
    expect(calls[0]?.providerOrder).toEqual(['Alpha']);
  });

  it('falls back once when the primary outright fails', async () => {
    const { provider, calls } = fakeProvider([new Error('boom'), okResponse('{"answer":2}')]);
    const warns: FallbackWarnEvent[] = [];
    const { value, usedFallback } = await runWithFallback(provider, baseReq(), primary, fallback, {
      warn: (e) => warns.push(e),
    });
    expect(value).toEqual({ answer: 2 });
    expect(usedFallback).toBe(true);
    expect(calls).toHaveLength(2);
    expect(calls[1]?.model).toBe('vendor/fallback');
    // The ref without routing CLEARS the pinned order for the second call.
    expect(calls[1]?.providerOrder).toBeUndefined();
    expect(warns).toEqual([
      {
        message: 'primary model failed, trying fallback',
        primaryModel: 'vendor/primary',
        fallbackModel: 'vendor/fallback',
        error: expect.any(Error) as unknown,
      },
    ]);
  });

  it('reports both causes when both models fail', async () => {
    const { provider } = fakeProvider([new Error('первая беда'), new Error('вторая беда')]);
    const err = (await runWithFallback(provider, baseReq(), primary, fallback).catch(
      (e: unknown) => e,
    )) as RunError;
    expect(err).toBeInstanceOf(RunError);
    expect(err.message).toMatch(/both models failed/);
    expect(err.message).toMatch(/vendor\/primary/);
    expect(err.message).toMatch(/первая беда/);
    expect(err.message).toMatch(/вторая беда/);
    expect(err.usedFallback).toBe(true);
  });

  // A dead caller context dooms the second call too, so spending it buys
  // nothing but latency.
  it('skips the fallback when the signal is already aborted', async () => {
    const controller = new AbortController();
    const { provider, calls } = fakeProvider([new Error('boom'), okResponse('{"answer":9}')]);
    const abortingProvider: Provider = {
      complete(req, opts) {
        controller.abort();
        return provider.complete(req, opts);
      },
    };
    const err = (await runWithFallback(abortingProvider, baseReq(), primary, fallback, {
      signal: controller.signal,
    }).catch((e: unknown) => e)) as RunError;
    expect(err).toBeInstanceOf(RunError);
    expect(err.message).toMatch(/context is done/);
    expect(err.usedFallback).toBe(false);
    expect(calls).toHaveLength(1);
  });

  // The gate is the SIGNAL's state, not the error's type: a per-attempt
  // timeout inside the adapter can surface an abort-like error while the
  // caller's context is still healthy — that case genuinely deserves the
  // fallback.
  it('still falls back after an abort-shaped error when the signal is alive', async () => {
    const timeoutErr = new Error('The operation was aborted');
    timeoutErr.name = 'AbortError';
    const { provider, calls } = fakeProvider([timeoutErr, okResponse('{"answer":3}')]);
    const controller = new AbortController();
    const { value, usedFallback } = await runWithFallback(provider, baseReq(), primary, fallback, {
      signal: controller.signal,
    });
    expect(value).toEqual({ answer: 3 });
    expect(usedFallback).toBe(true);
    expect(calls).toHaveLength(2);
  });
});
