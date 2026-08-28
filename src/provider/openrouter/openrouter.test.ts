import { afterEach, describe, expect, it, vi } from 'vitest';

import {
  imagePart,
  system,
  textPart,
  user,
  userText,
  type Part,
  type Request,
  type ResponseSchema,
} from '../index.js';
import { OpenRouterClient, type Config } from './index.js';
import { captureFetch, okCompletion } from './testkit.js';

const schema: ResponseSchema<unknown> = {
  name: 'answer',
  schema: { type: 'object', properties: { ok: { type: 'boolean' } }, required: ['ok'] },
  decode: (v) => v,
};

const minimalReq = (over: Partial<Request> = {}): Request => ({
  model: 'vendor/model',
  messages: [userText('q')],
  ...over,
});

const client = (over: Partial<Config> = {}, fetchImpl?: typeof globalThis.fetch) =>
  new OpenRouterClient({
    apiKey: 'k',
    fetch: fetchImpl,
    ...over,
  });

describe('config validation', () => {
  it('requires an apiKey, naming the symptom it prevents', () => {
    expect(() => new OpenRouterClient({ apiKey: '' })).toThrow(/401/);
  });

  it('rejects a negative timeout', () => {
    expect(() => new OpenRouterClient({ apiKey: 'k', timeoutMs: -1 })).toThrow(/negative/);
  });

  it('rejects negative retries', () => {
    expect(() => new OpenRouterClient({ apiKey: 'k', maxRetries: -1 })).toThrow(/negative/);
  });
});

describe('defaults and headers', () => {
  it('defaults the base URL to OpenRouter', async () => {
    const cap = captureFetch();
    await client({}, cap.fetch).complete(minimalReq());
    expect(cap.requests[0]?.url).toBe('https://openrouter.ai/api/v1/chat/completions');
  });

  it('honours an explicit base URL', async () => {
    const cap = captureFetch();
    await client({ baseURL: 'https://example.test/v1' }, cap.fetch).complete(minimalReq());
    expect(cap.requests[0]?.url).toBe('https://example.test/v1/chat/completions');
  });

  it('sends X-Title and HTTP-Referer only when configured', async () => {
    const cap = captureFetch([
      { status: 200, body: okCompletion() },
      { status: 200, body: okCompletion() },
    ]);
    await client({ appName: 'MyService', appURL: 'https://my.app' }, cap.fetch).complete(
      minimalReq(),
    );
    expect(cap.requests[0]?.headers.get('x-title')).toBe('MyService');
    expect(cap.requests[0]?.headers.get('http-referer')).toBe('https://my.app');

    await client({}, cap.fetch).complete(minimalReq());
    expect(cap.requests[1]?.headers.get('x-title')).toBeNull();
    expect(cap.requests[1]?.headers.get('http-referer')).toBeNull();
  });
});

describe('retries', () => {
  const err = { status: 500, body: { error: { message: 'upstream exploded' } } };

  it('maxRetries 0 disables retries: exactly one call', async () => {
    const cap = captureFetch([err]);
    await expect(client({ maxRetries: 0 }, cap.fetch).complete(minimalReq())).rejects.toThrow();
    expect(cap.requests).toHaveLength(1);
  });

  // The default is set EXPLICITLY to 2 (Go's defaultMaxRetries), not left to
  // whatever the SDK happens to default to.
  it('defaults to 2 retries: three calls on persistent 500', async () => {
    const cap = captureFetch([err]);
    await expect(client({}, cap.fetch).complete(minimalReq())).rejects.toThrow();
    expect(cap.requests).toHaveLength(3);
  }, 15_000);
});

describe('request validation happens before any network call', () => {
  const cases: Array<[string, Request, RegExp]> = [
    ['empty model', minimalReq({ model: '' }), /model is required/i],
    ['no messages', minimalReq({ messages: [] }), /messages is empty/i],
    [
      'unknown role',
      minimalReq({ messages: [{ role: 'tool' as never, parts: [textPart('x')] }] }),
      /unknown role/i,
    ],
    [
      'message without parts',
      minimalReq({ messages: [{ role: 'user', parts: [] }] }),
      /no content parts/i,
    ],
    [
      'empty part smuggled in by a cast',
      minimalReq({ messages: [{ role: 'user', parts: [{ kind: 'text', text: '' } as Part] }] }),
      /neither text nor image/i,
    ],
    [
      'schema without a name',
      minimalReq({ responseSchema: { ...schema, name: '' } }),
      /name is required/i,
    ],
    [
      'contradictory reasoning',
      minimalReq({ reasoning: { effort: 'low', maxTokens: 10 } }),
      /mutually exclusive/,
    ],
    [
      'reasoning budget above the router ceiling',
      minimalReq({ reasoning: { maxTokens: 128_001 } }),
      /ceiling/,
    ],
  ];

  it.each(cases)('%s', async (_name, req, want) => {
    const cap = captureFetch();
    await expect(client({}, cap.fetch).complete(req)).rejects.toThrow(want);
    expect(cap.requests).toHaveLength(0);
  });

  it('accepts a budget of exactly the ceiling', async () => {
    const cap = captureFetch();
    await client({}, cap.fetch).complete(minimalReq({ reasoning: { maxTokens: 128_000 } }));
    expect(cap.requests).toHaveLength(1);
  });
});

describe('request body', () => {
  const bodyFor = async (req: Request): Promise<Record<string, unknown>> => {
    const cap = captureFetch();
    await client({}, cap.fetch).complete(req);
    return cap.requests[0]!.body;
  };

  // Fixes the empirically-verified R1 assumption: openai-node serializes
  // unknown params keys into the body verbatim. If an SDK upgrade stops doing
  // that, THIS test is the tripwire — routing and reasoning would otherwise
  // silently vanish from every request.
  it('extension keys "provider" and "reasoning" reach the body verbatim', async () => {
    const body = await bodyFor(
      minimalReq({ providerOrder: ['Alpha'], reasoning: { effort: 'low' } }),
    );
    expect(body['provider']).toEqual({ order: ['Alpha'], allow_fallbacks: true });
    expect(body['reasoning']).toEqual({ effort: 'low' });
  });

  it('a single text part collapses to the plain-string content form', async () => {
    const body = await bodyFor(minimalReq({ messages: [system('be brief'), userText('q')] }));
    expect(body['messages']).toEqual([
      { role: 'system', content: 'be brief' },
      { role: 'user', content: 'q' },
    ]);
  });

  it('multipart user content becomes typed parts', async () => {
    const body = await bodyFor(
      minimalReq({
        messages: [user(textPart('what is this?'), imagePart('data:image/png;base64,AAAA'))],
      }),
    );
    expect(body['messages']).toEqual([
      {
        role: 'user',
        content: [
          { type: 'text', text: 'what is this?' },
          { type: 'image_url', image_url: { url: 'data:image/png;base64,AAAA' } },
        ],
      },
    ]);
  });

  it('multipart content is rejected for non-user roles', async () => {
    const cap = captureFetch();
    const req = minimalReq({
      messages: [{ role: 'system', parts: [textPart('a'), textPart('b')] }],
    });
    await expect(client({}, cap.fetch).complete(req)).rejects.toThrow(/cannot carry multiple/);
    expect(cap.requests).toHaveLength(0);
  });

  it('the schema block carries name, schema and strict=true by default', async () => {
    const body = await bodyFor(minimalReq({ responseSchema: schema }));
    expect(body['response_format']).toEqual({
      type: 'json_schema',
      json_schema: { name: 'answer', schema: schema.schema, strict: true },
    });
  });

  it('description is emitted only when non-empty, strict=false is honoured', async () => {
    const body = await bodyFor(
      minimalReq({ responseSchema: { ...schema, description: 'what it is', strict: false } }),
    );
    expect(body['response_format']).toEqual({
      type: 'json_schema',
      json_schema: {
        name: 'answer',
        schema: schema.schema,
        strict: false,
        description: 'what it is',
      },
    });
  });

  it('temperature and maxTokens travel only when set, zero included', async () => {
    const bare = await bodyFor(minimalReq());
    expect(bare).not.toHaveProperty('temperature');
    expect(bare).not.toHaveProperty('max_tokens');

    const set = await bodyFor(minimalReq({ temperature: 0, maxTokens: 500 }));
    expect(set['temperature']).toBe(0);
    expect(set['max_tokens']).toBe(500);
  });

  // The provider object is emitted when EITHER routing field is set. Gating
  // it on providerOrder alone silently dropped allowFallbacks in the Go
  // original's early version — the caller who asked not to be routed
  // elsewhere got the router's default of yes, and nothing said so.
  it('allowFallbacks alone still emits the provider object', async () => {
    const body = await bodyFor(minimalReq({ allowFallbacks: false }));
    expect(body['provider']).toEqual({ allow_fallbacks: false });
  });

  it('a pinned order defaults allow_fallbacks to true, explicit false wins', async () => {
    const pinned = await bodyFor(minimalReq({ providerOrder: ['Alpha', 'Beta'] }));
    expect(pinned['provider']).toEqual({ order: ['Alpha', 'Beta'], allow_fallbacks: true });

    const refused = await bodyFor(minimalReq({ providerOrder: ['Alpha'], allowFallbacks: false }));
    expect(refused['provider']).toEqual({ order: ['Alpha'], allow_fallbacks: false });
  });

  it('no routing and no reasoning means no extension keys at all', async () => {
    const body = await bodyFor(minimalReq());
    expect(body).not.toHaveProperty('provider');
    expect(body).not.toHaveProperty('reasoning');
  });

  // A zero-valued reasoning object asks for nothing and must send nothing —
  // an empty {} on the wire would leave the interpretation to the endpoint.
  it('an empty reasoning object sends no reasoning key', async () => {
    const body = await bodyFor(minimalReq({ reasoning: {} }));
    expect(body).not.toHaveProperty('reasoning');
  });

  // The full Go table of reasoning spellings, xhigh and "none is a level, not
  // absence" included. All are sent as the router's `reasoning` object — the
  // only spelling that can carry max_tokens and exclude.
  it.each([
    [{ effort: 'high' }, { effort: 'high' }],
    [{ effort: 'xhigh' }, { effort: 'xhigh' }],
    [{ effort: 'none' }, { effort: 'none' }],
    [{ maxTokens: 2048 }, { max_tokens: 2048 }],
    [{ enabled: true }, { enabled: true }],
    // enabled: false is an explicit setting and still travels.
    [{ enabled: false }, { enabled: false }],
    [{ exclude: true }, { exclude: true }],
    [
      { effort: 'high', exclude: true },
      { effort: 'high', exclude: true },
    ],
  ] as Array<[Request['reasoning'], Record<string, unknown>]>)(
    'reasoning %j becomes %j',
    async (reasoning, want) => {
      const body = await bodyFor(minimalReq({ reasoning }));
      expect(body['reasoning']).toEqual(want);
    },
  );
});

describe('response mapping', () => {
  const completeWith = async (body: Record<string, unknown>) => {
    const cap = captureFetch([{ status: 200, body }]);
    return client({}, cap.fetch).complete(minimalReq());
  };

  it('maps content, model, finish reason and usage', async () => {
    const resp = await completeWith(
      okCompletion({
        usage: {
          prompt_tokens: 100,
          completion_tokens: 40,
          total_tokens: 140,
          completion_tokens_details: { reasoning_tokens: 30 },
        },
      }),
    );
    expect(resp.content).toBe('{"ok":true}');
    expect(resp.model).toBe('vendor/model-2026-01-01');
    expect(resp.finishReason).toBe('stop');
    // A subset of completionTokens, never an addition to it.
    expect(resp.usage).toEqual({
      promptTokens: 100,
      completionTokens: 40,
      totalTokens: 140,
      reasoningTokens: 30,
    });
  });

  it('missing usage breakdown means zero reasoning tokens', async () => {
    const resp = await completeWith(okCompletion());
    expect(resp.usage.reasoningTokens).toBe(0);
  });

  it('rejects a response with no choices', async () => {
    await expect(completeWith(okCompletion({ choices: [] }))).rejects.toThrow(/no choices/);
  });

  // Empty content parses into a zero-valued object instead of failing, so
  // callers would see "the model returned nothing useful" as success.
  it('rejects empty content, naming the finish reason', async () => {
    await expect(
      completeWith(
        okCompletion({
          choices: [
            { index: 0, finish_reason: 'length', message: { role: 'assistant', content: '' } },
          ],
        }),
      ),
    ).rejects.toThrow(/empty.*length/);
  });

  it('surfaces the serving provider and reasoning text extensions', async () => {
    const resp = await completeWith(
      okCompletion({
        provider: 'Alpha',
        choices: [
          {
            index: 0,
            finish_reason: 'stop',
            message: { role: 'assistant', content: 'x', reasoning: 'thinking...' },
          },
        ],
      }),
    );
    expect(resp.provider).toBe('Alpha');
    expect(resp.reasoning).toBe('thinking...');
  });

  // Metadata is supplementary: failing a call that already produced a usable
  // answer over unreadable metadata would be the wrong trade.
  it('non-string extension values become empty strings, not failures', async () => {
    const resp = await completeWith(
      okCompletion({
        provider: 42,
        choices: [
          {
            index: 0,
            finish_reason: 'stop',
            message: {
              role: 'assistant',
              content: 'x',
              reasoning: { detail: 'structured' },
              reasoning_details: [{ type: 'text' }],
            },
          },
        ],
      }),
    );
    expect(resp.provider).toBe('');
    expect(resp.reasoning).toBe('');
  });

  it('absent extensions are empty strings', async () => {
    const resp = await completeWith(okCompletion());
    expect(resp.provider).toBe('');
    expect(resp.reasoning).toBe('');
  });

  // Truncation is NOT the adapter's error to raise: a cut-off answer with
  // content still reaches the caller, who decides after parsing (run does).
  it('finish_reason length with content is a successful response, not an error', async () => {
    const resp = await completeWith(
      okCompletion({
        choices: [
          { index: 0, finish_reason: 'length', message: { role: 'assistant', content: '{"a":' } },
        ],
      }),
    );
    expect(resp.content).toBe('{"a":');
    expect(resp.finishReason).toBe('length');
  });

  // Go wraps every failure in its operation name; a raw SDK error surfacing
  // without context would send the reader to the wrong layer.
  it('SDK errors are wrapped with the adapter operation name', async () => {
    const cap = captureFetch([{ status: 500, body: { error: { message: 'upstream exploded' } } }]);
    await expect(client({ maxRetries: 0 }, cap.fetch).complete(minimalReq())).rejects.toThrow(
      /openrouter\.complete/,
    );
  });

  it('an undefined model smuggled by plain JS is rejected before the network', async () => {
    const cap = captureFetch();
    await expect(
      client({}, cap.fetch).complete(minimalReq({ model: undefined as unknown as string })),
    ).rejects.toThrow(/model is required/i);
    expect(cap.requests).toHaveLength(0);
  });
});

describe('timeout and cancellation', () => {
  afterEach(() => {
    vi.useRealTimers();
  });

  const hangingFetch: typeof globalThis.fetch = (input, init) =>
    new Promise((_resolve, reject) => {
      const signal = input instanceof Request ? input.signal : init?.signal;
      signal?.addEventListener('abort', () =>
        reject(new DOMException('This operation was aborted', 'AbortError')),
      );
    });

  // Real timers with a tiny budget: vitest's fake timers do not intercept
  // AbortSignal.timeout, and a 50ms real wait is deterministic enough — the
  // fetch NEVER resolves, so only the timeout can end this call.
  it('bounds a single complete() call by timeoutMs', async () => {
    const c = client({ timeoutMs: 50, maxRetries: 0 }, hangingFetch);
    await expect(c.complete(minimalReq())).rejects.toThrow();
  });

  it('a caller abort cancels the call', async () => {
    const controller = new AbortController();
    const c = client({ maxRetries: 0 }, hangingFetch);
    const pending = c.complete(minimalReq(), { signal: controller.signal });
    const outcome = expect(pending).rejects.toThrow();
    controller.abort();
    await outcome;
  });
});
