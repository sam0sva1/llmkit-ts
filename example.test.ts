/**
 * Compiling usage examples — the shapes README.md shows, kept honest by the
 * compiler and a fake provider. A README snippet drifts silently; this file
 * fails the build instead. Nothing here reaches the network.
 */
import { describe, expect, expectTypeOf, it } from 'vitest';
import { z } from 'zod';

import { applyRef, cost, type Priced, type Ref } from '@sam0sva1/llmkit/model';
import {
  imagePart,
  system,
  textPart,
  user,
  userText,
  type Provider,
  type Request,
  type Response,
} from '@sam0sva1/llmkit/provider';
import { hash, hashJson } from '@sam0sva1/llmkit/promptver';
import { run, runWithFallback } from '@sam0sva1/llmkit/run';
import { response } from '@sam0sva1/llmkit/schema';

// ---------------------------------------------------------------------------
// The response type: one zod declaration is the schema sent to the provider,
// the runtime validator of the answer, and the static type — all three.
// strictObject, not object; nullable, not optional.
const analysis = z.strictObject({
  intent: z.string().describe('What was meant'),
  target: z.string().describe('The corrected form'),
  note: z.string().nullable().describe('An aside, or null'),
});
type Analysis = z.infer<typeof analysis>;

// A version tag for every stored result: hash of ALL prompt parts (identical
// tags to the Go library for identical text), and of the schema's JSON.
const promptVersion = hash('You are a careful language tutor.', 'Разбери фразу.');
const schemaVersion = hashJson(z.toJSONSchema(analysis));

// Model refs: what to call (Ref) separately from what it costs (Priced).
const primaryModel: Ref = { slug: 'vendor/model-a', providerOrder: ['Alpha'] };
const fallbackModel: Ref = { slug: 'vendor/model-b' };
const priced: Priced = { ...primaryModel, name: 'Model A', priceInPerM: 2.5, priceOutPerM: 10 };

// In production this is `new OpenRouterClient({ apiKey, appName, ... })` from
// '@sam0sva1/llmkit/provider/openrouter'. Examples stay offline.
const fakeAnswer = (content: string): Provider => ({
  complete: (): Promise<Response> =>
    Promise.resolve({
      content,
      model: 'vendor/model-a-2026-01-01',
      usage: { promptTokens: 120, completionTokens: 40, totalTokens: 160, reasoningTokens: 0 },
      finishReason: 'stop',
      provider: 'Alpha',
      reasoning: '',
    }),
});

describe('examples', () => {
  it('one structured call', async () => {
    const client = fakeAnswer(
      '{"intent":"correction","target":"Я сегодня очень занят","note":null}',
    );

    const req = applyRef(primaryModel, {
      model: '',
      messages: [system('You are a careful language tutor.'), userText('Разбери фразу.')],
      responseSchema: response(analysis, 'sentence_analysis'),
      reasoning: { effort: 'minimal' as const },
    });

    const { value, response: raw } = await run(client, req);

    // The type is inferred from the zod declaration — no annotation needed.
    expectTypeOf(value).toEqualTypeOf<Analysis>();
    expect(value.intent).toBe('correction');

    // `raw` carries what belongs in your database next to the result: which
    // model actually answered, the token usage, the version tags computed
    // above.
    expect(raw.model).toBe('vendor/model-a-2026-01-01');
    expect(cost(priced, raw.usage)).toBeCloseTo(0.0007, 6);
    expect(promptVersion).toMatch(/^[0-9a-f]{8}$/);
    expect(schemaVersion).toMatch(/^[0-9a-f]{8}$/);
  });

  it('a multimodal request', () => {
    const req: Request = {
      model: 'vendor/vision-model',
      messages: [
        system('You identify what is in the picture.'),
        user(textPart('What is this?'), imagePart('data:image/png;base64,AAAA')),
      ],
      responseSchema: response(analysis, 'recognition', 'What the picture shows'),
      temperature: 0,
      maxTokens: 500,
    };
    expect(req.messages).toHaveLength(2);
  });

  it('one call with a one-shot fallback', async () => {
    const client = fakeAnswer('{"intent":"ok","target":"x","note":null}');

    const { value, usedFallback } = await runWithFallback(
      client,
      {
        model: '',
        messages: [userText('Разбери фразу.')],
        responseSchema: response(analysis, 'sentence_analysis'),
      },
      primaryModel,
      fallbackModel,
      { warn: (e) => console.warn(e.message, e.primaryModel, e.fallbackModel) },
    );

    expect(usedFallback).toBe(false); // the common case costs exactly one call
    expect(value.target).toBe('x');
  });
});
