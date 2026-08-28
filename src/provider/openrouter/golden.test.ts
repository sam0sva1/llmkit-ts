import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { z } from 'zod';

import { imagePart, system, textPart, user, userText, type Request } from '../index.js';
import { response } from '../../schema/index.js';
import { OpenRouterClient } from './index.js';
import { captureFetch } from './testkit.js';

// Field-level tests assert selected keys, which cannot catch a change to a
// key nobody thought to check — including inside the generated schema, which
// is most of the body by volume. These compare the COMPLETE outgoing JSON
// against a fixture, one per reference call shape of the original consumers.
//
// Regenerate deliberately, and READ THE DIFF before committing it:
//
//   UPDATE_GOLDEN=1 npx vitest run src/provider/openrouter/golden.test.ts
const update = process.env['UPDATE_GOLDEN'] === '1';
const testdata = join(import.meta.dirname, 'testdata');

const analysis = z.strictObject({
  intent: z.string().describe('What was meant'),
  target: z.string().describe('The corrected form'),
  note: z.string().nullable().describe('An aside, or null'),
});

const shapes: Array<{ name: string; req: Request }> = [
  {
    // The plainest real shape: one user message and a schema. This is what
    // two of the three original consumers send.
    name: 'text_with_schema',
    req: {
      model: 'vendor/model-a',
      messages: [userText('Разбери: Я 今天 очень занят')],
      responseSchema: response(analysis, 'sentence_analysis'),
      providerOrder: ['Alpha'],
    },
  },
  {
    // Everything at once: system role, multimodal parts, sampling
    // parameters, routing with fallbacks refused, and a reasoning budget. If
    // any of those interact badly in the body, it shows up here.
    name: 'everything',
    req: {
      model: 'vendor/vision-model',
      messages: [
        system('You identify what is in the picture.'),
        user(textPart('What is this?'), imagePart('data:image/png;base64,AAAA')),
      ],
      responseSchema: response(analysis, 'recognition', 'What the picture shows'),
      providerOrder: ['Alpha', 'Beta'],
      allowFallbacks: false,
      temperature: 0,
      maxTokens: 500,
      reasoning: { effort: 'high', exclude: true },
    },
  },
  {
    // The third reference shape: routing pinned hard with no schema and no
    // sampling parameters — a plain call that must not grow extra keys.
    name: 'provider_order_pinned',
    req: {
      model: 'vendor/model-b',
      messages: [userText('Который час?')],
      providerOrder: ['Alpha', 'Beta'],
      allowFallbacks: false,
    },
  },
];

describe('golden whole-body request', () => {
  it.each(shapes)('$name', async ({ name, req }) => {
    const cap = captureFetch();
    await new OpenRouterClient({ apiKey: 'k', fetch: cap.fetch }).complete(req);
    const body = cap.requests[0]!.body;

    const file = join(testdata, `body_${name}.json`);
    if (update) {
      mkdirSync(testdata, { recursive: true });
      writeFileSync(file, JSON.stringify(body, null, 2) + '\n');
      return;
    }
    if (!existsSync(file)) {
      throw new Error(`golden fixture ${file} is missing; generate it with UPDATE_GOLDEN=1`);
    }
    expect(body).toEqual(JSON.parse(readFileSync(file, 'utf8')));
  });
});
