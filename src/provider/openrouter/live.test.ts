import { describe, expect, it } from 'vitest';
import { z } from 'zod';

import { imagePart, system, textPart, user, userText, type Reasoning } from '../index.js';
import { response } from '../../schema/index.js';
import { run } from '../../run/index.js';
import { OpenRouterClient } from './index.js';

// The release gate: the only coverage of the paths that talk to a real model.
// Coverage cannot see any of this — a green unit run says nothing about
// whether an image reaches the model, a strict schema is honoured end to end,
// or the reasoning fields are silently ignored.
//
//   LLMKIT_LIVE=1 LLM_API_KEY=... npm test
const live = process.env['LLMKIT_LIVE'] !== undefined && process.env['LLMKIT_LIVE'] !== '';
const apiKey = process.env['LLM_API_KEY'] ?? '';
const modelSlug = process.env['LLMKIT_LIVE_MODEL'] ?? 'google/gemini-3.1-flash-lite';
const visionSlug = process.env['LLMKIT_LIVE_VISION_MODEL'] ?? 'google/gemini-3.1-flash-lite';
const reasoningSlug = process.env['LLMKIT_LIVE_REASONING_MODEL'] ?? 'openai/gpt-5.6-luna';

const redSquarePNG =
  'iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAAAf0lEQVR4nNXOQREAIAzAsFIN868MMYjgsWsU5NwZyiRO4iRO4iRO4iRO4iRO4iRO4iRO4iRO4iRO4iRO4iRO4iRO4iRO4iRO4iRO4iRO4iRO4iRO4iRO4iRO4iRO4iRO4iRO4iRO4iRO4iRO4iRO4iRO4iRO4iRO4iRO4iRO4twO/HpDkwGEXgoORwAAAABJRU5ErkJggg==';

describe.skipIf(!live || apiKey === '')('live against the real router', () => {
  const client = () =>
    new OpenRouterClient({
      apiKey,
      timeoutMs: 90_000,
      maxRetries: 1,
      appName: 'llmkit-live',
    });

  // Also the live check for R7: `.min(1)` emits minLength/minItems-style
  // constraint keywords, whose strict-mode support varies by provider — this
  // is the one place that verifies the schema with a constraint is accepted.
  it(
    'a strict schema with a refinement constraint is honoured end to end',
    { timeout: 120_000 },
    async () => {
      const answer = z.strictObject({
        words: z.array(z.string()).min(1).describe('The words of the sentence, in order'),
        count: z.number().describe('How many words there are'),
      });
      const { value, response: resp } = await run(client(), {
        model: modelSlug,
        messages: [userText('List the words of the sentence "hello brave new world".')],
        responseSchema: response(answer, 'word_list'),
      });
      expect(value.count).toBeGreaterThan(0);
      expect(value.words.length).toBeGreaterThan(0);
      expect(resp.model).not.toBe('');
      expect(resp.usage.totalTokens).toBeGreaterThan(0);
    },
  );

  it('an image actually reaches the model', { timeout: 120_000 }, async () => {
    const resp = await client().complete({
      model: visionSlug,
      messages: [
        system('Answer with a single word.'),
        user(
          textPart('What colour fills this image?'),
          imagePart(`data:image/png;base64,${redSquarePNG}`),
        ),
      ],
    });
    expect(resp.content.toLowerCase()).toMatch(/red|красн/);
  });

  // Deterministic in practice, not merely likely: none vs max — measured
  // contrast is 0 tokens against ~70 — where minimal vs high once failed on
  // correct code and got the test ignored. An ignored test is worse than
  // none.
  it('the reasoning budget is not silently ignored', { timeout: 240_000 }, async () => {
    const call = async (reasoning: Reasoning) => {
      const resp = await client().complete({
        model: reasoningSlug,
        messages: [
          userText(
            'A shop sells notebooks at 240 each and pens at 85 each. ' +
              'Ana buys 3 notebooks and some pens and pays 1145 in total. ' +
              'How many pens did she buy? Answer with the number only.',
          ),
        ],
        reasoning,
      });
      // The subset invariant must hold on every live answer.
      expect(resp.usage.reasoningTokens).toBeLessThanOrEqual(resp.usage.completionTokens);
      return resp.usage.reasoningTokens;
    };

    const none = await call({ effort: 'none' });
    const max = await call({ effort: 'max' });
    expect(none).toBe(0);
    expect(max).toBeGreaterThan(0);
  });
});
