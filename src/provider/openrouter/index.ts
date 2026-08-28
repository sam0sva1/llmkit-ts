/**
 * Adapts the vendor-neutral provider contract to OpenRouter's
 * OpenAI-compatible API.
 *
 * This is the only subpath in llmkit that names a vendor. Keeping it here
 * rather than in the contract is what makes the rule "no vendor names in the
 * public contract" true rather than aspirational.
 *
 * The same client also serves any OpenAI-compatible endpoint via `baseURL`.
 * Nothing here assumes OpenRouter beyond the default baseURL and the
 * provider-routing/reasoning extension fields, which are ignored by endpoints
 * that do not implement them — see the caveat on toParams.
 */

import OpenAI from 'openai';

import {
  MAX_REASONING_TOKENS,
  isEmpty,
  reasoningIsZero,
  strictEnabled,
  validateReasoning,
  type CompleteOptions,
  type Message,
  type Provider,
  type Request,
  type Response,
} from '../index.js';

const DEFAULT_BASE_URL = 'https://openrouter.ai/api/v1';
const DEFAULT_TIMEOUT_MS = 30_000;
// Matches openai-go's default. Set EXPLICITLY on the SDK rather than trusting
// its own default, so the retry budget is pinned by this adapter, not by
// whatever an SDK upgrade decides.
const DEFAULT_MAX_RETRIES = 2;

/**
 * Config configures an OpenRouterClient. There is no usable zero value —
 * apiKey is required, and the constructor says so rather than building
 * something that fails later.
 */
export interface Config {
  apiKey: string;

  /**
   * baseURL overrides the endpoint. undefined or '' means OpenRouter.
   *
   * Note for anyone migrating a project whose old client treated empty as
   * "official OpenAI": that behaviour differs here, and the difference is
   * silent. Set it explicitly.
   */
  baseURL?: string;

  /**
   * timeoutMs bounds a single complete() call — the WHOLE call, SDK retries
   * included, like the Go original's context timeout. undefined or 0 means
   * 30s.
   */
  timeoutMs?: number;

  /**
   * maxRetries bounds SDK-level retries. undefined means 2; an explicit 0
   * disables retries.
   *
   * 0 is meaningful: an eval harness needs zero SDK retries so that its own
   * attempt budget is the only source of repeats — otherwise 3×3 multiplies
   * into up to nine calls per job and makes an unreliable model look
   * reliable.
   */
  maxRetries?: number;

  /**
   * appName and appURL populate OpenRouter's X-Title and HTTP-Referer
   * headers — the only per-project difference the original clients had.
   */
  appName?: string;
  appURL?: string;

  /**
   * fetch overrides the HTTP transport. How the golden tests capture the
   * outgoing body; also usable for consumer-side instrumentation.
   */
  fetch?: typeof globalThis.fetch;
}

/** Talks to an OpenAI-compatible endpoint. Safe for concurrent use. */
export class OpenRouterClient implements Provider {
  private readonly inner: OpenAI;
  private readonly timeoutMs: number;

  constructor(cfg: Config) {
    // These mistakes are silent otherwise: an empty key produces a client
    // that fails every call with a 401 several layers from the cause, and a
    // negative timeout or retry count produces whatever the SDK makes of a
    // nonsense value. Nothing here reaches the network.
    if (cfg.apiKey === '') {
      throw new Error(
        'openrouter: Config.apiKey is required; an empty key fails every call with a 401 far from here',
      );
    }
    if (cfg.timeoutMs !== undefined && cfg.timeoutMs < 0) {
      throw new Error(
        `openrouter: Config.timeoutMs ${cfg.timeoutMs} is negative; use 0 or undefined for the default of ${DEFAULT_TIMEOUT_MS}`,
      );
    }
    if (cfg.maxRetries !== undefined && cfg.maxRetries < 0) {
      throw new Error(
        `openrouter: Config.maxRetries ${cfg.maxRetries} is negative; use 0 to disable retries`,
      );
    }

    this.timeoutMs =
      cfg.timeoutMs === undefined || cfg.timeoutMs === 0 ? DEFAULT_TIMEOUT_MS : cfg.timeoutMs;
    const maxRetries = cfg.maxRetries ?? DEFAULT_MAX_RETRIES;

    const defaultHeaders: Record<string, string> = {};
    if (cfg.appName !== undefined && cfg.appName !== '') {
      defaultHeaders['X-Title'] = cfg.appName;
    }
    if (cfg.appURL !== undefined && cfg.appURL !== '') {
      defaultHeaders['HTTP-Referer'] = cfg.appURL;
    }

    this.inner = new OpenAI({
      apiKey: cfg.apiKey,
      baseURL: cfg.baseURL === undefined || cfg.baseURL === '' ? DEFAULT_BASE_URL : cfg.baseURL,
      maxRetries,
      // The SDK's timeout is per attempt; ours (below, via AbortSignal)
      // bounds the whole call. Set the SDK's far above ours so there is
      // exactly one timeout authority, not two racing ones.
      timeout: this.timeoutMs * (maxRetries + 1) + 60_000,
      defaultHeaders,
      fetch: cfg.fetch,
    });
  }

  async complete(req: Request, opts: CompleteOptions = {}): Promise<Response> {
    validate(req);
    const params = toParams(req);

    // Whole-call bound, like Go's context.WithTimeout around the SDK call:
    // SDK retries all fit inside this window or the call dies.
    const timeoutSignal = AbortSignal.timeout(this.timeoutMs);
    const signal =
      opts.signal === undefined ? timeoutSignal : AbortSignal.any([opts.signal, timeoutSignal]);

    let raw;
    try {
      raw = await this.inner.chat.completions.create(
        params as unknown as Parameters<typeof this.inner.chat.completions.create>[0] & {
          stream?: false;
        },
        { signal },
      );
    } catch (cause) {
      // Every failure names its operation, like the Go original: a raw SDK
      // error surfacing without context sends the reader to the wrong layer.
      throw new Error(
        `openrouter.complete: ${cause instanceof Error ? cause.message : String(cause)}`,
        { cause },
      );
    }

    const choice = raw.choices?.[0];
    if (choice === undefined) {
      throw new Error('openrouter.complete: response contained no choices');
    }
    const content = choice.message?.content;
    if (content === undefined || content === null || content === '') {
      // Empty content parses into a zero-valued object instead of failing, so
      // callers would see "the model returned nothing useful" as success.
      throw new Error(
        `openrouter.complete: response message content was empty (finish_reason="${choice.finish_reason}")`,
      );
    }

    return {
      content,
      model: raw.model,
      usage: {
        promptTokens: raw.usage?.prompt_tokens ?? 0,
        completionTokens: raw.usage?.completion_tokens ?? 0,
        totalTokens: raw.usage?.total_tokens ?? 0,
        // A subset of completionTokens, not an addition to it: the provider
        // bills reasoning as output and reports it here only as a breakdown.
        reasoningTokens: raw.usage?.completion_tokens_details?.reasoning_tokens ?? 0,
      },
      finishReason: choice.finish_reason ?? '',
      // Router extensions with no typed SDK field. openai-node preserves
      // unknown response keys on the parsed object (verified empirically), so
      // they are read straight off it — defensively: metadata is
      // supplementary, and failing a call that already produced a usable
      // answer over it would be the wrong trade.
      provider: stringExtension(raw, 'provider'),
      reasoning: stringExtension(choice.message, 'reasoning'),
    };
  }
}

/** stringExtension reads a string-valued extension field, '' when absent or not a string. */
function stringExtension(obj: unknown, key: string): string {
  if (typeof obj === 'object' && obj !== null) {
    const v = (obj as Record<string, unknown>)[key];
    if (typeof v === 'string') {
      return v;
    }
  }
  return '';
}

/**
 * validate rejects malformed requests before spending a network round trip —
 * and, more importantly, before spending money.
 */
function validate(req: Request): void {
  // Loose check on purpose: plain-JS callers can smuggle undefined past the
  // types, and that must fail here, not as a provider 400.
  if (!req.model) {
    throw new Error('openrouter.complete: Request.model is required');
  }
  if (req.messages.length === 0) {
    throw new Error('openrouter.complete: Request.messages is empty');
  }
  req.messages.forEach((m, i) => {
    if (m.role !== 'system' && m.role !== 'user' && m.role !== 'assistant') {
      throw new Error(`openrouter.complete: messages[${i}]: unknown role "${String(m.role)}"`);
    }
    if (m.parts.length === 0) {
      throw new Error(`openrouter.complete: messages[${i}]: no content parts`);
    }
    m.parts.forEach((p, j) => {
      if (isEmpty(p)) {
        throw new Error(
          `openrouter.complete: messages[${i}].parts[${j}]: neither text nor image — build parts with textPart or imagePart`,
        );
      }
    });
  });
  if (req.responseSchema !== undefined && req.responseSchema.name === '') {
    throw new Error('openrouter.complete: responseSchema.name is required by the provider API');
  }
  // Checked here rather than only in toParams so that a contradictory
  // reasoning budget costs nothing: the request never leaves.
  validateReasoning(req.reasoning);
  // The ceiling is OpenRouter's, so it is enforced by OpenRouter's adapter
  // rather than by the vendor-neutral contract.
  if (req.reasoning?.maxTokens !== undefined && req.reasoning.maxTokens > MAX_REASONING_TOKENS) {
    throw new Error(
      `openrouter.complete: Reasoning.maxTokens ${req.reasoning.maxTokens} exceeds OpenRouter's documented ceiling of ${MAX_REASONING_TOKENS}`,
    );
  }
}

/**
 * toParams renders the wire body.
 *
 * Provider routing and the reasoning budget are OpenRouter extensions, not
 * part of the OpenAI schema. They are sent regardless of baseURL, and that is
 * an assumption rather than a verified fact: it holds if the endpoint ignores
 * fields it does not recognise, which OpenAI has done in practice but does
 * not promise. If you point baseURL somewhere other than OpenRouter AND set
 * either field, verify with one real call before trusting it — a golden test
 * here cannot tell you what a third-party endpoint does with an extra key.
 */
function toParams(req: Request): Record<string, unknown> {
  const params: Record<string, unknown> = {
    model: req.model,
    messages: toSdkMessages(req.messages),
  };

  const s = req.responseSchema;
  if (s !== undefined) {
    const jsonSchema: Record<string, unknown> = {
      name: s.name,
      schema: s.schema,
      strict: strictEnabled(s),
    };
    if (s.description !== undefined && s.description !== '') {
      jsonSchema['description'] = s.description;
    }
    params['response_format'] = { type: 'json_schema', json_schema: jsonSchema };
  }

  if (req.temperature !== undefined) {
    params['temperature'] = req.temperature;
  }
  if (req.maxTokens !== undefined) {
    params['max_tokens'] = req.maxTokens;
  }

  // The provider object is emitted when EITHER routing field is set. Gating
  // it on providerOrder alone would silently drop allowFallbacks: a caller
  // who asked not to be routed elsewhere — the whole point of the field —
  // would get the router's default of yes, and nothing would say so.
  const hasOrder = req.providerOrder !== undefined && req.providerOrder.length > 0;
  if (hasOrder || req.allowFallbacks !== undefined) {
    const routing: Record<string, unknown> = {};
    if (hasOrder) {
      routing['order'] = req.providerOrder;
    }
    // Sent explicitly whenever an order is pinned, because the caller's
    // intent there is "these, and here is what I think about substitutes";
    // sent alone when that is all that was asked for.
    if (req.allowFallbacks !== undefined) {
      routing['allow_fallbacks'] = req.allowFallbacks;
    } else if (hasOrder) {
      routing['allow_fallbacks'] = true;
    }
    params['provider'] = routing;
  }

  const reasoning = toReasoningField(req.reasoning);
  if (reasoning !== undefined) {
    params['reasoning'] = reasoning;
  }

  return params;
}

/**
 * toReasoningField renders the reasoning budget in the router's shape, or
 * undefined when nothing was asked for.
 *
 * Sent as the router's `reasoning` object rather than as OpenAI's top-level
 * `reasoning_effort`, even though the SDK has a typed field for the latter.
 * Two reasons: the object is the only spelling that can carry max_tokens and
 * exclude, so one code path covers every case; and it accepts the levels the
 * router adds beyond OpenAI's own set ("max", "xhigh", "none"). Mixing both
 * spellings in one request would leave the precedence up to whichever
 * endpoint served it.
 */
function toReasoningField(r: Request['reasoning']): Record<string, unknown> | undefined {
  if (reasoningIsZero(r)) {
    return undefined;
  }
  const field: Record<string, unknown> = {};
  if (r!.effort !== undefined) {
    field['effort'] = r!.effort;
  } else if (r!.maxTokens !== undefined) {
    field['max_tokens'] = r!.maxTokens;
  } else if (r!.enabled !== undefined) {
    field['enabled'] = r!.enabled;
  }
  // Orthogonal to the three above, and meaningful on its own: "reason as you
  // normally would, just do not send the text back".
  if (r!.exclude === true) {
    field['exclude'] = true;
  }
  return field;
}

function toSdkMessages(messages: Message[]): unknown[] {
  return messages.map((m, i) => {
    // A single text part collapses to the plain-string form. Not merely
    // cosmetic: it is the shape the reference consumers already send, so
    // keeping it byte-identical means their golden request bodies survive a
    // migration.
    if (m.parts.length === 1 && m.parts[0]!.kind === 'text') {
      return { role: m.role, content: m.parts[0]!.text };
    }

    // Multi-part content is only defined for user messages in the API.
    if (m.role !== 'user') {
      throw new Error(
        `openrouter.complete: messages[${i}]: role "${m.role}" cannot carry multiple content parts`,
      );
    }

    return {
      role: 'user',
      content: m.parts.map((p) =>
        p.kind === 'text'
          ? { type: 'text', text: p.text }
          : { type: 'image_url', image_url: { url: p.imageUrl } },
      ),
    };
  });
}
