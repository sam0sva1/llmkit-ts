/**
 * The vendor-neutral contract for talking to an LLM.
 *
 * Nothing here names a vendor: concrete adapters live in subpaths
 * (`@sam0sva1/llmkit/provider/openrouter`). That split is deliberate — the Go
 * original was extracted from three projects whose clients each leaked a
 * vendor's name into types their handlers depended on. Keeping the contract
 * clean is what lets a second adapter appear later without touching call
 * sites.
 *
 * The shape of Request is the union of what the reference consumers need, not
 * the intersection: a text-only prompt with a JSON schema, a system prompt
 * plus an image, explicit temperature and token budgets, and provider routing.
 */

export type Role = 'system' | 'user' | 'assistant';

/**
 * Part is one piece of a message's content — either text or an image, never
 * both and never neither.
 *
 * A discriminated union plus throwing constructors holds that invariant by
 * construction; `isEmpty` exists for the one state a cast can still smuggle
 * in, which adapters must reject rather than silently send.
 */
export type Part =
  | { readonly kind: 'text'; readonly text: string }
  | { readonly kind: 'image'; readonly imageUrl: string };

/** textPart builds a text content part. */
export function textPart(text: string): Part {
  if (text === '') {
    throw new Error('llmkit/provider: textPart: text is empty');
  }
  return { kind: 'text', text };
}

/**
 * imagePart builds an image content part. url may be a data: URL (base64
 * inline, which is how a locally-read file is sent) or an https: URL.
 */
export function imagePart(url: string): Part {
  if (url === '') {
    throw new Error('llmkit/provider: imagePart: url is empty');
  }
  return { kind: 'image', imageUrl: url };
}

/**
 * isEmpty reports whether a part carries nothing — reachable only through a
 * cast, since the constructors refuse empty content. The single named check
 * for the "neither text nor image" invariant, like Go's Part.IsZero; adapters
 * must reject such parts rather than silently sending empty content.
 */
export function isEmpty(part: Part): boolean {
  if (part.kind === 'text') {
    return part.text === '' || part.text === undefined;
  }
  if (part.kind === 'image') {
    return part.imageUrl === '' || part.imageUrl === undefined;
  }
  return true;
}

/** Message is one turn of the conversation. */
export interface Message {
  role: Role;
  parts: Part[];
}

/**
 * system builds a system-role message. Not every consumer uses a system
 * prompt; Message carries an explicit role rather than the contract assuming
 * "one user message".
 */
export function system(text: string): Message {
  return { role: 'system', parts: [textPart(text)] };
}

/** userText builds a user message from a single text part — the common case. */
export function userText(text: string): Message {
  return { role: 'user', parts: [textPart(text)] };
}

/**
 * user builds a user message from arbitrary parts, which is how a multimodal
 * request (text plus one or more images) is expressed.
 */
export function user(...parts: Part[]): Message {
  return { role: 'user', parts };
}

/**
 * ResponseSchema requests structured output constrained to a JSON Schema, and
 * carries the decoder for the answer.
 *
 * `schema` is a plain JSON Schema value and `decode` is a plain function on
 * purpose: no schema library appears in this contract, so the library that
 * produced them (see `@sam0sva1/llmkit/schema`, which builds both from a zod
 * type) can never pin this package's semver. Adapters send name, description,
 * schema and strict; only `run` calls decode.
 */
export interface ResponseSchema<T = unknown> {
  /**
   * Name is required by the provider API. It is not derivable from a
   * TypeScript type — schema.response binds the two together at the one call
   * site where both are known.
   */
  name: string;
  description?: string;
  /** A plain JSON Schema value, normally from schema.response. */
  schema: unknown;
  /**
   * Strict enables constrained decoding. undefined means TRUE: a caller who
   * simply forgot the field must not silently get unconstrained output while
   * every schema test still passes.
   */
  strict?: boolean;
  /** decode turns the parsed (unknown) JSON value into T, throwing on mismatch. */
  decode: (value: unknown) => T;
}

/** strictEnabled reports the effective value of ResponseSchema.strict. */
export function strictEnabled(schema: ResponseSchema<unknown> | undefined): boolean {
  return schema?.strict ?? true;
}

/**
 * ReasoningEffort is a coarse reasoning budget.
 *
 * Not a vendor concept — the levels are the ones the router documents,
 * including the two above "high" and the explicit "none"; a shorter list
 * would silently reject settings that work.
 *
 * Roughly what each buys, per the router's documentation: max and xhigh ~95%
 * of the available budget, high ~80%, medium ~50%, low ~20%, minimal ~10%.
 * `minimal` is the right setting when the prompt already carries the
 * reasoning in the open — a schema with explicit reasoning fields, for
 * instance — because a hidden chain of thought then repeats work already
 * being done where you can see it.
 */
export type ReasoningEffort = 'none' | 'minimal' | 'low' | 'medium' | 'high' | 'xhigh' | 'max';

const REASONING_EFFORTS: readonly ReasoningEffort[] = [
  'none',
  'minimal',
  'low',
  'medium',
  'high',
  'xhigh',
  'max',
];

/**
 * MAX_REASONING_TOKENS is the ceiling OpenRouter documents for a direct token
 * budget.
 *
 * Declared here so a caller can check against it, but NOT enforced here: it
 * is one router's limit, and this contract has no business refusing a budget
 * that some future endpoint accepts. The openrouter adapter enforces it,
 * which is where the limit is actually true.
 */
export const MAX_REASONING_TOKENS = 128_000;

/**
 * Reasoning controls the reasoning budget for one request.
 *
 * The three ways to ask are mutually exclusive, because they are three
 * spellings of one setting and providers disagree about which wins:
 *
 * - `effort` — a level. Typically OpenAI and Grok models.
 * - `maxTokens` — a number. Typically Anthropic, Gemini and Qwen models.
 * - `enabled` — "reason, with your defaults". Broadly accepted.
 *
 * "Typically" is doing real work in those lines: support is per MODEL, not
 * per vendor. Check the model's capability metadata rather than trusting the
 * vendor's name.
 *
 * `exclude` is orthogonal and may accompany any of them: the tokens are still
 * spent and billed, only the reasoning text is kept out of the payload.
 */
export interface Reasoning {
  /** effort selects a coarse budget. undefined means unset. */
  effort?: ReasoningEffort;
  /**
   * maxTokens caps reasoning tokens directly, for providers that take a
   * number rather than a level. undefined means unset.
   *
   * Provider-specific rules around this number are documented rather than
   * enforced, because the contract does not know which endpoint will serve
   * the request: Anthropic requires at least 1024 and requires the request's
   * overall maxTokens to exceed this budget, while Gemini accepts smaller
   * values. See MAX_REASONING_TOKENS for the ceiling, which the adapter
   * enforces.
   */
  maxTokens?: number;
  /**
   * enabled asks for reasoning at the provider's default budget. undefined
   * means unset. Use it when "think, but I have no opinion on how hard" is
   * what you mean — otherwise prefer effort or maxTokens, which say so
   * explicitly.
   */
  enabled?: boolean;
  /**
   * exclude asks the provider to leave the reasoning text out of the
   * response. The tokens are still spent and still billed; this only keeps
   * them out of the payload. Response.reasoning is empty when it is set.
   */
  exclude?: boolean;
}

/** reasoningIsZero reports whether r asks for nothing at all. */
export function reasoningIsZero(r: Reasoning | undefined): boolean {
  return (
    r === undefined ||
    (r.effort === undefined && r.maxTokens === undefined && r.enabled === undefined && !r.exclude)
  );
}

/**
 * validateReasoning throws with the reason r cannot be sent.
 *
 * Checked before the request leaves, because every one of these mistakes is
 * otherwise discovered as a provider error that does not say which field
 * caused it — or, worse, silently resolved one way by one provider and
 * another way by the next.
 */
export function validateReasoning(r: Reasoning | undefined): void {
  if (r === undefined) {
    return;
  }

  const set: string[] = [];
  if (r.effort !== undefined) {
    set.push('effort');
  }
  if (r.maxTokens !== undefined) {
    set.push('maxTokens');
  }
  if (r.enabled !== undefined) {
    set.push('enabled');
  }
  if (set.length > 1) {
    throw new Error(
      `llmkit/provider: Reasoning: ${set.join(' and ')} are mutually exclusive, set at most one`,
    );
  }

  if (r.effort !== undefined && !REASONING_EFFORTS.includes(r.effort)) {
    throw new Error(
      `llmkit/provider: Reasoning.effort "${r.effort}" is not one of none, minimal, low, medium, high, xhigh, max`,
    );
  }

  // Only the provider-independent check belongs here. A non-positive budget
  // is meaningless everywhere; a ceiling is one endpoint's rule.
  if (r.maxTokens !== undefined && r.maxTokens <= 0) {
    throw new Error(`llmkit/provider: Reasoning.maxTokens must be positive, got ${r.maxTokens}`);
  }
}

/** Request is one completion request. Treat it as read-only once built. */
export interface Request {
  /** The provider's model identifier, used verbatim. */
  model: string;

  messages: Message[];

  /** When set, requests structured output. */
  responseSchema?: ResponseSchema<unknown>;

  /**
   * providerOrder and allowFallbacks are provider-specific (OpenRouter
   * upstream routing). They live in the neutral Request rather than behind an
   * extension mechanism because every reference consumer uses OpenRouter
   * today. Adapters that do not understand these fields MUST ignore them
   * rather than error — that keeps them additive, not breaking.
   */
  providerOrder?: string[];
  /**
   * Provider-specific; implementations may ignore it. undefined means true
   * when providerOrder is non-empty.
   */
  allowFallbacks?: boolean;

  /**
   * temperature and maxTokens are undefined when the provider default should
   * apply — 0 is a meaningful setting for both, so "unset" must stay
   * distinguishable from it.
   *
   * Reasoning models often reject temperature outright: setting it there is
   * not a tuning knob but an error waiting to happen.
   */
  temperature?: number;
  maxTokens?: number;

  /**
   * reasoning bounds the hidden reasoning a reasoning model spends before
   * answering. undefined leaves the provider default, which is not cheap:
   * measured on one model, 72–83% of every response's completion tokens were
   * hidden reasoning, swinging between 516 and 1448 tokens across
   * byte-identical requests — simultaneously the bill and the latency tail.
   */
  reasoning?: Reasoning;
}

/** Usage reports token consumption. */
export interface Usage {
  promptTokens: number;
  completionTokens: number;
  totalTokens: number;

  /**
   * reasoningTokens is the part of completionTokens that went on hidden
   * reasoning. It is a SUBSET of completionTokens, never an addition to it —
   * providers bill reasoning as output — so summing the two double counts.
   *
   * Zero when the provider does not report a breakdown, which is
   * indistinguishable from a model that did no reasoning. Left ambiguous on
   * purpose.
   */
  reasoningTokens: number;
}

/**
 * Response is the result of a completion.
 *
 * It is immutable once returned: adapters must not retain or mutate it, so
 * callers may safely capture it in a concurrent task.
 */
export interface Response {
  content: string;

  /**
   * model is what actually answered, which is often more specific than what
   * was requested (a dated snapshot id for a floating alias). Callers that
   * need to know whether a fallback was used must not infer it by comparing
   * this against the requested model — see run.runWithFallback.
   */
  model: string;

  usage: Usage;

  /**
   * finishReason distinguishes a complete answer from a truncated one.
   * "length" means maxTokens cut the response off mid-way, which downstream
   * shows up as unparseable JSON — indistinguishable from a broken model
   * unless this is surfaced. Empty when the provider did not report one.
   */
  finishReason: string;

  /**
   * provider names the upstream that actually served the request, when the
   * endpoint reports one.
   *
   * This is the only way to know that providerOrder was honoured rather than
   * quietly ignored — the request body proves what was asked for, not what
   * happened. Compare it case-insensitively: a consumer asking for "openai"
   * is served by "OpenAI" — the router matches names loosely and reports them
   * canonically.
   *
   * Empty when the endpoint does not report it, which is not the same as
   * "the routing was ignored": an endpoint that never reports cannot be
   * checked.
   */
  provider: string;

  /**
   * reasoning is the model's hidden reasoning in plain text, when the
   * provider returned it. Empty when reasoning was excluded, when the model
   * did none, or when the provider does not send it back.
   *
   * Do not treat this as an audit trail of how the answer was produced: some
   * providers return a condensed summary whose length does not match
   * usage.reasoningTokens.
   */
  reasoning: string;
}

/** truncated reports whether the response was cut short by a token limit. */
export function truncated(r: Response | undefined): boolean {
  return r !== undefined && r.finishReason === 'length';
}

export interface CompleteOptions {
  /** Cooperative cancellation for the single call. */
  signal?: AbortSignal;
}

/**
 * Provider is the single abstraction consumers depend on.
 *
 * Consumers may alias it locally to keep their own narrow-interface
 * convention, but there is no reason to redeclare the method set: doing so in
 * three projects is how the duplication the Go original removes got started.
 */
export interface Provider {
  complete(req: Request, opts?: CompleteOptions): Promise<Response>;
}
