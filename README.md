# llmkit (TypeScript)

Shared LLM plumbing for Node services: a vendor-neutral provider contract,
strict JSON-schema structured outputs via zod, tolerant JSON extraction from
model answers, and prompt/schema version tags. The TypeScript port of
[`github.com/sam0sva1/llmkit`](../llmkit-go) — same architecture, same
boundary rules, adapted where the languages genuinely differ.

Requires Node ≥ 22, ESM. zod ≥ 4.5 is a **peerDependency**: your schemas are
built with _your_ zod and handed to this library, so there must be exactly one
copy.

```
npm install <git url of this repo>   # `prepare` builds dist on install
```

## Packages (subpath exports)

| Import                                 | What it does                                                                                   |
| -------------------------------------- | ---------------------------------------------------------------------------------------------- |
| `@sam0sva1/llmkit/provider`            | The request/response contract. No vendor names appear here.                                    |
| `@sam0sva1/llmkit/provider/openrouter` | The only subpath that names a vendor; speaks to any OpenAI-compatible endpoint via `baseURL`.  |
| `@sam0sva1/llmkit/parse`               | Pull JSON out of a model's answer — markdown fences, surrounding prose, decoy braces.          |
| `@sam0sva1/llmkit/schema`              | Build a strict-mode-safe `ResponseSchema` from a zod type; check hand-written schemas.         |
| `@sam0sva1/llmkit/promptver`           | Short, collision-resistant version tags for prompts and schemas.                               |
| `@sam0sva1/llmkit/model`               | Which model to call (`Ref`), and separately what it costs (`Priced`).                          |
| `@sam0sva1/llmkit/run`                 | The one call sequence: call, decode, optionally fall back to a second model.                   |
| `@sam0sva1/llmkit/evalharness`         | Resumable model benchmarks: cases × candidates, per-job persistence, retries, judging, report. |

## One call

```ts
const client = new OpenRouterClient({ apiKey: process.env.LLM_API_KEY!, appName: 'MyService' });

const analysis = z.strictObject({
  intent: z.string(),
  note: z.string().nullable(),
});

const { value, response: raw } = await run(
  client,
  applyRef(myModel, {
    model: '',
    messages: [system('You are a careful language tutor.'), userText(prompt)],
    responseSchema: response(analysis, 'analysis'),
  }),
);
```

`raw` carries what belongs in your database next to the result: which
model actually answered, the token usage, the finish reason. Complete,
compiling versions of this and everything below are in
[`example.test.ts`](example.test.ts) — it is a test file on purpose: the
compiler checks the documented usage, where a README snippet drifts silently.

## Things worth knowing before you use it

**Use `z.strictObject`, never plain `z.object`; `.nullable()`, never
`.optional()`.** `schema.response()` throws at construction otherwise, naming
the offending path. Both rules guard silent failures: an `.optional()` field
drops out of `required` and strict mode rejects the schema with an error that
names no field; a plain `z.object` emits the _identical_ JSON Schema but
silently **strips** unknown keys at decode time, hiding model/schema
disagreements. Construction-time enforcement replaces the Go convention of a
per-consumer `MissingRequired` test.

**Refinement constraints (`.min()`, `.regex()`, …) travel to the provider as
`minLength`/`pattern`/…** Support for them in strict structured outputs varies
by provider behind the router. The library does not strip them silently — they
are yours to verify (the live tests include one such schema).

**A missing `responseSchema` is an error, not a plain call.** `run` rejects
before touching the network. Sending no schema would leave the output
unconstrained while every call site still looked correct.

**Errors from `run` are `RunError` and still carry the `response` when an
answer was received.** A response that failed to decode was still billed;
persist its usage. `usedFallback` on the error says how far the fallback got.

**On a reasoning model, set `reasoning` on purpose.** Left at the provider
default, hidden reasoning was 72–83% of every response's completion tokens in
one measured case. `effort`, `maxTokens` and `enabled` are three spellings of
one setting and are mutually exclusive — a request carrying two of them is
rejected before it is sent. `exclude` is orthogonal. `minimal` is the right
level when the prompt already carries the reasoning in the open.

**`usage.reasoningTokens` is part of `completionTokens`, not an addition to
it.** Summing the two double counts. Zero means the provider sent no
breakdown, which is indistinguishable from a model that did no reasoning.

**`response.provider` is how you know `providerOrder` was honoured.** Compare
it case-insensitively — the router matches names loosely and reports them
canonically.

**Extension fields are sent whatever `baseURL` says.** Routing and the
reasoning budget travel as OpenRouter's `provider`/`reasoning` body objects.
An endpoint that validates its body strictly would reject them rather than
ignore them. Pointing `baseURL` elsewhere _and_ setting either field is the
one combination to verify with a real call before trusting.

**`runWithFallback` costs one call in the common case.** The second model is
tried only when the first outright fails, and skipped entirely when the
caller's `AbortSignal` is already aborted — the retry would be doomed too.

**`promptver.hash` tags are byte-identical to the Go library's** for the same
text — a service migrating between the two keeps its historical tags.
`hashJson` is **not** cross-language (key order differs); treat schema tags as
per-language. There is no `MustHashJSON`: `hashJson` already throws.

**Not ported from Go, deliberately:** `run`'s `Lenient` option (it existed for
consumers migrating off a permissive decoder; strictness here is a
construction-time guarantee of `schema.response`) and `parse.UnmarshalStrict`
(the zod decoder owns field strictness; `parse` only finds the value's
boundary).

## Live tests

Unit tests never touch the network. The live suite is the release gate — the
only coverage of vision, end-to-end strict schemas (constraints included), and
the reasoning budget:

```
make test-live          # reads LLM_API_KEY from .env (copy .env.example)
```

or, without a `.env`:

```
LLMKIT_LIVE=1 LLM_API_KEY=... npm test
```

## Where to look

| Question                                    | Read                                               |
| ------------------------------------------- | -------------------------------------------------- |
| How do I actually call it                   | [`example.test.ts`](example.test.ts) — it compiles |
| What belongs in the library, how to test it | [RULES.md](RULES.md)                               |
| The Go original and its design log          | [`../llmkit-go`](../llmkit-go)                     |

## License

MIT.
