# RULES

Why these rules exist: this library is the TypeScript port of
`github.com/sam0sva1/llmkit`, which was extracted from three Go projects whose
LLM code had converged independently and then drifted apart. Every rule below
either keeps that drift from coming back or preserves something learned the
expensive way — see the Go repository's RULES.md for the original incidents.

## What goes in, and what stays out

**1. Something belongs in the library when both hold:** it contains no domain
vocabulary, _and_ at least one consumer needs it today while a second is
named. "Two projects might want this eventually" is a guess with extra steps.

**2. These stay in the project, always:** prompts, fixture shape, quality
criteria, judging prompts, per-case report rendering, domain dictionaries, and
domain persistence. The library is the mechanism; the judgement is yours.

**3. Vendor names live only in the adapter subpath**
(`provider/openrouter`), never in the contract (`provider`).
Provider-specific _fields_ in the shared `Request` are allowed, but each must
carry a doc comment saying it is specific and that implementations may ignore
it — `providerOrder` and `allowFallbacks` are the current examples.

**4. Never re-export another SDK's types from a public signature.** Doing so
pins this library's semver to that SDK's major version. `provider.Response`
exists precisely so that openai-node types appear in no signature here.

**5. No personal data in this repository.** Consumers' fixtures include real
diary entries and self-reports. They stay in the consumers' repositories.

**6. Dependencies: `openai` is the only runtime dependency; `zod` is a
peerDependency (^4.5) plus a devDependency for tests.** zod is a peer because
consumers pass _their_ zod schemas into `schema.response` — a second copy
would break `z.toJSONSchema` over foreign schema objects and `instanceof`
across the boundary. The list does not grow without an explicit, written
reason. No database dependency, ever.

**7. `provider.Response` is immutable once returned.** Adapters must not
retain or mutate it; callers may safely capture it in concurrent tasks.

## Writing tests

**1. Unit tests never reach the network.** The adapter tests inject a
capturing `fetch`; `run` tests use a fake `Provider`.

**2. Live tests sit behind `LLMKIT_LIVE=1` and skip by default.** They must
all pass before tagging a release — they are the only coverage of vision, the
end-to-end strict schema (refinement constraints included), and the reasoning
budget. A live assertion must be **deterministic in practice**, not merely
likely: the reasoning test compares `none` against `max` (measured contrast 0
vs ~70 tokens), because `minimal` vs `high` once failed on correct code, and
an ignored test is worse than none.

**3. Every structured-output type goes through `schema.response(...)`, which
must not throw at startup.** That is the ported form of Go's
`MissingRequired` test convention: `.optional()` fields and non-strict objects
are rejected at construction, with paths. Hand-written JSON Schemas that
bypass `response()` get a test asserting `missingRequired(...)` and
`looseObjects(...)` are both empty.

**4. Every version hash gets a test for sensitivity to _every_ part it
covers**, and `promptver.hash` additionally has byte-parity fixtures against
the Go implementation (regenerate them from Go, never from this library).

**5. Each of the three reference call shapes has a golden test of the
complete outgoing request body** (`golden.test.ts`, fixtures under
`testdata/`). Asserting on the wire JSON rather than on SDK types is what
makes the test survive an SDK rename while still failing on wire-format
changes. Regenerate with `UPDATE_GOLDEN=1` and read the diff before
committing.

**6. Table-driven tests wherever the surface is enumerable** — parse forms,
validation rejections, reasoning spellings.

**7. After making a test pass, break the implementation and confirm the test
fails.** This mutation check caught multiple tests in the Go repository that
asserted less than they claimed. A green run is not evidence that a test
gates anything.

**8. Timeout behavior is tested with a never-resolving `fetch` and a small
real budget** — vitest's fake timers do not intercept `AbortSignal.timeout`.
