# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

`@sam0sva1/llmkit` — the TypeScript port of `github.com/sam0sva1/llmkit`
(sibling directory `../llmkit-go`): a shared LLM layer for Node services.
ESM-only, Node ≥ 22. Delivered as a git dependency; `prepare` builds `dist/`
on install.

## Commands

```bash
npm test                      # vitest; unit tests never reach the network
npx vitest run src/parse      # one package
npx vitest run src/parse -t "name"   # one test
npm run typecheck             # tsc --noEmit
npm run fmt-check             # prettier (CI gate); npm run fmt to fix
npm run build                 # tsc -p tsconfig.build.json → dist/
UPDATE_GOLDEN=1 npx vitest run src/provider/openrouter/golden.test.ts  # regenerate fixtures — read the diff
make test-live                # live suite, the release gate; key comes from .env (see .env.example)
LLMKIT_LIVE=1 LLM_API_KEY=... npm test   # the same without a .env
```

CI (`.github/workflows/ci.yml`): Node 22 + 24, fmt-check / typecheck / test / build.

## Architecture

Subpath exports mirror the Go package map: `provider` (vendor-neutral
contract — no vendor names, no SDK types in signatures), `provider/openrouter`
(the only vendor-naming subpath; openai SDK lives ONLY here),
`parse` (JSON boundary extraction — a hand-written tokenizer that
distinguishes "truncated answer" from "not a value"), `schema` (zod lives
ONLY here; `response()` validates strictness on the zod def tree at
construction), `promptver` (`hash` is byte-compatible with Go; `hashJson` is
not), `model` (`Ref` vs `Priced`), `run` (`run`/`runWithFallback`, errors are
`RunError` carrying `response` and `usedFallback`), `evalharness`
(`Suite`/`execute`: cases × candidates, per-job atomic persistence, resume,
retries, judging, markdown report — `jobKey` is byte-compatible with Go,
`paramsFingerprint` is not, so run directories are per-language).

Dependency policy: `openai` in dependencies; `zod` in peerDependencies (^4.5,
consumers pass their own schemas in) + devDependencies. The list does not
grow without a written reason.

Read `RULES.md` before adding anything — boundary rules and test conventions
(mutation checks, golden bodies, no-network units, live gate) are enforced,
not aspirational. Deliberate deviations from the Go original (no `Lenient`,
no `UnmarshalStrict`, no `MustHashJSON`, construction-time strictness) are
documented in README.md — do not "fix" them back into parity.

The port plan and decisions: `~/.claude/plans/llmkit-ts/main.md`. `evalharness`
(phase 2) was ported 2026-08-29 from the notes in
`~/.claude/plans/llmkit-ts/evalharness-port-notes.md` — resumable model
benchmarks: suite/store/judge/report/fingerprint/env in `src/evalharness/`,
first consumer is manmon's eval suite. Persisted Result JSON matches the Go
shape field-for-field, but run directories are per-language
(paramsFingerprint float formatting differs). Deliberate deviation from Go:
a throw from the project's run() is treated as an attempt failure (retried),
not a panic-equivalent — TS cannot distinguish the two; return `{raw, error}`
instead of throwing when the provider answered, or billing is lost.
