import { mkdtemp, readFile, readdir, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';

import type { Priced } from '../model/index.js';
import type { Provider, Request, Response } from '../provider/index.js';
// Public surface comes from index.js; internal plumbing is imported from its
// modules directly — deliberately NOT re-exported (each index export is a
// semver commitment).
import {
  ExecuteError,
  configFromEnv,
  execute,
  passed,
  validate,
  withDefaults,
  type Case,
  type Report,
  type Result,
  type Suite,
} from './index.js';
import {
  isSafePathSegment,
  jobFileName,
  jobKey,
  paramsFingerprint,
  sanitizeSegment,
} from './fingerprint.js';
import { verdictKey } from './judge.js';
import { percentile, renderMarkdown, summarize } from './report.js';
import { backoffDelay, retry, zeroUsage } from './retry.js';

// ---------------------------------------------------------------------------
// Fixtures

class TestCase implements Case {
  constructor(
    private theId: string,
    private content: string,
  ) {}
  id(): string {
    return this.theId;
  }
  fingerprint(): string {
    return this.content === '' ? '' : `fp-${this.content}`;
  }
}

interface Parsed {
  answer: string;
}

const modelA: Priced = { slug: 'vendor/model-a', name: 'A', priceInPerM: 1, priceOutPerM: 2 };
const modelB: Priced = { slug: 'vendor/model-b', name: 'B', priceInPerM: 1, priceOutPerM: 2 };

const oneUsage = { promptTokens: 100, completionTokens: 50, totalTokens: 150, reasoningTokens: 0 };

function okResponse(content: string): Response {
  return {
    content,
    model: 'vendor/model-a-snap',
    usage: { ...oneUsage },
    finishReason: 'stop',
    provider: 'Alpha',
    reasoning: '',
  };
}

/** Provider returning canned content; counts calls. */
function fakeProvider(content = '{"answer":"ok"}'): Provider & { calls: number } {
  const p = {
    calls: 0,
    complete(_req: Request): Promise<Response> {
      p.calls++;
      return Promise.resolve(okResponse(content));
    },
  };
  return p;
}

let dir: string;
beforeEach(async () => {
  dir = await mkdtemp(join(tmpdir(), 'evalharness-'));
});
afterEach(async () => {
  await rm(dir, { recursive: true, force: true });
});

function baseSuite(
  provider: Provider,
  cases = [new TestCase('c1', 'one')],
): Suite<TestCase, Parsed> {
  return {
    name: 'demo',
    cases,
    candidates: [modelA],
    provider,
    resultsDir: dir,
    config: { runId: 'run1', noJudge: true },
    // The contract shape: return raw ALONGSIDE the parse error, never throw
    // past it — raw carries the billing for a failed-to-parse response.
    run: async (p, _c, m) => {
      const raw = await p.complete({ model: m.slug, messages: [] });
      try {
        return { parsed: JSON.parse(raw.content) as Parsed, raw };
      } catch (err) {
        return { raw, error: err };
      }
    },
    score: (_c, r) => (r === null || r.answer === 'ok' ? [] : [`bad answer: ${r.answer}`]),
    suiteFingerprint: 'sfp1',
    runVersion: 'v1',
  };
}

// ---------------------------------------------------------------------------

describe('fingerprint', () => {
  const c = new TestCase('case-1', 'alpha');

  it('jobKey is sensitive to every input part', () => {
    const base = jobKey(modelA, 'sfp', 'v1', c);
    expect(jobKey({ slug: 'other' }, 'sfp', 'v1', c)).not.toBe(base);
    expect(jobKey({ ...modelA, providerOrder: ['X'] }, 'sfp', 'v1', c)).not.toBe(base);
    expect(jobKey(modelA, 'sfp2', 'v1', c)).not.toBe(base);
    expect(jobKey(modelA, 'sfp', 'v2', c)).not.toBe(base);
    expect(jobKey(modelA, 'sfp', 'v1', new TestCase('case-2', 'alpha'))).not.toBe(base);
    expect(jobKey(modelA, 'sfp', 'v1', new TestCase('case-1', 'beta'))).not.toBe(base);
    // Full sha256 hex — never truncated: a collision reads a foreign paid result.
    expect(base).toMatch(/^[0-9a-f]{64}$/);
  });

  it('length-prefixing distinguishes ("ab","c") from ("a","bc") shapes', () => {
    const k1 = jobKey({ slug: 'ab' }, 'c', 'v', c);
    const k2 = jobKey({ slug: 'a' }, 'bc', 'v', c);
    expect(k1).not.toBe(k2);
  });

  it('paramsFingerprint distinguishes unset from every set value, and reasoning shapes', () => {
    const base: Request = { model: 'm', messages: [] };
    const digests = [
      paramsFingerprint(base),
      paramsFingerprint({ ...base, temperature: 0 }),
      paramsFingerprint({ ...base, temperature: 1 }),
      paramsFingerprint({ ...base, maxTokens: 100 }),
      paramsFingerprint({ ...base, allowFallbacks: false }),
      paramsFingerprint({ ...base, reasoning: { effort: 'minimal' } }),
      paramsFingerprint({ ...base, reasoning: { maxTokens: 128 } }),
      paramsFingerprint({ ...base, reasoning: { exclude: true } }),
    ];
    expect(new Set(digests).size).toBe(digests.length);
  });

  it('sanitizeSegment maps unsafe chars, trims leading dots, never returns empty', () => {
    expect(sanitizeSegment('vendor/model:a')).toBe('vendor-model-a');
    expect(sanitizeSegment('...hidden')).toBe('hidden');
    expect(sanitizeSegment('///')).toBe('---'); // lossy is fine — the key carries uniqueness
    expect(sanitizeSegment('...')).toBe('unnamed');
    expect(sanitizeSegment('x'.repeat(100))).toHaveLength(60);
  });

  it('jobFileName keeps uniqueness in the key even when readable parts collide', () => {
    const key = 'k'.repeat(64);
    expect(jobFileName({ slug: 'a/b' }, c, key)).toBe(`a-b__case-1__${key}.json`);
  });

  it('isSafePathSegment rejects traversal and hidden names', () => {
    for (const bad of ['', '.', '..', '.hidden', 'a/b', 'a\\b', 'a..b']) {
      expect(isSafePathSegment(bad), bad).toBe(false);
    }
    expect(isSafePathSegment('run_2026')).toBe(true);
  });
});

describe('env', () => {
  it('withDefaults makes an empty config usable', () => {
    const cfg = withDefaults({});
    expect(cfg.concurrency).toBe(2);
    expect(cfg.attempts).toBe(3);
    expect(cfg.noJudge).toBe(false);
  });

  it('reads values with prefix and rejects malformed ones loudly', () => {
    const cfg = configFromEnv('X', { X_NO_JUDGE: '1', X_CONCURRENCY: '5', X_RUN_ID: 'r1' });
    expect(cfg.noJudge).toBe(true);
    expect(cfg.concurrency).toBe(5);
    expect(cfg.runId).toBe('r1');
    expect(() => configFromEnv('X', { X_NO_JUDGE: 'yes' })).toThrow(/not a boolean/);
    expect(() => configFromEnv('X', { X_ATTEMPTS: '0' })).toThrow(/at least 1/);
    expect(() => configFromEnv('X', { X_CONCURRENCY: 'many' })).toThrow(/not an integer/);
  });

  // Go's strconv.Atoi rejects these; Number() quietly accepts them, which
  // would turn a malformed value into a silent surprise instead of the loud
  // error the contract promises.
  it('rejects non-decimal integer spellings', () => {
    for (const bad of ['1e2', '0x10', ' 5', '5.', '5.0']) {
      expect(() => configFromEnv('X', { X_CONCURRENCY: bad }), bad).toThrow(/not an integer/);
    }
    expect(configFromEnv('X', { X_CONCURRENCY: '+5' }).concurrency).toBe(5);
  });

  // The env contract mirrors Go's strconv.ParseBool: the single-letter forms
  // are part of it, and a value it accepts must not become a loud error here.
  it('accepts the full Go ParseBool vocabulary', () => {
    expect(configFromEnv('X', { X_NO_JUDGE: 'T' }).noJudge).toBe(true);
    expect(configFromEnv('X', { X_NO_JUDGE: 'F' }).noJudge).toBe(false);
    expect(configFromEnv('X', { X_SKIP_ERRORS: 't' }).skipErrors).toBe(true);
    expect(configFromEnv('X', { X_SKIP_ERRORS: 'f' }).skipErrors).toBe(false);
  });
});

describe('validate', () => {
  it('rejects duplicates, empty fingerprints and missing fields before any call', () => {
    const p = fakeProvider();
    expect(() => validate({ ...baseSuite(p), name: 'a/b' })).toThrow(/safe path segment/);
    expect(() => validate({ ...baseSuite(p), cases: [] })).toThrow(/cases/);
    expect(() => validate({ ...baseSuite(p), suiteFingerprint: '' })).toThrow(/suiteFingerprint/);
    expect(() => validate({ ...baseSuite(p), runVersion: '' })).toThrow(/runVersion/);
    expect(() =>
      validate(baseSuite(p, [new TestCase('c1', 'x'), new TestCase('c1', 'y')])),
    ).toThrow(/duplicate case ID/);
    expect(() => validate(baseSuite(p, [new TestCase('c1', '')]))).toThrow(/empty fingerprint/);
  });

  // Two identical candidates share a jobKey and a file name: the same job is
  // dispatched and PAID twice, the second overwriting the first. Found by an
  // external review of the first consumer (a pasted duplicate in an env list).
  it('rejects duplicate candidates', () => {
    const p = fakeProvider();
    expect(() => validate({ ...baseSuite(p), candidates: [modelA, { ...modelA }] })).toThrow(
      /duplicate candidate/,
    );
    // Same slug pinned to different upstreams is a DIFFERENT candidate.
    expect(() =>
      validate({
        ...baseSuite(p),
        candidates: [modelA, { ...modelA, providerOrder: ['Alpha'] }],
      }),
    ).not.toThrow();
  });
});

describe('retry', () => {
  it('attempts is a TOTAL: attempts=1 calls exactly once', async () => {
    let calls = 0;
    await expect(
      retry(undefined, 1, async () => {
        calls++;
        throw new Error('nope');
      }),
    ).rejects.toThrow('nope');
    expect(calls).toBe(1);
  });

  it('succeeding on attempt 2 stops there', async () => {
    let calls = 0;
    await retry(undefined, 3, async () => {
      calls++;
      if (calls < 2) throw new Error('flaky');
    });
    expect(calls).toBe(2);
  });

  it('an aborted signal stops before calling and carries the last failure', async () => {
    const ctl = new AbortController();
    ctl.abort();
    let calls = 0;
    await expect(
      retry(ctl.signal, 3, async () => {
        calls++;
      }),
    ).rejects.toThrow(/cancelled/);
    expect(calls).toBe(0);
  });

  it('backoff doubles from 1s and caps at 30s', () => {
    expect(backoffDelay(1)).toBe(1000);
    expect(backoffDelay(2)).toBe(2000);
    expect(backoffDelay(5)).toBe(16_000);
    expect(backoffDelay(6)).toBe(30_000);
    expect(backoffDelay(50)).toBe(30_000);
  });
});

describe('report', () => {
  it('percentile is nearest-rank on a sorted array', () => {
    expect(percentile([], 0.5)).toBe(0);
    expect(percentile([10], 0.95)).toBe(10);
    expect(percentile([1, 2, 3, 4], 0.5)).toBe(2);
    expect(percentile([1, 2, 3, 4], 0.95)).toBe(4);
  });

  it('summarize keeps a fully-failed model in the table and excludes error latencies', () => {
    const c = new TestCase('c1', 'x');
    const results: Result<TestCase, Parsed>[] = [
      {
        model: modelA,
        case: c,
        response: { answer: 'ok' },
        raw: '',
        latencyMs: 100,
        usage: { ...oneUsage },
        costUsd: 0.1,
        attempts: 1,
        issues: [],
        errMsg: '',
      },
      {
        model: modelB,
        case: c,
        response: null,
        raw: '',
        latencyMs: 5000,
        usage: { ...oneUsage },
        costUsd: 0.2,
        attempts: 3,
        issues: [],
        errMsg: 'down',
      },
    ];
    const sums = summarize([modelA, modelB], results);
    expect(sums).toHaveLength(2);
    expect(sums[1]?.errors).toBe(1);
    expect(sums[1]?.p50Latency).toBe(0); // error latency measures failing, not answering
    expect(sums[1]?.retried).toBe(1);
    expect(sums[1]?.totalCost).toBeCloseTo(0.2);
  });

  it('optional columns appear only when they carry information', () => {
    const c = new TestCase('c1', 'x');
    const mk = (observations?: string[]): Result<TestCase, Parsed> => ({
      model: modelA,
      case: c,
      response: { answer: 'ok' },
      raw: '',
      latencyMs: 1,
      usage: zeroUsage(),
      costUsd: 0,
      attempts: 1,
      issues: [],
      observations,
      errMsg: '',
    });
    const s = baseSuite(fakeProvider());
    const plain: Report<TestCase, Parsed> = {
      runId: 'r',
      results: [mk()],
      summaries: summarize([modelA], [mk()]),
      verdicts: {},
      judgeUsage: zeroUsage(),
      judgeCostUsd: 0,
      markdown: '',
    };
    expect(renderMarkdown(s, plain)).not.toContain('Observed');

    const withObs = [mk(['long output'])];
    const rep: Report<TestCase, Parsed> = {
      ...plain,
      results: withObs,
      summaries: summarize([modelA], withObs),
    };
    expect(renderMarkdown(s, rep)).toContain('Observed');
  });
});

describe('execute: cancellation and failure isolation', () => {
  // A signal that is ALREADY aborted when execute starts must stop the run
  // before the first paid call — addEventListener alone never fires for a
  // pre-aborted signal, which is exactly how a whole matrix gets paid for
  // after the caller's timeout already elapsed.
  it('a pre-aborted signal costs zero provider calls', async () => {
    const p = fakeProvider();
    const s = baseSuite(p, [new TestCase('c1', 'one'), new TestCase('c2', 'two')]);
    const ctl = new AbortController();
    ctl.abort();
    await expect(execute(s, { signal: ctl.signal })).rejects.toThrow(/cancelled/);
    expect(p.calls).toBe(0);
  });

  // The declared deviation from Go: a throwing run() is an ordinary attempt
  // failure — retried, recorded as errMsg, and billed NOTHING when no raw
  // was attached to the outcome.
  it('a throwing run() is retried, recorded, and bills nothing without raw', async () => {
    const p = fakeProvider();
    let runCalls = 0;
    const s: Suite<TestCase, Parsed> = {
      ...baseSuite(p),
      config: { runId: 'run1', noJudge: true, attempts: 2 },
      run: () => {
        runCalls++;
        throw new Error('bug in the project run()');
      },
    };
    const rep = await execute(s);
    expect(runCalls).toBe(2); // attempts is a total; the throw is retried
    expect(rep.results[0]?.errMsg).toMatch(/bug in the project run/);
    expect(rep.results[0]?.usage.totalTokens).toBe(0);
    expect(rep.results[0]?.costUsd).toBe(0);
  }, 15_000);

  // score() is documented pure-and-cheap, but a bug in it must cost ONE paid
  // call, not attempts× — in Go a panicking Score escapes retry entirely.
  it('a throwing score() costs exactly one provider call', async () => {
    const p = fakeProvider();
    const s: Suite<TestCase, Parsed> = {
      ...baseSuite(p),
      config: { runId: 'run1', noJudge: true, attempts: 3 },
      score: () => {
        throw new Error('scorer bug');
      },
    };
    const rep = await execute(s);
    expect(p.calls).toBe(1); // NOT retried: the provider answered fine
    expect(rep.results[0]?.errMsg).toMatch(/scorer bug/);
    // The answer was received and billed; the money was spent regardless.
    expect(rep.results[0]?.usage.totalTokens).toBe(150);
  });

  it('a throwing logger becomes a fatal with the partial report, not a bare rejection', async () => {
    const p = fakeProvider();
    const s = baseSuite(p);
    const err = (await execute(s, {
      log: {
        logf: (m) => {
          if (m.startsWith('  ')) throw new Error('logger exploded');
        },
      },
    }).catch((e: unknown) => e)) as ExecuteError<TestCase, Parsed>;
    expect(err).toBeInstanceOf(ExecuteError);
    expect(err.report).toBeDefined();
  });

  it('workers run every job exactly once under concurrency', async () => {
    const p = fakeProvider();
    const manyCases = Array.from({ length: 5 }, (_, i) => new TestCase(`c${i}`, `content${i}`));
    const s: Suite<TestCase, Parsed> = {
      ...baseSuite(p, manyCases),
      config: { runId: 'run1', noJudge: true, concurrency: 3 },
    };
    const rep = await execute(s);
    expect(p.calls).toBe(5);
    expect(rep.results).toHaveLength(5);
    expect(new Set(rep.results.map((r) => r.case.id())).size).toBe(5);
  });
});

describe('execute: stored-file hygiene', () => {
  // Valid JSON that is not an object is NOT a result: Go's json.Unmarshal
  // errors on it, and treating it as a zero-filled cache hit would silently
  // serve a bogus passing result. (JSON null stays a zero-filled hit — Go
  // accepts null into a struct.)
  it('a scalar result file is corrupt, not a cache hit', async () => {
    const p = fakeProvider();
    const s = baseSuite(p);
    await execute(s);
    const raw = join(dir, 'demo_run1', 'raw');
    const files = await readdir(raw);
    await writeFile(join(raw, files[0]!), '5', 'utf8');
    await expect(execute(s)).rejects.toThrow(/corrupt/);
  });

  it('a corrupt manifest is fatal', async () => {
    const p = fakeProvider();
    const s = baseSuite(p);
    await execute(s);
    await writeFile(join(dir, 'demo_run1', 'manifest.json'), '"just a string"', 'utf8');
    await expect(execute(s)).rejects.toThrow(/corrupt/);
  });

  it('a stored observations: null does not crash summarize', async () => {
    const p = fakeProvider('broken'); // errors: refresh will NOT overwrite fields
    const s: Suite<TestCase, Parsed> = {
      ...baseSuite(p),
      config: { runId: 'run1', noJudge: true, attempts: 1 },
    };
    await execute(s);
    const raw = join(dir, 'demo_run1', 'raw');
    const files = await readdir(raw);
    const stored = JSON.parse(await readFile(join(raw, files[0]!), 'utf8')) as Record<
      string,
      unknown
    >;
    expect(stored['errMsg']).not.toBe('');
    stored['observations'] = null; // a foreign writer / hand edit
    await writeFile(join(raw, files[0]!), JSON.stringify(stored), 'utf8');

    // skipErrors reuses the errored result as-is — the one path where the
    // stored null would reach summarize unrefreshed.
    const s2: Suite<TestCase, Parsed> = {
      ...s,
      config: { runId: 'run1', noJudge: true, attempts: 1, skipErrors: true },
    };
    const rep = await execute(s2);
    expect(rep.results[0]?.observations).toBeUndefined();
    expect(rep.summaries[0]?.errors).toBe(1);
  });
});

describe('execute: judge robustness', () => {
  const failingJudgeProvider = (): Provider & { calls: number; judgeCalls: number } => {
    const p = {
      calls: 0,
      judgeCalls: 0,
      complete(req: Request): Promise<Response> {
        p.calls++;
        // The judge sends the rendered judging prompt; candidates send 'q'.
        const isJudge = JSON.stringify(req.messages).includes('judge-prompt');
        if (isJudge) {
          p.judgeCalls++;
          return Promise.reject(new Error('judge upstream down'));
        }
        return Promise.resolve(okResponse('{"answer":"ok"}'));
      },
    };
    return p;
  };

  // The judging pass is commentary on results already paid for; a judge
  // outage must not discard them.
  it('a failing judge never fails the run, and its verdict is not persisted', async () => {
    const p = failingJudgeProvider();
    const s: Suite<TestCase, Parsed> = {
      ...baseSuite(p),
      config: { runId: 'run1', attempts: 1 },
      judge: { model: modelB, prompt: (c) => `judge-prompt ${c.id()}` },
    };
    const rep = await execute(s);
    expect(rep.verdicts['c1']).toMatch(/judge did not answer/);
    // Not persisted: a later resume must re-ask instead of caching the outage.
    const judgeDir = await readdir(join(dir, 'demo_run1', 'judge')).catch(() => []);
    expect(judgeDir).toHaveLength(0);
  });

  it('an empty judge prompt skips the case without a paid call', async () => {
    const p = failingJudgeProvider();
    const s: Suite<TestCase, Parsed> = {
      ...baseSuite(p),
      config: { runId: 'run1', attempts: 1 },
      judge: { model: modelB, prompt: () => '' },
    };
    const rep = await execute(s);
    expect(p.judgeCalls).toBe(0);
    expect(rep.verdicts).toEqual({});
  });
});

describe('execute', () => {
  it('runs the matrix, persists results, then reuses them without new calls', async () => {
    const p = fakeProvider();
    const s = baseSuite(p, [new TestCase('c1', 'one'), new TestCase('c2', 'two')]);

    const first = await execute(s);
    expect(first.results).toHaveLength(2);
    expect(first.results.every((r) => passed(r))).toBe(true);
    expect(p.calls).toBe(2);
    expect(first.results[0]?.costUsd).toBeCloseTo((100 / 1e6) * 1 + (50 / 1e6) * 2);

    const files = await readdir(join(dir, 'demo_run1', 'raw'));
    expect(files).toHaveLength(2);

    const again = await execute(s);
    expect(again.results).toHaveLength(2);
    expect(p.calls).toBe(2); // fully cached — no new paid calls
  });

  it('recomputes Score on load, so editing criteria is free', async () => {
    const p = fakeProvider();
    const s = baseSuite(p);
    await execute(s);

    const stricter: Suite<TestCase, Parsed> = { ...s, score: () => ['now failing'] };
    const rep = await execute(stricter);
    expect(p.calls).toBe(1);
    expect(rep.results[0]?.issues).toEqual(['now failing']);
  });

  it('bills a response that failed to parse: usage survives the error', async () => {
    const p = fakeProvider('not json at all');
    const s: Suite<TestCase, Parsed> = {
      ...baseSuite(p),
      config: { runId: 'run1', noJudge: true, attempts: 2 },
    };
    const rep = await execute(s);

    const r = rep.results[0]!;
    expect(r.errMsg).not.toBe('');
    expect(r.response).toBeNull();
    expect(r.raw).toBe('');
    expect(r.attempts).toBe(2);
    // Two failed attempts were still two paid calls.
    expect(r.usage.totalTokens).toBe(300);
    expect(r.costUsd).toBeGreaterThan(0);
  }, 15_000);

  it('re-runs errored jobs on resume unless skipErrors', async () => {
    const failing = fakeProvider('broken');
    const s: Suite<TestCase, Parsed> = {
      ...baseSuite(failing),
      config: { runId: 'run1', noJudge: true, attempts: 1 },
    };
    await execute(s);
    expect(failing.calls).toBe(1);

    // Same run dir, provider fixed: the errored job is retried and succeeds.
    const fixed = fakeProvider();
    const resumed = await execute({ ...s, provider: fixed });
    expect(fixed.calls).toBe(1);
    expect(resumed.results[0]?.errMsg).toBe('');

    // skipErrors re-aggregates without retrying.
    const untouched = fakeProvider();
    const s2: Suite<TestCase, Parsed> = {
      ...s,
      provider: untouched,
      config: { runId: 'run1', noJudge: true, attempts: 1, skipErrors: true },
    };
    await execute(s2);
    expect(untouched.calls).toBe(0);
  });

  it('a manifest mismatch is fatal with an instruction, not a silent re-run', async () => {
    const p = fakeProvider();
    const s = baseSuite(p);
    await execute(s);
    await expect(execute({ ...s, suiteFingerprint: 'sfp-CHANGED' })).rejects.toThrow(
      /SuiteFingerprint/,
    );
    expect(p.calls).toBe(1); // nothing re-ran silently
  });

  // A file written by an older library version (or the Go harness) can lack
  // fields this version always writes. Go's json.Unmarshal zero-fills them;
  // resuming must tolerate the same instead of crashing on undefined.
  it('a stored result missing optional fields is normalized on load', async () => {
    const p = fakeProvider();
    const s = baseSuite(p);
    await execute(s);

    const raw = join(dir, 'demo_run1', 'raw');
    const files = await readdir(raw);
    const stored = JSON.parse(await readFile(join(raw, files[0]!), 'utf8')) as Record<
      string,
      unknown
    >;
    // Simulate a legacy shape: fields this version always writes are absent.
    // errMsg and usage are the load-bearing ones — an undefined errMsg would
    // silently classify a paid cached job as errored and re-run it, and an
    // undefined usage would crash the cost recomputation.
    delete stored['issues'];
    delete stored['attempts'];
    delete stored['raw'];
    delete stored['errMsg'];
    delete stored['usage'];
    await writeFile(join(raw, files[0]!), JSON.stringify(stored), 'utf8');

    const rep = await execute(s);
    expect(p.calls).toBe(1); // still a cache hit, not a re-run
    expect(rep.results[0]?.issues).toEqual([]);
    expect(passed(rep.results[0]!)).toBe(true);
  });

  it('a corrupt stored result is fatal, not treated as absent', async () => {
    const p = fakeProvider();
    const s = baseSuite(p);
    await execute(s);
    const files = await readdir(join(dir, 'demo_run1', 'raw'));
    await writeFile(join(dir, 'demo_run1', 'raw', files[0]!), '{truncated', 'utf8');
    await expect(execute(s)).rejects.toThrow(/corrupt/);
  });

  it('sampling-parameter drift with unchanged fingerprint is detected via the manifest', async () => {
    const p = fakeProvider();
    const s: Suite<TestCase, Parsed> = {
      ...baseSuite(p, [new TestCase('c1', 'one'), new TestCase('c2', 'two')]),
      run: async (prov, _c, m) => {
        const raw = await prov.complete({ model: m.slug, messages: [], temperature: 0 });
        return { parsed: JSON.parse(raw.content) as Parsed, raw };
      },
    };
    await execute(s);

    // Delete one result so the next run makes a real call with NEW params.
    const files = await readdir(join(dir, 'demo_run1', 'raw'));
    await rm(join(dir, 'demo_run1', 'raw', files[0]!));

    const drifted: Suite<TestCase, Parsed> = {
      ...s,
      run: async (prov, _c, m) => {
        const raw = await prov.complete({ model: m.slug, messages: [], temperature: 1 });
        return { parsed: JSON.parse(raw.content) as Parsed, raw };
      },
    };
    await expect(execute(drifted)).rejects.toThrow(/different sampling parameters/);
  });

  it('judge runs once per case, persists verdicts, and reuses them', async () => {
    const p = fakeProvider();
    const judgeCalls: string[] = [];
    const s: Suite<TestCase, Parsed> = {
      ...baseSuite(p),
      config: { runId: 'run1' },
      judge: {
        model: modelB,
        prompt: (c, rs) => {
          judgeCalls.push(c.id());
          return `judge ${c.id()} over ${rs.length} result(s)`;
        },
      },
    };
    const rep = await execute(s);
    expect(rep.verdicts['c1']).toBe('{"answer":"ok"}'); // fake provider echoes canned content
    expect(rep.judgeUsage.totalTokens).toBe(150);
    expect(rep.judgeCostUsd).toBeGreaterThan(0);

    const before = p.calls;
    const rep2 = await execute(s);
    expect(rep2.verdicts['c1']).toBeDefined();
    expect(p.calls).toBe(before); // cached verdict: no new judge call

    // Editing the judging prompt invalidates the cached verdict.
    const edited: Suite<TestCase, Parsed> = {
      ...s,
      judge: { model: modelB, prompt: (c) => `NEW ${c.id()}` },
    };
    await execute(edited);
    expect(p.calls).toBe(before + 1);
  });

  it('verdictKey is sensitive to judge model and rendered prompt', () => {
    const base = verdictKey({ slug: 'j1' }, 'prompt');
    expect(verdictKey({ slug: 'j2' }, 'prompt')).not.toBe(base);
    expect(verdictKey({ slug: 'j1' }, 'prompt2')).not.toBe(base);
  });

  it('the report file is written and matches report.markdown', async () => {
    const s = baseSuite(fakeProvider());
    const rep = await execute(s);
    const onDisk = await readFile(join(dir, 'demo_run1', 'report.md'), 'utf8');
    expect(onDisk).toBe(rep.markdown);
    expect(rep.markdown).toContain('# demo — run run1');
  });

  it('createdAt survives the observed-params manifest rewrite', async () => {
    const p = fakeProvider();
    const s = baseSuite(p);
    await execute(s);
    const manifestPath = join(dir, 'demo_run1', 'manifest.json');
    const first = JSON.parse(await readFile(manifestPath, 'utf8')) as Record<string, string>;
    expect(first['createdAt']).not.toBe('');
    expect(first['observedParams']).toBeDefined();

    await execute(s); // fully cached — nothing may rewrite the manifest
    const second = JSON.parse(await readFile(manifestPath, 'utf8')) as Record<string, string>;
    expect(second['createdAt']).toBe(first['createdAt']);
  });

  it('a rejected runId cannot escape the results dir', async () => {
    const s: Suite<TestCase, Parsed> = {
      ...baseSuite(fakeProvider()),
      config: { runId: '../evil' },
    };
    await expect(execute(s)).rejects.toThrow(/safe path segment/);
  });

  it('ExecuteError carries the partial report when persistence fails', async () => {
    const { chmod } = await import('node:fs/promises');
    const p = fakeProvider();
    const s = baseSuite(p, [new TestCase('c1', 'one')]);
    await execute(s); // create the dir structure

    // Make raw/ read-only so the next save cannot create its temp file.
    const rawDir = join(dir, 'demo_run1', 'raw');
    await chmod(rawDir, 0o555);
    try {
      // A changed case fingerprint forces a fresh job and therefore a save.
      const changed: Suite<TestCase, Parsed> = { ...s, cases: [new TestCase('c1', 'edited')] };
      try {
        await execute(changed);
        expect.unreachable('expected ExecuteError');
      } catch (err) {
        expect(err).toBeInstanceOf(ExecuteError);
        expect((err as Error).message).toMatch(/cannot persist/);
        expect((err as ExecuteError<TestCase, Parsed>).report.runId).toBe('run1');
        // The unpersisted result must NOT appear in the report: a result that
        // exists only in memory is exactly what the lost-batch incident was —
        // reporting it would claim a durability the run does not have.
        expect((err as ExecuteError<TestCase, Parsed>).report.results).toHaveLength(0);
      }
    } finally {
      await chmod(rawDir, 0o755);
    }
  });
});
