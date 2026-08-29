/** Aggregation and the markdown report. */
import { label, type Priced, type Ref } from '../model/index.js';
import type { Case, ModelSummary, Report, Result, Suite } from './index.js';

/**
 * summarize aggregates each candidate's results. Candidates are iterated
 * rather than results, so a model whose every call failed still appears —
 * dropping it would make the worst outcome the least visible one.
 */
export function summarize<C extends Case, R>(
  candidates: Priced[],
  results: Result<C, R>[],
): ModelSummary[] {
  const summaries: ModelSummary[] = [];

  for (const m of candidates) {
    const sum: ModelSummary = {
      model: m,
      passed: 0,
      failed: 0,
      errors: 0,
      observed: 0,
      retried: 0,
      totalCost: 0,
      p50Latency: 0,
      p95Latency: 0,
    };
    const latencies: number[] = [];

    for (const r of results) {
      // Matched on the whole reference, not just the slug: the same model
      // pinned to different upstream backends is a different candidate.
      if (!sameRef(r.model, m)) continue;
      sum.totalCost += r.costUsd;

      if (r.observations !== undefined && r.observations.length > 0) sum.observed++;
      if ((r.attempts ?? 0) > 1) sum.retried++;

      if (r.errMsg !== '') {
        sum.errors++;
        // An errored call's latency measures how long it took to fail —
        // including it would make a model that fails fast look quick.
      } else if (r.issues.length > 0) {
        sum.failed++;
        latencies.push(r.latencyMs);
      } else {
        sum.passed++;
        latencies.push(r.latencyMs);
      }
    }

    latencies.sort((a, b) => a - b); // default JS sort would break percentiles
    sum.p50Latency = percentile(latencies, 0.5);
    sum.p95Latency = percentile(latencies, 0.95);
    summaries.push(sum);
  }
  return summaries;
}

export function sameRef(a: Ref, b: Ref): boolean {
  const ao = a.providerOrder ?? [];
  const bo = b.providerOrder ?? [];
  if (a.slug !== b.slug || ao.length !== bo.length) return false;
  return ao.every((v, i) => v === bo[i]);
}

/** Nearest-rank percentile of a sorted array. */
export function percentile(sorted: number[], p: number): number {
  if (sorted.length === 0) return 0;
  let idx = Math.ceil(p * sorted.length) - 1;
  if (idx < 0) idx = 0;
  if (idx >= sorted.length) idx = sorted.length - 1;
  return sorted[idx]!;
}

/** resultsForCase returns one case's results in candidate order. */
export function resultsForCase<C extends Case, R>(c: C, all: Result<C, R>[]): Result<C, R>[] {
  return all.filter((r) => r.case.id() === c.id());
}

/**
 * renderMarkdown builds the committable summary of a run. Per-case detail is
 * delegated to Suite.renderCase — what is worth showing about an answer is
 * domain knowledge.
 */
export function renderMarkdown<C extends Case, R>(s: Suite<C, R>, rep: Report<C, R>): string {
  let b = '';
  b += `# ${s.name} — run ${rep.runId}\n\n`;
  b += `${s.cases.length} case(s) × ${s.candidates.length} model(s) · prompt/schema \`${s.suiteFingerprint}\` · run logic \`${s.runVersion}\`\n\n`;

  // Optional columns appear only when they carry information, so adding a
  // feature leaves the report of a run that does not exercise it
  // byte-identical.
  const observed = rep.summaries.some((sum) => sum.observed > 0);
  const retried = rep.summaries.some((sum) => sum.retried > 0);

  let header = '| Model | Passed | Failed | Errors';
  let align = '|---|---:|---:|---:';
  if (observed) {
    header += ' | Observed';
    align += '|---:';
  }
  if (retried) {
    header += ' | Retried';
    align += '|---:';
  }
  header += ' | Cost, $ | p50, ms | p95, ms |\n';
  align += '|---:|---:|---:|\n';
  b += header + align;

  for (const sum of rep.summaries) {
    b += `| ${label(sum.model)} | ${sum.passed} | ${sum.failed} | ${sum.errors}`;
    if (observed) b += ` | ${sum.observed}`;
    if (retried) b += ` | ${sum.retried}`;
    b += ` | ${sum.totalCost.toFixed(6)} | ${sum.p50Latency} | ${sum.p95Latency} |\n`;
  }
  b += '\n';

  // The judging pass is a paid pass of its own; a cost table that stopped at
  // the candidates would answer "what did this run cost" with a fraction.
  if (rep.judgeCostUsd > 0 || rep.judgeUsage.totalTokens > 0) {
    const total = rep.summaries.reduce((acc, sum) => acc + sum.totalCost, 0);
    b += `Judging pass: $${rep.judgeCostUsd.toFixed(6)} over ${rep.judgeUsage.totalTokens} tokens. Run total: $${(total + rep.judgeCostUsd).toFixed(6)}.\n\n`;
  }

  if (s.renderCase !== undefined) {
    b += '## Cases\n\n';
    for (const c of s.cases) {
      const forCase = resultsForCase(c, rep.results);
      b += `### ${c.id()}\n\n`;
      b += s.renderCase(c, forCase).replace(/\n+$/, '');
      b += '\n\n';
      const v = rep.verdicts[c.id()];
      if (v !== undefined) {
        b += `**Judge:** ${v.replace(/\n+$/, '')}\n\n`;
      }
    }
    return b;
  }

  // Without renderCase there is nowhere to attach a verdict, so they get
  // their own section rather than being silently dropped.
  if (Object.keys(rep.verdicts).length > 0) {
    b += '## Judge\n\n';
    for (const c of s.cases) {
      const v = rep.verdicts[c.id()];
      if (v !== undefined) {
        b += `### ${c.id()}\n\n${v.replace(/\n+$/, '')}\n\n`;
      }
    }
  }
  return b;
}
