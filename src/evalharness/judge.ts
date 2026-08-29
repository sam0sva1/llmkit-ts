/** The judging pass: one model comments on the others' answers, one call per case. */
import { applyRef } from '../model/index.js';
import { userText, type Usage } from '../provider/index.js';
import { lengthPrefixedSha256, sanitizeSegment } from './fingerprint.js';
import { resultsForCase } from './report.js';
import {
  addUsage,
  retry,
  zeroUsage,
  type Case,
  type Logger,
  type Result,
  type Suite,
} from './index.js';
import type { ResolvedConfig } from './env.js';
import type { Store } from './store.js';
import type { Ref } from '../model/index.js';

/**
 * verdictKey identifies a judgement by the judge model and the exact rendered
 * prompt. Keying on the rendered prompt rather than the case ID is what makes
 * editing the judging prompt take effect — with a case-ID key, a resumed run
 * would serve the previous prompt's verdict and the edit would appear to do
 * nothing.
 */
export function verdictKey(judge: Ref, prompt: string): string {
  return lengthPrefixedSha256([judge.slug, prompt]);
}

/**
 * runJudge never fails the run: the judging pass is commentary on results
 * already paid for and persisted; letting a judge outage discard them would
 * invert the cost of the two.
 */
export async function runJudge<C extends Case, R>(
  s: Suite<C, R>,
  cfg: ResolvedConfig,
  st: Store,
  log: Logger,
  results: Result<C, R>[],
  signal: AbortSignal | undefined,
): Promise<{ verdicts: Record<string, string>; usage: Usage }> {
  const judge = s.judge!;
  const verdicts: Record<string, string> = {};
  // Totalled across cases and attempts. A reused verdict contributes
  // nothing, which is correct: it was paid for on the run that produced it.
  const usage = zeroUsage();

  for (const c of s.cases) {
    const forCase = resultsForCase(c, results);
    if (forCase.length === 0) continue;

    const prompt = judge.prompt(c, forCase);
    if (prompt === '') continue;

    const name = `${sanitizeSegment(c.id())}__${verdictKey(judge.model, prompt)}.json`;

    try {
      const { found, record } = await st.loadVerdict(name);
      if (found && record !== undefined) {
        verdicts[c.id()] = record.verdict;
        continue;
      }
    } catch (err) {
      log.logf(`  judge / ${c.id()}: cannot read the stored verdict, re-asking: ${String(err)}`);
    }

    if (signal?.aborted) {
      log.logf('  judge: stopping, the run was cancelled');
      return { verdicts, usage };
    }

    try {
      const { verdict, spent } = await askJudge(s, cfg, prompt, signal);
      addUsage(usage, spent);
      verdicts[c.id()] = verdict;
      try {
        await st.saveVerdict(name, {
          caseId: c.id(),
          judgeModel: judge.model.slug,
          prompt,
          verdict,
        });
      } catch (err) {
        log.logf(`  judge / ${c.id()}: verdict obtained but not persisted: ${String(err)}`);
      }
    } catch (err) {
      // Recorded in the report but not persisted, so a later resume retries it.
      const withSpent = err as JudgeError;
      if (withSpent.spent !== undefined) addUsage(usage, withSpent.spent);
      log.logf(`  judge / ${c.id()}: ${String(err)}`);
      verdicts[c.id()] = `(judge did not answer: ${(err as Error).message})`;
    }
  }
  return { verdicts, usage };
}

interface JudgeError extends Error {
  spent?: Usage;
}

/**
 * askJudge makes the judging call. No response schema on purpose: a
 * judgement is prose for a human. Returns what it spent even on failure — a
 * judging attempt that reached the provider was billed.
 */
async function askJudge<C extends Case, R>(
  s: Suite<C, R>,
  cfg: ResolvedConfig,
  prompt: string,
  signal: AbortSignal | undefined,
): Promise<{ verdict: string; spent: Usage }> {
  const judge = s.judge!;
  const req = applyRef(judge.model, { model: '', messages: [userText(prompt)] });

  const spent = zeroUsage();
  let content = '';
  try {
    await retry(signal, cfg.attempts, async () => {
      const resp = await s.provider.complete(req, { signal });
      addUsage(spent, resp.usage);
      content = resp.content;
    });
  } catch (err) {
    const wrapped: JudgeError = new Error(
      `judge model "${judge.model.slug}" failed: ${(err as Error).message}`,
      {
        cause: err,
      },
    );
    wrapped.spent = spent;
    throw wrapped;
  }
  return { verdict: content, spent };
}
