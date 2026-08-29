/**
 * Persistence for evalharness: one JSON file per completed job, written the
 * instant that job completes. That is the whole design — the fix for a real
 * incident where a run buffering results in memory was killed by a laptop
 * going to sleep and lost an entire batch of paid API calls.
 */
import { mkdir, readFile, rename, rm } from 'node:fs/promises';
import { open } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import { randomBytes } from 'node:crypto';

export const RAW_SUBDIR = 'raw';
export const JUDGE_SUBDIR = 'judge';
export const MANIFEST_FILE = 'manifest.json';
export const REPORT_FILE = 'report.md';

/** Manifest records what a run directory belongs to. */
export interface Manifest {
  suiteName: string;
  suiteFingerprint: string;
  runVersion: string;
  /**
   * The digest of the sampling parameters the suite's Run actually put on the
   * wire, recorded from the first call of the run that created this
   * directory. The automatic half of stale-result detection. Empty/undefined
   * on a directory written before this existed, or by a fully-cached run.
   */
  observedParams?: string;
  createdAt: string;
}

export interface VerdictRecord {
  caseId: string;
  judgeModel: string;
  /** The exact rendered prompt — "why does the judge say this" months later. */
  prompt: string;
  verdict: string;
}

export class Store {
  constructor(readonly dir: string) {}

  static async create(dir: string): Promise<Store> {
    try {
      await mkdir(join(dir, RAW_SUBDIR), { recursive: true });
    } catch (err) {
      throw new Error(`llmkit/evalharness: cannot create results directory ${dir}`, {
        cause: err,
      });
    }
    return new Store(dir);
  }

  jobPath(name: string): string {
    return join(this.dir, RAW_SUBDIR, name);
  }

  /** save writes one job result atomically. Callers pass an already-shaped plain object. */
  async save(name: string, result: unknown): Promise<void> {
    const data = JSON.stringify(result, null, 2);
    await writeFileAtomic(this.jobPath(name), data);
  }

  /**
   * load returns the persisted result for a job. A missing file is reported
   * as absent, not as an error — the ordinary case on a fresh run. A corrupt
   * file IS an error: writes are atomic, so corruption means something else
   * went wrong, and silently re-running the job would spend money without
   * saying so.
   */
  async load(name: string): Promise<{ found: boolean; value?: unknown }> {
    const path = this.jobPath(name);
    let data: string;
    try {
      data = await readFile(path, 'utf8');
    } catch (err) {
      if ((err as NodeJS.ErrnoException).code === 'ENOENT') {
        return { found: false };
      }
      throw new Error(`llmkit/evalharness: cannot read result ${name}`, { cause: err });
    }
    try {
      const parsed: unknown = JSON.parse(data);
      // Valid JSON that is not an object is not a result. Go's json.Unmarshal
      // errors on a scalar/array; accepting it here would zero-fill it into a
      // bogus PASSING cache hit. (null is the one exception Go zero-fills.)
      if (parsed !== null && (typeof parsed !== 'object' || Array.isArray(parsed))) {
        throw new Error('not a JSON object');
      }
      return { found: true, value: parsed };
    } catch (err) {
      throw new Error(
        `llmkit/evalharness: result ${name} is corrupt (delete it to re-run that job)`,
        { cause: err },
      );
    }
  }

  manifestPath(): string {
    return join(this.dir, MANIFEST_FILE);
  }

  async writeManifest(m: Manifest): Promise<void> {
    const record: Manifest = {
      ...m,
      createdAt: m.createdAt === '' ? new Date().toISOString() : m.createdAt,
    };
    await writeFileAtomic(this.manifestPath(), JSON.stringify(record, null, 2));
  }

  async readManifest(): Promise<{ found: boolean; manifest: Manifest }> {
    const empty: Manifest = {
      suiteName: '',
      suiteFingerprint: '',
      runVersion: '',
      createdAt: '',
    };
    let data: string;
    try {
      data = await readFile(this.manifestPath(), 'utf8');
    } catch (err) {
      if ((err as NodeJS.ErrnoException).code === 'ENOENT') {
        return { found: false, manifest: empty };
      }
      throw new Error('llmkit/evalharness: cannot read manifest', { cause: err });
    }
    try {
      const raw: unknown = JSON.parse(data);
      if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) {
        // A scalar manifest zero-filled would surface as a misleading
        // "different SuiteName" mismatch instead of the truth.
        throw new Error('not a JSON object');
      }
      const parsed = raw as Partial<Manifest>;
      return {
        found: true,
        manifest: {
          suiteName: parsed.suiteName ?? '',
          suiteFingerprint: parsed.suiteFingerprint ?? '',
          runVersion: parsed.runVersion ?? '',
          observedParams: parsed.observedParams,
          createdAt: parsed.createdAt ?? '',
        },
      };
    } catch (err) {
      throw new Error('llmkit/evalharness: manifest is corrupt', { cause: err });
    }
  }

  /**
   * checkManifest reconciles this run against what the directory already
   * belongs to, writing the manifest if the directory is new.
   *
   * Not redundant with the job key: the key prevents a stale result from
   * being read after a prompt edit, but cannot explain itself. Without this,
   * resuming after an edit would quietly re-run every job at full cost and
   * the only visible symptom would be a bill.
   */
  async checkManifest(now: Manifest): Promise<void> {
    const { found, manifest: existing } = await this.readManifest();
    if (!found) {
      await this.writeManifest(now);
      return;
    }

    let mismatch = '';
    if (existing.suiteName !== now.suiteName) {
      mismatch = `SuiteName (directory: "${existing.suiteName}", now: "${now.suiteName}")`;
    } else if (existing.suiteFingerprint !== now.suiteFingerprint) {
      mismatch = `SuiteFingerprint (directory: "${existing.suiteFingerprint}", now: "${now.suiteFingerprint}") — the prompt, schema or sampling parameters changed`;
    } else if (existing.runVersion !== now.runVersion) {
      mismatch = `RunVersion (directory: "${existing.runVersion}", now: "${now.runVersion}")`;
    } else {
      return;
    }

    throw new Error(
      `llmkit/evalharness: run directory ${this.dir} was created with a different ${mismatch}; ` +
        'none of its results would be reused. Start a fresh run by unsetting RUN_ID, ' +
        'or keep this directory and revert the change',
    );
  }

  verdictPath(name: string): string {
    return join(this.dir, JUDGE_SUBDIR, name);
  }

  async loadVerdict(name: string): Promise<{ found: boolean; record?: VerdictRecord }> {
    let data: string;
    try {
      data = await readFile(this.verdictPath(name), 'utf8');
    } catch (err) {
      if ((err as NodeJS.ErrnoException).code === 'ENOENT') {
        return { found: false };
      }
      throw err;
    }
    try {
      const raw: unknown = JSON.parse(data);
      if (
        typeof raw !== 'object' ||
        raw === null ||
        Array.isArray(raw) ||
        typeof (raw as Partial<VerdictRecord>).verdict !== 'string'
      ) {
        // A shapeless verdict would store `undefined` in the report — an
        // empty Judge section counted as present. Corrupt verdicts are
        // non-fatal upstream (re-asked), so throwing here is cheap.
        throw new Error('not a verdict record');
      }
      return { found: true, record: raw as VerdictRecord };
    } catch (err) {
      throw new Error(`verdict ${name} is corrupt`, { cause: err });
    }
  }

  async saveVerdict(name: string, record: VerdictRecord): Promise<void> {
    // Created on demand: a run with the judge disabled should not leave an
    // empty directory behind.
    await mkdir(join(this.dir, JUDGE_SUBDIR), { recursive: true });
    await writeFileAtomic(this.verdictPath(name), JSON.stringify(record, null, 2));
  }
}

/**
 * writeFileAtomic writes via a temp file in the same directory followed by a
 * rename, so a reader never observes a partially-written file and a killed
 * process leaves a stray temp file rather than a corrupt target.
 *
 * fsync before rename is mandatory: fs.writeFile does not sync, and surviving
 * an abrupt stop is the entire point here (fh.sync() per the port notes).
 */
export async function writeFileAtomic(path: string, data: string): Promise<void> {
  const dir = dirname(path);
  const tmp = join(dir, `.tmp-${randomBytes(8).toString('hex')}`);

  let handle;
  try {
    handle = await open(tmp, 'w');
    await handle.writeFile(data, 'utf8');
    await handle.sync();
    await handle.close();
    handle = undefined;
    await rename(tmp, path);
  } catch (err) {
    if (handle !== undefined) {
      await handle.close().catch(() => {});
    }
    await rm(tmp, { force: true }).catch(() => {});
    throw new Error(`llmkit/evalharness: cannot write ${path}`, { cause: err });
  }
}
