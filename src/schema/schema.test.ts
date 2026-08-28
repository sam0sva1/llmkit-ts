import { describe, expect, it } from 'vitest';
import { z } from 'zod';

import { looseObjects, looseZodObjects, missingRequired, response } from './index.js';

// Pins the zod behavior this package is built on (verified empirically on
// zod@4.5.1). If an upgrade changes any of these, the package's guarantees
// change with it — these tests are the tripwire.
describe('zod contract (spike)', () => {
  it('strictObject emits additionalProperties:false and a full required list', () => {
    const s = z.toJSONSchema(z.strictObject({ a: z.string(), b: z.number() })) as Record<
      string,
      unknown
    >;
    expect(s['additionalProperties']).toBe(false);
    expect(s['required']).toEqual(['a', 'b']);
  });

  it('plain z.object emits the SAME JSON Schema as strictObject', () => {
    // This identity is exactly why strictness must be checked on the zod
    // type, not on the emitted schema: the wire artifacts are equal, but the
    // parse semantics differ (plain silently strips unknown keys).
    const strict = z.toJSONSchema(z.strictObject({ a: z.string() }));
    const plain = z.toJSONSchema(z.object({ a: z.string() }));
    expect(plain).toEqual(strict);
  });

  it('.optional() drops the field from required; .nullable() keeps it', () => {
    const opt = z.toJSONSchema(z.strictObject({ a: z.string().optional() })) as {
      required?: string[];
    };
    expect(opt.required ?? []).not.toContain('a');

    const nul = z.toJSONSchema(z.strictObject({ a: z.string().nullable() })) as unknown as {
      required?: string[];
      properties: { a: { type: unknown } };
    };
    expect(nul.required).toContain('a');
    expect(nul.properties.a.type).toEqual(['string', 'null']);
  });

  it('nested schemas inline without $ref, and $schema appears at the root', () => {
    const s = JSON.stringify(
      z.toJSONSchema(z.strictObject({ nested: z.strictObject({ b: z.number() }) })),
    );
    expect(s).not.toContain('$ref');
    // Parity with Go: invopop also emits $schema, and those bodies live in
    // production. Fixed deliberately, not an accident.
    expect(s).toContain('json-schema.org');
  });

  it('unrepresentable types fail at generation time, not at request time', () => {
    expect(() => z.toJSONSchema(z.strictObject({ d: z.date() }))).toThrow();
    expect(() =>
      z.toJSONSchema(z.strictObject({ t: z.string().transform((s) => s.length) })),
    ).toThrow();
  });
});

describe('missingRequired', () => {
  it('is empty for a fully-required schema', () => {
    expect(missingRequired(z.toJSONSchema(z.strictObject({ a: z.string() })))).toEqual([]);
  });

  it('names a top-level optional property', () => {
    expect(missingRequired(z.toJSONSchema(z.strictObject({ a: z.string().optional() })))).toEqual([
      'root.a',
    ]);
  });

  it('walks into array items', () => {
    const s = z.toJSONSchema(
      z.strictObject({ list: z.array(z.strictObject({ kind: z.string().optional() })) }),
    );
    expect(missingRequired(s)).toEqual(['root.list[].kind']);
  });

  it('walks anyOf branches', () => {
    const s = {
      anyOf: [{ type: 'object', properties: { x: {} }, required: [], additionalProperties: false }],
    };
    expect(missingRequired(s)).toEqual(['root.anyOf.x']);
  });

  it('returns sorted paths', () => {
    const s = z.toJSONSchema(
      z.strictObject({ b: z.string().optional(), a: z.string().optional() }),
    );
    expect(missingRequired(s)).toEqual(['root.a', 'root.b']);
  });

  // Tuples emit prefixItems, not items — a supported zod form (walkZod
  // handles tuple), so the required-check must walk it too or an .optional()
  // inside a tuple reaches the provider unnamed.
  it('walks tuple prefixItems', () => {
    const s = z.toJSONSchema(
      z.strictObject({ pair: z.tuple([z.strictObject({ a: z.string().optional() }), z.number()]) }),
    );
    expect(missingRequired(s)).toEqual(['root.pair[0].a']);
  });
});

describe('looseObjects (for hand-written JSON Schemas)', () => {
  it('is empty when every object forbids additional properties', () => {
    expect(looseObjects(z.toJSONSchema(z.strictObject({ a: z.string() })))).toEqual([]);
  });

  it('names an object without additionalProperties:false', () => {
    const s = {
      type: 'object',
      properties: {
        inner: { type: 'object', properties: { x: { type: 'string' } }, required: ['x'] },
      },
      required: ['inner'],
      additionalProperties: false,
    };
    expect(looseObjects(s)).toEqual(['root.inner']);
  });
});

describe('looseZodObjects', () => {
  it('is empty for strict objects all the way down', () => {
    const t = z.strictObject({
      a: z.string(),
      nested: z.strictObject({ b: z.number() }),
      list: z.array(z.strictObject({ c: z.boolean() })),
    });
    expect(looseZodObjects(t)).toEqual([]);
  });

  it('names a plain object at the root', () => {
    expect(looseZodObjects(z.object({ a: z.string() }))).toEqual(['root']);
  });

  it('names a plain object nested inside a strict one', () => {
    const t = z.strictObject({ nested: z.object({ b: z.number() }) });
    expect(looseZodObjects(t)).toEqual(['root.nested']);
  });

  // z.lazy and .pipe are the two wrappers a loose object can hide behind
  // WITHOUT z.toJSONSchema throwing: a non-recursive lazy emits a normal
  // schema, and a pipe's loose `in` end strips keys while the emitted schema
  // looks strict. Both must be walked, or the package's central promise —
  // "a model/schema disagreement is a finding, not invisible" — silently
  // fails for them.
  it('sees through z.lazy', () => {
    expect(looseZodObjects(z.lazy(() => z.object({ x: z.string() })))).toEqual(['root']);
    expect(
      looseZodObjects(z.strictObject({ f: z.lazy(() => z.object({ x: z.string() })) })),
    ).toEqual(['root.f']);
    expect(looseZodObjects(z.lazy(() => z.strictObject({ x: z.string() })))).toEqual([]);
  });

  it('sees through .pipe on both ends', () => {
    const loosePipedIn = z.object({ x: z.string() }).pipe(z.strictObject({ x: z.string() }));
    expect(looseZodObjects(loosePipedIn)).toEqual(['root']);
    const strictPipe = z.strictObject({ x: z.string() }).pipe(z.strictObject({ x: z.string() }));
    expect(looseZodObjects(strictPipe)).toEqual([]);
  });

  it('does not hang on a recursive lazy type', () => {
    interface Node {
      next: Node | null;
    }
    const node: z.ZodType<Node> = z.lazy(() => z.strictObject({ next: node.nullable() }));
    expect(looseZodObjects(node)).toEqual([]);
  });

  it('response() rejects a loose object hidden behind lazy, naming the path', () => {
    const t = z.strictObject({ f: z.lazy(() => z.object({ x: z.string() })) });
    expect(() => response(t, 'x')).toThrow(/root\.f/);
  });

  it('sees through arrays, optionals, nullables, defaults, unions, records and tuples', () => {
    const plain = z.object({ x: z.string() });
    expect(looseZodObjects(z.array(plain))).toEqual(['root[]']);
    expect(looseZodObjects(z.strictObject({ f: plain.nullable() }))).toEqual(['root.f']);
    expect(looseZodObjects(z.strictObject({ f: plain.optional() }))).toEqual(['root.f']);
    expect(looseZodObjects(z.strictObject({ f: plain.default({ x: '1' }) }))).toEqual(['root.f']);
    expect(looseZodObjects(z.union([z.number(), plain]))).toEqual(['root.option1']);
    expect(looseZodObjects(z.record(z.string(), plain))).toEqual(['root.value']);
    expect(looseZodObjects(z.tuple([z.strictObject({ y: z.number() }), plain]))).toEqual([
      'root.1',
    ]);
  });
});

describe('response', () => {
  const analysis = z.strictObject({
    intent: z.string(),
    note: z.string().nullable(),
  });

  it('builds name, schema and a working decode', () => {
    const rs = response(analysis, 'sentence_analysis');
    expect(rs.name).toBe('sentence_analysis');
    expect(rs.description).toBeUndefined();
    expect(rs.strict).toBeUndefined(); // undefined means true — the safe default
    expect((rs.schema as Record<string, unknown>)['additionalProperties']).toBe(false);

    const decoded = rs.decode({ intent: 'greeting', note: null });
    expect(decoded).toEqual({ intent: 'greeting', note: null });
  });

  it('carries a non-empty description and omits an empty one', () => {
    expect(response(analysis, 'n', 'what it does').description).toBe('what it does');
    expect(response(analysis, 'n', '').description).toBeUndefined();
  });

  // The Go original's biggest footgun, caught at construction instead of by
  // a per-consumer test convention: .optional() produces a schema strict
  // mode rejects with an error that does not name the field.
  it('rejects .optional() naming the field path', () => {
    const t = z.strictObject({ a: z.string(), b: z.number().optional() });
    expect(() => response(t, 'x')).toThrow(/root\.b/);
    expect(() => response(t, 'x')).toThrow(/nullable/);
  });

  // The hidden-Lenient footgun: a plain z.object would emit the same wire
  // schema but silently STRIP unknown keys at decode time.
  it('rejects a non-strict object naming the path', () => {
    const t = z.strictObject({ nested: z.object({ b: z.number() }) });
    expect(() => response(t, 'x')).toThrow(/root\.nested/);
    expect(() => response(t, 'x')).toThrow(/strictObject/);
  });

  it('decode rejects unknown keys — the strict-decode parity with Go', () => {
    const rs = response(analysis, 'x');
    expect(() => rs.decode({ intent: 'hi', note: null, surprise: true })).toThrow(/surprise/);
  });

  it('decode names the schema and the failing field', () => {
    const rs = response(analysis, 'sentence_analysis');
    expect(() => rs.decode({ intent: 42, note: null })).toThrow(/sentence_analysis/);
    expect(() => rs.decode({ intent: 42, note: null })).toThrow(/intent/);
  });
});
