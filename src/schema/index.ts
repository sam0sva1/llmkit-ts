/**
 * Builds structured-output request schemas from zod types and guards the two
 * invariants that silently break them.
 *
 * This is the only package in llmkit that imports zod (a peerDependency: the
 * consumer's zod instance is the one whose schemas arrive here). The provider
 * contract stays zod-free — response() hands back a plain JSON Schema value
 * and a plain decode function.
 *
 * The two invariants, both enforced at construction time because their
 * failure modes are silent:
 *
 * 1. Every property must be required. `.optional()` drops a field from
 *    "required", and strict structured outputs then reject the schema with an
 *    error that does not name the field. Express optionality with
 *    `.nullable()`.
 *
 * 2. Every object type must be strict (`z.strictObject`). A plain `z.object`
 *    emits the IDENTICAL JSON Schema — additionalProperties: false and all —
 *    but its parse silently STRIPS unknown keys, so a model/schema
 *    disagreement that should be a finding becomes invisible. Checked on the
 *    zod type itself, because the emitted schema cannot tell the two apart.
 */

import { z } from 'zod';

import type { ResponseSchema } from '../provider/index.js';

/**
 * response builds a ResponseSchema for a zod type.
 *
 * This exists because run() cannot generate the schema itself: the provider
 * API requires a name, and there is nothing in a type to derive a sensible
 * one from. Binding the zod type and the name together here — at the one call
 * site where both are known — is what guarantees the schema sent matches the
 * value decoded:
 *
 *   responseSchema: response(analysisType, 'sentence_analysis')
 *
 * Throws immediately when the type violates either strict-mode invariant (see
 * the package comment): failing here costs nothing, failing at the provider
 * costs a paid call and an error that names no field. Note that zod itself
 * also throws here for types JSON Schema cannot represent (z.date(),
 * .transform()) — the same fail-fast, from one layer deeper.
 *
 * Refinement constraints (.min(), .regex(), …) are passed through to the
 * schema (minLength, pattern, …). Support for them in strict mode varies by
 * provider — they are the consumer's responsibility, and this function does
 * not strip them silently.
 */
export function response<T extends z.ZodType>(
  zodType: T,
  name: string,
  description = '',
): ResponseSchema<z.infer<T>> {
  const loose = looseZodObjects(zodType);
  if (loose.length > 0) {
    throw new Error(
      `llmkit/schema: response("${name}"): non-strict object types at ${loose.join(
        ', ',
      )} — use z.strictObject(...): a plain z.object emits the same JSON Schema but silently strips unknown keys at decode time`,
    );
  }

  const jsonSchema = z.toJSONSchema(zodType);

  const missing = missingRequired(jsonSchema);
  if (missing.length > 0) {
    throw new Error(
      `llmkit/schema: response("${name}"): properties missing from "required": ${missing.join(
        ', ',
      )} — strict structured outputs require every property; express optionality with .nullable(), not .optional()`,
    );
  }

  return {
    name,
    description: description === '' ? undefined : description,
    schema: jsonSchema,
    decode: (value: unknown): z.infer<T> => {
      const result = zodType.safeParse(value);
      if (!result.success) {
        const details = result.error.issues
          .map((issue) => `${issue.path.join('.') || '(root)'}: ${issue.message}`)
          .join('; ');
        throw new Error(`llmkit/schema: decode("${name}"): ${details}`);
      }
      return result.data as z.infer<T>;
    },
  };
}

/**
 * missingRequired returns the paths of properties absent from their object's
 * "required" list, sorted. Empty result means the schema is safe for strict
 * mode.
 *
 * response() runs it for you; it is exported for hand-written JSON Schemas
 * that bypass response(). Paths look like "root.highlights[].kind".
 */
export function missingRequired(schema: unknown): string[] {
  const node = asRecord(schema);
  if (node === undefined) {
    return [];
  }
  const out: string[] = [];
  walkJsonSchema('root', node, out, (path, n) => {
    const props = asRecord(n['properties']);
    if (props === undefined) {
      return;
    }
    const required = new Set(
      Array.isArray(n['required']) ? n['required'].filter((r) => typeof r === 'string') : [],
    );
    for (const name of Object.keys(props)) {
      if (!required.has(name)) {
        out.push(`${path}.${name}`);
      }
    }
  });
  return out.sort();
}

/**
 * looseObjects returns the paths of object schemas that do not forbid
 * additional properties, sorted. Strict structured outputs require
 * `additionalProperties: false` on every object.
 *
 * For hand-written JSON Schemas only: schemas built by response() cannot
 * trip this (zod always emits the guard), and response()'s strictness check
 * happens on the zod type instead, where plain and strict objects are still
 * distinguishable.
 */
export function looseObjects(schema: unknown): string[] {
  const node = asRecord(schema);
  if (node === undefined) {
    return [];
  }
  const out: string[] = [];
  walkJsonSchema('root', node, out, (path, n) => {
    const isObjectSchema = n['type'] === 'object' || asRecord(n['properties']) !== undefined;
    if (isObjectSchema && n['additionalProperties'] !== false) {
      out.push(path);
    }
  });
  return out.sort();
}

/** Shared JSON Schema traversal: properties, items, anyOf/oneOf/allOf. */
function walkJsonSchema(
  path: string,
  node: Record<string, unknown>,
  out: string[],
  visit: (path: string, node: Record<string, unknown>) => void,
): void {
  visit(path, node);

  const props = asRecord(node['properties']);
  if (props !== undefined) {
    for (const [name, raw] of Object.entries(props)) {
      const child = asRecord(raw);
      if (child !== undefined) {
        walkJsonSchema(`${path}.${name}`, child, out, visit);
      }
    }
  }

  const items = asRecord(node['items']);
  if (items !== undefined) {
    walkJsonSchema(`${path}[]`, items, out, visit);
  }

  // Tuples: zod emits prefixItems, one schema per position.
  const prefixItems = node['prefixItems'];
  if (Array.isArray(prefixItems)) {
    prefixItems.forEach((raw, i) => {
      const child = asRecord(raw);
      if (child !== undefined) {
        walkJsonSchema(`${path}[${i}]`, child, out, visit);
      }
    });
  }

  for (const key of ['anyOf', 'oneOf', 'allOf'] as const) {
    const list = node[key];
    if (Array.isArray(list)) {
      for (const raw of list) {
        const child = asRecord(raw);
        if (child !== undefined) {
          walkJsonSchema(`${path}.${key}`, child, out, visit);
        }
      }
    }
  }
}

function asRecord(v: unknown): Record<string, unknown> | undefined {
  return typeof v === 'object' && v !== null && !Array.isArray(v)
    ? (v as Record<string, unknown>)
    : undefined;
}

/**
 * looseZodObjects returns the paths of object types that are not strict
 * (unknown keys stripped rather than rejected), sorted. Empty means every
 * object in the tree is a z.strictObject.
 *
 * Checked on the zod def tree rather than on the emitted JSON Schema, because
 * plain and strict objects emit IDENTICAL schemas — the difference exists
 * only in parse behavior.
 */
export function looseZodObjects(zodType: z.ZodType): string[] {
  const out: string[] = [];
  walkZod(zodType as unknown as ZodNode, 'root', out, new Set());
  return out.sort();
}

// The subset of zod's def tree this traversal reads. zod's public `.def` is
// versioned with the peer range in package.json; the spike tests in
// schema.test.ts pin the actual shape.
interface ZodNode {
  def: {
    type: string;
    shape?: Record<string, ZodNode>;
    catchall?: ZodNode;
    element?: ZodNode;
    innerType?: ZodNode;
    options?: ZodNode[];
    left?: ZodNode;
    right?: ZodNode;
    keyType?: ZodNode;
    valueType?: ZodNode;
    items?: ZodNode[];
    getter?: () => ZodNode;
    in?: ZodNode;
    out?: ZodNode;
  };
}

function walkZod(node: ZodNode, path: string, out: string[], seen: Set<ZodNode>): void {
  // Recursive types (z.lazy cycles) revisit the same node object; without
  // this guard the walk would never terminate.
  if (seen.has(node)) {
    return;
  }
  seen.add(node);

  const def = node.def;
  switch (def.type) {
    case 'object': {
      const strict = def.catchall !== undefined && def.catchall.def.type === 'never';
      if (!strict) {
        out.push(path);
      }
      for (const [key, child] of Object.entries(def.shape ?? {})) {
        walkZod(child, `${path}.${key}`, out, seen);
      }
      return;
    }
    case 'array':
      if (def.element !== undefined) {
        walkZod(def.element, `${path}[]`, out, seen);
      }
      return;
    case 'union':
      (def.options ?? []).forEach((option, i) => {
        walkZod(option, `${path}.option${i}`, out, seen);
      });
      return;
    case 'intersection':
      if (def.left !== undefined) {
        walkZod(def.left, `${path}.left`, out, seen);
      }
      if (def.right !== undefined) {
        walkZod(def.right, `${path}.right`, out, seen);
      }
      return;
    case 'record':
      if (def.valueType !== undefined) {
        walkZod(def.valueType, `${path}.value`, out, seen);
      }
      return;
    case 'tuple':
      (def.items ?? []).forEach((item, i) => {
        walkZod(item, `${path}.${i}`, out, seen);
      });
      return;
    // The two wrappers a loose object can hide behind WITHOUT toJSONSchema
    // throwing: a non-recursive lazy emits a normal schema, and a pipe's
    // loose `in` end strips keys while the emitted schema looks strict.
    case 'lazy':
      if (def.getter !== undefined) {
        walkZod(def.getter(), path, out, seen);
      }
      return;
    case 'pipe':
      if (def.in !== undefined) {
        walkZod(def.in, path, out, seen);
      }
      if (def.out !== undefined) {
        walkZod(def.out, path, out, seen);
      }
      return;
    default:
      // Single-child wrappers (optional, nullable, default, readonly, catch,
      // …) share the innerType field — walking it generically covers wrapper
      // types this switch has never heard of. Anything left is a leaf
      // (string, number, enum, …).
      if (def.innerType !== undefined) {
        walkZod(def.innerType, path, out, seen);
      }
      return;
  }
}
