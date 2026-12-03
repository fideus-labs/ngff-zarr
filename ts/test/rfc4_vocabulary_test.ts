// SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC
// SPDX-License-Identifier: MIT
/**
 * The RFC 4 vocabulary is written down more than once; pin the copies together.
 *
 * The 24 anatomical orientation values are transcribed as the
 * `AnatomicalOrientationValues` enum and the Zod schema. Nothing derives one
 * from the other, so these tests keep them from drifting. The Python twin is
 * `py/test/test_rfc4_vocabulary.py`.
 */

import { test } from "vite-plus/test";
import { assertEquals } from "./_assert.ts";
import { AnatomicalOrientationValues } from "../src/types/rfc4.ts";
import { AnatomicalOrientationValuesSchema } from "../src/schemas/rfc4.ts";

const EXPECTED_COUNT = 24;

/**
 * The schema's own list of values.
 *
 * The export is annotated as a `ZodType` over the value union, which hides the
 * `options` a `z.enum` carries at runtime; reading it back is what lets the set
 * be compared in both directions rather than only table-to-schema.
 */
function schemaValues(): Set<string> {
  const { options } = AnatomicalOrientationValuesSchema as unknown as {
    options: readonly string[];
  };
  return new Set(options);
}

test("the schema holds exactly the values of the enum", () => {
  const fromEnum = Object.values(AnatomicalOrientationValues) as string[];
  assertEquals([...schemaValues()].sort(), [...fromEnum].sort());
  assertEquals(
    AnatomicalOrientationValuesSchema.safeParse("north-to-south").success,
    false,
  );
});

test("the vocabulary has not changed size", () => {
  assertEquals(
    Object.values(AnatomicalOrientationValues).length,
    EXPECTED_COUNT,
  );
  assertEquals(schemaValues().size, EXPECTED_COUNT);
});

test("every value reads a-to-b and its inverse b-to-a is a value", () => {
  // The NZ-AX-001 rule finds a value and its inverse by their two ends.
  const values = new Set<string>(Object.values(AnatomicalOrientationValues));
  for (const value of values) {
    const ends = value.split("-to-");
    assertEquals(ends.length, 2, value);
    assertEquals(ends[0] !== "" && ends[0] !== ends[1], true, value);
    assertEquals(values.has(`${ends[1]}-to-${ends[0]}`), true, value);
  }
});
