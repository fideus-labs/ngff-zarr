// SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC
// SPDX-License-Identifier: MIT
/**
 * Manifest test locking the structural-validation identifiers shared with the
 * Python port (`py/test/test_structural_validation_parity.py`): the exact set
 * and order of {@link SpecRule} identifiers, their lower-kebab-case format, and
 * the {@link ValidationLevel} values. The image/multiscales rules are in the
 * rule table, which both ports check against the same examples
 * (`rules_test.ts`); the identifiers stay until the structural API is removed.
 */

import { test } from "vite-plus/test";
import { assertEquals, assertMatch } from "./_assert.ts";
import { SpecRule, ValidationLevel } from "../src/mod.ts";

// The locked rule manifest, in declaration order. This identical literal list
// appears in the Python twin. Rules 1-9 and 11 are in the rule table and the
// JSON Schema, 10, 12 and 13 are removed, and the last two are the HCS
// plate/well rules dispatched by validatePlate / validateWell.
const CANONICAL_SPEC_RULE_IDS: string[] = [
  "axis-count",
  "axis-type",
  "axis-order",
  "axis-names-unique",
  "scale-length-mismatch",
  "global-coord-transform-after-per-level",
  "dataset-order-highest-to-lowest",
  "omero-channel-color-format",
  "axis-orientation-anatomical-type",
  "axis-orientation-on-non-space",
  "axis-orientation-unique-axis",
  "zarr-format",
  "ome-namespace",
  "plate-row-index-consistency",
  "well-acquisition-missing",
];

// ---------------------------------------------------------------------------
// Manifest: the locked SpecRule set, ordering, and format
// ---------------------------------------------------------------------------

test("SpecRule manifest is locked to the canonical identifier set", () => {
  const ruleValues: string[] = Object.values(SpecRule);
  // The exact set must equal the canonical manifest: adding, removing, or
  // renaming a rule must be a deliberate edit to CANONICAL_SPEC_RULE_IDS.
  assertEquals(new Set(ruleValues), new Set(CANONICAL_SPEC_RULE_IDS));
  // Declaration order is part of the cross-language contract, so lock it too;
  // this is the order the Python SpecRule enum must also declare.
  assertEquals(ruleValues, CANONICAL_SPEC_RULE_IDS);
  // No two members may share a value (which would create a silent alias).
  assertEquals(new Set(ruleValues).size, CANONICAL_SPEC_RULE_IDS.length);
});

test("SpecRule identifiers are lower-kebab-case", () => {
  // Each identifier is one or more lowercase ASCII words joined by hyphens.
  // The anchored RegExp.test is the equivalent of Python's re.fullmatch with
  // the identical pattern body `[a-z]+(-[a-z]+)*`.
  const kebab = /^[a-z]+(-[a-z]+)*$/;
  for (const value of Object.values(SpecRule)) {
    assertMatch(value, kebab);
  }
});

test("ValidationLevel manifest", () => {
  const levelValues: string[] = Object.values(ValidationLevel);
  // Exactly two levels, with the documented string values.
  assertEquals(new Set(levelValues), new Set(["schema_only", "strict"]));
  assertEquals(ValidationLevel.SchemaOnly, "schema_only");
  assertEquals(ValidationLevel.Strict, "strict");
});
