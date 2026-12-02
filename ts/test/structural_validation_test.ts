// SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC
// SPDX-License-Identifier: MIT
/**
 * Unit tests for the OME-Zarr v0.4 structural validation engine in
 * `../src/utils/structural_validation.ts`.
 *
 * One paired pass/fail test per structural rule: a shared, fully valid
 * `[c, y, x]` two-level baseline ({@link buildValidMetadata}) is mutated in
 * exactly one field to trip exactly one rule, asserting the raised
 * {@link ValidationError} carries the expected {@link SpecRule} and a populated
 * `location`. Each rule function is exercised directly so the violation is
 * isolated to that rule. Further tests cover the public surface (rule-identifier
 * strings, level values, error formatting) and the orchestrator's fail-fast
 * ordering and `schema_only` short-circuit.
 *
 * The rule identifiers and location strings are kept byte-for-byte identical to
 * the package's Python implementation; this suite mirrors
 * `py/test/test_structural_validation.py` so the two stay in lockstep.
 */

import { test } from "vite-plus/test";
import { assertEquals, assertInstanceOf, assertThrows } from "./_assert.ts";
import {
  SpecRule,
  validateAxisCount,
  validatePlate,
  validateSpatialAxisOrder,
  validateStructural,
  validateWell,
  ValidationError,
  ValidationLevel,
} from "../src/utils/structural_validation.ts";
import {
  type Axis,
  createMapAxis,
  createScale,
  type Metadata,
} from "../src/types/zarr_metadata.ts";

function buildValidMetadata(): Metadata {
  return {
    axes: [
      { name: "c", type: "channel", unit: undefined },
      { name: "y", type: "space", unit: undefined },
      { name: "x", type: "space", unit: undefined },
    ],
    datasets: [
      {
        path: "0",
        coordinateTransformations: [createScale([1.0, 1.0, 1.0])],
      },
      {
        path: "1",
        coordinateTransformations: [createScale([1.0, 2.0, 2.0])],
      },
    ],
    coordinateTransformations: undefined,
    omero: undefined,
    name: "image",
    version: "0.4",
  };
}

/**
 * Assert that `fn` throws a {@link ValidationError} carrying `expectedRule` and
 * exactly `expectedLocation` (a non-empty, populated location).
 */
function assertRuleViolation(
  fn: () => void,
  expectedRule: SpecRule,
  expectedLocation: string,
): void {
  const error = assertThrows(fn, ValidationError);
  assertEquals(error.rule, expectedRule);
  assertEquals(error.location, expectedLocation);
}

// ---------------------------------------------------------------------------
// Per-rule paired pass/fail tests
// ---------------------------------------------------------------------------

test("validateAxisCount - accepts the 3-axis baseline", () => {
  validateAxisCount(buildValidMetadata());
});

test("validateAxisCount - rejects counts outside 2..5", () => {
  for (const count of [1, 6]) {
    const metadata = buildValidMetadata();
    metadata.axes = Array.from({ length: count }, (): Axis => ({
      name: "x",
      type: "space",
      unit: undefined,
    }));
    assertRuleViolation(
      () => validateAxisCount(metadata),
      SpecRule.AxisCount,
      "multiscales[0].axes",
    );
  }
});

test("validateSpatialAxisOrder - accepts the (y, x) suffix", () => {
  validateSpatialAxisOrder(buildValidMetadata());
});

test("validateSpatialAxisOrder - spatial axis names are free", () => {
  // The spec only recommends ordering space axes zyx.
  const xy = buildValidMetadata();
  xy.axes = [
    { name: "c", type: "channel", unit: undefined },
    { name: "x", type: "space", unit: undefined },
    { name: "y", type: "space", unit: undefined },
  ];
  validateSpatialAxisOrder(xy);
});

test("validateSpatialAxisOrder - rejects too many space axes", () => {
  // Four space axes exceed the v0.4 maximum of three.
  const tooMany = buildValidMetadata();
  tooMany.axes = [
    { name: "z", type: "space", unit: undefined },
    { name: "z", type: "space", unit: undefined },
    { name: "y", type: "space", unit: undefined },
    { name: "x", type: "space", unit: undefined },
  ];
  assertRuleViolation(
    () => validateSpatialAxisOrder(tooMany),
    SpecRule.AxisOrder,
    "multiscales[0].axes",
  );
});

// ---------------------------------------------------------------------------
// Public-surface tests
// ---------------------------------------------------------------------------

test("SpecRule values are the exact kebab-case identifiers", () => {
  assertEquals(SpecRule.AxisCount, "axis-count");
  assertEquals(SpecRule.AxisType, "axis-type");
  assertEquals(SpecRule.AxisOrder, "axis-order");
  assertEquals(SpecRule.ScaleLengthMismatch, "scale-length-mismatch");
  assertEquals(
    SpecRule.GlobalCoordTransformAfterPerLevel,
    "global-coord-transform-after-per-level",
  );
  assertEquals(
    SpecRule.DatasetOrderHighestToLowest,
    "dataset-order-highest-to-lowest",
  );
  assertEquals(SpecRule.OmeroChannelColorFormat, "omero-channel-color-format");
});

test("ValidationLevel values match the spec strings", () => {
  assertEquals(ValidationLevel.Strict, "strict");
  assertEquals(ValidationLevel.SchemaOnly, "schema_only");
});

test("ValidationError formats its message and carries rule/location", () => {
  const error = new ValidationError(
    SpecRule.AxisCount,
    "found 6 axes",
    "multiscales[0].axes",
  );
  assertInstanceOf(error, ValidationError);
  assertInstanceOf(error, Error);
  assertEquals(error.name, "ValidationError");
  assertEquals(error.message, "Spec rule [axis-count] violated: found 6 axes");
  assertEquals(error.rule, SpecRule.AxisCount);
  assertEquals(error.location, "multiscales[0].axes");
});

// ---------------------------------------------------------------------------
// Orchestrator tests
// ---------------------------------------------------------------------------

test("validateStructural - accepts the valid baseline", () => {
  // Default options (strict) and an explicit strict both accept the baseline.
  validateStructural(buildValidMetadata());
  validateStructural(buildValidMetadata(), { level: ValidationLevel.Strict });
});

test("axis rules are inert at 0.9.dev1 but enforced below it", () => {
  // Six axes exceed the 2..5 range every released version imposes.
  const sixAxes = buildValidMetadata();
  sixAxes.axes = ["a", "b", "c", "d", "e", "f"].map((name) => ({
    name,
    type: "space" as const,
    unit: undefined,
  }));

  assertRuleViolation(
    () => validateAxisCount(sixAxes),
    SpecRule.AxisCount,
    "multiscales[0].axes",
  );
  for (const version of ["0.4", "0.5", "0.6"]) {
    assertRuleViolation(
      () => validateAxisCount(sixAxes, version),
      SpecRule.AxisCount,
      "multiscales[0].axes",
    );
  }
  // RFC-3 lifts the restriction, and only at 0.9.dev1.
  validateAxisCount(sixAxes, "0.9.dev1");
  validateSpatialAxisOrder(sixAxes, "0.9.dev1");
});

test("validateStructural reports a six-axis model through the rule table", () => {
  const sixAxes = buildValidMetadata();
  sixAxes.axes = [
    { name: "t", type: "time", unit: undefined },
    { name: "c", type: "channel", unit: undefined },
    { name: "q", type: "custom", unit: undefined },
    { name: "z", type: "space", unit: undefined },
    { name: "y", type: "space", unit: undefined },
    { name: "x", type: "space", unit: undefined },
  ];
  const error = assertThrows(
    () => validateStructural(sixAxes),
    ValidationError,
  );
  assertEquals(error.rule, SpecRule.AxisCount);
  assertEquals(
    error.problems.slice(0, 2).map((problem) => problem.code),
    ["axis-count", "NGFF-AX-004"],
  );
  // Four space axes break only the space axis count below 0.9.dev1.
  const fourSpace = buildValidMetadata();
  fourSpace.axes = ["w", "z", "y", "x"].map((name) => ({
    name,
    type: "space" as const,
    unit: undefined,
  }));
  fourSpace.datasets = [
    { path: "0", coordinateTransformations: [createScale([1, 1, 1, 1])] },
  ];
  for (const version of ["0.4", "0.5"]) {
    assertRuleViolation(
      () => validateStructural(fourSpace, undefined, version),
      SpecRule.AxisOrder,
      "multiscales[0].axes",
    );
  }
});

test("validateStructural reads a 0.6 pre-release tag as 0.6", () => {
  const metadata = buildValidMetadata();
  metadata.datasets = [
    { path: "0", coordinateTransformations: [createScale([1])] },
  ];
  for (const version of ["0.6", "0.6.dev4"]) {
    const error = assertThrows(
      () => validateStructural(metadata, undefined, version),
      ValidationError,
      "NGFF-CT-015",
    );
    assertEquals(error.rule, SpecRule.ScaleLengthMismatch);
  }
});

test("validateStructural reports a mapAxis that is no permutation with the rest", () => {
  const metadata = buildValidMetadata();
  metadata.axes = ["t", "c", "w", "z", "y", "x"].map((name) => ({
    name,
    type: "space" as const,
    unit: undefined,
  }));
  metadata.coordinateTransformations = [
    {
      ...createMapAxis([0, 0, 2, 3, 4, 5]),
      input: { name: "intrinsic" },
      output: { name: "intrinsic" },
    },
  ];
  const error = assertThrows(
    () => validateStructural(metadata, undefined, "0.6"),
    ValidationError,
    "mapAxis must be a permutation",
  );
  assertEquals(error.rule, SpecRule.AxisCount);
});

test("validateStructural reports a transform without input with the rules", () => {
  const metadata = buildValidMetadata();
  metadata.axes[2].name = "y";
  metadata.coordinateTransformations = [createScale([1, 1, 1])];
  const error = assertThrows(
    () => validateStructural(metadata, undefined, "0.6"),
    ValidationError,
  );
  assertEquals(error.rule, SpecRule.AxisNamesUnique);
});

test("fewer than two space axes is rejected below 0.9.dev1", () => {
  // The v0.4 and v0.5 axes schemas state minContains: 2 on `space` axes.
  // v0.6 adds an `array` arm, covered separately below.
  const oneSpace = buildValidMetadata();
  oneSpace.axes = [
    { name: "c", type: "channel", unit: undefined },
    { name: "x", type: "space", unit: undefined },
  ];
  assertRuleViolation(
    () => validateSpatialAxisOrder(oneSpace, "0.4"),
    SpecRule.AxisOrder,
    "multiscales[0].axes",
  );
  validateSpatialAxisOrder(oneSpace, "0.9.dev1");
});

test("array axes do not replace the space axes of a multiscales", () => {
  // The 0.4, 0.5 and 0.6 texts require 2 or 3 `space` axes in a multiscales,
  // even where the 0.6 schema admits a system of `array` axes.
  const arrayCs = buildValidMetadata();
  arrayCs.axes = [
    { name: "i0", type: "array", unit: undefined },
    { name: "i1", type: "array", unit: undefined },
    { name: "i2", type: "array", unit: undefined },
  ];
  for (const version of ["0.4", "0.5", "0.6"]) {
    assertRuleViolation(
      () => validateSpatialAxisOrder(arrayCs, version),
      SpecRule.AxisOrder,
      "multiscales[0].axes",
    );
  }
});

test("the deprecated validators check the rule table", () => {
  const plate = {
    columns: [{ name: "1" }],
    rows: [{ name: "A" }],
    wells: [{ path: "A/1", rowIndex: 1, columnIndex: 0 }],
    acquisitions: [{ id: 0 }, { id: 1 }],
    version: "0.4",
  };
  const well = { images: [{ path: "0" }], version: "0.4" };
  // The structural error of the deprecated API, as before the rule table.
  const plateError = assertThrows(
    () => validatePlate(plate),
    ValidationError,
    "NGFF-PL-004",
  );
  assertEquals(plateError.rule, SpecRule.PlateRowIndexConsistency);
  assertEquals(plateError.location, "plate.wells[0]");
  const wellError = assertThrows(
    () => validateWell(plate, well),
    ValidationError,
    "NGFF-WL-008",
  );
  assertEquals(wellError.rule, SpecRule.WellAcquisitionMissing);
  // A well rule with no structural counterpart carries no rule.
  const repeated = {
    images: [
      { path: "0", acquisition: 0 },
      { path: "0", acquisition: 0 },
    ],
    version: "0.4",
  };
  const repeatedError = assertThrows(
    () => validateWell(plate, repeated),
    ValidationError,
    "NGFF-WL-002",
  );
  assertEquals(repeatedError.rule, undefined);
  const schemaOnly = { level: ValidationLevel.SchemaOnly };
  validatePlate(plate, schemaOnly);
  validateWell(plate, well, schemaOnly);
});
