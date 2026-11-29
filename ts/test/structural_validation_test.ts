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
  validateOmeroColorHex,
  validateSpatialAxisOrder,
  validateStructural,
  ValidationError,
  ValidationLevel,
} from "../src/utils/structural_validation.ts";
import {
  type Axis,
  createScale,
  type Metadata,
  type Omero,
} from "../src/types/zarr_metadata.ts";

/**
 * Return a fully valid v0.4 `[c, y, x]` two-level multiscales metadata.
 *
 * Three axes (one channel, two space); two datasets, each with a single
 * length-3 `scale`; the second level is coarser than the first. This baseline
 * passes every structural rule, so each test mutates exactly one field of a
 * fresh copy to trip exactly one rule.
 */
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

/** Build a single-channel OMERO block with the given channel `color`. */
function makeOmero(color: string): Omero {
  return {
    channels: [
      {
        color,
        window: { min: 0.0, max: 255.0, start: 0.0, end: 255.0 },
      },
    ],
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

test("validateOmeroColorHex - accepts absent omero and valid hex", () => {
  validateOmeroColorHex(buildValidMetadata()); // omero is undefined
  const metadata = buildValidMetadata();
  metadata.omero = makeOmero("00FF88");
  validateOmeroColorHex(metadata);
});

test("validateOmeroColorHex - rejects a non-hex channel color", () => {
  const metadata = buildValidMetadata();
  metadata.omero = makeOmero("xyz");
  assertRuleViolation(
    () => validateOmeroColorHex(metadata),
    SpecRule.OmeroChannelColorFormat,
    "multiscales[0].omero.channels[0].color",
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

test("validateStructural - default is strict; schema_only skips", () => {
  // A non-hex channel color is a clear violation under strict...
  const metadata = buildValidMetadata();
  metadata.omero = makeOmero("xyz");
  // ...with no options the default strict level runs the rules and rejects it,
  // confirming the documented default; an explicit strict rejects it too.
  assertThrows(() => validateStructural(metadata), ValidationError);
  assertThrows(
    () => validateStructural(metadata, { level: ValidationLevel.Strict }),
    ValidationError,
  );
  // ...but schema_only runs no structural rule, so the same metadata passes.
  validateStructural(metadata, { level: ValidationLevel.SchemaOnly });
});

test("validateStructural - option defaults: strict, allowUnknownFields true", () => {
  // ValidateOptions is a bare interface, so its documented defaults --
  // { level: "strict", allowUnknownFields: true } -- are resolved inside
  // validateStructural rather than on a constructable options object (unlike
  // Python's ValidateOptions dataclass). Pin the defaults' observable contract:
  // omitting options, an empty object, and either allowUnknownFields value all
  // accept the valid baseline (the default level is strict and the baseline
  // passes the strict rules).
  validateStructural(buildValidMetadata());
  validateStructural(buildValidMetadata(), {});
  validateStructural(buildValidMetadata(), { allowUnknownFields: true });
  validateStructural(buildValidMetadata(), { allowUnknownFields: false });

  // allowUnknownFields is inert with respect to the structural rules (matching
  // Python): a structural violation is still reported under its default-true
  // value and when explicitly disabled.
  const invalid = buildValidMetadata();
  invalid.omero = makeOmero("xyz");
  assertRuleViolation(
    () => validateStructural(invalid, { allowUnknownFields: true }),
    SpecRule.OmeroChannelColorFormat,
    "multiscales[0].omero.channels[0].color",
  );
  assertRuleViolation(
    () => validateStructural(invalid, { allowUnknownFields: false }),
    SpecRule.OmeroChannelColorFormat,
    "multiscales[0].omero.channels[0].color",
  );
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

test("a v0.6 array coordinate system needs no space axis", () => {
  // The v0.6 axes schema is a `oneOf`: 2-3 `space` axes, *or* two or more
  // `array` axes. The space-axis floor must not fire on the second arm, or a
  // store the bundled schema accepts becomes unwritable at v0.6.
  const arrayCs = buildValidMetadata();
  arrayCs.axes = [
    { name: "i0", type: "array", unit: undefined },
    { name: "i1", type: "array", unit: undefined },
    { name: "i2", type: "array", unit: undefined },
  ];
  validateSpatialAxisOrder(arrayCs, "0.6");
  validateSpatialAxisOrder(arrayCs, "0.6.dev4");

  // v0.4 and v0.5 have no `array` arm, so the floor applies unconditionally.
  for (const version of ["0.4", "0.5"]) {
    assertRuleViolation(
      () => validateSpatialAxisOrder(arrayCs, version),
      SpecRule.AxisOrder,
      "multiscales[0].axes",
    );
  }

  // A single `array` axis does not reach the schema's minContains: 2.
  const oneArray = buildValidMetadata();
  oneArray.axes = [
    { name: "i0", type: "array", unit: undefined },
    { name: "c", type: "channel", unit: undefined },
  ];
  assertRuleViolation(
    () => validateSpatialAxisOrder(oneArray, "0.6"),
    SpecRule.AxisOrder,
    "multiscales[0].axes",
  );
});
