// SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC
// SPDX-License-Identifier: MIT
/**
 * What is left of the structural validation: the two axis counts the writers
 * check because they do not run the JSON Schema.
 *
 * Every rule is checked on the document by {@link validate}
 * (`utils/validate.ts`): the official JSON Schema, then the rule table
 * (`rules.ts`). {@link validateStructural}, {@link validatePlate} and
 * {@link validateWell} are deprecated: they check the rule table on a model
 * object. {@link SpecRule}, {@link ValidationLevel} and `ValidateOptions`
 * stay, unchanged in signature, until the structural API is removed. Mirrors
 * `py/ngff_zarr/structural_validation.py`.
 */

import type { Metadata } from "../types/zarr_metadata.ts";
import type { PlateMetadata, WellMetadata } from "../types/hcs.ts";
import { buildRootDocument } from "../io/to_ngff_zarr_ozx_common.ts";
import {
  checkRules,
  type Problem,
  ValidationError as ProblemsError,
  ruleProblems,
} from "./validate.ts";
import {
  isRfc3AxisModelAllowed,
  isV06Version,
} from "../types/supported_versions.ts";

/**
 * Stable, kebab-case identifiers for the structural specification rules.
 *
 * The string values are the observable surface -- they appear in
 * {@link ValidationError.rule}, logs, and tests -- and must match the package's
 * Python implementation exactly. Members are listed in canonical
 * specification-MUST evaluation order.
 */
export const SpecRule = {
  /** Axis count within the v0.4 range of 2..5 inclusive. */
  AxisCount: "axis-count",
  /** At most one `time` axis and at most one `channel` axis. */
  AxisType: "axis-type",
  /** time before channel before space; 2 or 3 space axes. */
  AxisOrder: "axis-order",
  /** Axis names are unique within a dataset. */
  AxisNamesUnique: "axis-names-unique",
  /** Every scale/translation vector length equals the axis count. */
  ScaleLengthMismatch: "scale-length-mismatch",
  /** Exactly one scale per dataset; a translation must follow it. */
  GlobalCoordTransformAfterPerLevel: "global-coord-transform-after-per-level",
  /** Datasets ordered finest to coarsest; spatial scale must not shrink. */
  DatasetOrderHighestToLowest: "dataset-order-highest-to-lowest",
  /** Each OMERO channel color is exactly six hexadecimal digits. */
  OmeroChannelColorFormat: "omero-channel-color-format",
  /** Each RFC 4 orientation `type` is "anatomical" (the only value defined). */
  AxisOrientationAnatomicalType: "axis-orientation-anatomical-type",
  /** Orientation is declared only on spatial axes (never time/channel). */
  AxisOrientationOnNonSpace: "axis-orientation-on-non-space",
  /** At most one direction per anatomical axis (antonyms are exclusive). */
  AxisOrientationUniqueAxis: "axis-orientation-unique-axis",
  /** A v0.5 entry implies a Zarr v3 store: a leaked `zarr_format` must be 3. */
  ZarrFormat: "zarr-format",
  /** A v0.5 entry must not retain a group-level `ome`/`multiscales` wrapper. */
  OmeNamespace: "ome-namespace",
  /** Each well's rowIndex/columnIndex agrees with the row/column in its path. */
  PlateRowIndexConsistency: "plate-row-index-consistency",
  /** Each well image references an acquisition when the plate declares many. */
  WellAcquisitionMissing: "well-acquisition-missing",
} as const;

/** Union of the {@link SpecRule} string values. */
export type SpecRule = (typeof SpecRule)[keyof typeof SpecRule];

/**
 * How much the deprecated {@link validateStructural}, {@link validatePlate}
 * and {@link validateWell} check. `"strict"`, the default, checks the rule
 * table; `"schema_only"` checks nothing. New code validates group attributes
 * with {@link validate} (`utils/validate.ts`), the JSON Schema then the rule
 * table.
 */
export const ValidationLevel = {
  /** Check nothing. */
  SchemaOnly: "schema_only",
  /** Check the rule table (the default). */
  Strict: "strict",
} as const;

/** Union of the {@link ValidationLevel} string values. */
export type ValidationLevel =
  (typeof ValidationLevel)[keyof typeof ValidationLevel];

/**
 * Options controlling structural validation.
 */
export interface ValidateOptions {
  /**
   * Validation level to run. Defaults to {@link ValidationLevel.Strict}
   * (`"strict"`).
   */
  level?: ValidationLevel;
  /**
   * Whether unknown metadata fields are tolerated. Defaults to `true`,
   * mirroring the parser, which warns on rather than rejects unknown fields.
   */
  allowUnknownFields?: boolean;
}

/**
 * Raised when a structural specification rule is violated.
 *
 * Carries the offending {@link SpecRule} and an optional `location` identifying
 * the offending metadata node in dotted-segment (JSON-Pointer-style) form, e.g.
 * `multiscales[0].datasets[2].coordinateTransformations[0]`. The `message` is
 * formatted as `Spec rule [<rule>] violated: <message>`.
 */
export class ValidationError extends ProblemsError {
  /**
   * The structural rule that was violated. Thrown by the deprecated
   * validators, the error lists every rule of the table broken in `problems`,
   * and this is the structural rule of the first of them that has one.
   */
  readonly rule: SpecRule | undefined;
  /** Dotted-segment location of the offending metadata node, if known. */
  readonly location?: string;
  /**
   * The rule text without the `Spec rule [...] violated: ` prefix.
   *
   * `Error.message` is the prefixed form, matching Python's `str(exc)`; this is
   * Python's `exc.message`, for callers that supply their own prefix.
   */
  readonly detail: string;

  constructor(
    rule: SpecRule | undefined,
    message: string,
    location?: string,
    problems?: Problem[],
  ) {
    const where = location ? `${location}: ` : "";
    super(
      problems ?? [{ code: String(rule), message: where + message, path: "" }],
    );
    this.message =
      rule === undefined ? message : `Spec rule [${rule}] violated: ${message}`;
    this.detail = message;
    this.name = "ValidationError";
    this.rule = rule;
    if (location !== undefined) {
      this.location = location;
    }
  }
}

/** The structural rule each code of the rule table carries on, where one does. */
const RULE_OF_CODE: Record<string, SpecRule> = {
  "axis-count": SpecRule.AxisCount,
  "axis-order": SpecRule.AxisOrder,
  "NGFF-AX-001": SpecRule.AxisNamesUnique,
  "NGFF-AX-002": SpecRule.AxisOrder,
  "NGFF-AX-003": SpecRule.AxisType,
  "NGFF-AX-004": SpecRule.AxisType,
  "NGFF-AX-005": SpecRule.AxisOrder,
  "NGFF-CT-003": SpecRule.GlobalCoordTransformAfterPerLevel,
  "NGFF-CT-004": SpecRule.ScaleLengthMismatch,
  "NGFF-CT-015": SpecRule.ScaleLengthMismatch,
  "NGFF-DS-001": SpecRule.DatasetOrderHighestToLowest,
  "NGFF-OM-001": SpecRule.OmeroChannelColorFormat,
  "NGFF-OM-003": SpecRule.OmeroChannelColorFormat,
  "NZ-AX-001": SpecRule.AxisOrientationUniqueAxis,
  "NGFF-PL-004": SpecRule.PlateRowIndexConsistency,
  "NGFF-PL-005": SpecRule.PlateRowIndexConsistency,
  "NGFF-PL-006": SpecRule.PlateRowIndexConsistency,
  "NGFF-PL-032": SpecRule.PlateRowIndexConsistency,
  "NGFF-WL-008": SpecRule.WellAcquisitionMissing,
  "NGFF-WL-009": SpecRule.WellAcquisitionMissing,
};

/**
 * Run `check`, throwing the problems of the rule table as this module's
 * {@link ValidationError}, which callers of the deprecated validators catch.
 */
function structuralErrors(check: () => void): void {
  try {
    check();
  } catch (error) {
    if (error instanceof ValidationError || !(error instanceof ProblemsError)) {
      throw error;
    }
    throw fromProblems(error.problems);
  }
}

function fromProblems(problems: Problem[]): ValidationError {
  // `.rule` and `.location` come from the first problem with a structural
  // rule; each problem's message starts with the location of its node.
  const first = problems.find((problem) => problem.code in RULE_OF_CODE);
  const { message } = new ProblemsError(problems);
  return new ValidationError(
    first && RULE_OF_CODE[first.code],
    message,
    first?.message.match(/^(\S+): /)?.[1],
    problems,
  );
}

/**
 * Validate that the axis count is within the v0.4-permitted range.
 *
 * OME-Zarr v0.4, v0.5 and v0.6 require between 2 and 5 axes, inclusive.
 *
 * @param metadata - The parsed multiscales metadata to validate.
 * @throws {ValidationError} With {@link SpecRule.AxisCount} when
 * `metadata.axes.length` lies outside `2..5`; location `multiscales[0].axes`.
 */
export function validateAxisCount(
  metadata: Pick<Metadata, "axes">,
  version?: string,
): void {
  if (isRfc3AxisModelAllowed(version)) {
    return;
  }
  const count = metadata.axes.length;
  if (count < 2 || count > 5) {
    throw new ValidationError(
      SpecRule.AxisCount,
      `OME-Zarr v0.4, v0.5 and v0.6 require between 2 and 5 axes, ` +
        `inclusive; found ${count}.`,
      "multiscales[0].axes",
    );
  }
}

/**
 * Validate the count of spatial axes.
 *
 * The spec requires 2 or 3 `space` axes. Their names are free: the spec only
 * recommends ordering them `zyx`.
 *
 * @param metadata - The parsed multiscales metadata to validate.
 * @throws {ValidationError} With {@link SpecRule.AxisOrder} when there are not
 * 2 or 3 `space` axes; location `multiscales[0].axes`.
 */
export function validateSpatialAxisOrder(
  metadata: Pick<Metadata, "axes">,
  version?: string,
): void {
  if (isRfc3AxisModelAllowed(version)) {
    return;
  }
  const spaceIndices: number[] = [];
  metadata.axes.forEach((ax, i) => {
    if (ax.type === "space") {
      spaceIndices.push(i);
    }
  });
  const count = spaceIndices.length;
  if (count > 3) {
    throw new ValidationError(
      SpecRule.AxisOrder,
      `OME-Zarr v0.4, v0.5 and v0.6 permit at most 3 'space' axes; ` +
        `found ${count}.`,
      "multiscales[0].axes",
    );
  }
  if (count < 2) {
    throw new ValidationError(
      SpecRule.AxisOrder,
      `OME-Zarr v0.4, v0.5 and v0.6 require 2 or 3 'space' axes; ` +
        `found ${count}.`,
      "multiscales[0].axes",
    );
  }
}

/**
 * Check `metadata` against the rule table, as a writer does before writing
 * it; {@link ValidationLevel.SchemaOnly} checks nothing.
 *
 * @deprecated Validate the group's attributes with {@link validate}
 * (`utils/validate.ts`).
 * @throws {ValidationError} Listing the rules `metadata` breaks.
 */
export function validateStructural(
  metadata: Metadata,
  options?: ValidateOptions,
  version?: string,
): void {
  if (options?.level === ValidationLevel.SchemaOnly) return;
  const tag = version ?? metadata.version ?? "0.4";
  const target = (isV06Version(tag) ? "0.6" : tag) as
    | "0.4"
    | "0.5"
    | "0.6"
    | "0.9.dev1";
  // The axis counts the schema checks on read, then the rule table, in one
  // error.
  const problems: Problem[] = [];
  for (const check of [
    () => validateAxisCount(metadata, target),
    () => validateSpatialAxisOrder(metadata, target),
    () => buildRootDocument(metadata, target, false),
  ]) {
    try {
      check();
    } catch (error) {
      if (error instanceof ProblemsError) {
        problems.push(...error.problems);
      } else if (error instanceof Error && error.constructor === Error) {
        // A transform that breaks its own constraints, such as a mapAxis that
        // is no permutation, cannot be serialized; the schema refuses it on
        // read, and the Python models on construction.
        problems.push({ code: "schema", message: error.message, path: "" });
      } else {
        throw error;
      }
    }
  }
  if (problems.length > 0) throw fromProblems(problems);
}

/**
 * Check `plate` against the plate rules of the rule table;
 * {@link ValidationLevel.SchemaOnly} checks nothing.
 *
 * @deprecated Validate the plate group's attributes with {@link validate}
 * (`utils/validate.ts`).
 * @throws {ValidationError} Listing the rules `plate` breaks.
 */
export function validatePlate(
  plate: PlateMetadata,
  options?: ValidateOptions,
): void {
  if (options?.level === ValidationLevel.SchemaOnly) return;
  structuralErrors(() =>
    checkRules({ plate: JSON.parse(JSON.stringify(plate)) }, plate.version),
  );
}

/**
 * Check `well` against the acquisitions of `plate` in the rule table; the
 * plate's own rules are left to {@link validatePlate}.
 * {@link ValidationLevel.SchemaOnly} checks nothing.
 *
 * @deprecated A validated read checks each well against its plate.
 * @throws {ValidationError} Listing the rules `well` breaks.
 */
export function validateWell(
  plate: PlateMetadata,
  well: WellMetadata,
  options?: ValidateOptions,
): void {
  if (options?.level === ValidationLevel.SchemaOnly) return;
  const problems = ruleProblems(
    JSON.parse(
      JSON.stringify({ plate: { acquisitions: plate.acquisitions }, well }),
    ),
    plate.version,
  ).filter((problem) => !problem.code.startsWith("NGFF-PL-"));
  if (problems.length > 0) throw fromProblems(problems);
}
