// SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC
// SPDX-License-Identifier: MIT
/**
 * Structural validation for OME-Zarr v0.4 image/multiscales metadata.
 *
 * Where the Zod schema validation in {@link validateMetadata} answers "is this
 * shaped like OME-Zarr?", the rules in this module answer "does this obey the
 * specification's structural invariants?" -- axis counts, axis ordering,
 * coordinate-transformation arity, finest-to-coarsest dataset ordering, and
 * OMERO channel color format. These are spec MUSTs that a JSON Schema cannot
 * express.
 *
 * Each rule is identified by a stable, kebab-case {@link SpecRule} value that is
 * part of the observable surface: the identifiers, their evaluation order, and
 * the dotted-segment location strings are kept byte-for-byte identical to the
 * package's Python implementation so the two stay in lockstep (a property the
 * cross-language parity tests assert). Rules fail fast -- the orchestrator
 * throws a {@link ValidationError} on the first violation, in canonical
 * specification order.
 *
 * This module provides the image/multiscales rule surface -- including the
 * RFC 4 anatomical-orientation checks -- plus the HCS plate/well rules, which
 * operate on separate metadata objects and are dispatched by the companion
 * {@link validatePlate} and {@link validateWell} entry points.
 */

import { type Axis, type Metadata } from "../types/zarr_metadata.ts";
import type { PlateMetadata, WellMetadata } from "../types/hcs.ts";
import { pyRepr } from "./py_format.ts";
import { ValidationError as ProblemsError } from "./validate.ts";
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
 * How much validation {@link validateStructural} performs.
 *
 * `"strict"` is the default and runs every structural image/multiscales rule.
 * `"schema_only"` skips them -- schema validation is the separate concern of
 * {@link validateMetadata}, which checks the raw attributes via Zod.
 */
export const ValidationLevel = {
  /** Skip structural rules; rely on Zod schema validation only. */
  SchemaOnly: "schema_only",
  /** Run every structural image/multiscales rule (the default). */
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
  /** The structural rule that was violated. */
  readonly rule: SpecRule;
  /** Dotted-segment location of the offending metadata node, if known. */
  readonly location?: string;
  /**
   * The rule text without the `Spec rule [...] violated: ` prefix.
   *
   * `Error.message` is the prefixed form, matching Python's `str(exc)`; this is
   * Python's `exc.message`, for callers that supply their own prefix.
   */
  readonly detail: string;

  constructor(rule: SpecRule, message: string, location?: string) {
    const where = location ? `${location}: ` : "";
    super([{ code: rule, message: where + message, path: "" }]);
    this.message = `Spec rule [${rule}] violated: ${message}`;
    this.detail = message;
    this.name = "ValidationError";
    this.rule = rule;
    if (location !== undefined) {
      this.location = location;
    }
  }
}

/**
 * The v0.6 `axes` schema is a `oneOf`: either 2 or 3 `space` axes, or two or
 * more `array` axes. An RFC-5 array coordinate system takes the second branch
 * and declares no `space` axis at all.
 */
const MIN_ARRAY_AXES = 2;

/**
 * Whether `axes` satisfies the `array` arm of the v0.6 axes schema.
 *
 * Only v0.6 has that arm; the v0.4 and v0.5 schemas require 2 or 3 `space`
 * axes unconditionally, so the space-axis floor is not relaxed for them.
 */
function takesArraySchemaBranch(
  axes: Pick<Axis, "type">[],
  version?: string,
): boolean {
  if (version === undefined || !isV06Version(version)) {
    return false;
  }
  return axes.filter((ax) => ax.type === "array").length >= MIN_ARRAY_AXES;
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
  if (count < 2 && !takesArraySchemaBranch(metadata.axes, version)) {
    throw new ValidationError(
      SpecRule.AxisOrder,
      `OME-Zarr v0.4, v0.5 and v0.6 require 2 or 3 'space' axes; ` +
        `found ${count}.`,
      "multiscales[0].axes",
    );
  }
}

/**
 * Validate each plate well's recorded indices against its `path`.
 *
 * Every `PlateWell` records a `path` of the form `"<row>/<column>"` (e.g.
 * `"B/03"`) alongside numeric `rowIndex` and `columnIndex` fields. OME-Zarr v0.4
 * requires these to agree: the row segment must name an entry in `plate.rows`
 * whose position equals `rowIndex`, and the column segment must name an entry in
 * `plate.columns` whose position equals `columnIndex`. The first offending well,
 * scanned in order, is reported.
 *
 * @param plate - The plate metadata whose wells are validated.
 * @throws {ValidationError} With {@link SpecRule.PlateRowIndexConsistency} for
 * the first well whose `path` is not `"<row>/<column>"`, whose row/column
 * segment is absent from `plate.rows`/`plate.columns`, or whose recorded
 * `rowIndex`/`columnIndex` disagrees with that segment's position; location
 * `plate.wells[i]`.
 */
export function validatePlateWellIndexConsistency(plate: PlateMetadata): void {
  const rowIndexByName = new Map<string, number>();
  plate.rows.forEach((row, i) => rowIndexByName.set(row.name, i));
  const columnIndexByName = new Map<string, number>();
  plate.columns.forEach((column, i) => columnIndexByName.set(column.name, i));
  for (let i = 0; i < plate.wells.length; i++) {
    const well = plate.wells[i];
    const location = `plate.wells[${i}]`;
    const parts = well.path.split("/");
    if (parts.length !== 2) {
      throw new ValidationError(
        SpecRule.PlateRowIndexConsistency,
        `Well path ${pyRepr(well.path)} must have the form '<row>/<column>'.`,
        location,
      );
    }
    const [rowName, columnName] = parts;
    const expectedRow = rowIndexByName.get(rowName);
    if (expectedRow === undefined) {
      throw new ValidationError(
        SpecRule.PlateRowIndexConsistency,
        `Well path ${pyRepr(well.path)} names row ${pyRepr(rowName)}, which ` +
          `is not declared in plate.rows.`,
        location,
      );
    }
    const expectedColumn = columnIndexByName.get(columnName);
    if (expectedColumn === undefined) {
      throw new ValidationError(
        SpecRule.PlateRowIndexConsistency,
        `Well path ${pyRepr(well.path)} names column ${pyRepr(columnName)}, ` +
          `which is not declared in plate.columns.`,
        location,
      );
    }
    if (well.rowIndex !== expectedRow) {
      throw new ValidationError(
        SpecRule.PlateRowIndexConsistency,
        `Well ${pyRepr(well.path)} has rowIndex ${well.rowIndex}, but row ` +
          `${pyRepr(rowName)} is at index ${expectedRow} in plate.rows.`,
        location,
      );
    }
    if (well.columnIndex !== expectedColumn) {
      throw new ValidationError(
        SpecRule.PlateRowIndexConsistency,
        `Well ${pyRepr(well.path)} has columnIndex ${well.columnIndex}, but ` +
          `column ${pyRepr(columnName)} is at index ${expectedColumn} in ` +
          `plate.columns.`,
        location,
      );
    }
  }
}

/**
 * Validate that well images reference an acquisition when required.
 *
 * When a plate declares more than one acquisition, every image in each of its
 * wells must carry an `acquisition` reference so the field can be attributed to
 * a specific acquisition. Plates with zero or one acquisition impose no such
 * requirement, so this rule is a no-op for them. The first image missing its
 * reference, scanned in order, is reported.
 *
 * @param plate - The plate metadata declaring the acquisitions.
 * @param well - The well metadata whose images are validated.
 * @throws {ValidationError} With {@link SpecRule.WellAcquisitionMissing} for the
 * first `WellImage` whose `acquisition` is absent while the plate declares
 * multiple acquisitions; location `well.images[i].acquisition`.
 */
export function validateWellAcquisition(
  plate: PlateMetadata,
  well: WellMetadata,
): void {
  const acquisitions = plate.acquisitions;
  if (acquisitions === undefined || acquisitions.length <= 1) {
    return;
  }
  for (let i = 0; i < well.images.length; i++) {
    const image = well.images[i];
    if (image.acquisition === undefined || image.acquisition === null) {
      throw new ValidationError(
        SpecRule.WellAcquisitionMissing,
        `Plate declares ${acquisitions.length} acquisitions, so well ` +
          `image ${i} must reference one via 'acquisition'.`,
        `well.images[${i}].acquisition`,
      );
    }
  }
}

/**
 * Run no rule: every image/multiscales rule is now checked on the document by
 * {@link validate} (`utils/validate.ts`), the JSON Schema then the rule table
 * (`rules.ts`). Kept, with its signature, until the structural API is
 * removed; the HCS rules stay in {@link validatePlate} and
 * {@link validateWell}.
 */
export function validateStructural(
  _metadata: Metadata,
  _options?: ValidateOptions,
  _version?: string,
): void {}

/**
 * Run the structural HCS plate rules in canonical specification order.
 *
 * The plate-level counterpart to {@link validateStructural}: it orchestrates
 * the structural rules that operate on a parsed {@link PlateMetadata}. Like its
 * image/multiscales sibling it is fail-fast -- the first {@link ValidationError}
 * thrown propagates to the caller and later rules do not run. The rules run in
 * this order:
 *
 * 1. {@link validatePlateWellIndexConsistency}
 *
 * Per-well image rules (e.g. acquisition references) are the separate concern
 * of {@link validateWell}, called where each well's own metadata is loaded.
 *
 * Under {@link ValidationLevel.SchemaOnly} this function returns immediately
 * without running any structural rule -- shape/schema validation is the
 * separate concern of {@link validateMetadata}, which checks the raw attributes
 * via Zod. The default level is {@link ValidationLevel.Strict}.
 *
 * @param plate - The parsed OME-Zarr v0.4 plate metadata to validate.
 * @param options - Validation options; defaults to
 * `{ level: "strict", allowUnknownFields: true }`.
 * @throws {ValidationError} For the first structural plate rule violated,
 * carrying the offending {@link SpecRule} and `location`. Never thrown under
 * {@link ValidationLevel.SchemaOnly}, which runs no structural rule.
 */
export function validatePlate(
  plate: PlateMetadata,
  options?: ValidateOptions,
): void {
  const resolved: Required<ValidateOptions> = {
    level: options?.level ?? ValidationLevel.Strict,
    allowUnknownFields: options?.allowUnknownFields ?? true,
  };
  if (resolved.level === ValidationLevel.SchemaOnly) {
    return;
  }
  validatePlateWellIndexConsistency(plate);
}

/**
 * Run the structural HCS well rules in canonical specification order.
 *
 * Validates a single {@link WellMetadata} in the context of its parent
 * {@link PlateMetadata} -- the plate's acquisition declarations govern whether
 * each well image must reference an acquisition. Fail-fast, like
 * {@link validateStructural} and {@link validatePlate}. The rules run in this
 * order:
 *
 * 1. {@link validateWellAcquisition}
 *
 * Under {@link ValidationLevel.SchemaOnly} this function returns immediately
 * without running any structural rule -- shape/schema validation is the
 * separate concern of {@link validateMetadata}, which checks the raw attributes
 * via Zod. The default level is {@link ValidationLevel.Strict}.
 *
 * @param plate - The parsed plate metadata that owns `well`; supplies the
 * acquisition context the well rules consult.
 * @param well - The parsed well metadata to validate.
 * @param options - Validation options; defaults to
 * `{ level: "strict", allowUnknownFields: true }`.
 * @throws {ValidationError} For the first structural well rule violated,
 * carrying the offending {@link SpecRule} and `location`. Never thrown under
 * {@link ValidationLevel.SchemaOnly}, which runs no structural rule.
 */
export function validateWell(
  plate: PlateMetadata,
  well: WellMetadata,
  options?: ValidateOptions,
): void {
  const resolved: Required<ValidateOptions> = {
    level: options?.level ?? ValidationLevel.Strict,
    allowUnknownFields: options?.allowUnknownFields ?? true,
  };
  if (resolved.level === ValidationLevel.SchemaOnly) {
    return;
  }
  validateWellAcquisition(plate, well);
}
