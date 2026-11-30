// SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC
// SPDX-License-Identifier: MIT
/**
 * Declare an RFC-5 `displacements` or `coordinates` transform on an image.
 *
 * The field itself is an ordinary multiscale image whose component axis is
 * typed `displacement` or `coordinate`. The transformation that applies it
 * lives on the multiscales of the image it moves: one end is that image's
 * intrinsic coordinate system, `path` names the field's group, and the two
 * systems have as many axes as the field has spatial axes. Building that entry
 * by hand means reaching into the version metadata model and checking the
 * system references oneself; this function is that composition, checked, in
 * one call.
 *
 * The port of `declare_field_transform` in the Python package.
 */

import { NgffMultiscales } from "../types/multiscales.ts";
import {
  type Coordinates,
  type Displacements,
  INTRINSIC_COORDINATE_SYSTEM_NAME,
} from "../types/zarr_metadata.ts";

/** The field transformations a declaration may be. */
const TRANSFORM_TYPES = ["displacements", "coordinates"] as const;

export interface DeclareFieldTransformOptions {
  /** The path of the field's multiscale image group, relative to the image group. */
  path: string;
  /** Name of the declared coordinate system the transform maps from. */
  inputSystem: string;
  /**
   * Name of the declared coordinate system the transform maps onto. One of
   * `inputSystem` and `outputSystem` is the image's intrinsic coordinate
   * system.
   */
  outputSystem: string;
  /** `displacements` (the field holds offsets) or `coordinates` (absolute output positions). */
  transformType?: (typeof TRANSFORM_TYPES)[number];
  /** How a reader interpolates the field between grid points. */
  interpolation?: string;
}

/**
 * Return `multiscales`, the image the field moves, with the field transform
 * declared on it.
 *
 * Functional and additive: the argument is not mutated, and the entry is
 * appended to any `coordinateTransformations` already declared. The result
 * must be written at OME-Zarr 0.6 or later; earlier versions cannot carry
 * multiscale-level transformations.
 *
 * @throws If a named system is not declared, if neither is the intrinsic
 * coordinate system, or if the two differ in dimension.
 */
export function declareFieldTransform(
  multiscales: NgffMultiscales,
  options: DeclareFieldTransformOptions,
): NgffMultiscales {
  const {
    path,
    inputSystem,
    outputSystem,
    transformType = "displacements",
    interpolation = "linear",
  } = options;
  if (!(TRANSFORM_TYPES as readonly unknown[]).includes(transformType)) {
    throw new Error(
      `transformType must be one of ${TRANSFORM_TYPES.join(", ")}, got '${transformType}'`,
    );
  }
  const metadata = multiscales.metadata;
  const systems = metadata.coordinateSystems ?? [];
  // The writer maps the datasets to the first system, which it writes from
  // `metadata.axes`, or to an "intrinsic" one it synthesizes from them.
  const intrinsic = systems[0]?.name ?? INTRINSIC_COORDINATE_SYSTEM_NAME;
  const declared = new Map(
    systems.map((system) => [system.name, system.axes.length]),
  );
  declared.set(intrinsic, metadata.axes.length);
  for (const name of [inputSystem, outputSystem]) {
    if (!declared.has(name)) {
      throw new Error(
        `'${name}' names no declared coordinate system (declared: ${[
          ...declared.keys(),
        ]
          .sort()
          .join(", ")})`,
      );
    }
  }
  if (inputSystem !== intrinsic && outputSystem !== intrinsic) {
    throw new Error(
      `one of inputSystem and outputSystem must be the intrinsic coordinate ` +
        `system '${intrinsic}': a multiscales transformation starts or ends there`,
    );
  }
  if (declared.get(inputSystem) !== declared.get(outputSystem)) {
    throw new Error(
      `'${inputSystem}' names ${declared.get(inputSystem)} axes and ` +
        `'${outputSystem}' names ${declared.get(outputSystem)}; a field ` +
        `transform maps a point onto one of the same dimension, which is ` +
        `what the field holds per point`,
    );
  }

  const entry: Displacements | Coordinates = {
    type: transformType,
    path,
    interpolation,
    input: { name: inputSystem },
    output: { name: outputSystem },
  };
  return new NgffMultiscales({
    images: multiscales.images,
    metadata: {
      ...metadata,
      coordinateTransformations: [
        ...(metadata.coordinateTransformations ?? []),
        entry,
      ],
    },
    scaleFactors: multiscales.scaleFactors,
    method: multiscales.method,
    chunks: multiscales.chunks,
  });
}
