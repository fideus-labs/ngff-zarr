// SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC
// SPDX-License-Identifier: MIT
/**
 * A transformation on its own (OME-Zarr 0.6). Mirrors the Python port's
 * `ngff_zarr.transformation`.
 *
 * The spec's standalone transformation examples are documents that hold
 * `coordinateTransformations` and, optionally, `coordinateSystems`, without
 * an image: the shape of a scene without images. A transformation store is
 * a group whose `ome` metadata is such a document with one transformation.
 * Parameters that live in arrays, such as a `displacements` field, are nodes
 * below the store, written first, that the transformation references by
 * `path`; a rotation or affine matrix the writer stores there itself. No
 * Node.js dependency: both writers and both readers use it.
 */
import * as zarr from "zarrita";
import { NgffMultiscales } from "../types/multiscales.ts";
import { NgffScene } from "../types/scene.ts";
import { V06_ONDISK_VERSION } from "../types/supported_versions.ts";
import type { V06Transform } from "../types/zarr_metadata.ts";
import {
  consolidateMetadata,
  datasetNodePaths,
} from "../utils/consolidate_metadata.ts";
import {
  checkMatrixDestinations,
  namedMatrixPaths,
  writeMatrixArrays,
} from "../utils/matrix_transform_arrays.ts";
import { serializeV06Transform } from "../utils/v06_metadata.ts";
import {
  checkImagePath,
  externalizeMatrices,
  fieldPaths,
  readVersion,
  refuseStoredNodes,
  resolveMatrices,
  SCENE_VERSIONS,
  sceneFromOmeValue,
  storedNodePaths,
} from "./scene_common.ts";
import { memoryStoreToZip } from "./rfc9_zip.ts";
import { gateOzxVersion, type OzxVersion } from "./to_ngff_zarr_ozx_common.ts";
import {
  checkRules,
  ruleProblems,
  schemaProblems,
  ValidationError,
} from "../utils/validate.ts";

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** Whether `value` is a transformation object rather than an image or a scene. */
export function isV06Transform(value: unknown): value is V06Transform {
  return (
    isRecord(value) &&
    typeof value.type === "string" &&
    !(value instanceof NgffMultiscales) &&
    !(value instanceof NgffScene)
  );
}

/** Whether `rootAttrs` is the root document of a transformation store. */
export function hasTransformationMetadata(
  rootAttrs: Record<string, unknown>,
): boolean {
  const ome = rootAttrs.ome;
  return (
    isRecord(ome) &&
    "coordinateTransformations" in ome &&
    !("multiscales" in ome) &&
    !("scene" in ome)
  );
}

export interface WriteTransformationOptions {
  /** OME-Zarr specification version, 0.6 (the default) or later. */
  version?: "0.4" | "0.5" | "0.6" | "0.9.dev1";
  /**
   * With the default `true`, the root group's attributes are the
   * transformation's alone; with `false`, the attributes an existing root
   * group carries are kept beside it, as are the nodes the transformation
   * references by `path`, which have to be in the store already.
   */
  overwrite?: boolean;
  /**
   * Write consolidated metadata at the root, listing the nodes the
   * transformation references, once it is written (default `true`).
   */
  consolidateMetadata?: boolean;
}

/**
 * Write `transform` as the only transformation of `store`; `toOmeZarr`
 * calls this. The transformation lands in the root group's
 * `ome.coordinateTransformations`, the `coordinateSystems` it carries beside
 * it, and a rotation or affine matrix in a float64 array below the store, at
 * `coordinateTransformations/<name>` unless the transform names a `path`.
 */
export async function writeTransformation(
  store: zarr.Mutable,
  transform: V06Transform,
  options: WriteTransformationOptions = {},
): Promise<void> {
  const version = options.version ?? "0.6";
  if (!SCENE_VERSIONS.includes(version)) {
    throw new Error(
      "A transformation store is defined from OME-Zarr 0.6; got version " +
        `'${version}'.`,
    );
  }
  const serialized = [serializeV06Transform(transform)];
  const systems = transform.coordinateSystems && {
    coordinateSystems: transform.coordinateSystems,
  };
  checkRules({ ...systems, coordinateTransformations: serialized }, version);
  const { matrixArrays, fields } = externalizeMatrices([transform], serialized);
  for (const path of [...fields, ...matrixArrays.keys()]) {
    checkImagePath(path);
  }
  if (fields.length > 0 && (options.overwrite ?? true)) {
    throw new Error(
      `The transformation references the nodes ${JSON.stringify(
        fields,
      )}; write those first with toOmeZarr() below the store, then the ` +
        "transformation with overwrite: false so they are kept.",
    );
  }
  for (const path of fields) {
    if ((await store.get(`/${path}/zarr.json`)) === undefined) {
      throw new Error(
        `The transformation references '${path}', which the store does ` +
          "not hold; write it first with toOmeZarr() below the store, then " +
          "the transformation with overwrite: false.",
      );
    }
  }
  if (fields.length > 0) {
    // A matrix named by path is read from the store, as a validated read
    // reads it.
    const stored = {
      ...systems,
      coordinateTransformations: [serializeV06Transform(transform)],
    };
    checkRules(await resolveMatrices(stored, store), version);
  }
  const root = zarr.root(store);
  let attributes: Record<string, unknown> = {};
  if (options.overwrite === false) {
    try {
      const existing = await zarr.open(root, { kind: "group" });
      attributes = { ...(existing.attrs as Record<string, unknown>) };
    } catch (error) {
      // No root group yet: nothing to keep. A malformed root must surface,
      // not be replaced.
      if (!zarr.isZarritaError(error, "NotFoundError")) throw error;
    }
    // The store keeps what it holds: a matrix may only replace an array the
    // current root already names as one.
    const ome = attributes.ome;
    await checkMatrixDestinations(
      root,
      matrixArrays.keys(),
      namedMatrixPaths(
        isRecord(ome) ? ome.coordinateTransformations : undefined,
      ),
    );
  }
  attributes.ome = {
    version: version === "0.6" ? V06_ONDISK_VERSION : version,
    ...systems,
    coordinateTransformations: serialized,
  };
  // The arrays land before the root names them, so a failed write leaves a
  // kept store readable.
  await writeMatrixArrays(root, matrixArrays);
  await zarr.create(root, { attributes });
  const nodePaths = new Set([
    ...(await storedNodePaths(store, root, fields)),
    ...datasetNodePaths([...matrixArrays.keys()]),
  ]);
  if (options.consolidateMetadata ?? true) {
    await consolidateMetadata(store, [...nodePaths].sort());
  }
}

/**
 * `transform` on its own as an RFC-9 `.ozx` archive; the Node and browser
 * `toOmeZarrOzx` call this. The transformation is written to a fresh
 * `MemoryStore` with {@link writeTransformation}, at `options.version` (0.6
 * unless given) and consolidated unless `options.consolidateMetadata` is
 * `false`, and zipped with the version in the archive's comment. One that
 * references a stored node by `path` is refused, since the archive is
 * written in one piece.
 */
export async function transformationToOzx(
  transform: V06Transform,
  options: {
    version?: OzxVersion | undefined;
    consolidateMetadata?: boolean | undefined;
  } = {},
): Promise<Uint8Array> {
  const version = gateOzxVersion(options.version ?? "0.6");
  refuseStoredNodes([transform], "transformation");
  const store = new Map<string, Uint8Array>();
  await writeTransformation(store as unknown as zarr.Mutable, transform, {
    version,
    ...(options.consolidateMetadata !== undefined && {
      consolidateMetadata: options.consolidateMetadata,
    }),
  });
  return memoryStoreToZip(store, { version });
}

/**
 * The transformation `rootAttrs` declares, with the document's
 * `coordinateSystems`; `fromOmeZarr` calls this. `store` is the store object
 * the document was read from; a matrix stored in an array below it is loaded
 * inline. `validate` checks the document against the schema and the rules of
 * its version.
 */
export async function readTransformation(
  store: zarr.Readable,
  rootAttrs: Record<string, unknown>,
  options: { validate?: boolean; version?: string } = {},
): Promise<V06Transform> {
  const version = readVersion(rootAttrs, options);
  const stored = rootAttrs.ome as Record<string, unknown>;
  if (options.validate ?? false) {
    // A transformation store holds a scene document without images, which
    // the scene schema describes. It reads the document as stored, before
    // any matrix is loaded.
    const problems = await schemaProblems(
      { ...rootAttrs, ome: { ...stored, scene: stored } },
      version,
      "",
      "scene",
    );
    if (problems.length > 0) {
      throw new ValidationError(problems);
    }
  }
  const ome = await resolveMatrices(stored, store);
  if (options.validate ?? false) {
    const problems = ruleProblems({ ...rootAttrs, ome }, version);
    if (problems.length > 0) {
      throw new ValidationError(problems);
    }
  }
  const { coordinateTransformations, coordinateSystems } =
    sceneFromOmeValue(ome);
  if (coordinateTransformations.length !== 1) {
    throw new Error(
      "A transformation store holds one coordinateTransformations entry; " +
        `got ${coordinateTransformations.length}.`,
    );
  }
  const transform = coordinateTransformations[0];
  if (coordinateSystems !== undefined) {
    transform.coordinateSystems = coordinateSystems;
  }
  if (options.validate ?? false) {
    for (const path of fieldPaths([transform])) {
      checkImagePath(path);
    }
  }
  return transform;
}
