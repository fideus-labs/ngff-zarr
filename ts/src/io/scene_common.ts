// SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC
// SPDX-License-Identifier: MIT
/**
 * Scenes: images that share a spatial relationship (OME-Zarr 0.6).
 *
 * A scene is the Zarr group above a set of multiscale images. Its `ome.scene`
 * metadata declares the coordinate transformations between the images'
 * coordinate systems and, optionally, coordinate systems of its own, such as
 * a common world system the images map into. Transformation parameters
 * stored as arrays, displacement fields and the rotation and affine matrices
 * the writer moves out of the JSON document, live in a
 * `coordinateTransformations` subgroup beside the images. Mirrors the Python
 * port's `ngff_zarr.scene`. The layout is specified at
 * https://ngff.openmicroscopy.org/0.6/#scene-md.
 *
 * This module has no Node.js dependency: the Node and browser readers both
 * read scenes through it, and the Node and browser writers both write them
 * through it, each with its own array writer, to a directory (Node), a
 * `MemoryStore`, or an RFC-9 `.ozx` archive.
 */
import * as zarr from "zarrita";

import type { NgffMultiscales } from "../types/multiscales.ts";
import { NgffScene } from "../types/scene.ts";
import {
  isV06Version,
  NgffVersion,
  V06_ONDISK_VERSION,
} from "../types/supported_versions.ts";
import {
  type Axis,
  type CoordinateSystem,
  type CoordinateSystemIdentifier,
  INTRINSIC_COORDINATE_SYSTEM_NAME,
  type V06Transform,
} from "../types/zarr_metadata.ts";
import { detectVersion } from "../utils/parse_metadata.ts";
import {
  parseV06Transforms,
  serializeV06Transform,
  validateV06Transform,
} from "../utils/v06_metadata.ts";
import type { ZarrCodec } from "../utils/codecs.ts";
import {
  type ConsolidatableStore,
  consolidatedNodePaths,
  consolidateMetadata,
  datasetNodePaths,
} from "../utils/consolidate_metadata.ts";
import {
  checkMatrixDestinations,
  externalizeMatrixTransforms,
  type MatrixArrays,
  iterTransforms,
  namedMatrixPaths,
  resolveMatrixTransforms,
  writeMatrixArrays,
} from "../utils/matrix_transform_arrays.ts";
import { type ChunksPerShard, ensureRangeReads } from "../utils/sharding.ts";
import {
  ensureAncestorGroups,
  isPathBelowRoot,
  storeBelow,
} from "../utils/store_below.ts";
import type { ChunkCache } from "../utils/worker_pool.ts";
import { memoryStoreToZip } from "./rfc9_zip.ts";
import {
  checkRules,
  fieldHeader,
  fieldHeaders,
  ruleProblems,
  schemaProblems,
  ValidationError,
} from "../utils/validate.ts";
import {
  type ArrayWriterFactory,
  buildRootDocument,
  countMultiscalesWrites,
  DEFAULT_OZX_CHUNKS_PER_SHARD,
  gateAxisViews,
  gateOzxVersion,
  type OzxVersion,
  type ProgressCallback,
  writeMultiscalesGroup,
} from "./to_ngff_zarr_ozx_common.ts";

/** The versions whose metadata model defines scenes. */
export const SCENE_VERSIONS: readonly string[] = [
  NgffVersion.V06,
  NgffVersion.V09dev1,
];

/** The scene subset of `FromOmeZarrOptions`, forwarded by `fromOmeZarr`. */
export interface ReadSceneOptions {
  /**
   * Check that every transformation end resolves and that the coordinate
   * systems and images form one connected graph, and validate each image.
   */
  validate?: boolean;
  /** OME-Zarr version, if known. */
  version?: "0.4" | "0.5" | "0.6" | "0.9.dev1";
  /** Passed to the image reader for every image. */
  cache?: ChunkCache;
}

/** The scene subset of `ToOmeZarrOptions`, forwarded by `toOmeZarr`. */
export interface WriteSceneOptions {
  /** OME-Zarr specification version, 0.6 (the default) or later. */
  version?: "0.4" | "0.5" | "0.6" | "0.9.dev1";
  /**
   * With the default `true`, the root group's attributes are the scene's
   * alone. With `false`, the attributes an existing root group carries are
   * kept beside the scene metadata. The images are written over whatever
   * their paths hold either way. A transformation that references an array
   * or a field group by `path`, such as a `displacements` field, needs that
   * node written first, below the scene's store, and the scene written with
   * `overwrite: false`.
   */
  overwrite?: boolean;
  /**
   * Write consolidated metadata for the whole store at the root once the
   * images are written (default `true`).
   */
  consolidateMetadata?: boolean;
  /** How every image's arrays are sharded. */
  chunksPerShard?: ChunksPerShard;
  /** The codec pipeline of every image's arrays. */
  codecs?: ZarrCodec[];
  /**
   * Reports the writes of all the images together, chunks or whole shards,
   * as they complete.
   */
  onProgress?: ProgressCallback;
}

/** Reads the image below a scene: the port's `fromOmeZarr`. */
export type ImageReader = (
  store: string | zarr.Readable,
  options: { validate: boolean; cache?: ChunkCache },
) => Promise<NgffMultiscales>;

/** Whether `value` is a plain JSON object. */
function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/**
 * Reject an image path that is not a plain path below the scene group.
 *
 * The path is joined to the store; see {@link isPathBelowRoot} for the
 * characters a store does not read as written.
 */
export function checkImagePath(path: unknown): asserts path is string {
  if (!isPathBelowRoot(path)) {
    throw new Error(
      `Image path '${String(
        path,
      )}' must be a relative path below the scene group.`,
    );
  }
}

/** The coordinate systems the image carries once written at 0.6. */
function imageSystems(multiscales: NgffMultiscales): CoordinateSystem[] {
  const systems = multiscales.metadata.coordinateSystems;
  // The 0.6 writer declares the intrinsic system on an image that carries
  // no coordinate systems of its own.
  return systems !== undefined && systems.length > 0
    ? systems
    : [
        {
          name: INTRINSIC_COORDINATE_SYSTEM_NAME,
          axes: multiscales.metadata.axes,
        },
      ];
}

/**
 * The paths of the arrays and field groups the transformations reference.
 * Without `matrices`, the paths of the rotation and affine matrices are left
 * out: the writer stores those arrays itself.
 */
export function fieldPaths(
  transforms: V06Transform[],
  matrices: boolean = true,
): Set<string> {
  const paths = new Set<string>();
  for (const transform of transforms) {
    const path = (transform as { path?: unknown }).path;
    if (
      typeof path === "string" &&
      (matrices ||
        (transform.type !== "rotation" && transform.type !== "affine"))
    ) {
      paths.add(path);
    }
    const nested: V06Transform[] = [];
    if ("transformations" in transform) {
      for (const member of transform.transformations) {
        nested.push(
          "transformation" in member ? member.transformation : member,
        );
      }
    }
    if (transform.type === "bijection") {
      nested.push(transform.forward, transform.inverse);
    }
    for (const path of fieldPaths(nested, matrices)) {
      paths.add(path);
    }
  }
  return paths;
}

/**
 * Move the matrices in `serialized`, the written `transforms`, into arrays.
 *
 * Returns the matrices to write, keyed by path below the group as
 * {@link externalizeMatrixTransforms} assigns them, and the sorted paths of
 * the stored nodes the transformations reference and the writer does not
 * produce: the fields, and a matrix array a transform names without holding
 * its values. `reserved` holds the paths the write uses for other nodes, the
 * images; no matrix may land on one of those or on a field.
 */
export function externalizeMatrices(
  transforms: V06Transform[],
  serialized: unknown,
  reserved: Iterable<string> = [],
): { matrixArrays: MatrixArrays; fields: string[] } {
  const matrixArrays = externalizeMatrixTransforms(serialized, [
    ...reserved,
    ...fieldPaths(transforms, false),
  ]);
  const fields = [...fieldPaths(transforms)]
    .filter((path) => !matrixArrays.has(path))
    .sort();
  return { matrixArrays, fields };
}

/**
 * `document`, an `ome.scene` object or a transformation document, with each
 * rotation and affine matrix stored in an array below `store`, the group the
 * document was read from, loaded inline; see {@link resolveMatrixTransforms}.
 */
export async function resolveMatrices(
  document: Record<string, unknown>,
  store: zarr.Readable,
): Promise<Record<string, unknown>> {
  const raw = Array.isArray(document.coordinateTransformations)
    ? document.coordinateTransformations.filter(isRecord)
    : [];
  return {
    ...document,
    coordinateTransformations: await resolveMatrixTransforms(
      raw,
      zarr.root(store),
    ),
  };
}

/**
 * Throw unless the scene is one OME-Zarr `version` can express.
 *
 * Every image path stays below the scene group; the scene's coordinate
 * systems carry unique names and an axis model the version allows; every
 * transformation names its ends, they resolve, to a system the scene
 * declares or to one of the image at its path, and the transformation holds
 * for the two systems it joins. The rules that read the scene document alone,
 * such as its connected graph, run on it through `checkRules`.
 */
export function checkScene(
  scene: NgffScene,
  version: string = "0.6",
  fields: Record<string, unknown> = {},
): void {
  for (const path of Object.keys(scene.images)) {
    checkImagePath(path);
  }
  if (scene.coordinateTransformations.length === 0) {
    throw new Error("A scene declares at least one coordinate transformation.");
  }

  const local = new Map<string, CoordinateSystem>();
  // A repeated name breaks NGFF-CS-003, which the rules report.
  for (const system of scene.coordinateSystems ?? []) {
    if (system.name === "") {
      throw new Error(
        "Scene coordinateSystems names must be non-empty; got " +
          `${JSON.stringify(scene.coordinateSystems!.map((s) => s.name))}.`,
      );
    }
    local.set(system.name, system);
  }
  gateAxisViews(
    (scene.coordinateSystems ?? []).map((system, index) => ({
      location: `scene.coordinateSystems[${index}].axes`,
      axes: system.axes,
    })),
    version,
  );

  scene.coordinateTransformations.forEach((transform, index) => {
    const systems: CoordinateSystem[] = [];
    for (const side of ["input", "output"] as const) {
      const where = `coordinateTransformations[${index}].${side}`;
      const reference = transform[side];
      if (reference === undefined || reference.name === undefined) {
        throw new Error(
          `${where} must name a coordinate system: a ` +
            "CoordinateSystemIdentifier with a name, and the path of the " +
            "image that declares it unless the scene does.",
        );
      }
      if (reference.path === undefined) {
        // A name the scene does not declare breaks NGFF-SC-006, which the
        // rules report on the scene document.
        const system = local.get(reference.name);
        if (system !== undefined) systems.push(system);
        continue;
      }
      const image = Object.hasOwn(scene.images, reference.path)
        ? scene.images[reference.path]
        : undefined;
      if (image === undefined) {
        throw sceneReferenceError(
          `scene.${where}: references image '${reference.path}', which the ` +
            `scene does not contain; its images are ${JSON.stringify(
              Object.keys(scene.images).sort(),
            )}`,
        );
      }
      const declared = imageSystems(image);
      const system = declared.find((s) => s.name === reference.name);
      if (system === undefined) {
        throw sceneReferenceError(
          `scene.${where}: names coordinate system '${reference.name}' of ` +
            `image '${reference.path}', which declares ${JSON.stringify(
              declared.map((s) => s.name).sort(),
            )}`,
        );
      }
      systems.push(system);
    }

    if (systems.length < 2) return;
    // The rules, against the two systems the transformation joins, which may
    // belong to images. They resolve a reference by name, so the probe names
    // its ends apart when both refer to systems that share a name.
    const where = `coordinateTransformations[${index}]`;
    let names = [transform.input!.name!, transform.output!.name!];
    if (names[0] === names[1]) {
      names = ["input", "output"];
    }
    const probe = {
      ...transform,
      input: { name: names[0] },
      output: { name: names[1] },
    } as V06Transform;
    try {
      validateV06Transform(
        probe,
        [
          { name: names[0], axes: systems[0].axes },
          { name: names[1], axes: systems[1].axes },
        ],
        version,
        fields,
      );
    } catch (invalid) {
      if (!(invalid instanceof ValidationError)) throw invalid;
      // The probe is the only transformation of its document.
      throw new ValidationError(
        invalid.problems.map((problem) => ({
          ...problem,
          message: problem.message.replace(
            "coordinateTransformations[0]",
            `scene.${where}`,
          ),
        })),
      );
    }
  });

  // The rules see the images the scene document references; one that no
  // transformation references would stand apart from the graph.
  const referenced = new Set(
    scene.coordinateTransformations.flatMap((transform) =>
      [transform.input?.path, transform.output?.path].filter(
        (path) => path !== undefined,
      ),
    ),
  );
  const unlinked = Object.keys(scene.images)
    .filter((path) => !referenced.has(path))
    .sort();
  if (unlinked.length > 0) {
    throw new ValidationError([
      {
        code: "NGFF-CT-042",
        message: `scene: no transformation links the images ${JSON.stringify(unlinked)}`,
        path: "",
      },
    ]);
  }
}

/** Whether `store` holds a group at `path`. */
async function hasGroup(store: zarr.Readable, path: string): Promise<boolean> {
  try {
    await zarr.open(zarr.root(store).resolve(path), { kind: "group" });
    return true;
  } catch (error) {
    if (zarr.isZarritaError(error, "NotFoundError")) return false;
    throw error;
  }
}

/** A scene reference that resolves to no coordinate system of an image. */
function sceneReferenceError(message: string): ValidationError {
  return new ValidationError([{ code: "NGFF-SC-007", message, path: "" }]);
}

/** Serialize a scene's metadata to its `ome.scene` object. */
export function sceneToOmeValue(scene: NgffScene): Record<string, unknown> {
  const document: Record<string, unknown> = {};
  if (scene.coordinateSystems !== undefined) {
    document.coordinateSystems = scene.coordinateSystems.map((system) => ({
      name: system.name,
      axes: system.axes,
    }));
  }
  document.coordinateTransformations = scene.coordinateTransformations.map(
    serializeV06Transform,
  );
  return document;
}

/** Parse an `ome.scene` object into a scene's metadata. */
export function sceneFromOmeValue(
  document: Record<string, unknown>,
): Pick<NgffScene, "coordinateTransformations" | "coordinateSystems"> {
  let systems: CoordinateSystem[] | undefined;
  if (Array.isArray(document.coordinateSystems)) {
    systems = document.coordinateSystems.filter(isRecord).map((entry) => ({
      name: String(entry.name),
      axes: (Array.isArray(entry.axes) ? entry.axes : []) as Axis[],
    }));
  }
  const raw = Array.isArray(document.coordinateTransformations)
    ? document.coordinateTransformations.filter(isRecord)
    : [];
  const transforms = parseV06Transforms(
    raw,
    (systems ?? []).map((system) => system.name),
  );
  // The multiscales parser keeps a reference only when its name resolves in
  // the systems it is given. A scene's references mostly name systems of its
  // images, so they are restored as written.
  transforms.forEach((transform, index) => {
    for (const side of ["input", "output"] as const) {
      const reference = raw[index][side];
      if (isRecord(reference)) {
        const identifier: CoordinateSystemIdentifier = {};
        if (typeof reference.path === "string") {
          identifier.path = reference.path;
        }
        if (typeof reference.name === "string") {
          identifier.name = reference.name;
        }
        transform[side] = identifier;
      } else {
        delete transform[side];
      }
    }
  });
  return {
    coordinateTransformations: transforms,
    ...(systems !== undefined && { coordinateSystems: systems }),
  };
}

/**
 * The store of the image at `path` below the scene group: the path or URL
 * joined to the scene's, or for a store object, such as a `MemoryStore` or
 * a zipped `.ozx` store, the part of it below `path`.
 */
export function childStore(store: string, path: string): string;
export function childStore(
  store: string | zarr.Readable,
  path: string,
): string | zarr.Readable;
export function childStore(
  store: string | zarr.Readable,
  path: string,
): string | zarr.Readable {
  if (typeof store !== "string") {
    return storeBelow(store, path);
  }
  return `${store.replace(/\/+$/, "")}/${path}`;
}

/**
 * Read the scene `rootAttrs` declares, with the images it references;
 * `fromOmeZarr` calls this. `store` is the path, URL, or store object the
 * caller passed, below which `readImage` reads each referenced image;
 * `resolved` the store object `rootAttrs` was read from, the opened form of
 * `store`, from which the matrices stored in arrays are read. `validate`
 * validates each image and runs the spec checks of {@link checkScene} on the
 * result.
 */
export async function readScene(
  store: string | zarr.Readable,
  resolved: zarr.Readable,
  rootAttrs: Record<string, unknown>,
  readImage: ImageReader,
  options: ReadSceneOptions = {},
): Promise<NgffScene> {
  const validate = options.validate ?? false;
  const document = (rootAttrs.ome as Record<string, unknown>).scene;
  if (!isRecord(document)) {
    throw new Error(
      `The 'ome.scene' entry must be an object; got ${JSON.stringify(
        document,
      )}.`,
    );
  }
  const version = readVersion(rootAttrs, options);
  if (validate) {
    // The schema reads the document as stored, before any matrix is loaded.
    const problems = await schemaProblems(rootAttrs, version, "", "scene");
    if (problems.length > 0) {
      throw new ValidationError(problems);
    }
  }
  const resolvedDocument = await resolveMatrices(document, resolved);
  // The field rules read the header of each field image the scene names.
  const fields = validate
    ? await fieldHeaders(
        resolvedDocument.coordinateTransformations,
        await zarr.open(zarr.root(resolved), { kind: "group" }),
      )
    : {};
  if (validate) {
    const ome = rootAttrs.ome as Record<string, unknown>;
    const problems = ruleProblems(
      { ...rootAttrs, ome: { ...ome, scene: resolvedDocument, fields } },
      version,
    );
    if (problems.length > 0) {
      throw new ValidationError(problems);
    }
  }
  const { coordinateTransformations, coordinateSystems } =
    sceneFromOmeValue(resolvedDocument);
  const images: Record<string, NgffMultiscales> = {};
  for (const transform of coordinateTransformations) {
    for (const reference of [transform.input, transform.output]) {
      const path = reference?.path;
      if (path !== undefined && !Object.hasOwn(images, path)) {
        // The path comes from the store's own metadata and is joined to
        // the store, so it must not reach outside the scene group.
        checkImagePath(path);
        if (validate && !(await hasGroup(resolved, path))) {
          throw sceneReferenceError(
            `scene: the path '${path}' names no image group`,
          );
        }
        images[path] = await readImage(childStore(store, path), {
          validate,
          ...(options.cache !== undefined && { cache: options.cache }),
        });
      }
    }
  }
  const scene = new NgffScene({
    images,
    coordinateTransformations,
    ...(coordinateSystems !== undefined && { coordinateSystems }),
  });
  if (validate) {
    checkScene(scene, version, fields);
  }
  return scene;
}

/**
 * The version to read `rootAttrs` with: the requested one, checked against
 * the stored one when validating (the 0.6 family counts as one version), or
 * the stored one.
 */
export function readVersion(
  rootAttrs: Record<string, unknown>,
  options: { validate?: boolean; version?: string },
): string {
  const detected = detectVersion(rootAttrs);
  const requested = options.version;
  if ((options.validate ?? false) && requested !== undefined) {
    const versionsMatch =
      detected === requested ||
      (isV06Version(detected) && isV06Version(requested));
    if (!versionsMatch) {
      throw new Error(
        `Expected OME-Zarr version ${requested}, but found ${detected}`,
      );
    }
  }
  return requested ?? detected;
}

/**
 * The header of each field image the scene's transformations name that
 * `store` already holds, by path.
 */
async function storedFieldHeaders(
  store: zarr.Mutable,
  document: Record<string, unknown>,
): Promise<Record<string, unknown>> {
  const headers: Record<string, unknown> = Object.create(null);
  for (const transform of iterTransforms(document.coordinateTransformations)) {
    const path = transform.path;
    if (
      (transform.type !== "coordinates" &&
        transform.type !== "displacements") ||
      !isPathBelowRoot(path) ||
      (await store.get(`/${path}/zarr.json`)) === undefined
    ) {
      continue;
    }
    headers[path] = await fieldHeader(
      await zarr.open(zarr.root(store).resolve(path), { kind: "group" }),
    );
  }
  return headers;
}

/** Whether `rootAttrs` is the root document of a scene group. */
export function hasSceneMetadata(rootAttrs: Record<string, unknown>): boolean {
  return isRecord(rootAttrs.ome) && "scene" in rootAttrs.ome;
}

/**
 * Write a scene and its images to `store`; the Node and browser
 * `toOmeZarr` call this, and `toOmeZarrOzx` through {@link sceneToOzx}.
 *
 * The scene metadata lands in the root group's `ome.scene` and each image is
 * written below its path, at `options.version`, by the calling writer's
 * arrays (`arrayWriter`, given the codecs and sharding of `options`). The
 * scene is checked against the spec first ({@link checkScene}); nothing is
 * written when it fails. Each rotation and affine matrix goes to a float64
 * array below the scene group, at `coordinateTransformations/<name>` unless
 * the transform names a `path` ({@link externalizeMatrixTransforms}). A
 * transformation that references an array or a field group by `path`, such
 * as a `displacements` field, needs that node written first, below the
 * scene's store, and the scene written with `overwrite: false`, which also
 * keeps the root group's other attributes. The consolidated block at the
 * root lists every node the scene wrote: the scene's and each image's matrix
 * arrays, each image's datasets, and the groups above them.
 */
export async function writeSceneToStore(
  store: zarr.Mutable,
  scene: NgffScene,
  arrayWriter: ArrayWriterFactory,
  options: WriteSceneOptions = {},
): Promise<void> {
  const version = options.version ?? "0.6";
  if (!SCENE_VERSIONS.includes(version)) {
    throw new Error(
      `Scene metadata is defined from OME-Zarr 0.6; got version '${version}'.`,
    );
  }
  const document = sceneToOmeValue(scene);
  // Nothing is written until the scene, the fields it names and each image
  // pass the checks a validated read runs.
  const fields = await storedFieldHeaders(store, document);
  checkRules({ ome: { scene: document, fields } }, version);
  checkScene(scene, version, fields);
  for (const multiscales of Object.values(scene.images)) {
    buildRootDocument(multiscales.metadata, version as OzxVersion);
  }
  // The matrices go to arrays below the scene group, as an image's do; the
  // images and the fields claim their paths first.
  const { matrixArrays, fields: fieldNodes } = externalizeMatrices(
    scene.coordinateTransformations,
    document.coordinateTransformations,
    Object.keys(scene.images),
  );
  // A field transformation points at a node of the store, which the scene
  // writer does not produce: it has to be there already, so it is written
  // first and the scene keeps it.
  for (const path of [...fieldNodes, ...matrixArrays.keys()]) {
    checkImagePath(path);
  }
  if (fieldNodes.length > 0 && (options.overwrite ?? true)) {
    throw new Error(
      `The scene's transformations reference the nodes ${JSON.stringify(
        fieldNodes,
      )}; write those first with toOmeZarr() below the scene's store, then ` +
        "the scene with overwrite: false so they are kept.",
    );
  }
  for (const path of fieldNodes) {
    if ((await store.get(`/${path}/zarr.json`)) === undefined) {
      throw new Error(
        `The scene's transformations reference '${path}', which the store ` +
          "does not hold; write it first with toOmeZarr() below the scene's " +
          "store, then the scene with overwrite: false.",
      );
    }
  }
  if (fieldNodes.length > 0) {
    // A matrix named by path is read from the store, as a validated read
    // reads it.
    const stored = await resolveMatrices(sceneToOmeValue(scene), store);
    checkRules({ ome: { scene: stored, fields } }, version);
    checkScene(
      new NgffScene({ images: scene.images, ...sceneFromOmeValue(stored) }),
      version,
      fields,
    );
  }

  // A sharded array needs range reads, which an in-memory `Map` lacks.
  const root = zarr.root(ensureRangeReads(store));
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
        isRecord(ome) && isRecord(ome.scene)
          ? ome.scene.coordinateTransformations
          : undefined,
      ),
    );
  }
  const ondisk = version === "0.6" ? V06_ONDISK_VERSION : version;
  attributes.ome = { version: ondisk, scene: document };
  // The arrays land before the root names them, so a failed write leaves a
  // kept store readable.
  await writeMatrixArrays(root, matrixArrays);
  await zarr.create(root, { attributes });

  const nodePaths = new Set<string>([
    ...(await storedNodePaths(store, root, fieldNodes)),
    ...datasetNodePaths([...matrixArrays.keys()]),
  ]);
  const ensureAncestors = async (path: string): Promise<void> => {
    for (const ancestor of await ensureAncestorGroups(root, path)) {
      nodePaths.add(ancestor);
    }
    nodePaths.add(path);
  };

  const writeArray = arrayWriter({
    codecs: options.codecs,
    chunksPerShard: options.chunksPerShard,
  });
  const { onProgress } = options;
  const totalChunks = onProgress
    ? Object.values(scene.images).reduce(
        (total, multiscales) =>
          total + countMultiscalesWrites(multiscales, options.chunksPerShard),
        0,
      )
    : 0;
  let completedChunks = 0;
  for (const [path, multiscales] of Object.entries(scene.images)) {
    await ensureAncestors(path);
    // Report each image's writes on top of the images before it.
    const offset = completedChunks;
    const written = await writeMultiscalesGroup(
      root.resolve(path),
      multiscales,
      writeArray,
      version,
      onProgress
        ? (completed: number) => onProgress(offset + completed, totalChunks)
        : null,
      options.chunksPerShard,
    );
    for (const node of written) {
      nodePaths.add(`${path}/${node}`);
    }
    if (onProgress) {
      completedChunks += countMultiscalesWrites(
        multiscales,
        options.chunksPerShard,
      );
    }
  }
  if (options.consolidateMetadata ?? true) {
    await consolidateMetadata(
      store as unknown as ConsolidatableStore,
      [...nodePaths].sort(),
    );
  }
}

/**
 * The node paths a consolidated block at the root lists for the stored
 * nodes `fields`, such as displacement fields, that a scene's or a
 * transformation's transformations reference: each node, the groups above
 * it, which are created when the store lacks them, and the nodes the node's
 * own consolidated block lists, which `toOmeZarr` writes when it writes the
 * field. So the root block covers the field's arrays as well, as the Python
 * writer's, which consolidates the whole store, does.
 */
export async function storedNodePaths(
  store: zarr.Mutable,
  root: zarr.Location<zarr.Mutable>,
  fields: string[],
): Promise<string[]> {
  const nodes: string[] = [];
  for (const path of fields) {
    nodes.push(...(await ensureAncestorGroups(root, path)), path);
    const listed = await consolidatedNodePaths(
      storeBelow(store, path) as unknown as ConsolidatableStore,
    );
    nodes.push(...(listed ?? []).map((node) => `${path}/${node}`));
  }
  return nodes;
}

/** The `toOmeZarrOzx` subset of the options a scene is zipped with. */
export interface SceneOzxOptions {
  /** OME-Zarr version, 0.6 (the default) or 0.9.dev1. */
  version?: OzxVersion | undefined;
  /**
   * How every image's arrays are sharded; 2 chunks a shard along every axis
   * unless given, the `.ozx` default.
   */
  chunksPerShard?: ChunksPerShard | undefined;
  /** Codecs for every image's arrays (default: the writer's pipeline). */
  codecs?: ZarrCodec[] | undefined;
  /** Consolidate the whole archive's metadata at its root (default `true`). */
  consolidateMetadata?: boolean | undefined;
  /** Reports the writes of all the images together. */
  onProgress?: ProgressCallback | undefined;
}

/**
 * Refuse to write `transforms` in one piece, as an `.ozx` archive is, when
 * they reference stored nodes by `path`: such a node has to be in the store
 * before the scene or transformation is, and a fresh archive holds none.
 */
export function refuseStoredNodes(
  transforms: V06Transform[],
  what: "scene" | "transformation",
): void {
  const { fields } = externalizeMatrices(
    transforms,
    transforms.map(serializeV06Transform),
  );
  if (fields.length > 0) {
    throw new Error(
      `An .ozx archive is written in one piece, so a ${what} whose ` +
        `transformations reference the stored nodes ${JSON.stringify(
          fields,
        )} cannot be zipped with toOmeZarrOzx(). Stage it in a MemoryStore ` +
        "or a directory instead: write each node with toOmeZarr(store, " +
        `node, { path }), then the ${what} with { overwrite: false }, and ` +
        "pack the store with storeToZip().",
    );
  }
}

/**
 * `scene` and its images as an RFC-9 `.ozx` archive; the Node and browser
 * `toOmeZarrOzx` call this. The scene is written to a fresh `MemoryStore`
 * with {@link writeSceneToStore}, its images sharded as `.ozx` images are,
 * and zipped with the version in the archive's comment.
 */
export async function sceneToOzx(
  scene: NgffScene,
  arrayWriter: ArrayWriterFactory,
  options: SceneOzxOptions = {},
): Promise<Uint8Array> {
  const version = gateOzxVersion(options.version ?? "0.6");
  refuseStoredNodes(scene.coordinateTransformations, "scene");
  const store = new Map<string, Uint8Array>();
  await writeSceneToStore(store, scene, arrayWriter, {
    version,
    chunksPerShard: options.chunksPerShard ?? DEFAULT_OZX_CHUNKS_PER_SHARD,
    ...(options.codecs !== undefined && { codecs: options.codecs }),
    ...(options.consolidateMetadata !== undefined && {
      consolidateMetadata: options.consolidateMetadata,
    }),
    ...(options.onProgress !== undefined && { onProgress: options.onProgress }),
  });
  return memoryStoreToZip(store, { version });
}
