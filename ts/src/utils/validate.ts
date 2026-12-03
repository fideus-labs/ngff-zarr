// SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC
// SPDX-License-Identifier: MIT
/**
 * Validation of OME-Zarr metadata, the twin of the Python `ngff_zarr.validate`:
 * each group a store holds is checked against the official JSON Schema of
 * each kind of OME-Zarr Metadata it carries. The schemas are the files the
 * Python package bundles, generated into `schemas/ome_zarr_json_schemas.ts`.
 */
import * as zarr from "zarrita";
import type { Schema, Validator } from "@cfworker/json-schema";
import { isV06Version, NgffVersion } from "../types/supported_versions.ts";
import {
  iterTransforms,
  resolveMatrixTransforms,
} from "./matrix_transform_arrays.ts";
import * as rules from "./rules.ts";
import { isPathBelowRoot } from "./store_below.ts";

/** One way a group of an OME-Zarr store breaks the specification. */
export interface Problem {
  /** The rule broken, or `schema` for the official JSON Schema. */
  code: string;
  message: string;
  /** The group, as a path below the store root. */
  path: string;
}

function formatProblem(problem: Problem): string {
  const where = problem.path ? ` at '${problem.path}'` : "";
  return `[${problem.code}]${where} ${problem.message}`;
}

/** The metadata of an OME-Zarr store breaks the specification. */
export class ValidationError extends Error {
  /** Every way it does. */
  problems: Problem[];

  constructor(problems: Problem[]) {
    super(problems.map(formatProblem).join("\n"));
    this.name = "ValidationError";
    this.problems = problems;
  }
}

/** The JSON Schema each kind of OME-Zarr Metadata is checked against. */
const SCHEMA_OF_KEY: Record<string, string> = {
  multiscales: "image",
  "image-label": "label",
  plate: "plate",
  well: "well",
  scene: "scene",
  "bioformats2raw.layout": "bf2raw",
  series: "ome",
};

/**
 * 0.6 pre-release tags that earlier releases wrote and that the bundled
 * schemas no longer list; such a store is checked as 0.6. Mirrors the Python
 * `V06_SUPERSEDED_TAGS`.
 */
const V06_SUPERSEDED_TAGS = ["0.6.dev4"];

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/**
 * `schema` with the `minContains: 1` that a `contains` implies spelled out
 * wherever a `maxContains` sits beside it. The meaning is unchanged.
 * ponytail: @cfworker/json-schema 4.1.1 skips that implicit minimum when
 * `maxContains` is present; 4.1.6 fixes it, drop this after upgrading.
 */
function withExplicitMinContains(schema: unknown): unknown {
  if (Array.isArray(schema)) {
    return schema.map(withExplicitMinContains);
  }
  if (!isRecord(schema)) {
    return schema;
  }
  const copy: Record<string, unknown> = Object.fromEntries(
    Object.entries(schema).map(([key, value]) => [
      key,
      withExplicitMinContains(value),
    ]),
  );
  if ("contains" in copy && "maxContains" in copy && !("minContains" in copy)) {
    copy.minContains = 1;
  }
  return copy;
}

/**
 * The bundled schema tree a version reads from: its own, or for a
 * pre-release, the release it leads to (`0.6rc0` and `0.9.dev1` read `0.6`
 * and `0.9`). Mirrors the Python `_schemas_dir`.
 */
function schemaTree(version: string, trees: Record<string, unknown>): string {
  if (version in trees) {
    return version;
  }
  const preRelease = /^(\d+(?:\.\d+)*)(?:\.?(?:a|b|rc|dev)\d*)+$/.exec(version);
  if (preRelease !== null && preRelease[1] in trees) {
    return preRelease[1];
  }
  throw new Error(
    `No JSON Schema is bundled for OME-Zarr version '${version}'. Bundled ` +
      `versions: ${Object.keys(trees).sort().join(", ")}.`,
  );
}

const validators = new Map<string, Validator | null>();

/** The validator of `model` in a bundled tree, or null if it has none. */
async function validator(
  tree: string,
  model: string,
): Promise<Validator | null> {
  const key = `${tree}/${model}`;
  if (!validators.has(key)) {
    // Loaded on the first validated read only.
    const [{ Validator }, { OME_ZARR_JSON_SCHEMAS }] = await Promise.all([
      import("@cfworker/json-schema"),
      import("../schemas/ome_zarr_json_schemas.ts"),
    ]);
    const schemas = OME_ZARR_JSON_SCHEMAS[tree];
    const root = schemas.find((schema) =>
      String(schema.$id).endsWith(`/${model}.schema`),
    );
    let made: Validator | null = null;
    if (root !== undefined) {
      made = new Validator(withExplicitMinContains(root) as Schema, "2020-12");
      for (const schema of schemas) {
        if (schema !== root) {
          made.addSchema(withExplicitMinContains(schema) as Schema);
        }
      }
    }
    validators.set(key, made);
  }
  return validators.get(key) ?? null;
}

/**
 * Check a group's attributes against the JSON Schema of each kind of OME-Zarr
 * Metadata they hold, at `version`. `expected` names the schema the group is
 * read as (`image`, `scene`): it is checked even when the attributes lack its
 * key.
 */
export async function schemaProblems(
  attributes: Record<string, unknown>,
  version: string,
  path = "",
  expected?: string,
): Promise<Problem[]> {
  const found = "ome" in attributes ? attributes.ome : attributes;
  if (!isRecord(found)) {
    return [{ code: "schema", message: "'ome' is not a JSON object", path }];
  }
  let ome = found;
  if ("ome" in attributes && !("version" in ome)) {
    return [
      {
        code: "NGFF-GN-001",
        message: "the 'ome' metadata has no 'version'",
        path,
      },
    ];
  }
  if (V06_SUPERSEDED_TAGS.includes(ome.version as string)) {
    ome = { ...ome, version: "0.6" };
    attributes = { ...attributes, ome };
    version = "0.6";
  }
  const { OME_ZARR_JSON_SCHEMAS } =
    await import("../schemas/ome_zarr_json_schemas.ts");
  const tree = schemaTree(version, OME_ZARR_JSON_SCHEMAS);
  // A JSON round trip gives the document as stored: a reader may hand over
  // keys it left undefined, which the validator refuses as a type.
  const instance = JSON.parse(JSON.stringify(attributes));
  const problems: Problem[] = [];
  for (const [key, model] of Object.entries(SCHEMA_OF_KEY)) {
    const check =
      key in ome || model === expected ? await validator(tree, model) : null;
    if (check === null && model === expected) {
      problems.push({
        code: "schema",
        message: `OME-Zarr ${version} defines no ${model} metadata`,
        path,
      });
    }
    const result = check?.validate(instance);
    if (model === expected && !(key in ome) && result?.valid === true) {
      // A group read as a kind holds its metadata, which the 0.4 label,
      // plate and well schemas do not require.
      problems.push({
        code: "schema",
        message: `${model}.schema, #: '${key}' is a required property`,
        path,
      });
    }
    if (result !== undefined && !result.valid) {
      // The errors run from the document down to the value at fault; the
      // last one names it.
      const error = result.errors[result.errors.length - 1];
      problems.push({
        code: "schema",
        message: `${model}.schema, ${error.instanceLocation}: ${error.error}`,
        path,
      });
    }
  }
  return problems;
}

/**
 * Check a group's attributes against the rules beyond the JSON Schema
 * (`rules.ts`). `document` holds the matrices the group keeps in arrays
 * inline: the rules read values, the schema reads what is stored.
 */
export function ruleProblems(
  document: Record<string, unknown>,
  version: string,
  path = "",
): Problem[] {
  return rules
    .ruleProblems(document, isV06Version(version) ? NgffVersion.V06 : version)
    .map(([code, message]) => ({ code, message, path }));
}

/**
 * Throw {@link ValidationError} for the rules `document` breaks at `version`:
 * the writers' check of what they are about to write. Twin of the Python
 * `check_rules`.
 */
export function checkRules(
  document: Record<string, unknown>,
  version: string,
): void {
  const problems = ruleProblems(document, version);
  if (problems.length > 0) {
    throw new ValidationError(problems);
  }
}

/**
 * The OME-Zarr version a group's attributes declare. From 0.5 it is
 * `ome.version`; a missing one is reported by {@link schemaProblems}. Up to
 * 0.4 each kind of metadata carries its own `version`, and the spec defaults
 * it to 0.4. Twin of the Python `document_version`.
 */
export function documentVersion(attributes: Record<string, unknown>): string {
  if (isRecord(attributes.ome)) {
    const tag = attributes.ome.version;
    return typeof tag === "string" ? tag : NgffVersion.V05;
  }
  for (const key of ["multiscales", "image-label", "plate", "well"]) {
    let value = attributes[key];
    if (key === "multiscales" && Array.isArray(value)) value = value[0];
    if (isRecord(value) && typeof value.version === "string") {
      return value.version;
    }
  }
  return NgffVersion.V04;
}

/**
 * Check a group's attributes against the JSON Schema and, once the schema
 * accepts them, against the rules beyond it ({@link ruleProblems}).
 */
export async function groupProblems(
  attributes: Record<string, unknown>,
  version: string,
  path = "",
  expected?: string,
): Promise<Problem[]> {
  const problems = await schemaProblems(attributes, version, path, expected);
  return problems.length > 0
    ? problems
    : ruleProblems(attributes, version, path);
}

/**
 * Check a group's attributes against the OME-Zarr specification: the official
 * JSON Schema of each kind of OME-Zarr Metadata they hold, then the rules
 * beyond it. `version` defaults to the one the attributes declare; `model`
 * names a schema the group is read as, checked even when the attributes lack
 * its key. Twin of the Python `ngff_zarr.validate`.
 *
 * @throws {ValidationError} Listing every problem.
 */
export async function validate(
  attributes: Record<string, unknown>,
  version?: string,
  model?: string,
): Promise<void> {
  const problems = await groupProblems(
    attributes,
    version ?? documentVersion(attributes),
    "",
    model,
  );
  if (problems.length > 0) {
    throw new ValidationError(problems);
  }
}

/**
 * `attributes` of the group `node` with the matrices its multiscales keep in
 * arrays inline.
 */
async function withMatrices(
  attributes: Record<string, unknown>,
  node: zarr.Group<zarr.Readable>,
): Promise<Record<string, unknown>> {
  const ome = attributes.ome;
  if (!isRecord(ome) || !Array.isArray(ome.multiscales)) {
    return attributes;
  }
  const multiscales = await Promise.all(
    ome.multiscales.map(async (entry: unknown) =>
      isRecord(entry) && Array.isArray(entry.coordinateTransformations)
        ? {
            ...entry,
            coordinateTransformations: await resolveMatrixTransforms(
              entry.coordinateTransformations.filter(isRecord),
              node,
            ),
          }
        : entry,
    ),
  );
  return { ...attributes, ome: { ...ome, multiscales } };
}

/**
 * `attributes`, of the image group `node`, with the header of the array each
 * dataset names (`shape` and `data_type`) under its `array` key, null where
 * the path names no array.
 */
async function withArrays(
  attributes: Record<string, unknown>,
  node: zarr.Group<zarr.Readable>,
): Promise<Record<string, unknown>> {
  const inOme = isRecord(attributes.ome);
  const ome = (inOme ? attributes.ome : attributes) as Record<string, unknown>;
  if (!Array.isArray(ome.multiscales)) {
    return attributes;
  }
  const header = async (dataset: Record<string, unknown>) => {
    const path = dataset.path;
    if (typeof path !== "string") return null;
    try {
      const array = await zarr.open(node.resolve(path), { kind: "array" });
      return {
        shape: [...array.shape],
        data_type: String(array.dtype),
        dimension_names: array.dimensionNames ?? null,
      };
    } catch (error) {
      // No array there; any other failure is a read error to report.
      if (zarr.isZarritaError(error, "NotFoundError")) return null;
      throw error;
    }
  };
  const multiscales = await Promise.all(
    ome.multiscales.map(async (entry: unknown) =>
      isRecord(entry) && Array.isArray(entry.datasets)
        ? {
            ...entry,
            datasets: await Promise.all(
              entry.datasets.map(async (dataset: unknown) =>
                // The spec allows a name that is not below the group, but it
                // is not opened, so the array rules skip the dataset.
                isRecord(dataset) &&
                !(
                  typeof dataset.path === "string" &&
                  !isPathBelowRoot(dataset.path)
                )
                  ? { ...dataset, array: await header(dataset) }
                  : dataset,
              ),
            ),
          }
        : entry,
    ),
  );
  return inOme
    ? { ...attributes, ome: { ...ome, multiscales } }
    : { ...attributes, multiscales };
}

/**
 * {@link groupProblems} for the image group `node`, whose rules read the
 * matrices it keeps in arrays and the headers of its arrays.
 */
async function imageProblems(
  node: zarr.Group<zarr.Readable>,
  version: string,
  path: string,
): Promise<Problem[]> {
  const attributes = node.attrs as Record<string, unknown>;
  const problems = await schemaProblems(attributes, version, path, "image");
  if (problems.length > 0) return problems;
  let resolved;
  try {
    resolved = await withMatrices(attributes, node);
  } catch (error) {
    if (!(error instanceof ValidationError)) throw error;
    return error.problems.map((problem) => ({ ...problem, path }));
  }
  return ruleProblems(
    await withReferences(await withArrays(resolved, node), node),
    version,
    path,
  );
}

/**
 * Check a well group's attributes against the JSON Schema and, read with the
 * acquisitions of the plate it belongs to beside them, against the rules: the
 * fields of a well name the acquisitions of its plate. The plate's own rules
 * are left to the check of the plate, once.
 */
export async function wellProblems(
  attributes: Record<string, unknown>,
  plateAttributes: Record<string, unknown>,
  version: string,
  path = "",
): Promise<Problem[]> {
  const plateOme = isRecord(plateAttributes.ome)
    ? plateAttributes.ome
    : plateAttributes;
  const plate = plateOme.plate;
  const acquisitions = isRecord(plate) ? plate.acquisitions : undefined;
  const problems = await schemaProblems(attributes, version, path, "well");
  if (problems.length > 0) return problems;
  const ome = isRecord(attributes.ome) ? attributes.ome : attributes;
  return ruleProblems(
    { ome: { ...ome, plate: { acquisitions } } },
    version,
    path,
  ).filter((problem) => !problem.code.startsWith("NGFF-PL-"));
}

/**
 * `attributes`, of the group `node`, with what the store holds at the paths
 * its multiscales transformations name: under `label_systems` the coordinate
 * systems of each label image an end names, and under `fields` the header of
 * each coordinate or displacement field (see {@link fieldHeader}); null where
 * the path names no image.
 */
async function withReferences(
  attributes: Record<string, unknown>,
  node: zarr.Group<zarr.Readable>,
): Promise<Record<string, unknown>> {
  const ome = attributes.ome;
  if (!isRecord(ome) || !Array.isArray(ome.multiscales)) return attributes;
  // No prototype, so a path such as `__proto__` is a key like any other.
  const labelSystems: Record<string, unknown[] | null> = Object.create(null);
  const fields: Record<string, unknown> = Object.create(null);
  for (const entry of ome.multiscales) {
    if (!isRecord(entry)) continue;
    for (const transform of iterTransforms(entry.coordinateTransformations)) {
      for (const side of ["input", "output"]) {
        const reference = transform[side];
        const path = isRecord(reference) ? reference.path : undefined;
        if (typeof path === "string" && path.startsWith("labels/")) {
          const label = await group(node, path);
          labelSystems[path] = label === undefined ? null : systemNames(label);
        }
      }
    }
    Object.assign(
      fields,
      await fieldHeaders(entry.coordinateTransformations, node),
    );
  }
  return {
    ...attributes,
    ome: { ...ome, label_systems: labelSystems, fields },
  };
}

/** The names of the coordinate systems the multiscales of `node` declare. */
function systemNames(node: zarr.Group<zarr.Readable>): unknown[] {
  const attributes = node.attrs as Record<string, unknown>;
  const ome = isRecord(attributes.ome) ? attributes.ome : attributes;
  const entries = Array.isArray(ome.multiscales) ? ome.multiscales : [];
  return entries
    .filter(isRecord)
    .flatMap((entry) =>
      (Array.isArray(entry.coordinateSystems) ? entry.coordinateSystems : [])
        .filter(isRecord)
        .map((system) => system.name),
    );
}

/**
 * The {@link fieldHeader} of each field image a coordinate or displacement
 * transformation in `transforms` names below the group `node`, by path; null
 * where the path names no group.
 */
export async function fieldHeaders(
  transforms: unknown,
  node: zarr.Group<zarr.Readable>,
): Promise<Record<string, unknown>> {
  const headers: Record<string, unknown> = Object.create(null);
  for (const transform of iterTransforms(transforms)) {
    const path = transform.path;
    if (
      (transform.type === "coordinates" ||
        transform.type === "displacements") &&
      typeof path === "string"
    ) {
      const field = await group(node, path);
      headers[path] = field === undefined ? null : await fieldHeader(field);
    }
  }
  return headers;
}

/**
 * What the field rules read of the field image group `node`: the axes of the
 * coordinate system its first dataset maps to and the shape of that dataset's
 * array, or null when `node` holds no multiscale image.
 */
export async function fieldHeader(
  node: zarr.Group<zarr.Readable>,
): Promise<Record<string, unknown> | null> {
  const attributes = node.attrs as Record<string, unknown>;
  const ome = isRecord(attributes.ome) ? attributes.ome : attributes;
  const entry = Array.isArray(ome.multiscales) ? ome.multiscales[0] : undefined;
  if (!isRecord(entry)) return null;
  const stored = Array.isArray(entry.datasets) ? entry.datasets[0] : undefined;
  if (!isRecord(stored)) return null;
  // Only the first dataset's array is read.
  const firstOnly = await withArrays(
    { multiscales: [{ ...entry, datasets: [stored] }] },
    node,
  );
  const dataset = (
    (firstOnly.multiscales as Record<string, unknown>[])[0].datasets as Record<
      string,
      unknown
    >[]
  )[0];
  const transforms = dataset.coordinateTransformations;
  const first = Array.isArray(transforms) ? transforms[0] : undefined;
  const output = isRecord(first) ? first.output : undefined;
  const name = isRecord(output) ? output.name : undefined;
  let axes = entry.axes;
  for (const system of Array.isArray(entry.coordinateSystems)
    ? entry.coordinateSystems
    : []) {
    if (isRecord(system) && system.name === name) axes = system.axes;
  }
  // The first dataset names no array: no multiscale image is there.
  if (dataset.array === null) return null;
  const header = dataset.array;
  return { axes, shape: isRecord(header) ? header.shape : null };
}

/** The group `name` below `node`, or undefined. */
async function group(
  node: zarr.Group<zarr.Readable>,
  name: string,
): Promise<zarr.Group<zarr.Readable> | undefined> {
  // A name from the store's own metadata must stay below the group.
  if (!isPathBelowRoot(name)) {
    return undefined;
  }
  try {
    return await zarr.open(node.resolve(name), { kind: "group" });
  } catch (error) {
    // No group there; any other failure is a read error to report.
    if (zarr.isZarritaError(error, "NotFoundError")) {
      return undefined;
    }
    throw error;
  }
}

/**
 * Check the image group `root` and the label images its `labels` group lists.
 */
export async function storeProblems(
  root: zarr.Group<zarr.Readable>,
  version: string,
): Promise<Problem[]> {
  const problems = await imageProblems(root, version, "");
  const labels = await group(root, "labels");
  if (labels === undefined) {
    return problems;
  }
  const attributes = labels.attrs as Record<string, unknown>;
  if ("ome" in attributes && !isRecord(attributes.ome)) {
    return [
      ...problems,
      { code: "schema", message: "'ome' is not a JSON object", path: "labels" },
    ];
  }
  const ome = isRecord(attributes.ome) ? attributes.ome : attributes;
  const names = ome.labels;
  // No prototype, so a name such as `__proto__` is a key like any other.
  const groups: Record<string, { datasets: number | null } | null> =
    Object.create(null);
  const intermediate: Record<string, string[]> = Object.create(null);
  for (const name of Array.isArray(names) ? names : []) {
    if (typeof name !== "string") continue;
    const parts = name.split("/");
    for (let depth = 1; depth < parts.length; depth++) {
      const between = parts.slice(0, depth).join("/");
      if (Object.hasOwn(intermediate, between)) continue;
      const node = await group(labels, between);
      if (node !== undefined) {
        intermediate[between] = Object.keys(node.attrs).sort();
      }
    }
    const label = await group(labels, name);
    groups[name] =
      label === undefined ? null : { datasets: labelDatasets(label, name) };
    if (label !== undefined) {
      problems.push(...(await imageProblems(label, version, `labels/${name}`)));
    }
  }
  const document = {
    ...ome,
    label_groups: groups,
    intermediate_groups: intermediate,
    image_datasets: datasetCount(root),
  };
  return [...problems, ...ruleProblems(document, version, "labels")];
}

/**
 * The number of datasets of the label image group `label`, at
 * `labels/<name>`, when its original image is the image the `labels` group
 * belongs to, as the default of `image-label.source.image` names it.
 */
function labelDatasets(
  label: zarr.Group<zarr.Readable>,
  name: string,
): number | null {
  const attributes = label.attrs as Record<string, unknown>;
  const ome = isRecord(attributes.ome) ? attributes.ome : attributes;
  const imageLabel = ome["image-label"];
  const source = isRecord(imageLabel) ? imageLabel.source : undefined;
  const image = isRecord(source) ? source.image : undefined;
  if (
    image !== undefined &&
    normalize(`labels/${name}/${String(image)}`) !== "."
  ) {
    return null;
  }
  return datasetCount(label);
}

/** A relative path with its "." and ".." parts resolved, as `posixpath.normpath`. */
function normalize(path: string): string {
  const parts: string[] = [];
  for (const part of path.split("/")) {
    if (part === "" || part === ".") continue;
    if (part === ".." && parts.length > 0 && parts.at(-1) !== "..") parts.pop();
    else parts.push(part);
  }
  return parts.join("/") || ".";
}

/** The number of datasets of the first multiscales entry of `node`. */
function datasetCount(node: zarr.Group<zarr.Readable>): number | null {
  const attributes = node.attrs as Record<string, unknown>;
  const ome = isRecord(attributes.ome) ? attributes.ome : attributes;
  const entries = ome.multiscales;
  if (Array.isArray(entries) && isRecord(entries[0])) {
    const datasets = entries[0].datasets;
    return Array.isArray(datasets) ? datasets.length : null;
  }
  return null;
}
