// SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC
// SPDX-License-Identifier: MIT
/**
 * The rules of the OME-Zarr specification that ngff-zarr checks beyond the
 * official JSON Schemas, the twin of the Python `ngff_zarr.rules`.
 *
 * The rule table is the Python package's `rules.json`. `schemas/ngff_rules.ts`
 * is generated from it and holds what the checks read: each rule's code and
 * the versions whose text states it. The checks run on a document the JSON
 * Schema accepted, so they rely on the shapes the schema enforces.
 */
import { NGFF_RULES, type NgffRule } from "../schemas/ngff_rules.ts";

export const RULES: ReadonlyMap<string, NgffRule> = new Map(
  NGFF_RULES.map((rule) => [rule.code, rule]),
);

/** How far a stored rotation may be from orthonormal, per matrix entry. */
export const ROTATION_TOLERANCE = 1e-5;

/** A broken rule: its code and what breaks it. */
export type Finding = [code: string, message: string];

type Json = Record<string, unknown>;

function isRecord(value: unknown): value is Json {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/**
 * The JSON objects in a list, and nothing for any other value: the schema
 * leaves parts of a document open, which may hold anything.
 */
function records(value: unknown): Json[] {
  return Array.isArray(value) ? value.filter(isRecord) : [];
}

/** The length of a list, or undefined for any other value. */
function length(value: unknown): number | undefined {
  return Array.isArray(value) ? value.length : undefined;
}

/** The types of the steps of a sequence. */
function steps(transform: Json): unknown[] {
  return records(transform.transformations).map((step) => step.type);
}

/**
 * The rules that the OME-Zarr Metadata in `attributes` breaks at `version`.
 */
export function ruleProblems(attributes: Json, version: string): Finding[] {
  const ome = ("ome" in attributes ? attributes.ome : attributes) as Json;
  return [
    ...axisFindings(ome),
    ...datasetFindings(ome),
    ...datasetTransformFindings(ome),
    ...omeroFindings(ome),
    ...imageLabelFindings(ome),
    ...plateFindings(ome),
    ...wellFindings(ome),
    ...uniqueFieldFindings(ome),
    ...labelsFindings(ome),
    ...systemFindings(ome),
    ...multiscaleTransformFindings(ome),
    ...arrayFindings(ome),
    ...transformationFindings(ome),
  ].filter(([code]) => RULES.get(code)!.versions.includes(version));
}

/** The order axes take by type; any other type takes the channel's place. */
const TYPE_RANK = new Map<unknown, number>([
  ["time", 0],
  ["channel", 1],
  ["space", 2],
]);

/**
 * Each list of axes in a document, where it is, and whether it belongs to a
 * multiscales entry, whose axes the spec constrains further.
 */
function* axisLists(ome: Json): Generator<[string, Json[], boolean]> {
  for (const [m, entry] of records(ome.multiscales).entries()) {
    if ("axes" in entry) {
      yield [`multiscales[${m}].axes`, records(entry.axes), true];
    }
    for (const [s, system] of records(entry.coordinateSystems).entries()) {
      const where = `multiscales[${m}].coordinateSystems[${s}].axes`;
      yield [where, records(system.axes), true];
    }
  }
  for (const [prefix, document] of [
    ["scene.", ome.scene],
    ["", ome],
  ] as const) {
    if (isRecord(document)) {
      for (const [s, system] of records(document.coordinateSystems).entries()) {
        yield [
          `${prefix}coordinateSystems[${s}].axes`,
          records(system.axes),
          false,
        ];
      }
    }
  }
}

/**
 * Check the names of every list of axes, and the types and order of the axes
 * of each multiscales entry.
 */
function* axisFindings(ome: Json): Generator<Finding> {
  for (const [where, axes, multiscale] of axisLists(ome)) {
    const names = axes.map((axis) => axis.name);
    const repeated = names.find((name, i) => names.indexOf(name) < i);
    if (repeated !== undefined) {
      yield [
        "NGFF-AX-001",
        `${where}: the axis name ${quote(repeated)} is repeated`,
      ];
    }
    // An orientation value reads "a-to-b"; its inverse is "b-to-a".
    const orientations = axes.flatMap((axis) => {
      const value = isRecord(axis.orientation)
        ? axis.orientation.value
        : undefined;
      return typeof value === "string"
        ? [value.split("-to-").sort().join("|")]
        : [];
    });
    if (new Set(orientations).size < orientations.length) {
      yield [
        "NZ-AX-001",
        `${where}: an orientation or its inverse appears twice`,
      ];
    }
    if (!multiscale) continue;
    const types = axes.map((axis) => axis.type);
    const count = (type: string) => types.filter((t) => t === type).length;
    // Up to 0.5 the schema counts the space axes; the 0.6 schema also admits
    // a system of array axes only, which the text forbids here.
    if (count("space") < 2 || count("space") > 3) {
      yield [
        "NGFF-AX-002",
        `${where}: ${count("space")} axes are of type space`,
      ];
    }
    if (count("time") > 1) {
      yield ["NGFF-AX-003", `${where}: ${count("time")} axes are of type time`];
    }
    const others = types.filter((t) => t !== "space" && t !== "time");
    if (others.length > 1) {
      yield [
        "NGFF-AX-004",
        `${where}: ${others.length} axes are of type channel or custom`,
      ];
    }
    const ranks = types.map((t) => TYPE_RANK.get(t) ?? 1);
    if (ranks.some((rank, i) => i > 0 && rank < ranks[i - 1])) {
      yield [
        "NGFF-AX-005",
        `${where}: the axes are not ordered time, channel or custom, space`,
      ];
    }
  }
}

function systemsOf(document: Json): Map<string, Json> {
  return new Map(
    records(document.coordinateSystems)
      .filter((system) => typeof system.name === "string")
      .map((system) => [system.name as string, system]),
  );
}

/**
 * The coordinate system a reference names in the same document, or undefined
 * when it points elsewhere or names none.
 */
function systemOf(
  reference: unknown,
  systems: Map<string, Json>,
): Json | undefined {
  if (!isRecord(reference) || hasPath(reference)) return undefined;
  const name = reference.name;
  return typeof name === "string" ? systems.get(name) : undefined;
}

/**
 * The axis count of the coordinate system a reference names in the same
 * document, or undefined when it points elsewhere.
 */
function axisCount(
  reference: unknown,
  systems: Map<string, Json>,
): number | undefined {
  const system = systemOf(reference, systems);
  return system === undefined ? undefined : length(system.axes);
}

/**
 * The axes of a multiscales entry: its own up to 0.5, and from 0.6 those of
 * the coordinate system its datasets map to. Undefined when that system is not
 * declared.
 */
function entryAxes(entry: Json): Json[] | undefined {
  if ("axes" in entry) return records(entry.axes);
  for (const dataset of records(entry.datasets)) {
    for (const transform of records(dataset.coordinateTransformations)) {
      const system = systemOf(transform.output, systemsOf(entry));
      return system === undefined ? undefined : records(system.axes);
    }
  }
  return undefined;
}

/**
 * Each list of axes the arrays of a multiscales entry match in length, and
 * what it is: the entry's own axes up to 0.5, and from 0.6 every coordinate
 * system of the entry.
 */
function entryAxisCounts(entry: Json): [string, number][] {
  if ("axes" in entry) return [["axes", records(entry.axes).length]];
  return records(entry.coordinateSystems).map((system) => [
    `axes of ${quote(system.name)}`,
    records(system.axes).length,
  ]);
}

/** The absolute value of each number of `vector`. */
function magnitudes(vector: unknown[] | undefined): unknown[] | undefined {
  return vector?.map((value) =>
    typeof value === "number" ? Math.abs(value) : value,
  );
}

/** The vector of the first scale in `transforms`, sequences included. */
function firstScale(transforms: Json[]): unknown[] | undefined {
  for (const transform of transforms) {
    const scale =
      transform.type === "sequence"
        ? firstScale(records(transform.transformations))
        : transform.type === "scale"
          ? transform.scale
          : undefined;
    if (Array.isArray(scale)) return scale;
  }
  return undefined;
}

/**
 * Check the scale and translation of each dataset of each multiscales entry,
 * and the order of its datasets.
 */
function* datasetFindings(ome: Json): Generator<Finding> {
  for (const [m, entry] of records(ome.multiscales).entries()) {
    const axes = entryAxes(entry);
    const datasets = records(entry.datasets);
    const levels: [string, Json][] = [
      ["", entry],
      ...datasets.map((dataset, d): [string, Json] => [
        `datasets[${d}].`,
        dataset,
      ]),
    ];
    for (const [prefix, level] of levels) {
      const where = `multiscales[${m}].${prefix}coordinateTransformations`;
      const transforms = records(level.coordinateTransformations);
      for (const transform of transforms) {
        const kind = transform.type;
        const vector =
          kind === "scale" || kind === "translation"
            ? transform[kind]
            : undefined;
        if (
          axes !== undefined &&
          Array.isArray(vector) &&
          vector.length !== axes.length
        ) {
          yield [
            "NGFF-CT-004",
            `${where}: ${kind} gives ${vector.length} values for ${axes.length} axes`,
          ];
        }
      }
      const kinds = transforms.map((transform) => transform.type);
      const first = kinds.indexOf("translation");
      if (first !== -1 && kinds.slice(first).includes("scale")) {
        yield [
          "NGFF-CT-003",
          `${where}: a translation is listed before the scale`,
        ];
      }
    }
    // The text orders the arrays by size. A reader adds their headers; the
    // writers' documents have none, and the magnitudes of their scales stand
    // in, the inverse order: a scale may be negative.
    const space = (axes ?? []).flatMap((axis, i) =>
      axis.type === "space" ? [i] : [],
    );
    const headers = datasets.map(header);
    const scales =
      headers.length > 0 && headers.every((h) => h !== undefined)
        ? headers.map((h) => (h!.shape as number[]).map((size) => -size))
        : datasets.map((dataset) =>
            magnitudes(firstScale(records(dataset.coordinateTransformations))),
          );
    for (let d = 1; d < scales.length; d++) {
      const [finer, coarser] = [scales[d - 1], scales[d]];
      if (
        finer?.length &&
        coarser?.length &&
        space.some(
          (i) =>
            i < Math.min(finer.length, coarser.length) &&
            (coarser[i] as number) < (finer[i] as number),
        )
      ) {
        yield [
          "NGFF-DS-001",
          `multiscales[${m}].datasets[${d}]: a spatial axis is finer than in the dataset before`,
        ];
      }
    }
  }
}

/**
 * Check the transformation of each dataset of each multiscales entry, as the
 * text from 0.6 restricts it: its type, the array it takes and the coordinate
 * system it gives.
 */
function* datasetTransformFindings(ome: Json): Generator<Finding> {
  for (const [m, entry] of records(ome.multiscales).entries()) {
    const systems = systemsOf(entry);
    for (const [d, dataset] of records(entry.datasets).entries()) {
      for (const [i, transform] of records(
        dataset.coordinateTransformations,
      ).entries()) {
        const where = `multiscales[${m}].datasets[${d}].coordinateTransformations[${i}]`;
        const kind = transform.type;
        const sequence = steps(transform);
        if (
          !(
            kind === "scale" ||
            kind === "identity" ||
            (kind === "sequence" &&
              sequence.length === 2 &&
              sequence[0] === "scale" &&
              sequence[1] === "translation")
          )
        ) {
          yield [
            "NGFF-CT-005",
            `${where}: a dataset takes a scale, an identity or a scale then a translation, not this ${plain(kind)}`,
          ];
        }
        const [source, target] = [transform.input, transform.output];
        if (isRecord(source) && source.path !== dataset.path) {
          yield [
            "NGFF-CT-006",
            `${where}: the input path ${quote(source.path)} is not the dataset path ${quote(dataset.path)}`,
          ];
        }
        if (isRecord(target) && systemOf(target, systems) === undefined) {
          yield [
            "NGFF-CT-007",
            `${where}: the output names no coordinate system of the entry: ${quote(target.name)}`,
          ];
        }
      }
    }
  }
}

/** The array header a reader added to `dataset`, when it has one. */
function header(dataset: Json): Json | undefined {
  const value = dataset.array;
  return isRecord(value) &&
    Array.isArray(value.shape) &&
    typeof value.data_type === "string"
    ? value
    : undefined;
}

/**
 * Check the array each dataset of each multiscales entry names, where the
 * reader added its header under `array`: that there is one, its dimensions
 * against the axes and the other datasets', its dimension names, and a
 * label's data type.
 */
function* arrayFindings(ome: Json): Generator<Finding> {
  const label = "image-label" in ome;
  for (const [m, entry] of records(ome.multiscales).entries()) {
    const counts = entryAxisCounts(entry);
    const names = records(entry.axes).map((axis) => axis.name);
    let first: [number, string] | undefined;
    for (const [d, dataset] of records(entry.datasets).entries()) {
      if (!("array" in dataset)) continue;
      const where = `multiscales[${m}].datasets[${d}]`;
      if (dataset.array === null) {
        yield [
          "NGFF-DS-004",
          `${where}: the path ${quote(dataset.path)} names no array`,
        ];
      }
      const found = header(dataset);
      if (found === undefined) continue;
      const ndim = (found.shape as unknown[]).length;
      const dtype = found.data_type as string;
      for (const [axes, count] of counts) {
        if (ndim !== count) {
          yield [
            "NGFF-DS-005",
            `${where}: the array has ${ndim} dimensions for the ${count} ${axes}`,
          ];
        }
      }
      if ("dimension_names" in found) {
        const dimensionNames = found.dimension_names;
        if (dimensionNames === null || dimensionNames === undefined) {
          yield [
            "NGFF-AX-007",
            `${where}: the array declares no dimension_names`,
          ];
        } else if (
          !Array.isArray(dimensionNames) ||
          dimensionNames.length !== names.length ||
          dimensionNames.some((name, i) => name !== names[i])
        ) {
          yield [
            "NGFF-AX-008",
            `${where}: the array's dimension_names ${Array.isArray(dimensionNames) ? pyList(dimensionNames) : quote(dimensionNames)} are not the axis names ${pyList(names)}`,
          ];
        }
      }
      if (label && !/^u?int\d+$/.test(dtype)) {
        yield [
          "NGFF-LB-003",
          `${where}: the label array holds ${dtype}, not integers`,
        ];
      }
      if (first === undefined) {
        first = [ndim, dtype];
        continue;
      }
      if (ndim !== first[0]) {
        yield [
          "NGFF-DS-002",
          `${where}: the array has ${ndim} dimensions, the first ${first[0]}`,
        ];
      }
      if (dtype !== first[1]) {
        yield [
          "NGFF-DS-008",
          `${where}: the array holds ${dtype}, the first ${first[1]}`,
        ];
      }
    }
  }
}

/** Check the color and the window of each OMERO channel. */
function* omeroFindings(ome: Json): Generator<Finding> {
  const channels = isRecord(ome.omero) ? records(ome.omero.channels) : [];
  for (const [c, channel] of channels.entries()) {
    const where = `omero.channels[${c}]`;
    const color = channel.color;
    if (!("color" in channel)) {
      yield ["NGFF-OM-003", `${where}: the channel has no color`];
    } else if (typeof color !== "string" || !/^[0-9A-Fa-f]{6}$/.test(color)) {
      yield [
        "NGFF-OM-001",
        `${where}: the color ${quote(color)} is not 6 hexadecimal digits`,
      ];
    }
    if (!("window" in channel)) {
      yield ["NGFF-OM-004", `${where}: the channel has no window`];
    }
  }
}

/**
 * Check that a label image is a multiscale image, and the label value of each
 * of its colors.
 */
function* imageLabelFindings(ome: Json): Generator<Finding> {
  const imageLabel = ome["image-label"];
  if ("image-label" in ome && !("multiscales" in ome)) {
    yield ["NGFF-IL-001", "image-label: the label image has no multiscales"];
  }
  const colors = isRecord(imageLabel) ? records(imageLabel.colors) : [];
  for (const [c, color] of colors.entries()) {
    if ("label-value" in color && !Number.isInteger(color["label-value"])) {
      yield [
        "NGFF-IL-007",
        `image-label.colors[${c}]: the label-value ${quote(color["label-value"])} is not an integer`,
      ];
    }
  }
}

/**
 * Check that each well of a plate names a declared row and column, and that
 * its path and its indices name the same well.
 */
function* plateFindings(ome: Json): Generator<Finding> {
  if (!isRecord(ome.plate)) return;
  const rows = records(ome.plate.rows).map((row) => row.name);
  const columns = records(ome.plate.columns).map((column) => column.name);
  for (const [w, well] of records(ome.plate.wells).entries()) {
    const where = `plate.wells[${w}]`;
    const [row, column] = [well.rowIndex, well.columnIndex];
    let indexed = true;
    for (const [code, index, names, field] of [
      ["NGFF-PL-004", row, rows, "rowIndex"],
      ["NGFF-PL-005", column, columns, "columnIndex"],
    ] as const) {
      if (
        !(
          Number.isInteger(index) &&
          (index as number) >= 0 &&
          (index as number) < names.length
        )
      ) {
        indexed = false;
        yield [
          code,
          `${where}: ${field} ${quote(index)} is not an index of the plate`,
        ];
      }
    }
    const path = well.path;
    const parts = typeof path === "string" ? path.split("/") : [];
    if (
      parts.length !== 2 ||
      !rows.includes(parts[0]) ||
      !columns.includes(parts[1])
    ) {
      yield [
        "NGFF-PL-032",
        `${where}: the path ${quote(path)} is not a row name, '/', a column name`,
      ];
    } else if (
      indexed &&
      (rows.indexOf(parts[0]) !== row || columns.indexOf(parts[1]) !== column)
    ) {
      yield [
        "NGFF-PL-006",
        `${where}: the path ${quote(path)} and its indices name different wells`,
      ];
    }
  }
}

/** A JSON value as the Python port's `repr` writes it. */
function quote(value: unknown): string {
  if (typeof value === "string") {
    // Python quotes a string that holds a single quote with double quotes,
    // and escapes the backslash, control characters and the quote it uses.
    const mark = value.includes("'") && !value.includes('"') ? '"' : "'";
    const escaped = [...value]
      .map((char) => {
        if (char === "\\" || char === mark) return `\\${char}`;
        const named: Record<string, string> = {
          "\n": "\\n",
          "\r": "\\r",
          "\t": "\\t",
        };
        if (named[char] !== undefined) return named[char];
        const code = char.charCodeAt(0);
        return code < 0x20 || code === 0x7f
          ? `\\x${code.toString(16).padStart(2, "0")}`
          : char;
      })
      .join("");
    return `${mark}${escaped}${mark}`;
  }
  if (value === null || value === undefined) return "None";
  if (typeof value === "boolean") return value ? "True" : "False";
  if (Array.isArray(value)) return `[${value.map(quote).join(", ")}]`;
  if (typeof value === "object") {
    const entries = Object.entries(value as Record<string, unknown>);
    return `{${entries.map(([k, v]) => `'${k}': ${quote(v)}`).join(", ")}}`;
  }
  return String(value);
}

/** Whether `value` is a JSON number. */
function isNumber(value: unknown): value is number {
  return typeof value === "number";
}

/** A JSON value as the Python port's `str` writes it into a message. */
function plain(value: unknown): string {
  return typeof value === "string" ? value : quote(value);
}

/** Whether a coordinate system reference names a path: one that is not omitted, null or empty. */
function hasPath(reference: Json): boolean {
  return (
    reference.path !== undefined &&
    reference.path !== null &&
    reference.path !== ""
  );
}

/** A list of names as the Python port's `repr` writes it. */
function pyList(names: unknown[]): string {
  return `[${names.map(quote).join(", ")}]`;
}

/** Check that the coordinate systems of each list carry unique names. */
function* systemFindings(ome: Json): Generator<Finding> {
  const lists: [string, unknown][] = [
    ...records(ome.multiscales).map((entry, m): [string, unknown] => [
      `multiscales[${m}].`,
      entry,
    ]),
    ["scene.", ome.scene],
    ["", ome],
  ];
  for (const [prefix, document] of lists) {
    if (!isRecord(document)) continue;
    const names = records(document.coordinateSystems).map(
      (system) => system.name,
    );
    const repeated = names.find((name, i) => names.indexOf(name) < i);
    if (repeated !== undefined) {
      yield [
        "NGFF-CS-003",
        `${prefix}coordinateSystems: the name ${quote(repeated)} is repeated`,
      ];
    }
  }
}

/** The transformations a multiscales entry may apply to a system of its labels. */
const LABEL_TRANSFORMS = ["identity", "scale", "translation"];

/**
 * Whether `transform` may map an image to one of its labels: the multiscales
 * text allows the three simple types, the labels text also a sequence of a
 * scale and a translation.
 */
function labelTransform(transform: Json): boolean {
  if (transform.type === "sequence") {
    const sequence = steps(transform);
    return (
      sequence.length === 2 &&
      sequence[0] === "scale" &&
      sequence[1] === "translation"
    );
  }
  return LABEL_TRANSFORMS.includes(transform.type as string);
}

/**
 * Check that the datasets of each multiscales entry map to one coordinate
 * system, the intrinsic one, and that each transformation of the entry from
 * it joins a system of the entry or of one of its labels.
 */
function* multiscaleTransformFindings(ome: Json): Generator<Finding> {
  for (const [m, entry] of records(ome.multiscales).entries()) {
    if (!("coordinateSystems" in entry)) continue;
    const outputs: unknown[] = [];
    for (const dataset of records(entry.datasets)) {
      for (const transform of records(dataset.coordinateTransformations).slice(
        0,
        1,
      )) {
        const output = transform.output;
        outputs.push(isRecord(output) ? output.name : undefined);
      }
    }
    const distinct = [...new Set(outputs)];
    if (distinct.length > 1) {
      yield [
        "NGFF-CT-010",
        `multiscales[${m}].datasets: the datasets map to the coordinate systems ${pyList(distinct.map(String).sort())}`,
      ];
    }
    const intrinsic = outputs[0];
    const systems = systemsOf(entry);
    for (const [i, transform] of records(
      entry.coordinateTransformations,
    ).entries()) {
      const where = `multiscales[${m}].coordinateTransformations[${i}]`;
      const ends = [transform.input, transform.output].map((end) =>
        isRecord(end) ? end : {},
      );
      const own = ends.map((end) => !hasPath(end) && end.name === intrinsic);
      if (!own.some(Boolean)) {
        yield [
          "NGFF-CT-012",
          `${where}: neither end is the intrinsic coordinate system ${quote(intrinsic)}`,
        ];
        continue;
      }
      const other = own[0] ? ends[1] : ends[0];
      if (hasPath(other)) {
        // The labels group may hold intermediate groups above an image.
        const parts = String(other.path).split("/");
        if (
          parts.length < 2 ||
          parts[0] !== "labels" ||
          parts.slice(1).some((part) => ["", ".", ".."].includes(part))
        ) {
          yield [
            "NGFF-CT-013",
            `${where}: the path ${quote(other.path)} names no labels group of the image`,
          ];
        } else {
          if (!labelTransform(transform)) {
            yield [
              "NGFF-CT-014",
              `${where}: a ${plain(transform.type)} maps to a labels group, which takes an identity, scale, translation or scale then translation`,
            ];
          }
          yield* labelSystemFindings(where, other, ome);
        }
      } else if (systemOf(other, systems) === undefined) {
        yield [
          "NGFF-CT-013",
          `${where}: the entry declares no coordinate system ${quote(other.name)}`,
        ];
      }
    }
  }
}

/**
 * Check that a reference into a labels group names a coordinate system of the
 * label image there, where the reader added under `label_systems` the names
 * each label image declares (null where the path names no image).
 */
function* labelSystemFindings(
  where: string,
  reference: Json,
  ome: Json,
): Generator<Finding> {
  const labelSystems = ome.label_systems;
  const path = String(reference.path);
  if (!isRecord(labelSystems) || !Object.hasOwn(labelSystems, path)) return;
  const names = labelSystems[path];
  if (names === null) {
    yield [
      "NGFF-CT-013",
      `${where}: the path ${quote(path)} names no label image`,
    ];
  } else if (Array.isArray(names) && !names.includes(reference.name)) {
    yield [
      "NGFF-CT-013",
      `${where}: the label image at ${quote(path)} declares no coordinate system ${quote(reference.name)}`,
    ];
  }
}

/**
 * Check that a field names each member of a plate or well list once:
 * acquisition ids, column and row names, field paths.
 */
function* uniqueFieldFindings(ome: Json): Generator<Finding> {
  const { plate, well } = ome;
  const lists: [string, string, unknown, string][] = [];
  if (isRecord(plate)) {
    lists.push(
      ["NGFF-PL-001", "plate.acquisitions", plate.acquisitions, "id"],
      ["NGFF-PL-019", "plate.columns", plate.columns, "name"],
      ["NGFF-PL-027", "plate.rows", plate.rows, "name"],
    );
  }
  if (isRecord(well)) {
    lists.push(["NGFF-WL-002", "well.images", well.images, "path"]);
  }
  for (const [code, where, members, field] of lists) {
    const values = records(members)
      .filter((member) => field in member)
      .map((member) => member[field]);
    const repeated = values.find((value, i) => values.indexOf(value) < i);
    if (repeated !== undefined) {
      yield [code, `${where}: the ${field} ${quote(repeated)} is repeated`];
    }
  }
}

/**
 * Check the document of a `labels` group, where the reader added what the
 * store holds under `label_groups`: that it lists paths, and that each names a
 * label image with as many datasets as the image (`image_datasets`).
 */
function* labelsFindings(ome: Json): Generator<Finding> {
  const groups = ome.label_groups;
  if (!isRecord(groups)) return;
  const count = ome.image_datasets;
  const intermediate = ome.intermediate_groups;
  for (const [path, keys] of Object.entries(
    isRecord(intermediate) ? intermediate : {},
  )) {
    if (Array.isArray(keys) && keys.includes("ome")) {
      yield [
        "NZ-LB-001",
        `labels/${path}: the group between labels and a label image holds OME-Zarr Metadata`,
      ];
    }
  }
  const names = ome.labels;
  if (
    !Array.isArray(names) ||
    !names.every((name) => typeof name === "string")
  ) {
    yield ["NGFF-LB-001", "labels: the key holds no list of paths"];
    return;
  }
  for (const [i, name] of names.entries()) {
    const where = `labels[${i}]`;
    if (typeof name !== "string" || !Object.hasOwn(groups, name)) continue;
    const found = groups[name];
    const datasets = isRecord(found) ? found.datasets : undefined;
    if (found === null) {
      yield [
        "NGFF-LB-002",
        `${where}: the path ${quote(name)} names no label image`,
      ];
    } else if (
      typeof count === "number" &&
      typeof datasets === "number" &&
      datasets !== count
    ) {
      yield [
        "NGFF-IL-002",
        `${where}: the label image has ${datasets} datasets, the image ${count}`,
      ];
    }
  }
}

/**
 * Check that each field of a well names one of the acquisitions of its plate,
 * in a document that holds the well beside the plate it belongs to. A field
 * must name an acquisition once the plate declares several, and the one it
 * names must be declared once the plate declares any.
 */
function* wellFindings(ome: Json): Generator<Finding> {
  const { plate, well } = ome;
  if (!isRecord(plate) || !isRecord(well)) return;
  const ids = records(plate.acquisitions).map((acquisition) => acquisition.id);
  if (ids.length === 0) return;
  for (const [i, image] of records(well.images).entries()) {
    const where = `well.images[${i}]`;
    if (!("acquisition" in image)) {
      if (ids.length < 2) continue;
      yield [
        "NGFF-WL-008",
        `${where}: the plate declares ${ids.length} acquisitions and the field names none`,
      ];
    } else if (!ids.includes(image.acquisition)) {
      yield [
        "NGFF-WL-009",
        `${where}: the acquisition ${quote(image.acquisition)} is not one the plate declares`,
      ];
    }
  }
}

/**
 * Check each coordinate transformation of a document against the axis counts
 * of the coordinate systems it maps between.
 */
function* transformationFindings(ome: Json): Generator<Finding> {
  // Transformations sit beside the systems they name: at the root of a
  // standalone transformation, in a scene and in each multiscales entry.
  const documents: [string, Json][] = [["", ome]];
  if (typeof ome.scene === "object" && ome.scene !== null) {
    documents.push(["scene.", ome.scene as Json]);
  }
  for (const [m, entry] of records(ome.multiscales).entries()) {
    documents.push([`multiscales[${m}].`, entry]);
  }
  for (const [prefix, document] of documents) {
    const systems = systemsOf(document);
    // The coordinate systems and transformations form a graph; an image a
    // reference names by path counts as one node, its systems being connected
    // through its own multiscales.
    let groups = [...systems.keys()].map((name) => new Set([`system:${name}`]));
    for (const [i, transform] of records(
      document.coordinateTransformations,
    ).entries()) {
      const where = `${prefix}coordinateTransformations[${i}]`;
      yield* dimensionFindings(
        where,
        transform,
        axisCount(transform.input, systems),
        axisCount(transform.output, systems),
        ome.fields,
        systems,
      );
      const ends: string[] = [];
      for (const side of ["input", "output"]) {
        const reference = transform[side];
        if (!isRecord(reference)) continue;
        if (hasPath(reference)) {
          ends.push(`path:${String(reference.path)}`);
        } else if (systemOf(reference, systems) !== undefined) {
          ends.push(`system:${String(reference.name)}`);
        } else if (prefix === "scene.") {
          yield [
            "NGFF-SC-006",
            `${where}.${side}: the scene declares no coordinate system ${quote(reference.name)}`,
          ];
        }
      }
      if (ends.length > 0) {
        const joined = groups.filter((group) =>
          ends.some((end) => group.has(end)),
        );
        groups = groups.filter((group) => !joined.includes(group));
        groups.push(
          new Set([...ends, ...joined.flatMap((group) => [...group])]),
        );
      }
    }
    if (prefix && groups.length > 1) {
      yield [
        "NGFF-CT-042",
        `${prefix.slice(0, -1)}: the coordinate systems fall into ${groups.length} groups no transformation links`,
      ];
    }
    for (const [d, dataset] of records(document.datasets).entries()) {
      for (const [i, transform] of records(
        dataset.coordinateTransformations,
      ).entries()) {
        // A dataset's array has as many dimensions as the system it maps to
        // has axes.
        const count = axisCount(transform.output, systems);
        yield* dimensionFindings(
          `${prefix}datasets[${d}].coordinateTransformations[${i}]`,
          transform,
          count,
          count,
        );
      }
    }
  }
}

/** The transformation types with as many output axes as input axes. */
const KEEPS_COUNT = [
  "identity",
  "scale",
  "translation",
  "rotation",
  "mapAxis",
  "bijection",
  "displacements",
];

/** Whether a step of a sequence has as many output axes as input axes. */
function keepsCount(step: Json): boolean {
  if (step.type === "sequence") {
    return records(step.transformations).every(keepsCount);
  }
  return KEEPS_COUNT.includes(step.type as string);
}

/**
 * The rotation or affine matrix `transform` holds inline. An empty one is
 * none: the matrix is in the array its `path` names.
 */
function inlineMatrix(transform: Json): unknown[] | undefined {
  const matrix = transform[String(transform.type)];
  return Array.isArray(matrix) && matrix.length > 0 ? matrix : undefined;
}

/** The axis count after a step of a sequence, when it follows from the step. */
function axesAfter(step: Json, count: number | undefined): number | undefined {
  const kind = step.type;
  if (KEEPS_COUNT.includes(kind as string)) {
    return count;
  }
  const affine = kind === "affine" ? inlineMatrix(step) : undefined;
  if (affine !== undefined) {
    return affine.length;
  }
  if (kind === "projectAxis" && count !== undefined) {
    const dropped = length(step.droppedInputs ?? []);
    const created = length(step.createdOutputs ?? []);
    if (dropped !== undefined && created !== undefined) {
      return count - dropped + created;
    }
  }
  if (kind === "sequence") {
    for (const inner of records(step.transformations)) {
      count = axesAfter(inner, count);
    }
    return count;
  }
  if (kind === "byDimension") {
    // Every output axis belongs to exactly one item.
    const outputs = records(step.transformations).map((item) =>
      length(item.outputAxes),
    );
    if (outputs.every((output) => output !== undefined)) {
      return outputs.reduce((sum, output) => sum + output, 0);
    }
  }
  return undefined;
}

/** The determinant of a square matrix, by Gaussian elimination. */
function determinant(matrix: number[][]): number {
  const rows = matrix.map((row) => [...row]);
  let result = 1;
  for (let column = 0; column < rows.length; column++) {
    let pivot = column;
    for (let row = column + 1; row < rows.length; row++) {
      if (Math.abs(rows[row][column]) > Math.abs(rows[pivot][column])) {
        pivot = row;
      }
    }
    if (rows[pivot][column] === 0) return 0;
    if (pivot !== column) {
      [rows[pivot], rows[column]] = [rows[column], rows[pivot]];
      result = -result;
    }
    result *= rows[column][column];
    for (let row = column + 1; row < rows.length; row++) {
      const factor = rows[row][column] / rows[column][column];
      for (let k = column; k < rows.length; k++) {
        rows[row][k] -= factor * rows[column][k];
      }
    }
  }
  return result;
}

function orthonormal(matrix: number[][]): boolean {
  for (let i = 0; i < matrix.length; i++) {
    for (let j = 0; j < matrix.length; j++) {
      const dot = matrix[i].reduce(
        (sum, value, k) => sum + value * matrix[j][k],
        0,
      );
      if (Math.abs(dot - (i === j ? 1 : 0)) > ROTATION_TOLERANCE) return false;
    }
  }
  return Math.abs(determinant(matrix) - 1) <= ROTATION_TOLERANCE;
}

/** The known counts among `inputCount` and `outputCount`, once each, sorted. */
function counted(...counts: (number | undefined)[]): number[] {
  return [...new Set(counts)]
    .filter((count): count is number => count !== undefined)
    .sort((a, b) => a - b);
}

/**
 * Check a transformation's parameters against `inputCount` input and
 * `outputCount` output axes, either of which may be unknown, and a coordinate
 * or displacement field against the header of the image its path names, which
 * the reader added under `fields`. A transformation inside a wrapper that
 * names a coordinate system of `systems` is checked against its axes.
 */
function* dimensionFindings(
  where: string,
  transform: Json,
  inputCount: number | undefined,
  outputCount: number | undefined,
  fields?: unknown,
  systems?: Map<string, Json>,
): Generator<Finding> {
  if (systems) {
    inputCount = axisCount(transform.input, systems) ?? inputCount;
    outputCount = axisCount(transform.output, systems) ?? outputCount;
  }
  const kind = transform.type;
  const known = inputCount !== undefined && outputCount !== undefined;
  if (kind === "identity") {
    if (known && inputCount !== outputCount) {
      yield [
        "NGFF-CT-015",
        `${where}: an identity maps ${inputCount} axes to ${outputCount}`,
      ];
    }
  } else if (kind === "scale" || kind === "translation") {
    const values = transform[kind];
    if (Array.isArray(values)) {
      for (const count of counted(inputCount, outputCount)) {
        if (values.length !== count) {
          yield [
            "NGFF-CT-015",
            `${where}: ${kind} gives ${values.length} values for ${count} axes`,
          ];
        }
      }
    }
  } else if (kind === "rotation") {
    if (known && inputCount !== outputCount) {
      yield [
        "NGFF-CT-026",
        `${where}: a rotation maps ${inputCount} axes to ${outputCount}`,
      ];
    }
    const matrix = inlineMatrix(transform);
    if (matrix !== undefined) {
      const count = inputCount ?? outputCount ?? matrix.length;
      if (
        matrix.length !== count ||
        matrix.some((row) => !Array.isArray(row) || row.length !== count)
      ) {
        yield [
          "NGFF-CT-030",
          `${where}: a rotation of ${count} axes needs a ${count} x ${count} matrix`,
        ];
      } else if (!orthonormal(matrix as number[][])) {
        yield [
          "NGFF-CT-027",
          `${where}: the rotation matrix is not orthonormal with determinant one`,
        ];
      }
    }
  } else if (kind === "affine") {
    const matrix = inlineMatrix(transform);
    if (matrix !== undefined) {
      const needs: string[] = [];
      if (outputCount !== undefined && matrix.length !== outputCount) {
        needs.push(`${outputCount} rows for ${outputCount} output axes`);
      }
      if (
        inputCount !== undefined &&
        matrix.some(
          (row) => !Array.isArray(row) || row.length !== inputCount + 1,
        )
      ) {
        needs.push(
          `rows of ${inputCount + 1} values for ${inputCount} input axes`,
        );
      } else if (
        inputCount === undefined &&
        new Set(matrix.map(length)).size > 1
      ) {
        // Every row holds one value per input axis and the offset.
        needs.push("rows of one length");
      }
      if (needs.length > 0) {
        yield [
          "NGFF-CT-025",
          `${where}: the affine matrix needs ${needs.join(" and ")}`,
        ];
      }
    }
  } else if (kind === "sequence") {
    const steps = records(transform.transformations);
    let count = inputCount;
    if (count === undefined && steps.every(keepsCount)) {
      // Steps that keep their axis count give the input the output's.
      count = outputCount;
    }
    for (const [index, step] of steps.entries()) {
      // The last step ends where the sequence does.
      const after =
        axesAfter(step, count) ??
        (index === steps.length - 1 ? outputCount : undefined);
      yield* dimensionFindings(
        `${where}.transformations[${index}]`,
        step,
        count,
        after,
        fields,
        systems,
      );
      count = after;
    }
    if (
      count !== undefined &&
      outputCount !== undefined &&
      count !== outputCount
    ) {
      yield [
        "NGFF-CT-015",
        `${where}: the sequence ends with ${count} axes, its output has ${outputCount}`,
      ];
    }
  } else if (kind === "mapAxis" && Array.isArray(transform.mapAxis)) {
    const values = transform.mapAxis as number[];
    for (const count of counted(inputCount, outputCount)) {
      if (values.length !== count) {
        yield [
          "NGFF-CT-017",
          `${where}: mapAxis gives ${values.length} indices for ${count} axes`,
        ];
      }
    }
    const count = inputCount ?? values.length;
    if (values.some((value) => value >= count)) {
      yield [
        "NGFF-CT-018",
        `${where}: mapAxis [${values.join(", ")}] indexes beyond the ${count} input axes`,
      ];
    }
  } else if (kind === "projectAxis") {
    const fields: [string, number | undefined][] = [
      ["droppedInputs", inputCount],
      ["createdOutputs", outputCount],
    ];
    for (const [field, count] of fields) {
      const indices = transform[field];
      if (
        count !== undefined &&
        Array.isArray(indices) &&
        indices.some((index) => index >= count)
      ) {
        yield [
          "NGFF-CT-015",
          `${where}: ${field} [${indices.join(", ")}] indexes beyond the ${count} axes`,
        ];
      }
    }
    const after = axesAfter(transform, inputCount);
    if (
      after !== undefined &&
      outputCount !== undefined &&
      after !== outputCount
    ) {
      yield [
        "NGFF-CT-015",
        `${where}: projectAxis maps ${inputCount} axes to ${after}, its output has ${outputCount}`,
      ];
    }
  } else if (kind === "byDimension") {
    const items = records(transform.transformations);
    // An index that is not a number is reported as NZ-CT-001 below.
    const outputs = items.flatMap((item) =>
      Array.isArray(item.outputAxes)
        ? (item.outputAxes as unknown[]).filter(isNumber)
        : [],
    );
    const sorted = [...outputs].sort((a, b) => a - b);
    if (
      new Set(outputs).size < outputs.length ||
      (outputCount !== undefined &&
        (sorted.length !== outputCount ||
          sorted.some((axis, position) => axis !== position)))
    ) {
      yield [
        "NGFF-CT-037",
        `${where}: the items produce the output axes [${sorted.join(", ")}], not each output axis once`,
      ];
    }
    if (
      inputCount !== undefined &&
      items.some(
        (item) =>
          Array.isArray(item.inputAxes) &&
          (item.inputAxes as unknown[])
            .filter(isNumber)
            .some((axis) => !(axis >= 0 && axis < inputCount)),
      )
    ) {
      yield [
        "NGFF-CT-015",
        `${where}: an item's inputAxes index beyond the ${inputCount} input axes`,
      ];
    }
    for (const [index, item] of items.entries()) {
      for (const field of ["inputAxes", "outputAxes"]) {
        const values = item[field];
        if (
          Array.isArray(values) &&
          !values.every((value) => Number.isInteger(value) && value >= 0)
        ) {
          yield [
            "NZ-CT-001",
            `${where}.transformations[${index}]: ${field} ${quote(values)} holds an index that is not a zero-based integer`,
          ];
        }
      }
    }
    // Each item's transformation maps as many axes as the item lists.
    for (const [index, item] of items.entries()) {
      if (isRecord(item.transformation)) {
        yield* dimensionFindings(
          `${where}.transformations[${index}].transformation`,
          item.transformation,
          length(item.inputAxes),
          length(item.outputAxes),
          fields,
          systems,
        );
      }
    }
  } else if (typeof kind === "string" && Object.hasOwn(FIELD_AXIS, kind)) {
    const path = transform.path;
    if (
      isRecord(fields) &&
      typeof path === "string" &&
      Object.hasOwn(fields, path)
    ) {
      yield* fieldFindings(
        where,
        transform,
        fields[path],
        inputCount,
        outputCount,
      );
    }
  } else if (kind === "bijection") {
    if (known && inputCount !== outputCount) {
      yield [
        "NGFF-CT-040",
        `${where}: a bijection maps ${inputCount} axes to ${outputCount}`,
      ];
    }
    const directions: [string, number | undefined, number | undefined][] = [
      ["forward", inputCount, outputCount],
      ["inverse", outputCount, inputCount],
    ];
    for (const [direction, from, to] of directions) {
      const inner = transform[direction];
      if (typeof inner === "object" && inner !== null) {
        yield* dimensionFindings(
          `${where}.${direction}`,
          inner as Json,
          from,
          to,
          fields,
          systems,
        );
      }
    }
  }
}

/** The axis type that holds the vector components of each field transformation. */
const FIELD_AXIS: Record<string, string> = {
  coordinates: "coordinate",
  displacements: "displacement",
};

/**
 * Check a coordinate or displacement field against the image its path names:
 * `field` holds the axes of that image's intrinsic coordinate system and the
 * shape of its first array, or is null where the path names no multiscale
 * image.
 */
function* fieldFindings(
  where: string,
  transform: Json,
  field: unknown,
  inputCount: number | undefined,
  outputCount: number | undefined,
): Generator<Finding> {
  const kind = String(transform.type);
  const path = quote(transform.path);
  if (!isRecord(field)) {
    yield [
      "NGFF-CT-031",
      `${where}: the path ${path} names no multiscale image`,
    ];
    return;
  }
  const axes = records(field.axes);
  const component = axes.flatMap((axis, i) =>
    axis.type === FIELD_AXIS[kind] ? [i] : [],
  );
  if (component.length !== 1 || axes[component[0]].discrete !== true) {
    yield [
      "NGFF-CT-032",
      `${where}: the field at ${path} has no single axis of type ${quote(FIELD_AXIS[kind])} with discrete true`,
    ];
    return;
  }
  // The vector axis sits after a time axis and before the space axes.
  const types = axes.map((axis) => axis.type);
  if (
    types.slice(0, component[0]).includes("space") ||
    types.slice(component[0] + 1).includes("time")
  ) {
    yield [
      "NZ-CT-002",
      `${where}: the ${FIELD_AXIS[kind]} axis of the field at ${path} is not after the time axis and before the space axes`,
    ];
  }
  const shape = field.shape;
  if (!Array.isArray(shape)) return;
  if (inputCount !== undefined && shape.length !== inputCount + 1) {
    yield [
      "NGFF-CT-033",
      `${where}: the field at ${path} has ${shape.length} dimensions for ${inputCount} input axes`,
    ];
  }
  const size = shape[component[0]];
  const length = plain(size);
  if (
    kind === "coordinates" &&
    outputCount !== undefined &&
    size !== outputCount
  ) {
    yield [
      "NGFF-CT-034",
      `${where}: the field at ${path} holds ${length} coordinates for ${outputCount} output axes`,
    ];
  }
  if (kind === "displacements") {
    // With N + 1 dimensions and N displacements, the field alone tells N.
    const known = counted(inputCount, outputCount);
    for (const count of known.length > 0 ? known : [shape.length - 1]) {
      if (size !== count) {
        yield [
          "NGFF-CT-035",
          `${where}: the field at ${path} holds ${length} displacements for ${count} axes`,
        ];
      }
    }
  }
}
