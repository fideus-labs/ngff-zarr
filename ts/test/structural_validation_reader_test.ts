// SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC
// SPDX-License-Identifier: MIT
/**
 * Reader-integration tests for strict structural validation on the image read
 * path (`fromOmeZarr({ validate: true })` in `../src/io/from_ngff_zarr.ts`),
 * exercising the wiring added this phase rather than the rule functions in
 * isolation:
 *
 * - a valid in-memory v0.4 `(y, x)` two-level image passes both the schema and
 *   structural layers under `{ validate: true }`;
 * - an image whose `scale` vector length disagrees with the axis count -- a v0.4
 *   MUST the JSON Schema cannot express -- is rejected under `{ validate: true }`
 *   but reads silently under the default `{ validate: false }`.
 *
 * `fromOmeZarr` wraps any read failure in a generic `Error` whose message it
 * preserves, so the structural {@link ValidationError} surfaces here as an
 * `Error` carrying the `Spec rule [<rule>] violated: ...` text rather than as a
 * `ValidationError` instance (the rule's type/`location` surface is covered by
 * the direct unit tests in `structural_validation_test.ts`). This suite mirrors
 * `py/test/test_structural_validation_reader.py`.
 */

import { test } from "vite-plus/test";
import {
  assertEquals,
  assertExists,
  assertInstanceOf,
  assertRejects,
  assertStringIncludes,
} from "./_assert.ts";
import * as zarr from "zarrita";
import { fromOmeZarr, type MemoryStore } from "../src/io/from_ngff_zarr.ts";
import { ValidationError } from "../src/utils/validate.ts";
import { fromZarrAttrsV04 } from "../src/utils/from_zarr_attrs.ts";

/**
 * Build an in-memory v0.4 store from the given multiscales metadata, creating a
 * small 2D zarr array for each declared dataset path so the reader can open
 * every level.
 */
async function createImageStore(
  multiscalesMetadata: Record<string, unknown>,
): Promise<MemoryStore> {
  const store: MemoryStore = new Map();
  const root = zarr.root(store);
  await zarr.create(root, {
    attributes: { multiscales: [multiscalesMetadata] },
  });
  const datasets = multiscalesMetadata.datasets as Array<{ path: string }>;
  for (const dataset of datasets) {
    await zarr.create(root.resolve(dataset.path), {
      shape: [16, 16],
      dtype: "uint8",
      chunkShape: [16, 16],
      fillValue: 0,
    });
  }
  return store;
}

/**
 * A valid v0.4 `(y, x)` two-level multiscales: finest level first, each level's
 * `scale` length matching the two axes. Passes every structural rule.
 */
function buildValidImageMetadata(): Record<string, unknown> {
  return {
    version: "0.4",
    name: "image",
    axes: [
      { name: "y", type: "space", unit: "micrometer" },
      { name: "x", type: "space", unit: "micrometer" },
    ],
    datasets: [
      {
        path: "0",
        coordinateTransformations: [{ type: "scale", scale: [1.0, 1.0] }],
      },
      {
        path: "1",
        coordinateTransformations: [{ type: "scale", scale: [2.0, 2.0] }],
      },
    ],
  };
}

/**
 * Build an in-memory v0.5 store: the multiscales metadata wrapped under the
 * `ome` namespace (with `version` hoisted to `ome.version`), and a small Zarr
 * v3 array for each declared dataset path.
 */
async function createImageStoreV05(
  multiscalesMetadata: Record<string, unknown>,
): Promise<MemoryStore> {
  const store: MemoryStore = new Map();
  const root = zarr.root(store);
  await zarr.create(root, {
    attributes: {
      ome: { version: "0.5", multiscales: [multiscalesMetadata] },
    },
  });
  const datasets = multiscalesMetadata.datasets as Array<{ path: string }>;
  for (const dataset of datasets) {
    await zarr.create(root.resolve(dataset.path), {
      shape: [16, 16],
      dtype: "uint8",
      chunkShape: [16, 16],
      fillValue: 0,
      dimensionNames: ["y", "x"],
    });
  }
  return store;
}

/**
 * A valid v0.5 `(y, x)` two-level multiscale entry: the v0.4 baseline with the
 * per-entry `version` dropped (it lives on `ome.version` at v0.5).
 */
function buildValidImageMetadataV05(): Record<string, unknown> {
  const metadata = buildValidImageMetadata();
  delete metadata.version;
  return metadata;
}

test("fromOmeZarr - valid v0.5 image passes strict validation", async () => {
  // A clean v0.5 store passes strict validation: the reader hoists
  // `ome.version` so the structural pass sees v0.5, and the new namespacing
  // rules accept it (no leaked group-level key, no contradictory zarr_format).
  const store = await createImageStoreV05(buildValidImageMetadataV05());
  const multiscales = await fromOmeZarr(store, { validate: true });
  assertExists(multiscales);
});

test("fromOmeZarr - valid v0.4 image passes strict validation", async () => {
  const store = await createImageStore(buildValidImageMetadata());
  const multiscales = await fromOmeZarr(store, { validate: true });
  assertExists(multiscales);
});

test("fromOmeZarr - scale-length violation throws only when validating", async () => {
  // Corrupt the first level's scale to length 3 against the 2-axis (y, x)
  // image. This stays schema-valid (the scale still has >= 2 entries) but
  // breaks NGFF-CT-004.
  const metadata = buildValidImageMetadata();
  (
    metadata.datasets as Array<Record<string, unknown>>
  )[0].coordinateTransformations = [{ type: "scale", scale: [1.0, 1.0, 1.0] }];
  const store = await createImageStore(metadata);

  await assertRejects(
    () => fromOmeZarr(store, { validate: true }),
    ValidationError,
    "NGFF-CT-004",
  );

  // The same corrupted store reads cleanly when validation is disabled.
  const multiscales = await fromOmeZarr(store, { validate: false });
  assertExists(multiscales);
});

/** The root document of an in-memory store, to edit and store again. */
function rootDocument(store: MemoryStore): Record<string, unknown> {
  return JSON.parse(new TextDecoder().decode(store.get("/zarr.json")!));
}

function setRootDocument(
  store: MemoryStore,
  document: Record<string, unknown>,
): void {
  store.set("/zarr.json", new TextEncoder().encode(JSON.stringify(document)));
}

test("fromOmeZarr - a v0.5 store without a version is a validation error", async () => {
  // From 0.5 `ome.version` MUST be present. Mirrors the Python
  // `test_v05_store_without_a_version_is_refused`.
  const store = await createImageStoreV05(buildValidImageMetadataV05());
  const document = rootDocument(store);
  delete (
    (document.attributes as Record<string, unknown>).ome as Record<
      string,
      unknown
    >
  ).version;
  setRootDocument(store, document);

  const error = await assertRejects(
    () => fromOmeZarr(store, { validate: true }),
    Error,
    "NGFF-GN-001",
  );
  assertInstanceOf(error, ValidationError);
  // Without validation the store reads as 0.5, as in the Python port.
  assertEquals((await fromOmeZarr(store)).images.length, 2);
});

test("fromOmeZarr - a label name that leaves its group is not followed", async () => {
  // The store resolver decodes percent-encoded dot segments, so the raw name
  // is not where it reads. Mirrors the Python
  // `test_a_label_name_that_leaves_its_group_is_not_followed`.
  const store = await createImageStoreV05(buildValidImageMetadataV05());
  const root = zarr.root(store);
  const labels = ["%2e%2e/%2e%2e/private", ".%2e/.%2e/private", "..%2fprivate"];
  await zarr.create(root.resolve("labels"), {
    attributes: { ome: { version: "0.5", labels } },
  });
  await zarr.create(root.resolve("private"), {
    attributes: { ome: { version: "0.5", multiscales: 42 } },
  });

  // The broken `private` group is never read: each name only breaks
  // NGFF-LB-002, the labels group lists no label image at it.
  const error = await assertRejects(
    () => fromOmeZarr(store, { validate: true }),
    ValidationError,
  );
  assertEquals(
    error.problems.map((problem) => problem.code),
    ["NGFF-LB-002", "NGFF-LB-002", "NGFF-LB-002"],
  );
});

test("fromZarrAttrsV04 - serializer-written @type is not routed to extra", async () => {
  // `Metadata.extra` captures only leaked / mis-namespaced keys. The Python
  // writer stamps a JSON-LD `@type` ("ngff:Image") onto every entry, so it is
  // a recognized entry field, not a leak, and must not appear in `extra`.
  const metadata = buildValidImageMetadata();
  metadata["@type"] = "ngff:Image";
  const store = await createImageStore(metadata);

  const result = await fromZarrAttrsV04(
    { multiscales: [metadata] },
    store,
    true,
  );
  assertEquals(result.metadata.extra, {});
});

// --- The declared version drives the axis rules on the read path ---

/**
 * Build an in-memory store whose group attributes are the given `ome` block,
 * with one zarr array per declared dataset path.
 *
 * This is the v0.6 / 0.9.dev1 layout: the multiscales sit under `ome`, and the
 * axes under a coordinate system rather than a flat `axes` list.
 */
async function createOmeNamespacedStore(
  ome: Record<string, unknown>,
  shape: number[],
): Promise<MemoryStore> {
  const store: MemoryStore = new Map();
  const root = zarr.root(store);
  await zarr.create(root, { attributes: { ome } });
  const entry = (ome.multiscales as Array<Record<string, unknown>>)[0];
  for (const dataset of entry.datasets as Array<{ path: string }>) {
    await zarr.create(root.resolve(dataset.path), {
      shape,
      dtype: "uint8",
      chunkShape: shape,
      fillValue: 0,
    });
  }
  return store;
}

/** A single-level `ome` block over `axes`, tagged with the given version. */
function omeBlock(
  version: string,
  axes: Array<Record<string, unknown>>,
): Record<string, unknown> {
  const rank = axes.length;
  return {
    version,
    multiscales: [
      {
        name: "image",
        coordinateSystems: [{ name: "intrinsic", axes }],
        datasets: [
          {
            path: "0",
            coordinateTransformations: [
              {
                input: { path: "0" },
                output: { name: "intrinsic" },
                name: "scale0_to_intrinsic",
                type: "sequence",
                transformations: [
                  { type: "scale", scale: Array(rank).fill(1.0) },
                  { type: "translation", translation: Array(rank).fill(0.0) },
                ],
              },
            ],
          },
        ],
      },
    ],
  };
}

const SIX_SPACE_AXES = ["a", "b", "c", "d", "e", "f"].map((name) => ({
  name,
  type: "space",
}));

test("reader - a 0.9.dev1 store with six axes passes strict validation", async () => {
  // The axis rules are inert at 0.9.dev1, so this store is legal. Reading it
  // under `validate: true` only works if the declared version reaches
  // validateStructural: without it every store is held to the v0.4 caps, and
  // a document this port's own writer emits is refused on the way back in.
  const store = await createOmeNamespacedStore(
    omeBlock("0.9.dev1", SIX_SPACE_AXES),
    [2, 2, 2, 2, 2, 2],
  );

  const result = await fromOmeZarr(store, { validate: true });
  assertEquals(result.images[0].dims, ["a", "b", "c", "d", "e", "f"]);
});

test("reader - the same six-axis store tagged 0.6 is refused", async () => {
  // The negative control for the test above: the version is what relaxes the
  // rules, not the read path going soft on every store.
  const store = await createOmeNamespacedStore(
    omeBlock("0.6.dev4", SIX_SPACE_AXES),
    [2, 2, 2, 2, 2, 2],
  );

  // The 0.6 axes schema allows at most five axes.
  const error = await assertRejects(
    () => fromOmeZarr(store, { validate: true }),
    Error,
  );
  assertStringIncludes(error.message, "Array has too many items (6 > 5)");
});

test("reader - a v0.6 array coordinate system needs no space axis", async () => {
  // The v0.6 axes schema is a `oneOf`: 2 or 3 `space` axes, *or* two or more
  // `array` axes. The reader must not hold the second arm to the space-axis
  // floor, or a store this port's own writer accepts at 0.6 cannot be read.
  const store = await createOmeNamespacedStore(
    omeBlock("0.6.dev4", [
      { name: "i", type: "array" },
      { name: "j", type: "array" },
    ]),
    [4, 4],
  );

  const result = await fromOmeZarr(store, { validate: true });
  assertEquals(result.images[0].dims, ["i", "j"]);
});

test("reader - a channel without a color is refused when validating", async () => {
  // The 0.6 image schema does not require `color`; the spec text does.
  const ome = omeBlock("0.6", [
    { name: "y", type: "space" },
    { name: "x", type: "space" },
  ]);
  ome.omero = { channels: [{ window: { min: 0, max: 1, start: 0, end: 1 } }] };
  const store = await createOmeNamespacedStore(ome, [4, 4]);

  await assertRejects(
    () => fromOmeZarr(store, { validate: true }),
    ValidationError,
    "NGFF-OM-003",
  );
});

// --- The declared version drives the RFC 4 orientation checks on read ---

/** `(t, y, x)` axes with an orientation on the non-spatial time axis. */
const NON_SPACE_ORIENTED_AXES: Array<Record<string, unknown>> = [
  {
    name: "t",
    type: "time",
    orientation: { type: "anatomical", value: "inferior-to-superior" },
  },
  { name: "y", type: "space" },
  { name: "x", type: "space" },
];

test("reader - a 0.6 store with orientation on a non-space axis reads under validate", async () => {
  // RFC 4 orientation is normative from OME-Zarr 0.9.dev1 only; at 0.6 a
  // declared orientation is read back but not validated.
  const store = await createOmeNamespacedStore(
    omeBlock("0.6.dev4", NON_SPACE_ORIENTED_AXES),
    [2, 2, 2],
  );

  const result = await fromOmeZarr(store, { validate: true });
  assertEquals(result.images[0].dims, ["t", "y", "x"]);
});

test("reader - at 0.9.dev1 an orientation and its inverse are refused", async () => {
  // The negative control: at 0.9.dev1 the orientation rules are normative. An
  // orientation on a time axis is allowed; a value and its inverse in one
  // coordinate system are not (NZ-AX-001).
  const accepted = await createOmeNamespacedStore(
    omeBlock("0.9.dev1", NON_SPACE_ORIENTED_AXES),
    [2, 2, 2],
  );
  await fromOmeZarr(accepted, { validate: true });

  const axes = [
    {
      name: "y",
      type: "space",
      orientation: { type: "anatomical", value: "anterior-to-posterior" },
    },
    {
      name: "x",
      type: "space",
      orientation: { type: "anatomical", value: "posterior-to-anterior" },
    },
  ];
  const refused = await createOmeNamespacedStore(
    omeBlock("0.9.dev1", axes),
    [2, 2],
  );
  await assertRejects(
    () => fromOmeZarr(refused, { validate: true }),
    ValidationError,
    "NZ-AX-001",
  );
});

test("fromZarrAttrsV04 - an out-of-vocabulary orientation reads under validate", async () => {
  // The v0.4 reader hook takes the same gate: an orientation value outside
  // the RFC 4 vocabulary reads cleanly at 0.4.
  const metadata = buildValidImageMetadata();
  (metadata.axes as Array<Record<string, unknown>>)[0].orientation = {
    type: "anatomical",
    value: "up-to-down",
  };
  const store = await createImageStore(metadata);

  const result = await fromZarrAttrsV04(
    { multiscales: [metadata] },
    store,
    true,
  );
  assertExists(result.metadata);
});

test("a validated read checks the array headers", async () => {
  // The rules read the shape of each dataset's array: one with an extra
  // dimension, and a path that names no array.
  const metadata = buildValidImageMetadataV05();
  const store: MemoryStore = new Map();
  const root = zarr.root(store);
  await zarr.create(root, {
    attributes: { ome: { version: "0.5", multiscales: [metadata] } },
  });
  await zarr.create(root.resolve("0"), {
    shape: [16, 16],
    dtype: "uint8",
    chunkShape: [16, 16],
    fillValue: 0,
  });
  await zarr.create(root.resolve("1"), {
    shape: [8, 8, 1],
    dtype: "uint8",
    chunkShape: [8, 8, 1],
    fillValue: 0,
  });
  await assertRejects(
    () => fromOmeZarr(store, { validate: true }),
    ValidationError,
    "NGFF-DS-005",
  );

  (metadata.datasets as Array<{ path: string }>)[1].path = "missing";
  await zarr.create(root, {
    attributes: { ome: { version: "0.5", multiscales: [metadata] } },
  });
  await assertRejects(
    () => fromOmeZarr(store, { validate: true }),
    ValidationError,
    "NGFF-DS-004",
  );
});

test("a validated 0.5 read checks the dimension names of each array", async () => {
  // From 0.5 each array names its dimensions after the axes.
  const metadata = buildValidImageMetadataV05();
  const cases: [string[] | undefined, string][] = [
    [undefined, "NGFF-AX-007"],
    [["x", "y"], "NGFF-AX-008"],
  ];
  for (const [dimensionNames, code] of cases) {
    const store: MemoryStore = new Map();
    const root = zarr.root(store);
    await zarr.create(root, {
      attributes: { ome: { version: "0.5", multiscales: [metadata] } },
    });
    for (const dataset of metadata.datasets as Array<{ path: string }>) {
      await zarr.create(root.resolve(dataset.path), {
        shape: [16, 16],
        dtype: "uint8",
        chunkShape: [16, 16],
        fillValue: 0,
        ...(dimensionNames === undefined ? {} : { dimensionNames }),
      });
    }
    await assertRejects(
      () => fromOmeZarr(store, { validate: true }),
      ValidationError,
      code,
    );
  }
});

test("a validated read checks the label images listed", async () => {
  // A label image the labels group lists is there, with as many datasets as
  // the image.
  const store = await createImageStoreV05(buildValidImageMetadataV05());
  const root = zarr.root(store);
  await zarr.create(root.resolve("labels"), {
    attributes: { ome: { version: "0.5", labels: ["cells"] } },
  });
  await assertRejects(
    () => fromOmeZarr(store, { validate: true }),
    ValidationError,
    "NGFF-LB-002",
  );

  const label = buildValidImageMetadataV05();
  (label.datasets as unknown[]).splice(1);
  await zarr.create(root.resolve("labels/cells"), {
    attributes: { ome: { version: "0.5", multiscales: [label] } },
  });
  await zarr.create(root.resolve("labels/cells/0"), {
    shape: [16, 16],
    dtype: "uint8",
    chunkShape: [16, 16],
    fillValue: 0,
  });
  await assertRejects(
    () => fromOmeZarr(store, { validate: true }),
    ValidationError,
    "NGFF-IL-002",
  );
});

/** Write a label image with the image's two datasets at `labels/<name>`. */
async function addLabel(store: MemoryStore, name: string): Promise<void> {
  const root = zarr.root(store);
  await zarr.create(root.resolve("labels"), {
    attributes: { ome: { version: "0.5", labels: [name] } },
  });
  await zarr.create(root.resolve(`labels/${name}`), {
    attributes: {
      ome: {
        version: "0.5",
        multiscales: [buildValidImageMetadataV05()],
        "image-label": {},
      },
    },
  });
  for (const path of ["0", "1"]) {
    await zarr.create(root.resolve(`labels/${name}/${path}`), {
      shape: [16, 16],
      dtype: "uint8",
      chunkShape: [16, 16],
      fillValue: 0,
      dimensionNames: ["y", "x"],
    });
  }
}

test("an intermediate label group with metadata is refused", async () => {
  const store = await createImageStoreV05(buildValidImageMetadataV05());
  const organs = zarr.root(store).resolve("labels/organs");
  await zarr.create(organs);
  await addLabel(store, "organs/liver");
  assertExists(await fromOmeZarr(store, { validate: true }));

  await zarr.create(organs, { attributes: { ome: { version: "0.5" } } });
  await assertRejects(
    () => fromOmeZarr(store, { validate: true }),
    ValidationError,
    "NZ-LB-001",
  );
});

test("a reference to a system the label does not declare is refused", async () => {
  const intrinsic = [
    { name: "y", type: "space" },
    { name: "x", type: "space" },
  ];
  const entry = (output: string) => ({
    coordinateSystems: [{ name: "intrinsic", axes: intrinsic }],
    datasets: [
      {
        path: "0",
        coordinateTransformations: [
          {
            type: "scale",
            scale: [1, 1],
            input: { path: "0" },
            output: { name: "intrinsic" },
          },
        ],
      },
    ],
    coordinateTransformations: [
      {
        type: "identity",
        input: { name: "intrinsic" },
        output: { name: output, path: "labels/cells" },
      },
    ],
  });
  const store: MemoryStore = new Map();
  const root = zarr.root(store);
  const write = async (output: string) => {
    await zarr.create(root, {
      attributes: { ome: { version: "0.6", multiscales: [entry(output)] } },
    });
  };
  await write("intrinsic");
  await zarr.create(root.resolve("labels"), {
    attributes: { ome: { version: "0.6", labels: ["cells"] } },
  });
  const label = { ...entry("intrinsic") } as Record<string, unknown>;
  delete label.coordinateTransformations;
  await zarr.create(root.resolve("labels/cells"), {
    attributes: {
      ome: { version: "0.6", multiscales: [label], "image-label": {} },
    },
  });
  for (const path of ["0", "labels/cells/0"]) {
    await zarr.create(root.resolve(path), {
      shape: [16, 16],
      dtype: "uint8",
      chunkShape: [16, 16],
      fillValue: 0,
      dimensionNames: ["y", "x"],
    });
  }
  assertExists(await fromOmeZarr(store, { validate: true }));

  await write("elsewhere");
  await assertRejects(
    () => fromOmeZarr(store, { validate: true }),
    ValidationError,
    "NGFF-CT-013",
  );
});

test("a labels group whose ome is not an object is refused", async () => {
  const store = await createImageStoreV05(buildValidImageMetadataV05());
  await zarr.create(zarr.root(store).resolve("labels"), {
    attributes: { ome: [] },
  });
  await assertRejects(
    () => fromOmeZarr(store, { validate: true }),
    ValidationError,
    "'ome' is not a JSON object",
  );
});

test("a nested label naming the image by another path is counted", async () => {
  // labels/organs/liver reaches the image with three steps up.
  const store = await createImageStoreV05(buildValidImageMetadataV05());
  await zarr.create(zarr.root(store).resolve("labels/organs"));
  await addLabel(store, "organs/liver");
  const label = buildValidImageMetadataV05();
  (label.datasets as unknown[]).splice(1);
  await zarr.create(zarr.root(store).resolve("labels/organs/liver"), {
    attributes: {
      ome: {
        version: "0.5",
        multiscales: [label],
        "image-label": { source: { image: "../../../" } },
      },
    },
  });
  await assertRejects(
    () => fromOmeZarr(store, { validate: true }),
    ValidationError,
    "NGFF-IL-002",
  );
});

/** A 0.6 store of one 16 x 16 dataset whose entry `edit` changes. */
async function createImageStoreV06(
  edit: (entry: Record<string, unknown>) => void,
): Promise<MemoryStore> {
  const axes = [
    { name: "y", type: "space" },
    { name: "x", type: "space" },
  ];
  const entry: Record<string, unknown> = {
    coordinateSystems: [{ name: "intrinsic", axes }],
    datasets: [
      {
        path: "0",
        coordinateTransformations: [
          {
            type: "scale",
            scale: [1, 1],
            input: { path: "0" },
            output: { name: "intrinsic" },
          },
        ],
      },
    ],
  };
  edit(entry);
  const store: MemoryStore = new Map();
  const root = zarr.root(store);
  await zarr.create(root, {
    attributes: { ome: { version: "0.6", multiscales: [entry] } },
  });
  await zarr.create(root.resolve("0"), {
    shape: [16, 16],
    dtype: "uint8",
    chunkShape: [16, 16],
    fillValue: 0,
    dimensionNames: ["y", "x"],
  });
  return store;
}

test("a missing matrix array is a coded problem", async () => {
  const store = await createImageStoreV06((entry) => {
    const systems = entry.coordinateSystems as Record<string, unknown>[];
    systems.push({ name: "turned", axes: systems[0].axes });
    entry.coordinateTransformations = [
      {
        type: "rotation",
        path: "coordinateTransformations/missing",
        input: { name: "intrinsic" },
        output: { name: "turned" },
      },
    ];
  });
  await assertRejects(
    () => fromOmeZarr(store, { validate: true }),
    ValidationError,
    "NGFF-CT-028",
  );
});

test("the intrinsic system is the one the datasets map to", async () => {
  const store = await createImageStoreV06((entry) => {
    const systems = entry.coordinateSystems as Record<string, unknown>[];
    systems.unshift({
      name: "moving",
      axes: [
        { name: "a", type: "space" },
        { name: "b", type: "space" },
      ],
    });
  });
  const read = await fromOmeZarr(store);
  assertEquals(read.metadata.coordinateSystems?.[0].name, "intrinsic");
  assertEquals(read.images[0].dims, ["y", "x"]);
});
