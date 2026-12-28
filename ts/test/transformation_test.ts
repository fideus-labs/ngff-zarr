// SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC
// SPDX-License-Identifier: MIT
/**
 * A transformation on its own, read and written with `kind: "transformation"`.
 * Mirrors `py/test/test_transformation.py`.
 */
import { test } from "vite-plus/test";
import {
  makeTempDir,
  readFile,
  readTextFile,
  remove,
  stat,
  writeTextFile,
} from "./_fs.ts";
import { assertEquals, assertInstanceOf, assertRejects } from "./_assert.ts";
import * as zarr from "zarrita";
import { FileSystemStore, ZipFileStore } from "@zarrita/storage";
import {
  type Affine,
  type Displacements,
  fromOmeZarr,
  NgffMultiscales,
  readOzxVersion,
  storeToZip,
  toMultiscales,
  toNgffImage,
  toOmeZarr,
  toOmeZarrOzxData,
  type TransformSequence,
} from "../src/mod.ts";
import type { MemoryStore } from "../src/io/from_ngff_zarr.ts";
import { fromOmeZarr as fromOmeZarrBrowser } from "../src/io/from_ngff_zarr-browser.ts";
import type { CoordinateSystem, Rotation } from "../src/types/zarr_metadata.ts";
import { writeMatrixArrays } from "../src/utils/matrix_transform_arrays.ts";
import { serializeV06Transform } from "../src/utils/v06_metadata.ts";
import { ValidationError } from "../src/utils/validate.ts";
import {
  storeToZip as storeToZipBrowser,
  toOmeZarr as toOmeZarrBrowser,
  toOmeZarrOzx as toOmeZarrOzxBrowser,
} from "../src/io/to_ngff_zarr-browser.ts";

function space(name: string): { name: string; type: string } {
  return { name, type: "space" };
}

function affine(): Affine {
  return {
    type: "affine",
    affine: [
      [1, 2, 3],
      [4, 5, 6],
    ],
    input: { name: "ji" },
    output: { name: "yx" },
    name: "ji to yx",
  };
}

/**
 * Where `affine()` stores its matrix: an array below the store, as an
 * image's is; the name is not a Zarr node name, so the type names the array.
 */
const MATRIX_PATH = "coordinateTransformations/affine";

/** `affine()` as it reads back, its matrix loaded from the array it names. */
function stored(): Affine {
  return { ...affine(), path: MATRIX_PATH };
}

async function rootOme(store: string): Promise<Record<string, unknown>> {
  const document = JSON.parse(await readTextFile(`${store}/zarr.json`));
  return (document.attributes as Record<string, unknown>).ome as Record<
    string,
    unknown
  >;
}

async function withTempDir(
  body: (dir: string) => Promise<void>,
): Promise<void> {
  const dir = await makeTempDir();
  try {
    await body(dir);
  } finally {
    await remove(dir, { recursive: true });
  }
}

test("transformation round trip", async () => {
  await withTempDir(async (dir) => {
    const store = `${dir}/affine.ome.zarr`;
    await toOmeZarr(store, affine());
    const document = JSON.parse(await readTextFile(`${store}/zarr.json`));
    const ome = document.attributes.ome;
    assertEquals(ome.version, "0.6");
    assertEquals(ome.coordinateTransformations, [
      {
        type: "affine",
        name: "ji to yx",
        input: { name: "ji" },
        output: { name: "yx" },
        path: MATRIX_PATH,
      },
    ]);
    assertEquals(MATRIX_PATH in document.consolidated_metadata.metadata, true);
    assertEquals(
      await fromOmeZarr(store, { kind: "transformation" }),
      stored(),
    );
    // A rewrite of what was read keeps the matrix at the path it was read
    // from, over the array the store already names.
    await toOmeZarr(store, stored(), { overwrite: false });
    assertEquals(
      await fromOmeZarr(store, { kind: "transformation" }),
      stored(),
    );

    const memory: MemoryStore = new Map();
    await toOmeZarr(memory, affine());
    assertEquals(
      await fromOmeZarr(memory, { kind: "transformation" }),
      stored(),
    );
  });
});

test("a transformation keeps its coordinate systems", async () => {
  const micrometers = (name: string): CoordinateSystem => ({
    name,
    axes: (["y", "x"] as const).map((axis) => ({
      name: axis,
      type: "space",
      unit: "micrometer",
    })),
  });
  const coordinateSystems = [micrometers("ji"), micrometers("yx")];
  await withTempDir(async (dir) => {
    const store = `${dir}/affine.ome.zarr`;
    await toOmeZarr(store, { ...affine(), coordinateSystems });
    assertEquals((await rootOme(store)).coordinateSystems, coordinateSystems);

    const read = await fromOmeZarr(store, {
      kind: "transformation",
      validate: true,
    });
    assertEquals(read, { ...stored(), coordinateSystems });
    const copy = `${dir}/copy.ome.zarr`;
    await toOmeZarr(copy, read);
    assertEquals(await rootOme(copy), await rootOme(store));

    // The systems belong to the document, not to the transformation.
    assertEquals("coordinateSystems" in serializeV06Transform(read), false);
    await assertRejects(
      () =>
        toOmeZarr(copy, {
          ...read,
          coordinateSystems: [micrometers("ji"), micrometers("ji")],
        }),
      ValidationError,
      "is repeated",
    );
  });
});

test("consolidateMetadata: false leaves a transformation unconsolidated", async () => {
  await withTempDir(async (dir) => {
    const store = `${dir}/affine.ome.zarr`;
    await toOmeZarr(store, affine());
    await toOmeZarr(store, affine(), { consolidateMetadata: false });
    const document = JSON.parse(await readTextFile(`${store}/zarr.json`));
    assertEquals("consolidated_metadata" in document, false);
    assertEquals(
      await fromOmeZarr(store, { kind: "transformation" }),
      stored(),
    );

    const memory: MemoryStore = new Map();
    await toOmeZarrBrowser(memory, affine(), { consolidateMetadata: false });
    const root = JSON.parse(new TextDecoder().decode(memory.get("/zarr.json")));
    assertEquals("consolidated_metadata" in root, false);
  });
});

test("overwrite false refuses an occupied matrix path", async () => {
  await withTempDir(async (dir) => {
    const store = `${dir}/affine.ome.zarr`;
    const occupied = `${store}/${MATRIX_PATH}`;
    const image = await toNgffImage(new Uint8Array(8 * 8), {
      dims: ["y", "x"],
      shape: [8, 8],
    });
    await toOmeZarr(
      occupied,
      await toMultiscales(image, { scaleFactors: [] }),
      {
        version: "0.6",
      },
    );
    await assertRejects(
      () => toOmeZarr(store, affine(), { overwrite: false }),
      Error,
      "Cannot write the matrix array",
    );
    assertEquals((await fromOmeZarr(occupied)).images[0].data.shape, [8, 8]);
  });
});

test("nested transformation round trips", async () => {
  await withTempDir(async (dir) => {
    const sequence: TransformSequence = {
      type: "sequence",
      transformations: [
        { type: "translation", translation: [0.1, 0.9] },
        { type: "scale", scale: [2, 3] },
      ],
      input: { name: "in" },
      output: { name: "out" },
      name: "in to out",
    };
    const store = `${dir}/sequence.ome.zarr`;
    await toOmeZarr(store, sequence, { version: "0.9.dev1" });
    assertEquals((await rootOme(store)).version, "0.9.dev1");
    assertEquals(
      await fromOmeZarr(store, { kind: "transformation", validate: true }),
      sequence,
    );
  });
});

test("a requested version is checked against the stored one", async () => {
  await withTempDir(async (dir) => {
    const store = `${dir}/affine.ome.zarr`;
    await toOmeZarr(store, affine());
    await assertRejects(
      () =>
        fromOmeZarr(store, {
          kind: "transformation",
          validate: true,
          version: "0.5",
        }),
      Error,
      "Expected OME-Zarr version 0.5, but found 0.6",
    );
  });
});

test("a validated read applies the shared rules", async () => {
  await withTempDir(async (dir) => {
    const store = `${dir}/identity.ome.zarr`;
    await toOmeZarr(store, affine());
    const document = JSON.parse(await readTextFile(`${store}/zarr.json`));
    document.attributes.ome = {
      version: "0.6",
      coordinateSystems: [
        { name: "a", axes: [space("y"), space("x")] },
        { name: "b", axes: [space("z"), space("y"), space("x")] },
      ],
      coordinateTransformations: [
        { type: "identity", input: { name: "a" }, output: { name: "b" } },
      ],
    };
    await writeTextFile(`${store}/zarr.json`, JSON.stringify(document));

    const read = await fromOmeZarr(store, { kind: "transformation" });
    assertEquals(read.type, "identity");
    const error = await assertRejects(
      () => fromOmeZarr(store, { kind: "transformation", validate: true }),
      Error,
      "NGFF-CT-015",
    );
    assertInstanceOf(error, ValidationError);
  });
});

test("a stored rotation is checked when validating", async () => {
  await withTempDir(async (dir) => {
    const store = `${dir}/rotation.ome.zarr`;
    const stored = [
      [2, 0],
      [0, 1],
    ];
    const rotation: Rotation = {
      type: "rotation",
      rotation: stored,
      input: { name: "a" },
      output: { name: "b" },
    };
    await assertRejects(
      () => toOmeZarr(store, rotation),
      ValidationError,
      "NGFF-CT-027",
    );
    rotation.rotation = [
      [1, 0],
      [0, 1],
    ];
    await toOmeZarr(store, rotation);
    const document = JSON.parse(await readTextFile(`${store}/zarr.json`));
    const [written] = document.attributes.ome.coordinateTransformations;
    assertEquals("rotation" in written, false);
    await writeMatrixArrays(
      zarr.root(new FileSystemStore(store)),
      new Map([
        [
          written.path as string,
          {
            shape: [2, 2] as [number, number],
            data: Float64Array.from(stored.flat()),
          },
        ],
      ]),
    );

    const read = await fromOmeZarr(store, { kind: "transformation" });
    assertEquals((read as Rotation).rotation, stored);
    await assertRejects(
      () => fromOmeZarr(store, { kind: "transformation", validate: true }),
      Error,
      "NGFF-CT-027",
    );
    // A write that names the stored matrix by path checks it as the read does.
    rotation.rotation = [];
    rotation.path = written.path as string;
    await assertRejects(
      () => toOmeZarr(store, rotation, { overwrite: false }),
      Error,
      "NGFF-CT-027",
    );
  });
});

test("a transformation without a version is refused before its matrix is read", async () => {
  await withTempDir(async (dir) => {
    const store = `${dir}/rotation.ome.zarr`;
    const rotation: Rotation = {
      type: "rotation",
      rotation: [
        [1, 0],
        [0, 1],
      ],
      input: { name: "a" },
      output: { name: "b" },
    };
    await toOmeZarr(store, rotation);
    const document = JSON.parse(await readTextFile(`${store}/zarr.json`));
    delete document.attributes.ome.version;
    document.attributes.ome.coordinateTransformations[0].path = "nowhere";
    await writeTextFile(`${store}/zarr.json`, JSON.stringify(document));

    await assertRejects(
      () => fromOmeZarr(store, { kind: "transformation", validate: true }),
      Error,
      "NGFF-GN-001",
    );
  });
});

test("a validated read checks the document against the schema", async () => {
  await withTempDir(async (dir) => {
    const store = `${dir}/scale.ome.zarr`;
    await toOmeZarr(store, affine());
    const document = JSON.parse(await readTextFile(`${store}/zarr.json`));
    document.attributes.ome.coordinateTransformations = [
      {
        type: "scale",
        scale: ["1", "1"],
        input: { name: "ji" },
        output: { name: "yx" },
      },
    ];
    await writeTextFile(`${store}/zarr.json`, JSON.stringify(document));

    await assertRejects(
      () => fromOmeZarr(store, { kind: "transformation", validate: true }),
      Error,
      "coordinateTransformations/0",
    );
  });
});

test("the kind option selects what a store holds", async () => {
  await withTempDir(async (dir) => {
    const store = `${dir}/affine.ome.zarr`;
    await toOmeZarr(store, affine());
    await assertRejects(
      () => fromOmeZarr(store),
      Error,
      'kind: "transformation"',
    );
    await assertRejects(
      () => fromOmeZarr(store, { kind: "scene" }),
      Error,
      'kind: "transformation"',
    );

    const image = await toMultiscales(
      await toNgffImage(new Uint8Array(64), {
        dims: ["y", "x"],
        shape: [8, 8],
      }),
      { scaleFactors: [] },
    );
    const imageStore = `${dir}/image.ome.zarr`;
    await toOmeZarr(imageStore, image, { version: "0.6" });
    assertEquals(
      (await fromOmeZarr(imageStore)) instanceof NgffMultiscales,
      true,
    );
    await assertRejects(
      () => fromOmeZarr(imageStore, { kind: "transformation" }),
      Error,
      "holds no transformation",
    );
    await assertRejects(
      () => toOmeZarr(`${dir}/affine05.ome.zarr`, affine(), { version: "0.5" }),
      Error,
      "0.6",
    );
  });
});

test("a transformation zips into an .ozx archive", async () => {
  await withTempDir(async (dir) => {
    const path = `${dir}/affine.ozx`;
    await toOmeZarr(path, affine());
    const archives = [
      await readFile(path),
      await toOmeZarrOzxData(affine()),
      await toOmeZarrOzxBrowser(affine()),
    ];
    for (const zip of archives) {
      assertEquals(readOzxVersion(zip), "0.6");
      const archive = ZipFileStore.fromBlob(new Blob([zip as BlobPart]));
      for (const read of [fromOmeZarr, fromOmeZarrBrowser]) {
        assertEquals(
          await read(archive, { kind: "transformation", validate: true }),
          stored(),
        );
      }
    }
  });
});

test("toOmeZarrOzx honors consolidateMetadata for a transformation", async () => {
  for (const zip of [
    await toOmeZarrOzxData(affine(), { consolidateMetadata: false }),
    await toOmeZarrOzxBrowser(affine(), { consolidateMetadata: false }),
  ]) {
    const archive = ZipFileStore.fromBlob(new Blob([zip as BlobPart]));
    const root = JSON.parse(
      new TextDecoder().decode(await archive.get("/zarr.json")),
    );
    assertEquals("consolidated_metadata" in root, false);
    assertEquals(
      await fromOmeZarr(archive, { kind: "transformation" }),
      stored(),
    );
  }
});

test("an .ozx archive refuses what a transformation store cannot hold", async () => {
  await assertRejects(
    () => toOmeZarrOzxData(affine(), { version: "0.5" }),
    Error,
    "defined from OME-Zarr 0.6",
  );
  const warp: Displacements = {
    type: "displacements",
    path: "coordinateTransformations/dfield",
    interpolation: "linear",
    input: { name: "fixed" },
    output: { name: "moving" },
  };
  for (const zip of [toOmeZarrOzxData, toOmeZarrOzxBrowser]) {
    await assertRejects(() => zip(warp), Error, "written in one piece");
  }
});

for (const [module, write, pack] of [
  ["Node", toOmeZarr, storeToZip],
  ["browser", toOmeZarrBrowser, storeToZipBrowser],
] as const) {
  test(`${module}: a transformation with a displacement field is staged and packed`, async () => {
    const warp: Displacements = {
      type: "displacements",
      path: "coordinateTransformations/dfield",
      interpolation: "linear",
      input: { name: "fixed" },
      output: { name: "moving" },
    };
    const field = await toMultiscales(
      await toNgffImage(new Float32Array(2 * 8 * 8).fill(0.25), {
        dims: ["c", "y", "x"],
        shape: [2, 8, 8],
        axesTypes: { c: "displacement" },
      }),
      { scaleFactors: [] },
    );
    const store: MemoryStore = new Map();
    await write(store, field, { version: "0.6", path: warp.path });
    await write(store, warp, { overwrite: false });

    const zip = pack(store);
    assertEquals(readOzxVersion(zip), "0.6");
    const archive = ZipFileStore.fromBlob(new Blob([zip as BlobPart]));
    for (const read of [fromOmeZarr, fromOmeZarrBrowser]) {
      assertEquals(
        await read(archive, { kind: "transformation", validate: true }),
        warp,
      );
      assertEquals(
        (await read(archive, { path: warp.path })).images[0].data.shape,
        [2, 8, 8],
      );
    }
  });
}

test("transformation with a displacement field", async () => {
  await withTempDir(async (dir) => {
    const warp: Displacements = {
      type: "displacements",
      path: "coordinateTransformations/dfield",
      interpolation: "linear",
      input: { name: "fixed" },
      output: { name: "moving" },
    };
    const store = `${dir}/warp.ome.zarr`;
    await assertRejects(
      () => toOmeZarr(store, warp),
      Error,
      "write those first",
    );
    await assertRejects(
      () => toOmeZarr(store, warp, { overwrite: false }),
      Error,
      "which the store does not hold",
    );
    await assertRejects(() => stat(store), Error, "ENOENT");

    const field = await toNgffImage(new Float32Array(2 * 8 * 8), {
      dims: ["c", "y", "x"],
      shape: [2, 8, 8],
      scale: { c: 1, y: 0.5, x: 0.5 },
      translation: { c: 0, y: 0, x: 0 },
      axesTypes: { c: "displacement" },
    });
    await toOmeZarr(
      `${store}/${warp.path}`,
      await toMultiscales(field, {
        scaleFactors: [],
      }),
      { version: "0.6" },
    );
    await toOmeZarr(store, warp, { overwrite: false });
    const document = JSON.parse(await readTextFile(`${store}/zarr.json`));
    const consolidated = document.consolidated_metadata as {
      metadata: Record<string, unknown>;
    };
    assertEquals("coordinateTransformations" in consolidated.metadata, true);
    assertEquals(warp.path in consolidated.metadata, true);

    const read = await fromOmeZarr(store, { kind: "transformation" });
    assertEquals(read, warp);
    const fieldRead = await fromOmeZarr(
      `${store}/${(read as Displacements).path}`,
    );
    assertEquals(
      fieldRead.metadata.coordinateSystems![0].axes[0].type,
      "displacement",
    );
  });
});

for (const path of ["../dfield", "..\\dfield", "%2e%2e/dfield"]) {
  test(`the path ${path} outside the store is refused`, async () => {
    await withTempDir(async (dir) => {
      const warp: Displacements = {
        type: "displacements",
        path,
        input: { name: "fixed" },
        output: { name: "moving" },
      };
      await assertRejects(
        () => toOmeZarr(`${dir}/warp.ome.zarr`, warp, { overwrite: false }),
        Error,
        "relative path below the scene group",
      );

      const store = `${dir}/affine.ome.zarr`;
      await toOmeZarr(store, affine());
      const document = JSON.parse(await readTextFile(`${store}/zarr.json`));
      (
        document.attributes.ome as Record<string, unknown>
      ).coordinateTransformations = [
        {
          type: "displacements",
          path,
          input: { name: "ji" },
          output: { name: "yx" },
        },
      ];
      await writeTextFile(`${store}/zarr.json`, JSON.stringify(document));
      const read = await fromOmeZarr(store, { kind: "transformation" });
      assertEquals((read as Displacements).path, path);
      await assertRejects(
        () => fromOmeZarr(store, { kind: "transformation", validate: true }),
        Error,
        "relative path below the scene group",
      );
    });
  });
}
