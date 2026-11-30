// SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC
// SPDX-License-Identifier: MIT

/**
 * Declaring an RFC-5 field transform on the image the field moves.
 *
 * Mirrors `py/test/test_declare_field_transform.py`: the entry the
 * declaration produces, the refusals it owes, and a validated read of the
 * store laid out as the specification's example lays it out.
 */

import { test } from "vite-plus/test";
import { assertEquals, assertRejects, assertThrows } from "./_assert.ts";
import { makeTempDir, remove } from "./_fs.ts";
import * as zarr from "zarrita";
import {
  type CoordinateSystem,
  declareFieldTransform,
  fromOmeZarr,
  type Metadata,
  NgffImage,
  NgffMultiscales,
  toMultiscales,
  toNgffImage,
  toOmeZarr,
} from "../src/mod.ts";

const ZYX = ["z", "y", "x"].map((name) => ({
  name,
  type: "space",
  unit: undefined,
}));

async function imageMultiscales(): Promise<NgffMultiscales> {
  const shape = [4, 5, 6];
  const data = await zarr.create(zarr.root(new Map()).resolve("data"), {
    shape,
    chunkShape: shape,
    dtype: "float32",
    fillValue: 0,
  });
  const image = new NgffImage({
    data,
    dims: ["z", "y", "x"],
    scale: { z: 1, y: 1, x: 1 },
    translation: { z: 0, y: 0, x: 0 },
    name: "image",
    axesUnits: undefined,
    axesTypes: undefined,
    computedCallbacks: undefined,
  });
  const metadata = {
    axes: ZYX,
    datasets: [{ path: "scale0/image", coordinateTransformations: [] }],
    coordinateTransformations: undefined,
    coordinateSystems: [
      { name: "intrinsic", axes: ZYX },
      { name: "moving", axes: ZYX },
    ] as CoordinateSystem[],
    omero: undefined,
    name: "image",
    version: "0.6",
  } as unknown as Metadata;
  return new NgffMultiscales({
    images: [image],
    metadata,
    scaleFactors: undefined,
    method: undefined,
    chunks: undefined,
  });
}

function declare(
  multiscales: NgffMultiscales,
  options: Partial<Parameters<typeof declareFieldTransform>[1]> = {},
): NgffMultiscales {
  return declareFieldTransform(multiscales, {
    path: "field",
    inputSystem: "intrinsic",
    outputSystem: "moving",
    ...options,
  });
}

test("a declaration names the intrinsic system and the field", async () => {
  const declared = declare(await imageMultiscales());
  const entries = declared.metadata.coordinateTransformations ?? [];
  assertEquals(entries.length, 1);
  const entry = entries[0];
  assertEquals(entry.type, "displacements");
  assertEquals(entry.input?.name, "intrinsic");
  assertEquals(entry.output?.name, "moving");
  assertEquals((entry as { path: string }).path, "field");
});

test("declaring appends and leaves the argument alone", async () => {
  const multiscales = await imageMultiscales();
  const twice = declare(declare(multiscales), { interpolation: "nearest" });
  assertEquals(
    (twice.metadata.coordinateTransformations ?? []).map(
      (entry) => (entry as { interpolation?: string }).interpolation,
    ),
    ["linear", "nearest"],
  );
  assertEquals(multiscales.metadata.coordinateTransformations, undefined);
});

test("a named system that is not declared is refused", async () => {
  const multiscales = await imageMultiscales();
  assertThrows(
    () => declare(multiscales, { outputSystem: "fixed" }),
    Error,
    "names no declared coordinate system",
  );
});

test("a transform away from the intrinsic system is refused", async () => {
  const multiscales = await imageMultiscales();
  assertThrows(
    () => declare(multiscales, { inputSystem: "moving" }),
    Error,
    "intrinsic coordinate system",
  );
});

test("a transform type off the prototype chain is refused", async () => {
  const multiscales = await imageMultiscales();
  for (const inherited of ["toString", "constructor"]) {
    assertThrows(
      () =>
        declare(multiscales, { transformType: inherited as "displacements" }),
      Error,
      "transformType must be one of",
    );
  }
});

test("named systems of different dimension are refused", async () => {
  // The converter builds one dimension for both ends, so a 3D input against
  // a 2D output is unapplicable.
  const multiscales = await imageMultiscales();
  multiscales.metadata.coordinateSystems = [
    ...(multiscales.metadata.coordinateSystems ?? []),
    { name: "flat", axes: ZYX.slice(1) } as CoordinateSystem,
  ];
  assertThrows(
    () => declare(multiscales, { outputSystem: "flat" }),
    Error,
    "same dimension",
  );
});

async function writeStore(store: string, components: number): Promise<void> {
  const field = await toNgffImage(new Float32Array(components * 4 * 5 * 6), {
    dims: ["c", "z", "y", "x"],
    shape: [components, 4, 5, 6],
    axesTypes: { c: "displacement" },
  });
  await toOmeZarr(
    `${store}/field`,
    await toMultiscales(field, { scaleFactors: [] }),
    { version: "0.6" },
  );
  await toOmeZarr(store, declare(await imageMultiscales()), {
    version: "0.6",
    overwrite: false,
  });
}

test("a field without its array is refused when validating", async () => {
  const dir = await makeTempDir();
  try {
    const store = `${dir}/warped.ome.zarr`;
    await writeStore(store, 3);
    await remove(`${store}/field/scale0`, { recursive: true });
    await assertRejects(
      () => fromOmeZarr(store, { validate: true }),
      Error,
      "NGFF-CT-031",
    );
  } finally {
    await remove(dir, { recursive: true });
  }
});

test("a declaration on an image with no coordinate systems uses its axes", async () => {
  const multiscales = await imageMultiscales();
  delete multiscales.metadata.coordinateSystems;
  assertThrows(
    () => declare(multiscales),
    Error,
    "names no declared coordinate system (declared: intrinsic)",
  );
});

test("a validated read checks the field a declaration names", async () => {
  const dir = await makeTempDir();
  try {
    await writeStore(`${dir}/warped.ome.zarr`, 3);
    const read = await fromOmeZarr(`${dir}/warped.ome.zarr`, {
      validate: true,
    });
    assertEquals(read.metadata.coordinateTransformations?.length, 1);

    await writeStore(`${dir}/short.ome.zarr`, 2);
    await assertRejects(
      () => fromOmeZarr(`${dir}/short.ome.zarr`, { validate: true }),
      Error,
      "NGFF-CT-035",
    );
  } finally {
    await remove(dir, { recursive: true });
  }
});
