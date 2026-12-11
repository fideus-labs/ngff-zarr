// SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC
// SPDX-License-Identifier: MIT
import { test } from "vite-plus/test";
import * as zarr from "zarrita";
import { assertEquals } from "./_assert.ts";
import { fromNgffZarr, type MemoryStore } from "../src/io/from_ngff_zarr.ts";
import { toNgffZarr } from "../src/io/to_ngff_zarr.ts";
import {
  createAxis,
  createDataset,
  createMetadata,
  createNgffMultiscales,
} from "../src/utils/factory.ts";
import { NgffImage } from "../src/types/ngff_image.ts";

// OME-Zarr 0.4 and 0.5 apply a multiscale-level scale and translation to
// every dataset, after the dataset's own transforms. The writer writes Zarr v3
// only, so this covers 0.5; 0.4 is read by the same parser.
for (const version of ["0.5"] as const) {
  test(`multiscale-level transforms apply to every image (${version})`, async () => {
    const source = new Map<string, Uint8Array>();
    const data = await zarr.create(zarr.root(source).resolve("data"), {
      shape: [8, 8],
      chunkShape: [8, 8],
      dtype: "uint8",
      fillValue: 0,
    });
    const image = new NgffImage({
      data,
      dims: ["y", "x"],
      scale: { y: 0.5, x: 0.5 },
      translation: { y: 1.0, x: 2.0 },
      name: "image",
      axesUnits: undefined,
      computedCallbacks: undefined,
    });
    const metadata = createMetadata(
      [createAxis("y", "space"), createAxis("x", "space")],
      [createDataset("0", [0.5, 0.5], [1.0, 2.0])],
      "image",
      version,
    );
    const store: MemoryStore = new Map();
    await toNgffZarr(store, createNgffMultiscales([image], metadata), {
      version,
    });

    const key = "/zarr.json";
    const doc = JSON.parse(new TextDecoder().decode(store.get(key)));
    doc.attributes.ome.multiscales[0].coordinateTransformations = [
      { type: "scale", scale: [2.0, 3.0] },
      { type: "translation", translation: [10.0, -1.0] },
    ];
    store.set(key, new TextEncoder().encode(JSON.stringify(doc)));

    const read = await fromNgffZarr(store, { version });
    assertEquals(read.images[0].scale, { y: 1.0, x: 1.5 });
    assertEquals(read.images[0].translation, { y: 12.0, x: 5.0 });
  });
}
