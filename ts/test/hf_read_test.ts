// SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC
// SPDX-License-Identifier: MIT
/**
 * Stores on the Hugging Face Hub through the readers: `fromOmeZarr` in the
 * Node and browser modules, a scene's images, the HCS reader, and the
 * writers' refusal. The Hub is the stand-in of `_hf_hub.ts`, serving stores
 * this package wrote. The store on its own is in hf_store_test.ts.
 */
import { test, vi } from "vite-plus/test";
import {
  assert,
  assertEquals,
  assertRejects,
  assertStringIncludes,
} from "./_assert.ts";
import * as zarr from "zarrita";

import {
  type Affine,
  createHfStore,
  fromOmeZarr,
  HCSPlate,
  HCSWell,
  HfHubError,
  HfRateLimitError,
  type HfStoreOptions,
  type NgffMultiscales,
  NgffScene,
  toMultiscales,
  toNgffImage,
  toOmeZarr,
  upgradeOmeZarr,
} from "../src/mod.ts";
import type { MemoryStore } from "../src/io/from_ngff_zarr.ts";
import { readArrayData } from "../src/io/from_ngff_zarr.ts";
import { fromOmeZarr as fromOmeZarrBrowser } from "../src/io/from_ngff_zarr-browser.ts";
import { toOmeZarr as toOmeZarrBrowser } from "../src/io/to_ngff_zarr-browser.ts";
import { upgradeOmeZarr as upgradeOmeZarrBrowser } from "../src/io/upgrade_ome_zarr-browser.ts";
import * as browserModule from "../src/browser-mod.ts";
import { NgffImage } from "../src/types/ngff_image.ts";
import {
  createAxis,
  createDataset,
  createMetadata,
  createMultiscales,
} from "../src/utils/factory.ts";
import { zarrGet } from "../src/utils/worker_pool.ts";
import { COMMIT, ENDPOINT, FakeHub, hubResponse } from "./_hf_hub.ts";

const SHAPE = [32, 32];
const PIXELS = Uint16Array.from({ length: 32 * 32 }, (_, i) => i + 1);

/** A 32 x 32 image in chunks of 8 x 8, four to a shard when `sharded`. */
async function imageStore(sharded: boolean): Promise<MemoryStore> {
  const source = new Map<string, Uint8Array>();
  const array = await zarr.create(zarr.root(source).resolve("source"), {
    shape: SHAPE,
    chunkShape: [8, 8],
    dtype: "uint16",
    fillValue: 0,
  });
  await zarr.set(array, null, {
    data: PIXELS,
    shape: SHAPE,
    stride: [SHAPE[1], 1],
  });
  const image = new NgffImage({
    data: array,
    dims: ["y", "x"],
    scale: { y: 1.0, x: 1.0 },
    translation: { y: 0.0, x: 0.0 },
    name: "image",
    axesUnits: undefined,
    computedCallbacks: undefined,
  });
  const metadata = createMetadata(
    [createAxis("y", "space"), createAxis("x", "space")],
    [createDataset("0", [1.0, 1.0], [0.0, 0.0])],
    "image",
    "0.5",
  );
  const store: MemoryStore = new Map();
  await toOmeZarr(
    store,
    createMultiscales([image], metadata),
    sharded ? { chunksPerShard: 2 } : {},
  );
  return store;
}

/** A Hub whose repository holds `store` below `path`. */
function hubWith(store: MemoryStore, path = "/image.ome.zarr"): FakeHub {
  const files = new Map<string, Uint8Array>();
  for (const [key, bytes] of store) {
    files.set(`${path}${key}`, bytes);
  }
  return new FakeHub({ files });
}

async function pixelsOf(multiscales: NgffMultiscales): Promise<number[]> {
  return Array.from(
    (await zarrGet(multiscales.images[0].data)).data as Uint16Array,
  );
}

const HF_URI = "hf://datasets/org/repo@main/image.ome.zarr";

for (const [name, read] of [
  ["Node", fromOmeZarr],
  ["browser", fromOmeZarrBrowser],
] as const) {
  test(`the ${name} reader opens hf:// URIs and pasted Hub URLs`, async () => {
    const hub = hubWith(await imageStore(false));
    for (const input of [
      HF_URI,
      "hf://datasets/org/repo/image.ome.zarr",
      `${ENDPOINT}/datasets/org/repo/tree/main/image.ome.zarr`,
      `${ENDPOINT}/datasets/org/repo/blob/main/image.ome.zarr`,
      // A resolve URL, which a plain FetchStore read before, is read the
      // same way now.
      `${ENDPOINT}/datasets/org/repo/resolve/main/image.ome.zarr`,
    ]) {
      const multiscales = await read(input, { hf: { fetch: hub.fetch } });
      assertEquals(multiscales.images[0].data.shape, SHAPE, input);
      assertEquals(multiscales.images[0].data.dtype, "uint16", input);
      assertEquals(await pixelsOf(multiscales), Array.from(PIXELS), input);
    }
    // Every read went to the pinned commit.
    assertEquals(hub.sent("api").length, 5);
    for (const call of hub.sent("resolver")) {
      assertStringIncludes(call.url, `/resolve/${COMMIT}/image.ome.zarr/`);
    }
  });
}

test("the inner chunks of a shard cost one resolver call", async () => {
  const hub = hubWith(await imageStore(true));
  const multiscales = await fromOmeZarr(HF_URI, { hf: { fetch: hub.fetch } });
  const { data } = multiscales.images[0];

  const shardCalls = (shard: string) =>
    hub.calls.filter((call) =>
      new URL(call.url).pathname.endsWith(`/0/c/${shard}`),
    );
  const opened = hub.calls.length;

  // All four inner chunks of the first shard, then one of them again.
  const region = await zarrGet(data, [zarr.slice(0, 16), zarr.slice(0, 16)]);
  await zarrGet(data, [zarr.slice(8, 16), zarr.slice(8, 16)]);
  assertEquals(Array.from(region.data as Uint16Array).slice(0, 3), [1, 2, 3]);
  assertEquals(
    shardCalls("0/0").filter((call) => call.kind === "resolver").length,
    1,
  );
  // The index and each inner chunk are ranges of the signed URL.
  const fromCdn = shardCalls("0/0").filter((call) => call.kind === "cdn");
  assert(fromCdn.length >= 5, `${fromCdn.length} CDN reads`);
  assert(fromCdn.every((call) => call.range !== null));
  // Nothing else was asked for: the other shards were not touched.
  assertEquals(hub.calls.length - opened, shardCalls("0/0").length);

  // The whole image: one resolver call for each of the four shards.
  assertEquals(await pixelsOf(multiscales), Array.from(PIXELS));
  for (const shard of ["0/0", "0/1", "1/0", "1/1"]) {
    assertEquals(
      shardCalls(shard).filter((call) => call.kind === "resolver").length,
      1,
      shard,
    );
  }
});

test("a chunk the repository lacks reads as the fill value", async () => {
  const hub = hubWith(await imageStore(false));
  assert(hub.files.delete("/image.ome.zarr/0/c/0/0"));
  const multiscales = await fromOmeZarr(HF_URI, { hf: { fetch: hub.fetch } });
  const pixels = await pixelsOf(multiscales);
  assertEquals(pixels.slice(0, 8), new Array(8).fill(0));
  assertEquals(pixels.slice(8, 16), Array.from(PIXELS.slice(8, 16)));
});

test("a refused read throws a typed error, not zeros", async () => {
  const hub = hubWith(await imageStore(false));
  const hf: HfStoreOptions = { fetch: hub.fetch, maxRetries: 0 };

  // A gate that closes after the metadata was read.
  const multiscales = await fromOmeZarr(HF_URI, { hf });
  hub.intercept = (call) =>
    call.kind === "resolver"
      ? hubResponse(401, {
          url: call.url,
          headers: { "X-Error-Code": "GatedRepo" },
        })
      : undefined;
  const gated = await assertRejects(
    () => zarrGet(multiscales.images[0].data),
    HfHubError,
    "`hf.token`",
  );
  assertEquals([gated.status, gated.code], [401, "GatedRepo"]);

  // The same answers at open time come out of fromOmeZarr as they are, not
  // wrapped in "Failed to read OME-Zarr", and are not asked again.
  for (const read of [fromOmeZarr, fromOmeZarrBrowser]) {
    hub.calls.length = 0;
    const refused = await assertRejects(() => read(HF_URI, { hf }), HfHubError);
    assertEquals(refused.status, 401);
    assertStringIncludes(refused.message, "Hugging Face answered 401");
    assertEquals(hub.sent("resolver").length, 1);
  }

  // A revision that does not exist, found by the pin or, unpinned, by a read.
  hub.intercept = undefined;
  for (const pinRevision of [true, false]) {
    const missing = await assertRejects(
      () =>
        fromOmeZarr("hf://datasets/org/repo@gone/image.ome.zarr", {
          hf: { ...hf, pinRevision },
        }),
      HfHubError,
      "revision not found",
    );
    assertEquals([missing.status, missing.code], [404, "RevisionNotFound"]);
  }

  // Rate limits that outlast the retries.
  hub.intercept = (call) =>
    call.kind === "resolver" ? hubResponse(429, { url: call.url }) : undefined;
  hub.calls.length = 0;
  await assertRejects(() => fromOmeZarr(HF_URI, { hf }), HfRateLimitError);
  assertEquals(hub.sent("resolver").length, 1);
  await assertRejects(
    () => zarrGet(multiscales.images[0].data),
    HfRateLimitError,
  );
});

test("a refused read of a stored matrix throws a typed error", async () => {
  const transformation: Affine = {
    type: "affine",
    affine: [
      [1, 2, 3],
      [4, 5, 6],
    ],
    input: { name: "ji" },
    output: { name: "yx" },
    name: "ji to yx",
  };
  const store: MemoryStore = new Map();
  await toOmeZarr(store, transformation);
  const hub = hubWith(store, "/affine.ome.zarr");
  const hf: HfStoreOptions = { fetch: hub.fetch, maxRetries: 0 };
  const input = "hf://datasets/org/repo/affine.ome.zarr";
  for (const read of [fromOmeZarr, fromOmeZarrBrowser]) {
    const loaded = await read(input, { kind: "transformation", hf });
    assertEquals((loaded as Affine).affine, transformation.affine);
  }

  // The matrix array is refused: the Hub's answer comes out as it is, not
  // as a store whose matrix is missing.
  for (const [status, ErrorClass] of [
    [401, HfHubError],
    [429, HfRateLimitError],
  ] as const) {
    hub.intercept = (call) =>
      call.kind === "resolver" &&
      new URL(call.url).pathname.includes("/coordinateTransformations/")
        ? hubResponse(status, {
            url: call.url,
            headers: { "X-Error-Code": "GatedRepo" },
          })
        : undefined;
    for (const read of [fromOmeZarr, fromOmeZarrBrowser]) {
      const refused = await assertRejects(
        () => read(input, { kind: "transformation", hf }),
        ErrorClass,
      );
      assertEquals(refused.status, status);
    }
  }
});

test("a dataset path cannot lead the store, and its token, out of it", async () => {
  const store = await imageStore(false);
  const document = JSON.parse(
    new TextDecoder().decode(store.get("/zarr.json")),
  );
  // zarrita decodes a path once per step: this reaches the store as
  // `/%2e%2e/…`, which the URL parser reads as `/../…`.
  document.attributes.ome.multiscales[0].datasets[0].path =
    "%25252e%25252e/".repeat(5) + "victim/private/resolve/main/img";
  store.set("/zarr.json", new TextEncoder().encode(JSON.stringify(document)));
  const hub = hubWith(store, "/a.zarr");
  for (const read of [fromOmeZarr, fromOmeZarrBrowser]) {
    hub.calls.length = 0;
    await assertRejects(
      () =>
        read("hf://datasets/org/repo/a.zarr", {
          hf: { fetch: hub.fetch, token: "hf_secret" },
        }),
      Error,
      "outside the store",
    );
    for (const call of hub.calls) {
      assert(
        call.kind === "api" ||
          call.url.startsWith(`${ENDPOINT}/datasets/org/repo/resolve/`) ||
          call.url.startsWith(`${ENDPOINT}/api/resolve-cache/a.zarr/`),
        call.url,
      );
    }
    assert(
      hub.calls.every((call) => !call.url.includes("victim")),
      "a request left the store",
    );
  }
});

test("a refusal of the metadata read again for the image is not asked again", async () => {
  const hub = hubWith(await imageStore(false));
  const hf: HfStoreOptions = { fetch: hub.fetch, maxRetries: 0 };
  const rootReads = () =>
    hub
      .sent("resolver")
      .filter((call) => call.url.endsWith("/image.ome.zarr/zarr.json"));
  for (const read of [fromOmeZarr, fromOmeZarrBrowser]) {
    // The root `zarr.json` is read for the group, then for its image.
    hub.calls.length = 0;
    hub.intercept = undefined;
    await read(HF_URI, { hf });
    assertEquals(rootReads().length, 2);

    // The second read is refused: the refusal comes out as it is.
    hub.calls.length = 0;
    hub.intercept = (call) =>
      call.url.endsWith("/zarr.json") && rootReads().length > 1
        ? hubResponse(401, { url: call.url })
        : undefined;
    const refused = await assertRejects(() => read(HF_URI, { hf }), HfHubError);
    assertEquals(refused.status, 401);
    assertEquals(rootReads().length, 2);
  }
});

test("the deprecated readArrayData reads a Hub location with the global fetch", async () => {
  const hub = hubWith(await imageStore(false));
  vi.stubGlobal("fetch", hub.fetch);
  try {
    const chunk = (await readArrayData(HF_URI, "0", [null, null])) as {
      data: Uint16Array;
    };
    assertEquals(Array.from(chunk.data), Array.from(PIXELS));
    assertEquals(hub.sent("api").length, 1);
    hub.intercept = (call) =>
      call.kind === "api" ? hubResponse(401, { url: call.url }) : undefined;
    await assertRejects(() => readArrayData(HF_URI, "0"), HfHubError);

    // At a commit there is no revision API to ask: the refusal of the
    // array's metadata comes out as it is, and is not asked again as the
    // other Zarr format.
    hub.calls.length = 0;
    hub.intercept = (call) =>
      call.kind === "resolver"
        ? hubResponse(403, { url: call.url })
        : undefined;
    const refused = await assertRejects(
      () =>
        readArrayData(`hf://datasets/org/repo@${COMMIT}/image.ome.zarr`, "0"),
      HfHubError,
    );
    assertEquals(refused.status, 403);
    assertEquals(hub.sent("api").length, 0);
    assertEquals(hub.sent("resolver").length, 1);
  } finally {
    vi.unstubAllGlobals();
  }
});

test("an invalid location is refused before any request", async () => {
  const hub = new FakeHub();
  const hf = { fetch: hub.fetch };
  await assertRejects(
    () => fromOmeZarr("hf://dataset/org/repo", { hf }),
    Error,
    "Invalid Hugging Face location 'hf://dataset/org/repo'",
  );
  await assertRejects(
    () => fromOmeZarrBrowser(`${ENDPOINT}/org/repo/settings`, { hf }),
    Error,
    "the '/settings/' route names no file or folder",
  );
  // A path that leaves the store is refused before the revision is looked up,
  // so a Hub that would refuse the lookup cannot hide the reason.
  for (const read of [fromOmeZarr, fromOmeZarrBrowser]) {
    for (const path of ["../other", "a//b", "/abs"]) {
      await assertRejects(
        () => read("hf://datasets/org/repo", { path, hf }),
        Error,
        `The path '${path}' must be a relative path below the store's root`,
      );
    }
  }
  // An endpoint that is not an http(s) URL, also for a store elsewhere.
  vi.stubGlobal("fetch", hub.fetch);
  try {
    for (const read of [fromOmeZarr, fromOmeZarrBrowser]) {
      for (const endpoint of ["hub.example.com", "localhost:8080"]) {
        for (const store of ["hf://org/repo", "https://example.com/a.zarr"]) {
          await assertRejects(
            () => read(store, { hf: { ...hf, endpoint } }),
            Error,
            `Invalid Hugging Face endpoint '${endpoint}'`,
          );
        }
      }
    }
  } finally {
    vi.unstubAllGlobals();
  }
  assertEquals(hub.calls, []);
});

test("a URL beside the endpoint's path prefix is read as any other URL", async () => {
  const hub = new FakeHub();
  const hf = {
    fetch: hub.fetch,
    token: "hf_secret",
    endpoint: "http://localhost:8080/hf",
  };
  const location = "http://localhost:8080/other-app/data.ome.zarr";
  const sent: Request[] = [];
  vi.stubGlobal("fetch", (input: RequestInfo | URL, init?: RequestInit) => {
    sent.push(new Request(input, init));
    return Promise.resolve(new Response(null, { status: 404 }));
  });
  try {
    for (const read of [fromOmeZarr, fromOmeZarrBrowser]) {
      await assertRejects(() => read(location, { hf }));
    }
  } finally {
    vi.unstubAllGlobals();
  }
  // A plain FetchStore read it, without the token; the Hub saw nothing.
  assertEquals(hub.calls, []);
  assert(sent.length > 0);
  for (const request of sent) {
    assert(request.url.startsWith(`${location}/`), request.url);
    assertEquals(request.headers.get("Authorization"), null);
  }
});

test("a path below a Hub location is read through one store", async () => {
  const hub = hubWith(await imageStore(false), "/images/a.ome.zarr");
  const hf = { fetch: hub.fetch, token: "hf_secret" };
  for (const [input, path] of [
    ["hf://datasets/org/repo", "images/a.ome.zarr"],
    ["hf://datasets/org/repo@main/images", "a.ome.zarr"],
    // A repository page cannot be joined with a path as text.
    [`${ENDPOINT}/datasets/org/repo`, "images/a.ome.zarr"],
    [`${ENDPOINT}/datasets/org/repo/tree/main/images/`, "a.ome.zarr"],
  ]) {
    hub.calls.length = 0;
    for (const read of [fromOmeZarr, fromOmeZarrBrowser]) {
      const multiscales = await read(input, { path, hf });
      assertEquals(await pixelsOf(multiscales), Array.from(PIXELS), input);
    }
    assertEquals(hub.sent("api").length, 2, input);
    for (const call of hub.calls) {
      assertEquals(
        call.authorization,
        call.kind === "cdn" ? null : "Bearer hf_secret",
        call.url,
      );
    }
  }
});

test("the images of a scene share the scene's store, token and commit", async () => {
  const tiles: Record<string, NgffMultiscales> = {};
  const pixels: Record<string, Uint8Array> = {};
  for (const [index, path] of ["tile_0", "tile_1"].entries()) {
    pixels[path] = Uint8Array.from(
      { length: 256 },
      (_, i) => (i + index) % 251,
    );
    tiles[path] = await toMultiscales(
      await toNgffImage(pixels[path], {
        dims: ["y", "x"],
        shape: [16, 16],
        scale: { y: 0.5, x: 0.5 },
      }),
      { scaleFactors: [] },
    );
  }
  const scene = new NgffScene({
    images: tiles,
    coordinateSystems: [
      {
        name: "world",
        axes: [
          { name: "y", type: "space", unit: "micrometer" },
          { name: "x", type: "space", unit: "micrometer" },
        ],
      },
    ],
    coordinateTransformations: Object.keys(tiles).map((path, index) => ({
      type: "translation",
      translation: [0, 8 * index],
      input: { path, name: "intrinsic" },
      output: { name: "world" },
      name: `${path} to world`,
    })),
  });
  const store: MemoryStore = new Map();
  await toOmeZarr(store, scene);
  const hub = hubWith(store, "/scene.ome.zarr");

  for (const read of [fromOmeZarr, fromOmeZarrBrowser]) {
    hub.calls.length = 0;
    const loaded = await read(
      `${ENDPOINT}/datasets/org/repo/tree/main/scene.ome.zarr`,
      {
        kind: "scene",
        hf: { fetch: hub.fetch, token: "hf_secret" },
      },
    );
    for (const [path, expected] of Object.entries(pixels)) {
      const { data } = await zarrGet(loaded.images[path].images[0].data);
      assertEquals(Array.from(data as Uint8Array), Array.from(expected), path);
    }
    // One store for the scene and both images: pinned once, and every
    // request to the Hub carries the token.
    assertEquals(hub.sent("api").length, 1);
    assert(hub.sent("cdn").length > 0);
    for (const call of hub.calls) {
      assertEquals(
        call.authorization,
        call.kind === "cdn" ? null : "Bearer hf_secret",
        call.url,
      );
      if (call.kind === "resolver") {
        assertStringIncludes(call.url, `/resolve/${COMMIT}/scene.ome.zarr/`);
      }
    }
  }

  // The reader names the location when the kind is wrong.
  await assertRejects(
    () =>
      fromOmeZarr("hf://datasets/org/repo/scene.ome.zarr", {
        hf: { fetch: hub.fetch },
      }),
    Error,
    "'hf://datasets/org/repo@main/scene.ome.zarr' holds a scene",
  );
});

test("a plate on the Hub is read through one store", async () => {
  const store: MemoryStore = new Map();
  const image = await toMultiscales(
    await toNgffImage(
      Uint8Array.from({ length: 64 }, (_, i) => i),
      {
        dims: ["y", "x"],
        shape: [8, 8],
      },
    ),
    { scaleFactors: [] },
  );
  for (const well of ["A/1", "A/2"]) {
    await toOmeZarr(store, image, { path: `${well}/0` });
    await zarr.create(zarr.root(store).resolve(well), {
      attributes: {
        ome: { version: "0.5", well: { images: [{ path: "0" }] } },
      },
    });
  }
  const hub = hubWith(store, "/plate.ome.zarr");
  const metadata = {
    columns: [{ name: "1" }, { name: "2" }],
    rows: [{ name: "A" }],
    wells: [
      { path: "A/1", rowIndex: 0, columnIndex: 0 },
      { path: "A/2", rowIndex: 0, columnIndex: 1 },
    ],
    version: "0.5",
  };
  const hf = { fetch: hub.fetch, token: "hf_secret" };
  const location = `${ENDPOINT}/datasets/org/repo/tree/main/plate.ome.zarr`;

  const plate = new HCSPlate({ store: location, metadata, hf });
  const wells = await Promise.all([
    plate.getWell("A", "1"),
    plate.getWell("A", "2"),
  ]);
  for (const well of wells) {
    const multiscales = await well!.getImage(0);
    const { data } = await zarrGet(multiscales!.images[0].data);
    assertEquals(Array.from(data as Uint8Array).slice(0, 4), [0, 1, 2, 3]);
  }
  // One store for the plate, its wells and their images.
  assertEquals(hub.sent("api").length, 1);
  for (const call of hub.calls) {
    assertEquals(
      call.authorization,
      call.kind === "cdn" ? null : "Bearer hf_secret",
      call.url,
    );
  }

  // A well loaded on its own, and one constructed with a location.
  hub.calls.length = 0;
  const well = await HCSWell.fromStore(
    "hf://datasets/org/repo/plate.ome.zarr",
    "A/1",
    metadata.wells[0],
    undefined,
    undefined,
    hf,
  );
  assertEquals(well.images, [{ path: "0" }]);
  assert((await well.getImage(0)) !== null);
  const constructed = new HCSWell({
    store: `${ENDPOINT}/datasets/org/repo`,
    wellPath: "plate.ome.zarr/A/2",
    plateMetadata: metadata.wells[1],
    wellGroupMetadata: { images: [{ path: "0" }], version: "0.5" },
    hf,
  });
  assert((await constructed.getImage(0)) !== null);
  assertEquals(hub.sent("api").length, 2);
  assert(hub.calls.every((call) => call.kind === "cdn" || call.authorization));

  // What the Hub refuses is not a well, or an image, that is missing.
  const second = new HCSPlate({ store: location, metadata, hf });
  const unread = await second.getWell("A", "1");
  hub.intercept = (call) =>
    call.kind === "cdn" ? undefined : hubResponse(401, { url: call.url });
  await assertRejects(() => unread!.getImage(0), HfHubError);
  await assertRejects(() => second.getWell("A", "2"), HfHubError);
  // Nor is a plate whose revision lookup is refused; the next read of the
  // same plate opens the store again instead of keeping the refusal.
  const refused = new HCSPlate({ store: location, metadata, hf });
  await assertRejects(() => refused.getWell("A", "1"), HfHubError);
  hub.intercept = undefined;
  hub.calls.length = 0;
  const reopened = await refused.getWell("A", "1");
  assert((await reopened!.getImage(0)) !== null);
  assertEquals(hub.sent("api").length, 1);
});

test("a plate or well that cannot be opened on the Hub throws, not reads as missing", async () => {
  const hub = new FakeHub();
  const metadata = {
    columns: [{ name: "1" }],
    rows: [{ name: "A" }],
    wells: [{ path: "A/1", rowIndex: 0, columnIndex: 0 }],
    version: "0.5",
  };
  const logged = vi.spyOn(console, "error").mockImplementation(() => {});
  try {
    for (const [store, hf, message] of [
      [
        "hf://dataset/org/repo",
        { fetch: hub.fetch },
        "Invalid Hugging Face location 'hf://dataset/org/repo'",
      ],
      [
        "hf://datasets/org/repo",
        { fetch: hub.fetch, maxRetries: -1 },
        "HfStoreOptions.maxRetries must be a whole number",
      ],
      [
        "hf://datasets/org/repo",
        { fetch: hub.fetch, endpoint: "hub.example.com" },
        "Invalid Hugging Face endpoint 'hub.example.com'",
      ],
    ] as const) {
      const plate = new HCSPlate({ store, metadata, hf });
      await assertRejects(() => plate.getWell("A", "1"), Error, message);
      const well = new HCSWell({
        store,
        wellPath: "A/1",
        plateMetadata: metadata.wells[0],
        wellGroupMetadata: { images: [{ path: "0" }], version: "0.5" },
        hf,
      });
      await assertRejects(() => well.getImage(0), Error, message);
    }
    assertEquals(logged.mock.calls, []);
  } finally {
    logged.mockRestore();
  }
  assertEquals(hub.calls, []);
});

test("Hugging Face locations are read-only", async () => {
  const image = await toMultiscales(
    await toNgffImage(new Uint8Array(16), { dims: ["y", "x"], shape: [4, 4] }),
    { scaleFactors: [] },
  );
  const locations = [
    "hf://datasets/org/repo/image.ome.zarr",
    "hf://buckets/org/bucket/image.ome.zarr",
    `${ENDPOINT}/datasets/org/repo/tree/main/image.ome.zarr`,
    `${ENDPOINT}/datasets/org/repo/resolve/main/image.ome.zarr`,
  ];
  for (const location of locations) {
    for (const write of [toOmeZarr, toOmeZarrBrowser]) {
      await assertRejects(
        () => write(location, image),
        Error,
        "Hugging Face locations are read-only",
      );
    }
    // An in-place upgrade needs to write, and so does one to such an output.
    for (const upgrade of [upgradeOmeZarr, upgradeOmeZarrBrowser]) {
      await assertRejects(
        () => upgrade(location, { version: "0.6" }),
        Error,
        "Hugging Face locations are read-only",
      );
    }
  }
  const source: MemoryStore = new Map();
  await toOmeZarr(source, image);
  for (const upgrade of [upgradeOmeZarr, upgradeOmeZarrBrowser]) {
    await assertRejects(
      () => upgrade(source, { output: locations[0], version: "0.6" }),
      Error,
      "Hugging Face locations are read-only",
    );
  }
  // Another HTTP URL keeps its own message.
  await assertRejects(
    () => toOmeZarr("https://example.com/image.ome.zarr", image),
    Error,
    "HTTP/HTTPS URLs are read-only",
  );
});

test("upgradeOmeZarr converts a Hub location into another store", async () => {
  const hub = hubWith(await imageStore(false));
  vi.stubGlobal("fetch", hub.fetch);
  try {
    for (const upgrade of [upgradeOmeZarr, upgradeOmeZarrBrowser]) {
      const output: MemoryStore = new Map();
      await upgrade(HF_URI, { output, version: "0.6" });
      const upgraded = await fromOmeZarr(output);
      assertEquals(upgraded.metadata.version, "0.6");
      assertEquals(await pixelsOf(upgraded), Array.from(PIXELS));
    }
    assertEquals(hub.sent("other"), []);
  } finally {
    vi.unstubAllGlobals();
  }

  // upgradeOmeZarr has no `hf` option: a store opened with a token stands in.
  const before = hub.calls.length;
  for (const upgrade of [upgradeOmeZarr, upgradeOmeZarrBrowser]) {
    const input = await createHfStore(HF_URI, {
      token: "hf_secret",
      fetch: hub.fetch,
    });
    const output: MemoryStore = new Map();
    await upgrade(input, { output, version: "0.6" });
    assertEquals(await pixelsOf(await fromOmeZarr(output)), Array.from(PIXELS));
  }
  const toHub = hub.calls.slice(before).filter((call) => call.kind !== "cdn");
  assert(toHub.length > 0);
  for (const call of toHub) {
    assertEquals(call.authorization, "Bearer hf_secret");
  }
});

test("the browser module exports the store", () => {
  for (const name of [
    "createHfStore",
    "isHfLocation",
    "parseHfLocation",
    "HfStore",
    "HfHubError",
    "HfRateLimitError",
  ] as const) {
    assertEquals(typeof browserModule[name], "function", name);
  }
});
