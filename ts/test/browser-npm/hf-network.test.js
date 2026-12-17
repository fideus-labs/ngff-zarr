// SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC
// SPDX-License-Identifier: MIT
//
// OME-Zarr stores on the Hugging Face Hub, read from a real browser over the
// network. Opt-in, since it depends on the Hub and on repositories this
// project does not all own:
//
//   NGFF_ZARR_NETWORK_TESTS=1 npm run test:browser
//
// With HF_TOKEN set as well, a read with the token is added. It reads
// NGFF_ZARR_HF_PRIVATE_STORE, an hf:// URI of a private OME-Zarr store the
// token may read, or without one the public store, to check where the token
// is sent.
import process from "node:process";

import { expect, test } from "@playwright/test";

const NETWORK = Boolean(process.env.NGFF_ZARR_NETWORK_TESTS);
const HF_TOKEN = process.env.HF_TOKEN;
const PRIVATE_STORE = process.env.NGFF_ZARR_HF_PRIVATE_STORE;

// A trace records request headers, the token among them: with a token, the
// tests of this file keep none. Playwright takes `trace` at the top level only.
if (HF_TOKEN) {
  test.use({ trace: "off" });
}

// A model repository, Xet-backed: OME-Zarr 0.5, unsharded, with RFC-4
// anatomical orientations.
const MOUSE_REPO = "fideus-labs/ome-zarr-rfc4-data";
const MOUSE_COMMIT = "149245eb33d875f9efe9403ee4d2002c060b7ad1";
const MOUSE_PATH = "ome-zarr/mouse_allen_quadruped.ome.zarr";
const MOUSE_URI = `hf://${MOUSE_REPO}@${MOUSE_COMMIT}/${MOUSE_PATH}`;
const MOUSE_ORIENTATIONS = {
  z: { type: "anatomical", value: "rostral-to-caudal" },
  y: { type: "anatomical", value: "dorsal-to-ventral" },
  x: { type: "anatomical", value: "right-to-left" },
};

// A third-party dataset whose store is the repository root, pinned to the
// commit `main` was at on 2026-12-17
// (https://huggingface.co/api/datasets/LuciexJune/ome-vip-dataset/refs).
// Level 0 is sharded.
const VIP_COMMIT = "cfd5a30eeb583b15d86cf2efbe643c753bc8b872";
const VIP_URI = `hf://datasets/LuciexJune/ome-vip-dataset@${VIP_COMMIT}`;

/**
 * Record every request the page sends from here on: the Hub's resolver and
 * API, the CDN it redirects to, and anything else. Await `requests.settled()`
 * before reading the headers: they are those `allHeaders()` reports, since
 * `headers()` may leave out security-related ones.
 */
function recordRequests(page) {
  const requests = [];
  const pending = [];
  page.on("request", (request) => {
    const url = new URL(request.url());
    const entry = {
      host: url.hostname,
      path: url.pathname,
      method: request.method(),
      // A request the browser made to follow a redirect, not one of ours.
      followed: request.redirectedFrom() !== null,
    };
    requests.push(entry);
    pending.push(
      request.allHeaders().then((headers) => {
        entry.range = headers.range;
        entry.authorization = headers.authorization;
      }),
    );
  });
  requests.settled = () => Promise.all(pending);
  return requests;
}

const toHub = (request) => request.host === "huggingface.co";
const toResolver = (request) =>
  toHub(request) &&
  request.method !== "OPTIONS" &&
  request.path.includes("/resolve/");

/** Read `input` in the page: its first image, whole, and how it was opened. */
function readImage(page, input, hf = {}) {
  return page.evaluate(
    async ({ input, hf }) => {
      try {
        const ngffZarr = await import("./ngff-zarr.bundle.js");
        const multiscales = await ngffZarr.fromOmeZarr(input, { hf });
        const image = multiscales.images[0];
        const pixels = await ngffZarr.zarrGet(image.data);
        let sum = 0;
        for (const value of pixels.data) {
          sum += value;
        }
        return {
          version: multiscales.metadata.version,
          shape: image.data.shape,
          dtype: image.data.dtype,
          orientations: image.axesOrientations,
          pixelsShape: pixels.shape,
          sum,
        };
      } catch (error) {
        return {
          error: `${error.name}: ${error.message}`,
          name: error.name,
          status: error.status,
        };
      }
    },
    { input, hf },
  );
}

test.describe("Hugging Face Hub network tests", () => {
  test.skip(
    !NETWORK,
    "Set NGFF_ZARR_NETWORK_TESTS=1 to read from the Hugging Face Hub.",
  );

  test.beforeEach(async ({ page }) => {
    await page.goto("/bundle-test");
    await page.waitForLoadState("networkidle");
  });

  test("reads a model repository from an hf:// URI", async ({ page }) => {
    const requests = recordRequests(page);
    const result = await readImage(page, MOUSE_URI);
    await requests.settled();

    expect(result.error).toBeUndefined();
    expect(result.version).toBe("0.5");
    expect(result.shape).toEqual([132, 80, 114]);
    expect(result.dtype).toBe("uint16");
    expect(result.orientations).toEqual(MOUSE_ORIENTATIONS);
    expect(result.pixelsShape).toEqual([132, 80, 114]);
    expect(result.sum).toBe(72148404);

    // A commit needs no lookup, the chunks come from the CDN, and nothing
    // carries a token.
    expect(requests.filter((r) => r.path.includes("/revision/"))).toEqual([]);
    expect(requests.some((r) => r.host.endsWith(".hf.co"))).toBeTruthy();
    expect(requests.filter((r) => r.authorization)).toEqual([]);
  });

  test("reads the same store from a pasted /tree/main/ URL", async ({
    page,
  }) => {
    const requests = recordRequests(page);
    const result = await readImage(
      page,
      `https://huggingface.co/${MOUSE_REPO}/tree/main/${MOUSE_PATH}`,
    );
    await requests.settled();

    expect(result.error).toBeUndefined();
    expect(result.shape).toEqual([132, 80, 114]);
    expect(result.dtype).toBe("uint16");
    expect(result.orientations).toEqual(MOUSE_ORIENTATIONS);
    expect(result.pixelsShape).toEqual([132, 80, 114]);

    // `main` is resolved to its commit once, and every file read at it.
    const lookups = requests.filter(
      (r) => r.path === `/api/models/${MOUSE_REPO}/revision/main`,
    );
    expect(lookups.filter((r) => r.method === "GET")).toHaveLength(1);
    const resolved = requests.filter(toResolver);
    expect(resolved.length).toBeGreaterThan(0);
    for (const request of resolved) {
      expect(request.path).toMatch(
        new RegExp(`^/${MOUSE_REPO}/resolve/[0-9a-f]{40}/${MOUSE_PATH}/`),
      );
    }
  });

  test("reads a region of a sharded dataset with one resolver call per shard", async ({
    page,
  }) => {
    const requests = recordRequests(page);
    const result = await page.evaluate(async (input) => {
      try {
        const ngffZarr = await import("./ngff-zarr.bundle.js");
        const multiscales = await ngffZarr.fromOmeZarr(input);
        const { data } = multiscales.images[0];
        const slice = (start, stop) => ({ start, stop, step: null });
        // Two planes of 100 x 100 that straddle chunk and shard borders.
        const region = await ngffZarr.zarrGet(data, [
          slice(1000, 1002),
          slice(1000, 1100),
          slice(1000, 1100),
        ]);
        return {
          shape: data.shape,
          dtype: data.dtype,
          regionShape: region.shape,
          first: Array.from(region.data.slice(0, 5)),
        };
      } catch (error) {
        return { error: `${error.name}: ${error.message}` };
      }
    }, VIP_URI);
    await requests.settled();

    expect(result.error).toBeUndefined();
    expect(result.shape).toEqual([1937, 2048, 2048]);
    expect(result.regionShape).toEqual([2, 100, 100]);
    expect(result.first).toEqual([625, 648, 647, 694, 638]);

    // Every shard file of level 0 that was touched: one resolver request,
    // whatever the number of reads of its index and inner chunks.
    const shardFile = /\/resolve\/[0-9a-f]{40}\/0\/c\/(\d+\/\d+\/\d+)$/;
    const resolverCalls = new Map();
    for (const request of requests.filter(toResolver)) {
      const shard = shardFile.exec(request.path)?.[1];
      if (shard !== undefined) {
        resolverCalls.set(shard, (resolverCalls.get(shard) ?? 0) + 1);
      }
    }
    expect([...resolverCalls.keys()].sort()).toEqual([
      "13/3/3",
      "13/3/4",
      "13/4/3",
      "13/4/4",
    ]);
    for (const [shard, count] of resolverCalls) {
      expect(count, `resolver requests for shard ${shard}`).toBe(1);
    }
    // The index of each shard and its inner chunks were ranges of the signed
    // URL, sent straight to the CDN: four indexes and eight inner chunks.
    const fromCdn = requests.filter(
      (r) =>
        r.host.endsWith(".hf.co") &&
        r.method === "GET" &&
        r.range &&
        !r.followed,
    );
    expect(fromCdn.length).toBeGreaterThanOrEqual(12);
  });

  test("refuses a revision that does not exist with a typed error", async ({
    page,
  }) => {
    const result = await readImage(
      page,
      `hf://${MOUSE_REPO}@no-such-revision/${MOUSE_PATH}`,
    );
    expect(result.name).toBe("HfHubError");
    expect(result.status).toBe(404);
    expect(result.error).toContain("revision not found");
  });

  test("reads a file of a public bucket through the store", async ({
    page,
  }) => {
    // No OME-Zarr store in a public bucket is known, so this reads the first
    // and the last bytes of a PNG as a Zarr read would: a range through the
    // resolver, then a HEAD and a range with the signed URL, in the browser.
    const result = await page.evaluate(async () => {
      try {
        const ngffZarr = await import("./ngff-zarr.bundle.js");
        const store = await ngffZarr.createHfStore(
          "hf://buckets/huggingface/training-swarms-blog-assets/part-1",
        );
        const key = "/expected-scaling.png";
        const head = await store.getRange(key, { offset: 0, length: 8 });
        const tail = await store.getRange(key, { suffixLength: 8 });
        return {
          commit: store.hfCommit ?? null,
          head: Array.from(head),
          tail: Array.from(tail),
          missing: (await store.get("/no-such-file.png")) === undefined,
        };
      } catch (error) {
        return { error: `${error.name}: ${error.message}` };
      }
    });

    expect(result.error).toBeUndefined();
    // A bucket has no revision to pin.
    expect(result.commit).toBeNull();
    // The PNG signature, and the IEND chunk every PNG ends with.
    expect(result.head).toEqual([
      0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a,
    ]);
    expect(result.tail).toEqual([
      0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
    ]);
    expect(result.missing).toBeTruthy();
  });

  test("sends the token to the Hub only", async ({ page }) => {
    test.skip(!HF_TOKEN, "Set HF_TOKEN to read with a token.");
    const input = PRIVATE_STORE ?? MOUSE_URI;

    if (PRIVATE_STORE) {
      // Without the token the repository is refused, not read as empty.
      const refused = await readImage(page, input);
      expect(refused.name).toBe("HfHubError");
      expect(refused.status).toBe(401);
    }

    const requests = recordRequests(page);
    const result = await readImage(page, input, { token: HF_TOKEN });
    await requests.settled();
    expect(result.error).toBeUndefined();
    expect(result.pixelsShape).toEqual(result.shape);

    const resolved = requests.filter(toResolver);
    expect(resolved.length).toBeGreaterThan(0);
    // Compared without printing the token, should an assertion fail.
    for (const request of resolved) {
      expect(request.authorization === `Bearer ${HF_TOKEN}`).toBe(true);
    }
    // Not to the CDN, even where the browser followed a redirect there. The
    // public store is kept in Xet, so its chunks come from the CDN; a private
    // store given here may keep every file in git, served by the Hub alone.
    const elsewhere = requests.filter((r) => !toHub(r));
    if (!PRIVATE_STORE) {
      expect(elsewhere.some((r) => r.host.endsWith(".hf.co"))).toBeTruthy();
    }
    expect(elsewhere.filter((r) => r.authorization).map((r) => r.host)).toEqual(
      [],
    );
  });
});
