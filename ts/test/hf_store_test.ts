// SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC
// SPDX-License-Identifier: MIT
/**
 * The Hugging Face store on its own: reading locations, and the `fetch`
 * handler of `createHfStore` against a stand-in for the Hub and its CDN
 * (`_hf_hub.ts`). Reads through `fromOmeZarr` are in hf_read_test.ts.
 */
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";

import { test, vi } from "vite-plus/test";
import {
  assert,
  assertEquals,
  assertFalse,
  assertInstanceOf,
  assertRejects,
  assertStringIncludes,
  assertThrows,
} from "./_assert.ts";
import * as zarr from "zarrita";

import {
  createHfStore,
  HfHubError,
  type HfLocation,
  HfRateLimitError,
  type HfStore,
  type HfStoreOptions,
  isHfLocation,
  parseHfLocation,
} from "../src/io/hf_store.ts";
import {
  CDN,
  COMMIT,
  ENDPOINT,
  FakeHub,
  type HubCall,
  hubResponse,
} from "./_hf_hub.ts";

const CHUNK = Uint8Array.from({ length: 100 }, (_, i) => i);
const RESOLVE = `${ENDPOINT}/datasets/org/repo/resolve/${COMMIT}`;

/** A Hub with a metadata file kept in git and a chunk kept in Xet. */
function hubWithChunk(): FakeHub {
  return new FakeHub({
    files: new Map([
      ["/zarr.json", new TextEncoder().encode("{}")],
      ["/c/0", CHUNK],
    ]),
  });
}

function open(hub: FakeHub, options: HfStoreOptions = {}): Promise<HfStore> {
  return createHfStore("hf://datasets/org/repo", {
    fetch: hub.fetch,
    ...options,
  });
}

/** A resolver answer that stands in for the Hub's, for the calls it is given. */
function answer(
  hub: FakeHub,
  status: number,
  headers: Record<string, string> = {},
  when: (call: HubCall) => boolean = (call) => call.kind === "resolver",
): void {
  hub.intercept = (call) =>
    when(call) ? hubResponse(status, { url: call.url, headers }) : undefined;
}

/** The outcome of `promise`, so a rejection under fake timers is handled. */
function settled<T>(promise: Promise<T>): Promise<T | Error> {
  return promise.then(
    (value) => value,
    (error: Error) => error,
  );
}

// ---------------------------------------------------------------------------
// Locations
// ---------------------------------------------------------------------------

test("parseHfLocation reads hf:// URIs", () => {
  const model = { repoType: "model", repoId: "my-org/my-model" } as const;
  const dataset = {
    repoType: "dataset",
    repoId: "my-org/my-dataset",
  } as const;
  const bucket = { repoType: "bucket", repoId: "my-org/my-bucket" } as const;
  const cases: [string, HfLocation][] = [
    ["hf://my-org/my-model", { ...model, path: "" }],
    ["hf://models/my-org/my-model", { ...model, path: "" }],
    [
      "hf://models/my-org/my-model/config.json",
      { ...model, path: "config.json" },
    ],
    [
      "hf://models/my-org/my-model@v1.0/config.json",
      { ...model, revision: "v1.0", path: "config.json" },
    ],
    ["hf://datasets/my-org/my-dataset", { ...dataset, path: "" }],
    [
      "hf://datasets/my-org/my-dataset@dev/images/a.ome.zarr",
      { ...dataset, revision: "dev", path: "images/a.ome.zarr" },
    ],
    // A trailing slash names the same folder.
    [
      "hf://datasets/my-org/my-dataset@dev/images/a.ome.zarr/",
      { ...dataset, revision: "dev", path: "images/a.ome.zarr" },
    ],
    ["hf://datasets/my-org/my-dataset//", { ...dataset, path: "" }],
    ["hf://buckets/my-org/my-bucket/", { ...bucket, path: "" }],
    [
      "hf://spaces/my-user/my-space@main",
      {
        repoType: "space",
        repoId: "my-user/my-space",
        revision: "main",
        path: "",
      },
    ],
    // Special refs hold a `/` and are read whole.
    [
      "hf://datasets/my-org/my-dataset@refs/pr/10/a.zarr",
      { ...dataset, revision: "refs/pr/10", path: "a.zarr" },
    ],
    [
      "hf://datasets/my-org/my-dataset@refs/convert/parquet/a.parquet",
      { ...dataset, revision: "refs/convert/parquet", path: "a.parquet" },
    ],
    [
      "hf://my-org/my-model@refs/pr/3",
      { ...model, revision: "refs/pr/3", path: "" },
    ],
    // Any other revision with a `/` is URL-encoded, and decoded here.
    [
      "hf://datasets/my-org/my-dataset@refs%2Fpr%2F10/a.zarr",
      { ...dataset, revision: "refs/pr/10", path: "a.zarr" },
    ],
    [
      "hf://my-org/my-model@feature%2Ffoo/config.json",
      { ...model, revision: "feature/foo", path: "config.json" },
    ],
    ["hf://buckets/my-org/my-bucket", { ...bucket, path: "" }],
    [
      "hf://buckets/my-org/my-bucket/sub/folder",
      { ...bucket, path: "sub/folder" },
    ],
    // An `@` after the id is part of a file name.
    [
      "hf://buckets/my-org/my-bucket/file@1.txt",
      { ...bucket, path: "file@1.txt" },
    ],
    [
      "hf://models/my-org/my-model/sub/data@v2.bin",
      { ...model, path: "sub/data@v2.bin" },
    ],
    [
      "hf://models/my-org/my-model@main/file@1.txt",
      { ...model, revision: "main", path: "file@1.txt" },
    ],
    ["hf://a/b/c@v1", { repoType: "model", repoId: "a/b", path: "c@v1" }],
  ];
  for (const [input, expected] of cases) {
    assertEquals(parseHfLocation(input), expected, input);
  }
});

test("parseHfLocation reads pasted URLs of the Hub", () => {
  const model = { repoType: "model", repoId: "my-org/my-model" } as const;
  const dataset = {
    repoType: "dataset",
    repoId: "my-org/my-dataset",
  } as const;
  const bucket = { repoType: "bucket", repoId: "my-org/my-bucket" } as const;
  const hub = "https://huggingface.co";
  const cases: [string, HfLocation][] = [
    // Repository pages name no revision.
    [`${hub}/my-org/my-model`, { ...model, path: "" }],
    [`${hub}/models/my-org/my-model`, { ...model, path: "" }],
    [`${hub}/datasets/my-org/my-dataset`, { ...dataset, path: "" }],
    [
      `${hub}/spaces/my-user/my-space`,
      { repoType: "space", repoId: "my-user/my-space", path: "" },
    ],
    [`http://huggingface.co/my-org/my-model/`, { ...model, path: "" }],
    // tree, blob, raw, resolve and blame all name `<revision>/<path>`.
    [
      `${hub}/my-org/my-model/tree/main`,
      { ...model, revision: "main", path: "" },
    ],
    [
      `${hub}/datasets/my-org/my-dataset/tree/main/images/a.ome.zarr`,
      { ...dataset, revision: "main", path: "images/a.ome.zarr" },
    ],
    [
      `${hub}/datasets/my-org/my-dataset/blob/v1/a.ome.zarr/zarr.json`,
      { ...dataset, revision: "v1", path: "a.ome.zarr/zarr.json" },
    ],
    [
      `${hub}/my-org/my-model/raw/main/config.json`,
      { ...model, revision: "main", path: "config.json" },
    ],
    [
      `${hub}/my-org/my-model/resolve/v1.0/a.ome.zarr`,
      { ...model, revision: "v1.0", path: "a.ome.zarr" },
    ],
    [
      `${hub}/my-org/my-model/blame/main/config.json`,
      { ...model, revision: "main", path: "config.json" },
    ],
    [
      `${hub}/datasets/my-org/my-dataset/tree/refs%2Fpr%2F1/a.zarr`,
      { ...dataset, revision: "refs/pr/1", path: "a.zarr" },
    ],
    [
      `${hub}/datasets/my-org/my-dataset/resolve/refs/pr/1/a.zarr`,
      { ...dataset, revision: "refs/pr/1", path: "a.zarr" },
    ],
    [
      `${hub}/my-org/my-model/tree/feature%2Ffoo/a.zarr`,
      { ...model, revision: "feature/foo", path: "a.zarr" },
    ],
    // A browser encodes a space; the path is decoded.
    [
      `${hub}/my-org/my-model/blob/main/my%20image.zarr`,
      { ...model, revision: "main", path: "my image.zarr" },
    ],
    // Each segment is decoded once: the revision too, whole.
    [
      `${hub}/my-org/my-model/tree/v1%25beta/a.zarr`,
      { ...model, revision: "v1%beta", path: "a.zarr" },
    ],
    [
      `${hub}/my-org/my-model/tree/a%2520b/a.zarr`,
      { ...model, revision: "a%20b", path: "a.zarr" },
    ],
    [
      `${hub}/my-org/my-model/tree/refs%2Fpr%2F1%2Fx/a.zarr`,
      { ...model, revision: "refs/pr/1/x", path: "a.zarr" },
    ],
    // A `/` encoded in the path is a step, as the Hub reads it.
    [
      `${hub}/my-org/my-model/resolve/main/a.zarr%2Fzarr.json`,
      { ...model, revision: "main", path: "a.zarr/zarr.json" },
    ],
    [
      `${hub}/my-org/my-model/resolve/main/50%25.zarr`,
      { ...model, revision: "main", path: "50%.zarr" },
    ],
    // The query and the fragment are dropped.
    [
      `${hub}/datasets/my-org/my-dataset/blob/main/a.zarr?download=true#L10`,
      { ...dataset, revision: "main", path: "a.zarr" },
    ],
    // A bucket has no revision: the route is followed by the path.
    [`${hub}/buckets/my-org/my-bucket`, { ...bucket, path: "" }],
    [
      `${hub}/buckets/my-org/my-bucket/resolve/sub/a.zarr`,
      { ...bucket, path: "sub/a.zarr" },
    ],
    [
      `${hub}/buckets/my-org/my-bucket/tree/sub/dir`,
      { ...bucket, path: "sub/dir" },
    ],
    [
      `${hub}/buckets/my-org/my-bucket/resolve/sub%2Fa%20b.zarr`,
      { ...bucket, path: "sub/a b.zarr" },
    ],
  ];
  for (const [input, expected] of cases) {
    assertEquals(parseHfLocation(input), expected, input);
  }
});

test("parseHfLocation reads URLs of a configured endpoint", () => {
  const expected: HfLocation = {
    repoType: "dataset",
    repoId: "a/b",
    revision: "main",
    path: "x.zarr",
  };
  assertEquals(
    parseHfLocation("https://hub.example.com/datasets/a/b/tree/main/x.zarr", {
      endpoint: "https://hub.example.com",
    }),
    expected,
  );
  // A path prefix of the endpoint is not part of the location.
  assertEquals(
    parseHfLocation("http://localhost:8080/hf/datasets/a/b/tree/main/x.zarr", {
      endpoint: "http://localhost:8080/hf",
    }),
    expected,
  );
  // huggingface.co stays a Hub host beside the endpoint.
  assertEquals(
    parseHfLocation("https://huggingface.co/datasets/a/b/tree/main/x.zarr", {
      endpoint: "https://hub.example.com",
    }),
    expected,
  );
  assertThrows(
    () => parseHfLocation("https://hub.example.com/datasets/a/b"),
    Error,
    "Invalid Hugging Face location",
  );
  // Nor is a URL beside the endpoint's path prefix, on its host.
  assertThrows(
    () =>
      parseHfLocation("http://localhost:8080/datasets/a/b/tree/main/x.zarr", {
        endpoint: "http://localhost:8080/hf",
      }),
    Error,
    "or a URL of the Hub",
  );
});

test("parseHfLocation refuses what is not a location", () => {
  const cases: [string, string][] = [
    // Neither an hf:// URI nor a URL of the Hub.
    ["my-org/my-model", "expected hf://"],
    ["./local/path", "expected hf://"],
    ["hf:/gpt2", "expected hf://"],
    ["huggingface.co/my-org/my-model", "expected hf://"],
    ["https://example.com/my-org/my-model", "expected hf://"],
    ["https://huggingface.co.evil.com/my-org/my-model", "expected hf://"],
    // A type alone.
    ["hf://", "no <namespace>/<name>"],
    ["hf://datasets", "no <namespace>/<name>"],
    ["hf://datasets/", "no <namespace>/<name>"],
    ["hf://buckets", "no <namespace>/<name>"],
    ["hf://buckets/", "no <namespace>/<name>"],
    // An empty segment before <namespace>/<name>, which would otherwise make
    // the type (or a refused prefix) the namespace of a model.
    ...[
      "hf:///",
      "hf:///org/repo",
      "hf:///datasets/org/repo",
      "hf:///buckets/org/b/file",
      "hf:///kernels/org/k",
      "hf:///dataset/org/repo",
      "hf:///papers/2502.16161",
      "hf://datasets//org/repo",
      "hf://buckets//org/b",
      "hf://models///org/m",
    ].map((input): [string, string] => [
      input,
      "an empty segment comes before <namespace>/<name>",
    ]),
    // An empty segment in a pasted URL, refused as in the URI.
    ...[
      "https://huggingface.co/datasets/org/repo/tree/main/images//a.zarr",
      "https://huggingface.co/datasets//org/repo",
      "https://huggingface.co//org/repo",
      "https://huggingface.co/org//repo/resolve/main/a.zarr",
      "https://huggingface.co/buckets/org/b/resolve//a.zarr",
    ].map((input): [string, string] => [input, "has an empty segment"]),
    // Singular types.
    ["hf://dataset/org/m", "plural: 'datasets/'"],
    ["hf://model/org/m", "plural: 'models/'"],
    ["hf://space/user/s", "plural: 'spaces/'"],
    ["hf://bucket/org/b", "plural: 'buckets/'"],
    // Repositories without a namespace.
    ["hf://gpt2", "without a namespace"],
    ["hf://models/gpt2", "without a namespace"],
    ["hf://datasets/squad", "without a namespace"],
    ["hf://gpt2@v1/config.json", "without a namespace"],
    ["hf://@v1/file", "not a <namespace>/<name> repository id"],
    // Buckets: always <namespace>/<name>, never a revision.
    ["hf://buckets/single-segment", "a bucket is named"],
    ["hf://buckets/org/b@v1", "a bucket takes no revision"],
    ["hf://buckets/org/b@v1/path", "a bucket takes no revision"],
    // Path steps, which would leave the bucket's route.
    ["hf://buckets/../..", "'../..' is not a <namespace>/<name> bucket id"],
    ["hf://buckets/org/..", "'org/..' is not a <namespace>/<name> bucket id"],
    ["hf://buckets/./b/x", "'./b' is not a <namespace>/<name> bucket id"],
    // An empty revision.
    ["hf://org/m@", "revision after '@' is empty"],
    ["hf://datasets/foo/bar@/x", "revision after '@' is empty"],
    ["hf://org/m@100%/x", "not URL-encoded"],
    // Ids the Hub does not allow; a mount is not a location.
    ["hf://datasets/foo/.invalid", "not a <namespace>/<name> repository id"],
    ["hf://models/foo--bar/baz", "not a <namespace>/<name> repository id"],
    ["hf://org/m.git", "not a <namespace>/<name> repository id"],
    ["hf://org/m:/", "not a <namespace>/<name> repository id"],
    ["hf://my-org/my-model:/data", "not a <namespace>/<name> repository id"],
    // Paths with an empty or a dot segment.
    ["hf://models/org/m//sub", "empty, '.' or '..' segment"],
    ["hf://buckets/org/b//sub", "empty, '.' or '..' segment"],
    ["hf://models/org/m@main//file.txt", "empty, '.' or '..' segment"],
    ["hf://datasets/foo/bar@refs/pr/10//a.zarr", "empty, '.' or '..' segment"],
    ["hf://org/m@main/../other", "empty, '.' or '..' segment"],
    // Routes of the Hub that are no repository, and kernels.
    ["hf://papers/2502.16161/paper.md", "'papers/' is not a repository"],
    ["hf://collections/my-org/my-collection", "'collections/' is not"],
    ["hf://docs/huggingface_hub/index", "'docs/' is not"],
    ["hf://kernels/my-org/my-kernel", "kernel repositories are not supported"],
    // URLs that name no file or folder.
    ["https://huggingface.co", "names no <namespace>/<name>"],
    ["https://huggingface.co/", "names no <namespace>/<name>"],
    ["https://huggingface.co/gpt2", "names no <namespace>/<name>"],
    ["https://huggingface.co/datasets", "names no <namespace>/<name>"],
    [
      "https://huggingface.co/my-org/my-model/commit/abc123",
      "'/commit/' route",
    ],
    [
      "https://huggingface.co/my-org/my-model/commits/main",
      "'/commits/' route",
    ],
    [
      "https://huggingface.co/my-org/my-model/discussions",
      "'/discussions/' route",
    ],
    ["https://huggingface.co/my-org/my-model/settings", "'/settings/' route"],
    [
      "https://huggingface.co/datasets/squad/blob/main/a.json",
      "'/main/' route",
    ],
    ["https://huggingface.co/buckets/my-org/b/settings", "'/settings/' route"],
    ["https://huggingface.co/buckets/my-org/b/blob/a.zarr", "'/blob/' route"],
    // An `@` in the id, which the URI would read as the start of a revision.
    [
      "https://huggingface.co/datasets/org/repo@v1/resolve/main/img.zarr",
      "'org/repo@v1' is not a <namespace>/<name> repository or bucket id",
    ],
    [
      "https://huggingface.co/datasets/org/repo@main",
      "'org/repo@main' is not a <namespace>/<name> repository or bucket id",
    ],
    [
      "https://huggingface.co/org@x/repo/tree/main/a.zarr",
      "'org@x/repo' is not a <namespace>/<name> repository or bucket id",
    ],
    [
      "https://huggingface.co/buckets/org/b@x/resolve/a.zarr",
      "'org/b@x' is not a <namespace>/<name> repository or bucket id",
    ],
    ["https://huggingface.co/papers/2502.16161", "'papers/' is not"],
    ["https://huggingface.co/collections/my-org/slug", "'collections/' is not"],
  ];
  for (const [input, reason] of cases) {
    const error = assertThrows(
      () => parseHfLocation(input),
      Error,
      reason,
      input,
    );
    assertStringIncludes(
      error.message,
      `Invalid Hugging Face location '${input}'`,
    );
  }
});

test("an endpoint that is not an http(s) URL is refused before any request", async () => {
  const hub = hubWithChunk();
  // Not a URL, and a URL of the scheme `localhost:`.
  for (const endpoint of ["hub.example.com", "localhost:8080", "ftp://hub"]) {
    const message = `Invalid Hugging Face endpoint '${endpoint}': expected an http(s) URL.`;
    assertThrows(
      () => isHfLocation("https://example.com/a.zarr", { endpoint }),
      Error,
      message,
    );
    assertThrows(
      () => parseHfLocation(`${ENDPOINT}/org/repo`, { endpoint }),
      Error,
      message,
    );
    await assertRejects(
      () => createHfStore("hf://org/repo", { endpoint, fetch: hub.fetch }),
      Error,
      message,
    );
  }
  assertEquals(hub.calls, []);
});

test("isHfLocation detects hf:// URIs and URLs of the Hub", () => {
  assert(isHfLocation("hf://datasets/org/repo@main/a.zarr"));
  assert(isHfLocation("https://huggingface.co/org/repo/tree/main/a.zarr"));
  assert(isHfLocation("https://huggingface.co/org/repo/resolve/main/a.zarr"));
  // A URL of the Hub is one even when parseHfLocation will refuse it.
  assert(isHfLocation("https://huggingface.co/org/repo/settings"));
  assert(
    isHfLocation("https://hub.example.com/org/repo", {
      endpoint: "https://hub.example.com",
    }),
  );
  assertFalse(isHfLocation("https://hub.example.com/org/repo"));
  // An endpoint below a path prefix claims only the URLs below it: its host
  // may serve other things beside it.
  const endpoint = "http://localhost:8080/hf/";
  assert(isHfLocation("http://localhost:8080/hf/org/repo", { endpoint }));
  assert(isHfLocation("http://localhost:8080/hf", { endpoint }));
  assert(isHfLocation("https://huggingface.co/org/repo", { endpoint }));
  assertFalse(
    isHfLocation("http://localhost:8080/other-app/data.ome.zarr", { endpoint }),
  );
  assertFalse(isHfLocation("http://localhost:8080/hfx/org/repo", { endpoint }));
  assertFalse(isHfLocation("http://localhost:8080/", { endpoint }));
  assertFalse(isHfLocation("https://example.com/data.ome.zarr"));
  assertFalse(isHfLocation("https://huggingface.co.evil.com/org/repo"));
  assertFalse(isHfLocation("huggingface.co/org/repo"));
  assertFalse(isHfLocation("/data/image.ome.zarr"));
  assertFalse(isHfLocation("image.ome.zarr"));
  assertFalse(isHfLocation(new Map()));
  assertFalse(isHfLocation(undefined));
});

// ---------------------------------------------------------------------------
// The resolve URL and the pinned commit
// ---------------------------------------------------------------------------

test("the revision is pinned with one call to the revision API", async () => {
  const hub = hubWithChunk();
  const store = await open(hub, { token: "hf_secret" });

  assertInstanceOf(store, zarr.FetchStore);
  assertEquals(store.hfCommit, COMMIT);
  assertEquals(store.hfLocation, {
    repoType: "dataset",
    repoId: "org/repo",
    revision: "main",
    path: "",
  });
  assertEquals(String(store), "hf://datasets/org/repo@main");
  // Every URL is built with the commit, not with the branch.
  assertEquals(store.url, RESOLVE);
  assertEquals(hub.calls, [
    {
      url: `${ENDPOINT}/api/datasets/org/repo/revision/main?expand%5B%5D=sha`,
      kind: "api",
      method: "GET",
      range: null,
      authorization: "Bearer hf_secret",
      credentials: "omit",
    },
  ]);

  assertEquals(await store.get("/c/0"), CHUNK);
  await store.get("/zarr.json");
  assertEquals(hub.sent("api").length, 1);
  assertEquals(
    hub.sent("resolver").map((call) => call.url),
    [`${RESOLVE}/c/0`, `${RESOLVE}/zarr.json`],
  );
});

test("a commit, a bucket and pinRevision: false need no revision API", async () => {
  const hub = hubWithChunk();

  const atCommit = await createHfStore(`hf://datasets/org/repo@${COMMIT}`, {
    fetch: hub.fetch,
  });
  assertEquals(atCommit.hfCommit, COMMIT);
  assertEquals(atCommit.url, RESOLVE);

  const unpinned = await open(hub, { pinRevision: false });
  assertEquals(unpinned.hfCommit, undefined);
  assertEquals(unpinned.url, `${ENDPOINT}/datasets/org/repo/resolve/main`);
  assertEquals(await unpinned.get("/c/0"), CHUNK);

  const bucketHub = new FakeHub({
    repo: "buckets/org/bucket",
    files: new Map([["/images/a.zarr/c/0", CHUNK]]),
  });
  const bucket = await createHfStore("hf://buckets/org/bucket/images/a.zarr", {
    fetch: bucketHub.fetch,
  });
  assertEquals(bucket.hfCommit, undefined);
  assertEquals(
    bucket.url,
    `${ENDPOINT}/buckets/org/bucket/resolve/images/a.zarr`,
  );
  assertEquals(String(bucket), "hf://buckets/org/bucket/images/a.zarr");
  assertEquals(await bucket.get("/c/0"), CHUNK);
  assertEquals(await bucket.get("/c/1"), undefined);

  assertEquals(hub.sent("api"), []);
  assertEquals(bucketHub.sent("api"), []);
  await assertRejects(
    () =>
      createHfStore("hf://buckets/org/bucket", {
        fetch: bucketHub.fetch,
        revision: "main",
      }),
    Error,
    "a bucket takes no revision",
  );
});

test("the revision and the path are percent-encoded segment by segment", async () => {
  const hub = new FakeHub({
    repo: "models/org/repo",
    revisions: ["refs/pr/7", "feature/x"],
    files: new Map([["/my images/a b.zarr/c/0", CHUNK]]),
  });

  const store = await createHfStore(
    "hf://org/repo@refs/pr/7/my images/a b.zarr",
    { fetch: hub.fetch, pinRevision: false },
  );
  assertEquals(
    store.url,
    `${ENDPOINT}/org/repo/resolve/refs%2Fpr%2F7/my%20images/a%20b.zarr`,
  );
  assertEquals(await store.get("/c/0"), CHUNK);
  // Again, with the signed URL the first read got.
  assertEquals(await store.get("/c/0"), CHUNK);
  assertEquals(hub.sent("resolver").length, 1);
  assertEquals(hub.sent("cdn").length, 1);

  // The option overrides the revision of the location, and is encoded whole
  // for the revision API too.
  const pinned = await createHfStore("hf://org/repo@refs/pr/7", {
    fetch: hub.fetch,
    revision: "feature/x",
  });
  assertEquals(pinned.hfLocation.revision, "feature/x");
  assertEquals(String(pinned), "hf://models/org/repo@feature%2Fx");
  assertEquals(
    hub.sent("api").map((call) => call.url),
    [`${ENDPOINT}/api/models/org/repo/revision/feature%2Fx?expand%5B%5D=sha`],
  );
  assertEquals(pinned.url, `${ENDPOINT}/org/repo/resolve/${COMMIT}`);
});

test("the store reads as an hf:// URI that names the same location", async () => {
  const hub = new FakeHub({ repo: "models/org/repo" });
  for (const [input, uri] of [
    ["hf://org/repo@refs/pr/3/a.zarr", "hf://models/org/repo@refs/pr/3/a.zarr"],
    // Only the start of it is a special ref: it is encoded whole.
    [
      "hf://org/repo@refs%2Fpr%2F3%2Fextra/a.zarr",
      "hf://models/org/repo@refs%2Fpr%2F3%2Fextra/a.zarr",
    ],
    [
      "hf://org/repo@refs%2Fconvert%2Fparquet%2Fx",
      "hf://models/org/repo@refs%2Fconvert%2Fparquet%2Fx",
    ],
    ["hf://org/repo@v1%25beta", "hf://models/org/repo@v1%25beta"],
  ]) {
    const store = await createHfStore(input, {
      fetch: hub.fetch,
      pinRevision: false,
    });
    assertEquals(String(store), uri, input);
    assertEquals(parseHfLocation(uri), store.hfLocation, input);
  }
});

test("'.' and '..' are refused as revisions, not read as path steps", async () => {
  const hub = hubWithChunk();
  for (const [input, options] of [
    ["hf://datasets/org/repo@../c", {}],
    ["hf://datasets/org/repo@%2E%2E/c", {}],
    ["hf://datasets/org/repo@./c", {}],
    ["hf://datasets/org/repo/c", { revision: ".." }],
  ] as const) {
    await assertRejects(
      () => createHfStore(input, { fetch: hub.fetch, ...options }),
      Error,
      "'.' and '..' are not revisions",
    );
  }
  // An empty revision option is refused as an empty `@` is: its segment
  // would be left out, and the store would hold every revision below it.
  for (const pinRevision of [true, false]) {
    await assertRejects(
      () =>
        createHfStore("hf://datasets/org/repo", {
          fetch: hub.fetch,
          revision: "",
          pinRevision,
        }),
      Error,
      "the revision is empty",
    );
  }
  assertEquals(hub.calls, []);
});

test("a pasted URL and its resolve form open the same store", async () => {
  const hub = hubWithChunk();
  for (const route of ["tree", "blob", "raw", "resolve"]) {
    const store = await createHfStore(
      `${ENDPOINT}/datasets/org/repo/${route}/main/c`,
      { fetch: hub.fetch },
    );
    assertEquals(store.url, `${RESOLVE}/c`, route);
    assertEquals(await store.get("/0"), CHUNK, route);
  }
});

test("a custom endpoint is read from, with its path prefix", async () => {
  const calls: string[] = [];
  const store = await createHfStore("hf://datasets/org/repo@main/a.zarr", {
    endpoint: "http://localhost:8080/hf/",
    token: "hf_secret",
    fetch: (input, init) => {
      calls.push(String(input));
      assertEquals(
        new Headers(init?.headers).get("Authorization"),
        "Bearer hf_secret",
      );
      return Promise.resolve(
        hubResponse(200, { url: String(input), body: `{"sha":"${COMMIT}"}` }),
      );
    },
  });
  assertEquals(calls, [
    "http://localhost:8080/hf/api/datasets/org/repo/revision/main?expand%5B%5D=sha",
  ]);
  assertEquals(
    store.url,
    `http://localhost:8080/hf/datasets/org/repo/resolve/${COMMIT}/a.zarr`,
  );
});

test("the revision API's refusal throws, its failure reads unpinned", async () => {
  const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
  try {
    // 404: the revision does not exist.
    const hub = hubWithChunk();
    const missing = await assertRejects(
      () => open(hub, { revision: "nope" }),
      HfHubError,
      "revision not found",
    );
    assertEquals(missing.status, 404);
    assertEquals(missing.code, "RevisionNotFound");
    assertStringIncludes(missing.url, "/api/datasets/org/repo/revision/nope");
    // `/resolve/feature/foo/…` names the branch `feature`, for the Hub too.
    assertStringIncludes(missing.message, "write a '/' in its name as '%2F'");

    // 401 and 403: private, gated, or no such repository.
    for (const status of [401, 403]) {
      answer(hub, status, {}, (call) => call.kind === "api");
      const refused = await assertRejects(() => open(hub), HfHubError);
      assertEquals(refused.status, status);
    }
    assertEquals(warn.mock.calls.length, 0);

    // 429, 5xx and a network failure: warn, and read the branch as it moves.
    for (const failure of [429, 503, "offline"] as const) {
      let ignored: Response | undefined;
      hub.intercept = (call) => {
        if (call.kind !== "api") return undefined;
        if (failure === "offline") throw new TypeError("fetch failed");
        ignored = hubResponse(failure, { url: call.url, body: "busy" });
        return ignored;
      };
      const store = await open(hub);
      // Its body is released, not left to hold the connection.
      assertEquals(ignored?.bodyUsed ?? true, true, String(failure));
      assertEquals(store.hfCommit, undefined);
      assertEquals(store.url, `${ENDPOINT}/datasets/org/repo/resolve/main`);
      assertEquals(await store.get("/c/0"), CHUNK);
    }
    assertEquals(warn.mock.calls.length, 3);
    assertStringIncludes(String(warn.mock.calls[0][0]), "reading it unpinned");
    assertStringIncludes(String(warn.mock.calls[0][0]), "answered 429");
    assertStringIncludes(String(warn.mock.calls[2][0]), "fetch failed");
  } finally {
    warn.mockRestore();
  }
});

// ---------------------------------------------------------------------------
// The token
// ---------------------------------------------------------------------------

test("the token is sent to the endpoint only, and no cookies anywhere", async () => {
  const hub = hubWithChunk();
  let asked = 0;
  const store = await open(hub, {
    token: () => {
      asked++;
      return Promise.resolve("hf_secret");
    },
  });

  // Through the resolver, then with the signed URL, then a file kept in git.
  assertEquals(
    await store.getRange("/c/0", { offset: 0, length: 4 }),
    CHUNK.slice(0, 4),
  );
  assertEquals(
    await store.getRange("/c/0", { suffixLength: 4 }),
    CHUNK.slice(96),
  );
  // A caller's own Authorization header does not reach the CDN either.
  await store.get("/c/0", { headers: { Authorization: "Bearer leaked" } });
  await store.get("/zarr.json");

  assert(hub.sent("cdn").length >= 3);
  for (const call of hub.calls) {
    assertEquals(call.credentials, "omit", call.url);
    assertEquals(
      call.authorization,
      call.kind === "cdn" ? null : "Bearer hf_secret",
      call.url,
    );
    assertEquals(
      new URL(call.url).origin,
      call.kind === "cdn" ? CDN : ENDPOINT,
    );
  }
  // Asked for every request to the Hub, so a refreshed token is picked up.
  assertEquals(asked, hub.sent("api").length + hub.sent("resolver").length);
});

/** Listen on a free port of 127.0.0.1; the server's origin. */
async function listen(server: Server): Promise<string> {
  await new Promise<void>((resolve, reject) => {
    server.once("error", reject);
    server.listen(0, "127.0.0.1", () => {
      server.off("error", reject);
      resolve();
    });
  });
  return `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
}

test("the global fetch leaves the token behind on the redirect to the CDN", async () => {
  // The Hub and its CDN as two origins, read with Node's own `fetch`, which
  // follows the resolver's redirect itself: the store never sees that hop.
  const seen: [string, string, string | null][] = [];
  const cdn = createServer((request, response) => {
    seen.push(["cdn", request.method!, request.headers.authorization ?? null]);
    const [, start, end] = /^bytes=(\d+)-(\d+)$/.exec(
      request.headers.range ?? "",
    ) ?? [undefined, "0", String(CHUNK.length - 1)];
    const body = CHUNK.slice(Number(start), Number(end) + 1);
    response.writeHead(request.headers.range ? 206 : 200, {
      "Content-Length": body.length,
    });
    response.end(request.method === "HEAD" ? undefined : body);
  });
  let cdnOrigin = "";
  const hub = createServer((request, response) => {
    seen.push(["hub", request.method!, request.headers.authorization ?? null]);
    response.writeHead(302, {
      Location: `${cdnOrigin}/xet/c/0?Expires=${Math.floor(Date.now() / 1000) + 3600}`,
    });
    response.end();
  });
  try {
    cdnOrigin = await listen(cdn);
    const endpoint = await listen(hub);
    const store = await createHfStore(`hf://datasets/org/repo@${COMMIT}`, {
      endpoint,
      token: "hf_secret",
    });
    assertEquals(
      await store.getRange("/c/0", { offset: 0, length: 4 }),
      CHUNK.slice(0, 4),
    );
    assertEquals(
      await store.getRange("/c/0", { suffixLength: 4 }),
      CHUNK.slice(96),
    );
    assertEquals(seen, [
      ["hub", "GET", "Bearer hf_secret"],
      ["cdn", "GET", null],
      ["cdn", "HEAD", null],
      ["cdn", "GET", null],
    ]);
  } finally {
    for (const server of [hub, cdn]) {
      server.closeAllConnections();
      server.close();
    }
  }
});

test("a key that resolves outside the store is refused, not sent", async () => {
  const hub = new FakeHub({
    files: new Map([
      ["/a.zarr/zarr.json", new TextEncoder().encode("{}")],
      ["/b.zarr/zarr.json", new TextEncoder().encode("{}")],
    ]),
  });
  const store = await createHfStore("hf://datasets/org/repo/a.zarr", {
    fetch: hub.fetch,
    token: "hf_secret",
  });
  hub.calls.length = 0;
  const up = "%2e%2e/";
  for (const key of [
    // The URL parser reads `%2e%2e`, `.%2E` and `%2E.` as `..`.
    `/${up.repeat(5)}victim/private/resolve/main/img/zarr.json`,
    `/${up}b.zarr/zarr.json`,
    "/.%2E/b.zarr/zarr.json",
    "/c/%2E./%2E./b.zarr/zarr.json",
    // Another path of the endpoint, and another origin.
    "//api/whoami-v2",
    "///elsewhere.example/zarr.json",
    "/https://elsewhere.example/zarr.json",
  ] as const) {
    await assertRejects(() => store.get(key), Error, "outside the store", key);
    await assertRejects(
      () => store.getRange(key, { suffixLength: 4 }),
      Error,
      "outside the store",
      key,
    );
  }
  assertEquals(hub.calls, []);
  // The store's own files still read, its root included.
  assertEquals(await store.get("/zarr.json"), new TextEncoder().encode("{}"));
  assertEquals(await store.get("/"), undefined);
  for (const call of hub.calls) {
    assertStringIncludes(call.url, `${RESOLVE}/a.zarr/`);
  }
});

test("no token, no Authorization header", async () => {
  const hub = hubWithChunk();
  const store = await open(hub, { token: () => undefined });
  await store.get("/c/0");
  await store.get("/c/0");
  assertEquals(
    hub.calls.map((call) => call.authorization),
    [null, null, null],
  );
});

// ---------------------------------------------------------------------------
// Signed URLs
// ---------------------------------------------------------------------------

test("a signed URL is reused with the same method and range", async () => {
  const hub = hubWithChunk();
  const store = await open(hub);

  // A suffix read: HEAD through the resolver, then the range from the CDN.
  assertEquals(
    await store.getRange("/c/0", { suffixLength: 10 }),
    CHUNK.slice(90),
  );
  assertEquals(
    await store.getRange("/c/0", { offset: 5, length: 3 }),
    CHUNK.slice(5, 8),
  );
  assertEquals(await store.get("/c/0"), CHUNK);

  const resolver = hub.sent("resolver");
  assertEquals(resolver.length, 1);
  assertEquals([resolver[0].method, resolver[0].range], ["HEAD", null]);
  const cdn = hub.sent("cdn");
  assertEquals(
    cdn.map((call) => [call.method, call.range]),
    [
      ["GET", "bytes=90-99"],
      ["GET", "bytes=5-7"],
      ["GET", null],
    ],
  );
  // The key is the resolve URL without the range: one signed URL for all.
  assertEquals(new Set(cdn.map((call) => call.url)).size, 1);
  assertStringIncludes(cdn[0].url, `${CDN}/xet/c/0?Expires=`);
});

test("a file kept in git has no signed URL: every read is a resolver call", async () => {
  const hub = hubWithChunk();
  const store = await open(hub);
  await store.get("/zarr.json");
  await store.get("/zarr.json");
  assertEquals(hub.sent("resolver").length, 2);
  assertEquals(hub.sent("cdn"), []);
});

test("a signed URL is resolved again a minute before it expires", async () => {
  vi.useFakeTimers();
  try {
    const hub = hubWithChunk();
    const store = await open(hub);
    await store.get("/c/0");
    await store.get("/c/0");
    assertEquals(hub.sent("resolver").length, 1);

    // Valid for an hour; still used at 58 minutes, dropped at 59.
    vi.advanceTimersByTime(58 * 60_000);
    await store.get("/c/0");
    assertEquals(hub.sent("resolver").length, 1);
    vi.advanceTimersByTime(60_000);
    assertEquals(await store.get("/c/0"), CHUNK);
    assertEquals(hub.sent("resolver").length, 2);
    assertEquals(hub.sent("cdn").length, 2);

    // The new one is remembered in turn.
    await store.get("/c/0");
    assertEquals(hub.sent("resolver").length, 2);
  } finally {
    vi.useRealTimers();
  }
});

test("a signed URL without Expires is kept for five minutes", async () => {
  vi.useFakeTimers();
  try {
    const hub = hubWithChunk();
    hub.signedUrlSeconds = undefined;
    const store = await open(hub);
    await store.get("/c/0");
    vi.advanceTimersByTime(299_000);
    await store.get("/c/0");
    assertEquals(hub.sent("resolver").length, 1);
    vi.advanceTimersByTime(1_000);
    await store.get("/c/0");
    assertEquals(hub.sent("resolver").length, 2);
  } finally {
    vi.useRealTimers();
  }
});

test("a signed URL is kept for five minutes when the local clock is past its Expires", async () => {
  vi.useFakeTimers();
  try {
    // An hour ahead, the local clock sees each signed URL expired on arrival.
    const hub = hubWithChunk();
    hub.clockSkewSeconds = 3600;
    const store = await open(hub);
    const offsets = [0, 10, 20, 30, 40, 50, 60, 70];
    for (const offset of offsets) {
      assertEquals(
        await store.getRange("/c/0", { offset, length: 10 }),
        CHUNK.slice(offset, offset + 10),
      );
    }
    // One resolver call: the CDN, whose clock it is, serves the rest.
    assertEquals(hub.sent("resolver").length, 1);
    assertEquals(hub.sent("cdn").length, 7);
    vi.advanceTimersByTime(299_000);
    await store.get("/c/0");
    assertEquals(hub.sent("resolver").length, 1);
    vi.advanceTimersByTime(1_000);
    assertEquals(await store.get("/c/0"), CHUNK);
    assertEquals(hub.sent("resolver").length, 2);

    // An hour behind, it keeps the URL past its expiry: the CDN's 403 makes
    // the read resolve it again.
    const late = hubWithChunk();
    late.clockSkewSeconds = -3600;
    const lateStore = await open(late);
    await lateStore.get("/c/0");
    vi.advanceTimersByTime(3600_000);
    assertEquals(await lateStore.get("/c/0"), CHUNK);
    assertEquals(
      late.calls.slice(1).map((call) => call.kind),
      ["resolver", "cdn", "resolver"],
    );
  } finally {
    vi.useRealTimers();
  }
});

test("a signed URL the CDN refuses is resolved again, once", async () => {
  const hub = hubWithChunk();
  const store = await open(hub);
  await store.get("/c/0");

  hub.revokeSignedUrls();
  assertEquals(
    await store.getRange("/c/0", { offset: 0, length: 2 }),
    CHUNK.slice(0, 2),
  );
  assertEquals(
    hub.calls.slice(2).map((call) => [call.kind, call.range]),
    [
      ["cdn", "bytes=0-1"],
      ["resolver", "bytes=0-1"],
    ],
  );
  // The new URL replaced the refused one.
  await store.get("/c/0");
  assertEquals(hub.sent("resolver").length, 2);

  // A CDN that refuses the fresh URL too is an error, not a missing chunk.
  hub.revokeSignedUrls();
  hub.intercept = (call) =>
    call.kind === "resolver"
      ? hubResponse(403, {
          url: `${CDN}/xet/c/0?Signature=x`,
          redirected: true,
        })
      : undefined;
  const error = await assertRejects(
    () => store.get("/c/0"),
    HfHubError,
    "signed download URL was refused",
  );
  assertEquals(error.status, 403);
  // The error names the resolve URL, never the signed one.
  assertEquals(error.url, `${RESOLVE}/c/0`);
  assertFalse(error.message.includes("Signature"));
  assertEquals(hub.sent("resolver").length, 3);
});

test("a range measured on a file that changed under a refused signed URL throws", async () => {
  const hub = hubWithChunk();
  const store = await open(hub);
  await store.get("/c/0");
  const grown = Uint8Array.from({ length: 120 }, (_, i) => 200 - i);
  /** After the HEAD of the old URL: revoke it, and replace the file. */
  const replaceAfterHead = (bytes: Uint8Array) => {
    hub.intercept = (call) => {
      if (call.kind === "cdn" && call.method === "HEAD") {
        hub.intercept = undefined;
        hub.revokeSignedUrls();
        hub.files.set("/c/0", bytes);
        return hubResponse(200, {
          url: call.url,
          headers: { "Content-Length": "100" },
        });
      }
      return undefined;
    };
  };

  // HEAD says 100 bytes, so the suffix is 96-99; the new file has 120.
  replaceAfterHead(grown);
  await assertRejects(
    () => store.getRange("/c/0", { suffixLength: 4 }),
    Error,
    "changed while it was read: it was 100 bytes, it is 120 now",
  );
  assertEquals(
    hub.calls.slice(-3).map((call) => [call.kind, call.method, call.range]),
    [
      ["cdn", "HEAD", null],
      ["cdn", "GET", "bytes=96-99"],
      ["resolver", "GET", "bytes=96-99"],
    ],
  );
  // The next suffix read measures the new file.
  assertEquals(
    await store.getRange("/c/0", { suffixLength: 4 }),
    grown.slice(116),
  );

  // A file of the same length behind a renewed URL reads as before.
  const same = grown.map((byte) => byte + 1);
  hub.intercept = (call) => {
    if (call.kind === "cdn" && call.method === "HEAD") {
      hub.intercept = undefined;
      hub.revokeSignedUrls();
      hub.files.set("/c/0", same);
    }
    return undefined;
  };
  assertEquals(
    await store.getRange("/c/0", { suffixLength: 4 }),
    same.slice(116),
  );

  // Without `Content-Range` in sight, as in a browser, the renewed URL's
  // length is asked for with a HEAD to the CDN.
  const hidden = `${CDN}/xet/c/0?Signature=hidden`;
  hub.intercept = (call) => {
    if (call.kind === "cdn" && call.url === hidden) {
      return hubResponse(200, {
        url: hidden,
        headers: { "Content-Length": "120" },
      });
    }
    if (call.kind === "cdn" && call.method === "HEAD") {
      hub.revokeSignedUrls();
      return hubResponse(200, {
        url: call.url,
        headers: { "Content-Length": "100" },
      });
    }
    if (call.kind === "resolver") {
      return hubResponse(206, {
        url: hidden,
        redirected: true,
        body: new Uint8Array(4),
      });
    }
    return undefined;
  };
  const before = hub.calls.length;
  await assertRejects(
    () => store.getRange("/c/0", { suffixLength: 4 }),
    Error,
    "it was 100 bytes, it is 120 now",
  );
  assertEquals(
    hub.calls.slice(before).map((call) => [call.kind, call.method]),
    [
      ["cdn", "HEAD"],
      ["cdn", "GET"],
      ["resolver", "GET"],
      ["cdn", "HEAD"],
    ],
  );
});

test("a 200 to a range request is cut to the range asked for", async () => {
  const hub = hubWithChunk();
  const store = await open(hub);
  // A server may ignore `Range` and send the whole file.
  hub.intercept = (call) =>
    call.range === null
      ? undefined
      : hubResponse(200, {
          url: call.url,
          headers: { "Content-Length": String(CHUNK.length) },
          body: CHUNK.slice(),
        });
  assertEquals(
    await store.getRange("/c/0", { offset: 5, length: 3 }),
    CHUNK.slice(5, 8),
  );
  assertEquals(
    await store.getRange("/c/0", { suffixLength: 4 }),
    CHUNK.slice(96),
  );
  assertEquals(await store.get("/c/0"), CHUNK);
  await assertRejects(
    () => store.getRange("/c/0", { offset: 100, length: 3 }),
    Error,
    "past the end of the file",
  );
});

test("late refusals of an old signed URL keep the new one", async () => {
  const hub = hubWithChunk();
  const store = await open(hub);
  await store.get("/c/0");
  await store.get("/c/0");
  const [stale] = hub.sent("cdn").map((call) => call.url);
  hub.revokeSignedUrls();

  // Eight reads in flight with the stale URL; the CDN refuses them one after
  // another, the first before the others, which come after its new URL.
  let refusals = 0;
  hub.intercept = async (call) => {
    if (call.url === stale) {
      await new Promise((resolve) => setTimeout(resolve, 5 * refusals++));
    }
    return undefined;
  };
  const offsets = [0, 10, 20, 30, 40, 50, 60, 70];
  const reads = offsets.map((offset) =>
    store.getRange("/c/0", { offset, length: 10 }),
  );
  assertEquals(
    await Promise.all(reads),
    offsets.map((offset) => CHUNK.slice(offset, offset + 10)),
  );
  assertEquals(refusals, 8);
  // One resolver call for the first refusal; the others use its URL.
  assertEquals(hub.sent("resolver").length, 2);
});

test("a signed URL whose request fails is resolved again, once", async () => {
  const hub = hubWithChunk();
  const store = await open(hub);
  await store.get("/c/0");
  await store.get("/c/0");
  const [stale] = hub.sent("cdn").map((call) => call.url);
  hub.revokeSignedUrls();

  // A browser reports a 403 without CORS headers as a network error.
  hub.intercept = (call) => {
    if (call.url === stale) {
      throw new TypeError("Failed to fetch");
    }
    return undefined;
  };
  assertEquals(
    await store.getRange("/c/0", { offset: 0, length: 2 }),
    CHUNK.slice(0, 2),
  );
  assertEquals(
    hub.calls.slice(3).map((call) => [call.kind, call.url === stale]),
    [
      ["cdn", true],
      ["resolver", false],
    ],
  );
  // The new URL replaced the failing one.
  await store.get("/c/0");
  assertEquals(hub.sent("resolver").length, 2);

  // Once only: with the resolver failing too, the read rejects.
  hub.intercept = () => {
    throw new TypeError("Failed to fetch");
  };
  await assertRejects(() => store.get("/c/0"), TypeError, "Failed to fetch");
  assertEquals(
    hub.calls.slice(6).map((call) => call.kind),
    ["cdn", "resolver"],
  );

  // An aborted read is no failure of the URL: it is kept.
  hub.intercept = undefined;
  await store.get("/c/0");
  const controller = new AbortController();
  controller.abort();
  await assertRejects(() => store.get("/c/0", { signal: controller.signal }));
  assertEquals(await store.get("/c/0"), CHUNK);
  assertEquals(
    hub.calls.slice(8).map((call) => call.kind),
    ["resolver", "cdn", "cdn"],
  );
});

test("concurrent first reads of a file wait for one resolver call", async () => {
  const hub = hubWithChunk();
  const store = await open(hub);
  let release!: () => void;
  const gate = new Promise<void>((resolve) => {
    release = resolve;
  });
  hub.intercept = async (call) => {
    if (call.kind === "resolver") await gate;
    return undefined;
  };

  // A shard's index and four inner chunks, asked for at once.
  const reads = [
    store.getRange("/c/0", { suffixLength: 20 }),
    ...[0, 20, 40, 60].map((offset) =>
      store.getRange("/c/0", { offset, length: 20 }),
    ),
  ];
  await new Promise((resolve) => setTimeout(resolve, 10));
  assertEquals(
    hub.calls.slice(1).map((call) => call.kind),
    ["resolver"],
  );

  release();
  assertEquals(await Promise.all(reads), [
    CHUNK.slice(80),
    CHUNK.slice(0, 20),
    CHUNK.slice(20, 40),
    CHUNK.slice(40, 60),
    CHUNK.slice(60, 80),
  ]);
  assertEquals(hub.sent("resolver").length, 1);
  assertEquals(hub.sent("cdn").length, 5);
});

test("concurrent reads of a file kept in git each call the resolver once", async () => {
  const hub = hubWithChunk();
  const store = await open(hub);
  let release!: () => void;
  const gate = new Promise<void>((resolve) => {
    release = resolve;
  });
  let gated = true;
  hub.intercept = async (call) => {
    if (call.kind === "resolver" && gated) {
      gated = false;
      await gate;
    }
    return undefined;
  };

  // The first read has no signed URL to share: the waiting reads then go to
  // the resolver themselves, once each, instead of waiting again.
  const reads = [0, 1, 2].map(() => store.get("/zarr.json"));
  await new Promise((resolve) => setTimeout(resolve, 10));
  assertEquals(hub.sent("resolver").length, 1);
  release();
  const expected = new TextEncoder().encode("{}");
  assertEquals(await Promise.all(reads), [expected, expected, expected]);
  assertEquals(hub.sent("resolver").length, 3);
  assertEquals(hub.sent("cdn"), []);
});

test("reads of a file the Hub serves itself wait for no other read", async () => {
  const hub = hubWithChunk();
  const store = await open(hub);
  // Once read, the file is known to have no signed URL to share.
  await store.get("/zarr.json");
  let release!: () => void;
  const gate = new Promise<void>((resolve) => {
    release = resolve;
  });
  hub.intercept = async (call) => {
    if (call.kind === "resolver") await gate;
    return undefined;
  };

  const reads = [0, 1, 2].map(() => store.get("/zarr.json"));
  await new Promise((resolve) => setTimeout(resolve, 10));
  // All three are sent at once, none waits for the headers of another.
  assertEquals(hub.sent("resolver").length, 4);
  release();
  const expected = new TextEncoder().encode("{}");
  assertEquals(await Promise.all(reads), [expected, expected, expected]);
  assertEquals(hub.sent("resolver").length, 4);
  assertEquals(hub.sent("cdn"), []);
});

test("reads waiting for a resolver call that is refused 429 or 5xx wait it out too", async () => {
  vi.useFakeTimers();
  try {
    for (const [status, headers, waitMs] of [
      [429, { RateLimit: '"resolvers";r=0;t=30' }, 30_000],
      [503, {}, 500],
    ] as const) {
      const hub = hubWithChunk();
      let rateLimited = 0;
      const store = await open(hub, { onRateLimit: () => rateLimited++ });
      let release!: () => void;
      const gate = new Promise<void>((resolve) => {
        release = resolve;
      });
      let refusals = 1;
      hub.intercept = async (call) => {
        if (call.kind !== "resolver" || refusals === 0) return undefined;
        refusals--;
        await gate;
        return hubResponse(status, { url: call.url, headers });
      };

      // A shard's inner chunks, asked for at once: one goes to the resolver.
      const reads = [0, 20, 40, 60].map((offset) =>
        settled(store.getRange("/c/0", { offset, length: 20 })),
      );
      await vi.advanceTimersByTimeAsync(0);
      assertEquals(hub.sent("resolver").length, 1, String(status));

      // Its refusal is the others' too: none of them asks the resolver.
      release();
      await vi.advanceTimersByTimeAsync(waitMs - 1);
      assertEquals(hub.sent("resolver").length, 1, String(status));
      assertEquals(rateLimited, status === 429 ? 4 : 0, String(status));

      // After the wait, one asks again and the others use its signed URL.
      await vi.advanceTimersByTimeAsync(1);
      assertEquals(await Promise.all(reads), [
        CHUNK.slice(0, 20),
        CHUNK.slice(20, 40),
        CHUNK.slice(40, 60),
        CHUNK.slice(60, 80),
      ]);
      assertEquals(hub.sent("resolver").length, 2, String(status));
      assertEquals(hub.sent("cdn").length, 3, String(status));
    }
  } finally {
    vi.useRealTimers();
  }
});

test("reads waiting for a resolver call that is refused or finds no file take its answer", async () => {
  for (const [status, code] of [
    [404, "EntryNotFound"],
    [401, "GatedRepo"],
    [403, undefined],
    [404, "RevisionNotFound"],
  ] as const) {
    const hub = hubWithChunk();
    const store = await open(hub);
    let release!: () => void;
    const gate = new Promise<void>((resolve) => {
      release = resolve;
    });
    hub.intercept = async (call) => {
      if (call.kind !== "resolver") return undefined;
      await gate;
      return hubResponse(status, {
        url: call.url,
        headers: code === undefined ? {} : { "X-Error-Code": code },
        body: "refused",
      });
    };

    // A HEAD and three range reads of one file, asked for at once.
    const reads = [
      settled(store.getRange("/c/0", { suffixLength: 20 })),
      ...[0, 20, 40].map((offset) =>
        settled(store.getRange("/c/0", { offset, length: 20 })),
      ),
    ];
    await new Promise((resolve) => setTimeout(resolve, 10));
    release();
    const outcomes = await Promise.all(reads);
    const label = `${status} ${code}`;
    assertEquals(hub.sent("resolver").length, 1, label);
    for (const outcome of outcomes) {
      if (code === "EntryNotFound") {
        assertEquals(outcome, undefined, label);
      } else {
        assertInstanceOf(outcome, HfHubError, label);
        assertEquals(outcome.status, status, label);
      }
    }
  }
});

test("a read waiting for a refusal made with an older token asks with its own", async () => {
  const hub = hubWithChunk();
  let token = "hf_old";
  const store = await open(hub, { token: () => token });
  let release!: () => void;
  const gate = new Promise<void>((resolve) => {
    release = resolve;
  });
  hub.intercept = async (call) => {
    if (call.kind !== "resolver" || call.authorization !== "Bearer hf_old") {
      return undefined;
    }
    await gate;
    return hubResponse(401, {
      url: call.url,
      headers: { "X-Error-Code": "GatedRepo" },
      body: "refused",
    });
  };

  const old = settled(store.getRange("/c/0", { offset: 0, length: 20 }));
  await new Promise((resolve) => setTimeout(resolve, 10));
  // The token is refreshed while the first read is at the resolver.
  token = "hf_new";
  const fresh = settled(store.getRange("/c/0", { offset: 20, length: 20 }));
  await new Promise((resolve) => setTimeout(resolve, 10));
  release();

  const refusal = await old;
  assertInstanceOf(refusal, HfHubError);
  assertEquals(refusal.status, 401);
  assertEquals(await fresh, CHUNK.slice(20, 40));
  assertEquals(
    hub.sent("resolver").map((call) => call.authorization),
    ["Bearer hf_old", "Bearer hf_new"],
  );
});

test("a read aborted while its token function is pending lets the next read through", async () => {
  const hub = hubWithChunk();
  let pending = false;
  const store = await open(hub, {
    // While `pending`, a call never settles: a token refresh that hangs.
    token: () => (pending ? new Promise<string>(() => {}) : "hf_token"),
  });
  hub.calls.length = 0;
  pending = true;
  const controller = new AbortController();
  const aborted = settled(store.get("/c/0", { signal: controller.signal }));
  await new Promise((resolve) => setTimeout(resolve, 10));
  controller.abort();
  assertEquals(((await aborted) as Error).name, "AbortError");
  assertEquals(hub.calls.length, 0);

  // The aborted read released its resolver entry: this one asks itself.
  pending = false;
  assertEquals(await store.get("/c/0"), CHUNK);
  assertEquals(
    hub.sent("resolver").map((call) => call.authorization),
    ["Bearer hf_token"],
  );
});

test("reads waiting for a resolver call answered 416 read their own range", async () => {
  const hub = hubWithChunk();
  const store = await open(hub);
  let release!: () => void;
  const gate = new Promise<void>((resolve) => {
    release = resolve;
  });
  let first = true;
  hub.intercept = async (call) => {
    if (call.kind !== "resolver" || !first) return undefined;
    first = false;
    await gate;
    // A range past the end of the file, as the CDN answers it.
    return hubResponse(416, {
      url: `${CDN}/xet/c/0?Signature=x`,
      redirected: true,
    });
  };

  // A 416 is about the range asked for: the other ranges are still read.
  const reads = [0, 20, 40].map((offset) =>
    settled(store.getRange("/c/0", { offset, length: 20 })),
  );
  await new Promise((resolve) => setTimeout(resolve, 10));
  release();
  const [refused, ...read] = await Promise.all(reads);
  assertInstanceOf(refused, HfHubError);
  assertEquals(refused.status, 416);
  assertEquals(read, [CHUNK.slice(20, 40), CHUNK.slice(40, 60)]);
});

test("maxSignedUrls: 0 remembers no signed URL", async () => {
  const hub = hubWithChunk();
  const store = await open(hub, { maxSignedUrls: 0 });
  assertEquals(await store.get("/c/0"), CHUNK);
  assertEquals(await store.get("/c/0"), CHUNK);
  // Each read is redirected by the resolver; none goes to the CDN directly.
  assertEquals(hub.sent("resolver").length, 2);
  assertEquals(hub.sent("cdn"), []);
});

test("waiting reads take over when the first one fails or is aborted", async () => {
  const hub = hubWithChunk();
  const store = await open(hub);
  let release!: () => void;
  const gate = new Promise<void>((resolve) => {
    release = resolve;
  });
  let resolverCalls = 0;
  hub.intercept = async (call) => {
    if (call.kind !== "resolver") return undefined;
    if (++resolverCalls === 1) {
      await gate;
      throw new TypeError("fetch failed");
    }
    return undefined;
  };

  const first = settled(store.get("/c/0"));
  const waiting = [store.get("/c/0"), store.get("/c/0"), store.get("/c/0")];
  // A read that is aborted while it waits rejects without a request.
  const controller = new AbortController();
  const aborted = settled(store.get("/c/0", { signal: controller.signal }));
  await new Promise((resolve) => setTimeout(resolve, 10));
  controller.abort();
  assertEquals(((await aborted) as Error).name, "AbortError");
  assertEquals(resolverCalls, 1);

  release();
  assertStringIncludes(((await first) as Error).message, "fetch failed");
  assertEquals(await Promise.all(waiting), [CHUNK, CHUNK, CHUNK]);
  // One of the three resolved again; the other two used its signed URL.
  assertEquals(hub.sent("resolver").length, 2);
  assertEquals(hub.sent("cdn").length, 2);
});

test("the least recently used signed URLs are dropped past maxSignedUrls", async () => {
  const hub = new FakeHub({
    files: new Map([
      ["/c/0", CHUNK],
      ["/c/1", CHUNK],
      ["/c/2", CHUNK],
    ]),
  });
  const store = await open(hub, { maxSignedUrls: 2 });
  await store.get("/c/0");
  await store.get("/c/1");
  await store.get("/c/0"); // from the CDN, and now the most recent
  await store.get("/c/2"); // drops /c/1
  assertEquals(hub.sent("resolver").length, 3);
  await store.get("/c/0");
  await store.get("/c/2");
  assertEquals(hub.sent("resolver").length, 3);
  await store.get("/c/1");
  assertEquals(hub.sent("resolver").length, 4);
});

// ---------------------------------------------------------------------------
// Status mapping
// ---------------------------------------------------------------------------

test("a missing file reads as a missing chunk", async () => {
  const hub = hubWithChunk();
  const notFound: Response[] = [];
  const store = await open(hub, {
    fetch: async (input, init) => {
      const response = await hub.fetch(input, init);
      if (response.status === 404) notFound.push(response);
      return response;
    },
  });

  // 404 with EntryNotFound from the resolver, for GET, range and HEAD.
  assertEquals(await store.get("/c/9"), undefined);
  assertEquals(
    await store.getRange("/c/9", { offset: 0, length: 4 }),
    undefined,
  );
  assertEquals(await store.getRange("/c/9", { suffixLength: 4 }), undefined);

  // 404 from the CDN, behind a signed URL that is still valid.
  await store.get("/c/0");
  hub.files.delete("/c/0");
  assertEquals(await store.get("/c/0"), undefined);
  assertEquals(hub.calls.at(-1)?.kind, "cdn");

  // The store does not read the body of a 404: it is released, not left to
  // hold the connection, for each missing chunk of a sparse array.
  assertEquals(notFound.length, 4);
  for (const response of notFound) {
    assert(response.body === null || response.bodyUsed, response.url);
  }
  assertEquals(notFound.filter((response) => response.bodyUsed).length, 3);
});

test("what the Hub refuses throws HfHubError instead of reading as missing", async () => {
  const cases: {
    status: number;
    code?: string;
    said?: string;
    message: string;
  }[] = [
    // A bad revision: the store was opened unpinned, or the branch is gone.
    {
      status: 404,
      code: "RevisionNotFound",
      said: "Invalid rev id: main",
      message: "revision not found",
    },
    {
      status: 404,
      code: "RepoNotFound",
      message: "repository or bucket not found",
    },
    // A 404 the Hub gives no code for is not known to be a missing file.
    { status: 404, message: "repository or bucket not found" },
    // Private, or no such repository, without a token.
    {
      status: 401,
      said: "Invalid username or password.",
      message: "gated or private, or it does not exist: pass a token",
    },
    { status: 401, code: "GatedRepo", message: "`hf.token`" },
    { status: 403, code: "GatedRepo", message: "access denied" },
    { status: 403, message: "access denied" },
    { status: 400, message: "unexpected response" },
  ];
  for (const { status, code, said, message } of cases) {
    const hub = hubWithChunk();
    const store = await open(hub);
    answer(hub, status, {
      ...(code !== undefined && { "X-Error-Code": code }),
      ...(said !== undefined && { "X-Error-Message": said }),
    });
    const reads = [
      () => store.get("/c/0"),
      () => store.getRange("/c/0", { offset: 0, length: 4 }),
      // The HEAD of a suffix read is mapped like any other request.
      () => store.getRange("/c/0", { suffixLength: 4 }),
    ];
    for (const read of reads) {
      const error = await assertRejects(read, HfHubError, message);
      assertEquals(error.name, "HfHubError");
      assertEquals(error.status, status);
      assertEquals(error.code, code);
      assertEquals(error.url, `${RESOLVE}/c/0`);
      assertStringIncludes(error.message, `answered ${status}`);
      if (said !== undefined) {
        assertStringIncludes(error.message, `The Hub says: ${said}`);
      }
    }
    // Refused once each: nothing is retried.
    assertEquals(hub.sent("resolver").length, reads.length);
  }
});

// ---------------------------------------------------------------------------
// Rate limits and server errors
// ---------------------------------------------------------------------------

/** A Hub that answers the first `failures` resolver calls with `status`. */
function failingHub(
  failures: number,
  status: number,
  headers: Record<string, string> = {},
): FakeHub {
  const hub = hubWithChunk();
  let seen = 0;
  hub.intercept = (call) =>
    call.kind === "resolver" && seen++ < failures
      ? hubResponse(status, { url: call.url, headers })
      : undefined;
  return hub;
}

test("a 429 is waited out for as long as RateLimit says, then sent again", async () => {
  vi.useFakeTimers();
  try {
    const hub = failingHub(2, 429, { RateLimit: '"resolvers";r=0;t=30' });
    const limits: { resetSeconds: number; attempt: number }[] = [];
    const store = await open(hub, { onRateLimit: (info) => limits.push(info) });

    const read = settled(store.get("/c/0"));
    await vi.advanceTimersByTimeAsync(0);
    assertEquals(limits, [{ resetSeconds: 30, attempt: 1 }]);
    await vi.advanceTimersByTimeAsync(29_999);
    assertEquals(hub.sent("resolver").length, 1);
    await vi.advanceTimersByTimeAsync(1);
    assertEquals(hub.sent("resolver").length, 2);
    assertEquals(limits, [
      { resetSeconds: 30, attempt: 1 },
      { resetSeconds: 30, attempt: 2 },
    ]);
    await vi.advanceTimersByTimeAsync(30_000);
    assertEquals(await read, CHUNK);
    assertEquals(hub.sent("resolver").length, 3);
  } finally {
    vi.useRealTimers();
  }
});

test("Retry-After is read when RateLimit is absent, as seconds or a date", async () => {
  vi.useFakeTimers();
  try {
    vi.setSystemTime(new Date("2026-12-17T00:00:00Z"));
    for (const retryAfter of ["7", "Thu, 17 Dec 2026 00:00:07 GMT"]) {
      const hub = failingHub(1, 429, { "Retry-After": retryAfter });
      const limits: number[] = [];
      const store = await open(hub, {
        onRateLimit: ({ resetSeconds }) => limits.push(resetSeconds),
      });
      const read = settled(store.get("/c/0"));
      await vi.advanceTimersByTimeAsync(6_999);
      assertEquals(hub.sent("resolver").length, 1, retryAfter);
      await vi.advanceTimersByTimeAsync(1);
      assertEquals(await read, CHUNK);
      assertEquals(limits, [7]);
      vi.setSystemTime(new Date("2026-12-17T00:00:00Z"));
    }
  } finally {
    vi.useRealTimers();
  }
});

test("a 429 after the last retry throws HfRateLimitError", async () => {
  vi.useFakeTimers();
  try {
    const hub = failingHub(Infinity, 429, { RateLimit: '"resolvers";r=0;t=5' });
    const attempts: number[] = [];
    const store = await open(hub, {
      maxRetries: 2,
      onRateLimit: ({ attempt }) => attempts.push(attempt),
    });
    const read = settled(store.getRange("/c/0", { suffixLength: 4 }));
    await vi.advanceTimersByTimeAsync(10_000);
    const error = await read;
    assertInstanceOf(error, HfRateLimitError);
    assertInstanceOf(error, HfHubError);
    assertEquals(error.name, "HfRateLimitError");
    assertEquals(error.status, 429);
    assertEquals(error.resetSeconds, 5);
    assertEquals(error.url, `${RESOLVE}/c/0`);
    assertStringIncludes(error.message, "after 2 retries: rate limit reached");
    // The first request and two retries, each announced before its wait.
    assertEquals(hub.sent("resolver").length, 3);
    assertEquals(attempts, [1, 2]);
  } finally {
    vi.useRealTimers();
  }
});

test("a rate limit that resets more than 15 minutes later throws at once", async () => {
  vi.useFakeTimers();
  try {
    // 4 000 000 s would overflow the timer, which then fires at once.
    for (const [headers, resetSeconds] of [
      [{ RateLimit: '"resolvers";r=0;t=4000000' }, 4_000_000],
      [{ "Retry-After": "86400" }, 86_400],
    ] as const) {
      const hub = failingHub(Infinity, 429, headers);
      const limits: number[] = [];
      const store = await open(hub, {
        onRateLimit: (info) => limits.push(info.resetSeconds),
      });
      const read = settled(store.get("/c/0"));
      await vi.advanceTimersByTimeAsync(60_000);
      assertEquals(hub.sent("resolver").length, 1);
      const error = await read;
      assertInstanceOf(error, HfRateLimitError);
      assertEquals(error.resetSeconds, resetSeconds);
      assertStringIncludes(
        error.message,
        `rate limit reached; a token raises it, and a sharded store needs ` +
          `fewer requests. The limit resets in ${resetSeconds} s.`,
      );
      // Nothing was waited for.
      assertEquals(limits, []);
      assertEquals(vi.getTimerCount(), 0);
    }

    // 15 minutes are waited out.
    const hub = failingHub(1, 429, { RateLimit: '"resolvers";r=0;t=900' });
    const read = settled((await open(hub)).get("/c/0"));
    await vi.advanceTimersByTimeAsync(899_999);
    assertEquals(hub.sent("resolver").length, 1);
    await vi.advanceTimersByTimeAsync(1);
    assertEquals(await read, CHUNK);
  } finally {
    vi.useRealTimers();
  }
});

test("the wait for a rate limit ends when the request is aborted", async () => {
  vi.useFakeTimers();
  try {
    const hub = failingHub(Infinity, 429, {
      RateLimit: '"resolvers";r=0;t=300',
    });
    const store = await open(hub);
    const controller = new AbortController();
    const read = settled(store.get("/c/0", { signal: controller.signal }));
    await vi.advanceTimersByTimeAsync(1_000);
    controller.abort();
    const error = await read;
    assertInstanceOf(error, Error);
    assertEquals(error.name, "AbortError");
    // No timer is left behind, before one could have fired on its own.
    assertEquals(vi.getTimerCount(), 0);
    // Nothing is sent again.
    await vi.advanceTimersByTimeAsync(600_000);
    assertEquals(hub.sent("resolver").length, 1);
  } finally {
    vi.useRealTimers();
  }
});

test("a 5xx is sent again with exponential backoff", async () => {
  vi.useFakeTimers();
  try {
    const hub = failingHub(3, 503);
    const store = await open(hub);
    const read = settled(store.get("/c/0"));
    // 500 ms, 1 s, 2 s.
    for (const [wait, sent] of [
      [499, 1],
      [1, 2],
      [999, 2],
      [1, 3],
      [1_999, 3],
      [1, 4],
    ]) {
      await vi.advanceTimersByTimeAsync(wait);
      assertEquals(hub.sent("resolver").length, sent);
    }
    assertEquals(await read, CHUNK);

    const down = failingHub(Infinity, 502);
    const failing = settled((await open(down, { maxRetries: 1 })).get("/c/0"));
    await vi.advanceTimersByTimeAsync(500);
    const error = await failing;
    assertInstanceOf(error, HfHubError);
    assertFalse(error instanceof HfRateLimitError);
    assertEquals(error.status, 502);
    assertStringIncludes(error.message, "after 1 retries: the Hub failed");
    assertEquals(down.sent("resolver").length, 2);
  } finally {
    vi.useRealTimers();
  }
});

test("a backoff grows to 15 minutes at most", async () => {
  vi.useFakeTimers();
  try {
    // 0.5 s doubled ten times is 512 s; the next is 900 s, not 1 024 s, and
    // so is each one after it, which would overflow the timer from the 23rd.
    for (const [status, first] of [
      [503, 500],
      [429, 1_000],
    ] as const) {
      const hub = failingHub(14, status);
      const store = await open(hub, { maxRetries: 14 });
      const read = settled(store.get("/c/0"));
      for (let retry = 1; retry <= 14; retry++) {
        const wait = Math.min(first * 2 ** (retry - 1), 900_000);
        await vi.advanceTimersByTimeAsync(wait - 1);
        assertEquals(hub.sent("resolver").length, retry, `${status}`);
        await vi.advanceTimersByTimeAsync(1);
      }
      assertEquals(await read, CHUNK);
      assertEquals(hub.sent("resolver").length, 15);
    }
  } finally {
    vi.useRealTimers();
  }
});

test("a 429 or 5xx from the CDN is sent again to the CDN, not the resolver", async () => {
  vi.useFakeTimers();
  try {
    const hub = hubWithChunk();
    const store = await open(hub, { maxRetries: 1 });
    await store.get("/c/0");
    /** The CDN answers the next `times` requests with `status`. */
    const cdnFails = (
      status: number,
      times: number,
      headers: Record<string, string> = {},
    ) => {
      let seen = 0;
      hub.calls.length = 0;
      hub.intercept = (call) =>
        call.kind === "cdn" && seen++ < times
          ? hubResponse(status, { url: call.url, headers })
          : undefined;
    };

    // Waited out, and sent again with the same signed URL.
    for (const [status, headers, waitMs] of [
      [503, {}, 500],
      [429, { RateLimit: '"cdn";r=0;t=2' }, 2_000],
    ] as const) {
      cdnFails(status, 1, headers);
      const read = settled(store.get("/c/0"));
      await vi.advanceTimersByTimeAsync(waitMs);
      assertEquals(await read, CHUNK, String(status));
      assertEquals(
        hub.calls.map((call) => call.kind),
        ["cdn", "cdn"],
        String(status),
      );
      assertEquals(new Set(hub.calls.map((call) => call.url)).size, 1);
    }

    // After the last retry: an error that names the resolve URL.
    cdnFails(503, Infinity);
    const failing = settled(store.get("/c/0"));
    await vi.advanceTimersByTimeAsync(500);
    const error = await failing;
    assertInstanceOf(error, HfHubError);
    assertEquals(error.status, 503);
    assertEquals(error.url, `${RESOLVE}/c/0`);
    assertFalse(error.message.includes("Signature"));
    assertStringIncludes(error.message, "after 1 retries: the CDN failed");
    assertEquals(
      hub.calls.map((call) => call.kind),
      ["cdn", "cdn"],
    );

    // The CDN's 429 is not the resolvers' limit a token raises.
    cdnFails(429, Infinity, { RateLimit: '"cdn";r=0;t=2' });
    const limited = settled(store.get("/c/0"));
    await vi.advanceTimersByTimeAsync(2_000);
    const limit = await limited;
    assertInstanceOf(limit, HfRateLimitError);
    assertEquals(limit.resetSeconds, 2);
    assertStringIncludes(
      limit.message,
      "after 1 retries: the CDN's rate limit was reached",
    );
    assertFalse(limit.message.includes("token"));
    assertEquals(
      hub.calls.map((call) => call.kind),
      ["cdn", "cdn"],
    );

    // Any other refusal by the CDN is not blamed on the signed URL.
    cdnFails(416, 1);
    const unsatisfiable = await assertRejects(
      () => store.getRange("/c/0", { offset: 0, length: 4 }),
      HfHubError,
      "answered 416",
    );
    assertStringIncludes(
      unsatisfiable.message,
      "unexpected response from the CDN",
    );
    assertFalse(unsatisfiable.message.includes("refused"));
    assertEquals(
      hub.calls.map((call) => call.kind),
      ["cdn"],
    );
  } finally {
    vi.useRealTimers();
  }
});

test("maxRetries: 0 fails at once", async () => {
  const hub = failingHub(1, 429);
  const store = await open(hub, { maxRetries: 0 });
  const error = await assertRejects(() => store.get("/c/0"), HfRateLimitError);
  assertEquals(error.resetSeconds, undefined);
  assertEquals(hub.sent("resolver").length, 1);
});

test("a retry count or a cache size that is not a whole number is refused", async () => {
  const hub = hubWithChunk();
  for (const [name, value] of [
    ["maxRetries", NaN],
    ["maxRetries", -1],
    ["maxRetries", 1.5],
    ["maxRetries", Infinity],
    ["maxSignedUrls", NaN],
    ["maxSignedUrls", -1],
  ] as const) {
    await assertRejects(
      () => open(hub, { [name]: value }),
      RangeError,
      `HfStoreOptions.${name} must be a whole number of 0 or more`,
      `${name}: ${value}`,
    );
  }
  assertEquals(hub.calls, []);
});

test("the caller's integrity is sent with the request for the file", async () => {
  const hub = hubWithChunk();
  const integrities: (string | undefined)[] = [];
  const store = await open(hub, {
    fetch: (input, init) => {
      integrities.push(init?.integrity);
      return hub.fetch(input, init);
    },
  });
  integrities.length = 0;
  const integrity = "sha256-AAAA";
  // Through the resolver, then with the signed URL, then a file kept in git.
  await store.get("/c/0", { integrity });
  await store.get("/c/0", { integrity });
  await store.get("/zarr.json", { integrity });
  await store.get("/zarr.json");
  assertEquals(integrities, [integrity, integrity, integrity, undefined]);
  assertEquals(
    hub.calls.slice(1).map((call) => call.kind),
    ["resolver", "cdn", "resolver", "resolver"],
  );
});
