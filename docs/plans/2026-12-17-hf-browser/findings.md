# Findings: Hugging Face Hub read support

What the work found that a future reader needs. Checked on 2026-12-17 from the sandbox
(curl, Node 26, Playwright browsers) unless a line says otherwise.

## zarrita and fizarrita

- `zarr.FetchStore` (`@zarrita/storage` 0.2.0) takes `fetch: (request: Request) =>
  Promise<Response>`. It reads 404 as a missing key (`undefined`), 200 and 206 as bytes, and
  throws a plain `Error` on anything else. A handler that throws is not caught.
- A suffix read with `useSuffixRequest: false` (the default) is a `HEAD` for
  `Content-Length`, then a `GET` with `Range: bytes=a-b`. A `HEAD` that is not `ok` is
  returned as the response, so a 404 there is a missing key too.
- Keys are joined to the base URL with `new URL(key.slice(1), base)`, the base given a
  trailing slash. A base whose segments are percent-encoded stays encoded.
- fizarrita's `getWorker` fetches on the main thread (`arr.store.get`, `store.getRange`) and
  only decodes in workers, so a custom `fetch` is not bypassed. A shard's index is fetched
  once per store and shard path (`internals/sharding.js`, `shardIndexes`), each inner chunk
  is one `getRange` with an offset and a length.

## The Hub

- The signed URL of a Xet file is CloudFront-style: `Expires=<epoch seconds>` (one hour
  ahead), `Policy`, `Signature`, `Key-Pair-Id`. One obtained by a `GET` answers `HEAD` and
  `Range` requests; with one character added it answers 403, with
  `Access-Control-Allow-Origin: *`.
- `Access-Control-Expose-Headers` of the resolver names `X-Error-Code`, `X-Error-Message`,
  `RateLimit`, `RateLimit-Policy` and `X-Repo-Commit`, so a page can read the code and message
  of an error and the reset time of a 429. (The headers of the redirect itself stay hidden.)
- `resolve` of a file kept in git (`zarr.json`) answers 307 to
  `/api/resolve-cache/...` on the same origin: no signed URL, every read is a resolver call.

### Buckets (the task left their CORS open)

Checked against the public bucket `huggingface/training-swarms-blog-assets`, with an
`Origin` header:

- `GET` and `HEAD` of `/buckets/<ns>/<name>/resolve/<path>` answer 302 to a signed
  `us.aws.cdn.hf.co/xet-bridge-us/...` URL, with the origin reflected in
  `Access-Control-Allow-Origin` and the same exposed headers as a repository.
- A `Range` read through the redirect answers 206; `HEAD` gives `Content-Length`.
- A missing file answers 404 with `X-Error-Code: EntryNotFound`; a missing bucket 401.
- The preflight for `authorization,range` answers 200 and allows both.
- There is no revision, so nothing to pin: `hfCommit` is `undefined` for a bucket.

## The URI grammar

Source: <https://huggingface.co/docs/huggingface_hub/en/package_reference/hf_uris> and the
parser it documents, `huggingface_hub/utils/_hf_uris.py` (v2.8.0), with its tests.

- The page's table of invalid forms lists `hf://a/b/c@v1`, but the parser and its tests
  read it as the repository `a/b` with the path `c@v1`: an `@` after the repository id is
  part of a file name (`hf://org/model/file@1.txt` is valid). `parseHfLocation` follows the
  parser, since the two cannot be told apart.
- A revision is one segment, URL-decoded. `refs/pr/N` and `refs/convert/<name>` are matched
  whole; any other name with a `/` must be written `feature%2Ffoo`.
- Web URLs: a repository page (`/<ns>/<name>`, no revision), `tree`, `blob`, `resolve`,
  `raw` and `blame` routes, bucket pages and their `resolve` and `tree` routes. The query and
  the fragment are dropped. Other routes (`commit`, `discussions`, ...), single-segment
  URLs, `papers/`, `collections/` and `docs/` are refused, not guessed.
- The reference also knows a fifth type, `kernels/`. It is outside this task's
  `repoType`, so `parseHfLocation` refuses it by name.
- Not taken over: scheme-less URLs (`huggingface.co/org/model`, which is a local path to
  `fromOmeZarr` in Node) and the short host `hf.co`. The task limits detection to `hf://`
  and the host of the endpoint.

## Test stores

- `fideus-labs/ome-zarr-rfc4-data` (model) at `149245eb33d875f9efe9403ee4d2002c060b7ad1`:
  `ome-zarr/mouse_allen_quadruped.ome.zarr`, OME-Zarr 0.5, one scale `scale0/image`,
  `uint16` `[132, 80, 114]`, chunks `[128, 80, 114]` (two Xet files), axes z, y, x oriented
  rostral-to-caudal, dorsal-to-ventral, right-to-left.
- `datasets/LuciexJune/ome-vip-dataset`: `main` is
  `cfd5a30eeb583b15d86cf2efbe643c753bc8b872` (`/api/datasets/.../refs`). The store is the
  repository root, six levels `0` to `5`, written by `ome2024-ngff-challenge`.

## Measured against the live Hub

Node 26, the sources run directly; the browsers are the five Playwright projects.

- The mouse store reads the same from the `hf://` URI, the `/tree/main/` URL and the
  `/resolve/main/` URL: `[132, 80, 114]`, `uint16`, pixel sum 72148404, the three
  orientations. Opening and reading it costs 10 resolver requests, 1 to the revision API
  (none when the location names a commit) and 1 to the CDN.
- Most of those resolver requests are the reader's own version probes (`.zmetadata`,
  `zarr.json`, `.zattrs`, `.zgroup`), asked again per group. They are git files, which have
  no signed URL to remember, so each is a resolver request. Not changed here: a metadata
  cache in the readers would help every remote store, and is a follow-up.
- `LuciexJune/ome-vip-dataset`: opening costs 14 resolver requests and 1 to the API. A
  region of 8 inner chunks in 4 shards (`[1000:1002, 1000:1100, 1000:1100]` of level 0)
  costs 5 resolver requests (the array's `zarr.json` and one per shard) and 12 range
  requests to the CDN (4 indexes, 8 chunks). The same counts hold in the browsers.
- An unsharded array is probed by fizarrita before the read (chunk 0, any error ignored),
  then read. The probe is where the signed URL of chunk 0 is learned.
- Anonymous limit seen: `RateLimit-Policy: "fixed window";"resolvers";q=3000;w=300`.
  The preflight answers `Access-Control-Max-Age: 86400`, per URL.
- The revision API answers 200 for a gated repository; the refusal (401 `GatedRepo`) comes
  with the first `resolve`. So an `HfHubError` can come from a read as well as from the
  open, and the readers pass it through unwrapped in both places.
- The Hub accepts a token it does not know for a public repository. The token test uses
  that when no private store is configured: it shows where the header goes, not that a
  private read works.
- `fetch` drops `Authorization` when it follows the redirect to the CDN, in the five
  browsers and in Node (undici): 13 of 13 requests to `huggingface.co` carried it, 0 of 3 to
  `us.aws.cdn.hf.co`. The store does not rely on that for its own requests to a signed
  URL, which it builds without the header.
- Bucket reads work from a page in the five browsers (range, suffix range through `HEAD`,
  a missing file as `undefined`), against one PNG of a public bucket.

## Testing notes

- A `Response` built in a test has `url === ""` and `redirected === false`, both
  read-only: `hubResponse()` in `ts/test/_hf_hub.ts` defines them on the instance.
- An API without a `fetch` option (`readArrayData`, `upgradeOmeZarr`) reaches the real Hub
  in a test unless the global `fetch` is stubbed (`vi.stubGlobal`).
- In the Playwright test, the Hub's redirect of git files goes to `/api/resolve-cache/`:
  match the revision API by `/revision/`, not by `/api/`.
