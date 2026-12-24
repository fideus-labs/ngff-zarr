# Task Plan: Hugging Face Hub read support in `@fideus-labs/ngff-zarr`

## Goal

`fromOmeZarr` / `fromNgffZarr` and the HCS reader of the TypeScript package open OME-Zarr
stores in Hugging Face model, dataset and Space repositories and in Storage Buckets, from
`hf://` URIs or pasted Hub URLs, in browsers and in Node. Reads only.

## Next Step

None: every phase is complete. Follow-ups are listed under "Out of Scope" and "Not
verified".

## Current Phase

Complete

## Phases

### Phase 1: Discovery

- [x] zarrita `FetchStore`: the `fetch` option, suffix reads, status handling
- [x] Where a string store becomes a store object: readers, scenes, HCS, writers, upgrade
- [x] Where chunk bytes are fetched (main thread or worker), so the handler is not bypassed
- [x] Hub facts the task left open: bucket URLs and CORS, the invalid URI forms
- [x] The Playwright harness and how a test is gated
- **Status:** complete

### Phase 2: `hf_store.ts`

- [x] `parseHfLocation`, `isHfLocation`
- [x] `HfHubError`, `HfRateLimitError`
- [x] `createHfStore`: auth scoping, signed-URL cache (LRU, expiry, single flight, 403
      re-resolve), status mapping, 429 and 5xx retries, pinning, `hfCommit`
- [x] Unit tests with a mocked `fetch` for every row of the task's list
      (`ts/test/hf_store_test.ts`, with the stand-in Hub of `ts/test/_hf_hub.ts`)
- **Status:** complete

### Phase 3: Integration

- [x] `from_ngff_zarr.ts`, `from_ngff_zarr-browser.ts`: `hf` option, child and scene reads
- [x] `types/hcs.ts`: `readableStore()` and the reads below it
- [x] `to_ngff_zarr*.ts`, `upgrade_ome_zarr*.ts`: "Hugging Face locations are read-only"
- [x] Exports from `mod.ts` and `browser-mod.ts`
- [x] Tests of each integration point (`ts/test/hf_read_test.ts`)
- **Status:** complete

### Phase 4: Network browser test and documentation

- [x] Opt-in Playwright test (`NGFF_ZARR_NETWORK_TESTS=1`), every configured browser
      (`ts/test/browser-npm/hf-network.test.js`)
- [x] `docs/typescript.md`: "Reading from Hugging Face"; a pointer in `ts/README.md`; the
      opt-in test in `docs/development.md` and `AGENTS.md`
- **Status:** complete

### Phase 5: Verification

- [x] `npm test`, `npm run typecheck`, `npm run lint`, `npm run fmt:check`
- [x] `npm run test:browser`, and once with `NGFF_ZARR_NETWORK_TESTS=1`
- [x] A read against the live Hub from Node
- [x] Acceptance criteria marked below
- **Status:** complete

## Acceptance Criteria

All met on 2026-12-17. The numbers are in `progress.md`.

- [x] Public `hf://` URIs and pasted Hub URLs read correctly in a browser and in Node;
      existing `https://.../resolve/...` URLs get the same handling.
      *Met:* the network Playwright tests read the mouse store from the `hf://` URI and the
      `/tree/main/` URL in Chrome, Firefox, WebKit, Mobile Chrome and Mobile Safari
      (`[132, 80, 114]`, `uint16`, RFC-4 orientations, pixel sum); a Node script read it from
      the `hf://`, `/tree/main/` and `/resolve/main/` forms; `hf_read_test.ts` covers both
      readers with the stand-in Hub.
- [x] No request carries `Authorization` to an origin other than the endpoint.
      *Met:* unit test "the token goes to the endpoint and nowhere else"; the Playwright
      test "sends the token to the Hub only" in the five browsers; undici's diagnostics
      channel in Node (13 of 13 requests to `huggingface.co` with the header, 0 of 3 to the
      CDN). The last two used a placeholder token on a public store: see "Not verified".
- [x] A sharded read costs at most one resolver call per shard file while its signed URL is
      valid.
      *Met:* unit test "the inner chunks of a shard cost one resolver call"; in the five
      browsers, a region over four shards of `LuciexJune/ome-vip-dataset` made exactly one
      resolver request per shard and at least twelve range requests to the CDN.
- [x] 401, 403, `RevisionNotFound` and exhausted 429s raise typed errors and never yield
      fill values.
      *Met:* the status-mapping tests of `hf_store_test.ts` for `get`, ranges and suffix
      ranges; "a refused read throws a typed error, not zeros" in `hf_read_test.ts`; the
      Playwright test of a revision that does not exist; 401, 401 `GatedRepo` and 404
      `RevisionNotFound` from the live Hub in Node.
- [x] `npm test`, `npm run typecheck`, `npm run lint`, `npm run fmt:check` and
      `npm run test:browser` pass.
      *Met:* 73 files and 1163 tests; no type, lint or format errors; 110 browser tests
      passed with 30 skipped by default, 135 passed with 5 skipped with
      `NGFF_ZARR_NETWORK_TESTS=1`.

## Not verified

- A read of a private repository: the sandbox has no `HF_TOKEN`. The token test ran with a
  placeholder token, which the Hub accepts for a public repository, so where the header
  goes is verified and a private read is not. With a token:
  `HF_TOKEN=... NGFF_ZARR_HF_PRIVATE_STORE=hf://... NGFF_ZARR_NETWORK_TESTS=1 npm run test:browser`.
- Buckets beyond one file of a public bucket (CORS, range and suffix reads, a missing file,
  in the five browsers): no OME-Zarr store in a public bucket was found, and no private
  bucket was available. The documentation calls bucket reads experimental.
- The Sphinx build of `docs/typescript.md`: the `docs` pixi environment is not installed in
  the sandbox. The prek hooks pass on every changed and new file.

## Out of Scope (follow-ups)

- Writes, commits and Xet uploads; tree-API listing; an OAuth login UI; persistent chunk
  caches (IndexedDB, Cache API).
- Pyodide: `py/ngff_zarr/_js_zarr.py` builds zarrita's `FetchStore` for `http(s)` only;
  route `hf://` to `createHfStore` later.
- CPython: `REMOTE_URL_SCHEMES` and `REMOTE_FS_PROTOCOLS` in
  `py/ngff_zarr/from_ngff_zarr.py` omit `hf://`; recognize it and defer to
  `huggingface_hub`'s `HfFileSystem`.

## Decisions Made

| Decision | Rationale |
|----------|-----------|
| A reader opens a Hugging Face string as an `HfStore` first, before `path` and scene handling | A pasted repository URL (`/<ns>/<name>`) cannot be joined with a child path as text; one store also shares the token, the pinned commit and the signed URLs with every child read |
| `HfStore` is a subclass of `zarr.FetchStore` with `hfCommit`, `hfLocation` and `toString()` | Still a `FetchStore` to every `instanceof` check; error messages that interpolate the store keep naming the location |
| `hf://a/b/c@v1` is the repository `a/b`, path `c@v1` | The reference parser and its tests read it so; see `findings.md` |
| Errors carry the resolve URL, never the signed one | A signed URL is a credential for an hour |
| `revision` given for a bucket throws | Buckets take no revision; ignoring it would hide that nothing is pinned |
| `isHfLocation` returns `boolean`, not a type predicate | As `input is string` it narrowed a string that is not a Hub location to `never` in the readers' other branches |
| `HfHubError` passes through the readers' `Failed to read OME-Zarr` wrapping | A caller can test `instanceof HfHubError` and `status` to ask for a token |
| The opt-in browser test also reads a file of a public bucket | The task left bucket CORS unverified; curl cannot show what a browser allows |

## Errors Encountered

| Error | Attempt | Resolution |
|-------|---------|------------|
| TS4114: `toString()` of `HfStore` needs `override` | 1 | Restored `override` (`noImplicitOverride`) |
| `https://huggingface.co/collections/...` reported a route error, not the unsupported namespace | 1 | `checkOwner()` runs before the segment count |
| Strings narrowed to `never` after `isHfLocation(...)` | 1 | Return `boolean` instead of `input is string` |
| `readArrayData("hf://...")` test reached the real Hub (401) | 1 | It has no `fetch` option: the test stubs the global `fetch` |
| Network browser test: "no revision lookup" failed in all five browsers | 1 | The filter `/api/` also matched the Hub's `/api/resolve-cache/` redirects; it filters on `/revision/` now |
