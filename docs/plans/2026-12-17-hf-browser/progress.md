# Progress: Hugging Face Hub read support

## 2026-12-17

### Phase 1: Discovery (complete)

- `npm ci` in `ts/` (the sandbox had no `node_modules`).
- Read `FetchStore` (`@zarrita/storage` 0.2.0), fizarrita's `getWorker` and sharded chunk
  source, both readers, `scene_common.ts`, `types/hcs.ts`, the writers and `upgradeOmeZarr`.
- Read the HF URI page and the parser it documents.
- curl against the Hub: resolve redirects, signed URL, error codes, the revision API, a gated
  repository, a public bucket. Results in `findings.md`.


### Phase 2: `hf_store.ts` (complete)

- `ts/src/io/hf_store.ts`: `parseHfLocation`, `isHfLocation`, `createHfStore`, `HfStore`,
  `HfHubError`, `HfRateLimitError`.
- `ts/test/_hf_hub.ts`: a stand-in for the Hub and its CDN as a `fetch`, which sets `url`
  and `redirected` on its responses and records every call by service.
- `ts/test/hf_store_test.ts`: 29 tests.

### Phase 3: Integration (complete)

- Both readers open a Hub string as an `HfStore` first; `hf` option on `fromOmeZarr`,
  `HCSPlate` and `HCSWell`; the writers and the in-place upgrade refuse Hub locations;
  exports from `mod.ts` and `browser-mod.ts`.
- `ts/test/hf_read_test.ts`: 13 tests, with stores this package wrote served by the
  stand-in Hub.

### Phase 4: Network browser test and documentation (complete)

- `ts/test/browser-npm/hf-network.test.js`: six tests, skipped without
  `NGFF_ZARR_NETWORK_TESTS`.
- `docs/typescript.md` "Reading from Hugging Face"; `ts/README.md`; the opt-in test in
  `docs/development.md` and `AGENTS.md`.

### Phase 5: Verification (complete)

| Check | Result |
|-------|--------|
| `pixi run --as-is test` in `ts/` (`npm test`) | 73 files, 1163 tests passed |
| `npm run typecheck`, `npm run lint`, `npm run fmt:check` | clean |
| `npm run test:node` | 9 passed |
| `npm run test:browser` | 110 passed, 30 skipped (the network tests) |
| `NGFF_ZARR_NETWORK_TESTS=1 npm run test:browser` | 135 passed, 5 skipped (the token test) |
| The same with a placeholder `HF_TOKEN`, `hf-network` only | 30 passed |
| `pixi run --as-is lint` in `py/` (prek), and prek on the new files | passed |
| Node against the live Hub | see `findings.md` |

Not run: the Sphinx build (no `docs` pixi environment in the sandbox), and a read of a
private repository (no `HF_TOKEN`).
