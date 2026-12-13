# Findings

- Measured in a sandbox of the image as it was (cargo 1.100.1, generic image, no Rust target
  repository): `/opt/fidfab/cache/target/release` 3.2 GB, nearly all of it under `release/build`;
  `/opt/rust/cargo/registry` 735 MB, of which `src` (unpacked crates) 682 MB and `index` 54 MB.
  The `rm -rf ${CARGO_HOME}/registry/cache` of the old step removed only the `.crate` archives.
- `cargo install` builds in `CARGO_TARGET_DIR` when it is set and in a temporary dir of its own,
  one per crate, when it is not. The Dockerfile's `ENV` sets it for every later `RUN`, the
  install included.
- Nothing else in the repository reads the tools' build or the registry: `fidfab-bootstrap`
  creates `CARGO_TARGET_DIR` when it is missing, `fidfab-warm-cache` fetches and builds the
  baked-in repository after this layer, and the devcontainer mounts a volume over the target
  dir (a new volume is filled from the image, so it took the 3.2 GB as well).
- cargo 1.100 lays a target dir out as `release/build/<package>/<hash>/{fingerprint,out,run}`
  with the final artefacts' `.d` and `.rlib` files in `release/`; earlier versions used
  `release/{.fingerprint,deps,build}/<package>-<hash>`. `cargo install` moves the binaries out
  and leaves the rest. A check that names a path inside the target dir must hold for both.
- Prebuilt binaries (not done here). All six tools publish Linux binaries for x86_64 and
  aarch64 with their GitHub releases (read with `gh api` on 2026-12-04, at the versions the
  image has): cargo-nextest 0.9.152 (gnu and musl), cargo-llvm-cov 0.9.3 (gnu and musl),
  cargo-deny 0.22.3 (musl), cargo-audit 0.23.0 (gnu; musl for x86_64 only), wasm-pack 0.15.1
  (musl), sccache 0.20.1 (musl). Each names its archives its own way, so a step would either
  spell out six URL schemes or use `cargo-binstall`, a new tool in the build. cargo-nextest,
  cargo-llvm-cov, cargo-audit and sccache carry `[package.metadata.binstall]`; cargo-deny and
  wasm-pack do not, and `cargo-binstall` then guesses the URL, falls back to third-party
  builds (quickinstall) and last to a source build, which again needs the throwaway target
  dir.
- The compile the prebuilt binaries would save: 257 s for the six tools on the 128 cores of
  this sandbox (cargo builds them in one go; `Finished` reported 4m 16s). A machine with fewer
  cores takes longer, and the step is rebuilt only when a layer above it changes.
- `rm -rf ${CARGO_HOME}/registry` leaves `.global-cache`, cargo's record of what the registry
  holds, pointing at files that are gone. Cargo copes: the next fetch under that `CARGO_HOME`
  recreated the registry and built (checked in the replay).
