# Progress

- 2026-12-04: Plan written. Confirmed the report in this sandbox (image built before the
  change): `/opt/fidfab/cache/target/release` is 3.2 GB and `/opt/rust/cargo/registry` 735 MB.
- 2026-12-04: `docker/Dockerfile`: the `cargo install` step builds in `/tmp/cargo-install` and
  removes it and `${CARGO_HOME}/registry` in the same `RUN`. `tests/test-tools.sh`: the image
  keeps `CARGO_TARGET_DIR` at `$FIDFAB_CACHE/target`, and nothing in it or in the registry has
  the name of one of the six tools. `docs/testing.md` and `docs/setup.md` updated.
- 2026-12-04: Replayed the changed `RUN`, read from the Dockerfile, under a scratch
  `CARGO_HOME` (cargo 1.100.1, 128 cores): exit 0 after 257 s. While it ran the target dir
  reached 3.2 GB and the registry 843 MB. Afterwards `/tmp/cargo-install` and the registry
  were gone, the dir standing in for the shared target dir had never been created, and
  `CARGO_HOME` held 95 MB: the six binaries, all of which print their version. A later
  `cargo add` and `cargo build` under the same `CARGO_HOME` fetched and built as usual.
- 2026-12-04: The new checks pass against the replay's result and fail in this sandbox, whose
  image was built before the change (the six tool checks; the `CARGO_TARGET_DIR` check passes).
  Against fixture dirs: the six fail with the tools' build in the shared target dir alone (in
  the layout of cargo 1.100 and in the older one) and with their sources in the registry
  alone; all pass with a baked-in repository's own debug and release build and registry, and
  with neither dir; the variable check fails when `CARGO_TARGET_DIR` points elsewhere.
- 2026-12-04: Passing: `shellcheck -S warning` on every shell script, `bash -n
  tests/test-tools.sh`, `scripts/sync-components.sh --check`, `tests/test-build.sh`,
  `node --check tests/acp-smoke.mjs`, `git diff --check`. `tests/validate-workflows.sh` ran
  its pipeline order, review loop and logical commits tests (all OK) and then stopped: no
  `fabro` binary in the sandbox. Not run: `docker/build.sh && tests/test-image.sh` (no docker
  daemon), hadolint (not in the sandbox).
- 2026-12-04: Ponytail review (nice to have): `docs/vscode.md` now says that the dev
  container's `fidfab-cargo-target` volume keeps an older image's target dir, the tools' 3.2 GB
  included, and how to remove it once.
- 2026-12-04: Codex review: the name check failed a correct image whose baked-in repository is,
  or depends on, one of the tools, since the warm build fetches and compiles it in the shared
  dirs. The install `RUN` now ends with `test ! -e "${CARGO_TARGET_DIR}"`, before any warm
  build; replayed with a small local crate in place of the six, it passes as written and fails
  when the install has no target dir of its own. `tests/test-tools.sh` checks only generic
  images (no `$FIDFAB_REPO/.git`), where the shared target dir and the registry must be empty.
  Against fixture dirs, it passes with neither dir or both empty and fails with anything in
  either. An image with a baked-in repository that depends on `sccache` passes. Against this
  sandbox's dirs read as generic, it fails.
- 2026-12-04: Claude review (two nits): `docs/vscode.md` names the stale volume by the change
  and by what it holds (a `release/` dir with `cargo-nextest.d` and the like), not by a build
  date, since an image built later from a checkout without the change has the same 3.2 GB.
  `task_plan.md` no longer calls the name check the current one.
