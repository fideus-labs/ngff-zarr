# Task plan: keep the Rust tools' build out of the image

## Goal

`docker/Dockerfile` sets `CARGO_TARGET_DIR=/opt/fidfab/cache/target` before it installs the
Rust tools with `cargo install`, so their release build lands in the target dir the sandboxes
share and stays in the image: 3.2 GB there, plus 735 MB of registry under `CARGO_HOME`. Build
the tools in a target dir of their own and remove it, and the registry, in the same `RUN`.

## Current Phase

All phases complete

## Next Step

None; hand over to verification. An image build (`docker/build.sh && tests/test-image.sh`) is
the check this sandbox could not run.

## Phases

### Phase 1: Survey
**Status:** complete

Read the Rust section of the Dockerfile, what else uses `CARGO_TARGET_DIR` and the registry
(`fidfab-bootstrap`, `fidfab-warm-cache`, the devcontainer), and the image tests and docs that
describe them. Measure what the install leaves behind in this sandbox.

### Phase 2: Dockerfile
**Status:** complete

Give the `cargo install` step a target dir of its own and remove it and the registry in the
same `RUN`.

### Phase 3: Test and document
**Status:** complete

Checks in `tests/test-tools.sh` that fail on an image that carries the tools' build or their
sources; `docs/testing.md` and `docs/setup.md`.

### Phase 4: Verify
**Status:** complete

Replay the step in a scratch `CARGO_HOME`, run the new checks against the result and against
this sandbox's image (built before the change), and run the repository checks in AGENTS.md.

## Acceptance criteria

- [x] The `cargo install` step builds in a target dir that is not `/opt/fidfab/cache/target` and removes it in the same `RUN`.
- [x] The same `RUN` removes the registry the install downloaded (index and sources, not only the `.crate` files).
- [x] The six tools are still installed in `${CARGO_HOME}/bin` and run.
- [x] `CARGO_TARGET_DIR` stays `/opt/fidfab/cache/target` for every later step and for the sandboxes.
- [x] The build fails when the install creates the shared target dir; `tests/test-tools.sh` fails on a generic image with anything in the shared target dir or the registry, and passes on one without.
- [x] `docs/testing.md` names the new check; `docs/setup.md` says where the tools are built.
- [x] `shellcheck -S warning` and `scripts/sync-components.sh --check` pass. `tests/validate-workflows.sh` could not run to its end here; see the notes.

## Decisions Made

| Decision | Rationale |
|----------|-----------|
| The install gets `CARGO_TARGET_DIR=/tmp/cargo-install` on its command, and the `RUN` removes that dir | The task names this fix. One dir for the six tools keeps what the old step had: crates the tools have in common are compiled once. Leaving the variable unset for the step would also work (cargo then builds each tool in a temporary dir it removes), but compiles those crates once per tool. |
| The `RUN` removes `${CARGO_HOME}/registry` whole, not only `registry/cache` | The 735 MB of the report are the unpacked sources (682 MB) and the index (54 MB) of the tools' dependencies. Nothing later reads them: the warm build of a baked-in repository fetches its own, after this layer. |
| The `ENV CARGO_TARGET_DIR` stays where it is | It is the value every later step and every sandbox must see, and it shares an `ENV` with `CARGO_HOME`, which the rustup step needs. `tests/test-tools.sh` now checks the value, so a fix that drops it fails. |
| The install `RUN` ends with `test ! -e "${CARGO_TARGET_DIR}"`; `tests/test-tools.sh` checks, in a generic image only, that the shared target dir and the registry are empty | Only right after the install is the expectation exact for every image: nothing has created the shared target dir yet. A baked-in repository's warm build fills it and the registry afterwards, with the tools' own crates when the repository is one of them or depends on one (Codex review), so an image check by name rejected correct images; a generic image builds nothing after the install, so there the check needs no names. The first version looked for the six tools by name in both dirs. |
| Prebuilt binaries are not part of this change | The task offers them as a second option whose gain is build time, not image content. It is a different trade: binaries from six projects' release pages instead of crates.io sources built with their lockfiles, through a new build-time tool (`cargo-binstall`) or six URL schemes. `findings.md` has what a follow-up needs. |

## Errors Encountered

| Error | Attempt | Resolution |
|-------|---------|------------|
| `tests/validate-workflows.sh` exits 1: "fabro not installed" | 1 | Not from this change, which touches no `.fabro` or `workflow.toml`: the sandbox has no `fabro` binary, and the task forbids installing tools over the network. The three tests the script runs before `fabro validate` passed (pipeline order, review loop, logical commits). |
| First image check was `[ ! -e "$CARGO_TARGET_DIR/release" ]` | 1 | Replaced before it was committed: a baked-in repository whose warm-up builds release code (an install script that runs `wasm-pack build`) would fail it on a correct image. The check then looked for the tools by name; the decision on the install's closing `test` above says what replaced it. |

## Notes on the acceptance criteria

All met, with these limits on what was verified here:

- No image was built: the sandbox has no docker daemon, so `docker/build.sh` and
  `tests/test-image.sh` did not run. The changed `RUN` was taken from the Dockerfile as it
  stands and replayed under a scratch `CARGO_HOME`, with the environment the Dockerfile has
  at that step (the image-wide `CARGO_TARGET_DIR` pointed at a scratch dir, no
  `RUSTC_WRAPPER`). `progress.md` has the result.
- The new checks of `tests/test-tools.sh` ran against that result, against this sandbox (an
  image built before the change, where they fail) and against fixture dirs; the whole of
  `tests/test-tools.sh` did not run, since it needs the image.
- `tests/validate-workflows.sh` stopped at `fabro validate`: there is no `fabro` binary in the
  sandbox. The change touches no workflow.
