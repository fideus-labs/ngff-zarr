# Task plan: reorder two layers for the build cache

## Goal

Two layers of `docker/Dockerfile` stand where Docker's cache redoes work that did not change:

- `COPY docker/rootfs/ /` stands above the clone of the target repository and its warm build,
  so an edit to any helper redoes the warm build, a full build for a Rust repository.
- The agents layer reruns whenever the host's `claude` or `codex` moves (`build.sh` passes the
  host's version as a floor), and the CodeRabbit CLI, Serena and cocoindex-code (6.3 GB) are
  installed below it, though none of them needs an agent.

Copy only what the clone and the warm build run before them and the rest of `docker/rootfs/`
after, and install the agents below CodeRabbit, Serena and cocoindex-code.

## Current Phase

All phases complete

## Next Step

None; hand over to verification. An image build (`docker/build.sh && tests/test-image.sh`)
and hadolint are the checks this sandbox could not run.

## Phases

### Phase 1: Survey
**Status:** complete

Read the Dockerfile, `docker/build.sh`, `tests/test-build.sh` and the docs that describe the
layers. Find out whether the CodeRabbit installer, `serena init` or the cocoindex-code install
use Claude Code or Codex, and what of `docker/rootfs/` the clone and the warm build use.

### Phase 2: Dockerfile
**Status:** complete

Move the agents section into the last stage, below the target stages. Copy the files the
clone and the warm build need ahead of them, and `docker/rootfs/` after the warm build.

### Phase 3: Tests
**Status:** complete

`tests/test-build.sh` holds the order, since CI builds no image.

### Phase 4: Document
**Status:** complete

`docs/setup.md`, `docs/testing.md`, AGENTS.md.

### Phase 5: Verify
**Status:** complete

The repository checks in AGENTS.md that this change touches, the new checks against the old
order, and whatever of the build this sandbox can replay.

## Acceptance criteria

Met by the Dockerfile's order as `tests/test-build.sh` reads it, not by a build: the sandbox
has no Docker daemon (see `findings.md`).

- [x] An edit to a helper under `docker/rootfs/`, other than the files the clone and the warm build use, changes no layer above the warm build. The only `COPY` lines of `docker/rootfs/` above it name `ssh_known_hosts` and `fidfab-warm-cache`.
- [x] The clone and the warm build still have what they use from `docker/rootfs/`: the host keys above the clone, `fidfab-warm-cache` (`--chmod=0755`) above the warm build, which names no other file of `docker/rootfs/`.
- [x] The image still gets every file of `docker/rootfs/`, executable where it was, before `fidfab-doctor` writes the manifest: `COPY docker/rootfs/ /` and its `chmod` are unchanged, below the warm build and above the manifest step.
- [x] A changed `CLAUDE_CODE_VERSION` or `CODEX_VERSION` changes no layer that installs the CodeRabbit CLI, Serena or cocoindex-code: the agents are in the last stage, below all three.
- [x] The agents, their config files, the skills and the ponytail plugin are installed as before, in the same order among themselves. Comments aside, the Dockerfile's lines are the old ones plus the two early `COPY` lines.
- [x] `tests/test-build.sh` fails on the old order of either layer, and passes on the new one (the merge base's Dockerfile and the reordered copies `progress.md` lists).
- [x] The documentation says what a helper edit and an agent bump rebuild (`docs/setup.md` step 4, `docs/testing.md`, AGENTS.md).
- [x] `tests/test-build.sh` (83 checks), `shellcheck -S warning`, `node --check tests/acp-smoke.mjs` and `scripts/sync-components.sh --check` pass. No `.fabro` or `workflow.toml` changed; `fabro` is not in the sandbox, so `tests/validate-workflows.sh` was not run.

## Decisions Made

| Decision | Reason |
|----------|--------|
| `ssh_known_hosts` is copied ahead of the clone as well as `fidfab-warm-cache` | An SSH clone checks GitHub's host key against it. The task names only the helper; that alone would fail the build for a private repository. |
| Both files stand above the clone, not the helper between the clone and the warm build | As the task words it, and an edit to `fidfab-warm-cache` then warms a fresh clone. A clone is cheap beside the warm build. |
| The early copy of `fidfab-warm-cache` has `--chmod=0755` | The `chmod +x` of the helpers is now below the warm build, and the Dockerfile does not rely on the checkout's modes. |
| `COPY docker/rootfs/ /` stays whole and copies the two files again | A new file under `docker/rootfs/` then needs no change to the Dockerfile; the two files are a few kilobytes. `COPY --exclude` needs a newer Dockerfile syntax than the `1.7` the file pins. |
| The agents are the first step of the last stage | cocoindex-code is installed in the target stages, which are built on `base`: nothing in `base` can be below it. |
| The clone and the warm build stay below the agents | Moving them above would save the warm build on an agent bump, and reinstall the agents, the skills and the plugin for another repository. Not asked for; noted in `findings.md`. |
| The order is tested as text, in `tests/test-build.sh` | CI builds no image, and that test already reads the Dockerfile's stages and steps. |

## Errors Encountered

| Error | Attempt | Resolution |
|-------|---------|------------|
| None | | |
