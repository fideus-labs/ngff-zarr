# Task plan: switch Codex from the terra model to astra

## Goal

Every Codex stage in fidfab (preflight probe, review, roadmap critique, personal-data decision)
runs on OpenAI's astra model instead of terra: the `fidfab-codex-acp` alias and its default
model ID, the baked Codex config, the workflows, tests and documentation.

## Current Phase

All phases complete

## Next Step

None in this stage. After the merge, rebuild the image (`docker/build.sh && tests/test-image.sh`)
before the next run: an image built before this change does not know the `astra` alias
(`findings.md`).

## Phases

### Phase 1: Study
**Status:** complete

Find every terra reference and the astra model ID the installed Codex knows.

### Phase 2: Implement
**Status:** complete

Rename the alias and the override variable, change the default model ID, update the
components and the `large` workflow, sync the component copies, update the tests, the
documentation and the rendered graph.

### Phase 3: Verify
**Status:** complete

Run the checks AGENTS.md requires and ask the real Codex for the new model through the
wrapper.

## Acceptance criteria

- [x] `fidfab-codex-acp --model astra` (and no `--model`) resolves to `gpt-6.2-astra`;
      `FIDFAB_MODEL_ASTRA` overrides it.
- [x] `--model terra` fails with exit 64 and a message that names astra, as `--model luna`
      does; a set `FIDFAB_MODEL_TERRA` is ignored with a warning.
- [x] `docker/config/codex-config.toml` defaults to `gpt-6.2-astra`.
- [x] Every Codex node in `components/` and the workflows passes `--model astra`; no terra
      reference remains outside the wrapper's rejection, its tests, the documentation of that
      rejection and the earlier plan records.
- [x] `tests/test-codex-model.sh` and `tests/test-model-aliases.sh` cover the new alias and the
      rejection of the old one.
- [x] README, `docs/setup.md`, `docs/workflows.md`, `docs/testing.md`, AGENTS.md and
      `docs/graphs/large.svg` name astra. The graph was edited by hand, not rendered
      (`findings.md`).
- [x] `tests/validate-workflows.sh`, `scripts/sync-components.sh --check`,
      `tests/test-effort-levels.sh`, `tests/test-model-aliases.sh`, `tests/test-codex-model.sh`,
      `tests/test-review-wrappers.sh`, `shellcheck -S warning` and
      `node --check tests/acp-smoke.mjs` pass.
- [x] The real Codex answers a prompt on `gpt-6.2-astra` through the changed wrapper.

Not run: `docker/build.sh && tests/test-image.sh`. The sandbox has the docker CLI but no
daemon, so the image with the new wrapper and config was not built or tested here.

## Decisions Made

| Decision | Rationale |
|----------|-----------|
| Default model ID `gpt-6.2-astra` | The task names no generation. The installed Codex lists two astra models; it calls `gpt-6.2-astra` its most capable and `gpt-6-astra` the previous generation. See `findings.md`. |
| Rename the alias and `FIDFAB_MODEL_TERRA` to `astra` and `FIDFAB_MODEL_ASTRA`; reject `--model terra`, warn on the old variable | What the move from luna to terra did (`docs/plans/2026-11-17-luna-to-terra/`). An alias that kept the name `terra` would name another model than it runs, and a pin meant for terra would otherwise select the model of the astra stages. |
| Install `fabro` into `~/.fabro` of the sandbox for `fabro validate` | The change edits `.fabro` files, for which AGENTS.md requires `tests/validate-workflows.sh`, and the script cannot finish without `fabro`. Installed as CI does: the installer the script names, read first, then `fabro upgrade --prerelease`. Nothing in the repository changed by it. |

## Errors Encountered

| Error | Attempt | Resolution |
|-------|---------|------------|
| `tests/validate-workflows.sh` exits 1: "fabro not installed" | 1 | Installed Fabro 0.423.0-nightly.0 into `~/.fabro/bin` (see the decision above); the script then passes. |
