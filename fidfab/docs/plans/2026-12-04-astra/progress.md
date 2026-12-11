# Progress

## 2026-12-04

- Located the terra references: the wrapper, the Codex config, three components
  (`codex-review`, `preflight`, `personal-data-audit`), the `large` workflow, five tests,
  README, three documents under `docs/`, AGENTS.md and `docs/graphs/large.svg`.
- Read the astra model IDs from the installed Codex's model list (`findings.md`).
- Renamed the alias `terra` -> `astra` and `FIDFAB_MODEL_TERRA` -> `FIDFAB_MODEL_ASTRA`, default
  `gpt-6.1-terra` -> `gpt-6.2-astra`, in the wrapper and the Codex config. The wrapper rejects
  `--model terra` as it does `--model luna` and warns on either old variable.
- Changed the four Codex nodes (label, class, `--model`) in `components/` and the `large`
  workflow and ran `scripts/sync-components.sh`.
- Tests: `test-codex-model.sh` checks the new alias, the rejection of both former aliases, the
  warning for both former variables and that no warning is printed without one;
  `test-model-aliases.sh` has `terra` among the removed aliases; `test-codex-acp.sh`,
  `test-image.sh` and the fixture of `test-effort-levels.sh` name astra.
- Documentation: README, `docs/setup.md`, `docs/workflows.md`, `docs/testing.md`, AGENTS.md;
  `docs/graphs/large.svg` by hand.

## Verification

| Check | Result |
|-------|--------|
| `tests/test-codex-model.sh` (repository wrapper and config) | pass, 25 checks; against the image's wrapper and config, built before the change, 14 fail as they should |
| `tests/test-model-aliases.sh` | pass, 21 checks |
| `tests/test-effort-levels.sh` | pass, 35 agent nodes |
| `tests/test-review-wrappers.sh`, `tests/test-fork-state.sh`, `tests/test-pr-steward.sh` | pass |
| `tests/validate-workflows.sh` (alias check, pipeline order, review loop, logical commits, sync check, `fabro validate` of the four workflows) | pass with Fabro 0.423.0-nightly.0 |
| `scripts/sync-components.sh --check` | pass |
| `shellcheck -S warning` on the scripts CI lists | pass |
| `node --check tests/acp-smoke.mjs` | pass |
| `tests/acp-smoke.mjs` through the repository wrapper, `--model astra --effort low`, real credentials | pass; the Codex session names `gpt-6.2-astra` |
| `docker/build.sh && tests/test-image.sh` | not run: no docker daemon in the sandbox |
