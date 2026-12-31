# Progress

- 2026-12-30: Plan written after reading issue #77, the entry in `docs/limitations.md`, the section
  it links to in `docs/workflows.md` and the takeoff prompt's lookup.
- 2026-12-30: Entry reworded in `docs/limitations.md`.
- 2026-12-30: `tests/validate-workflows.sh` passes every offline test, then exits 1 because `fabro`
  is not installed, so `fabro validate` did not run. `scripts/sync-components.sh --check`,
  `tests/test-pr-steward.sh`, `tests/test-effort-levels.sh`, `shellcheck -S warning` on the shell
  scripts, `node --check tests/acp-smoke.mjs` and `git diff --check` pass. Each link from
  `docs/limitations.md` into `docs/workflows.md` has its heading.
