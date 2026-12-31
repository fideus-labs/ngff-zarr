# Progress

- 2026-12-30: Read the issue, step 1 of the prompt, its tests and the documentation. Plan written.
- 2026-12-30: Tests for the issue's case and for the reverse one in `tests/test-pr-steward.sh`. With
  the listing as it was, the two checks of the issue's case fail; with the new one, all 893 pass.
- 2026-12-30: Prompt, `docs/workflows.md`, `docs/testing.md`, AGENTS.md; components synced.
- 2026-12-30: The parts of `tests/validate-workflows.sh` (each of its tests, and the rest with the
  pinned Fabro 0.457.0-nightly.0, side by side), `tests/test-pr-steward.sh`, the effort level, fork
  state, build, bootstrap, setup, review wrapper and Codex model tests, `sync-components.sh --check`,
  `shellcheck` and `node --check` pass.
- 2026-12-30: Coverage check: a mutation that dropped `--full-history` from the sandbox's listing passed the
  tests, so `tests/test-pr-steward.sh` has a commit behind a merge that took nothing from it; all 894 pass.
- 2026-12-30: Reviews: three passes of the review loop, the last without a change. The personal-data
  audit led to a sentence in `docs/workflows.md`: a new commit leaves a secret or personal data in the
  history, so GitHub's branch needs rewriting as well, and the secret revoking.
- 2026-12-30: Before the commit: `tests/validate-workflows.sh`, `tests/test-pr-steward.sh` (894 pass), the
  effort level and fork state tests, `sync-components.sh --check` and `shellcheck` pass.
