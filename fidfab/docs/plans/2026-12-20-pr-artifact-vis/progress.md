# Progress

## 2026-12-20

- Read the pull request stage, the steward, the history rewrite, the helpers and the tests
  that pin them; read GitHub's artifact pages and its OpenAPI description (`findings.md`).
- Wrote the plan.
- Wrote the helper: `docker/rootfs/usr/local/bin/fidfab-pr-summary`,
  `docker/rootfs/usr/local/lib/fidfab/pr_summary.py` and `pr-summary.schema.json`.
- Wrote `components/pr-summary.fabro` and `components/prompts/pr-summary.md`; imported the
  component twice in the four workflow graphs; added the inputs `pr_summary` and
  `summary_evidence` and the `fidfab-settle-summary` hook to the four `workflow.toml`; the
  steward's `wait` node settles the summary as it starts to listen (in the background, beside
  the listener, since the Claude review) and again when the wait ends (its timeout is 195
  minutes for that), and neither edits the description for the checks' progress alone;
  synced the copies.
- Wrote `tests/test-pr-summary.sh` and ran it from `tests/validate-workflows.sh`; adapted
  `tests/test-pipeline-order.sh` (the summary's two places) and `tests/test-tools.sh` (the
  helper in the image).
- Wrote `docs/pr-summary.md` and the example in `docs/examples/pr-summary/` (pull request
  #65, and a producer to copy); updated README, `docs/workflows.md`, `docs/testing.md`,
  `docs/limitations.md`, `docs/github-token.md`, CONTRIBUTING.md and AGENTS.md.

## Checks run at the end, all passing

| Check | Result |
|---|---|
| `tests/test-pr-summary.sh` | 328 checks, `pr summary: OK` |
| `tests/validate-workflows.sh` (Fabro 0.447.0-nightly.0, the pinned release) | the four workflows `Validation: OK`; runs the summary test too |
| A broken label in `pr-summary.fabro`, put back afterwards | `tests/validate-workflows.sh` fails, as it should |
| `scripts/sync-components.sh --check` | in sync |
| `tests/test-pipeline-order.sh`, `test-logical-commits.sh`, `test-review-loop.sh`, `test-workflow-toml.sh`, `test-effort-levels.sh`, `test-fork-state.sh`, `test-model-aliases.sh`, `test-fabro-version.sh` | pass |
| `tests/test-pr-steward.sh`, `test-build.sh`, `test-setup.sh`, `test-bootstrap.sh`, `test-review-wrappers.sh`, `test-codex-model.sh` | pass |
| `shellcheck -S warning` on every script, the new ones included; `node --check tests/acp-smoke.mjs` | clean |
| Dry run on pull request #65's two commits, with and without the written explanation | reports rendered, nothing sent |

Not run: `docker/build.sh && tests/test-image.sh` (the sandbox has no Docker daemon), so the
two lines added to `tests/test-tools.sh` ran only by hand, outside an image.
