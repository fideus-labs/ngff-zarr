# Progress

## 2026-12-17

- Read the changelog, GitHub's two pages on artifacts, the `gh-pr-artifact` extension's README
  and client, and the REST endpoints in GitHub's OpenAPI description (`findings.md`).
- Found the one place that posts the records: step 5 of `components/prompts/pull-request.md`.
- Probed the endpoint with the run's token and the image's `gh`, without creating an artifact
  (`findings.md`).
- Changed `components/prompts/pull-request.md`: a new step 3 publishes the records with
  `gh api`, before the description is written, so that the description can link the artifact;
  synced the four vendored copies. `tests/validate-workflows.sh` passes with the Fabro
  release CI is pinned to (0.447.0-nightly.0, installed with `scripts/fabro-version.sh
  install`).
- Added the check to `tests/test-pipeline-order.sh`, with nine fixtures. Against the prompt
  as it was it fails on all four rules; with a `commit_oid` added to the changed prompt, or
  the link dropped from the description, on that rule alone; a prompt wrapped otherwise
  passes.
- shellcheck found the new block's `records` assigned over the array of that name the test
  already has; renamed to `taken`.
- Documented it: a section of its own in `docs/workflows.md` (where the records are, what a
  reviewer enables, why no commit, what publishing again does, the comment where GitHub
  refuses), the README's component table, the token table and the two places of
  `docs/github-token.md` that named the comment, `docs/limitations.md` (no live run has
  published one yet), `docs/testing.md`, AGENTS.md (the test's rule, and what was learned
  of the endpoint) and the permission comment of the four `workflow.toml`.
- Ran the checks: `scripts/sync-components.sh --check`, `tests/validate-workflows.sh` (all
  four workflows `Validation: OK`), `test-setup`, `test-bootstrap`, `test-build`,
  `test-pr-steward`, `test-review-wrappers`, `test-fork-state`, `test-effort-levels`,
  `test-model-aliases`, `shellcheck -S warning` and `node --check tests/acp-smoke.mjs` all
  pass.
- Open: an artifact published on a real pull request (`task_plan.md`, next step).
