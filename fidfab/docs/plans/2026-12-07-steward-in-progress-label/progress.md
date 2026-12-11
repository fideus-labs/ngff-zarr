# Progress

- 2026-12-07: Plan written after reading `pr-steward.fabro`, `logical-commits.fabro`,
  `commit-and-pr.fabro`, the four workflow graphs, `fidfab-pr-status`, `fidfab-pr-reply`,
  `fidfab-pr-wait`, `fidfab-history-tree`, `fidfab-state` and the tests that hold the two
  graphs (`tests/test-pr-steward.sh`, `tests/test-logical-commits.sh`).
- 2026-12-07: `docker/rootfs/usr/local/bin/fidfab-pr-label` written (`add`, `remove`), with 35
  checks in `tests/test-pr-steward.sh` against its `gh` stub, which now logs the label calls.
- 2026-12-07: `mark` is the first node of `pr-steward.fabro`, `unmark` the node before `done`
  in `logical-commits.fabro`; each has an `outcome=failed` edge to where it leads anyway.
  Copies synced. `tests/test-pr-steward.sh` holds the steward's side (6 checks),
  `tests/test-logical-commits.sh` the rewrite's (three edge checks changed, four added).
- 2026-12-07: Twenty mutations of the helper and the two graphs on scratch copies of the tree
  (case-sensitive match, a second add, a blind remove, a missing pull request as a failure,
  swallowed errors, no create, GitHub's answer in the output, the usage exit code; either
  node off its edges, either failure edge gone, the wrong command, an edge past `unmark`):
  each fails one or more of the new checks.
- 2026-12-07: README, `docs/workflows.md` (a section on the label), `docs/github-token.md`,
  `docs/testing.md`, `docs/limitations.md`, AGENTS.md and the `issues` comment of each
  `workflow.toml` updated; `tests/test-tools.sh` looks for the helper in the image.
- 2026-12-07: Fabro 0.423.0-nightly.0 installed into `~/.fabro` as CI does.
  `tests/validate-workflows.sh` passes: the four workflows validate with the two nodes.
- 2026-12-07: Graphs rendered on a throwaway server: `small`, `medium` and `verify` are byte
  for byte the committed files, `large` differs as it did before the change. None committed.
- 2026-12-07: Five probe runs of the real `pr-steward.fabro` and `logical-commits.fabro` with
  the real helper and a stubbed `gh` (see `findings.md`): the label on and off, each stage
  refused by GitHub, a steward that did not end green, an image without the helper. Every run
  ended `SUCCEEDED`; a failed label stage showed as failed and the next stage ran. Server
  stopped, scratch `HOME` deleted.
- 2026-12-07: The real `gh` in this sandbox answered HTTP 401 to read-only calls, so nothing
  about GitHub's side was checked; the helper failed on it with `gh`'s error, as it should.
- 2026-12-07 (Claude review): `fidfab-pr-label` tries three times, 10 s apart, reading the
  labels afresh each time; the docs no longer say that a fork takes the label off (`fabro fork`
  makes a new run on a branch of its own), and tell automation to wait for the end of the run.
- 2026-12-07 (Claude review, pass 2): `fidfab-pr-label remove` fails when HEAD is on another
  branch than the one `fidfab-history-tree record` wrote down, as `verify` does, instead of
  reading that branch's pull request; the docs say a pull request without the label is not
  therefore one to merge (it also comes off after an acknowledged alarm).
- 2026-12-07 (Claude review, pass 3): two gaps in the tests, no change to the helper.
  `tests/test-fork-state.sh` forks a run after the history rewrite was recorded, and
  `fidfab-pr-label remove` there must restore `.fidfab/` and fail on the recorded branch.
  `tests/test-pr-steward.sh` counts the reads of a pull request that cannot be read: three.
  Each check fails with the line it guards taken out (the restore, the `continue`).
- 2026-12-07 (Claude review, pass 4): after a failed create, `fidfab-pr-label` asks GitHub for
  the label by its name (`gh api repos/{owner}/{repo}/labels/<name>`: the label in any case,
  else a 404), not `gh label list --search`, which matches any word of the query in names and
  descriptions and returns 30. The stub answers that call as GitHub does, a 404 with its body
  on stdout, where it answered a search that matched nothing with another label; a check that
  went by gh's output, not its exit status, passed against it.

## Verification

| Check | Result |
|-------|--------|
| `tests/validate-workflows.sh` (alias check, pipeline order, review loop, logical commits, hooks, sync check, `fabro validate` of the four workflows) | pass with Fabro 0.423.0-nightly.0 |
| `scripts/sync-components.sh --check` | pass |
| `tests/test-pr-steward.sh` | pass, 187 checks (69 new) |
| `tests/test-logical-commits.sh` | pass |
| `tests/test-pipeline-order.sh`, `tests/test-review-loop.sh`, `tests/test-effort-levels.sh`, `tests/test-fork-state.sh`, `tests/test-model-aliases.sh`, `tests/test-codex-model.sh`, `tests/test-review-wrappers.sh`, `tests/test-bootstrap.sh`, `tests/test-setup.sh`, `tests/test-build.sh` | pass |
| Twenty mutations of the helper and the two graphs | each fails a new check |
| `shellcheck -S warning` on `scripts/*.sh`, `tests/*.sh`, `docker/build.sh`, `fidfab-*`, `gh` | clean |
| `node --check tests/acp-smoke.mjs`, `bash -n tests/test-tools.sh`, `git diff --check` | pass |
| `docker/build.sh && tests/test-image.sh` | not run: no Docker daemon in the sandbox |
