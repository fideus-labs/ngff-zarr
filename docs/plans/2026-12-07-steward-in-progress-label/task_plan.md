# Task plan: a steward-in-progress label on the pull request

## Goal

After the pull request has been opened, put a `steward-in-progress` GitHub label on it. Take
it off after the commit history rewrite. While the label is on, the run still pushes to the
branch, answers reviews and force-pushes the rewritten history; the label says so to whoever
looks at the pull request.

## Current Phase

All phases complete

## Next Step

None; hand over to verification. What this sandbox could not do: build the image
(`docker/build.sh && tests/test-image.sh`) and set the label on a real pull request.

## Phases

### Phase 1: Survey
**Status:** complete

Read the steward and history rewrite components, their helpers and tests, and what the
repository knows about failed nodes, checkpoints and the token's permissions.

### Phase 2: Helper
**Status:** complete

`docker/rootfs/usr/local/bin/fidfab-pr-label add | remove`, with tests against the stubbed
`gh` of `tests/test-pr-steward.sh`.

### Phase 3: Graphs
**Status:** complete

A node at the start of `pr-steward.fabro` and one before `done` in `logical-commits.fabro`,
the vendored copies, and the graph checks in `tests/test-pr-steward.sh` and
`tests/test-logical-commits.sh`.

### Phase 4: Document
**Status:** complete

README, `docs/workflows.md`, `docs/github-token.md`, `docs/testing.md`,
`docs/limitations.md`, AGENTS.md, the permission comments of each `workflow.toml`,
`docs/graphs/*.svg`.

### Phase 5: Verify
**Status:** complete

The repository checks in AGENTS.md, `fabro validate`, and a probe run of the two nodes if a
throwaway Fabro server can be had in the sandbox.

## Acceptance criteria

- [x] In every workflow, the first stage after the pull request is open puts the label `steward-in-progress` on it, creating the label in a repository that lacks it.
- [x] The label is taken off after the history rewrite, on every way through `logical-commits.fabro` (rewritten, left as it was, alarm acknowledged).
- [x] Neither stage can end a run or hold up the steward: a label that cannot be set or removed fails its stage visibly and the run goes on.
- [x] Both are done when there is nothing to do: no pull request, a label already on, a label not on.
- [x] Tests cover the helper and the wiring of both nodes, and run in CI without a change to `.github/workflows/`.
- [x] The documentation says what the label means, when it comes off, when it stays, and which token permission it uses.
- [x] `tests/validate-workflows.sh`, `scripts/sync-components.sh --check`, `shellcheck -S warning` and the tests AGENTS.md names for the changed files pass.

## Decisions Made

| Decision | Rationale |
|----------|-----------|
| A helper, `fidfab-pr-label`, run by script nodes, not a line in an agent's prompt | A script does the same thing every run and can be tested against a stubbed `gh`; `gh pr create --label` fails for a label the repository lacks. |
| The label goes on at the start of `pr-steward.fabro`, not in `commit-and-pr.fabro` | `large` opens its pull request with its own nodes; the steward is the stage every workflow runs next after the pull request is open, and the label is the steward's. |
| The label comes off in `logical-commits.fabro`, in a node before `done` | AGENTS.md: a workflow that imports the steward imports `logical-commits.fabro` as its only successor, so the two nodes are always paired and no workflow graph changes. Before `done`, so that `done -> exit` stays the only edge into `exit`. |
| It comes off on every way through the component, not only after a rewrite | The label says the run is still at work on the pull request. When the steward ended otherwise (no pull request, an incomplete reply preview) or the alarm was acknowledged, it no longer is. |
| A graph node, not the `run_complete` hook after `fidfab-history-tree trim` | A hook's output is not kept and its failure shows only in `fabro events` (AGENTS.md); a stage is seen in the run. The cost: the label comes off a few empty checkpoints and the trim's force-push before the branch is final, so the docs tell whatever acts on the label's removal by itself to wait for the end of the run (Claude review). |
| Each node has an `outcome=failed` edge to where its plain edge leads, and `retry_policy="none"`; the helper tries three times, 10 s apart | The graphs set `on_failure="exit"`, so without the edge a label that cannot be set would end the run. One failure per run stays far from the circuit breaker's three, which the helper's own tries do not touch. Each stage runs once, so a 502 would leave the label as it was for good (Claude review); each try reads the labels afresh, so a change that went through unanswered is not asked for again. |
| REST through `gh api`, not `gh pr edit --add-label` | The REST calls have documented permissions (Issues or Pull requests, write, which the runs already have) and need no lookup of the label's id. |
| The helper creates the label first (`gh label create`), and goes on after a failed create only when the label exists (`gh api repos/{owner}/{repo}/labels/<name>`, exact and without regard to case; `gh label list --search` matches any word); otherwise it tries again | A label the REST call creates on the fly is grey and has no description; a person who meets it should be able to read what it means, and no later run describes a label that is already on. It mostly exists already, and then the create fails, which is not of interest. |
| The match of the label on the pull request ignores case, and the removal names the label as the pull request has it | GitHub tells labels apart without regard to case, so a label a person created as `Steward-In-Progress` is this one. Matched exactly, `remove` would report nothing to remove and leave it on. |
| `docs/graphs/*.svg` are not re-rendered | `fabro graph` draws an import as one node: three of the four render byte for byte as committed, and `large.svg` differs by a hand edit of 2026-12-04, before this change as after (see `findings.md`). |
| Install `fabro` into `~/.fabro` of the sandbox, and run a throwaway server under a scratch `HOME` | The change edits `.fabro` files, for which AGENTS.md requires `tests/validate-workflows.sh`, and the script cannot finish without `fabro`. Installed as CI does and as the plan of 2026-12-04-astra did: the installer the script names, read first, then `fabro upgrade --prerelease`. The server was for the probe runs; it is stopped and its `HOME` deleted. Nothing in the repository changed by either. |
| The tests go into `tests/test-pr-steward.sh` and `tests/test-logical-commits.sh` | The run's token cannot push a change to `.github/workflows/` (findings of 2026-11-17-logical-commits), and CI runs both already. The first has the `gh` stub. |

## Errors Encountered

| Error | Attempt | Resolution |
|-------|---------|------------|
| `tests/validate-workflows.sh` exits 1: "fabro not installed" | 1 | Installed Fabro 0.423.0-nightly.0 into `~/.fabro/bin` (see the decision above); the script then passes. |
| Probe runs: both label stages fail with `fatal: not a git repository` | 1 | The `local` environment's stage directory is an empty folder when the run clones nothing. `GIT_DIR` in the probe's `[run.environment.env]` pointed git at the scratch repository; the runs were repeated. |
| A dry run of `small` ends `FAILED` in the preflight | 1 | Not from this change: a dry run does not get past the preflight's gate (see `findings.md`). Dropped; the probe runs of the two components are the check. |
| Read-only checks against GitHub (`gh api`, `gh pr view`) answer HTTP 401, "Bad credentials" | 1 | The stage's `GITHUB_TOKEN` was not accepted when tried (`git ls-remote origin` worked). Not worked around: what GitHub does with the calls is listed as not verified in `findings.md`. |

## Notes on the acceptance criteria

All met, with these limits on what was verified here:

- Nothing was written to GitHub, and nothing could be read from it (the errors above). The
  helper ran against the stubbed `gh` of `tests/test-pr-steward.sh` and, in the probe runs,
  against a stub that kept the labels; against the real `gh` only its failure with rejected
  credentials was seen. `findings.md` lists what is taken from GitHub's documentation.
- The two nodes ran in probe runs of the real components on a throwaway Fabro server (the
  `local` environment, script nodes only). The ways to `unmark` that lie behind the rewrite
  agent (`verify -> unmark`, the alarm's `[A]`) are held by `tests/test-logical-commits.sh`
  and `fabro validate` only.
- No image was built: the sandbox has no Docker daemon, so `docker/build.sh` and
  `tests/test-image.sh` did not run, and neither did the one changed line of
  `tests/test-tools.sh` (it looks for `fidfab-pr-label` in the image). The Dockerfile copies
  `docker/rootfs/` whole and makes every `fidfab-*` executable, so the helper needs no line
  there.
- hadolint is not in the sandbox; the change does not touch the Dockerfile.
