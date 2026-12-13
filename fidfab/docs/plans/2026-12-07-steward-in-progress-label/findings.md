# Findings

- Nothing in the repository touched labels before this change: no helper, prompt or test.
- `large` opens its pull request with its own `commit` and `pr` nodes, not through
  `commit-and-pr.fabro`. The steward is the one stage all four workflows run right after the
  pull request is open, and `tests/test-logical-commits.sh` already holds every workflow to
  `steward -> history` and nothing else.
- `tests/test-logical-commits.sh` compares the edges of `logical-commits.fabro` as strings
  (`verify -> done`, `record -> done   [condition="outcome=failed"]`, `green -> done`): a node
  put before `done` changes those lines of the test with the graph.
- The run's GitHub token has no `workflow` scope, so a commit that touches
  `.github/workflows/` cannot be pushed (findings of 2026-11-17-logical-commits). New checks
  therefore go into test scripts CI already runs.
- This repository's CI runs on `pull_request` with the default activity types (opened,
  synchronize, reopened), so a label does not start it. A repository whose workflows list
  `labeled` or `unlabeled` gets a run from each of the two stages.
- `fidfab-pr-wait` listens for reviews, merge conflicts and check suites only. A label event
  does not end a wait, and the run adds and removes the label outside the steward's loop
  anyway.
- `fabro graph` draws an imported component as one node, so the two new nodes do not show in
  `docs/graphs/*.svg`: `small`, `medium` and `verify` render byte for byte as committed.
  `large.svg` renders with one ellipse a pixel wider than the committed file (`rx` 117.57
  against 116.29), from the tree before this change as well as after it: the committed file
  was edited by hand on 2026-12-04. Left as it is.
- Probe runs on 2026-12-07 (Fabro 0.423.0-nightly.0, a throwaway server under a scratch
  `HOME`, the `local` environment): a workflow that imports the real `pr-steward.fabro` and
  `logical-commits.fabro`, with `on_failure="exit"`, the real `fidfab-pr-label`, and stubs for
  `gh` (which kept the pull request's labels in a file), `fidfab-pr-status` and
  `fidfab-history-tree` (whose `record` failed, the one way past the rewrite agent). All five
  runs ended `SUCCEEDED`:
  - the label on, then off: `label create`, the POST, the DELETE, in that order;
  - GitHub refusing the POST: `mark` failed with `gh`'s error after one attempt, the status
    check ran, `unmark` found no label to remove;
  - GitHub refusing the DELETE: `unmark` failed, the run ended through `done` all the same,
    the label stayed;
  - a steward that did not end on `done` (`no-pr`): `green` led straight to `unmark`;
  - no `fidfab-pr-label` on the `PATH`, as in an image older than the workflow: both stages
    failed with exit status 127 and the run went on.
  Not reached: `verify -> unmark` and the alarm's `[A]`, which lie behind the rewrite agent.
- In the `local` environment with `[run.clone] enabled = false` a stage's directory is an
  empty folder, not a git checkout. A probe of a helper that asks git for the branch needs
  `GIT_DIR` in `[run.environment.env]`.
- `fabro run --dry-run --auto-approve` of `small` does not get past the preflight: its output
  shows the walls gate reached and the probes run again, over and over, until
  `max_node_visits` ends the run. Presumably a dry run gives no node a routing label, so the
  verdict takes its fallback (`down`) and the auto-approved gate re-checks. A dry run is no
  way to walk a workflow to its steward.
- With credentials GitHub rejects (this stage's `GITHUB_TOKEN` answered HTTP 401 to every `gh`
  call when tried, 2026-12-07, gh 2.106.1), the helper fails with `gh`'s error and does not
  take it for a missing pull request. `gh api` prints an error's response body to stdout and
  `gh: <message> (HTTP <n>)` to stderr: the helper drops stdout, so the stage shows the line.
  The same attempt showed `{owner}/{repo}` resolving to the run's repository in the sandbox.
- Not verified against GitHub, since nothing here could or should write to a real pull
  request, and the token could not even read: that the REST calls behave as its documentation
  and common use have them (POST `issues/<n>/labels` adds, and creates a label the repository
  lacks; DELETE `issues/<n>/labels/<name>` removes; Issues or Pull requests write permission
  is enough for both and for creating a label), and that label names are told apart without
  regard to case. If the last is wrong, a label created in another case only makes the add
  or the removal fail visibly; the run goes on.
