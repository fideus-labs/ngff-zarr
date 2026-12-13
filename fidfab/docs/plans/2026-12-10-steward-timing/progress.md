# Progress

- 2026-12-10: Issue #52 read. Survey of `pr-steward.fabro`, `logical-commits.fabro`, the
  three steward prompts and their partial, `fidfab-pr-reply`, `fidfab-pr-status`,
  `fidfab-state`, `fidfab-history-tree`, `tests/test-pr-steward.sh` and
  `tests/test-fork-state.sh`. Bundle, fetch and cherry-pick tried in a scratch repository.
  Plan written.
- 2026-12-10: `docker/rootfs/usr/local/bin/fidfab-pr-commits` written (`hold`, `restore`).
  `fidfab-pr-reply --preview` lists the held commits from the bundle and, apart from them,
  what changed on the branch since `pr-head`; the publish runs `fidfab-pr-commits restore`
  before `git push`. The preview's dry-run push no longer writes its output into `out`,
  the reviews directory's variable.
- 2026-12-10: `tests/test-pr-steward.sh`: the reply section rewritten around a hold, a
  revise round and an approval, with checkpoints pushed as Fabro pushes them; 241 checks,
  where there were 187. `tests/test-fork-state.sh`: held commits reach a fork.
- 2026-12-10: Prompts (`partials/steward-replies.md`, `pr-steward-revise.md`), the approve
  gate's label and the headers of `pr-steward.fabro` and `logical-commits.fabro`. Copies
  synced.
- 2026-12-10: 31 mutations of the two helpers, the prompts and the gate's label on scratch
  copies of the tree (no fetch, no reset, a bundle kept or written elsewhere, each refusal
  dropped, no abort, the publish without the restore, the preview by `@{u}`, without either
  list, with the checkpoints, with hashes; the prompts without either command): each fails
  one or more named checks, run again on the final tree. The first round showed four checks
  that could not fail (see the plan's errors); fixed.
- 2026-12-10: The helper works from the top of the checkout and passes over Fabro's hook
  context files, as the preview's list of uncommitted changes does; checks for both.
- 2026-12-10: `docs/workflows.md` (the approve gate, what the hold does not do, forks, the
  commit history), `docs/testing.md`, `docs/limitations.md`, README, AGENTS.md;
  `tests/test-tools.sh` looks for the helper in the image.
- 2026-12-10: Fabro 0.423.0-nightly.0 installed with `scripts/fabro-version.sh install`.
  Passing: `tests/validate-workflows.sh` (the four workflows validate; it runs the model
  alias, pipeline order, review loop, logical commits, Fabro pin and workflow.toml checks),
  `scripts/sync-components.sh --check`, `tests/test-pr-steward.sh`,
  `tests/test-fork-state.sh`, `tests/test-effort-levels.sh`, `tests/test-model-aliases.sh`,
  `tests/test-review-wrappers.sh`, `tests/test-setup.sh`, `tests/test-bootstrap.sh`,
  `tests/test-build.sh`, `shellcheck -S warning` on all shell scripts,
  `node --check tests/acp-smoke.mjs`.
- 2026-12-10: Not done here: a live run, a draft stage with the real agent (`claude -p`
  is not logged in from the stage's shell), the image build (no Docker daemon).
- 2026-12-10: Claude review. `fidfab-pr-status` writes the head's line of `pr-head` even when
  the pull request came without one, so the branch name cannot pass for the head;
  `fidfab-pr-commits hold` refuses a checkpoint Fabro could not push; `hold` and `restore`
  list the agent's subjects inert. The test's checkpoints carry the `Fabro-Run:` trailer, as
  Fabro's do. Four mutations (the old `pr-head` writer, no refusal, the refusal over the
  whole history, raw subjects) each fail named checks.
- 2026-12-10: Codex review, pass 2 of the review loop. `fidfab-pr-commits hold` puts the branch
  back with `git checkout --no-overwrite-ignore -B` (no hooks), which also refuses a local file
  in the way of one GitHub has; `fidfab-pr-reply` pushes to `origin` by name and checks with a
  fetch that origin has the commits before any reply; the preview names the commits listed as
  on the branch that GitHub does not have yet, or says it could not ask. Seven mutations (the
  old reset, the checkout with hooks or overwriting ignored files, the preview without the
  fetch or the note, the plain `git push`, no check after it) each fail named checks.
- 2026-12-10: Claude review, pass 2 of the review loop. The preview flags held commits that no
  longer apply (one `git merge-tree` per commit, as the restore picks them); the restore's
  failure says how to put them back by hand, ending with removing the bundle, and the hold's
  refusal over a bundle points there too; the partial tells the agent to follow it. The hold
  takes the commits above a checkpoint Fabro could not push and leaves the checkpoint, instead
  of refusing. A fork's NOT POSTABLE line says that neither approving nor typed feedback
  changes it, and a detached HEAD's names the branch to check out. Mutations (no conflict
  check, the newest or the oldest commit alone, trees not chained, the old messages, the hold
  over all of `origin/<branch>..HEAD`, no note of the checkpoint left) each fail named checks.
- 2026-12-10: CodeRabbit review, pass 2 of the review loop. The decision table's row on the
  helper had a `|` in a code span, which split the cell; reworded. The confirming re-run found
  that `fidfab-pr-commits` went on outside a checkout (`top=… && cd`, which `set -e` does not
  stop), so `restore` there said nothing was held and exited 0; the two are now separate
  commands, and a test checks that `restore` outside a checkout fails (the old line fails it).
- 2026-12-10: Codex review, pass 3 of the review loop. `fidfab-pr-commits hold` holds where its
  fetch fails (the commits above the newest checkpoint, and above what the last fetch saw),
  since the checkpoint's push may get through; the partial has the agent change and commit
  nothing where the helper is missing. `fidfab-pr-reply` takes the run's branch from `run.env`
  where `pr-head` has no branch line (an older image's) and refuses when neither names one, and
  refuses an `origin` whose push URLs are not its fetch URL alone before it puts anything back
  or pushes. Nine mutations (a hold that dies on a failed fetch, one that skips the checkpoint
  search offline or searches the whole history online, no `run.env` fallback, no refusal of an
  unknown branch, no push URL check, the first push URL only, no check after the push, the old
  partial) each fail named checks.
- 2026-12-10: Claude review, pass 3 of the review loop. `fidfab-pr-commits hold` tells a
  checkpoint by its `fabro(<run>): …` subject with that run's `Fabro-Run:` trailer, not by the
  trailer alone, which a cherry-pick of a rewritten commit carries; `fidfab-pr-reply` holds the
  commits again when origin refuses the push and keeps git's message for the preview while they
  are the commits refused; the preview no longer heads an empty list "Commits held back" when
  the bundle's commits are on the branch already. Seven mutations (the trailer alone, the
  heading for an empty list, no hold after the refusal, no record, no removal, the record shown
  always, without the commits left on the branch) each fail named checks; an eighth (any
  `fabro(` subject, whatever its run) passes the tests.
- 2026-12-10: Codex review, pass 4 of the review loop. `fidfab-pr-commits hold` moves a
  submodule a held commit moved back with the branch (and with the branch again where it
  undoes itself); `restore` picks the held commits in git's object store and moves the work
  tree once, by a checkout that refuses to overwrite an ignored file or a submodule's own
  changes, and moves submodules; the publish keeps a refused restore's message for the
  preview. The note that carries the held commits stays as it is, its exposure written down.
  Seven mutations (the hold, its undo or the restore without `--recurse-submodules`, the
  restore overwriting ignored files, with hooks or without the author, the publish without the
  record) each fail named checks.
- 2026-12-10: Claude review, pass 4 of the review loop. Probe runs with a scratch Fabro server
  (0.423, `local` environment): a script node that failed three times with the same stderr
  ended the run despite its `outcome=failed` edge, one whose stderr changed did not, a routing
  node that exited 0 looped freely, and `retry_policy="linear"` did not run the failed script
  again. `fidfab-pr-reply` exits 3 for the refusals its preview explains, and the publish node
  routes that to the preview (`refused`, the weighted fallback) and 0 to the wait (`posted`);
  a publish over an unreadable bundle says why instead of ending silently. Seven mutations (each
  of the three refusals at exit 1, the old record line, the node failing on 3, the node routing
  every failure, the fallback without its weight) each fail named checks.
- 2026-12-10: Codex review, pass 5 of the review loop. Reproduced all three findings in scratch
  repositories: a cherry-picked checkpoint of another run ended the hold with both commits on the
  branch; a restore on a rewritten branch put back a superseded commit and a checkpoint with the
  held one; the preview showed an edit of `old.txt` that the restore made to `renamed.txt`. The
  hold now also asks a checkpoint for one date for author and committer; the restore and the
  preview take the held commits from the bundle's base, and the preview diffs `HEAD` against the
  tree its trial ends with. The restore's by-hand command names that base, and the test now runs
  the command as the restore prints it. Five mutations (no date test, `HEAD..<tip>` in the
  restore or in the preview, the commits' own diff, the trial's result in the preview's
  `$out`) each fail named checks.
