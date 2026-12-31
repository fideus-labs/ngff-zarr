# Progress

- 2026-12-28: read the steward graph, its helpers, prompts and tests. Baseline: the 12 offline
  suites pass before any change.
- 2026-12-28: added `fidfab-pr-unpushable`, the `unpushable` label and gate, the early end of the
  wait, the steward's two rules and the documentation; synced the components.
- 2026-12-28: `tests/test-pr-steward.sh` passes with the new cases. In four copies of the tree, each
  with one part broken (the label, the wait's check, the base branch's commits, the quoting), it fails.
- 2026-12-28: `tests/validate-workflows.sh` passes with Fabro 0.451.0-nightly.1 (the pin), as do
  the other offline suites and shellcheck. The image was not built.
- 2026-12-28: addressed the Codex review: the change is taken off by a stage only `[T]` starts, that
  stage checks for `.fidfab/` before it moves the branch, and a merge with a workflow version of its
  own is found under a later merge. The offline suites and `tests/validate-workflows.sh` pass.
- 2026-12-28: addressed the Claude review: the stage that takes the change off leaves a rebased
  branch to a person and the thread of a queued reply whose fix it took off open, and the gate shows
  the change of a merge git made without a conflict.
- 2026-12-28: addressed the CodeRabbit review: the patch is on the pull request before the branch is
  rewritten, and the branch moves only to a complete rewrite.
- 2026-12-28: addressed the second Codex review: the helper prunes the refs of deleted branches, the
  forced push of a rebased branch does not replace a commit pushed after the rebase, and the stage
  that takes the change off moves the branch and the queued replies in one command.
- 2026-12-28: addressed the second Claude review: the stage that takes the change off leaves a branch
  rewritten on GitHub to a person, a pull request is not done while nobody can tell what GitHub
  refuses, and an auto-approved gate ends the steward rather than going round.
- 2026-12-28: addressed the second CodeRabbit review: the stage that takes the change off puts the
  replies in place before the branch, and the rebase it tells a person to make is not for a branch
  with a merge after the first lost commit.
- 2026-12-28: addressed the third Codex review: the gate shows also where the threads cannot be read,
  the wait listens before it fetches, and the stage that takes the change off leaves a rebased branch
  to a person also where GitHub's branch was taken back to the base since.
- 2026-12-28: addressed the third CodeRabbit review: the stage that takes the change off no longer
  takes a merge of the base for a rebase, by HEAD's first parents.
- 2026-12-28: addressed the fourth Codex review: the stage that takes the change off finds what a
  person took off GitHub's branch also as a rebased copy, and the gate shows where the token may not
  read the checks.
- 2026-12-28: addressed the fourth Claude review: the checks of the stage that takes the change off
  say a failure in words, and count what the clone brought as what GitHub's branch had; the history
  rewrite reports why its push was rejected.
- 2026-12-28: addressed the fourth CodeRabbit review: the rebase the stage that takes the change off
  tells a person to make is given only where it drops nothing but what they took off GitHub's branch,
  and a copy altered here is named for them to decide.
- 2026-12-28: addressed the fifth Codex review: a copy altered in the sandbox is told by what a rebase
  makes of GitHub's commit, binary files included, and the documentation's lookup before the forced
  push of a rebased branch finds what only the clone brought.
- 2026-12-28: addressed the fifth Claude review: where origin cannot be fetched, the gate's listing
  says not to choose `[T]`, which has nothing to take off there and leads to the wait.
- 2026-12-28: addressed the fifth CodeRabbit review: a copy whose rebase conflicts is an altered one
  also where the resolution kept the version git leaves in the tree.
- 2026-12-28: addressed the security review: the person who pushes a refused change is told to take the
  commits out of the sandbox as a bundle, not to log in there, and the gate and the documentation say
  that `[T]` can push back a commit taken off GitHub's branch before the sandbox ever fetched it.
- 2026-12-28: addressed the security audit: the documentation says that the text of a refused change is
  in the run's notes on origin whatever is chosen at the gate, and has the person look at the workflow
  changes before they push the bundle; the stage that takes the change off posts no secret, personal
  data or author's address, and names commits by hash alone.
