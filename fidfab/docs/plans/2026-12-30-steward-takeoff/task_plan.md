# Keep the steward's takeoff from pushing back what a person removed

## Goal

Close the three gaps of issue #73 in the stage behind `[T]` at the workflow file gate
(`components/prompts/pr-steward-takeoff.md`): a reworded copy of a commit a person took off
GitHub's branch goes unnoticed, the push undoes a rewind made after the stage's fetch, and a
stage cut short can leave replies that do not go with the branch.

## Next Step

None: all phases are complete.

## Phases

### Phase 1: Tests that show the gaps
- [x] A reworded copy, a rewind after the fetch, a cut at each step of the last command
**Status:** complete

### Phase 2: Close them
- [x] Step 1 matches by author and author date, and records the commit it checked
- [x] One command pushes the rewrite under a lease, then moves replies and branch
- [x] `fidfab-pr-status` puts back the replies of a stage cut short
**Status:** complete

### Phase 3: Documentation and verification
- [x] `docs/workflows.md`, `docs/testing.md`, AGENTS.md, graph comment; components synced
- [x] Repository checks pass
**Status:** complete

## Acceptance criteria

- [x] A copy with another subject of a commit GitHub's branch lost is listed, and the stage stops.
- [x] A copy is not called altered because another lost commit is of the same second.
- [x] GitHub's branch moved after the fetch of step 1, back or on, is left as it is: by the
      stage's push, and by the checkpoint after it.
- [x] The push still cannot replace a commit GitHub's branch has.
- [x] A commit reverted on GitHub does not come back by a copy reworded here, and a change an amend
      here added to such a copy is not dropped without a word.
- [x] Wherever the last command is cut short, the replies the next stage sees go with the branch.
- [x] What the checks still cannot see is documented beside the known limit.
- [x] Tests cover each of these.

## Decisions

| Decision | Reason |
| --- | --- |
| Match by author and author date, without the subject | It lists all the present key does and the reworded copy. A false match takes two commits of one author in one second, one pushed and lost, the other never pushed; it goes to a person, which is the safe side. Patch IDs would need a second pass and miss a resolved conflict. |
| A listed copy is compared with each commit GitHub had by that key | Without the subject, two lost commits of one second share the key, and an agent often makes several in one. Equal to any of them, it holds nothing GitHub never had. |
| Push first, then move the branch | A lease on the push alone does not close the second gap: with the rewrite on the branch and no refused commit left, the checkpoint's plain push after the rejected one is a fast-forward and brings the commits back. Pushed first, a rejected rewrite never reaches the branch, whose refused commits keep every checkpoint off GitHub. |
| The commit checked goes into a file, `.fidfab/reviews/takeoff-tip` | Each command an agent runs has a shell of its own, and `origin/<branch>` moves with any fetch. |
| A commit GitHub's branch has in another form is left out only where its change is the same, workflow files aside | The subject does not tell: an amend here can reword a commit a person reverted on GitHub, which would come back, or add to one and keep its subject, which would be lost. A copy that differs goes to a person, in step 1, before a patch says that the change comes off. |
| `git merge-base --is-ancestor` before the push | A lease lets git replace what the branch has at that commit; the plain push did not. |
| The replies from before stay beside the new ones, under the hash of the commit the branch is at, until it has moved | Nothing in the stage can clean up after a stage that was killed. Every way out of it leads to `fidfab-pr-status`, which puts them back while HEAD has that commit. Not the rewrite's hash: HEAD has that from the start where the refused commit is the newest. With an image without that step, it is as it was before. |

## Not covered

- No agent has followed the changed prompt, and the push has not run against GitHub: the tests run
  the prompt's commands against a local repository that stands in for it (`docs/limitations.md`
  says so of the stage).
- A copy that got a new author date here, or was folded into another commit, is still not told from
  one GitHub never had. `docs/workflows.md` and `docs/limitations.md` name it.
- A stage that has to be chosen again after its push failed posts its patch a second time.
