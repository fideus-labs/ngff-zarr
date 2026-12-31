# Stop for a person when GitHub refuses a workflow file

## Goal

A run's token may not push a commit that changes a file under `.github/workflows/`. Once such
a commit is on the branch, every later push fails too, Fabro's checkpoints included, while the
steward's status check reads the pull request's old head: failed checks send the steward to
work, the wait listens three hours for an event that cannot come, and the round starts over.
The steward loop is to stop at a human gate instead.

## Next Step

None: all phases are complete.

## Phases

### Phase 1: Study the steward loop and its tests
- [x] Find the ways round that pass no person
**Status:** complete

### Phase 2: Detect and gate
- [x] `fidfab-pr-unpushable` lists the commits; `fidfab-pr-status` routes on them
- [x] `fidfab-pr-wait` ends at once while there are any
- [x] Gate `unpushable` in `pr-steward.fabro`, reached from both status checks
- [x] `pr-steward.md` and `pr-steward-takeoff.md`: what to do with such a change
**Status:** complete

### Phase 3: Tests, documentation, verification
- [x] Tests for helper, status, wait, graph and prompt
- [x] AGENTS.md, README, docs
- [x] Repository checks pass
**Status:** complete

## Acceptance criteria

- [x] A branch with a commit GitHub lacks that changes a workflow file routes to a human gate,
      from the status check and from the check after the wait, whatever else the round holds.
- [x] The person is told at once, not after the wait's three hours.
- [x] The gate shows the commits, inert, and no way out of it starts an agent unasked.
- [x] A workflow file GitHub has (a token with the scope, the base branch's own) stops nothing.
- [x] A CI fix that needs a workflow file reaches the gate too, not a round after round.
- [x] Tests cover each of these and run in CI without a change to `.github/workflows/`.

## Decisions

| Decision | Reason |
| --- | --- |
| A gate of the steward's own, not `history.alarm` | The alarm re-checks the recorded tree of a rewrite, which has not run, and is reached only from a steward that ended `done`. |
| Told by what GitHub lacks after a push, not by the path alone | A token with the `workflow` scope, or a file another branch already has, gets through. |
| Before every other label | Nothing any round makes can reach the pull request while the commit is there. |
| `[T]` sends an agent, a script does not rewrite | After a rebase the branch holds the base's own workflow changes too, and the person may have made the change on GitHub meanwhile: which version to keep is a judgment. |
| That agent is a stage of its own, `takeoff` | A status check that fails after it wrote its listing starts the steward, so the listing cannot stand for the person's choice. |
| `takeoff` checks for `.fidfab/` before it moves the branch | GitHub's branch may have moved, and git overwrites the run's ignored records without a word. |
| `takeoff` leaves a rebased branch to a person | GitHub has the commits in another form, so only a forced push gets the branch there, and taking a change off could lose one GitHub has. Told by HEAD lacking a commit `origin/<branch>` has, or had by its reflog, and holding commits of the base that one lacks: the first alone is also so where a person pushed to the branch, or once GitHub took a rebase. The tip alone is not enough: GitHub's branch taken back to the base is in the rebased HEAD. |
| The person who pushes a rebased branch is told what GitHub's branch had and lost | Neither the lease nor `--force-if-includes` rejects a push that brings back what someone took off there. The documentation of `[R]` has the lookup of the prompt, since `git log -g` alone misses what the clone brought. No check tells that from what an earlier forced push of the run replaced, so the person looks. |
| The status check looks for such commits before it reads the threads | A thread query that fails would fail the stage, and the gate would never show; the round reads no thread anyway. |
| Where the checks cannot be read, it reads the pull request without them, if there is such a commit | The wait does not pause for such a branch, so the failures would follow each other until Fabro ends the run at the third. Without such a commit the stage fails as before: a pull request whose checks nobody can read is not done. |
| The wait looks for them with its listener started, and only for a pull request it could read | The look fetches, and an event of that time would be lost for three hours. Where the pull request cannot be read, the status check fails too: without the wait's hour, a short outage would be the three failures that end the run. |
| The dry run before the person's forced push has `--force-if-includes` beside the lease | Each status check fetches the branch, so a bare lease is on what GitHub has by then, a commit pushed after the rebase included. Git's own check reads the branch's reflog, which holds what the rebase began with; no commit has to be recorded or named. |
| That person pushes from a checkout of their own, by a git bundle | Agents go on in the sandbox after `[R]`, and a credential that may change workflow files would be theirs to use. The lease names the commit the sandbox saw, since that checkout's reflog has nothing of the rebase. |
| `takeoff` posts the patch first, then moves the branch in one step | A stage that fails is pushed with its checkpoint, so a rewritten branch could reach GitHub with the change in nobody's hands. |
| A commit with a workflow file another branch has is listed while GitHub lacks the commit | Only a push that failed for another reason leaves one, and the next checkpoint's push clears it by the re-check. Passing over one GitHub refuses after all would bring the loop back. |
| The rewrite and its corrected replies are put in place by one command, the replies first | A branch moved before its replies is pushed with the checkpoint of a stage cut short there, and the next round, with no commit left to stop for, posts the old replies and resolves their threads. The other way around the refused commits are still there, and the gate comes back. |
| The rebase for a branch rewritten on GitHub is only for one without a merge after the first lost commit | Two lost lines are both in HEAD only by a merge, and the rebase leaves one line's commit out, not the other's; it also drops what a merge changed itself. |
| Nor for one with a commit below the first lost one that is not lost, or with an altered copy of a lost one | The rebase cuts once, so it drops both without a word: the commit, and what an amend here added to the copy. An amend keeps author, author date and subject, as a rebase does, and a conflict resolved in a rebase alters the change as well, so the comparison does not say which it was: the person decides. |
| That copy is compared with what a rebase makes of GitHub's commit in its place (`git merge-tree`, then `git diff`) | `git range-diff` compares diffs as text, and calls two versions of a binary file equal. Blob IDs would call every copy altered whose file the base changed as well, and miss an amended merge. The replay is the rebase itself, so what is left over is what was changed here. A replay that conflicts makes it an altered copy whatever the diff says: a binary or a deleted file has one side's version in that tree, which the resolution may have kept. |
| The helper fetches every branch and prunes | A commit is passed over when any branch of origin has it, so the ref of a branch deleted on GitHub would hide a refused commit at every check. |
| A queued reply whose fix `takeoff` took off is left unresolved | No thread is resolved for a fix GitHub does not have, and a resolved one is in no later listing. |
| A refused CI fix stays on the branch | Dropped, it leaves the check failing and the loop going, with nothing for the status check to find. |
| A failed fetch stops no round but one that would be `done` | Not known is not refused, and the next check asks again; after `done` there is none. |
| That one looks twice more and then stops at the gate, not `pending` | `pending` waits up to three hours and asks again, for good where origin cannot be fetched at all: the loop this branch removes. |
| `takeoff` leaves a branch a person rewrote on GitHub to them | The run still has what they took off, and its push on top of theirs would bring it back. Told by the reflog of `origin/<branch>`, not by `merge-base --fork-point`, which finds none where the person built on a checkpoint this checkout never fetched. |
| What they took off is known by author, author date and subject, not by its hash | A rebase here gives it a new hash, and where the person's branch is on the same commit of the base, HEAD's parents tell nothing either. Not by the patch, which a conflict resolved in the rebase changes. Nothing has to be recorded before the rebase, and once the copy is off the branch the stage goes on. |
| The checks of `takeoff` say a failure in words | An agent runs them as one block and sees what it prints and the exit status of the last command: a `test` that fails in the middle went unseen. |
| `[E]` is the gate's first choice | `--auto-approve` takes the first, and `[R]` leads straight back to the gate until `max_visits` fails the run. `[T]` is for a person to choose. |

## Not covered

- Only an auto-approved probe with stand-ins for the helpers has walked the gate, and no agent has
  followed the `[T]` instructions
  (`docs/limitations.md`). `fabro validate` and the tests against local repositories passed.
- A run whose pull request could not be opened at all for such a file ends as `no-pr`, as before:
  that is no loop.
