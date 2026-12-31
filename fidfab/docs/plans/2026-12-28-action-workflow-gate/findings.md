# Findings

- The rounds that pass no person: `status`/`wait` → `work` → `steward` → `wait`. `draft`,
  `auto` and `publish` reach the preview when origin refuses a push, so a person is there.
- Two ways in: a commit an earlier stage left on the branch, and a CI fix of the steward's own.
  A steward that drops the fix again leaves CI red, which is the same loop without the commit.
- A pull request that is green on its old head reads as `done`, and the history rewrite then
  runs for nothing before `history.alarm` stops it. The new check comes before that.
- GitHub takes a workflow file without the scope when another branch of the repository has it
  with the same path and contents (GitHub's documentation of the `workflow` scope), so the
  base branch's own changes, brought in by a rebase, are no reason to stop.
- `git rev-list HEAD --not --remotes=origin -- .github/workflows` needs a fetch of the branch first:
  Fabro's pushes do not move `origin/<branch>` in the sandbox. A commit and its revert are both
  listed, as a push sends both.
- Fabro is not in the sandbox's `PATH`; `scripts/fabro-version.sh install` with a temporary `HOME`
  gives `tests/validate-workflows.sh` the release CI is pinned to.
- `git rev-list` with a path never lists a merge that a later merge hides, and `--no-merges` leaves it
  out of the full history too. `git diff-tree --stdin -c` prints the hash of every merge it is given,
  followed by files only where the merge has a file as none of its parents does.
- `--auto-approve` takes the first labeled edge a gate declares, also with a `freeform` edge before it.
  Probe runs on 2026-12-28 (Fabro 0.451.0-nightly.1, a throwaway server under a scratch `HOME`, the
  `local` environment): `[R]` first went round until the run ended `FAILED` ("exceeded its firing
  budget"); `[E]` first ended it `SUCCEEDED`; `[T]` first took the change off. With the real
  `pr-steward.fabro` and `logical-commits.fabro` and stand-ins for the helpers, `[R]` first made 200
  status checks, failed the run and left the `steward-in-progress` label on; `[E]` first made one,
  started no agent and took the label off.
- The reflog of `origin/<branch>` holds what this checkout fetched, not every checkpoint Fabro pushed.
  A commit pushed and taken off on GitHub again before any fetch here is therefore not told from
  one GitHub never had. Each status check and the start of each wait fetch the branch.
- `git clone` writes no reflog for `origin/<branch>`. The first fetch that moves it writes one entry, of
  which `git log -g` shows the new commit alone; `origin/<branch>@{1}` names the one before it.
- git says `[rejected] … (stale info)` for a lease that no longer holds and `[remote rejected]` for a
  push the other side refuses, so the history rewrite can report which it was.
- `git range-diff` prints `=` for a commit amended in a binary file, in a new file's mode, in a
  submodule with `ignore = all`, or by the same edit at another place with the same lines, and nothing
  at all for a merge. `git merge-tree --write-tree --merge-base=<commit>^ <new parent>
  <commit>` gives the tree a rebase makes of the commit there, on a conflict with its markers, and
  writes neither the work tree nor a ref (tried with git 2.53.0; `--merge-base` is there since 2.40).
  Of a binary file, or one deleted on one side, a conflict leaves one side's version without markers;
  the exit status, 1, tells it.
- `git push --force-if-includes` reads the reflog of the checkout it runs in: from a clone of the
  person's own, which did not make the rebase, git rejects the push of the rebased commits. A lease that
  names the commit (`--force-with-lease=<branch>:<commit>`) passes there, and only while GitHub's branch
  is at that commit (tried in scratch repositories; the documentation's commands run in the test).
