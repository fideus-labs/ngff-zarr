# Findings

## The issue, checked against the sources

- `draft` and `revise` commit and are told not to push (`partials/steward-replies.md`).
  Fabro's checkpoint of the stage then pushes the branch (AGENTS.md), so the commits are on
  the pull request before `preview` and `approve` run. Read, not reproduced in a live run.
- `fidfab-pr-reply --preview` compared with `@{u}`. Fabro's pushes do not move
  `origin/<branch>` in the sandbox, so `@{u}..HEAD` listed what GitHub already had, the
  checkpoints of the stages before among it, as "Unpushed commits (pushed when you
  approve)". The upstream itself is set once, by `git push -u origin HEAD` in
  `pull-request.md`; in this run's own sandbox, at the implement stage, the branch has none.
- `pr-steward-revise.md` let the agent amend or drop the commits `git log @{u}..HEAD` lists,
  which GitHub had: the publish's plain `git push` would not have been a fast-forward.
- `logical-commits.fabro` and `docs/workflows.md` already said, for one path (an incomplete
  preview), that Fabro had pushed the drafted commits.

## What decides the design

- Nothing runs between an agent node and its checkpoint: `stage_complete` fires after the
  push, and no node attribute turns the push off (AGENTS.md). The checkpoint takes commits
  and the work tree alike. So drafted work is out of git when the node ends, or it is on the
  pull request.
- `fidfab-pr-reply` in every image up to now publishes for any argument but `--preview`
  (`if [[ "${1:-}" == --preview ]] … fi`, then the push and the replies). A new mode of it,
  named in a prompt, would post and push unapproved in an older image.
- `.fidfab/` is tarred into a git note with every checkpoint and pushed
  (`fidfab-state save`). The drafted replies have always travelled that way; the held
  commits now do too. They are readable on origin, in a note, before anyone approved them,
  but they are on no branch and the pull request's CI does not check them out.
- Between the hold and the approval the branch only gains empty checkpoints, so the held
  commits apply as they were made: a conflict needs something else to have changed the
  branch. `restore` then fails whole (`git cherry-pick --abort`) and the bundle stays, and its
  message gives the way by hand (fetch the bundle, cherry-pick, resolve, remove the bundle):
  otherwise a revise agent was stuck between `restore`, which failed, and `hold`, which refused
  over the bundle and, once the commits were back by hand, would have had them picked twice.
- `git merge-tree --write-tree --merge-base=<c>^ <tree> <c>` (git 2.53.0; trees are enough when
  the base is given) is one cherry-pick in the object store alone: exit 0 and the new tree, or
  exit 1 on a conflict. Run for each held commit in turn, on the tree the last one gave, it
  replays the restore for the preview without touching the work tree.
- The preview's second list compares HEAD with `.fidfab/reviews/pr-head`, the pull
  request's head as the status check that listed the threads read it. After a hold the two
  trees are the same. It is not from after the draft began, and it does not accuse: the
  approved commits of a publish that failed after `restore` show there, and so would
  commits GitHub's pull request record had not caught up with when the status was read.
  The file lies in the sandbox the agent can write to, like the record of
  `fidfab-history-tree`.

- A checkpoint push that fails mid-run does not stop the run: "An intermediate push failure
  warns and is retried at later checkpoints and final publication" (docs.fabro.sh,
  execution/checkpoints, read on 2026-12-10). The next stage then starts on a branch ahead of
  GitHub by that checkpoint, which `hold` would take with the agent's commits. Pass 1 of the
  review loop made it refuse (a commit with a `Fabro-Run:` trailer in `origin/<branch>..HEAD`),
  which let the drafted commits go up with Fabro's next push; pass 2 holds the commits above the
  newest such checkpoint and leaves it, hash and all, for Fabro to push. Nothing but the agent
  commits during its stage, so its commits lie above every checkpoint.

## Git, tried in a scratch repository (git 2.53.0)

- `git bundle create <file> refs/remotes/origin/<branch>..HEAD` records the ref `HEAD`;
  `git fetch <file> HEAD` reads it in a fresh clone that has the commit the range starts
  from, and fails without it. An empty range is refused ("Refusing to create empty bundle").
- `git cherry-pick --keep-redundant-commits HEAD..<tip>` puts back text, binary and empty
  commits on top of empty checkpoint commits. A range with a merge commit fails, which is
  why `hold` refuses one while the agent can still rebase it away. An empty range is an
  error ("empty commit set passed"), hence the check before it.
- A push to a repository by its path or URL does not move `refs/remotes/origin/<branch>`;
  a push to the remote by name does. The tests push their checkpoints by path, to leave the
  ref stale as Fabro's push does.
- A push of a branch that is behind the remote is rejected like any other that is not a
  fast-forward, so the preview's dry run still flags a branch that moved on GitHub when
  there is nothing local to push.
- `git status --porcelain -- . ':(exclude,glob).fabro-hook-context-*.json'` leaves Fabro's
  hook context files out. In this run's sandbox (a live `small` run, during an agent stage,
  after eleven `stage_complete` hooks) the work tree held none and `git status` was clean.

## Git, for the hold and the publish (git 2.53, scratch repositories)

- `git reset --hard`, `git reset --keep` and `git read-tree -m -u` (with or without `-n`) overwrite
  an ignored file in the way, a file where the target has a directory included, and exit 0.
  `git checkout --no-overwrite-ignore -B <branch> <commit>` refuses ("untracked working tree
  files would be overwritten", "Updating the following directories would lose untracked files
  in them") and leaves the branch and the work tree as they were; where tracked files replace
  the target's (a directory for a file) it succeeds. `--no-track` leaves the branch's upstream.
- A post-checkout hook's exit status is `git checkout`'s; `-c core.hooksPath=/dev/null` runs none.
- With `branch.<name>.pushRemote` set, a plain `git push` goes to that remote; a push to a named
  remote with an explicit refspec does not. A push by name updates `refs/remotes/<remote>/…`
  even when `remote.<name>.pushurl` sent it elsewhere; only a fetch shows what origin has.
- `git remote get-url --push --all origin` prints exactly what `git remote get-url origin`
  prints only where a push goes to the fetch URL alone: a `remote.origin.pushurl` (one, or one
  beside origin's own URL), a `url.<base>.pushInsteadOf` and a second `remote.origin.url` each
  make the two differ. The check before the publish compares them; the push itself would
  have sent the commits before the fetch after it could tell.
- Every Fabro checkpoint carries a `Fabro-Run:` trailer (`git log -1 --format=%B` on this
  run's branch), and nothing but the agent commits during its stage, so the commits above the
  newest one are the stage's. That needs no fetch: the hold goes by it where the fetch fails,
  and by what the last fetch left in `origin/<branch>`, which only grows on GitHub.
- `FIDFAB_BRANCH` has been in `run.env` since the first `fidfab-bootstrap`, and a fork
  restores `run.env` from the note of the run it forked: in a fork it names the original
  run's branch, which is what a `pr-head` without a branch line (an older image's) leaves out.
- `git cherry-pick` leaves a submodule's checkout where it was, also with `submodule.recurse=true`
  (git 2.53): after picking a pointer update, `git status` shows ` M <submodule>`, which a
  checkpoint that commits the work tree takes back. `git checkout --recurse-submodules` moves
  it, and refuses, changing nothing, where the submodule has changes of its own.
- `git cherry-pick` overwrites an ignored file where the picked commit adds that path, and
  deletes it where the commit takes the path out of git. `git read-tree -m -u -n` passes both
  too (it treats ignored files as expendable; it does refuse an untracked one), so there is no
  dry run that foresees what `git checkout --no-overwrite-ignore` refuses: the publish records
  the restore's refusal for the preview instead.
- `git merge-tree --write-tree --merge-base=<c>^ <tree> <c>` is the merge a cherry-pick of `c`
  makes; `git commit-tree` with `GIT_AUTHOR_*` from `%an`, `%ae` and `%ad` (`--date=raw`; `%an`
  ignores `.mailmap`, `%aN` would not) and the message from `git cat-file commit` keeps the
  commit as a cherry-pick does, byte for byte in its message.
- `git cherry-pick`, `git commit --amend` and `git rebase` keep the author date of the commit they
  copy and give it a committer date of their own; `git commit` takes one date for both (git
  reads the clock once per process). All 83 checkpoints of run 01M9EW4SKCRJ43H9GY1VHB1FZD
  have equal dates; the 79 in this repository's history that do not are the checkpoints of two
  runs rebased onto `main`, each run's with one committer date.
- A bundle's header lists the commits it requires, one `-<id> <subject>` line each, up to an
  empty line (gitformat-bundle(5)); a hold's `<base>..HEAD` without merges requires `<base>`
  alone. `HEAD..<tip>` is the held commits only while `<base>` is in `HEAD`: on a branch
  rewritten since, the restore put back what the hold had left on the branch too (a superseded
  commit and a checkpoint, scratch repository).
- `git merge-tree` follows a rename on the branch: a held edit of `old.txt` after a commit that
  renamed it lands in `renamed.txt`, while `git diff HEAD...<tip>` shows `old.txt`.

## Fabro's circuit breaker, probed (2026-12-10, Fabro 0.423.0-nightly.0, scratch server, `local`)

- A script node that exits 1 with the same stderr, with an `outcome=failed` edge leading back to
  it, ends the run at its third failure: "deterministic failure cycle detected: signature
  <node>|deterministic|script exited with status <n> <stderr> repeated 3 times (limit 3)".
- With `retry_policy="linear"` the same: three visits, the script run once each.
- Stderr that changes on each visit (a random word): no breaker, the run ends at
  `max_node_visits`. So the stderr is part of the signature.
- A routing node that exits 0 and prints `refused`, with that label's edge back to it, went
  round five times and then on: a routed refusal adds nothing to the count.

## Not verified

- A live run: Fabro's checkpoint after a stage that held (it finds HEAD where the stage
  began and a clean work tree, which is what a stage that changed nothing leaves), and the
  held commits on GitHub after an approval.
- That the agent runs `restore` first and `hold` last. `claude -p` from the stage's shell
  answers "Not logged in", so no draft stage was run here with the real prompt.
- The image: no Docker daemon in the sandbox.
