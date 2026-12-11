# Task plan: keep drafted steward commits off the pull request until they are approved

## Goal

Address [issue #52](https://github.com/fideus-labs/fidfab/issues/52). The steward's approve
gate says that nothing the steward drafted is pushed until a person approves it. Fabro commits
a checkpoint after every stage and pushes the run branch, which is the pull request's branch,
so the commits of the `draft` stage are on the pull request, and CI runs on them, before the
gate opens. Make the gate true: hold the drafted commits back until a person approves them,
and say plainly what is on the branch regardless.

## Current Phase

All phases complete

## Next Step

None; hand over to verification. What this sandbox could not do: a live run, a draft stage
with the real agent, and the image build (see the notes on the acceptance criteria).

## Phases

### Phase 1: Survey
**Status:** complete

Read the steward component, its prompts, `fidfab-pr-reply`, `fidfab-pr-status`,
`fidfab-state`, `fidfab-history-tree`, their tests and what AGENTS.md knows about
checkpoints. Try the git mechanics (bundle, fetch from it, cherry-pick) in a scratch
repository.

### Phase 2: Helper
**Status:** complete

`docker/rootfs/usr/local/bin/fidfab-pr-commits` (`hold`, `restore`), and `fidfab-pr-reply`:
the preview reads the held commits and what changed on the branch since the threads were
listed, the publish puts the held commits back before it pushes. Tests in
`tests/test-pr-steward.sh` and `tests/test-fork-state.sh`.

### Phase 3: Prompts and graph
**Status:** complete

`partials/steward-replies.md` and `pr-steward-revise.md` tell the agent to restore held
commits first and to hold as its last command; the approve gate's label and the headers of
`pr-steward.fabro` and `logical-commits.fabro` say what holds now. Copies synced.

### Phase 4: Document
**Status:** complete

`docs/workflows.md`, `docs/testing.md`, `docs/limitations.md`, README, AGENTS.md,
`tests/test-tools.sh`.

### Phase 5: Verify
**Status:** complete

The checks AGENTS.md names for the changed files, `shellcheck -S warning`,
`tests/validate-workflows.sh` with the pinned Fabro, and mutations of the helpers and
prompts against the new checks.

## Acceptance criteria

- [x] A draft or revise stage that follows its prompt ends with its commits off the branch: after `fidfab-pr-commits hold`, HEAD is the commit GitHub has, the work tree is clean, and the commits are in `.fidfab/reviews/steward-commits.bundle`.
- [x] Approving puts the held commits on the branch and pushes them before any reply is posted; a refused publish pushes nothing and keeps them held.
- [x] The revise stage gets the held commits back to amend, add to or drop, without a push that is not a fast-forward (consequence 3 of the issue).
- [x] The preview does not call a commit unpushed by a stale `@{u}` (consequence 2): it lists the held commits from the bundle, and separately what changed on the branch since the threads were listed, which a checkpoint has pushed whether or not anyone approved it.
- [x] The gate's label, the component headers, the prompts and `docs/workflows.md` claim only what the helpers do, including where the hold depends on the agent and that the held commits travel in the run's notes.
- [x] An image older than the workflow cannot publish by accident: the agent's command is a helper of its own name, which an older image lacks.
- [x] Held commits survive a fork (`fidfab-state`).
- [x] Tests cover each of the above and run in CI without a change to `.github/workflows/`.
- [x] `tests/validate-workflows.sh`, `scripts/sync-components.sh --check`, `shellcheck -S warning` and the tests AGENTS.md names for the changed files pass.

## Decisions Made

| Decision | Rationale |
|----------|-----------|
| Hold the commits back (the issue's first direction), not only reword the gate | The gate exists so that code written by an agent that has read untrusted comments is seen before CI runs it. Rewording would keep the documentation true and give that up. |
| The agent commits as before and runs a helper as its last command; the helper bundles the commits GitHub lacks and resets the branch to what GitHub has | Fabro checkpoints and pushes right after an agent node, with whatever is committed or in the work tree, and no node attribute or hook comes between (AGENTS.md). The work has to be out of git when the node ends, so the step is inside the agent's node. Working in the checkout keeps its warm build and test caches, which a second work tree would not have. |
| A git bundle under `.fidfab/reviews/`, not a patch and not a local ref | A bundle holds the commits exactly (messages, binary files, empty commits). `.fidfab/` is out of the checkpoints and `fidfab-state` carries it to a fork, where a local ref would be gone. |
| A new helper, `fidfab-pr-commits` with `hold` and `restore`, not a mode of `fidfab-pr-reply` | An older image's `fidfab-pr-reply` treats every argument but `--preview` as the publish: a prompt that told the agent to run `fidfab-pr-reply --hold` there would post and push unapproved. A missing command only fails. Two named commands, not `fidfab-pr-hold` and `fidfab-pr-hold back`, which reads as its opposite. |
| The base of the hold is `origin/<branch>` after a fetch; where the fetch fails, the newest checkpoint above what the last fetch saw (Codex review, pass 3; passes 1 and 2 refused) | Fabro's pushes do not move the remote-tracking ref in the sandbox, which is how the preview came to call pushed commits unpushed. Only a fetch says what GitHub has. But a refusal left the drafted commits for a checkpoint push that could get through where the fetch had not, and the commits above the newest checkpoint are the stage's without asking GitHub. |
| The held commits go back by one `git merge-tree` per commit and `git commit-tree` (author, date and message kept), then one `git checkout --no-overwrite-ignore --recurse-submodules` to the last (Codex review, pass 4; passes 1 to 3 cherry-picked in the checkout) | Fabro's checkpoints of the stages between lie on the branch by then, so the commits cannot be fast-forwarded to, and each is picked as a cherry-pick picks it. In the checkout, a cherry-pick overwrote an ignored file a held commit tracks (one generated again), deleted one a commit tracked and the next took out of git, and left a submodule the commits moved where it was, for the next checkpoint to commit back. The merges touch no work tree; the one checkout refuses, before it changes anything, to overwrite what git does not track or a submodule's own changes, and moves the submodules. It is the merge the preview already tried. A refused restore in the publish waits for the preview in the record of a refused push. `git replay` would do the picks, but is experimental. |
| Both prompts start with `restore` and end with `hold`, from the partial they share | One rule for both stages. A draft stage that is run again after it held finds its commits back instead of drafting beside them; a first draft has none and the command says so. |
| `hold` refuses rather than repairs: a work tree with changes, a merge commit, a bundle already there, a branch that lost a commit GitHub has, files only the held commits ignore (the hold is undone; Codex review) | Each has one right answer only the agent knows (commit or remove; rebase; restore first; do not rewrite pushed commits), and it is still at work when the command fails. A hold that guessed could drop work a person had seen. |
| A checkpoint Fabro could not push stays on the branch, and the hold takes the commits above the newest one (Claude review, pass 2; pass 1 refused) | A checkpoint is Fabro's: held, it would get a new hash under Fabro's record and `fidfab-state`'s note, and show at the gate as a commit to approve. Refused, the stage's commits went up with Fabro's next push, unapproved, which is what the hold is for. Nothing but the agent commits during its stage, so its commits lie above every checkpoint, and the restore's `HEAD..<tip>` is the same. A checkpoint is a commit with the subject `fabro(<run>): …` and that run's `Fabro-Run:` trailer: the trailer alone is on every logical commit the history rewrite left, so a drafted cherry-pick of one passed for a checkpoint and the commits below it went up unapproved (Claude review, pass 3). Nor are subject and trailer together: a cherry-pick of another run's checkpoint has both, and an amend of the stage's own keeps them, so a checkpoint also has one date for author and committer, which git gives a commit as it makes it and a cherry-pick, an amend or a rebase does not (Codex review, pass 5). Recording the HEAD a stage began at, which that review proposed, needs a record that lives as long as a stage, and nothing in the sandbox marks a stage's end: a second `restore` in a stage would move it above the commits the first put back, and let those through. |
| The preview tries the held commits on the branch as the approval would, and `restore` names the way by hand when they do not apply | A change made after the hold can keep them from applying. The preview showed them with no warning, the publish failed out of sight and led back to the same preview, and a revise agent was stuck between `restore` and `hold` (Claude review, pass 2). `git merge-tree` per commit leaves the checkout alone. The held commits are the bundle's, above the commit it requires, in the restore, the preview's list and its trial, not all that `HEAD` lacks, which after a rewrite of the branch is also what the hold left on it; and the preview's diff is `HEAD` against the tree its trial ends with, the change approving makes, which follows a rename the commits' own diff does not (Codex review, pass 5). |
| The hold puts the branch back by `git checkout --no-overwrite-ignore -B`, not `reset --hard` | `reset --hard`, `reset --keep` and `read-tree -m -u` overwrite ignored files: a local file the held commits took out of git, or one in the way of a file GitHub has (a file where GitHub has a directory), was lost (CodeRabbit review, then the Codex review of pass 2). checkout refuses before it changes anything, by git's own account of what it would lose, and lets tracked files replace GitHub's. It runs without hooks, since a post-checkout hook's exit status would be its own. |
| The hold moves submodules back with the branch (`--recurse-submodules`, also where it undoes itself) (Codex review, pass 4) | A held pointer update left the submodule at its new commit: the status check after the reset found it changed and undid the hold, so the draft went up with the checkpoint, and a checkpoint that commits the work tree would push the pointer all the same. A submodule with changes of its own is refused by the status check before anything moves. |
| The held commits stay in `fidfab-state`'s note, unencrypted (Codex review, pass 4: deferred) | The note is how a fork gets them back, as readable as the branch, which before this change took the commits themselves. What the note adds is a copy push protection does not scan, which stays after a revise: written down in `docs/workflows.md` with how to delete it. Encrypting it needs a key outside the repository that a fork also has, which the setup does not provide; leaving it out of the note leaves a fork with replies for commits it does not have. |
| The publish pushes to `origin` by name, `HEAD:refs/heads/<branch>`, refuses beforehand an `origin` whose push URLs are not its fetch URL alone, and posts once a fetch shows origin has the commits | The hold and the preview read the branch on origin, where Fabro pushes it. A plain `git push` follows `branch.<name>.pushRemote` or `remote.pushDefault`, which can send the commits elsewhere while the replies go to the pull request (Codex review, pass 2). A push URL of origin's own (or a `pushInsteadOf`) is not covered by naming the remote, and a fetch after the push only stops the replies once the commits have gone there (Codex review, pass 3), so `git remote get-url --push --all` is checked first. This is about git's configuration: the agent holds the run's token and could push anywhere itself. The head repository is not recorded: the status check found the pull request by the branch, and origin is where the run's branch is. |
| A push origin refuses holds the commits again, and its message waits in `.fidfab/reviews/steward-push-refused` for the preview (Claude review, pass 3) | The restore had removed the bundle, so a push GitHub refuses for good (push protection, a workflow file, a branch rule; no dry run sees them) left the approved commits on the branch: the publish's checkpoint pushed them without their replies, or failed as well, and a revise stage found nothing to amend. The hold's base is then what the fetch shows, so it takes back what the restore put on. The preview shows the message while the tip it names is the held commits' (or on the branch, where the hold could not take them back): a revise gives them new hashes. A push that goes through removes it. |
| The preview fetches the branch to say which commits listed as on the branch GitHub lacks | A push of Fabro's that failed only warns, so a commit on the branch need not be on GitHub (Codex review, pass 2). Approving does not decide whether it goes up either way, so the heading stays, with the commits GitHub lacks named under it, or a note that it could not be asked. |
| The publish refuses a checkout on another branch than the one the threads were listed for: `pr-head`'s second line, else `FIDFAB_BRANCH` from `run.env`, and refuses where neither names one (Codex review, passes 1 and 3) | A fork inherits the bundle and the screened thread ids, and pushing by name succeeds on its own branch: the replies would resolve the original pull request's threads with the fix elsewhere. A `pr-head` written by an image before this change has no branch line; a fork restores the original run's `run.env`, whose branch it then compares with. |
| Where `fidfab-pr-commits` is not installed, the prompt has the agent change and commit nothing (Codex review, pass 3) | An image older than the workflow cannot hold, so its commits went up with the checkpoint, unapproved, and its preview called them unpushed. The agent learns it at its first command, `restore`, before it has changed anything; a steward that cannot fix code until the image is rebuilt keeps the gate true. |
| The preview also shows what changed on the branch since the head the threads were listed against (`pr-head`), in neutral words | The hold depends on the agent running it. What it left on the branch is on the pull request, and the person at the gate is told so instead of being shown nothing. The same list holds approved commits after a publish that failed half-way, so it accuses nobody. |
| The helper works from the top of the checkout and passes over `.fabro-hook-context-*.json` | An agent runs it from wherever its shell is, and from a directory below, `.fidfab/` would be another folder: commits held where the preview does not look. Fabro's hook context files are in no checkpoint (`exclude_globs`), so they must not make the hold refuse. |
| One graph change, the publish node routes (Claude review, pass 4); no re-rendered `docs/graphs/*.svg` | The other stages are the same; only what two of them run and what one gate says changed. `fabro graph` draws an import as one node (findings of 2026-12-07-steward-in-progress-label). |
| A refusal the preview explains (its problems, a restore that fails, a push that fails) exits 3, which the publish node routes back to the preview; anything else fails it (Claude review, pass 4) | This change made a refused approval an outcome a person may meet several times, and Fabro ends a run at a node's third failure with the same error, whatever edge the failure has (probe runs on 2026-12-10). The exit status, not a label the helper prints, keeps an older image (whose helper exits 1, and prints no label) and an older graph (which fails on 3, to the preview as before) working. |

## Errors Encountered

| Error | Attempt | Resolution |
|-------|---------|------------|
| Four new checks could not fail: `check "…" grep -A2 … "$p" \| grep -q …` pipes the output of `check`, so a match swallowed the `ok` line and a miss ended the script without a `FAIL` | 1 | Seen in the mutation runs (a mutation "caught" with no failing check). Rewritten with `<(…)`, as the file's other checks do; the mutations then fail named checks. |
| A new check, `grep -qF … <(fidfab-pr-reply 2>&1)`, saw the push's refusal but not the hold after it | 1 | `grep -q` exits at its first match, and the helper died writing the rest. The check now reads a file the helper wrote; the helper also holds before it prints the refusal. |
| `tests/test-fork-state.sh`: the hold refused in the test's run repository | 1 | Its `.fidfab/` was untracked: the test never wrote `.git/info/exclude` there, which `fidfab-bootstrap` does in a run. The refusal was right; the test now writes the line. |
| `tests/validate-workflows.sh` exits 1: "fabro not installed" | 1 | `scripts/fabro-version.sh install`, as CI does: the pinned release (0.423.0-nightly.0), checked against its SHA-256, into `~/.fabro/bin`. |
| `claude -p` in the stage's shell: "Not logged in" | 1 | The stage's shell does not carry the agent's credential. Not worked around: whether the agent follows the two commands is listed as not verified. |

## Notes on the acceptance criteria

All met, with these limits on what was verified here:

- Nothing ran against GitHub or under Fabro. A local bare repository stands in for GitHub
  in the tests, and Fabro's checkpoint is an empty commit pushed to it by its path, which
  leaves `origin/<branch>` where it was, as Fabro's push does (AGENTS.md).
- The first criterion holds for a stage that follows its prompt. That the agent does (runs
  `restore` first and `hold` last) was not tried: no agent could be started from the stage's
  shell. A stage that does not is covered by the preview's second list, which the tests
  hold.
- No image was built (no Docker daemon), so the one changed line of `tests/test-tools.sh`,
  which looks for `fidfab-pr-commits` in the image, did not run. The Dockerfile copies
  `docker/rootfs/` whole; the helper is committed executable.
