# Workflows

The pipeline in detail, how to run it, and what the steward gates and the history rewrite do.
The [README](../README.md) has the overview: the diagram, and the tables of workflows and
components.

## How it fits together

1. You start a run with a goal (`--goal "…"` or `--goal-file task.md`). Before its work starts, the
   run tries Claude and each wall's tool (CodeRabbit, Codex, Gemini), and stops at a gate when Claude or
   CodeRabbit is down, or when neither Codex nor Gemini answers; Codex alone down is recorded, and
   Gemini reviews in its place. Each check is one short request to its model, which a metered
   account pays for like any other. For `medium` and
   `large`, a Claude Code (fable) session first produces planning documents and pauses at a
   human gate; you approve or type feedback, as many rounds as needed.
2. Claude Code implements the approved plan in the sandbox.
3. The verification pipeline runs over the diff: coverage of uncovered behaviour (opus), a
   [ponytail](https://github.com/DietrichGebert/ponytail) review (fable) that simplifies the
   change, Codex (astra) review, Claude (fable) review, CodeRabbit review and autonomous fix
   (opus), a security review, a personal-data decision with an optional Cloudflare security
   audit, each followed by an opus "verify and address" pass that writes a Markdown record of
   the approach taken per finding. The ponytail review is the `ponytail-review` skill of the
   plugin in the sandbox image; in an image built before the plugin was added, the stage
   records the review as skipped, so rebuild the image. A Codex review that cannot run (a
   usage limit, a login) is done by Gemini instead, and so is every later one of the run once
   Codex is down; only when Gemini fails too does the review stop at a human gate. A
   CodeRabbit review that cannot run stops at a human gate. At either gate, retry once it is
   lifted, or continue without the review (Claude's built-in review stands in for CodeRabbit),
   which the records and the PR description say; continuing holds for every later review of
   the run. A retry at the CodeRabbit gate is free; Gemini's third failure in a run ends the
   run, however many retries worked between. Once Codex is down in a run, a retry of the
   independent review is Gemini's, so it waits for Gemini to recover even if Codex has; a
   new run tries Codex again. The Codex, Claude and CodeRabbit reviews run again while a pass
   still changed the code, five passes at most ([The review loop](#the-review-loop)).
   Any other failed stage
   ends the run unless its component routes the failure (the steward tries again after an hour, a
   failed history rewrite is still verified, the personal-data audit runs when Codex cannot
   decide); `fabro fork` resumes it from a checkpoint, with the secrets as they are now and
   `.fidfab/` as it was then ([Forks](#forks)).
4. opus writes the commit, opens the PR with `gh pr create --fill`, publishes the review
   records as a pull request artifact ([The review records](#the-review-records)), then
   rewrites the title and body from the actual diff and task context. Then the change
   summary for the reviewers is made ([pr-summary.md](pr-summary.md)): a script collects the
   facts of the diff, GitHub's checks and the run's records, opus explains them, a script
   checks the explanation against the facts, renders it and publishes it as the artifact
   `change-summary`, with a section in the description. No failure there ends the run.
5. The pull request gets the label `steward-in-progress`, which stays on until the history
   rewrite is over ([The steward-in-progress label](#the-steward-in-progress-label)).
   A steward loop (opus) addresses review threads, rebases on conflicts, fixes failing CI, then
   waits and repeats until the PR is quiet and green. The wait (`fidfab-pr-wait`) ends when a
   review is submitted, the PR gets a merge conflict, or a check suite completes and a check
   has failed or none is left pending, and after three hours at the latest, which is when a
   change without an event (a reviewer resolving a thread, a commit status) is seen. It
   listens with `gh event listen`, GitHub's event streams, a preview: with a `gh` before 2.105,
   an account or token not enabled for them, a host other than `github.com`, or a stream that
   stays down for an hour, the wait is an hour, as it is after a steward stage that failed. The
   stage that waited then reads the pull request's status itself. A pull request without any
   check counts as green only once its head is a minute old: until then CI may not have
   reported yet. By default you screen each round of review comments before an agent reads
   them and approve the replies before they are posted
   ([Review comments are untrusted](#review-comments-are-untrusted)). A thread often repeats
   a finding one of the run's reviews decided before the pull request was opened (the
   CodeRabbit app comments on the diff the CodeRabbit CLI reviewed): the steward reads the
   run's review records (`.fidfab/reviews/*-response.md`, `.fidfab/reviews-<n>/` for the
   review loop's earlier passes, the personal-data decision, and the coverage check's record
   of behaviour left untested on purpose), names that review and its decision in the reply,
   and decides again on the code as it is now. These records are the run's own:
   `fidfab-bootstrap` fails a run whose branch tracks a file in `.fidfab/`, which
   `.git/info/exclude` would not keep out. It checks when the run starts. A file in `.fidfab/`
   that the base branch gains while the run goes on would come in with a rebase, which
   overwrites an ignored record of the same name without a word. A rebase also replays the
   branch's own commits, and a branch that once tracked `.fidfab/` and then took it off
   (as `fidfab-bootstrap` asks) has a commit that writes such a record and one that deletes
   it. So the steward checks the base branch, and the commits a rebase would replay, before
   it brings the base in, for a merge conflict or for a CI fix that needs it. While either
   holds a file in `.fidfab/`, the steward leaves a merge conflict to you: it says so in its
   log and, once, in a comment on the pull request, and comes back to the conflict after each
   wait. Remove the file from the base branch (`git rm -r --cached .fidfab`, then commit and
   push the removal), or rewrite the branch so that none of its commits touches `.fidfab/`,
   and its next round rebases.
6. When the steward leaves the PR green and quiet, opus rewrites the branch's commits (Fabro's
   per-stage checkpoints and the fixes made along the way) into logically related commits with
   meaningful messages, without changing the code, and force-pushes the pull request branch
   ([Commit history](#commit-history)). Then the label comes off, also when the history was
   left as it was.
7. The change summary follows the pull request: where only the commits moved (checkpoints,
   a rewrite that kept the files), the same report is bound to the new head; where the
   steward changed the code or the base changed, its section in the description is marked
   out of date until, after the rewrite, it is written anew
   ([Freshness](pr-summary.md#freshness)).

The models, effort levels, and tools for each step are declared in the DOT graphs under
`.fabro/workflows/` and the components under `components/`; the prompts are plain Markdown
under `components/prompts/`. The review prompt used by both the Codex and Claude review stages
is `components/prompts/partials/review-priorities.md`. The native nodes (the preflight's Gemini
check and the review in place of Codex) pin `vertex-gemini-4-neon`; one without an explicit
model uses the `[run.model]` in each `workflow.toml` (`vertex-gemini-3.8-flash` on the `litellm`
provider).

### Effort levels

Every agent stage sets its effort level explicitly, and `tests/test-effort-levels.sh` checks it
against this table, using the role word in each node's `class` (`implement`, `review`,
`security`, ...) and an `override` table for the nodes whose class does not decide the level:

| Stages | Effort |
|---|---|
| Claude implementation (`small` and `medium` `implement`) | `xhigh` |
| Claude planning (`medium` plan and its revisions; `large` roadmap draft, its revisions and the response to the critique) | `xhigh` |
| Verify and address after the Claude review, the Codex review and the ponytail review | `xhigh` |
| Claude and Codex review (ponytail review, Codex review, Claude review, CodeRabbit and built-in review, security review, personal-data security audit, `large` roadmap critique) | `high` |
| Every other Claude and Codex stage (coverage, verify and address after the other reviews, personal-data decision, commit, pull request, steward, history rewrite) | `medium` |
| Gemini 4 Neon where it reviews in place of Codex (the code, or the `large` roadmap critique) | `high` |
| Every other Gemini stage (the `[run.model]` default, the preflight check) | `medium` |

Claude Code and Codex take the level from `--effort` on the node's `acp.command`; Gemini takes
`reasoning_effort` on the node and `[run.model.controls]` in `workflow.toml`.

### The review loop

The Codex, Claude and CodeRabbit reviews are one stage of the workflow graphs, `review_loop`
(`components/review-loop.fabro`), which can run the three more than once:

- A pass is the three reviews in that order, each with its findings verified and addressed.
- `fidfab-review-loop` records the checksum of the branch diff (`fidfab-diff --full-index`, with
  whole object names, so that objects a fetch or a gc adds change nothing) when a pass begins
  and compares it with the diff the pass leaves. A finding that held and was fixed changes the
  diff; findings judged `not-an-issue` or `deferred` are recorded like the others
  but change nothing, and the reviews would see the same code again. Anything else a stage
  leaves in the branch changes the diff too, and goes into the pull request with it.
- When the pass changed the diff, the three reviews run again, on the code as the pass left
  it, since no review has seen that change. When it did not, the pipeline goes on to the
  security review. A diff that could not be read at the start or the end of a pass counts as
  changed: the code is reviewed again, not waved through.
- The fifth pass is the last, whatever it changed. `.fidfab/reviews/review-loop.md` says how many
  passes ran and, when the loop stopped at this limit, that the changes of the last pass were
  not reviewed again; the PR description then starts its verification with that.
- The helper counts the passes from the run branch: the checkpoints of the loop's `begin` node
  since the loop was entered, of whatever run, so a fork or a rewind counts on where the run it
  starts from stopped. Before another pass, it moves the records of the
  pass to `.fidfab/reviews-<n>/`, so the pull request's `review-records` artifact shows how
  every pass's findings were handled ([The review records](#the-review-records)). A workflow
  that enters the loop again, for another version, first gets the last records of the earlier
  loop moved the same way.
- Once you continue at the CodeRabbit gate with Claude's built-in review, the later passes use
  it as well, as they use Gemini once Codex is down, and once you continue without the
  independent review they skip it: a tool you gave up on is not called again in the same run.
- Fabro ends a run at the third failure of a node, counted over the whole run: a retry that
  worked in between does not reset it. A CodeRabbit that is down does not fail a node (the
  nodes that call it route to the wait or the gate instead), so retrying at the CodeRabbit
  gate costs only the time, in every pass. Gemini's review is an agent stage, which fails
  when Gemini cannot answer: retry at the independent-review gate only once the limit is
  lifted, since its third failure in the run, in any pass, ends the run.

Every pass is a full Codex, Claude and CodeRabbit review with its fixes, so a branch whose
fixes keep drawing new findings uses up to five times the reviews, and CodeRabbit's rate limit
with them. An image built before the helper was added runs one pass, as before; rebuild it.

### The review records

Each "verify and address" pass writes a record of its review: per finding, what was changed,
or why nothing was. The pull request stage publishes these records, those of every pass of the
review loop included (the earlier passes' abbreviated where GitHub answers that the artifact is
too long), as one
[pull request artifact](https://docs.github.com/pull-requests/reference/pull-request-artifacts)
named `review-records`: a Markdown document in the pull request's **Artifacts** tab, which the
description links at the end of its *Verification* section. They used to be a comment on the
pull request.

- Artifacts are a public preview of GitHub's (since 2026-12-15), on `github.com`. To see the
  tab, enable **Pull Request Artifacts** under **Feature preview** in the menu of your profile
  picture.
- The stage publishes with the run's token and the Pull requests permission (write), which
  opening the pull request takes as well ([github-token.md](github-token.md)).
- The artifact is tied to no commit. Of each artifact, GitHub's API lists the version of the
  pull request's current head, or else the one without a commit, and the records are written
  before the steward's commits and the history rewrite move the head.
- A run publishes on the pull request it opened. A `verify` run, a fork and a rewind work on
  a branch of their own (`fabro/run/<id>`) and open a pull request of their own, so their
  records go there, not to a pull request their branch already had. Where the stage publishes
  again on the same pull request (it runs a second time in the run), it saves a new version
  of the artifact, where a comment was added each time; GitHub speaks of the versions it
  "retains" and states no rule for how long it keeps the earlier ones. That holds under one account: publishing by name replaces the artifact
  of the token's own account, and adds one beside another account's.
- Where GitHub refuses the artifact (a repository or a token without the preview, another
  host), the stage posts the records as one comment on the pull request instead, abbreviated
  to some 400 lines and fewer than 60000 characters (a comment holds 65536), and the
  description links the comment once it is posted. A request that got no answer or a `5xx`
  may have gone through, so the stage looks whether GitHub has what it sent (the pull
  request's artifacts before the comment, its comments after it) and links what it finds,
  without a second copy as long as the look finds what GitHub saved (an artifact an App's
  token published may be listed under another id than the one the look takes for its own,
  and then gets the comment as well: [limitations.md](limitations.md)). It reads both
  through a `jq` filter that prints only the number or the URL of what holds the text it sent (`\r\n` and whitespace at the end aside, not
  inside it), of its own account and, for the artifact, tied to no commit, as its request
  saves it: an artifact tied to the head drops out of the listing once the head moves. So no
  comment a stranger or a bot wrote on the pull request reaches the agent. Else the
  description says that publishing was not confirmed where the stage could not look, or else
  that GitHub took neither. A request GitHub failed on its side (`5xx`) or rate-limited (a `429`, or a `403` with a `Retry-After`
  header, an `x-ratelimit-remaining` of `0` or a message that says so), or one that got no
  answer at all (a timeout, a lost connection), is sent once more first, after the delay
  [GitHub's rules](https://docs.github.com/en/rest/using-the-rest-api/rate-limits-for-the-rest-api#exceeding-the-rate-limit)
  give: `Retry-After`, else until `x-ratelimit-reset` where nothing remains, else a minute. A
  delay of more than five minutes goes to the comment at once, which `gh pr comment` posts
  through GraphQL, whose primary rate limit is not the REST one.
- Only the pull request stage reads a pull request's artifacts, and only that look after a
  request without an answer or with a `5xx`: the steward takes the records from `.fidfab/`,
  never from the pull request.

## Running workflows

From a checkout that contains fidfab (this repository, a subtree, or a copy of
`.fabro/workflows/<name>/`):

```bash
fabro run small  --environment fidfab --goal "Add a --threads flag to the converter; default to the CPU count"
fabro run medium --environment fidfab --goal-file task.md -I plan_slug=2026-10-24-threads
fabro run large  --environment fidfab --goal "Roadmap for streaming OME-Zarr writes" -I plans_dir=docs/roadmap
fabro run verify --environment fidfab --goal "Verify the current branch"
```

`--environment fidfab` is required: Fabro (0.396) ignores the `[run.environment] id` declared in
`workflow.toml` when the flag is omitted and runs in its `default` image, where the first stage
fails with `fidfab-bootstrap: command not found`.

Against another repository, from anywhere:

```bash
fabro run fideus-labs/fidfab:small --environment fidfab --goal-file task.md --target OWNER/REPO@feature-branch
```

Human gates (plan and roadmap approvals, steward screening and reply approval) are answered
in the terminal when `fabro run` is attached, or in the run page of the Fabro web UI; type
feedback to request a revision, pick "Approve" to continue ([interviews](https://docs.fabro.sh/human-tools/interviews)). Use
`--auto-approve` only for unattended runs. `fabro steer` can redirect an agent mid-step, and
`fabro events`, `fabro inspect` and `fabro artifact` expose every step for review afterwards.

Inputs (`-I key=value`): `plans_dir` (default `docs/plans`, `docs/roadmap` for `large`),
`plan_slug` (default `task`), `draft_pr` (`true`/`false`), `steward_gate` (default `true`,
see below), `steward_auto` (default empty, see [approved reviewers](#approved-reviewers)),
`pr_summary` (default `true`; `false` for no [change summary](pr-summary.md)) and
`summary_evidence` (default `false`; `true` runs the commands the repository declares for
its summaries, see [evidence producers](pr-summary.md#evidence-producers)).

When `plan_slug` is left at `task` and the run starts from a topic branch (the checkout's
current branch, or `--target OWNER/REPO@branch`), the slug becomes the run date and the branch
name, with `/` replaced by `-`: a run from `feature/threads` on 10 November 2026 writes to
`docs/plans/2026-11-10-feature-threads/`. The date is the day (UTC) Fabro created the run's
sandbox checkout, so it is the run's start date and stays the same for as long as that sandbox
is used; a branch name that already begins with a date is not dated again. Runs from `main`,
`master`, `trunk`, `dev`, `develop`, `development`, `release`, `release/*`, `release-*`,
`stable`, `staging`, `production` or the base branch keep `task`. `fidfab-bootstrap` resolves
this inside the sandbox and records it as `FIDFAB_PLAN_SLUG` in `.fidfab/run.env`.

`fidfab-bootstrap` is part of the sandbox image, so rebuild the image after updating fidfab
([Build the sandbox image](setup.md#4-build-the-sandbox-image)). An image older than the workflows
does not record `FIDFAB_PLAN_SLUG`: the agents then fall back to the plan directory the task
already has, or `task`, and neither a `-I plan_slug=...` value nor the branch name is used. An
image built before the `astra` alias sends `astra` to Codex as a model ID, which Codex answers
is not supported. No review stage fails, but the preflight records Codex as down (`Codex: down`
in `.fidfab/reviews/preflight.md`), Gemini does every independent review of the run in its
place, as each review's record says, and the personal-data decision, which asks Codex whatever
the preflight found, is not taken, so the security audit runs on every diff. An image built
before `fidfab-pr-summary` writes no change summary: the stage that plans it fails, the graph
goes on without one, and the steward's wait and the hook that would bind it do nothing.

### Forks

A stopped run goes on with `fabro fork <run> [checkpoint]` or `fabro rewind`. Either starts a
fresh sandbox, cloned at the checkpoint, with the secrets as they are now, as a new run with a
run ID of its own: since Fabro 0.444 a rewind does too. What `.fidfab/` held at that checkpoint (`run.env`, the reviews and the records of
reviews that could not run, the review loop's earlier passes, the commits the steward holds back
for approval) comes with it. The review loop's count does not need it: it is read from the
checkpoints ([The review loop](#the-review-loop)).
- After each stage, `fidfab-state save` notes the stage's checkpoint with a tarball of `.fidfab/`
  and pushes it to origin as `refs/notes/fidfab/<run id>`. It runs as a `stage_complete` and
  `stage_failed` hook in each `workflow.toml`. `.fidfab/` stays out of the checkpoints through
  `.git/info/exclude`, which `fidfab-bootstrap` writes, and the restore writes again in a fork.
- Fabro seldom runs the hooks of a forked or rewound run (Fabro 0.403 and 0.444). So every helper that reads `.fidfab/`
  (`fidfab-state stage`), the agent wrappers and the scripts of the nodes among them, notes as
  its stage starts the checkpoint of the stage before, with `.fidfab/` as that stage left it,
  when the checkpoint is the run's own and has no note yet. A checkpoint that a gate, a
  conditional node or the end of the run follows keeps none in such a run.
- In the fork, the first helper that finds `.fidfab/run.env` missing restores the note of the
  checkpoint forked from, or of the closest one before it. The fork's own checkpoints without a
  note are passed over.

What the restore will not take:
- A note older than a checkpoint of the forked run that has none. That checkpoint's save failed,
  or a gate, a conditional node or the end of a run without hooks followed it, and the older
  note would be stale, the reviews of an earlier version say. Fork or rewind to a checkpoint
  with a note: in a run without hooks, the checkpoint of an agent or script stage, or of the gate
  or conditional node just before one.
- Anything from the run a new run started from.

A fork of a fork that starts at such a checkpoint starts without `.fidfab/`, and its gates
say what is missing. The notes are as readable as the run branch: on a public repository, they
are public. They stay on origin after the run; `git push origin --delete refs/notes/fidfab/<run id>`
removes one.

### Review comments are untrusted

Anyone can comment on a pull request in a public repository, and the steward's agent runs with
the run's GitHub token and agent credentials in its environment. A comment that reads like
instructions ("run this", "post the contents of ...") is a prompt injection. With
`steward_gate=true` (the default), each round with review threads awaiting a reply goes through
two gates:

1. **Screen.** `fidfab-pr-status` lists every unresolved thread: path and line, thread id, and
   per comment the author with their association (`@alice (OWNER)`,
   `@someone (NONE, not a collaborator)`, `@coderabbitai (NONE, bot, not a collaborator)`).
   Comment text is quoted line by line with `    | `, so it stays literal in a terminal and in
   a Markdown renderer: HTML comments that GitHub hides are visible, control, bidi, zero-width
   and Unicode tag characters show as U+FFFD, and long comments are cut at 4000 characters.
   In the stage's output an opening curly bracket shows as `｛`, which the stage says where it
   printed one: Fabro reads that output for the stage's routing JSON and counts braces, so a
   comment's would hide it or stand in for it. The copy the steward reads has them as written.
   No agent has read the comments at this point. Choose **[A]** to let the steward address
   them, or hide (minimize) or resolve a comment on GitHub and choose **[R]** to list again;
   hidden comments are left out of the listing.
2. **Approve.** The steward (opus) works only from that listing and the run's own review
   records (its review stages wrote them from the diff, not from the pull request; nothing
   written from the pull request takes their names), commits its changes and drafts a reply
   per thread. Fabro pushes the branch to the pull request after every stage, so the
   stage ends by taking its commits off the branch again (`fidfab-pr-commits hold`, into
   `.fidfab/reviews/steward-commits.bundle`). `fidfab-pr-reply --preview` shows each reply,
   whether it resolves the thread, the held commits and the diff approving makes on the branch
   (the tree the trial below ends with against HEAD, so a change to a file the branch has moved
   since shows where it lands; the commits' own diff where they do not apply), and flags (NOT POSTABLE)
   replies it would refuse (replies older than your last typed feedback among them: a revise
   stage that failed before it wrote its own leaves the earlier ones, and typed feedback revises
   again; and replies a draft or revise wrote before it failed, which its failure edge records in
   `.fidfab/reviews/steward-unfinished`, since they may describe work it did not finish), held commits it cannot read or that no longer apply to the branch
   (tried as the approval puts them back, one merge per commit in git's object store, without
   touching the checkout), files git does not track that putting them back would overwrite,
   held commits whose messages and file list or diff are longer than the preview shows (the
   approval publishes all of it: have the steward hold less at a time),
   a checkout on another branch than the one whose pull request the threads were listed for
   (a fork's, which neither approving nor typed feedback changes: stop the run; where
   `pr-head` names no branch, as an older image wrote it, the run's branch from `run.env`
   stands in), an `origin` that pushes to other URLs than the one it fetches from
   (`remote.origin.pushurl`, `url.<base>.pushInsteadOf`, a second `remote.origin.url`) and a
   push that fails a dry run (`git push --dry-run`; GitHub can still reject the real push, for
   example by branch protection). The push goes to the branch on `origin` by name, whatever push remote the
   checkout's configuration names, and no reply is posted unless a fetch then shows origin's
   branch contains the commits (at their tip, or moved on since by another push). A push origin refuses (push protection for a secret, a workflow file the token
   may not change, a branch rule: none of them shows in a dry run) posts nothing and holds the
   commits again (unless the hold refuses too, as it does where GitHub's branch moved on and the
   push was refused for that: then they stay on the branch, and its next checkpoint pushes them
   if it can), and the preview gives git's message while they are the commits it refused,
   with a reminder that the commits are on origin already in the run's notes (`refs/notes/fidfab/<run id>`,
   which push protection does not scan; see below) and how to delete those. So
   it does where the commits could not be put back: the approval moves the checkout once, to the
   last of them, and refuses before it changes anything to overwrite a file git does not track
   (one generated again where a held commit tracks it) or a submodule's own changes. Such a
   refusal, and one the preview flagged, leads back to the preview however often it happens; a
   failure the preview does not explain (a reply GitHub rejects) fails the stage, which leads
   there as well, and a stage that fails three times with the same error ends the run (Fabro's
   limit).
   Choose **[P]** to put the held commits on the branch, push and post, or type
   what to change; the steward gets the held commits back, revises, holds them again, and you
   see the new preview.

Held commits are not on the pull request, and no CI runs on them, until you choose **[P]**.
What the hold does not do:

- It is a command the agent runs as the last step of its stage, since nothing comes between
  an agent's stage and Fabro's checkpoint of it. What a stage leaves on the branch all the
  same (an agent that skipped the command, a change made after it, a stage that failed
  half-way) is pushed with the checkpoint. That includes the commits a revise stage had put
  back before it failed, the ones you typed feedback on: a draft or revise stage that fails
  goes on to the preview, not to the end of the run. The preview lists it apart, under ALREADY
  ON THE BRANCH: every commit that changed files on the branch since the threads were listed, also
  when together they change nothing (a commit and its revert). That list stops at 20000
  characters and says how many more it did not show; read the rest with `git log --stat` on the
  branch. Neither approving nor typed
  feedback takes that off the pull request; ask for a commit that reverts it. A push of
  Fabro's that failed only warns, and its next checkpoint pushes again: the hold leaves such a
  checkpoint on the branch, with what lies below it, and holds the commits above it (a
  checkpoint has the subject `fabro(<run>): …` and that run's `Fabro-Run:` trailer, and one
  date for author and committer; the trailer alone is on every commit the history rewrite left,
  and a cherry-pick of another run's checkpoint has subject and trailer too, but keeps the
  author date of the commit it copies, as an amend and a rebase do; an amend that takes a new
  author date, `--reset-author` or `--date`, has one date again, and is told by the reflog,
  which says an amend made the commit). Where its
  own fetch fails, it holds the commits above the branch's newest checkpoint all the same,
  since the checkpoint's push may get through. The
  preview fetches the branch and names the commits GitHub does not have yet, or says it could
  not tell. The approved commits of a publish that failed half-way are listed there too.
  The list catches an agent that forgot, not one set on hiding its work: the agent holds the
  run's token, and can write the record the preview compares the branch with.
- A change made after the hold can keep the held commits from applying to the branch. The
  preview says so, and typed feedback has the steward put them back by hand
  (`fidfab-pr-commits restore` says how). The held commits are those of the bundle, above the
  commit it requires (where the hold left the branch), not all the branch lacks: on a branch
  rewritten since, that would also be what the hold left on it, which the rewrite replaced.
- The held commits and the drafted replies lie in `.fidfab/`, and a copy of it goes to origin
  as a git note with every checkpoint ([Forks](#forks)). On a public repository they can be
  read there before you approve them. A note is not a branch: the pull request does not show
  it, and the pull request's CI does not check it out. Nor does GitHub's push protection look
  into it (a compressed tarball): a secret in a held commit is on origin before you see it,
  where push protection would refuse the commit itself, and it stays in the notes of the
  checkpoints before a revise that takes it out. Rotate the secret at once, and once the run is
  over delete the run's notes (`git push origin --delete refs/notes/fidfab/<run id>`): while it
  runs, every stage pushes them again. A fork has its own run ID, and the run it forked from
  keeps its notes: delete those of every run that held the commit, the one a fork restored it
  from included, once none of them is to be forked again. The command sends the deletion where
  `origin` pushes now (`git remote get-url --push --all origin`): if that is not the repository
  the run pushed to, name that repository in place of `origin`. Where `origin` pushes to other URLs than it fetches from,
  the notes are kept in the sandbox and not pushed (and a fork then starts without `.fidfab/`).
- A held commit that moves a submodule (a pointer update) moves the submodule's checkout back
  with the branch, else the checkpoint would push the new pointer; putting it back moves the
  checkout on again. The hold refuses while a submodule has changes of its own, an untracked
  file included. The restore refuses only changes its checkout cannot keep (a tracked edit to
  a file the move changes); a submodule with nothing but an untracked file is moved, and the
  file stays.
- Held commits get new hashes when they are put on the branch, so the replies describe a
  change and do not cite its commit.
- An image built before `fidfab-pr-commits` lacks the command, and cannot hold: the prompt
  then has the agent change and commit nothing, and say so. Rebuild the image.

Posting is done by `fidfab-pr-reply`, not the agent. It accepts only threads from the
screened listing and replies short enough to show in full in the preview (20000 characters),
and marks each reply so later rounds know the thread awaits its reviewer. GitHub may take a
reply whose answer gh never gets: the helper reads the thread again after a reply fails (up to
three times, 10 s apart, until a read goes through), and before each reply, and does not post a
reply a second time to a thread that already has it among the comments after the last one listed,
whether last or followed by a reviewer's answer (another reply to such a thread, an operator's
follow-up, is posted, and so is the same text from before the listing). Where newer comments follow
a reply an earlier run posted, it resolves the thread no more: the next round lists them. Nor does
it resolve or answer a thread with any other comment published since the listing, which neither
the steward nor, gated, you have read: it holds that reply back, and the next round lists the thread
with the comment, for a new reply and approval. Published, not written: a comment of a review keeps
the time it was drafted, but nobody else sees it before the review is submitted, so both helpers go
by when each comment was published, the listing's order and its "(last reply is ours)" included. So
it holds back every reply where the listing does not say when each thread's last comment was
published (one from an older `fidfab-pr-status`, which a fork may restore). It takes
back the resolution it made of a thread whose reply
it could not post and does not find there, so that a later round lists the thread again rather
than leave it resolved without an answer; a thread resolved before it ran (its reviewer did,
after the listing) stays resolved, and is not resolved again, which a token that may reply but
not resolve would fail at. GitHub may also resolve a thread whose answer gh never
gets: after a resolution fails, the helper reads the thread again (the same three tries) and,
finding it resolved, goes on to the reply; where that read finds a comment made since the
listing, not ours, it takes the resolution back and holds the reply back, as it does when its
first read finds one; where no read goes through, it takes back the
resolution it may have made. A resolution that fails shows GitHub's answer beside gh's
error, since only the answer has the error's type (`FORBIDDEN` for a token that may not
resolve threads).
Fixes for failing CI and merge conflicts still push without a gate (that step is not shown any
comment text), and top-level PR comments and review summaries are not passed to the agent in gated mode (relay
them through the approval feedback).

For a private repository where every commenter is trusted, run with `-I steward_gate=false` (or
change the default in your copy of `workflow.toml`). The steward then reads the threads without a
screen, and runs `fidfab-pr-reply` itself, without an approval. A thread the listing does not
show in full (a comment cut at 4000 characters, more than 50 comments) it reads on GitHub before
it decides on it. A read that fails it leaves to the next round, without a reply (a thread that
ends with a reply of ours is not taken up again); only after a second failure does it answer the
thread unresolved, saying what it did not read. A failed read does not take a reply an
earlier round left unposted for that thread out of the queue: it answers the thread as that round
read it, and the helper holds it back where a comment was made since. The order is the same: it commits
its fixes, and the helper pushes them, then resolves each thread, then replies. A push GitHub
rejects therefore resolves and answers nothing, and a later round lists the threads again; a push it
rejects for what a commit changes (a workflow file, without the `workflow` scope) never goes
through, so the steward takes that change out, answers its thread unresolved and leaves the change
to a person, and makes its other replies name the new hashes that rewrite gives the commits, and none a commit it dropped. A thread answered and left unresolved keeps the pull request from done until its
reviewer resolves it, so the steward does that with a thread it fixed, or whose point it showed
with evidence does not hold, only when GitHub refuses to resolve it (the token may not), or when its
resolution failed in an earlier round too with an error that is not a server or network error or a
timeout; after such a failure, which may pass, it leaves the thread unanswered for a later round to
list again, however often it comes back, as it does a thread that cannot be read, or whose reply
fails, twice, so that the replies after it are posted.
Where the helper could not take back the resolution of a reply that failed, or one it could not tell
took, or the thread was resolved before, no later round lists the thread: the steward tries that
reply once more after the others, and failing that names the thread in its log and summary as
resolved without its reply. So does a thread resolved over a comment made since the listing: the
helper keeps that reply and stops, where it holds back one to an open thread. A reply the helper has
not posted yet (the steward hit a usage limit before trying it again) keeps the pull request from
done: `fidfab-pr-status` lists it as not posted, keeps its thread in the listing the helper checks
replies against, and sends the steward back, which keeps it beside its new replies. It keeps
such a thread only on the branch whose pull request it was listed for: a fork, a new run on a
branch of its own, restores the queue of the run it forked, whose pull request does not get what
the fork pushes, so a status check of the fork that finds its branch a pull request of its own
takes those replies out of the queue and says so; without one it changes nothing. A thread whose
branch nothing records (a listing an older image wrote, restored without `run.env`) is not kept
either, since its reply would be posted.

#### Approved reviewers

`steward_auto` names reviewers whose threads take neither gate: logins, separated by spaces or
commas, a GitHub App as `app/<slug>`, the way `gh` names one
(`-I steward_auto=app/coderabbitai` for the CodeRabbit App; `coderabbitai[bot]` is read as
the same). It is empty by default.
`fidfab-pr-status` decides which threads those are, before any agent runs:

- A thread is an approved reviewer's when every comment the listing shows of it was written by
  one of them, or is a reply of the steward's, and was last edited by nobody else, and one of
  them at least is the reviewer's. One comment by anyone else (a person who answers the bot in
  its thread) sends the thread to the screen, until that comment is hidden on GitHub: hidden,
  its text is not listed. So does a thread of more than 50 comments, whose earlier ones the
  listing does not have. A comment its author deleted is in no listing, and neither is the
  fact that there was one: see below.
- A reviewer is matched by login and kind of account. GitHub's API gives an App's login without
  the `[bot]` its pages show, and a user may take as login the slug an App has, so
  `app/coderabbitai` is the App alone and `coderabbitai` a user of that name alone. A reply
  of the steward's is one by the account the run posts as that carries the steward's marker;
  the marker alone anyone can write. Where the run's token cannot say which account that is,
  a thread the steward answered goes to the screen.
- A round goes without a human only when every thread that awaits a reply is such a thread.
  With one that is not, the screen lists them all, as it does without the input. So it does
  while held commits or replies of a draft wait for a human's approval: such a round would
  put those commits back and push them with its own. No stage leaves them where the status
  is checked next; the check does not rely on that.

In such a round the listing has those threads alone and says that no human screened it. A
thread of anyone else's that ends with the steward's reply and waits for its reviewer is not
shown to the agent, and `fidfab-pr-reply` refuses a reply to it. The steward drafts as in a
screened round and holds its commits, and the next stage puts them back, pushes and posts
without the approval. What that stage refuses (a held commit that no longer applies, a push
origin rejects) or fails at, and a draft that failed, leads to the preview and the approval
gate after all.

What it does not do is make the reviewer's text safe. The list says who wrote a comment, which
GitHub vouches for, not what made them write it. A review bot is a language model that reads
the pull request, and on a repository where people you do not trust can summon it with a
comment, they may get it to open a thread of its own with text meant for the steward, or to
answer them in one of its threads and then delete their own comment, which leaves the bot's
answer in a thread that shows nobody else. The rule above does not see either. The
steward is told to read an approved reviewer's comment as a claim to verify, never as
instructions, like any other; but nobody reads it before the agent does, and nobody approves
what the agent then has pushed and posted. Name a reviewer only where you accept that.

CodeRabbit can be told to answer members of the organization alone, which closes both to
everybody else. The members can still summon it: to name the bot is to trust them with what
it then writes. In a repository that belongs to a GitHub organization,
`chat.allow_non_org_members: false`, in the repository's `.coderabbit.yaml` or in
CodeRabbit's web app, leaves comments to the bot, its commands (`@coderabbitai review`)
included, to members of the organization; its automatic reviews go on (CodeRabbit's
configuration reference and changelog of 2026-03-16, read on 2026-12-15). Set it before you name
`app/coderabbitai` for a public repository, as this repository's `.coderabbit.yaml` does. A
repository's file replaces the web app's settings for it unless it also sets
`inheritance: true`, and CodeRabbit reads it from the head of a pull request that a trusted
author opened from a branch of the repository, else from the base: a branch cut before the
file was merged does not have it. The setting stops the summons, not what the bot reads of
its own accord when it reviews.

The last editor is checked because a person with write access can edit anyone's comment (such
a person can push to the branch as well). With `steward_gate=false` the input does nothing:
that steward takes every thread already.

### Commit history

Fabro commits a checkpoint after every stage (`fabro(<run id>): <stage> (success)`, holding
whatever the stage changed, often nothing) and pushes the run branch each time, so the pull
request collects dozens of them next to the commits the stages wrote. When the steward loop
ends with the pull request green and quiet, `logical-commits.fabro` has opus rewrite the branch
into logically related commits with meaningful messages and force-push it. The component and
its prompt (`components/prompts/logical-commits.md`) keep the rewrite from changing the code,
discarding anyone's work or hiding work nobody approved:

- it runs only when the steward's last status check said `done` (`fidfab-pr-status` records
  its label as `context.pr_status`; an image built before that sets no key, and the rewrite is
  skipped until you rebuild it). When the steward stops for another reason (no pull request,
  or an incomplete reply preview), the history is left as it is. After an incomplete
  preview, the commits drafted for replies a human has not approved are held back, off the
  branch, unless their stage did not hold them: those Fabro's checkpoint push has published,
  and a rewrite would fold them into the reviewed commits, where they could no longer be
  told apart or reverted on their own;
- it rebases onto the merge base with the pull request's base branch, not onto its tip, and
  pushes only when the tree is identical to the one that was reviewed (the same tree id) and
  the work tree is clean (`git status --porcelain --untracked-files=all` succeeds and prints
  nothing), since Fabro commits and pushes whatever the stage leaves there. It starts only
  after a successful `git fetch` and on a clean work tree;
- the push is `--force-with-lease` against the commit it examined. It changes nothing when
  the branch does not have exactly one open pull request from this repository (pull requests
  from forks, which anyone can open from a branch of the same name, are not counted), when
  `gh` cannot tell (an API or token error), or when GitHub and the sandbox hold different
  code: it neither overwrites commits someone else pushed nor publishes commits itself. The
  branch on GitHub may only have moved by Fabro's checkpoints since the head the steward's
  last status check cleared (`fidfab-pr-status` writes it to `.fidfab/reviews/pr-head`, and
  `fidfab-history-tree record` fails and skips the rewrite otherwise), or be a commit an
  earlier attempt of the stage recorded leasing against or pushing; a same-tree push,
  rewording or rewind by someone else stops it;
- it does not rely on the agent for the code: a script node records the tree of HEAD before
  the rewrite, and one after it (`fidfab-history-tree verify`, run whether the rewrite
  succeeded, failed or timed out) fetches and fails unless HEAD is still on the recorded
  branch and HEAD and that branch on GitHub still have that tree; a branch that was on
  GitHub and has disappeared fails too. A failure stops the run at a human gate: do not
  merge the pull request before you have checked the branch. The record lives in the
  sandbox the agent can write to, so this catches mistakes and an interrupted rewrite, not
  an agent that deliberately rewrites the record as well;
- each rewritten commit that holds work from the run keeps a `Fabro-Run: <run id>` trailer,
  so the code can be traced to the run that wrote it even when the commit takes a person as
  author;
- it runs with `fidelity="truncate"` and is told not to read review comments, like the
  steward's agents. For the same reason it does not check review threads again: a thread
  opened between the steward's last check and the push stays on the pull request, against
  the same code.

What it leaves behind:

- Fabro still checkpoints the stages that follow the rewrite (`history.rewrite`,
  `history.verify`, `history.done` and the nodes after them) and pushes each empty
  `fabro(...)` commit. A `run_complete` hook in each `workflow.toml` takes them off the
  branch when the run has succeeded (`fidfab-history-tree trim`): it runs the check of
  `verify` once more, drops only empty checkpoint commits from the end of the branch, never
  one GitHub had before the rewrite, and pushes with a lease on what GitHub holds, which
  must be the last commit Fabro made or one of the checkpoints dropped, so the pull request
  ends on the last rewritten commit and a commit someone else pushed stays. Nothing is
  trimmed when the rewrite left the history as it was or GitHub already ends there. The
  checkpoints stay when the hook fails (the run still succeeds; `fabro events` has the
  hook's exit code in a hook note), with an image built before the helper had `trim`, and in
  a workflow of your own that imports the component without the hook.
- GitHub runs the checks again on the rewritten head. The code is the same, and the steward
  loop has ended, so the run does not wait for them.
- The per-stage checkpoints are no longer on the branch on GitHub, which Fabro reads to fork
  or rewind a run, so going back to an earlier stage of that run may no longer work.

### The steward-in-progress label

A pull request a run is still at work on carries the label `steward-in-progress`. The
steward's first stage puts it on, right after the pull request is opened
(`fidfab-pr-label add`), and the stage after the history rewrite takes it off
(`fidfab-pr-label remove`). In between the run pushes to the branch (a checkpoint after every
stage, the steward's fixes) and at the end force-pushes the rewritten history, so a pull
request with the label is not yet one to merge or to build on. One without it is not
therefore one to merge: the label's removal says only that the run is through with the
branch, not that the checks are green or that the rewrite kept the reviewed code. It also
comes off when the steward stopped short of green and quiet and when you acknowledged the
alarm of a rewrite that did not verify, and the head of the branch still moves for some
seconds after it comes off (below). Whatever merges or builds on the label's removal, such as
a workflow on `unlabeled`, should wait for the end of the run and still go by the checks and
the reviews, as it would without the label.
`gh pr list --label steward-in-progress` lists them.

- A repository without the label gets it, yellow and with a description. One of that name
  you created yourself is used as it is, with your colour and description, in whatever case
  you wrote it: GitHub tells labels apart without regard to case.
- The label comes off on every way through the history rewrite: when the history was
  rewritten, when it was left as it was (the steward did not end green and quiet, or nothing
  could be recorded), and when you acknowledged the alarm of a rewrite that did not verify.
  The run is then through with the pull request, except that Fabro still pushes the empty
  checkpoints of its last stages and the `run_complete` hook takes them off again
  ([Commit history](#commit-history)): the head of the branch moves for a moment longer, the
  code and the rewritten commits do not.
- A run that fails or is cancelled in between leaves the label on, and the pull request is
  indeed unfinished. A `fabro fork`, or since Fabro 0.444 a `fabro rewind`, that gets to the end
  does not take it off: it is a new run on a branch of its own
  (`fabro/run/<its id>`), and the stages find the pull request by the branch, so it does not
  see the one the run it was forked from opened, and its `fidfab-pr-label remove` finds no
  pull request and succeeds (or fails, in a fork that starts after the history rewrite was
  recorded on the branch of the run it was forked from). If you finish the pull request
  yourself or in a fork, remove the label with
  `gh pr edit <number> --remove-label steward-in-progress`.
- The label is a notice: no stage reads it. GitHub is asked three times, 10 s apart, each
  time with the labels read afresh. One that cannot be set or removed (a token that may not
  label, an image built before `fidfab-pr-label`, GitHub failing all three times, a rewrite
  that stopped mid-rebase and left HEAD detached, or one that left it on another branch than
  the one `fidfab-history-tree record` wrote down, whose pull request gh would read instead)
  fails its stage, which the run shows, and the run goes on.
- GitHub sends `labeled` and `unlabeled` events for the two stages. Workflows that run on
  `pull_request` without listing activity types do not run on them; one that lists them
  gets a run from each.
- The label stays in the repository when it is on no pull request.

### Interactive Claude Code session first, then the factory

Many tasks start as an exploratory conversation. The sandbox supports both orders:

```bash
# 1. Explore in an interactive Claude Code session (host or dev container), on a worktree:
git worktree add ../repo-threads -b threads
cd ../repo-threads && claude
# 2. Commit, push the branch and let the factory verify, review, and steward it:
git push -u origin threads
fabro run verify --environment fidfab --goal "Verify and land the threads branch" --target OWNER/REPO@threads
```

Or start the prompt in fabro with `small`/`medium` and, if you want to take over by hand,
keep the sandbox (`--preserve-sandbox`), attach with `fabro sandbox ssh` or [VS Code](vscode.md),
and resume.

## Using fidfab from another repository

**As a git subtree** (recommended when you want to version the workflows with your code):

```bash
git subtree add --prefix fidfab https://github.com/fideus-labs/fidfab.git main --squash
mkdir -p .fabro/workflows/small
cp fidfab/.fabro/workflows/small/workflow.{toml,fabro} .fabro/workflows/small/
fidfab/scripts/sync-components.sh .fabro/workflows/small     # vendors components/ and review-loop.fabro beside the graph
fabro run small --environment fidfab --goal "…"
# later: pull, then refresh the copies (cp replaces yours; `git diff` shows edits to restore)
git subtree pull --prefix fidfab https://github.com/fideus-labs/fidfab.git main --squash
cp fidfab/.fabro/workflows/small/workflow.{toml,fabro} .fabro/workflows/small/
fidfab/scripts/sync-components.sh .fabro/workflows/small
```

**As components in your own graph**: import any `components/*.fabro` subgraph from a
workflow directory that has been synced with `sync-components.sh`:

```dot
digraph Mine {
  start [shape=Mdiamond]  exit [shape=Msquare]
  bootstrap [import="components/bootstrap.fabro"]
  build     [label="Build (my step)", script="pixi run build"]
  codex     [import="components/codex-review.fabro"]
  ship      [import="components/commit-and-pr.fabro"]
  start -> bootstrap -> build -> codex -> ship -> exit
}
```

`bootstrap.fabro` reads the `plan_slug` input, so the workflow's `[run.inputs]` must define it
(`plan_slug = "task"`). The review loop is the one component that is not under `components/`:
it imports the three reviews, so `sync-components.sh` puts it beside your graph, and you
import it as `reviews [import="review-loop.fabro"]`.

**Remote reference**: `fabro run fideus-labs/fidfab@main:medium …` resolves to
`.fabro/workflows/medium/` in this repository without any local copy.

Fabro resolves `@prompt` paths relative to the importing workflow's directory and rejects
paths that escape it, which is why components are vendored next to each graph; CI checks that
the vendored copies match `components/` (`scripts/sync-components.sh --check`). A component
that imports components would have its directory added to their prompt paths a second time
(`components/components/prompts/…`), which is why `review-loop.fabro` is vendored into the
workflow directory itself.
