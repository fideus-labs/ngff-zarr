# fidfab — agent instructions

You are working in the fidfab repository: Fabro workflow components, prompts,
a Docker sandbox image and tests. Keep the following in mind.

## Layout

- `components/*.fabro` — reusable Fabro subgraphs (import=…). `components/prompts/` holds the
  prompts; `partials/` are included with `{% include "partials/<name>.md" %}`.
- `.fabro/workflows/<name>/` — runnable workflows (`workflow.toml` + `workflow.fabro`) and a
  generated copy of `components/`. Never edit the copies: change `components/` and run
  `scripts/sync-components.sh`. `components/review-loop.fabro` imports components, so its copy
  lies beside each `workflow.fabro` (`import="review-loop.fabro"`), not in the copied
  `components/`.
- `docker/` — Dockerfile, agent configs, and `rootfs/usr/local/bin/fidfab-*` helpers that run
  inside the sandbox. `fidfab-pr-summary` starts `rootfs/usr/local/lib/fidfab/pr_summary.py`
  (Python's standard library alone), whose schema lies beside it.
- `tests/` — shell tests that run inside the image (`tests/test-image.sh` drives them) and
  `validate-workflows.sh` for offline validation.
- `scripts/` — host-side setup, component sync, graph rendering, and the Fabro release CI
  validates with (`fabro-version.sh`, which reads and moves the pin, `.github/fabro-version`).

## Verification

- `tests/validate-workflows.sh` must pass after any change to a `.fabro` or `workflow.toml`.
- `scripts/sync-components.sh --check` must pass.
- `tests/test-effort-levels.sh` must pass after any change to an agent node. Every Claude Code,
  Codex and Gemini node sets its effort explicitly: Claude implementation and planning `xhigh`,
  Claude and Codex review and security `high`, and Gemini's review where it stands in for
  Codex; everything else `medium`. Every Gemini node selects `model="vertex-gemini-4-neon"`
  and `provider="litellm"`, the row `scripts/setup.sh` registers. The test derives the
  level from the agent and the role word in the node's `class` (`implement`, `review`,
  `security`, `verify`, `plan`, `git`, `decision`), so every agent node carries exactly one; a
  node whose class does not decide its level goes in the test's `override` table, as the verify
  and address nodes of the Claude, Codex and ponytail reviews do (`xhigh`).
- `tests/test-logical-commits.sh` must pass after any change to `logical-commits.fabro`, its
  prompt, `fidfab-history-tree`, a workflow graph or the `[[run.hooks]]` of a `workflow.toml`
  (`validate-workflows.sh` runs it too). A workflow that imports `pr-steward.fabro` imports
  `logical-commits.fabro` as the steward's only successor, and its `workflow.toml` carries
  the `run_complete` hook `fidfab-history-tree trim`. The pair also holds the
  `steward-in-progress` label: the steward's first node puts it on the pull request (`mark`,
  `fidfab-pr-label add`), and every way to the `done` of `logical-commits.fabro` leads through
  the node that takes it off (`unmark`). Nothing reads the label, so each of the two has an
  `outcome=failed` edge to where it leads anyway.
- `tests/test-pipeline-order.sh` must pass after any change to a workflow graph or to a prompt
  that addresses a review or answers a review thread, `pull-request.md`, `pr-steward.fabro`, a
  `fidfab-pr-*` helper, `quote.jq` or `checks.jq` (`validate-workflows.sh` runs it too).
  `small`, `medium` and `verify`
  run coverage, the ponytail review (`simplify.fabro`), the Codex review, the Claude review, the
  CodeRabbit review, the security review, the personal-data audit, commit and PR, the change
  summary (`pr-summary.fabro`), the steward, the history rewrite and the change summary again,
  in that order: it is the one component a workflow imports twice; the Codex, Claude and CodeRabbit reviews are one stage of
  the workflow graph, the review loop (`review-loop.fabro`);
  the prompt that addresses a review names the response record of every review before it, and
  those of the loop include `partials/earlier-passes.md`. The steward answers review threads
  after every review, so the two texts that show it a thread (`partials/steward-replies.md`
  and the branch of `pr-steward.md` without the gate) name, in the same words, the records of
  all of them by the pattern of their names, `.fidfab/reviews/*-response.md`, the folders
  `.fidfab/reviews-<n>/`, and by their own names the two records of a decision the pattern
  does not take, the personal-data decision (`personal-data-decision.md`) and the coverage
  check's `coverage.md` (behavior left untested on purpose, and why), and tell it to read them
  and, for a thread that repeats a finding one of them decided, to name the review and its
  decision in the reply and decide again on the code as it is now.
  The record of a new review takes a name that ends in `-response.md`. The test checks
  this only for names with `response` in them; it does not see a record named without the word.
  The pull request stage publishes the records that pattern takes, of every pass, as one pull
  request artifact, `review-records`, by name and without a commit, before it writes the
  description, which links it; a comment on the pull request is only the way out where GitHub
  refuses the artifact, and the prompt names `gh pr comment` once, after the request, in the
  sentence of that refusal, whose condition the test pins up to its parenthesis. The request
  takes `-i --jq .number`: the retry before the comment waits for GitHub's rate-limit
  headers (`Retry-After`, `x-ratelimit-reset`), which gh prints only with `-i`. After a
  request without an answer the prompt looks whether GitHub has it with two commands, which
  the test runs against a stub of gh: they print only the number of the run's own artifact
  (its account's, by GraphQL's `viewer`, tied to no commit) or the URL of its own comment
  that holds the file's text, `\r\n` and whitespace at its end aside, and gh's error where it
  fails, which an empty output would pass off as "none". They are the stage's only reads of
  the pull request's artifacts and comments, which anyone may write, and the prompt says so.
  The gated steward reads these records without a person screening them, so nothing written
  from the pull request or by the steward takes such a name or goes into
  `.fidfab/reviews-<n>/`: the test fails when the steward's prompts or a partial they include,
  `partials/workspace.md` as well (outside that paragraph), `pr-steward.fabro`, the
  `fidfab-pr-*` helpers or their jq name one of them. Of the prompts `pr-steward.fabro` names,
  only `pr-steward.md` carries that paragraph; the others include `partials/steward-replies.md`,
  but for `pr-steward-takeoff.md`, whose stage answers no thread and is shown none.
  A rebase overwrites an ignored file without a word, so the steward's merge-conflict step
  checks the fetched base branch, and the branch's commits a rebase would replay, for
  `.fidfab/` before it rebases onto it, and when it finds a file there leaves the conflict to
  a person and says so on the pull request (`gh pr comment`); its CI step brings the base in
  only that way. `pr-steward-takeoff.md` checks the pull request's branch, and the commits it puts
  on top of it, in the same way.
- `tests/test-pr-summary.sh` must pass after any change to `fidfab-pr-summary`, `pr_summary.py`,
  `pr-summary.schema.json`, `pr-summary.fabro`, `pr-summary.md`, the `wait` node of
  `pr-steward.fabro`, a workflow graph, the `pr_summary` and `summary_evidence` inputs or the
  `[[run.hooks]]` of a `workflow.toml`, or `docs/examples/pr-summary/`
  (`validate-workflows.sh` runs it too). The change summary (`docs/pr-summary.md`) is a
  reviewer's aid, so nothing of it fails a run or changes what a stage found: every node of
  `pr-summary.fabro` has an `outcome=failed` edge that leads on, `publish` exits 0 when GitHub
  refuses, and `settle` never fails. A model writes `summary.json` and nothing else: no HTML,
  no Markdown, no link. `check` holds it to the schema and to `facts.json` (every id cited is
  a fact, every path and line is in the commit named, a verification status is what
  `status_of` makes of the cited evidence, a review record is `unknown`, a failure is always
  shown), and after two refusals the summary from the facts alone is used; so is one from the
  facts as they are now, unsaved, where GitHub's checks change in a way the summary cannot
  show. `render` is the
  same for the same input, and takes no markup, link or URL from the summary, the repository
  or a producer. The artifact `change-summary` is published only for commits that have the
  tree the facts describe, by full SHA (the pull request's head, and the commit below it that
  last changed a file), and the description's section only between its two markers. Whether
  the code is the same is the tree's to say, never the commit id: `plan` says `rebind` after
  checkpoints, the trim and a rewrite that kept the tree, `generate` after a change of the
  code or the base, and for a summary from the facts alone, which the second import has the
  agent write again. `settle` runs in the steward's `wait` node, a routing node, silenced
  there (the first time beside the listener, which hears no event from before it attached),
  and in a `run_complete` hook after the trim: it prints no brace, and publishes
  nothing of a dry run's or in a run started with `pr_summary=false` (the wait passes the
  input; a hook is given none, so `plan` records it in the summary's state). It does not edit
  the description where only the tally of the checks would change: an edit there can start a
  check (`pull_request: edited`) that the status check finds running. The repository's
  evidence producers (`.fidfab-evidence.toml`) run only with `summary_evidence=true`, without
  the run's tokens in their environment, in checkouts that count against the collection's 30
  minutes and hold a Git LFS file as its pointer (the image's smudge filter would fetch with the
  stage's credentials) unless a producer declares `lfs = true`, and their logs never go into `.fidfab/`, which
  `fidfab-state` saves to `origin`: what they write, a parameter or a command's option named
  as a credential and GitHub's check names are cleaned before `facts.json` is written, and
  what `gh` says of a failure before `publish.md` is.
  A change to what `render` writes needs the reports of
  `docs/examples/pr-summary/` rendered again (its README has the command).
- `tests/test-review-loop.sh` must pass after any change to `review-loop.fabro`,
  `fidfab-review-loop`, `codex-review.fabro`, `coderabbit-review.fabro` or
  `scripts/sync-components.sh` (`validate-workflows.sh` runs it too). The loop reviews again
  only after a pass that changed the branch diff, and five times at most; each label
  `fidfab-review-loop` prints has its own edge, the exit with `weight=1`.
- `tests/test-bootstrap.sh` must pass after any change to `fidfab-bootstrap`.
- `tests/test-fabro-version.sh` must pass after any change to `scripts/fabro-version.sh` or
  `.github/fabro-version` (`validate-workflows.sh` runs it too). CI validates the workflows with the Fabro release that file names,
  by its tag and the SHA-256 of the x86_64 Linux tarball, not with the newest; each week
  `.github/workflows/fabro-version.yml` proposes the newest in a pull request, once
  `tests/validate-workflows.sh` passed with it. Both workflow files only call the script: keep
  what they do there, where a run can change it.
- `tests/test-workflow-toml.sh` must pass after any change to a `workflow.toml`
  (`validate-workflows.sh` runs it too). The four files are one text, comments included: a
  workflow has of its own only its name in the header (the title and the two `fabro run`
  examples), the description on the header's second line and the default of `plans_dir`
  (`docs/roadmap` for `large`). Make a change in all four; a setting that is to differ
  between workflows goes into the test's `common` with it.
- `tests/test-setup.sh` must pass after any change to `scripts/setup.sh`.
- `tests/test-build.sh` must pass after any change to `docker/build.sh`, to the target stages
  or the skills step of `docker/Dockerfile` (it runs the nvidia stage's install step and the
  skills step), to the order of its layers, to the runtime `tests/test-image.sh` picks or its
  list of tests, or to `.github/workflows/image.yml`. The order is for Docker's cache, which
  CI's cold build of the image does not have. `build.sh` passes the host's `claude` and `codex`
  versions as floors (`claude` at 2.1.354 at least, the first that takes `opus` for Opus 5.6),
  so the agents' layer and all after it are rebuilt whenever the host's have moved: what
  installs without an agent (the CodeRabbit CLI, Serena, cocoindex-code) goes above the agents,
  which are in the last stage. `docker/rootfs/` is
  copied after the baked clone's warm build, so a helper edit does not redo it; only what the
  clone and the warm build run (`ssh_known_hosts`, `fidfab-warm-cache`) is copied ahead of
  them. The image has two targets,
  `nvidia` and `cpu`
  (`docker/build.sh --nvidia` or `--cpu`, else by the host's `nvidia-smi`; `FIDFAB_TARGET` in
  the Dockerfile and in the image), which differ in the torch under cocoindex-code. PyPI's
  torch is built for the newest CUDA and finds no GPU on an older driver (2.15.0+cu132 on
  driver 550.163.01, 2026-12-04), so the nvidia target installs the torch for the driver
  `build.sh` passes. uv's `--torch-backend` works in `uv tool install` (uv 0.13.12), whatever
  its PyTorch guide says, but `auto` there reads the driver from `/sys/module/nvidia/version`
  (the kernel's: none under WSL2, Docker Desktop or a remote builder), not from
  `UV_CUDA_DRIVER_VERSION`, which only its pip commands take (`uv -v` and uv's `settings.rs`,
  2026-12-04). So the stage resolves torch with `uv pip compile --torch-backend auto` and that
  variable, and hands the `+cuNNN` it gets to `uv tool install --torch-backend`. For a driver
  older than every CUDA build uv knows (418.39) torch resolves `+cpu`, and the stage fails.
- `tests/test-model-aliases.sh` must pass after any change to a `.fabro`, a `fidfab-*-acp`
  wrapper or `tests/check-model-aliases.sh` (`validate-workflows.sh` runs it too).
  Workflows pass model aliases (`--model astra`), never literal IDs; exact IDs are pinned with
  `FIDFAB_MODEL_*` in `[run.environment.env]`. Every Claude node passes `--model opus`: `fable`
  is no alias of `fidfab-claude-acp` since its stages moved to opus (2026-12-22), so the check
  fails on a node that names it, on one that names the wrapper's other alias (`sonnet`, kept
  for a direct caller), and on one without `--model`, which would run the account's default
  model (a wrapper takes no `--model` only where its aliases list `""`, as Codex's do). An
  alias is resolved by the Claude Code the stage runs, which `claude-agent-acp` takes from its
  own SDK unless `CLAUDE_CODE_EXECUTABLE` names one; that CLI lags the image's `claude`
  (2.1.353 took `opus` for claude-opus-5-5, the image's 2.1.354 for claude-opus-5-6: requests
  to a stub API, 2026-12-22), so `fidfab-claude-acp` hands the adapter the image's `claude`,
  which `build.sh` keeps at the host's version or newer, and at 2.1.354 at least. Not one older
  than the `minimumClaudeCodeVersion` of the adapter's `package.json` (2.1.327 in 0.119.0; an
  image built with an old `CLAUDE_CODE_VERSION`), which fails every session at its start: the
  adapter keeps its own CLI then, as for a `claude` whose version the wrapper cannot read, and
  the wrapper warns. An adapter that names no minimum, or whose `package.json` the wrapper
  cannot read, is held to 2.1.328: 0.114.0 to 0.118.1 name none and need 2.1.326 to 2.1.328 all
  the same (their READMEs; 0.118.1 with a `claude` that says 2.1.325 failed `session/new`,
  2026-12-22).
- `tests/test-codex-model.sh` must pass after any change to `fidfab-codex-acp` or
  `docker/config/codex-config.toml`.
- `tests/test-pr-steward.sh` must pass after any change to `fidfab-pr-status`,
  `fidfab-pr-reply`, `fidfab-pr-commits`, `fidfab-pr-wait`, `fidfab-pr-label`,
  `fidfab-pr-unpushable`, `quote.jq`,
  `checks.jq`, the mark, wait, backoff, auto, takeoff or publish node of `pr-steward.fabro`,
  `pr-steward.md`, `pr-steward-takeoff.md`, `pr-steward-revise.md`, `partials/steward-replies.md` or a workflow graph's `stall_timeout`.
  Only `fidfab-pr-reply` resolves a review thread or replies to
  one, from the checkout's top level wherever it is started, in one order: push, resolve, reply. It
  stops at the first step that fails and names it, so no thread is resolved for a fix GitHub does
  not have, or answered and left open by a failed resolution. A reply it could not post, and does
  not find in the thread when it reads it again, takes back the resolution it made (not one the
  thread had before it ran, which it does not resolve again either), so the thread is listed again;
  a resolution that fails is read again too, and goes on to the reply when it took (GitHub resolved,
  gh got no answer) unless that read finds comments not ours since the listing, when it is taken
  back and the reply held back, else is taken back when no read goes through. A thread that already has that
  reply of ours among the comments after the listed last one (GitHub took it, gh got no answer) does
  not get it a second time, and is not resolved over newer comments after it; nor is a thread with
  another comment since then, not ours, answered or resolved, or any where the listing does not say
  when its last comment was published: the next listing shows it. A reply that does not resolve
  its thread reopens it first where it is resolved (a run whose taking back failed, whose fix a
  rebase then dropped), and is not posted where that fails. Both helpers order and compare
  comments by `publishedAt`: a comment of a pending review keeps the time it was drafted as its
  `createdAt`, though nobody else sees it before the review is submitted (GitHub, 2026-12-10).
  The gated steward's replies reach it through the `publish` node; the ungated one
  (`steward_gate=false`) commits its fixes and runs it itself, so `pr-steward.md` names no GraphQL
  mutation. The ungated steward, which rewrites its unpushed commits, brings the hashes its
  replies name up to date and names no commit it dropped; the gated one names no hash at all.
  The gated steward's draft and revise
  agents end their stage by taking their commits off the branch (`fidfab-pr-commits hold`, the
  last command that partial gives them), and `fidfab-pr-reply` puts them back and pushes once a
  person approved, to the branch on `origin` by name (no push remote redirects it, and an
  `origin` that pushes to other URLs than its fetch URL is refused before anything is put back
  or sent), and resolves and posts only once a fetch shows origin has them; a push origin
  refuses holds them again (the ungated steward's commits, never held, stay on the branch).
  A checkpoint is told by its `fabro(<run>): …` subject with that run's `Fabro-Run:`
  trailer, and by one date for author and committer: the history rewrite keeps the trailer alone
  on its commits, and a cherry-pick, amend or rebase of a checkpoint keeps subject, trailer and
  author date, with a committer date of its own; an amend that takes a new author date
  (`--reset-author`, `--date`) has one date again, and the hold tells it by the reflog
  (`commit (amend)`). What
  `fidfab-pr-reply --preview` says of a commit (held, or already on the branch) it reads from
  the bundle and from `.fidfab/reviews/pr-head`, and whether GitHub has it from a fetch, never
  from `@{u}`.
  `steward_auto` names reviewers whose threads take neither gate, and `fidfab-pr-status` alone
  says which threads those are (label `auto`), never an agent: every comment the listing shows
  of the thread is written by one of them (one at least), or by the viewer with the marker, and
  last edited by nobody else, each by login and kind of account (`app/<slug>` is the `Bot`, a bare login the
  `User`: GraphQL gives a Bot's login without `[bot]`, and a user may take an App's slug as
  login; cli/cli review comments, read on 2026-12-15). A round is `auto` only when every thread
  that awaits a reply is such a thread and no draft's held commits or replies wait for a
  human's approval (no edge leads from such a draft to a status check but through `publish`,
  and the check does not rest on that), and then the listing and `pr-threads.json` hold those
  alone. Its stage has the draft's prompt and leads to `publish`, so the hold, the push before
  any reply and the refusals stay as on the gated path; a failure or a refusal leads to the
  human. `auto` is the first target of `status` and `wait` by name, so their `done` edges carry
  the weight: a label without an edge ends the steward, and starts no agent. A comment its
  author deleted is in no listing, so the rule does not see a stranger who had an approved bot
  answer in its own thread; only the bot's own settings keep strangers from it
  (`chat.allow_non_org_members: false` in `.coderabbit.yaml`). The prompts say what an unscreened listing is, not that a human screened it: that is
  the listing's to say.
  `fidfab-pr-unpushable` lists the commits that change a file under `.github/workflows/` and that
  GitHub lacks after Fabro's push, by a pruning fetch of every branch: what a deleted one had
  GitHub refuses again. While there are any, `fidfab-pr-status` says `unpushable`
  before any other label and before it reads a thread (a query that failed would fail the stage,
  and nobody would be told), both status checks lead to the human gate of that name, and
  `fidfab-pr-wait` returns at once: no push gets through, so the steward would go round on the
  pull request's old head. The wait asks with its listener started, since that fetch takes time in
  which an event would be lost, and only of a pull request it could read: the status check after it
  would fail on one it could not, round after round without a pause. That one takes the pull
  request's identity alone (number, URL and head) where the query with the checks fails and such a
  commit is there, or a token that may not read checks would end the run at the third failure with
  nobody told; with no such commit it fails as before. Where origin cannot be
  fetched, the round goes on as without the check, but for one that would be `done`, after which no
  check asks again: that one looks twice more and then says `unpushable`, under a heading of its
  own (`pending` would wait and ask for good where origin never answers). `[E]` is the gate's first
  edge, the one `--auto-approve` takes. `pr-steward.md` therefore has the steward leave a CI fix
  GitHub refuses on the branch, not drop it. The listing is no approval: a status check that fails after it wrote
  one starts the steward (the `outcome=failed` edge), so `pr-steward.md` has it leave such a branch
  as it is, and only the gate's `[T]` leads to `takeoff`, the stage that takes the change off. It
  posts the patch before it rewrites a commit, and pushes the complete rewrite before it moves the
  branch to it, with a lease on the commit its checks saw (`.fidfab/reviews/takeoff-tip`; any later
  fetch moves `origin/<branch>`) and only on top of that commit, since a lease alone also replaces:
  a person may take a commit off GitHub's branch after the checks, and a plain push of the rewrite,
  the stage's or that of the checkpoint after it, is a fast-forward that brings it back. A rewrite
  GitHub did not take therefore never gets on the branch, whose refused commits keep the checkpoint's
  push out. The same command then moves the branch once, with the queued replies that go with it, the
  replies first: a stage that fails is pushed with its checkpoint all the same, and the next round
  posts the replies it finds,
  unless the refused commits are still on the branch, which stops at the gate. The earlier replies
  stay beside them as `steward-replies.json.before-<HEAD>` until the branch has moved:
  `fidfab-pr-status`, where every way out of the stage leads, puts such a copy back while HEAD has
  that commit (the rewrite's hash would not tell: HEAD has it from the start where the refused
  commit is the newest). The rewrite keeps each commit's message, author and author date: chosen
  again after such a cut, the stage has the commits under their old hashes alone, and knows by author
  and author date what a person has since taken off GitHub's branch, or reverted there. A commit that
  GitHub's branch and HEAD have in two forms by these two is left out only where the changes are the
  same but for workflow files (`git merge-tree` again), whatever the subjects say: an amend here can
  reword it, and a copy with GitHub's subject can hold a change that is nowhere else. Where they differ,
  a person decides, before the patch is posted. Only HEAD's side is listed by a path that leaves out
  commits of workflow files alone: GitHub can have such a commit, and an amend here may have added
  another change to it, while such a commit of HEAD's would be compared with any other of its second.
  So a commit an amend here took everything but workflow files out of goes unseen, which
  `docs/workflows.md` says.
  It leaves a
  branch that was rebased since GitHub got it to a person (HEAD then lacks a commit that
  `origin/<branch>` has or, by its reflog, had, and has commits of the base that one lacks among
  its first parents; a person's push to the branch alone does not stop it, nor does a rebase whose
  forced push went through, also where the base was merged in since, which the first parents pass
  by; its tip alone does not tell, since GitHub's branch taken back to the base is in the
  rebased HEAD), and one a person rewrote on GitHub (HEAD has commits that the reflog of
  `origin/<branch>` has and its tip has not, told by author and author date, since a rebase
  here gives them new hashes and an amend may give them another subject (not one that took a new
  author date or was folded into another commit, which `docs/workflows.md` says): where the person
  built on the commit of the base it went onto, HEAD has
  no commit of the base that GitHub's branch lacks; `merge-base --fork-point` names none where the
  person built on a checkpoint nobody fetched here; the rebase it tells that person to make is only
  for a branch without a merge after the first lost commit, without a commit below that one that is
  not lost, and without a copy whose change is not the one GitHub had, since an amend keeps those
  two as well: a resolved conflict looks the same, so the person decides. The copy is compared
  with the tree a rebase makes of GitHub's commit in its place, `git merge-tree`, and with each of
  several that GitHub had of that author and second: `git range-diff`
  prints `=` for two versions of a binary file, a new file's mode and the same edit in another
  place, and blob IDs differ where the base changed the file as well; a conflict, which the exit
  status of `git merge-tree` tells, makes it an altered copy whatever the trees say, since of a
  binary or a deleted file one side's version is left there without markers), and sets `resolve` to
  `false` in a queued reply whose fix it took off.
  Its checks say each failure in words (`STOP: …`), and the test runs them as the agent does, in one
  call without `-e`: a `test` in the middle of a block that fails is one nobody sees. `git log -g`
  leaves out what a ref was before its oldest reflog entry, which is what a clone brought (a clone
  writes none), so the prompt adds it (`origin/<branch>@{<number of entries>}`).
  That person's credential stays out of the sandbox, where agents go on after `[R]`: the prompt and
  `docs/workflows.md` have the commits taken out as a git bundle and pushed from a checkout of the
  person's own, with a lease that names the commit (`--force-if-includes` reads the reflog of the
  checkout it runs in, which there has nothing of the rebase); the test runs the documentation's commands.
  The dry run in the sandbox before it has `--force-if-includes` beside `--force-with-lease`: the
  status checks fetch the branch, and a bare lease then passes over a commit pushed meanwhile.
  Neither option stops a push that brings back what a person took off GitHub's branch, so that
  person is told which commits it had, and `docs/workflows.md` has the prompt's lookup for `[R]`,
  the value before the oldest entry included, which the test runs too.
  Both prompts find the listing by its first words, and it shows no thread, gated or not. A merge is
  listed where a workflow file in it is as none of its parents has it, whatever a later merge took.
- `tests/test-review-wrappers.sh` must pass after any change to `fidfab-codex-acp`,
  `fidfab-coderabbit`, `fidfab-walls`, `preflight.fabro` or the credential step of `fidfab-bootstrap`.
- `tests/test-fork-state.sh` must pass after any change to `fidfab-state`, to a helper that
  reads `.fidfab/` or to a script node that names it; each such helper and node restores it first
  (`fidfab-state stage`, which restores when `run.env` is missing), since a fork may start at it,
  and notes the checkpoint before its stage where the hooks did not. Not at a stage's end: the
  stage's own checkpoint does not exist yet, and the one before would get a state one stage too new.
- Every workflow graph sets `on_failure="exit"`, and every `workflow.toml` has the
  `fidfab-state save` hooks and excludes Fabro's hook context files from the checkpoints, never
  `.fidfab/` (`validate-workflows.sh` checks both).
- `shellcheck -S warning` on all shell scripts; `node --check tests/acp-smoke.mjs`.
- If `docker` is available, `docker/build.sh && tests/test-image.sh` is the full check. CI
  runs it, for the `cpu` target and without credentials, on a pull request that touches
  `docker/**`, `.dockerignore` or a test it runs in the image (`.github/workflows/image.yml`,
  whose `paths` name them; `tests/test-build.sh` fails on a test `test-image.sh` runs, or a
  file beside it that such a test runs as `"$here/<file>"`, that is not among them).

## Fabro constraints we have learned (keep the workflows valid)

- Node shapes: `Mdiamond` start, `Msquare` exit, `hexagon` human gate, `insulator` wait,
  `diamond` conditional, `script=` command node, `backend="acp"` + `acp.command=` for
  Claude Code / Codex. Use `output_schema="routing"` on nodes that pick the next edge.
- Every node with labeled (conditional) edges needs one unlabeled fallback edge.
  That edge is not preferred, though: a `preferred_next_label` that matches no edge falls back
  to every edge without a `condition`, labeled or not, heaviest first, then by target name.
  Give each label a script prints its own edge, and the edge that must be the fallback a
  `weight` (probe runs on 2026-12-02, Fabro 0.423: a loop whose exit label had no edge went
  back in until `max_node_visits`).
- A script node with `output_schema="routing"` fails (`bad_output`) unless it prints a JSON
  object with a routing field (`preferred_next_label`, `context_updates`, …); text before the
  object is fine while it has no `{` (see below).
- A failed node hands on to its unconditional edge unless `on_failure` says otherwise. The
  graph-level `on_failure="exit"` reaches imported nodes too (imports are merged at parse time;
  checked with a probe run on 2026-11-23), and an explicit `condition="outcome=failed"` edge
  still wins: a stage meant to go on after a failure needs one.
- Fabro ends a script node after 10 minutes unless the node sets `timeout`, and the node then
  fails with class `timeout` ("Script timed out after <n>ms"); an insulator wait has no such
  deadline (petri's command step at the revision Fabro 0.423 pins, read on 2026-12-03). The
  steward's wait is a script node, `fidfab-pr-wait`, so it sets a `timeout` above the three
  hours the helper listens and has an `outcome=failed` edge to the status check.
- A run that emits no event for the graph's `stall_timeout` is canceled, a quiet script node
  included; a command's output is such an event, a pending human question parks the clock
  (petri's watchdog and Fabro's `stall.rs` test, same revision). `fidfab-pr-wait` prints a line
  every half hour for that, and `tests/test-pr-steward.sh` holds that interval under every
  workflow's `stall_timeout`.
- `gh event listen` (gh 2.105, a preview on `github.com`) exits 8 at its `--timeout` and 1 when
  it cannot subscribe, and reports nothing from before it attached: `fidfab-pr-wait` keeps one
  `--follow` listener for its whole wait and reads the checks after each check suite event
  (probe runs on 2026-12-03, gh 2.106.0). A subscription belongs to the account, which may
  hold a limited number, and expires after 24 hours.
- `gh event listen` tries again after a server or network error, creating the subscription or
  attaching the stream, until its `--timeout`, and then exits 8 like a stream that had no
  event (`listen.go` of gh 2.106.0, read on 2026-12-03). Its status messages on stderr tell the
  two apart: `Listening for events.` each time the stream is attached, `…, retrying: …` while
  it is not. `fidfab-pr-wait` reads them with the events and ends the wait when the stream has
  been down for an hour; the messages are not documented, so a gh that words them otherwise
  gets the hour, not the three (probe with the real gh, same day).
- `gh pr checks` lists only the latest run of a check (same name, workflow and event), while
  `gh pr view --json statusCheckRollup` has every entry, a canceled run beside its rerun
  included (`aggregate.go` and `export_pr.go` of gh 2.106.0, read on 2026-12-03).
  `fidfab-pr-status` and `fidfab-pr-wait` both count the rollup, with `checks.jq`: a wait that
  counted otherwise would go on where the status check has work for the steward.
- Fabro authenticates an ACP agent whose `initialize` lists `authMethods`, and only with an
  `api-key` method. codex-acp always lists one, so `fidfab-codex-acp` empties the list when
  `auth.json` exists (a ChatGPT login, or an API key in it); Claude's adapter lists none.
- A usage limit (Claude, Codex, CodeRabbit) is a failed node like any other: Fabro does not
  classify ACP failures, and its retries wait at most 60 s. A run keeps the secrets it started
  with (`resume` too); another account takes `fabro secret set` and `fabro fork`, whose fresh
  sandbox the wrappers re-credential from the environment.
- A node that fails three times in a run with the same error ends the run, even when an
  `outcome=failed` edge leads on (Fabro's circuit breaker, "deterministic failure cycle detected
  ... repeated 3 times (limit 3)"; seen on 2026-11-25 when a usage-limited Codex review failed on
  three versions in a row). The count is over the whole run: a success of the node in between
  does not reset it, so a retry that worked twice still leaves the third failure fatal. The
  signature is the node, the failure class and the message with digits replaced by `<n>`
  (probe runs on 2026-12-02, Fabro 0.423). A script node's message is its exit status and its
  stderr: a refusal worded the same each time counts, one with a fresh commit hash does not,
  and `retry_policy="linear"` does not run a script that failed by its exit status again
  (probe runs on 2026-12-10, Fabro 0.423). A failure the graph expects is routed, not failed: a
  succeeded routing node adds nothing to the count, which is why `coderabbit-review.fabro`'s
  `check`, `recheck` and `run`, `preflight.fabro`'s `verdict` and `pr-steward.fabro`'s
  `publish` (for the refusals its preview explains, `fidfab-pr-reply`'s exit status 3) exit 0
  and print a label. An
  agent node cannot route its own failure, so a fallback inside a loop must stop calling the
  tool that failed: `codex-review.fabro` routes on `context.walls_codex`, which
  `fidfab-walls down codex` sets,
  and on `context.walls_independent`, which its `skipped` node sets when a person continues
  without the independent review; `coderabbit-review.fabro` on `context.walls_coderabbit`,
  which its own `down` node sets when a person continues without CodeRabbit; `preflight.fabro`
  probes Gemini again only while Codex is down, once `context.walls_gemini` (which
  `fidfab-walls coderabbit` does not reset) says it failed in the run.
- Fabro routes a routing node by the last JSON object in its output that carries a routing field
  (`preferred_next_label`, `outcome`, `failure_reason`, `suggested_next_ids`,
  `context_updates`); other JSON lines before it, such as CodeRabbit's agent output, are
  skipped, and in the `local` environment stderr is read with stdout. Labels match without
  regard to case or a `[X] ` prefix (probe runs on 2026-12-02, Fabro 0.423).
- Fabro finds those objects by counting braces from the first byte of the node's output, which
  is stdout and stderr in every environment (the script runs after `exec 2>&1`), and takes a
  `"` for a string's only inside a brace, where alone a `}` counts (`directive.rs` and
  `command.rs` of petri at the revisions Fabro 0.423 and 0.447 pin, read on 2026-12-18). So
  text before the directive is fine only without a `{`. One left unclosed makes the directive the inside of an object that
  never ends, and the node fails `bad_output`: a run of 2026-12-18 ended at the third such
  failure of the steward's `wait`, over a diff in a review comment the status listed. One
  closed after an object that carries a routing field leaves that object the last, so whoever
  wrote the text routes the node. A routing node therefore prints no `{` of text its helper did
  not write: `fidfab-pr-status` prints its listing with `｛` for each and says so
  (`pr-status.md`, the steward's copy, has them as written), and `fidfab-pr-wait` the lines of
  gh's listener likewise, not yet what gh says of its first read of the pull request. The
  `publish` node (git's and GitHub's messages, commit subjects) and CodeRabbit's `run` (the
  CLI's output) still print others' text as it is.
- A fork or a rewind clones the run branch at the checkpoint into a fresh workspace: nothing
  outside git survives, `.fidfab/` and `.git/info/exclude` included. `fidfab-state` carries
  `.fidfab/` in git notes. Hooks (Fabro 0.403, probe runs on 2026-11-24):
  - `checkpoint_saved` never runs.
  - `stage_complete` runs after the stage's checkpoint commit.
  - A forked run runs its hooks seldom if at all (none for its first stages, `stage_start` reported
    "no sandbox environment"), so the helpers restore, not a hook, and save as their stage starts.
    Since Fabro 0.444 `fabro rewind` starts a new run ID as well, without a start checkpoint, and
    its hooks seldom run either. The review loop counts its passes from the checkpoints for that
    reason.
  - Hooks see `FABRO_RUN_ID=petri`; the run id is the checkpoint's `Fabro-Run:` trailer.
  - Each hook writes a `.fabro-hook-context-*.json` into the workspace, which checkpoints commit
    unless `[run.checkpoint] exclude_globs` lists it. The server honors `exclude_globs` even
    though `fabro validate` calls it ignored, but an ignored path named there fails the
    checkpoint's `git add` ("paths are ignored"): `.fidfab/` is kept out by `.git/info/exclude`
    alone, and every helper that writes it restores first, which writes that exclusion.
- Fabro's Docker provider creates a sandbox without a runtime or a device request and rejects
  `resources.gpus` ("the docker provider does not configure GPU devices"; `create.rs` of
  sandbox-driver at the revision Fabro 0.423 pins, read on 2026-12-04). A sandbox has the
  host's GPUs only where the NVIDIA container runtime is Docker's default and the image asks
  it, which the nvidia target of the image does (`NVIDIA_VISIBLE_DEVICES=all`); `build.sh`
  ends an nvidia build by saying which holds. A script node in the `fidfab` environment then
  lists the GPU and torch reaches it (probe run on 2026-12-04, Fabro 0.423, with
  `[run.clone] enabled = false` and `[run.run_branch] enabled = false`, which clones and
  pushes nothing). In a container the runtime has handed GPUs, toolkit 1.20.2 sets
  `NVIDIA_VISIBLE_DEVICES` to `void` for the container's own process and its children only: a
  stage, which Fabro execs into the sandbox, still has the image's `all` (`/proc/1/environ`
  against a stage's environment in a sandbox with a GPU, 2026-12-04). Ask `nvidia-smi -L`
  whether a GPU arrived, not the variable.
- An imported component's `exit` must have exactly one predecessor; funnel through a
  `done` diamond.
- A graph may import one component under two node names (`summary` and `resummary` import
  `pr-summary.fabro`): each import is a copy of the component's nodes of its own, which the
  node count of `fabro validate` has twice (Fabro 0.447, 2026-12-20; no run has walked both
  yet).
- `@prompt` paths inside components are resolved relative to the importing workflow
  directory and must not use `..`. A nested import gets the directory of the component that
  imports it added to its prompt paths again (`components/components/prompts/…`), so a graph
  that imports components must lie in the workflow directory itself, where that prefix is
  empty: `review-loop.fabro` does, and its stages are `review_loop.codex.review` and so on
  (`fabro validate`, and probe runs with script nodes on 2026-12-02, Fabro 0.423).
- `max_node_visits` ends the run when a node exceeds it (the same probe runs), and so does
  `max_visits` by Fabro's documentation; a loop that must end gracefully counts its passes
  itself (`fidfab-review-loop`, in `.fidfab/`, which a fork gets back).
- `{{ secrets.* }}` is only valid inside `[run.environment.env]`; `{{ env.* }}` is not supported.
- `--auto-approve` takes a gate's first labeled edge in the order the graph declares them, a
  `freeform` one before it passed over (probe runs on 2026-12-28, Fabro 0.451): a re-check
  declared first, with no wait on its way back, goes round until `max_visits` fails the run.
- Human gate free text appears to downstream nodes as `human.gate.text`.
  A script node can capture it with `stdin_source="human.gate.text"`.
- `-I key=false` arrives as a boolean, not the string `"false"` the `[run.inputs]` default may
  be; compare with `inputs.key|string == "false"` in prompt conditionals.
- Prompts and `script=` are rendered once, when the run is created, from `goal`, `inputs` and
  `vars` only (`script=` takes plain `{{ inputs.NAME }}` substitution, shell-quoted). Anything
  known only inside the sandbox, such as the plan slug derived from the branch, is recorded by
  `fidfab-bootstrap` in `.fidfab/run.env` and read by later stages as `$FIDFAB_*`.
- In the sandbox HEAD is `fabro/run/<id>`. The branch the run started from exists as a local
  branch, but only the HEAD reflog (`checkout: moving from <branch> to fabro/run/<id>`) says
  which one it is; Fabro exports no variable for it.
- Each stage's environment carries Fabro's own github.com credential helper (`GIT_CONFIG_COUNT`:
  an empty `credential.https://github.com.helper` that clears the gh helper `fidfab-bootstrap`
  sets up, then a `credential-store` file that can be empty). No config file can win against
  that, so the Dockerfile appends gh through `GIT_CONFIG_PARAMETERS`; `tests/test-tools.sh`
  checks it.
- `[run.integrations.github.permissions]` only limits the run's `GITHUB_TOKEN` under Fabro's
  GitHub App strategy, where it is exactly the token's permissions and the App must grant every
  one (Fabro registers its App without `actions` and `statuses`; a run requesting more than the
  installation has fails at its first stage). The default token strategy injects the vault's
  `GITHUB_TOKEN` as is, so its scope is whatever token the user stored (`docs/github-token.md`).
  A stage's `GITHUB_TOKEN` is fixed at spawn while Fabro renews only its git credential store, so
  `docker/rootfs/usr/local/bin/gh` wraps `/usr/bin/gh` to read the token from that store;
  `tests/test-tools.sh` checks it.
- A run cannot push a commit that changes a file under `.github/workflows/`: GitHub rejects it
  from a token without the Workflows permission, which a run's token lacks unless Fabro
  passes on a classic token created with the `workflow` scope (`docs/github-token.md`; pull
  request #15), and Fabro pushes with every checkpoint. Leave those files alone in a run (the
  steward stops at a gate for a changed one while GitHub lacks the commit, `fidfab-pr-unpushable`;
  a run whose pull request cannot be opened for it ends before that gate). A new test runs from a script
  CI already calls (`tests/validate-workflows.sh`), and a change to a workflow file itself is handed over as a
  patch in the plan directory, for a person whose credential has the `workflow` scope to apply
  (`docs/plans/2026-12-07-fabro-ci-version/workflows.patch`). The Actions `GITHUB_TOKEN` cannot
  push a workflow file either, which is why CI's Fabro pin is a file of its own, and CI on a
  pull request that token opened waits for a person's approval (GitHub's documentation,
  2026-12-07).
- A pull request artifact (GitHub's public preview of 2026-12-15, on `github.com`: a Markdown
  or HTML document in the pull request's Artifacts tab, which a person sees after enabling the
  feature preview) takes one request, `PUT /repos/{owner}/{repo}/pulls/<n>/artifacts/<name>`
  with `body`, `type` (`generic`, Markdown, unless `embedded_html`) and an optional
  `commit_oid`, under the Pull requests write permission, an installation token's included.
  By name it creates the caller's own artifact or saves a new version of it (`201`, `200`),
  never another account's; the page is `<PR URL>/artifacts/<number>`, with the answer's
  `number`. The default listing has, of each artifact, the version of the pull request's head
  commit, else the one without a commit, else nothing: what is to stay listed while the head
  moves is published without `commit_oid` (the review records), and what must not be listed
  for a head with other code is published with it, a version for each head that has the same
  tree (the change summary, `fidfab-pr-summary`; an artifact keeps its `type`, so its
  Markdown fallback has a name of its own). The `gh-pr-artifact` extension is a client of the
  same request and sends the head commit unless told `--commit ''`; `gh api -F body=@<file>`
  sends it without the extension (GitHub's OpenAPI description and the extension's
  `client.go` at v0.5.1, read on 2026-12-17; probes with gh 2.106.1 that created nothing: the
  listing answers `200`, the `PUT` `404` for a pull request that does not exist and `422` for
  a name it does not take. A `PUT` that succeeds was not probed).
- `fabro install github` only registers a new App. An existing one takes
  `[server.integrations.github]` written by hand (`strategy = "app"`, `app_id` as a string,
  `client_id`, `slug`) and the vault secrets `GITHUB_APP_PRIVATE_KEY` (`--type file`, base64
  PEM), `GITHUB_APP_CLIENT_SECRET` and `GITHUB_APP_WEBHOOK_SECRET`; `fabro doctor` then runs its
  GitHub App check in place of the token one (probe server with a made-up App, 2026-11-24).
  `fabro secret set NAME` without a value needs a terminal. `scripts/setup.sh github-app` does
  all of it.
- Fabro commits a checkpoint after every node (`fabro(<run id>): <node> (<status>)`, empty
  when the node changed nothing) and pushes `fabro/run/<id>` each time, without updating
  `origin/<branch>` in the sandbox: `git fetch` before comparing with the remote. A push that
  fails mid-run only warns, and a later checkpoint pushes it again (docs.fabro.sh,
  execution/checkpoints, 2026-12-10): the next stage starts ahead of GitHub by a checkpoint,
  which `fidfab-pr-commits hold` leaves on the branch, holding only the commits above it. No node
  attribute turns this off (`[run.run_branch] push` is run-wide), so a stage that rewrites
  history must force-push it, and the nodes after it still add their checkpoints. Each
  `workflow.toml` takes those off again with a blocking `run_complete` hook
  (`fidfab-history-tree trim`).
- Nothing runs between an agent node and its checkpoint (the hooks come after the push), and
  the checkpoint takes what the node committed and what it left in the work tree. Work that a
  person is to approve before it is on the pull request must be out of git when the node
  ends: the agent itself runs `fidfab-pr-commits hold` as its last command, which bundles the
  commits `origin/<branch>` lacks after a fetch into `.fidfab/` and resets the branch to it
  (where the fetch fails, those above the newest checkpoint: the checkpoint's push may get
  through; the restore of such a hold fetches first, and puts nothing back until GitHub's
  branch is in HEAD, since an approval whose push answer was lost may have published them) (issue #52: the steward's drafted commits were on the pull request, and CI ran on them,
  before its approve gate, and the preview called them unpushed by the stale `@{u}`). An
  agent can skip a command, so the gate after it says what the branch holds all the same. A
  new command for an agent gets a helper of its own name: an older image's
  `fidfab-pr-reply` posts and pushes for any argument but `--preview`.
- The run branch is the pull request's branch, so the checkpoint of a script node moves the
  PR's head, and starts CI again, before the next node starts (`hooks.rs` of Fabro 0.423
  pushes with the commit). A node that reads the PR then finds no checks yet, and often
  `mergeable: UNKNOWN`:
  - No checks at all read as `done`, so `fidfab-pr-status` looks again while a head less than
    a minute old has none. A run of 2026-12-02 ended its steward and rewrote the history on a
    head pushed some three seconds before, whose CI run GitHub created two seconds later.
  - The steward's wait node runs `fidfab-pr-status` itself, after `fidfab-pr-wait`, and routes
    on it. A status node after the wait reads the wait's own checkpoint, whose CI has only
    just started (run of 2026-12-04: eight rounds on a green PR, each `UNKNOWN` with
    `total=0`, which sent the steward to work on nothing).
- `[[run.hooks]]` in `workflow.toml` reach the run, and command hooks run in the sandbox, in
  `/workspace`, with a stage's git credentials (probe runs on 2026-11-25, Fabro 0.423).
  `stage_complete` fires after the node's checkpoint is pushed; `run_complete`, then
  `sandbox_cleanup`, fire after the last checkpoint push with the sandbox still up, and
  Fabro pushes nothing after them. `checkpoint_saved` never runs (`fabro validate` warns).
  `FABRO_RUN_ID` is `petri` in a hook, not the run ID. A hook's output is not kept, and a
  blocking `run_complete` hook that exits non-zero does not fail the run: `fabro events`
  has `block: hook exited with code N` in a `run.note.recorded` event of kind `hook`.
- Edge conditions can read the run context (`condition="context.KEY=value"`). The
  `context_updates` of a routing node are run-wide: a later imported component sees the latest
  value, and a missing key takes the unconditional edge. `logical-commits.fabro` routes on
  `context.pr_status`, which `fidfab-pr-status` sets to its label. Script nodes cannot read
  the context, so `fidfab-pr-status` also writes the head it checked to
  `.fidfab/reviews/pr-head` for `fidfab-history-tree record`.
- The image installs ponytail as a Claude Code plugin and sets `PONYTAIL_DEFAULT_MODE=off`: at a
  level, the plugin's `SessionStart` hook puts the ponytail ruleset into every Claude session.
  A stage that wants ponytail names one of its skills instead (`ponytail:ponytail-review` in
  `review-ponytail.md`); `tests/test-tools.sh` and `tests/test-claude-acp.sh` check both.
  Every `claude plugin …` command is a start of Claude Code, which writes a machine and a user
  ID to `~/.claude.json` (`claude --version` does not): the Dockerfile puts the file back after
  the install, and `fidfab-doctor`, which runs in the build, reads `installed_plugins.json`.
- The image's skills (planning-with-files, CodeRabbit's code-review, Cloudflare's
  security-audit) are pinned to a commit each, as the ponytail plugin is (`*_REF` in the
  Dockerfile, `OWNER/REPO/<the skill's directory>#<full commit>`), since a skill is more than
  Markdown: planning-with-files registers hooks in its `SKILL.md` that run its
  `scripts/skill-hook.sh` once a session has loaded the skill, and security-audit ships node
  validators. The skills CLI (`npx -y "skills@${SKILLS_CLI_VERSION}"`, pinned to 1.10.1, since
  the check below trusts what it records) fetches a full commit by its SHA and records the repository
  (`source`), the `skillPath` and the `commit` it copied a skill from in
  `~/.agents/.skill-lock.json` (its own file, version 3 in 1.10.1, under `$XDG_STATE_HOME`
  when that is set); the Dockerfile's step fails unless they make up the ref, and
  `fidfab-doctor` shows the commit. The directory, since a
  repository can hold several skills of a name and `--skill` takes the first in the CLI's own
  search order: planning-with-files v3.29.4 has thirteen, one per agent, whose `SKILL.md`
  files and scripts differ. Unpinned,
  `--skill code-review` took whatever had the name: CodeRabbit's `main` renamed the skill
  `coderabbit-review` on 2026-12-01 and kept a `code-review` under `packaging/mcp/` without the
  section `coderabbit-review-fix.md` follows, so the pin is the release before, v1.2.2. Even
  a `SKILL.md`'s text can run commands, which Claude Code runs as it loads the skill
  (`` !`cmd` `` and a fenced block opened with ```` ```! ````; `runs.inlineShell` of
  `claude plugin validate --json`, 2.1.336). Read a commit's hooks, scripts and such commands
  before moving a pin; `tests/test-tools.sh` fails on a hook event or a kind of file it does
  not know, and on such a command.
- `[environments.*]` tables in `workflow.toml` only serve `fabro validate`; they are not sent to
  the server, and `fabro run` ignores `[run.environment] id` (Fabro 0.396). The environment must
  be in the server catalog (`scripts/setup.sh environment`) and selected with
  `--environment fidfab`, else runs silently use `default` (`buildpack-deps:noble`).
  `[run.environment.image]` is not honored as a run-level override; `resources` and `lifecycle` are.

## Style

- Commit messages: imperative subject under 72 characters, body explains why.
- American English in everything the repository holds: code, comments, output, prompts,
  documentation and the records in `docs/plans/` (behavior, canceled, labeled, summarize,
  analyze, gray, afterward; November 10, 2026). What others spell stays as they spell it: a
  quotation, or a name such as GitHub's `CANCELLED` and `aria-labelledby`.
- No emojis outside the README's headings and feature list. Plain Markdown. Do not add
  dependencies to the image without a comment explaining what uses them.
- Copyright Fideus Labs LLC, MIT licensed.
