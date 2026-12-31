# Known limitations

- The workflows are validated offline with `fabro validate` and the ACP handshake has been
  tested against the published adapters; end-to-end runs depend on your subscriptions and
  the first full image build on your machine.
- Fabro's standalone runner ignores `[run.integrations]`; the server-managed run path injects the
  GitHub token. Running under `fabro run` against a local server is the supported mode.
- Fabro resolves component prompt paths relative to the importing workflow, so components are
  vendored per workflow (`scripts/sync-components.sh`). A component under `components/` cannot
  import another: Fabro would add the directory to the prompt paths twice. The one graph that
  imports components, `review-loop.fabro`, is vendored into the workflow directory itself.
- The review loop has not run in a live run yet. Probe runs (Fabro 0.423, script nodes, the
  `local` environment) showed that the nested imports resolve and route, that the loop ends
  after a clean pass and after the fifth, and that an image without `fidfab-review-loop` runs
  one pass; `fabro validate` and a dry run walk the real graphs. The `begin` node, which
  records the branch diff a pass starts from, came after those probes; `tests/test-review-loop.sh`
  runs its script and the helper's comparison. Not seen: the agent stages and gates inside the
  loop, and CodeRabbit's rate limit over several passes.
- No live run has published the review records as a pull request artifact yet
  ([workflows.md](workflows.md#the-review-records)). GitHub's artifacts are a public preview
  that may change. Probes that created nothing (gh 2.106.1, an App installation token,
  2026-12-17) showed the request `gh` sends and that GitHub routes it to the artifact
  endpoint, which asks for the Pull requests write permission; a request that succeeds, and
  the Artifacts tab after the head has moved, were not seen. Nor was the `creator.id` GitHub
  lists for an artifact an App's installation token published: the stage's look for its own
  artifact, after a request without an answer, takes it to be the id GraphQL's `viewer`
  gives (the bot user's, as on its comments). Were it the App's id, the look would find
  nothing, and an artifact GitHub saved without the answer reaching the stage would get the
  comment as well: a second copy, none lost. Where GitHub refuses the artifact, the records go into a comment on the pull
  request, as before. The records are published in full unless GitHub answers that they
  are too long, when the stage abbreviates the earlier passes' records and publishes again,
  or go into the comment, which is abbreviated too; each run of the stage that publishes
  the artifact saves a new version of it (the comment fallback saves none); whether an artifact or an earlier version of it can be
  deleted, and whether its page is seen by anyone but those who see the pull request, was
  not checked. Read the records before the pull request stage when a review may quote
  personal data: what they publish may not be removable.
- No live run has published the change summary yet either ([pr-summary.md](pr-summary.md)).
  It is the same request with the type `embedded_html` and a `commit_oid`, which was read in
  GitHub's OpenAPI description and never sent: how the Artifacts tab shows the HTML page, the
  size it takes, which version it lists while Fabro's checkpoints move the head between
  two publications, and whether GitHub takes a `commit_oid` other than the head's were not
  seen (the head is sent its version first, so such a refusal costs the commit below alone). The helper is tested against a stub of `gh`
  (`tests/test-pr-summary.sh`), and its drawing by its geometry, not by eye. Where GitHub
  refuses the page, a smaller one, then the Markdown report, then the description's section
  alone carry the summary, and the report stays in `.fidfab/summary/`. A summary is a
  model's explanation held to collected facts: the check proves that the facts it cites
  exist and that a status is what its evidence says, not that the prose is right
  ([what it is held to](pr-summary.md#the-explanation-and-what-it-is-held-to)).
- The change summary's evidence producers are commands of the repository, run only with
  `-I summary_evidence=true`, without the run's tokens in their environment but as the
  sandbox's user, with its network and file system: no jail. Such a command can read the
  run's tokens where that user can (its parents' environment in `/proc`, Fabro's git
  credential store), so approve it only for branches you would let run tests. A producer that
  declares `lfs = true` has every Git LFS file of the commit fetched for its checkouts, not
  only those it reads.
  `.fidfab/summary/`, their images included, is saved to `origin` in git notes with the rest
  of `.fidfab/`.
- Fabro ends a run at a node's third failure with the same message, counted over the whole run,
  however many retries worked between (probe runs on 2026-12-02, Fabro 0.423). The nodes that
  call CodeRabbit route instead of failing, so its gate can be retried in every pass; the
  preflight's verdict routes too, so a wall still down at a re-check costs nothing. Gemini's
  review, the independent review once Codex is down, is an agent stage and cannot: its third
  failure in a run ends the run, also when a retry at the gate came too early. So do the
  preflight's probes of Claude and Codex: their third failure ends the run, so re-check the walls
  once the cause is fixed. Gemini's probe, which fails in every pass in a project without access
  to Neon, runs again at a re-check only while Codex is down too, once it failed in the run.
  Whether a fork of that run starts with a fresh count is not known: `fabro fork` needs a
  GitHub-backed run, which the probes did not use.
- A `fabro fork` and, since Fabro 0.444, a `fabro rewind` start a new run, whose hooks Fabro
  seldom runs, so their checkpoints got no note of `.fidfab/` and the review loop counted from
  one again in each. The loop now counts its passes from the checkpoints, and the helpers note
  `.fidfab/` as a stage starts (`fidfab-state stage`); that is tested against local
  repositories, not yet in a live fork or rewind. A checkpoint that a gate, a conditional node or the end of the run follows still gets no
  note in a run without hooks, so a fork of a fork that starts there starts without `.fidfab/`
  ([Forks](workflows.md#forks)).
- `fabro graph` needs a ready LLM provider on the server before it renders.
- The history rewrite cannot keep Fabro from committing and pushing the empty `fabro(...)`
  checkpoints of the nodes that run after it; only the workflows' `run_complete` hook
  (`fidfab-history-tree trim`) takes them off again. A rewritten pull request branch keeps
  them when the hook fails, with an image built before the helper had `trim`, and in a
  workflow of your own without the hook ([Commit history](workflows.md#commit-history)).
- The history rewrite has run in live runs (pull requests #28 and #31): Fabro committed and
  pushed the next checkpoints on top of the rewritten branch, which kept its rewritten
  commits. The `trim` hook has not run in a live run yet. Probe runs (Fabro 0.423) showed when
  and where a `run_complete` hook runs and that a failing one does not fail the run, but not
  this hook on a rewritten branch.
- The `steward-in-progress` label has not been set or removed on GitHub yet: `fidfab-pr-label`
  is tested against a stubbed `gh`, and probe runs of the steward and the history rewrite
  (Fabro 0.423, the `local` environment, the same stub) set it, removed it and went on when
  either stage failed. It stays on the pull request of a run that fails or is canceled
  between the steward's start and the end of the history rewrite, also when a `fabro fork`
  of that run, a new run on a branch of its own, gets to the end, and when the stage that
  removes it fails ([The steward-in-progress label](workflows.md#the-steward-in-progress-label)).
- The steward's hold of its drafted commits (`fidfab-pr-commits`) has not run in a live run
  yet: it is tested against local repositories that stand in for GitHub. It is a command the
  draft and revise agents run as their last step, so the work of a stage that skips it, fails
  before it or changes the checkout after it is pushed with Fabro's checkpoint all the same,
  with the held commits a revise stage had put back when it failed;
  the reply preview, which a failed draft or revise leads to, lists that work as already on
  the branch. An amend of a checkpoint that takes a new author date is told from the
  checkpoint by the reflog alone: in a checkout that keeps none (`core.logAllRefUpdates=false`,
  or `.git/logs` removed), where `git reflog` prints nothing and does not fail, the hold takes
  it for the checkpoint and leaves it on the branch, as it does, saying so, where `git reflog`
  fails; the commits above the amend are held either way. The held commits travel in the
  run's git notes on origin, which anyone who can read the repository can read and GitHub's push
  protection does not scan, from the end of the stage that drafted them, approved or not, until
  the notes are deleted
  ([Review comments are untrusted](workflows.md#review-comments-are-untrusted)).
- The gate for a workflow file GitHub refuses has not run against GitHub, and in Fabro only
  auto-approved, with stand-ins for the helpers (0.451, 2026-12-28): the check is tested against a
  local repository whose receive hook refuses such a push, and what the agent does when you have it
  take the change off the branch is a prompt no run has followed yet. Nor has it been tried whether
  GitHub takes the history rewrite of a branch with such a change, once a person has pushed that,
  from the run's token. The check is the steward's: a run whose pull request could not be opened for
  such a file ends without one, as for any other reason
  ([Workflow files GitHub refuses](workflows.md#workflow-files-github-refuses)).
- The text of a workflow change GitHub refuses is on origin all the same, in the run's git notes: the
  gate's listing quotes it, up to 20000 characters. Anyone who can read the repository can read it
  there, whatever is chosen at the gate, until the notes are deleted
  ([Workflow files GitHub refuses](workflows.md#workflow-files-github-refuses)).
- The stage that takes a workflow change off the branch can push back a commit a person took off
  GitHub's branch, where the sandbox never fetched the branch while it had that commit (Fabro's
  pushes leave no record in the sandbox), or where the commit got a new author date in the sandbox
  (`git commit --amend --reset-author` or `--date`) or was folded into another one there: it is
  known by its author and that date. If you rewrote the branch, compare
  `git log origin/<branch>..HEAD` in the sandbox with the forced pushes in the pull request's
  timeline before you choose [T]
  ([Workflow files GitHub refuses](workflows.md#workflow-files-github-refuses)).
- A round for approved reviewers (`steward_auto`) has not run in Fabro or against GitHub.
  `fidfab-pr-status` is tested against a stubbed `gh`, and the graph with `fabro validate`; that
  GitHub's API names an App's comments by a `Bot` with a login without `[bot]`, and gives a
  comment's `editor`, was read from the review comments of a public repository (cli/cli,
  2026-12-15). Not seen: how it names the account of a GitHub App's own token (`viewer`), which
  the helper takes to end in `[bot]`; named otherwise, the steward's replies are not known as its
  own, and a thread it answered goes to the screen. The list does not vouch for what an
  approved reviewer writes ([Approved reviewers](workflows.md#approved-reviewers)).
- The ungated steward (`steward_gate=false`) has not posted through `fidfab-pr-reply` in a live run
  yet. Probe runs (Fabro 0.423, the `local` environment, a stand-in ACP agent) showed the prompt
  each setting of the gate renders, and the helper is tested against a stubbed `gh`. In three
  rehearsals outside Fabro (2026-12-10: Claude opus, that prompt, a scratch repository, a stand-in
  `gh` that logs its calls) the agent committed, posted through the helper and only then rebased a
  conflicting branch; resolved and answered nothing when the remote rejected the push; and posted a
  reply unresolved, saying so, when resolving kept failing (a rule the prompt now keeps for a
  resolution GitHub refuses, or one that failed in an earlier round too, other than by a server or
  network error or a timeout). Not seen: the stage in a run, and any of it against GitHub, included
  the helper's reads of a thread (before a reply and after one that failed), whether GitHub hands
  back a reply's text as it was posted (the helper ignores line ends and white space around it), and
  its `unresolveReviewThread` after a reply that failed or after a failed resolution it could not
  read the thread after. A reply that fails twice, where taking back its thread's resolution failed
  as well or the thread was resolved before, leaves the thread resolved without its reply: no later
  round lists it, and only the steward's log and summary name it. The other way round, a reply
  GitHub took although gh got no answer, where three reads of the thread 10 s apart fail and taking
  its resolution back works, leaves the thread open and ending with our reply. The retry resolves it
  if it can read and resolve the thread; if it cannot, the steward takes the reply out for a later
  round, which lists the thread as `(last reply is ours)` and leaves it: the pull request stays
  `pending` until its reviewer resolves the thread, and the helper's messages on the retry (neither
  resolved nor replied to, its reply not posted) speak of that run only. A comment made in the
  seconds between the helper's read of a thread and its resolution or reply is not seen: the
  thread is resolved, or answered, over it. So is one published after the listing in the second
  its last comment was, since GitHub gives whole seconds.
- `fabro run` ignores `[run.environment] id` in `workflow.toml` and uses the server's `default`
  environment unless `--environment fidfab` is passed (Fabro 0.396); an unknown id is not an
  error either. `fabro inspect <run>` shows the resolved image under `run.environment.image`.
- `fabro run` does not send `[run]` settings from `~/.fabro/settings.toml` to the server (Fabro
  0.415 warns about it), so the default model lives in each `workflow.toml` `[run.model]`. Remove
  any `[run.model]` left in `settings.toml` by the former DeepSeek setup step. The warning stays
  as long as the `[run.git.author]` block of `scripts/setup.sh author` is there, and that block
  must stay: a server on the same machine reads the file itself and applies it to every run
  (`fabro inspect <run>` shows it under `run.git.author`; seen with Fabro 0.423). It is one
  person's identity, so it does not belong in a checked-in `workflow.toml`.
- If the install wizard set up OpenAI via Codex device login, that ChatGPT-subscription OpenAI
  credential stays unused; the workflows select the `litellm` provider explicitly.
- Vertex AI Standard pay-as-you-go capacity is shared; bursts can return `429`. LiteLLM retries,
  and Fabro retries the stage; a budget alert in Google Cloud Billing notifies but does not cap spend.
- Subscription credentials (Claude Code OAuth token, Codex `auth.json`) expire and rotate;
  `scripts/setup.sh codex` copies the current `auth.json` again; for Claude Code, run
  `fabro secret rm CLAUDE_CODE_OAUTH_TOKEN` first, then `scripts/setup.sh claude` (setup keeps
  a secret that is already set).
