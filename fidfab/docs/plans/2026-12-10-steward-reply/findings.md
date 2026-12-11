# Findings

- The three faults of issue #51 are all in the ungated branch of step 1 of
  `components/prompts/pr-steward.md`: it replies, then resolves, and only step 4 commits and
  pushes. `fidfab-pr-reply` already has the order the issue asks for (push, resolve, reply),
  and `tests/test-pr-steward.sh` holds it to it.
- `fidfab-pr-status` writes `.fidfab/reviews/pr-threads.json` in ungated runs too, so
  `fidfab-pr-reply` can check an ungated steward's replies against it. A round whose status
  check failed has no listing (`status -> steward [condition="outcome=failed"]`; the helper
  removes both files first): the helper then refuses to post, and the threads wait for a round
  that has one.
- `fidfab-pr-reply` adds the `<!-- fidfab-steward -->` marker itself. The ungated prompt told
  the agent to end each reply with it; through the helper it must not.
- The graph stays as it is. A lingering `steward-replies.json` is possible in a gated run
  (`preview -> done` on a failed preview), so a script node after `steward` that ran the helper
  would post replies nobody approved.
- A work tree cannot be required clean by the helper: hooks leave untracked
  `.fabro-hook-context-*.json` files in the workspace (AGENTS.md). `git rebase` refuses only
  on changes to tracked files, which committing the fixes in step 1 takes away.
- The helper stops at the first step that fails, which is what gives the order its meaning: a
  rejected push resolves and answers nothing, a failed resolution posts no reply. Only the
  second half was said in a comment, and neither was tested; both are now.
- A resolution that always fails (a token that may not resolve) would, with the resolution
  first, leave the thread unanswered round after round. The prompt therefore has the steward
  post that reply without resolving: the thread then ends with our reply and waits for its
  reviewer, which is where the old order left it. At first it did so after any second failure;
  since the review loop (`progress.md`), only for a refusal, or for another error that is not a
  server or network error or a timeout and failed in an earlier round too. An error that may
  pass leaves the thread unanswered for a later round, since answered and unresolved it would
  keep the pull request from done after GitHub recovered.
- gh prints GitHub's answer to a failed mutation on stdout, and only its messages on stderr
  (`gh: Resource not accessible by integration`): the error's type, `FORBIDDEN`, is in the
  answer alone (gh 2.106.1 against a local server answering as GitHub does, 2026-12-10). The
  helper shows the answer to a failed resolution, by which the prompt tells a refusal.
- How to see a prompt as Fabro renders it (0.423): `fabro validate` does not print it, and a
  `--dry-run` keeps only `[Simulated] <node>`. A real run does it, without a model: a server
  with `[server.auth] methods = ["dev-token"]`, `SESSION_SECRET` and `FABRO_DEV_TOKEN` set,
  `fabro auth login --dev-token`, an `[llm.providers.litellm]` row (any `base_url`; a run is
  refused while no provider is ready, also for an ACP node) with a `LITELLM_API_KEY` secret,
  `--environment local`, and as `acp.command` a script that answers `initialize`,
  `session/new` and `session/prompt` and writes the text of the last to a file. `-I key=false`
  shows as the boolean `false` in the run's inputs, as AGENTS.md says.
- The shell of this stage's agent had no `CLAUDE_CODE_OAUTH_TOKEN` (the names of its
  variables, 2026-12-10), so it could not start `fidfab-claude-acp` to try a prompt. A
  subagent of the session, given the rendered prompt and a stand-in `gh` first on `PATH`,
  stands in for the stage; its shell keeps no environment between commands, so the harness
  has to tell it to source one.
- What the rehearsals showed beyond the order holding:
  - All three agents set `"resolve": false` for the thread they answered with evidence and
    no change, reading "actually addressed" as "changed the code". That thread then ends with
    our reply and waits for its reviewer. The gated partial has the same words.
    Both prompts now count a point disproved with evidence as addressed, to be resolved
    (CodeRabbit, review loop pass 3).
  - With the push rejected, the reply that needed no commit was not posted either: the
    helper stops at the push for all of them.
  - A reply cites the commit as it was pushed; the rebase of step 2 then replaces it.
  - Each run of the helper that gets past the push writes its `## <time> fidfab-pr-reply`
    heading to the steward log, also when it then posts nothing, so retries leave empty
    headings. Not changed here.
  - `gh pr checks` after a force-push still shows the run of the old head; the prompt says
    not to wait, and the workflow's wait reads the status afterwards.
