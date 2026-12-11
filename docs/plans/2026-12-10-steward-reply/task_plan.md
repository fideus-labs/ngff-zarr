# Task plan: the ungated steward posts its replies after the fix is pushed

Issue: https://github.com/fideus-labs/fidfab/issues/51

## Goal

With `steward_gate=false`, the steward no longer replies to or resolves a review thread before
its fix is on GitHub: it commits the fixes and posts through `fidfab-pr-reply`, which pushes,
then resolves, then replies, as the gated path does.

## Current Phase

All phases complete

## Next Step

Nothing is open.

## Phases

### Phase 1: Survey
**Status:** complete

The steward's prompt, `fidfab-pr-reply`, `fidfab-pr-status`, `pr-steward.fabro`, the test and
the documentation that describe the ungated path.

### Phase 2: The prompt and the helper
**Status:** complete

The ungated branch of step 1 of `pr-steward.md`: commit, write `steward-replies.json`, run
`fidfab-pr-reply`; what to do when it fails. `fidfab-pr-reply` says which step stopped it: the
push (nothing was resolved or replied to), a thread's resolution or its reply.
`scripts/sync-components.sh`.

### Phase 3: Tests
**Status:** complete

`tests/test-pr-steward.sh`: the prompt's ungated branch, a rejected push, a failed resolution,
the messages, the thread ids an ungated status check leaves for the helper.

### Phase 4: Document
**Status:** complete

`docs/workflows.md`, `docs/testing.md`, `docs/limitations.md`, AGENTS.md, the header of
`fidfab-pr-reply` and of `pr-steward.fabro`.

### Phase 5: Verify
**Status:** complete

The repository checks in AGENTS.md; mutations of the prompt and of the helpers against the new
checks; the prompt as Fabro renders it; rehearsals of the prompt with an agent.

## Acceptance criteria

- [x] The ungated prompt has the steward commit its fixes and post through `fidfab-pr-reply`; it names no `addPullRequestReviewThreadReply` or `resolveReviewThread` for the agent to call. Checked in `tests/test-pr-steward.sh`, and in the prompt as Fabro 0.423 renders it for `-I steward_gate=false`.
- [x] A push that is rejected resolves no thread and posts no reply, keeps the replies for a retry and says so (issue, point 1). Tested on the helper; in a rehearsal the agent then left the threads alone and wrote why in the steward log.
- [x] A resolution that fails posts no reply for that thread, and a retry finishes both (issue, point 2). Tested on the helper, which names the step and the thread and shows GitHub's answer. The prompt has the reply posted unresolved only for a refusal, or for another error that is not a server or network error or a timeout and failed in an earlier round too; otherwise the thread waits, unanswered, for a later round. A rehearsal showed the reply posted unresolved for a resolution that kept failing, under the earlier rule (after any second failure).
- [x] The fixes of step 1 are committed and pushed before the rebase of step 2 (issue, point 3). The test holds the prompt to that order; in a rehearsal with a conflicting branch the rebase started on a clean tree, after the helper had pushed and posted.
- [x] The gated branch of the prompt (rendered: no mention of the helper) and the graph, but for a comment, are unchanged. `fidfab-pr-reply` changed for both paths, after the review loop: it names the step and the thread that stopped it, reads each thread before its reply and posts no second time a reply already there, reads it again after a reply that failed (three times, 10 s apart), takes back a resolution of its own whose reply it could not post, and shows GitHub's answer to a failed resolution.
- [x] `tests/test-pr-steward.sh` checks the above and fails on a prompt or a helper changed back: the mutations listed in `progress.md`, each failing the checks written for it.
- [x] `tests/validate-workflows.sh`, `scripts/sync-components.sh --check`, `shellcheck -S warning` and the other host tests pass.
- [x] The documentation says how the ungated steward posts: `docs/workflows.md`, AGENTS.md, `docs/testing.md`, and `docs/limitations.md` for what has not been seen.

## Decisions Made

| Decision | Rationale |
|----------|-----------|
| The ungated steward posts through `fidfab-pr-reply` (the issue's second fix), not by hand in a new order | The order then has one implementation, which the test already holds to push, resolve, reply, and which does not repeat a posted reply on a retry. A prompt that only lists the order leaves it to the agent each round. |
| The agent runs the helper itself; the graph is unchanged | A `steward -> publish` edge would post a replies file nobody approved in a gated run that left one behind, and a script node that fails three times with the same error ends the run (Fabro's circuit breaker), where an agent can read the failure and leave the threads for a later round. |
| Step 1 before step 2: the fixes are pushed and the replies posted, then the branch is rebased | The issue's order. A reply may then cite a commit the rebase replaces, as a rehearsal showed; the history rewrite at the end of the run replaces every commit a reply cites anyway. |
| After a second failed resolution the reply goes out with `"resolve": false` only for a refusal, or for a thread whose resolution failed in an earlier round too with an error other than a server or network error or a timeout; otherwise the thread waits, unanswered, for a later round | With the resolution first, a token that may not resolve would leave the thread unanswered, and the steward at work on it, every round. But answered and unresolved, a thread keeps the pull request from done until its reviewer resolves it (issue, point 2), which a failure that passes must not cause (Codex review, pass 1), however often it comes back (CodeRabbit review, pass 1). |
| A reply the helper could not post, and does not find when it reads the thread again, takes back its thread's resolution, if the helper made it | Resolved and unanswered, the thread drops out of the next listing, and the reply with it (Codex review, pass 1). GitHub's own state then lists it again; no queue has to outlive the round. A reply GitHub took although gh got no answer is there on that read: taking the resolution back would leave the thread answered and open, which only a retry in the same round puts right (Claude review, pass 1), so a read that fails is made again, three times in all, 10 s apart (Claude review, pass 2). A thread resolved before the helper ran is left resolved (Codex review, pass 2). Where taking the resolution back fails too, the thread stays resolved without its reply: the steward tries the reply once more after the others, then takes it out of the file and names the thread in its log and summary (`docs/limitations.md`). |
| The helper does not post a reply a second time to a thread whose last comment is that reply of ours, with the marker | A reply GitHub took whose answer never reached gh would be posted again on the retry the prompt asks for (Codex review, pass 1). It compares the text, line ends and surrounding white space aside: a different reply to such a thread, an operator's follow-up or a correction after a partial publish, is posted, where the marker alone dropped it on the gated path too (Claude review, pass 1). One read per reply, and up to three more, 10 s apart, after a reply or a resolution that failed. |
| The helper says which step stopped it, and for which thread | gh's own error names neither. In a rehearsal the agent had to work out from the replies file that it was the resolution; a reply that failed after its resolution would have looked the same and got the wrong remedy. |
| A reply that needs no commit waits too when the push is rejected | The helper cannot tell which replies cite the commits, and the gated path behaves the same. Seen in a rehearsal; left as it is. |
| No check that the work tree is clean in the helper | Hooks leave untracked `.fabro-hook-context-*.json` files in the workspace, and the gated preview already shows uncommitted changes to the person approving. The prompt asks for the commit. |
| The format of the replies file is written out in the ungated branch, not shared with `partials/steward-replies.md` | The partial forbids what the ungated steward must do (push, run the helper, read comments nobody screened). Three lines repeated. |

## Errors Encountered

| Error | Attempt | Resolution |
|-------|---------|------------|
| `fabro` not installed in the sandbox, so `tests/validate-workflows.sh` stopped at `command -v fabro` | 1 | `scripts/fabro-version.sh install`, as CI does: the pinned release, checked against its SHA-256. |
| A probe server would not start: `server.auth.methods: field is required`, then `SESSION_SECRET is not set`, then `FABRO_DEV_TOKEN is not set` | 3 | A settings file with `[server.auth] methods = ["dev-token"]` and both variables, made up for the probe, in a `HOME` under `/tmp`. |
| `fabro run`: `Authentication required`, then no environment `default`, then `no LLM provider is ready` for a graph with one ACP node | 3 | `fabro auth login --dev-token`, `--environment local`, and a `litellm` provider row that points at a closed port. |
| `fabro run --dry-run` keeps no rendered prompt (`[Simulated] steward`) | 1 | A real run with a stand-in ACP agent that writes the prompt it is sent to a file. |
| A mutation did not apply after the prompt was reworded: the mutation script's anchor, not the test's | 1 | Anchor moved; all mutations run again after every change of wording. |
| No Claude credential in the shell of this stage, so the rehearsal could not start `fidfab-claude-acp` | 1 | Subagents of this session on opus, given the rendered prompt word for word. |
| The rehearsal's shells had this run's `FIDFAB_*` variables, not the scratch repository's | 1 | A fault of the harness, not of the prompt: the agents loaded `.fidfab/run.env` themselves, which the helpers and `fidfab-claude-acp` do in a run. |

## Notes on what was verified, and what was not

- Not seen: the steward stage in a Fabro run with `steward_gate=false`, and anything against
  GitHub. The helper is tested against a stubbed `gh`; the rehearsals used a stand-in `gh`
  and a local bare remote, outside Fabro (`docs/limitations.md`).
- The three rehearsals ran on the prompt and the helper as they were before the helper named
  the failed step, and before the review loop's changes to both (`progress.md`). Those are
  tested; the rehearsals were not run again.
- A rehearsal is one run of one model. It shows the prompt can be followed as meant, not
  that it always will be.
- No Actions run and no image build: the sandbox has no Docker daemon. `docker/rootfs/`
  changed (`fidfab-pr-reply`), which CI's image workflow builds on the pull request.
- `docs/graphs/*.svg` not rendered again: the graph changed in a comment only.
