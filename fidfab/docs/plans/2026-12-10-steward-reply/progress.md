# Progress

- 2026-12-10: Plan written after reading issue #51, `components/prompts/pr-steward.md`, the
  gated prompts and `partials/steward-replies.md`, `fidfab-pr-reply`, `fidfab-pr-status`,
  `components/pr-steward.fabro`, `tests/test-pr-steward.sh` and the steward sections of
  `docs/workflows.md`.
- 2026-12-10: The ungated branch of step 1 of `pr-steward.md` rewritten: commit each fix,
  write `steward-replies.json`, run `fidfab-pr-reply`, all before step 2; what to do after a
  failed push and after a failed resolution. Step 4 now names the fixes of steps 2 and 3.
  `fidfab-pr-reply` says that nothing was resolved or replied to when its push fails.
- 2026-12-10: `tests/test-pr-steward.sh`: a rejected push (nothing resolved or posted, the
  message, the replies kept), a failed resolution (no reply, both kept; the stub's
  `GH_FAIL_RESOLVE`), the thread ids an ungated status check writes for the helper, and six
  checks of the prompt. 200 checks pass (202 with the two of the entry on the helper's
  messages below).
- 2026-12-10: Mutations on a scratch copy, each failing the check written for it, run again
  after every change of wording; seventeen at the end. The helper: no push, a push failure
  ignored, no message, a resolution failure ignored or not named, a reply failure ignored or
  not named, the reply ahead of the resolution. The prompt: as at the merge base (two
  checks), no replies file, the marker by hand, the commit after the helper, the commit left
  to step 4, the rebase ahead of the replies, the helper named for the gated steward.
  `fidfab-pr-status`: the check file written in gated runs only.
- 2026-12-10: Probe runs, Fabro 0.423.0-nightly.0 with a server of its own under `/tmp`, the
  `local` environment and a stand-in ACP agent that records the prompt it is sent: with
  `-I steward_gate=false` the stage gets the ungated branch word for word and nothing of the
  gated one; with `-I steward_gate=true` and with the input left at its default it gets the
  gated branch and no mention of `fidfab-pr-reply`. No template syntax is left in any of them.
- 2026-12-10: `docs/workflows.md`, `docs/testing.md`, `docs/limitations.md`, AGENTS.md and the
  headers of `fidfab-pr-reply` and `pr-steward.fabro` updated; components synced.
- 2026-12-10: `tests/validate-workflows.sh` (pinned Fabro, installed by
  `scripts/fabro-version.sh install`), `scripts/sync-components.sh --check`,
  `shellcheck -S warning` on all scripts, `node --check tests/acp-smoke.mjs` and the host
  tests (`test-effort-levels`, `test-model-aliases`, `test-fork-state`, `test-codex-model`,
  `test-review-wrappers`, `test-bootstrap`, `test-setup`, `test-build`, `test-logical-commits`,
  `test-pipeline-order`, `test-review-loop`, `test-fabro-version`, `test-workflow-toml`) pass.
- 2026-12-10: Three rehearsals of the ungated prompt, outside Fabro: the rendered prompt,
  word for word, given to a fresh Claude opus agent on a scratch repository with a local bare
  remote and a stand-in `gh` that logs each call with its caller and keeps the threads' state.
  Judged by that log, the remote and the reflog, not by the agents' accounts.
  - A pull request that conflicts with `main`: the fix committed (02:48:37), then
    `fidfab-pr-reply` pushed, resolved the one thread and posted both replies (02:48:44),
    then the rebase began (02:48:48) on a clean tree and was pushed with
    `--force-with-lease`. The thread marked `(last reply is ours)` was left alone.
  - A remote that rejects every push to the branch: no resolution and no reply, the remote
    where it was, the fix committed locally, both replies kept, the rejection in the steward
    log. The agent ran the helper twice and did not force.
  - A resolution that always fails: two runs of the helper, each stopped at the resolution
    with no reply posted; then `"resolve": false` and a sentence in the body, and both
    replies posted.
  In all three every mutation came from `fidfab-pr-reply`; no agent called GraphQL itself.
- 2026-12-10: From the rehearsals: the helper's failure named neither the step nor the thread
  (the agent inferred the resolution from the replies file). It now prints
  `could not resolve thread <id>: its reply was not posted` or
  `could not post the reply to thread <id>`, the prompt says that it does, and the test
  checks both lines. Rendered through Fabro again after that change: as before.
- 2026-12-10: All checks of the entry above run again on the final state; they pass, with
  202 checks in `tests/test-pr-steward.sh`.
- 2026-12-10: Codex review, pass 1 of the review loop. `fidfab-pr-reply` reads each thread
  before it replies and posts nothing to one that already ends with our reply, and takes back
  the resolution of a thread whose reply failed (`unresolveReviewThread`); it says so in its
  message. The ungated prompt hands a thread it fixed to its reviewer only when GitHub refuses
  the resolution or it failed in an earlier round too, and defers it otherwise.
  `tests/test-pr-steward.sh`: a thread that cannot be read, a failed reply that takes the
  resolution back (or says it could not), a reply whose answer was lost, and two checks of
  the prompt; 217 checks pass. Mutations: the read skipped, its failure ignored, no taking
  back, taking back without a resolution, and the prompt's old wording each fail their checks.
- 2026-12-10: Claude review, pass 1 of the review loop. `fidfab-pr-reply` held back any reply
  to a thread that ended with ours, a different one included (an operator's follow-up in a
  gated run): it now holds back only the same text. After a reply that fails it reads the
  thread again, and keeps the resolution of a reply it finds there. The read's filter runs in
  the helper, not in `gh --jq`, and the stub answers it with a GraphQL payload, so the test
  runs it: a lost answer found at once, and on the retry when that read fails; a new reply to
  a thread ending with ours, the same text by someone else, ours without the marker, ours
  with other line ends, a thread GitHub does not know. 227 checks pass. Mutations: no text
  compared, no normalising, no `viewerDidAuthor`, no read after the failure, and a failed read
  taken as a find each fail their checks. AGENTS.md's paragraph rewrapped.
- 2026-12-10: CodeRabbit review, pass 1 of the review loop. The ungated prompt handed a thread
  to its reviewer when its resolution had failed in an earlier round too, a 502 in two rounds
  included, which would keep the pull request from done after GitHub recovered. A server or
  network error or a timeout now never does that, however often it comes back; the earlier
  round still decides for any other error that is not a refusal, so an unknown one that does
  not pass does not send the steward back round after round. `tests/test-pr-steward.sh` has a
  check for it (228 pass); the old wording fails it and the reworded refusal check. Its
  confirming run found that a reply failing for good stays first in the helper's file and
  holds up the replies after it: the prompt defers such a reply as well, with a check (229).
- 2026-12-10: Codex review, pass 2 of the review loop. The helper read only a thread's last
  comment before a reply, and took back the resolution of any thread whose reply failed, one
  its reviewer had resolved since the listing included: it now reads `isResolved` in the same
  query and takes back only a resolution of its own, and the stub keeps each thread's
  resolution and answers only the fields asked for. The prompt deferred only a resolution or a
  reply that failed again, so a thread that cannot be read held up the replies after it; it
  defers that read too. It also dropped a failed reply whose thread the helper left resolved
  (taking the resolution back failed too), which no later round lists: it now tries that reply
  once more after the others, and failing that names the thread as resolved without its
  reply. 235 checks pass. Mutations: taking back whatever the state before, a query without
  `isResolved`, and the prompt's old paragraph each fail their checks.
- 2026-12-10: Claude review, pass 2 of the review loop. After a reply that failed, one failed
  read of the thread took the resolution back, which leaves a thread that has the reply
  answered and open: the helper now reads it up to three times, 10 s apart, and
  `docs/limitations.md` names what is left when all three fail. A failed resolution now shows
  GitHub's answer, which alone has the error's type (`FORBIDDEN`, probed with gh 2.106.1), and
  the prompt points at it. The prompt checks run on its words, not its lines, so rewrapping
  breaks none. The plan's criteria and findings describe the final state. 240 checks pass.
  Mutations: one read only, the answer not shown, and the prompt without the answer each fail
  their checks; the prompt rewrapped passes. Not done: a helper that goes on past a thread it
  could not read, resolve or answer (the review's suggestion for a follow-up).
- 2026-12-10: CodeRabbit review, pass 2 of the review loop. GitHub may resolve a thread whose
  answer gh never gets: `fidfab-pr-reply` then stopped with the thread resolved and its reply
  unposted, which no later listing has. After a failed resolution it now reads the thread
  again (three tries, 10 s apart, as after a failed reply; the loop is a function both use):
  resolved, it goes on to the reply; not resolved, it stops as before; unreadable, it takes
  back the resolution it may have made, and says when that fails too, in the words the
  ungated prompt keeps that reply for. `tests/test-pr-steward.sh`: a lost resolution found
  and answered, one taken back after three failed reads, one that cannot be taken back, and
  the prompt's reworded check; 248 checks pass. The previous helper fails the five new
  checks of the helper (mutation).
- 2026-12-10: Codex review, pass 3 of the review loop. `fidfab-pr-reply` resolved a thread
  that its read found resolved already: with a token that may reply but not resolve, that
  refused mutation stopped it before the reply. It now resolves only a thread that is open,
  and says "it was resolved before, and is left so" for every failed reply to a resolved
  thread, also one that did not ask to be resolved. The ungated prompt kept a reply for
  another try only where the helper said its resolution could not be taken back; a retry
  that finds the thread resolved says "resolved before", which took the deferral meant for
  threads a later round lists again. The prompt now keeps the reply for that message too.
  252 checks pass. The previous helper fails four of the new checks, and the previous prompt
  fails two (mutations).
- 2026-12-10: Claude review, pass 3 of the review loop. No check ran a resolution whose
  answer was lost into a reply that then fails, where the helper must take back the
  resolution it found by reading, not one from before the run: a mutant that took the fresh
  read for the state before (`seen="$again"`) passed all 252 checks. The new check fails
  that mutant twice; 254 checks pass. The paragraphs added in the later passes to
  `AGENTS.md`, `docs/limitations.md` and `docs/workflows.md` are rewrapped, their words
  unchanged.
- 2026-12-10: CodeRabbit review, pass 3 of the review loop. Both steward prompts set
  `"resolve": true` "only for threads you actually addressed", which the rehearsals read as
  "changed the code": a thread answered with evidence was left open, ended with our reply, and
  kept the pull request from done. The ungated prompt and the gated partial now count a point
  shown not to hold as addressed, and leave to its reviewer only a thread they could not
  settle or a change left to a person. Two new checks, which the previous wording fails.
- 2026-12-10: Codex review, pass 4 of the review loop. `fidfab-pr-reply` looked for its own
  reply in a thread's last comment only: a reply GitHub took without answering gh, followed by
  a reviewer's comment before the thread was read again, went unseen, and the retry posted it a
  second time and resolved the thread over that comment. `fidfab-pr-status` now records in
  `pr-threads.json` when each thread's last listed comment was made (`last`), and the helper
  looks for its reply among the comments after it, the latest 100. Found as the last comment,
  the reply is not posted again; found with newer comments after it on a retry, it is not
  posted again and the thread is not resolved, so the next round lists those comments. The
  same text of ours from before the listing does not count. The ungated prompt, after taking a
  workflow change out of the unpushed commits, now has the steward make its replies name the
  new hashes and check that every fix it resolves a thread for is still there; the gated
  reviser names the new hashes too. The `gh` stub keeps each thread's comments and answers
  `comments(last:N)` with the latest N. 267 checks pass. The previous helpers fail seven of the
  new or changed checks, and the previous prompts fail two (mutations).
- 2026-12-10: Claude review, pass 4 of the review loop. `fidfab-pr-reply` read every path from
  the current directory, which was the checkout's top level only while the `preview` and
  `publish` script nodes ran it. The ungated steward runs it from its own shell, which keeps
  the directory of its last `cd`: from a subdirectory it pushed, found no replies, said "No
  replies to post." and exited 0, and in a run's sandbox restored `.fidfab/` into that
  subdirectory. It now changes to `git rev-parse --show-toplevel` first. Three new checks run
  the preview and the helper from a subdirectory; the previous helper fails two of them.
  `AGENTS.md` names the two other prompts the test reads (`pr-steward-revise.md`,
  `partials/steward-replies.md`). 270 checks pass.
- 2026-12-10: CodeRabbit review, pass 4 of the review loop. The reviser's prompt said that
  dropping a commit gives it a new hash for its replies to name, but a dropped commit has none,
  and dropping the only unpushed one leaves `git log @{u}..HEAD` empty. Both prompts now say
  no reply may name a commit the steward dropped; the reviser says what became of its fix
  instead. Two new checks; the previous prompts fail both (mutation). 272 checks pass.
- 2026-12-10: Codex review, pass 5 of the review loop. `fidfab-pr-reply` looked only for its
  own reply among the comments made since the listing, so a reviewer's follow-up there, with no
  reply of ours, read as `none`: the helper resolved the thread and posted the drafted reply,
  and the next listing, of unresolved threads only, left the follow-up unread (CodeRabbit had
  raised it in pass 4, deferred). `look` now reports `newer` for a thread with a comment since
  the listing that is not ours with the marker, and the helper holds that reply back: neither
  resolved nor posted, taken out of the file and named in the steward log; the next round lists
  the thread with the comment, for a new reply and, gated, a new approval. A `pr-threads.json`
  without `last` (from an older `fidfab-pr-status`, which a fork may restore) made every comment
  count as made since; the helper holds those replies back too, without reading the thread. The
  ungated prompt tells the steward not to put a held-back reply back. Six new checks; two that
  expected someone else's comment of the reply's text, or ours without the marker, to be posted
  over now expect the hold-back; the check of a new reply to a thread ending with ours now has a
  thread that does. The previous helper fails five of them, the previous prompt one. 278 checks
  pass.
- 2026-12-10: Claude review, pass 5 of the review loop. "Since the listing" went by `createdAt`,
  but a comment of a pending review keeps the time it was drafted as its `createdAt`, and
  nobody else sees it before the review is submitted (GitHub, read on 2026-12-10: of 39 review
  comments of recent cli/cli pull requests, `createdAt` equalled `draftedAt` for all, and 13
  were published later, by up to 36 minutes). A comment drafted before the thread's last listed
  one and submitted after the listing read as old: the helper resolved and answered the thread
  over it. Both helpers now go by `publishedAt`: `fidfab-pr-status` orders each thread's
  comments by it (which also decides "(last reply is ours)", where a reviewer's comment drafted
  before our reply and published after it had left the thread unread) and records the last as
  `last`; `look` compares and orders by it. The test's fixture comments have distinct times, the
  stub's read of a thread includes the listed comments, in the order they were drafted, with
  only the fields the query asks for, and the listing's stub leaves `publishedAt` out where the
  query does not ask for it. Eight new checks, one changed; the previous helpers fail six, and
  the review's two mutants (`>=` in `look`, the first comment's time for `last`) now fail 17
  and 18. 286 checks pass.
- 2026-12-10: CodeRabbit review, pass 5 of the review loop. A resolution whose answer was lost,
  read again with a reviewer's comment made since the listing, was kept, and the stale reply
  posted over the comment: the thread then dropped out of the listing with it unread. The helper
  now takes that resolution back and holds the reply back, as when its first read finds such a
  comment, and says so when taking it back fails. The gated reviser now leaves unresolved a
  thread whose fix it dropped, unless the reply shows its point does not hold, as the ungated
  steward already checks. Not changed: posting the replies before the rebase of a conflict (the
  decision recorded in `task_plan.md`). Six new checks; the previous helper and prompt fail five.
  292 checks pass.
