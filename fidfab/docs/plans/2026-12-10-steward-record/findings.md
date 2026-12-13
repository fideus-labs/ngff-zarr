# Findings

- The steward runs after every review of a run (`tests/test-pipeline-order.sh`: coverage,
  ponytail review, review loop, security review, personal-data audit, commit and PR, steward).
  The response records it comes after are `ponytail-review-response.md`,
  `codex-review-response.md`, `claude-review-response.md`, `coderabbit-response.md`,
  `security-review-response.md` and `security-audit-response.md` in `.fidfab/reviews/`, and in
  `large`, which runs none of those reviews, `roadmap-critique-response.md`. All match
  `.fidfab/reviews/*-response.md`, the pattern `pull-request.md` already posts them by.
- Two records of a decision do not match it (neither is in `large`):
  `personal-data-decision.md`, Codex's answer to whether the diff touches personal data, and
  `coverage.md`, the coverage check's table, whose status can be "intentionally uncovered
  with reason". When the personal-data answer is no, no audit runs and that file is the run's
  only record on the question, which a thread can repeat ("this logs e-mail addresses"); the
  pull request's description reports it. "Add a test for X" is as common a thread, and the
  reason a behaviour was left untested is only in `coverage.md` (the first pass of the review
  loop counted it a status; the Claude review of the second showed it is not). Every other
  file in `.fidfab/reviews/` is a review's findings, a status or the steward's own.
- The three reviews of the loop leave the records of their earlier passes in
  `.fidfab/reviews-<n>/` (`fidfab-review-loop`), which `partials/earlier-passes.md` names.
- Which prompts show the steward a thread: `pr-steward-draft.md` and `pr-steward-revise.md`
  (gated, both include `partials/steward-replies.md`) and the branch of `pr-steward.md` under
  `steward_gate == "false"`. In a gated run `pr-steward.md` tells the agent not to read
  threads at all, so the sentence does not belong in its other branch.
- Nothing but a review stage writes a `*-response.md`. What the steward itself writes in
  `.fidfab/reviews/` (`steward-replies.json`, `steward-log.md`) and what holds comment text
  (`pr-status.md`, `steward-feedback.md`) does not match the pattern, so naming the pattern
  gives the gated steward no comment text a person has not screened.
  `tests/test-pipeline-order.sh` holds that direction too: the steward's prompts and the
  partials they include, followed through every include (`partials/workspace.md` reaches the
  steward with them), outside the paragraph that names the records, `pr-steward.fabro`, the
  `fidfab-pr-*` helpers and their jq name none of the records it reads, each name read
  whole: `pr-coverage.md` and `reviews-cache.json` are not records, `coverage.md` and
  `reviews-9` are.
- `.git/info/exclude` keeps the run's `.fidfab/` out of git, but not a file the branch already
  tracks there (one committed where bootstrap ran with `--credentials-only`, as in the dev
  container, which writes no exclusion). The steward would read such a file as one of the
  run's records, so `fidfab-bootstrap` fails a run whose branch tracks one. A fork's restored
  `.fidfab/` is untracked and stays. The check is made when the run starts. If the base branch
  gains such a file during the run, the steward's rebase (step 2 of `pr-steward.md`) checks
  it out and silently overwrites an ignored record of the same name. This was seen in a
  scratch repository, where the rebase replaced `security-review-response.md`. A check in
  `fidfab-pr-status` would come after the rebase, so it could only warn or fail the steward
  loop. The steward's merge-conflict step checks the fetched base instead
  (`git ls-tree -r --name-only origin/$FIDFAB_BASE_BRANCH -- .fidfab`), does not rebase when
  that lists a file and leaves the conflict to a person, and otherwise rebases onto the
  commit it checked, without fetching again. In the same scratch repository the command
  listed the record before the rebase and nothing on the old base. The status check answers
  `work` for every `CONFLICTING` round, so a steward that leaves the conflict is sent back
  after each wait, and its log is not where a person looks: the step also says so once in a
  comment on the pull request (`gh pr comment`, its log recording that it did). A merge of
  the base for a CI fix would overwrite the record as a rebase does, so the CI step brings
  the base in only as the merge-conflict step does. A label of `fidfab-pr-status` leading to
  a human gate would not rely on the agent, but changes the steward's graph and both of its
  routing nodes for a case that needs a `.fidfab/` file merged into the base during the run.
  A rebase also replays the branch's own commits. A branch that once tracked `.fidfab/` and
  took it off (`git rm -r --cached .fidfab`, the recovery `fidfab-bootstrap` asks for) has a
  commit that writes a record and a later one that deletes it, and neither tree shows them:
  in a scratch repository the replay deleted the run's ignored record while the base check
  listed nothing. The step therefore also checks
  `git log --full-history -m --format= --name-only --ignore-submodules=none origin/$FIDFAB_BASE_BRANCH..HEAD -- .fidfab`
  (`--ignore-submodules=none`: with `diff.ignoreSubmodules=all` in a git config the log lists
  no gitlink at `.fidfab/`, while `ls-tree` still does; scratch repository, git 2.53.0). The history
  rewrite's rebase onto the merge base replays the same commits; it runs after the steward
  has read the records, and is left as it is (deferred: only a record of the same name as a
  file the branch once tracked is at risk there).
- The steward's prompts are the ones `pr-steward.fabro` names (`prompt="@prompts/…"`), and
  `tests/test-pipeline-order.sh` reads them from the graph, not by file name: a node whose
  prompt took another name would otherwise drop out of the check unseen. Each of them reads
  the thread listing, so each includes `partials/steward-replies.md`. Only `pr-steward.md`
  carries the paragraph itself, in its branch without the gate, which the test holds to the
  partial's words. A prompt that kept only the paragraph's first words would lose the rest.
- `fidfab-state` saves `.fidfab/` whole (`tar czf - .fidfab`), so a fork has the records of
  the loop's earlier passes too.
- A partial can include another (`partials/independent-review.md` includes
  `review-priorities.md`, by a path relative to itself).
- `address-security.md` and `address-audit.md` name no earlier record, though AGENTS.md states
  the rule for every prompt that addresses a review; `tests/test-pipeline-order.sh` holds it
  for the ponytail review and the three reviews of the loop. Not changed here.
- In Python's Jinja2 a boolean `False` renders as `False`, so `steward_gate|string == "false"`
  is not true there for a boolean; Fabro's engine is the one AGENTS.md describes (`-I
  key=false` arrives as a boolean and the comparison holds). The local render is a stand-in
  for the string case only.
- `grep -o` of a record's name must not take the full stop that ends a sentence: the check
  (`off_pattern`) reads a name whole, dots inside it included, so that `….md.bak` is not
  read as `….md`, and strips the full stops it ends with.
