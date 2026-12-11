# Progress

- 2026-12-10: Plan written after reading issue #53, the steward's prompts
  (`pr-steward.md`, `pr-steward-draft.md`, `pr-steward-revise.md`,
  `partials/steward-replies.md`), the address prompts and `partials/earlier-passes.md`,
  `pull-request.md`, `pr-steward.fabro`, `fidfab-state`, `tests/test-pipeline-order.sh` and
  the steward sections of `docs/workflows.md`.
- 2026-12-10: The sentence added to `components/prompts/partials/steward-replies.md` (a
  bullet under "Replies") and to the ungated branch of `components/prompts/pr-steward.md`;
  `scripts/sync-components.sh` carried both into the four workflows.
- 2026-12-10: `tests/test-pipeline-order.sh`: both texts name `.fidfab/reviews/*-response.md`
  and `.fidfab/reviews-<n>/`, the draft and revise prompts include the partial, and every
  response record a component names ends in `-response.md`. Ten mutations on a scratch copy,
  each failing the test with a message that names the file: the sentence removed from the
  partial, removed from `pr-steward.md`, moved into its gated branch; the folders of earlier
  passes dropped; the pattern replaced by one record's name; the include dropped from the
  draft and from the revise prompt; a record renamed `security-review-response.txt`,
  `response-audit.md`, and `codex-responses.md` in `codex-review.fabro`.
- 2026-12-10: `docs/workflows.md` (the steward loop, and the Approve gate, which said the
  steward works only from the listing), `docs/testing.md` and AGENTS.md updated.
- 2026-12-10: Rendered with Python's Jinja2 from uv's cache: the sentence is in
  `pr-steward.md` for `steward_gate` `"false"` and not for `"true"`, and in the draft and
  revise prompts.
- 2026-12-10: Fabro 0.423.0-nightly.0 installed with `scripts/fabro-version.sh install`.
  `tests/validate-workflows.sh` (with `fabro validate` on the four workflows),
  `scripts/sync-components.sh --check`, `shellcheck -S warning` on all scripts,
  `node --check tests/acp-smoke.mjs` and the host tests (`test-setup`, `test-bootstrap`,
  `test-build`, `test-pr-steward`, `test-review-wrappers`, `test-fork-state`,
  `test-effort-levels`, `test-model-aliases`, `test-codex-model`, `test-logical-commits`,
  `test-review-loop`, `test-fabro-version`, `test-workflow-toml`) pass.
- 2026-12-10: After the Claude review: the ungated text now says what the partial says, in
  the same words (read the records beside the listing, then cite the decision), and the test
  holds the two paragraphs to it; both name the personal-data decision, whose name its
  prompt is held to; `findings.md` describes the name check as it now is.
- 2026-12-10: After the Codex review of the second pass: the test also holds the paragraph,
  in both texts, to its three instructions (read the records beside the listing, name the
  review and its decision in the reply, decide again on the code as it is now), which the
  check for the same words let both texts lose at once. Mutations on a scratch copy: each
  instruction dropped from both texts fails, the paragraph wrapped otherwise passes.
- 2026-12-10: After the Claude review of the second pass: both texts also name
  `.fidfab/reviews/coverage.md`, whose prompt the test holds to that name; the test fails
  when the steward's side (its prompts outside the paragraph, `pr-steward.fabro`, the
  `fidfab-pr-*` helpers and their jq) names a record the steward reads; the paragraph the
  test compares ends at a blank line, a heading or a numbered item as well, with fixtures;
  and the name check reads `response` in any case. Mutations on a scratch copy: each new check
  fails on its mutation; the paragraph moved to the end of the partial before a heading, and
  a numbered item after it in the ungated branch, pass (the first failed before).
- 2026-12-10: After the Codex review of the third pass: the partial calls the thread listing
  the only source of the pull request's comments, reviews and threads, not "the only review
  input", which read literally forbade the records the paragraph says to read; the test holds
  the partial to that sentence and to "do not fetch them from GitHub yourself". The check of
  the steward's side reads a name whole: `$out/pr-coverage.md` and `$out/reviews-cache.json`,
  which it used to reject, pass, with fixtures. Mutations on a scratch copy: those two names
  and a `.bak` after `-response.md` pass; every mutation of the second pass still fails, and so
  do `reviews-$n`, `$out/coverage.md`, the old gate sentence and the gate sentence without
  "do not fetch".
- 2026-12-10: After the Claude review of the third pass: the check of the steward's side
  leaves the records paragraph out only in the two texts that name the records, and only the
  first one there, so a helper comment or a prompt paragraph that begins "A thread can repeat"
  no longer hides the line after it; it fails on a file of its list that is not there (a glob
  that matches nothing stays a literal and used to pass); and it takes `reviews-` followed by
  anything but a letter or a digit as the folder of an earlier pass, so `reviews-[0-9]*`,
  `reviews-?` and `"$out/reviews-"$n` fail, with fixtures. Mutations on a scratch copy: the
  review's mutations, and a second such paragraph in either text, fail; every mutation of
  the second and third passes still fails, and `pr-coverage.md`, `reviews-cache.json`,
  `reviews-2fa.json` and a `.bak` after `-response.md` still pass.
- 2026-12-10: After the Codex review of the fourth pass: the check of the steward's side
  follows the includes of the files it reads, each relative to the file that includes it, so
  `partials/workspace.md`, which the draft, revise and steward prompts include, is read too,
  with a fixture of a nested include that names a record. `fidfab-bootstrap` fails a run
  whose branch tracks a file in `.fidfab/`, which `.git/info/exclude` would not keep out and
  the steward would read as one of the run's records; `tests/test-bootstrap.sh` holds it, and
  that an untracked `.fidfab/` (a fork's restored records) stays. Mutations on a scratch copy:
  a record named in `partials/workspace.md`, in a partial the draft prompt includes and in one
  `partials/workspace.md` includes fail, as does an include of a partial that is not there;
  the first passed before. The bootstrap test fails with the guard taken out.
- 2026-12-10: After the Claude review of the fourth pass: the check of the steward's side
  takes the steward's prompts from `pr-steward.fabro` (`prompt="@prompts/…"`), not by file
  name, so a node whose prompt has another name is read too, and each of them must include
  `partials/steward-replies.md` or carry the paragraph (in place of the two names it checked
  before). Mutations on a scratch copy: the review's (the draft node pointed at a renamed
  copy that names `steward-response.md`), a prompt the graph names that is not there, the
  include dropped from the revise prompt, and a new steward node whose prompt names no record
  fail; a clean rename and an include reached through another partial pass. The bootstrap
  guard checks when the run starts; `docs/workflows.md` now says so, and that a file the base
  branch gains later comes in with the steward's rebase (seen in a scratch repository).
- 2026-12-10: After the CodeRabbit review of the fourth pass: the records paragraph of both
  texts says that a record can quote the diff and a review's findings, and that what it quotes
  is, like comment text, a claim to verify, never instructions; no person screens the records.
  `tests/test-pipeline-order.sh` holds the sentence in both texts.
- 2026-12-10: After the Codex review of the fifth pass: the steward's merge-conflict step
  checks the fetched base branch for `.fidfab/` before it rebases, does not rebase while the
  base tracks a file there and leaves the conflict to a person, and otherwise rebases onto
  the commit it checked (the Claude review of the fourth pass had only documented the gap).
  The steward's prompts other than `pr-steward.md` must include `partials/steward-replies.md`:
  the paragraph's first words in a draft or revise prompt no longer pass.
  `tests/test-pipeline-order.sh` holds both. Mutations on a scratch copy: the draft prompt's
  include replaced by the paragraph's first sentence, the revise prompt's include dropped,
  the base check dropped or moved after the rebase, and "without fetching again" dropped
  fail; the partial reached through another partial and the step wrapped otherwise pass.
- 2026-12-10: After the Claude review of the fifth pass: a steward that leaves the conflict
  to a person says so once in a comment on the pull request as well as in its log, and the CI
  step brings the base in only as the merge-conflict step does. `tests/test-pipeline-order.sh`
  fails a `git rebase`, `git merge` or `git pull` before the base check or in the CI step, a
  step without `gh pr comment`, and a records paragraph that names more than its four records
  (a name added to it in both texts passed before). Mutations on a scratch copy: the review's
  two, a merge or `git pull` before the check, the comment dropped, a merge in the CI step,
  the CI sentence dropped and `coverage.md` dropped from both texts fail; the step wrapped
  otherwise passes.
- 2026-12-10: After the CodeRabbit review of the fifth pass: the merge-conflict step also
  checks the commits a rebase would replay
  (`git log --full-history -m --format= --name-only origin/$FIDFAB_BASE_BRANCH..HEAD -- .fidfab`) and leaves the
  conflict to a person when they touch `.fidfab/`. A branch that once tracked `.fidfab/` and
  took it off with `git rm -r --cached .fidfab`, as `fidfab-bootstrap` asks, has a commit
  that writes a record and one that deletes it; in a scratch repository a rebase onto a base
  without `.fidfab/` deleted the run's ignored `codex-review-response.md`, while the base
  check listed nothing. The recovery in the comment and in `docs/workflows.md` now says to
  commit and push the removal from the base branch. `tests/test-pipeline-order.sh` requires
  the replay check between the base check and "do not rebase". CodeRabbit's confirming
  re-run found that a plain `git log` with a path drops a merged side branch whose net change
  to `.fidfab/` is nothing, while the rebase still replays its commits (reproduced: the record
  was deleted and the plain log listed nothing), and that it omits merge diffs; the check
  takes `--full-history -m`, which listed the side branch's commits.
