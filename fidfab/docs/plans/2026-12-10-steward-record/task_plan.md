# Task plan: the steward's prompts name the run's earlier review records

## Goal

Address issue #53: the prompts with which the PR steward answers review threads name the
response records of the reviews the run made before the pull request was opened, so that a
thread which repeats a finding one of them decided is recognised, answered with that review
and its decision, and decided again on the code as it is now.

## Current Phase

All phases complete

## Next Step

None; hand over to verification. What this sandbox could not show: a steward stage of a
live run acting on the new sentence.

## Phases

### Phase 1: Survey
**Status:** complete

The steward's three prompts and their partial, the address prompts of the review loop and
`partials/earlier-passes.md`, which records exist and where, `tests/test-pipeline-order.sh`,
and what the documentation says the steward reads.

### Phase 2: Prompts
**Status:** complete

`partials/steward-replies.md` (the gated steward's draft and revise prompts include it) and
the ungated branch of `pr-steward.md`; the vendored copies with `scripts/sync-components.sh`.

### Phase 3: Test
**Status:** complete

`tests/test-pipeline-order.sh` holds both texts to naming the records, and is shown to fail
without them.

### Phase 4: Document
**Status:** complete

`docs/workflows.md`, `docs/testing.md`, AGENTS.md.

### Phase 5: Verify
**Status:** complete

The repository checks in AGENTS.md.

## Acceptance criteria

- [x] The gated steward's prompts (`pr-steward-draft.md` and `pr-steward-revise.md`, through `partials/steward-replies.md`) tell the agent to read the response record of an earlier review of the run for a thread that repeats its finding, to name the review and its decision in the reply, and to decide again on the code as it is now.
- [x] The ungated branch of `pr-steward.md` says the same, and its gated branch, which is shown no thread, does not.
- [x] The records are named so that every review before the steward is covered, in every workflow, with the folders of the review loop's earlier passes (`.fidfab/reviews-<n>/`).
- [x] `steward-replies.md` says that the records are the run's own, not text from the pull request, and calls the thread listing the only source of the pull request's comments, reviews and threads (it said "the only review input"), so that the two do not contradict each other; the rule on comment text is as strict as before, and what a record quotes of the diff or of a review is held to it too.
- [x] `tests/test-pipeline-order.sh` fails when either text loses the records, and passes as the prompts are.
- [x] The vendored copies are in step (`scripts/sync-components.sh --check`).
- [x] The documentation says what the steward reads beside the thread listing, and AGENTS.md and `docs/testing.md` say what the test now holds.
- [x] `tests/validate-workflows.sh`, `shellcheck -S warning` and the other host tests CI runs pass.

## Decisions Made

| Decision | Rationale |
|----------|-----------|
| The sentence stands in two places, `partials/steward-replies.md` and the ungated branch of `pr-steward.md`, not in a partial both include | What the issue proposes, and the smaller change. The ungated text is the body of a numbered list item, where an included partial would stand unindented, and the gated one is itself a partial. `tests/test-pipeline-order.sh` holds both to naming the records and to the same words for the paragraph, so the two cannot drift. |
| The records are named by the pattern of their names, `.fidfab/reviews/*-response.md`, not one by one | The steward comes after six reviews in `small`, `medium` and `verify` and after another one in `large` (the roadmap critique); the pattern covers each workflow without "in a workflow that runs them", and a review added later. The issue names the records so, and `pull-request.md` posts them by the same pattern. |
| In `steward-replies.md` it is a bullet under "Replies", after the one that says what a reply's body holds | It says what goes into a reply. The new bullet says the records are the run's own, not text from the pull request, as the issue asks. |
| The gate's sentence calls the listing "the only source of the pull request's comments, reviews and threads you may use", not "the only review input you may use" | Read literally, the old words still forbade the records the bullet says to read (Codex review, third pass of the loop). Said of the pull request's text, the rule on comment text is as strict as before, and the test holds the partial to it. |
| "Decide again on the code as it is now", as `partials/earlier-passes.md` has it | The earlier decision is cited, not binding: the security review and the steward's own fixes may have changed the code since, and a reviewer may be right where the review stage was not. |
| The check goes into `tests/test-pipeline-order.sh` | It already holds the rule the issue cites (a prompt that addresses a review names the record of every review before it), and CI runs it from `tests/validate-workflows.sh`, so nothing under `.github/workflows/` changes. |
| The check reads the ungated branch of `pr-steward.md` alone (from the `{% if %}` line to `{% else %}`) | The gated branch tells the agent not to read threads; a sentence moved there would pass a search of the whole file and reach no steward that answers a thread. |
| A second check: every response record a prompt or a component names ends in `-response.md` | A pattern names a record only if the record's name fits it. Renamed, a record would drop out of what the steward reads without any prompt changing. |
| The personal-data decision is named beside the pattern (`.fidfab/reviews/personal-data-decision.md`), and the test holds its prompt to that name | It is a decision of the run that a thread can repeat, and when no audit ran the only record of it; its name does not fit the pattern (Claude review). |
| The coverage check's record is named beside it (`.fidfab/reviews/coverage.md`), and the test holds its prompt to that name | It records behaviour left untested on purpose, with the reason, which an "add a test for X" thread repeats; its name does not fit the pattern (Claude review, second pass of the loop). |
| The test also holds the other direction: nothing on the steward's side names a record the steward reads, outside the paragraph that names them | The gated steward reads the records without a person screening them; a file written from the pull request under such a name would reach it unscreened (Claude review, second pass of the loop). |
| `address-security.md` and `address-audit.md` are left as they are | They name no earlier record either (see `findings.md`), but the issue is about the steward; that is a change of its own. |
| Fabro installed into `~/.fabro` of the sandbox with `scripts/fabro-version.sh install` | `tests/validate-workflows.sh`, which CI runs, cannot finish without it. The pinned release, by its checksum, as CI installs it. |

## Errors Encountered

| Error | Attempt | Resolution |
|-------|---------|------------|
| `gh issue view 53 --comments` printed nothing and exited 0 | 1 | `gh issue view 53 --json title,body,comments` returned the issue. |
| `tests/validate-workflows.sh` needs `fabro`, which the sandbox does not have | 1 | `scripts/fabro-version.sh install` (Fabro 0.423.0-nightly.0, the pin); the script then passes. |
| `python3 -c 'import jinja2'` fails: no Jinja to render the prompts with | 1 | `uv run --offline --no-project --with jinja2` took it from uv's cache, without the network. |

## Notes on the acceptance criteria

All met, with these limits on what was verified here:

- No steward stage ran with the new prompts. That an agent reads the records and cites the
  earlier decision is what the sentence asks for, not something seen.
- The prompts were rendered with Python's Jinja2, not by Fabro: the sentence is in the
  rendered `pr-steward.md` only with `steward_gate` as the string `false`, and in the
  rendered draft and revise prompts. `fabro validate` passes on the four workflows.
- No image was built (the sandbox has no Docker daemon). The change touches nothing under
  `docker/` and no test that runs in the image.
