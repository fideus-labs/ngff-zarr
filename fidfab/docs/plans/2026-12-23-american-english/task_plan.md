# Task plan: American English throughout

## Goal

The project's own text (code, comments, output, prompts, documentation, plan records) is in
American English, and AGENTS.md asks for it from now on.

## Current Phase

All phases complete.

## Next Step

None: the review stages follow.

## Phases

### Phase 1: Study
**Status:** complete

List every word of the tracked files by the families in which the two spellings differ
(-our, -ise, -yse, -lled, -tre, -ogue, -ence, ae/oe, -wards, gray), with vocabulary and dates.

### Phase 2: Implement
**Status:** complete

Replace them in `components/` and the rest, run `scripts/sync-components.sh`, add the rule to
AGENTS.md.

### Phase 3: Verify
**Status:** complete

Run every test AGENTS.md names for the files changed, and search again.

## Acceptance criteria

- [x] No British spelling is left in a tracked file but the names others gave (`findings.md`).
- [x] The diff changes spelling and wording alone: no behavior, no name anything outside reads.
- [x] AGENTS.md states the rule and its exceptions, and follows it.
- [x] The component copies are in sync, and the repository's checks pass.

## Decisions

| Decision | Reason |
|---|---|
| The records in `docs/plans/` are changed too | The task says throughout, and they are the project's own prose; none of the lines is a quotation |
| No test for the spelling | The task asks for the rule in AGENTS.md; a word list would need exceptions for every quotation |
