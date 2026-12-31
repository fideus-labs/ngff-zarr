# Stop the steward's takeoff for an amended copy of a workflow-only commit

## Goal

Close issue #76 in the stage behind `[T]` at the workflow file gate
(`components/prompts/pr-steward-takeoff.md`): where GitHub has a commit that changes workflow files
alone, and an amend in the sandbox added another change to it, step 1 pairs the two, so the stage
stops for a person as `docs/workflows.md` says.

## Next Step

None: all phases are complete.

## Phases

### Phase 1: A test that shows the gap
- [x] The issue's case beside the tests for reworded and amended copies, failing on the prompt as it is
**Status:** complete

### Phase 2: Close it
- [x] Step 1 lists GitHub's side without the path, the sandbox's with it
**Status:** complete

### Phase 3: Documentation and verification
- [x] `docs/workflows.md` (with the reverse case as a limit), `docs/testing.md`, AGENTS.md; components synced
- [x] Repository checks pass
**Status:** complete

## Acceptance criteria

- [x] The sandbox's copy is paired with GitHub's commit that changes workflow files alone, and the
      comparison shows what the amend added, so the stage stops before it posts a patch.
- [x] A commit here that changes workflow files alone is still not compared with one of its second.
- [x] The reverse case (an amend here dropped all but the workflow files) is among the documented limits.
- [x] Tests cover each of these.

## Decisions

| Decision | Reason |
| --- | --- |
| Two `git log` commands in place of one with `--left-right` | A path applies to both sides of `...`. |
| The reverse case is documented, not covered | Listed without the path, a commit here that changes workflow files alone would be compared with any other of its second, and stop the stage for nothing. Nothing GitHub has is lost: what the amend took out stays there. |

## Not covered

- No agent has followed the changed prompt: the tests run its commands against a local repository
  that stands in for GitHub.
