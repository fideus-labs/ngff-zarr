# Say where the author date changed, and which commits to compare before [T]

## Goal

Close issue #77: the entry of `docs/limitations.md` on the stage that takes a workflow change off
the branch says that the new author date came about in the sandbox, and names the commits to
compare and the choice to compare them before, in the words of `docs/workflows.md`.

## Next Step

None in the sandbox. `fabro validate` is left to CI, which has Fabro.

## Phases

### Phase 1: Reword the entry
- [x] The entry in `docs/limitations.md`
**Status:** complete

### Phase 2: Verification
- [x] The checks that run without Fabro pass: `scripts/sync-components.sh --check`, the offline
      tests and the other checks `progress.md` names
- [ ] `fabro validate`: not run, so `tests/validate-workflows.sh` exits 1 (see "Not covered")
**Status:** complete, but for `fabro validate`

## Acceptance criteria

- [x] The entry says "in the sandbox" of the new author date and of the commit folded into another.
- [x] It names what to compare (`git log origin/<branch>..HEAD` in the sandbox with the forced
      pushes in the pull request's timeline) and when (before [T] is chosen).
- [x] It says nothing `docs/workflows.md` does not, and still links to that section.

## Decisions

| Decision | Reason |
| --- | --- |
| No test | Only documentation changes. No test reads the prose of `docs/limitations.md`, and one that pinned this sentence would check its wording, not a behavior. |
| How to take such a commit off (`git rebase -i`) stays in `docs/workflows.md` alone | The issue asks for the two points, and the entry links to the section that has the rest. |

## Not covered

- `fabro validate` did not run: Fabro is not installed in the sandbox. No `.fabro` or
  `workflow.toml` file changed.
