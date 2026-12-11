# Task plan: a diff check that keeps the four workflow.toml files from drifting

## Goal

A check that CI already runs fails when the `workflow.toml` of `small`, `medium`, `large` and
`verify` differ in anything but what is each workflow's own, so that a change made to one file
(the permissions table, a hook, an input) and not to the others is caught.

## Current Phase

All phases complete

## Next Step

Nothing is open.

## Phases

### Phase 1: Survey
**Status:** complete

What the four files differ in today, what already checks them, and how the repository's
offline tests are built and reach CI.

### Phase 2: The check
**Status:** complete

`tests/test-workflow-toml.sh`: the comparison, a self-test on fixtures, then the four files.
Called from `tests/validate-workflows.sh`.

### Phase 3: Document
**Status:** complete

README, `docs/testing.md`, AGENTS.md, `CONTRIBUTING.md`.

### Phase 4: Verify
**Status:** complete

Deliberate drift in the real files on a scratch copy; mutations of the check; the repository
checks in AGENTS.md.

## Acceptance criteria

- [x] The check fails, naming the file and showing the diff, when a `workflow.toml` differs from the others in anything but the workflow's name in the header, the description on the header's second line and the default of `plans_dir` (`docs/roadmap` for `large`, `docs/plans` for the others): `tests/test-workflow-toml.sh`.
- [x] It passes on the four files as they are; no `workflow.toml` changed.
- [x] CI runs it with no change under `.github/workflows/`, and it needs no Fabro: `tests/validate-workflows.sh` calls it ahead of its `command -v fabro`. Shown by running that script here, not by an Actions run.
- [x] Its self-test shows, on fixtures, that each allowed difference passes and that a changed setting, a changed comment, a dropped line, a header that names another workflow (the title, either example, a whole copied file), a missing description and a `plans_dir` that is not the workflow's fail.
- [x] Drift put into each of the real files on a scratch copy fails it: nineteen kinds, listed in `progress.md`, and `tests/validate-workflows.sh` as a whole fails on one of them before it comes to `fabro validate`.
- [x] `tests/validate-workflows.sh` (with the pinned Fabro 0.423.0-nightly.0), `scripts/sync-components.sh --check` and `shellcheck -S warning` pass, and so do the other host tests CI runs.
- [x] The documentation says the files are held to one text, and where a deliberate difference goes: `docs/testing.md`, AGENTS.md, `CONTRIBUTING.md`, the README's command table.

## Decisions Made

| Decision | Rationale |
|----------|-----------|
| A test of its own, `tests/test-workflow-toml.sh`, called from `tests/validate-workflows.sh` | A run cannot push a change under `.github/workflows/`, and CI already calls that script. It runs ahead of `command -v fabro`, like the other offline tests, so it reports where Fabro is not installed. |
| The text is compared, not the parsed TOML | The comments say why each setting is what it is and drift like the settings do (the last run changed the `issues` comment in all four). A text diff is also what shows a contributor the line to carry over. |
| What may differ is replaced only where it is what the workflow should have: its own name (the directory's), a description that is there, its own `plans_dir` | A check that let the title, the examples or `plans_dir` be anything would pass a file copied from another workflow with its header, and `small` and `medium` drifting apart in `plans_dir`, the one setting that differs. |
| `large`'s `docs/roadmap` is written into the test's `common` | It is the one setting that differs today, and `docs/workflows.md` documents it. A setting that is to differ later goes there too: a deliberate difference then has a place, and an accidental one fails. |
| The name is replaced in the title and at the start of a `fabro run` example only | `medium` is also the reasoning effort in every file. |
| Each file is compared with the first, not with the text most files have | One `diff` per file. Drift in the first file shows as the same diff for each of the others, which a reader can tell; a vote would need a tie rule for two against two. |
| The placeholders say what belongs there (`<the name of the workflow>`, `<docs/roadmap in large, docs/plans in the others>`) | The diff of a wrong header or `plans_dir` then reads by itself. |
| The files are not generated from a template, as the components are | The task asks for a check. A generator would make `workflow.toml` a file one does not edit, where `docs/workflows.md` tells users to change defaults in their copy. |
| No `workflow.toml` gets a "keep in step" comment | The files are vendored into other repositories, where there is nothing to keep in step with. The failing check says it here. |

## Errors Encountered

| Error | Attempt | Resolution |
|-------|---------|------------|
| A fixture case (`place`, the name after a longer command) could not pass whatever the check did: the edited line differed from the other file's either way | 1 | Removed. That the name is replaced at its places only is shown by `ok`, where `medium` keeps `reasoning_effort = "medium"`. |
| One fixture case stood for both `fabro run` examples: a check that took any name in the first example would have passed the self-test | 1 | Two cases, `example` and `remote`. A mutation of the check for each fails only its own case. |
| Placeholders with an apostrophe needed `'"'"'` inside the awk program | 1 | Reworded without one. |
| The name had to be followed by a space to be replaced; a mutation without the space passed the self-test | 1 | First taken for no gap, since the rest of the line is kept and a longer name in one file still differs (`smaller` tried on a scratch copy), and the condition was dropped. CodeRabbit's second review pass found the gap: each workflow's own name with the same suffix in every file (`small-old` in `small`) passed. The condition is back (a space, a tab or the end of the line after the name), and fixture cases test it: `renamed` the suffix, `whole` the tab and the end of the line. |

## Notes on what was verified, and what was not

- No Actions run. `tests/validate-workflows.sh`, the step CI runs, passed here with the Fabro
  release `.github/fabro-version` names, installed by `scripts/fabro-version.sh install`.
- GNU tools on Linux only. `diff --label` and `sed` with an empty script were not tried on
  macOS.
- No image build: the sandbox has the `docker` client and no daemon to reach, and nothing
  under `docker/` or among the tests the image runs changed.
