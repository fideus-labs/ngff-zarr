# Progress

- 2026-12-30: Read the issue, the prompt, its tests and the status helper. Plan written.
- 2026-12-30: Tests for the three gaps in `tests/test-pr-steward.sh`. The reworded copy and the new
  last command fail on the prompt as it was. Each commit of that section has a second of its own now.
- 2026-12-30: Prompt: key without the subject, `takeoff-tip`, one command that pushes under a lease
  and then moves replies and branch. `fidfab-pr-status` settles the replies of a stage cut short.
- 2026-12-30: Two faults of the first version, each found by a test: `mv` refuses two links to one
  file, and the rewrite's hash does not tell whether the branch moved where HEAD had it before.
- 2026-12-30: Documentation, AGENTS.md, graph comment; components synced.
- 2026-12-30: `tests/test-pr-steward.sh` (860 checks), `tests/validate-workflows.sh` with the pinned
  Fabro 0.457.0-nightly.0, the effort level, fork state, build, bootstrap, setup, review wrapper and
  Codex model tests, `shellcheck` and `node --check` pass. `docker/build.sh` and
  `tests/test-image.sh` did not run: the sandbox has no Docker daemon.
- 2026-12-30: From the ponytail review: chosen again after a cut, the stage leaves out the commit
  GitHub has by then, and the prompt did not say what a reply that names it should name. It does now.
- 2026-12-30: From the check of the independent review, which had no findings: after a cut between
  the push and the branch's move, the stage chosen again brought back a fix a person had reverted on
  GitHub since, and, where the rewrite had not kept the author's date, one they had taken off. The
  prompt now has the rewrite keep it, and leaves out what an earlier round pushed, reverted or not.
- 2026-12-30: From the Claude review: a commit reworded in the sandbox and reverted on GitHub still
  came back, since the prompt told the copy by its subject as well. The subject also hid the reverse:
  a copy that an amend here had added to, under the same subject, was to be left out with what it
  added. The lookup is in step 1 now, goes by date and author, and compares the two changes.
- 2026-12-30: The second pass of the reviews, the security review and the personal-data audit had no
  findings. Final run before the pull request: `tests/test-pr-steward.sh` (887 checks) and the other
  checks listed above pass; the image was still not built.
