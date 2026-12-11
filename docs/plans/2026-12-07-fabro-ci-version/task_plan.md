# Task plan: pin CI's Fabro pre-release, and propose the newest weekly

## Goal

CI installs the Fabro pre-release the repository names, not whatever is newest that day, and
a weekly scheduled job validates the workflows with the newest pre-release and proposes it as
the new pin in a pull request.

## Current Phase

All phases complete

## Next Step

A person applies `workflows.patch` (below). Nothing else is open.

## Hand-over: one step needs a person

A run cannot push a change under `.github/workflows/`: its GitHub token has no Workflows
permission, on purpose (`docs/github-token.md`), and GitHub rejects such a push, the
checkpoint's included. So this branch leaves `.github/workflows/` alone and carries the two
workflow changes as `workflows.patch`, beside this file: the install step of `ci.yml`, and the
new `fabro-version.yml`. Until the patch is applied, CI still installs the newest pre-release
and no weekly job exists, though the documentation on this branch describes both as done.

With a credential that has the `workflow` scope (`gh auth refresh -s workflow`), once this
run has ended (a push by someone else stops its history rewrite), on this branch before the
merge or on a branch of `main` after it:

```bash
git apply docs/plans/2026-12-07-fabro-ci-version/workflows.patch
git add .github/workflows
git commit -m "Install the pinned Fabro in CI and propose the newest weekly"
git push
```

The weekly job opens its pull request only where Settings, Actions, General, Workflow
permissions has **Allow GitHub Actions to create and approve pull requests** on. The run's
token cannot read that setting.

## Phases

### Phase 1: Survey
**Status:** complete

How CI installs Fabro today, what Fabro's installer and `fabro upgrade` take, what a release
ships, and what the run's token may push.

### Phase 2: Pin file and script
**Status:** complete

`.github/fabro-version` and `scripts/fabro-version.sh` (`install`, `bump`, `propose`).

### Phase 3: Test
**Status:** complete

`tests/test-fabro-version.sh`, with a stubbed `gh` and a local bare origin, run from
`tests/validate-workflows.sh`.

### Phase 4: Workflows, as a patch
**Status:** complete

The `ci.yml` step and the weekly workflow, written in a scratch clone and kept as
`workflows.patch`.

### Phase 5: Document
**Status:** complete

README, `docs/testing.md`, `docs/setup.md`, `CONTRIBUTING.md`, AGENTS.md.

### Phase 6: Verify
**Status:** complete

The real install of the pinned release and `tests/validate-workflows.sh` with it; the patch on
a scratch copy, its steps run as a runner would; the repository checks in AGENTS.md.

## Acceptance criteria

- [x] The repository names one Fabro release, by tag and by the checksum of the tarball CI runs, in a file a run and the Actions token can both change: `.github/fabro-version`.
- [x] One command installs exactly that release and fails, installing nothing, when the download is not the tarball the pin names: `scripts/fabro-version.sh install`, run against the real release.
- [x] One command moves the pin to the newest release, pre-releases included, and changes nothing when the pin is the newest: `bump`, run against the real releases from an older pin.
- [x] One command proposes a changed pin as a pull request, once per release and branch proposed to, without a force-push: `propose`. Run against a local bare origin and a stubbed `gh` only; it has opened no pull request on GitHub.
- [x] With the patch applied, CI installs the pinned release and no longer the newest. Shown by running the patched job's steps on a scratch copy, not by an Actions run.
- [x] With the patch applied, a weekly job validates the workflows with the newest pre-release and opens the pull request only when they pass; the job that runs the new binary holds no write token. Shown the same way.
- [x] `tests/test-fabro-version.sh` covers the three commands, and the repository checks pass.
- [x] The documentation says what CI is pinned to, how the pin moves and what the person who merges has to do.
- [ ] The patch is applied. Not met, and not within a run's reach: see the hand-over above.

## Decisions Made

| Decision | Rationale |
|----------|-----------|
| The pin is a file of its own, `.github/fabro-version`, not a value in `ci.yml` | Neither the weekly job's `GITHUB_TOKEN` nor a run's token may push a workflow file, so a pin inside one could only be moved by hand. |
| The pin is the release's tag and the SHA-256 of the tarball | A tag can be moved and a release's files replaced, which is why the image's skills and ponytail are pinned to commits. The checksum makes the pin the bytes that were validated. |
| `install` downloads the tag's tarball itself (`gh release download`), not Fabro's installer followed by `fabro upgrade --version` | The installer takes no version: it fetches the latest stable release, which the upgrade then replaces, and it is itself an unpinned script piped into a shell. One download, checked before anything of it runs. |
| Only the x86_64 Linux tarball is pinned, and `install` stops elsewhere | It is the one CI's runners take. A workstation has `fabro upgrade --version`, which the script and the documentation name. A checksum per platform would be five to keep for no reader. |
| `bump` takes the checksum from the `digest` GitHub's API reports for the asset | GitHub computes it from the file it serves. The release's own `.sha256` file is uploaded by whoever uploads the tarball. `install` then checks the download against it, so what the job validated is what the pin names. |
| The newest release is the first of `gh release list --exclude-drafts`, pre-releases included, unless its `X.Y.Z` is lower than the pin's | The nightlies are the channel fidfab follows (`fabro upgrade --prerelease`), and gh lists releases by the date of the tagged commit (a release's `created_at`). A patch on an older line, whose commit is newer than the last nightly's, would come first and be a downgrade: `bump` leaves the pin alone then, without failing, and the next nightly comes first again. Sorting by version would need semver's pre-release order, which `sort -V` does not have; comparing `X.Y.Z` with it does not. |
| The weekly job's test is `tests/validate-workflows.sh` | It is the one step of CI that runs Fabro. What a release changes in a run it cannot show; the pull request says so and links the release notes. |
| Two jobs: `validate` reads, `propose` writes | The job's purpose is to run a binary nobody has read yet. In one job that binary would run beside a token that can push. The second job gets the pin as a string, which the script checks, and runs no Fabro. The pin is the output of the step before the one where the binary first runs, so the binary cannot add a second value to it. |
| A pull request, not a push to `main`, and validation before it | The task is to test and then bump. A release that fails leaves a failed run, not a pull request nobody can merge. |
| One pull request per release and branch proposed to, told by `gh pr list --state all` and only from this repository; a branch already pushed is used as it is, if it pins the tarball validated, else `propose` stops; no force-push; an older release's pull request is not closed | A closed pull request is a decision not to take a release, and a person's fixes on the branch must survive the next Monday, the newer release's pull request included. `--head` matches a fork's branch of the same name, which anyone can open, and gh lists the newest 30 unless told, before the script's filter: `--limit 1000`. A branch without a pull request is what a run leaves when the repository does not let Actions open one. Its pin is another run's: one that differs, the release's file replaced in between, was not validated by the run that would propose it. |
| `propose` targets the branch that is checked out, from a branch `fabro-version/<that branch>/<tag>`, and leaves it checked out | It is `main` in the scheduled run, and the branch a person runs the workflow or the script on otherwise. The branch proposed from names it, so a release proposed to another branch is still proposed to `main`, and `main` never gets a branch cut from the other one (a run that pushed and could not open its pull request). That takes no default branch to ask for, and no `--base` beside `--head`. The commit is made on a detached HEAD and pushed by its SHA, the checkout back on its branch with the pin uncommitted first: a push origin refuses then leaves the pin for the next run to propose, where a local branch with the pin committed made the next run find nothing to propose. |
| The workflow files only call the script | A run can change the script and not them, so what the jobs do should not need a workflow change again. |
| The workflow changes are a patch in the plan directory, not edits in place | With them in place, the checkpoint after this stage could not be pushed, and every later one with it. The patch is what a person can apply; see `findings.md`. |
| `tests/test-fabro-version.sh` runs from `tests/validate-workflows.sh`, not from a step of its own | As the tests of earlier runs do: CI then runs it before the patch is applied, and the patch stays two hunks. |
| The test warns, and does not fail, while `ci.yml` does not install through the script or the weekly workflow is missing | The workflow files cannot land with this branch, so a failing check would be red on the branch as it is pushed. `::warning::` is an annotation on the Actions run, where the person who has to apply the patch looks, and it goes away with the patch. It comes back if `ci.yml` ever floats again. |
| `scripts/setup.sh fabro` still takes the newest pre-release | The task is CI's pin. `docs/setup.md` names the command that gets CI's release. |
| AGENTS.md records that a run cannot push a workflow file, and what to do instead | Three runs have met it and written it only into their plans. It also keeps a later stage of this run from "fixing" `ci.yml` in place. |

## Errors Encountered

| Error | Attempt | Resolution |
|-------|---------|------------|
| The test's later `propose` cases passed for the wrong reason: after the first one the checkout was back on `main` with the old pin, so there was nothing to propose | 1 | Each later case starts from `next_week`: `main` moved on, the local branch gone, the pin bumped again, as in the job's fresh checkout. |
| Three deliberate breakages of `propose` (pushing over a branch, a detached HEAD) were caught only because the local branch still existed | 1 | The same `next_week`; each is now caught by the check written for it. A fourth, `bump` without its tag check, was not caught at all: the test now has a release with a digest and a tag that is no version. |
| The pull request's text said GitHub starts no workflow for a pull request the Actions token opened | 1 | GitHub's documentation of 2026-12-07 says otherwise: the runs wait for approval. Text, test and documentation changed; see `findings.md`. |
| `git branch -D` of a branch that is not there ended the test under `set -e` | 1 | `|| true`: the branch exists only after a `propose` that pushed. |
| A `propose` whose push origin refused left the checkout on `fabro-version/<tag>` with the pin committed; run again, it said "nothing to propose" and exited 0, with nothing on origin (Claude review, review loop pass 2) | 1 | No local branch: the commit is made on a detached HEAD, the checkout goes back to its branch with the pin uncommitted, and the commit is pushed by its SHA. A test case with a `pre-receive` hook that refuses the push. `next_week` deletes no local branch any more, there being none, and the `|| true` went with it. |
| A `propose` whose commit a hook refused (a person's `pre-commit`) ended under `set -e` on the detached HEAD; run again, it stopped at "propose needs a branch checked out" (CodeRabbit review, review loop pass 2) | 1 | A failed commit switches back to the branch, the pin uncommitted, and stops with a message. A test case with a `pre-commit` hook that refuses. |
| The branch was `fabro-version/<tag>` whatever branch was checked out: a `propose` on another branch (the workflow run by hand on it) took the release's turn on `main`, and a branch it pushed without opening the pull request was opened for `main`, with the other branch's commits (Claude review, review loop pass 4; reproduced in a scratch repository) | 1 | The branch is `fabro-version/<branch checked out>/<tag>`. A test case proposes to another branch before `main` and expects a branch of its own, cut from it. |

## Notes on what was verified, and what was not

- No Actions run: the workflow files are not on GitHub. Their `run:` steps ran on a scratch
  copy of this branch with the patch applied, under `bash -e` with a fresh `HOME`; the YAML
  was parsed, not linted (no `actionlint` in the sandbox).
- `propose` never talked to GitHub. `gh pr list --head ... --state all` and `git ls-remote
  --exit-code` were tried read-only against the real repository.
- That `GITHUB_TOKEN` may open the pull request, and that CI on it waits for approval, are
  from GitHub's documentation.
- hadolint did not run (not in the sandbox); the change touches no Dockerfile.
