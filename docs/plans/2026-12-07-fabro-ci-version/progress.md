# Progress

- 2026-12-07: Survey. CI floats on Fabro's installer and `fabro upgrade --prerelease`; the
  newest pre-release is v0.423.0-nightly.0. The run's token cannot push under
  `.github/workflows/`, so the workflow changes go into a patch; see `findings.md`.
- 2026-12-07: Plan written.
- 2026-12-07: `.github/fabro-version` (v0.423.0-nightly.0 and the tarball's SHA-256) and
  `scripts/fabro-version.sh`. `install` against the real release, under a scratch `HOME`:
  two seconds, `fabro 0.423.0-nightly.0 (526d61b 2026-11-20)`; `tests/validate-workflows.sh`
  with that binary exits 0 (`Validation: OK` for all four workflows).
- 2026-12-07: `tests/test-fabro-version.sh` (scratch repository, bare origin, stubbed `gh` and
  `uname`) passes; `shellcheck -S warning` is clean on both new scripts.
- 2026-12-07: The workflow changes, written in a scratch clone, are `workflows.patch`. On a
  scratch copy of this branch's tree the patch applies, and a second application is refused.
  The `run:` steps of the patched files then ran there as a runner would run them
  (`bash -e`, a fresh `HOME`, `GITHUB_PATH` and `GITHUB_OUTPUT` files):
  - `ci.yml`, job `validate`: every step passes, `fabro validate` with the pinned release
    included (shellcheck run by hand, hadolint not at all).
  - `fabro-version.yml`, job `validate`, from a pin set back to v0.421.0-nightly.0, with the
    real `gh`: `Pinned v0.423.0-nightly.0`, the same checksum as `sha256sum` of the download,
    the install, `Validation: OK`, and the pin as the job's output.
  - `fabro-version.yml`, job `propose`, in a fresh clone of a local bare origin with a `gh`
    stubbed for `pr list` and `pr create` (nothing was written to GitHub): one commit by
    `github-actions[bot]` that changes the pin alone, on `fabro-version/v0.423.0-nightly.0`,
    and a pull request for `main`; the same job a second time, the pull request there, does
    nothing.
- 2026-12-07: Read-only against GitHub: `gh pr list --head <branch> --state all` prints
  nothing for a branch without a pull request and the number for a merged one (45);
  `git ls-remote --exit-code origin refs/heads/<branch>` exits 2 for a branch that is not there.
- 2026-12-07: Fifteen deliberate breakages of the script, each in a copy of the tree, each
  caught by the check written for it: no checksum check, the latest release instead of the
  tag, any platform, a pin with more on its line, any newest tag, no digest, an up-to-date
  pin rewritten, existing pull requests ignored, a failed `gh pr list` passed over, a push
  over a branch that is there (plain and forced), the whole checkout committed, a detached
  HEAD, an unchanged pin proposed, an Actions run named outside one.
- 2026-12-07: GitHub's documentation read for the pull request's text: CI on a pull request
  the Actions token opened waits for approval. Script, test and documentation say so.
- 2026-12-07: The test runs from `tests/validate-workflows.sh`; the patch is down to the
  install step of `ci.yml` and the new `fabro-version.yml`, which writes the pin to the job's
  output before the release's binary first runs. Patched files simulated once more: the CI
  job, a week with a newer release (bump, install, validation, one commit, a pull request
  for `main`) and a week without one (both commands do nothing, `gh` is not asked for a pull
  request).
- 2026-12-07: README, `docs/testing.md` (a section on the pin and the weekly job),
  `docs/setup.md`, `CONTRIBUTING.md`, AGENTS.md.
- 2026-12-07: Passing on the workspace: `shellcheck -S warning` on CI's list of scripts,
  `node --check tests/acp-smoke.mjs`, `scripts/sync-components.sh --check`, `git diff --check`,
  `tests/validate-workflows.sh` (with the pinned Fabro under a scratch `HOME`; it runs
  `tests/test-fabro-version.sh`), `tests/test-setup.sh`, `tests/test-bootstrap.sh`,
  `tests/test-build.sh`, `tests/test-pr-steward.sh`, `tests/test-review-wrappers.sh`,
  `tests/test-fork-state.sh`, `tests/test-effort-levels.sh`, `tests/test-model-aliases.sh`,
  `tests/test-codex-model.sh`. `.github/workflows/` is unchanged in the workspace.
- 2026-12-07: `tests/test-fabro-version.sh` prints a `::warning::` while the workflow files do
  not use the script: seen on the workspace, gone on the scratch copy with the patch applied,
  the test passing both times. `tests/validate-workflows.sh` and `shellcheck` pass again.
- 2026-12-07: For a later stage that needs `fabro` in this sandbox, which ships none:
  `HOME=/tmp/fabro-research/cihome scripts/fabro-version.sh install`, then
  `HOME=/tmp/fabro-research/cihome tests/validate-workflows.sh`. The scratch `HOME` keeps the
  download out of the sandbox's own.
- 2026-12-07: Ponytail review addressed (`.fidfab/reviews/ponytail-review-response.md`).
  `propose` counts only pull requests from this repository: `gh pr list --head` lists fork
  pull requests too (`--repo cli/cli --head patch-1`, read-only, lists fork pull requests
  alone), so a closed one from a fork's branch of the release's name kept the release from
  being proposed. The test's `gh` stub now applies the script's `--jq` to JSON pull requests,
  and its new fork case fails on the script of before. In `workflows.patch` the install has a
  step of its own after the pin step, so the release's binary runs only once the runner has
  taken the pin step's output. An older release's pull request is still not closed by the
  job: documented in `docs/testing.md`.
- 2026-12-07: Codex review (by Gemini, Codex being down) addressed
  (`.fidfab/reviews/codex-review-response.md`): `propose` stops when `git ls-remote` fails
  otherwise than with exit 2, before it creates the branch; the test's `gh` stub applies the
  script's `--jq` to the release's JSON, where another platform's tarball comes first.
- 2026-12-07: Claude review addressed (`.fidfab/reviews/claude-review-response.md`). gh lists
  releases by the date of the tagged commit (`created_at` of v0.423.0-nightly.0 is the
  committer date of 526d61b), so a patch on an older line can come first: `bump` now leaves
  the pin alone, without failing, when the newest release's `X.Y.Z` is lower than the pin's
  (`sort -V`); the new test case fails on the script of before (`Pinned v0.9.1`). The weekly
  workflow's `validate` job has `timeout-minutes: 15` in `workflows.patch`, regenerated in a
  scratch clone where the committed patch first reproduced byte for byte.
- 2026-12-07: CodeRabbit review addressed (`.fidfab/reviews/coderabbit-response.md`).
  `propose` reused a branch already on GitHub as it was, so a branch an earlier run pushed
  with one tarball's digest, before the release's file was replaced, would be proposed as
  validated by a run that validated another. It now fetches the branch and stops, naming both
  pins, when the branch's pin is not the one it was given; the branch is left for a person to
  check and delete. The new test case fails on the script of before.
- 2026-12-07: Claude review of the review loop's second pass addressed
  (`.fidfab/reviews/claude-review-response.md`). A `propose` whose push origin refused left
  the checkout on `fabro-version/<tag>` with the pin committed, so a second run proposed
  nothing and exited 0 (reproduced in a scratch repository). The commit is now made on a
  detached HEAD and pushed by its SHA once the checkout is back on its branch with the pin
  uncommitted; the new test case, a `pre-receive` hook on the bare origin, fails on the
  script of before. The test's `bump` cases now tell version order from byte order
  (`v0.9.1` and `v0.10.0`, each way): with `sort -C` in place of `sort -CV` the test passed
  before and fails now.
- 2026-12-07: CodeRabbit review of the review loop's second pass addressed
  (`.fidfab/reviews/coderabbit-response.md`). A commit of the pin that a hook refused left
  the checkout on the detached HEAD, and the next `propose` stopped there. The failed commit
  now switches back to the branch, the pin uncommitted, before `propose` stops; the new test
  case, a `pre-commit` hook in the scratch checkout, fails on the script of before.
- 2026-12-07: Claude review of the review loop's third pass addressed
  (`.fidfab/reviews/claude-review-response.md`). `gh pr list` lists the newest 30 unless told
  (`--limit 1000 --repo cli/cli --head patch-1` lists 303, newest first; the default, 30), and
  the fork filter came after that cut, so 30 newer fork pull requests of the release's branch
  name hid the repository's own and the release was proposed again. `propose` now asks for
  up to 1000. The test's `gh` stub cuts the list at `--limit`, 30 by default, as gh does; the
  new case, 30 forks before the repository's own, fails on the script of before.
- 2026-12-07: Claude review of the review loop's fourth pass addressed
  (`.fidfab/reviews/claude-review-response.md`). The branch `propose` pushed was
  `fabro-version/<tag>` whatever branch was checked out, so a run by hand on another branch
  took the release's turn on `main`, and a branch it pushed without opening the pull request
  was proposed to `main` with that branch's commits (reproduced in a scratch repository). The
  branch is now `fabro-version/<branch checked out>/<tag>`; the new test case, a `propose` on
  another branch before `main`'s, fails on the script of before.
- 2026-12-07: security review addressed (`.fidfab/reviews/security-review-response.md`).
  `propose` took a branch already on origin if it held the validated pin, whatever else it
  held, so anyone who can push could have a change ride in the bot's pull request. It now
  takes it only as one commit that changes the pin alone, on a commit of the branch proposed
  to, and first fetches that branch's history when the checkout is shallow, as CI's is. The
  new cases (another file beside the pin, a commit before the pin's, a merge, and a shallow
  checkout) fail on the script of before. The patch's new workflow takes `actions/checkout`
  by commit (v4.4.0), and its validate job leaves no token in `.git/config` for the release.
