# Findings

## How CI gets Fabro today

- `.github/workflows/ci.yml` runs Fabro's installer (`curl -fsSL https://fabro.sh/install.sh |
  bash`) and then `fabro upgrade --prerelease`. The only step that runs the binary is
  `tests/validate-workflows.sh` (`fabro validate` on each `workflow.toml`); `tests/test-setup.sh`
  stubs it.
- The installer takes no version (read on 2026-12-07): it runs `gh release download --repo
  fabro-sh/fabro --pattern fabro-<target>.tar.gz`, which is the latest stable release
  (v0.254.0, 2026-06-04), and unpacks `fabro-<target>/fabro` into `~/.fabro/bin`.
- `fabro upgrade` takes `--version <VERSION>` ("0.5.0", "v0.5.0" or "v0.177.0-alpha.1") beside
  `--prerelease` (`fabro upgrade --help`, 0.423.0-nightly.0). That is the way to get CI's
  release on a workstation, where `scripts/setup.sh fabro` goes on taking the newest.
- `fabro --version` prints `fabro 0.423.0-nightly.0 (526d61b 2026-11-20)`.

## Fabro's releases

- The newest release is `v0.423.0-nightly.0` (2026-11-20), which is what CI installs today and
  what AGENTS.md's probe runs name. Nightlies are the live channel: twelve between 2026-10-21
  and 2026-11-20, none stable since June.
- Each release has a tarball per target and a `.sha256` beside it. GitHub's API also reports a
  `digest` (`sha256:...`) for each asset, which it computes itself:
  `gh api repos/fabro-sh/fabro/releases/tags/<tag> --jq '.assets[] | {name, digest}'`. For
  `fabro-x86_64-unknown-linux-gnu.tar.gz` of v0.423.0-nightly.0 the digest, the `.sha256` file
  and `sha256sum` of the download agree: `604cdc83...92bc05`.
- `gh release list --exclude-drafts --limit 1 --json tagName` gives the newest release,
  pre-releases included, newest first by the date of the tagged commit (gh 2.106.1): gh orders
  by `created_at`, which GitHub sets to that date, not to the publication (v0.423.0-nightly.0:
  `created_at` 2026-11-20T18:04:52Z, the committer date of 526d61b, `published_at` 19:25:26Z).

## What a run may push

- The run's `GITHUB_TOKEN` is a GitHub App installation token (`ghs_`; the API answers
  "Resource not accessible by integration" where it has no permission). It has exactly the
  permissions `workflow.toml` requests, and Workflows is not among them, on purpose:
  `docs/github-token.md`, "so runs cannot edit CI configuration".
- GitHub rejects a push whose commits change a file under `.github/workflows/` from such a
  token. Earlier runs met it (pull request #15; the logical-commits and review-loop findings)
  and ran their new tests from `tests/validate-workflows.sh` instead. This task cannot go
  that way: the pin is in `ci.yml`'s install step and a scheduled job is a workflow file.
- The same limit holds for the weekly job's own token: `GITHUB_TOKEN` in Actions cannot push
  a workflow file either. So the pin lies outside `.github/workflows/`, in
  `.github/fabro-version`.

## GitHub Actions (its documentation, read on 2026-12-07; none of it could be tried here)

- A pull request that a workflow opens with `GITHUB_TOKEN` does get CI, but not at once: "the
  resulting `pull_request` event creates workflow runs in an approval-required state", and a
  user with write access starts them with **Approve workflows to run** in the merge box
  ([Triggering a workflow from a workflow](https://docs.github.com/en/actions/writing-workflows/choosing-when-your-workflow-runs/triggering-a-workflow)).
  A push with that token starts nothing. The older rule, no run at all for such a pull
  request, is what the first draft of the pull request's text said.
- `GITHUB_TOKEN` opens a pull request only where the repository (or its organization) has
  **Allow GitHub Actions to create and approve pull requests** on, under Settings, Actions,
  General, Workflow permissions. The run's token cannot read that setting (403).
- In a public repository a scheduled workflow is disabled after 60 days without repository
  activity, and a `schedule` event can be late under load
  ([Events that trigger workflows](https://docs.github.com/en/actions/writing-workflows/choosing-when-your-workflow-runs/events-that-trigger-workflows#schedule)).
- `main` has no ruleset that requires status checks (`gh api repos/fideus-labs/fidfab/rules/branches/main`:
  only the organization's delete and transfer rules); classic branch protection is not
  readable with the run's token.

## Checked with the real binary and the real releases

- `scripts/fabro-version.sh install` under a scratch `HOME`: the tarball of
  v0.423.0-nightly.0 has the pinned checksum, and `tests/validate-workflows.sh` passes with
  the binary (`Validation: OK` four times).
- `scripts/fabro-version.sh bump` from a pin set back to v0.421.0-nightly.0 writes
  v0.423.0-nightly.0 with the checksum `sha256sum` gives for the download.
- `fabro upgrade --version v0.423.0-nightly.0 --dry-run` answers "Already on version
  0.423.0-nightly.0", so the command the documentation gives for a workstation takes the
  pin's tag as it is. A downgrade asks for confirmation on a terminal (`--dry-run` to
  v0.421.0-nightly.0: "downgrade requires interactive confirmation").

## For whoever moves the pin by hand

- `scripts/fabro-version.sh bump`, then `install` (x86_64 Linux) or `fabro upgrade --version`,
  then `tests/validate-workflows.sh`, and commit `.github/fabro-version` with whatever the
  workflows needed. `propose` does the commit, the branch and the pull request.
- The probe runs AGENTS.md cites name the release they ran on (0.423 for most). A bump does
  not repeat them.
