# Contributing to fidfab

Thanks for helping build the factory. fidfab is small on purpose: a handful of
Fabro components, the prompts they run, a Docker image, and tests. Changes
should keep it readable by a research software engineer who has never used
Fabro.

## Ground rules

- Edit components and prompts under `components/` only. The copies under
  `.fabro/workflows/*/components/`, and `review-loop.fabro` beside each workflow
  graph, are generated; run
  `scripts/sync-components.sh` and commit the result (CI checks with `--check`).
- The `workflow.toml` files are the same text but for the workflow's name and
  description in the header and the default of `plans_dir`: make a change to one
  in all of them (`tests/test-workflow-toml.sh` compares them). Give a new
  workflow a description of its own; one copied from another workflow fails.
- Every workflow must pass `tests/validate-workflows.sh` (offline `fabro validate`). CI runs it
  with the Fabro release `.github/fabro-version` names; a weekly job proposes the newest one
  (`docs/testing.md`).
- Shell scripts pass `shellcheck -S warning`; keep them `set -euo pipefail`.
- Nothing secret is ever written into the repository or the image. Credentials
  flow from the Fabro vault into the sandbox environment at run time.
- Prompts are plain Markdown with Fabro's `{% include "partials/…" %}` only.
  Keep the human-facing instructions (gates, plan reviews) short and specific.
- Re-render `docs/graphs/*.svg` with `scripts/render-graphs.sh` when a
  workflow graph changes.
- Render the reports of `docs/examples/pr-summary/` again when what
  `fidfab-pr-summary` renders changes (its README has the command;
  `tests/test-pr-summary.sh` compares them).

## Development loop

```bash
scripts/setup.sh fabro            # Fabro + latest pre-release
docker/build.sh                   # image (slow the first time)
tests/test-image.sh               # tool, CodeRabbit, Claude ACP, Codex ACP tests
tests/validate-workflows.sh       # workflow validation
fabro run verify --environment fidfab --goal "Verify the current branch" --target OWNER/REPO@branch
```

Use the `small` workflow on fidfab itself for non-trivial changes; it is the
dogfood path.

## Pull requests

- One topic per PR, with a descriptive title and a body that states what
  changed and why.
- CI builds the image and runs the image tests, without credentials, for a PR
  that touches `docker/**` or those tests (the `Image` workflow, which "Run
  workflow" also starts). Include test logs for what that leaves out: the
  nvidia target and the authenticated variants of the tests.

By contributing you agree that your contributions are licensed under the MIT
License (see `LICENSE`).
