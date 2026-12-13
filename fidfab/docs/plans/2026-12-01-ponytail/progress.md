# Progress

- 2026-12-01: Surveyed the pipeline graphs, components, prompts, tests and docs, and ponytail
  5.3.3 (`ebd8654`) from a scratch clone; plan written.
- 2026-12-01: `components/simplify.fabro` with `review-ponytail.md` and `address-ponytail.md`;
  imported between `coverage` and `codex` in `small`, `medium` and `verify`; the later address
  prompts and `pull-request.md` name the ponytail review; vendored copies synced.
- 2026-12-01: `tests/test-pipeline-order.sh` expects the stage and its record, and counts it as a
  review; `tests/test-effort-levels.sh` pins the review node at medium. Mutation checks on scratch
  copies of the repository, all caught: the stage removed, moved after the Codex review, its
  import removed, `address-codex.md` without the ponytail record, `address-ponytail.md` naming a
  later record, the review count without `simplify`; the review node at `high`, without its
  override, and the address node at `xhigh` or without an effort.
- 2026-12-01: Dockerfile installs the ponytail plugin and sets `PONYTAIL_DEFAULT_MODE=off`;
  `fidfab-doctor` lists the plugin; `tests/test-tools.sh` checks the plugin, the quiet hook and
  the state file; `tests/acp-smoke.mjs --expect-command` and `tests/test-claude-acp.sh` check
  that a session offers the review skill. Replayed the Dockerfile step under a scratch `HOME`:
  the new checks pass there, the quiet-hook check fails with the level unset, and the ACP check
  fails without the plugin.
- 2026-12-01: README, `docs/workflows.md`, `docs/testing.md`, `docs/setup.md` and AGENTS.md
  updated. `docs/graphs/*.svg` re-rendered with `scripts/render-graphs.sh` and a throwaway
  server, as the rm-carbon findings describe; `small`, `medium` and `verify` show
  `coverage -> simplify -> codex`.
- 2026-12-01: Passing with Fabro 0.423.0-nightly.0: `tests/validate-workflows.sh` (4 workflows),
  `sync-components.sh --check`, `test-pipeline-order.sh` (3 workflows), `test-logical-commits.sh`
  (4 workflows), `test-effort-levels.sh` (34 agent nodes), `test-model-aliases.sh`,
  `test-setup.sh`, `test-build.sh`, `test-codex-model.sh`, `test-pr-steward.sh`,
  `test-review-wrappers.sh`, `test-fork-state.sh`, `shellcheck -S warning`,
  `node --check tests/acp-smoke.mjs`, `git diff --check`, hadolint 2.12.0 on the Dockerfile.
  `test-bootstrap.sh` fails in the sandbox with and without this change (see `findings.md`) and
  passes with the stage's `FIDFAB_*` variables unset.
  Not run: `docker/build.sh && tests/test-image.sh` (no docker daemon in the sandbox), and the
  ponytail review itself (no Claude credential in the stage's shell).
- 2026-12-01: Claude review addressed: the plugin is pinned to the commit of v5.3.3 and
  `docker/build.sh` passes `PONYTAIL_REF` on (`tests/test-build.sh` checks it);
  `fidfab-doctor` shows the plugin's version and commit; `tests/test-tools.sh` runs every hook
  the plugin registers at `off` and fails on an unknown event or hook type. Mutation checks on
  scratch copies of the plugin, all caught: a new event, a new `hooks/hooks.json`, an `http`
  hook, a hook that prints, writes a file or fails at `off`, inline hooks in `plugin.json`, a
  named hook file missing, and the `SessionStart` script moved.
