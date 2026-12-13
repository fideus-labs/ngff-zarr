# Task plan: a `simplify` stage with a ponytail review after the coverage check

## Goal

Add a `simplify` stage after the coverage check of the verification pipeline: a
[ponytail](https://github.com/DietrichGebert/ponytail) review run by Claude (fable) at medium
effort, then Claude (opus) verifies the findings and implements the valid ones. Install
ponytail's Claude Code plugin (its skills and hooks) in the Docker image.

## Current Phase

All phases complete

## Next Step

None; hand over to verification.

## Phases

### Phase 1: Survey
**Status:** complete

Read the pipeline components, prompts, tests and docs that state the stage order or the effort
policy. Read what ponytail's Claude Code plugin installs and what its hooks do in a session.

### Phase 2: Component, prompts and graphs
**Status:** complete

`components/simplify.fabro` with a `review` node (fable, medium) and an `address` node (opus),
their two prompts, and the import between `coverage` and `codex` in `small`, `medium` and
`verify`. Tell the later address prompts and `pull-request.md` about the new record. Sync the
vendored copies.

### Phase 3: Image
**Status:** complete

Install the ponytail plugin for Claude Code in `docker/Dockerfile`; check it in
`tests/test-tools.sh` and show it in `fidfab-doctor`.

### Phase 4: Tests
**Status:** complete

`tests/test-pipeline-order.sh` (the stage and its record), `tests/test-effort-levels.sh` (the
review node at medium), `tests/test-tools.sh` and `tests/test-claude-acp.sh` (the plugin in the
image).

### Phase 5: Document
**Status:** complete

README, `docs/workflows.md`, `docs/testing.md`, `docs/setup.md`, AGENTS.md; re-render
`docs/graphs/*.svg`.

### Phase 6: Verify
**Status:** complete

Run the repository checks listed in AGENTS.md.

## Acceptance criteria

- [x] `small`, `medium` and `verify` run coverage, simplify, Codex review, and the rest of the pipeline as before, in that order; `large` is unchanged.
- [x] The simplify stage runs the ponytail review in Claude fable at medium effort and writes its findings to a review record; a Claude opus node then verifies each finding, implements the valid ones and records the decisions.
- [x] The image installs ponytail's Claude Code plugin (skills and hooks); `tests/test-tools.sh` checks it.
- [x] The plugin's hooks add nothing to the sessions of the other Claude stages. (Its skills are offered to every Claude session, as the image's other skills are.)
- [x] `tests/test-pipeline-order.sh` fails without the stage or with it elsewhere, and `tests/test-effort-levels.sh` pins the review node at medium.
- [x] `tests/test-claude-acp.sh` fails unless a stage's session offers the ponytail review skill.
- [x] The vendored component copies are in sync (`scripts/sync-components.sh --check`).
- [x] README, `docs/workflows.md`, `docs/testing.md`, `docs/setup.md`, AGENTS.md and `docs/graphs/{small,medium,verify}.svg` show the new stage.
- [x] `tests/validate-workflows.sh`, `tests/test-effort-levels.sh`, `tests/test-logical-commits.sh`, `tests/test-model-aliases.sh` and `shellcheck -S warning` pass.

## Decisions Made

| Decision | Rationale |
|----------|-----------|
| One component, `simplify.fabro`, with a `review` and an `address` node, imported between `coverage` and `codex` | The task names the stage and its place. Every other review is a component of this shape, so the graphs keep one import per stage. |
| The review node runs the whole `ponytail-review` skill, not only its lean findings | The task asks for "a ponytail review". Since ponytail 5 that review also reports bugs, risks, load, missing tests and speed; cutting it down to "what to delete" would be a different review. |
| The review node is `class="claude fable review"` at `medium`, listed in the `override` table of `tests/test-effort-levels.sh` | The task sets the level; the policy would give a Claude review `high`. The override table is where the repository records a node whose class does not decide its level. |
| The address node is `class="claude opus verify"` at `medium`, with no override | The task gives no level, so the policy decides: the verify role runs at medium. Only the passes after the Claude and Codex reviews run at `xhigh`, which the owner asked for by name. |
| Ponytail is installed as its Claude Code plugin (`claude plugin marketplace add`, `claude plugin install`), not with the skills CLI | The task asks for the skill and its Claude integrations, and the plugin is the one install upstream documents for Claude Code: the skills, the lifecycle hooks and the band. The skills CLI would install the skills alone, and a second copy of them next to the plugin's. |
| The image sets `PONYTAIL_DEFAULT_MODE=off` | The plugin's `SessionStart` hook otherwise puts the ponytail ruleset, and once a request to offer the user a status line, into every Claude session: the implementation, the reviews, the steward and the history rewrite would all change. The task scopes ponytail to one stage. The review skill works with the level off. The skills themselves stay on offer in every Claude session, which is what installing a skill means; see `findings.md`. |
| The prompts that address the later reviews name `ponytail-review-response.md` | AGENTS.md: the prompt that addresses a review names the response record of every review before it, so that a finding already fixed or judged is not decided again without the evidence. `tests/test-pipeline-order.sh` checks it. |
| `fidfab-doctor` lists the plugin from `installed_plugins.json`, and the Dockerfile puts `~/.claude.json` back after the install | A `claude plugin …` command is a start of Claude Code and writes a machine and a user ID into that file. Baked in, every sandbox of the image, and of anyone it is shared with, would carry the same IDs. The doctor runs in the build after the install. |
| `tests/acp-smoke.mjs` takes `--expect-command`, and `tests/test-claude-acp.sh` asks for `ponytail:ponytail-review` | Files on disk do not show that the adapter loads the plugin for a stage; the session's own command list does, and it needs no credentials. |
| `tests/test-pipeline-order.sh` counts `simplify` as a review | The scanner fails a workflow that runs a review without the coverage check, and told a review by a component name ending in `-review`. |
| All four graphs are re-rendered, `large.svg` too | `scripts/render-graphs.sh` renders every workflow. The committed graphs were behind `main`: none showed the `preflight` stage, and `large.svg` lacked the DeepSeek critique nodes (last rendered 2026-11-18, graph changed 2026-11-24). |
| A review prompt that finds no ponytail skill records the review as skipped instead of imitating it | An image built before this change has no plugin while the workflow already has the stage. The repository records a review that did not run (`pull-request.md` puts it first in the description); a look-alike review would be recorded as ponytail's. |
| The plugin is pinned to the commit of v5.3.3 (`PONYTAIL_REF`, which `docker/build.sh` passes on); `fidfab-doctor` shows its version and commit; `tests/test-tools.sh` runs every hook the plugin registers and fails on an event it does not know | From the Claude review. Unlike the Markdown skills, the plugin's hooks are node scripts that every Claude stage runs with its credentials; unpinned, the image took whatever was on upstream's `main`, which reports the same version as the release. A commit, like the LiteLLM image's digest, cannot be moved as a tag can. |

## Errors Encountered

| Error | Attempt | Resolution |
|-------|---------|------------|
| `tests/test-bootstrap.sh`: `FAIL fidfab-diff of a one-commit checkout: got '<failed>'` | 1 | Not from this change: an unmodified export of `HEAD` fails the same way, and the test passes with the stage's exported `FIDFAB_*` variables unset. Left as it is; see `findings.md`. |
| Compared hadolint's findings with the base by `git stash` and `git stash pop` | 1 | The pop restored the tree (the tests passed again), but untracked files and a failed pop make this risky: read the base version with `git show HEAD:<file>` instead. |
| The live run of the review prompt could not start: no Claude credential in the stage's shell | 1 | The credential is held back from the commands a stage runs, so it was left alone. The parts that need none were checked instead; see the notes below. |

## Notes on the acceptance criteria

All met, with these limits on what was verified here:

- No image was built (no docker daemon in the sandbox), so `docker/build.sh` and
  `tests/test-image.sh` did not run. The Dockerfile step was replayed command for command under
  a scratch `HOME` holding the image's `settings.json` and `.claude.json`, and the new checks of
  `tests/test-tools.sh` and `tests/test-claude-acp.sh` ran against that `HOME` (and failed
  against one without the plugin, or with the level left at its default). hadolint 2.12.0
  reports what it reported before.
- No stage ran the ponytail review for real: the sandbox gives a stage's shell no Claude
  credential, and a Fabro run of the new graph needs the rebuilt image. Checked without one: a
  session started through `fidfab-claude-acp` offers `ponytail:ponytail-review`, the prompt
  renders with its include, and `fabro validate` accepts the graphs.
- Not verified: that Fabro passes the image's `PONYTAIL_DEFAULT_MODE` to a stage. Other image
  variables (`RUSTC_WRAPPER`, `IS_SANDBOX`) reach this stage's shell, which is the same route.
