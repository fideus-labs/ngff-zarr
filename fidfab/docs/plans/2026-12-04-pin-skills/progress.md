# Progress

- 2026-12-04: Plan written. The Dockerfile has moved since the task was filed: the skills step
  is at lines 256 to 262, and the "which are Markdown" remark is in the ponytail comment.
- 2026-12-04: Survey done; see `findings.md`. The skills CLI takes `OWNER/REPO#<full commit>`
  and records the commit in `~/.agents/.skill-lock.json`. CodeRabbit's `main` no longer has
  the `code-review` skill the review prompt names, so that pin is the v1.2.2 release.
- 2026-12-04: `docker/Dockerfile`: each skill's ref ends in a full commit (planning-with-files
  v3.29.4, code-review v1.2.2 by its directory, security-audit `main` of 2026-09-14), and the
  step compares the commits in `~/.agents/.skill-lock.json` with those the refs name. The
  ponytail comment no longer calls the skills Markdown. `docker/build.sh` passes the three refs
  on; `fidfab-doctor` prints a `skills (commits)` line.
- 2026-12-04: Replayed the step, read from the Dockerfile, under a scratch `HOME` (skills CLI
  1.10.1, real repositories): exit 0 after 6 s, and the lock file has the three pinned commits.
  planning-with-files and security-audit are file for file what this image has; code-review
  has the section "4. Fix Issues (Autonomous Workflow)", which this image's does not. With
  `PLANNING_WITH_FILES_REF=...#v3.29.4` and the security-audit URL without a ref the step exits
  1 and prints both lists, the commits recorded and what the refs name.
- 2026-12-04: `tests/test-build.sh`: the overrides reach the build, the four refs in the
  Dockerfile are full commits, and the skills step runs with a stubbed `npx` (passes for the
  pins; fails for a CLI that ignores the ref, a tag, a ref without a commit). On copies of the
  tree it fails when a skill's or ponytail's `ARG` names a tag, when the step no longer
  compares, when it skips a skill and when `build.sh` drops a ref; 61 checks pass on the tree.
- 2026-12-04: `tests/test-tools.sh`: `fidfab-doctor` names a commit for each skill, each
  skill's hook events and kinds of file are the known ones, and Codex has the same files. The
  new lines pass against the replay's `HOME` and against this image. Against fixtures they
  fail for a new hook event in planning-with-files, hooks in code-review (block or flow style),
  a script in code-review, an `.mjs` in security-audit, a Codex copy that differs, and a lock
  file without a commit or without the file; they pass with the hooks indented otherwise and
  with `hooks:` in the body of a `SKILL.md`.
- 2026-12-04: A Claude session started through `fidfab-claude-acp` under the replay's `HOME`
  (the image's `settings.json` and `.claude.json`, no credentials) offers `/code-review`,
  `/planning-with-files` and `/security-audit` (`tests/acp-smoke.mjs --expect-command`).
- 2026-12-04: README, `docs/setup.md`, `docs/testing.md` and AGENTS.md say what is pinned and
  what is the latest at build time.
- 2026-12-04: Passing: `shellcheck -S warning` on every shell script (and at style level on
  the changed step), `bash -n tests/test-tools.sh`, `node --check tests/acp-smoke.mjs`,
  `scripts/sync-components.sh --check`, `git diff --check`, `tests/test-build.sh`,
  `tests/test-setup.sh`, `tests/test-review-wrappers.sh`, `tests/test-fork-state.sh`,
  `tests/test-pr-steward.sh`, `tests/test-effort-levels.sh`, `tests/test-model-aliases.sh`,
  `tests/test-codex-model.sh`, and `tests/test-bootstrap.sh` with the stage's `FIDFAB_*`
  variables unset. `tests/validate-workflows.sh` ran its pipeline order, review loop and
  logical commits tests (all OK) and then stopped: no `fabro` binary in the sandbox. Not run:
  `docker/build.sh && tests/test-image.sh` (no docker daemon), hadolint (not in the sandbox).
- 2026-12-04: Claude review: planning-with-files v3.29.4 has thirteen skills of that name, so
  the pin named a commit but not which skill. Each ref now names the skill's directory, and
  the step compares each ref with the one the lock file makes up (`source`, `skillPath`,
  `commit`); a skill the CLI did not install reads `not installed`. Replayed with the real CLI
  1.10.1 under a scratch `HOME`: exit 0 for the pins, with planning-with-files file for file
  `skills/planning-with-files` of the pin; exit 1 for a planning-with-files ref without its
  directory. `tests/test-build.sh` has cases for a CLI that ignores the directory, one that
  installs no skill, and a ref without the directory; with the step's former check, the first
  and the last pass the step (exit 0), so the test fails.
- 2026-12-04: Codex review, loop pass 2: `skill_runs` read frontmatter line by line, so a hook
  behind valid YAML it did not expect, such as a flow-mapping root, passed as none. Claude
  Code's own validator found nine such forms (`findings.md`). `skill_runs` now says
  `unreadable` for any line that is not a plain or quoted key at the left margin or a
  space-indented line after one, for a lone CR, and for a byte-order mark before the opening
  `---`. There is a fixture for each form. Claude Code reads a `Stop` hook from each, the
  previous awk found the `Stop` in none of them, and all nine checks fail with it. The three
  pinned skills read the same as before.
- 2026-12-04: Claude review, loop pass 2: two more ways past `skill_runs`, both confirmed with
  `claude plugin validate --json` (2.1.336). A no-break space (or U+3000, U+FEFF, U+2028) after
  the opening `---` hid the frontmatter from awk, while Claude Code registered its `Stop` hook:
  `skill_runs` now says `unreadable` for a first line that is not `---` and ASCII whitespace,
  with an `nbsp` fixture. And a `SKILL.md` can run commands from its text (`` !`cmd` ``,
  ```` ```! ````), which `skill_runs` did not look for: it now prints `inline-shell` for any
  `` !` `` or `` `! `` in `SKILL.md`, with an `inline` and a `block` fixture. Claude Code
  registers the `Stop` of `nbsp` and runs the command of the other two; the previous
  `skill_runs` fails all three checks. The three pinned skills read as before. The Dockerfile
  comment, `AGENTS.md`, `docs/setup.md` and `docs/testing.md` name the third channel.
- 2026-12-05: CodeRabbit review, loop pass 3: a second top-level `hooks` key hid its events from
  `skill_runs`, which had counted the first block's and so did not say `unreadable`; Claude
  Code registers only the last key's (`claude plugin validate --json`, 2.1.336). `skill_runs`
  now says `unreadable` for a second `hooks` key, with a `twice` fixture that the previous
  awk reads as `PreToolUse \| `. The three pinned skills read as before.
- 2026-12-05: Claude review, loop pass 4: a flow mapping that the `hooks` key opens and indented
  lines go on with hid all but one event per line from `skill_runs`; Claude Code registers them
  all (`claude plugin validate --json`, 2.1.336). `skill_runs` now says `unreadable` for anything
  but a comment after the colon of the `hooks` key, with a `flowkey` and a `flowlines` fixture
  that the previous awk reads as `Stop \| `. `tests/test-tools.sh` also fails on a fourth skill
  directory, and runs planning-with-files' `skill-hook.sh` for its five events in an empty
  directory (nothing printed, nothing left) and with a `task_plan.md` (it answers). The three
  pinned skills read as before.
- 2026-12-05: Claude review, loop pass 5: the skills step reads the skills CLI's lock file, a
  file of the CLI's own (version 3 in 1.10.1), and the CLI floats with no override, so a release
  that changed the file would fail every build. The Dockerfile now runs
  `npx -y "skills@${SKILLS_CLI_VERSION}"` with `ARG SKILLS_CLI_VERSION=latest`, which
  `build.sh` passes on. `tests/test-build.sh` checks that it reaches the build and that the
  step runs the release it names, a range with a space (`>=1.10.1 <2`) included; a step that
  ignores the variable or leaves it unquoted fails that case.
