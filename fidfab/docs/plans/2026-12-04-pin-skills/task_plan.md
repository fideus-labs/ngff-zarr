# Task plan: pin the skills as ponytail is pinned

## Goal

`docker/Dockerfile` installs three skills (planning-with-files, CodeRabbit's code-review,
Cloudflare's security-audit) from the HEAD of their repositories, on the grounds that they are
Markdown. They are not: planning-with-files registers lifecycle hooks that run its
`scripts/skill-hook.sh`, and security-audit ships `.cjs` validators, both in stages that hold
the run's credentials. Pin each skill to a commit, as the ponytail plugin is, and stop the
README calling the whole image pinned.

## Current Phase

All phases complete

## Next Step

None; hand over to verification. An image build (`docker/build.sh && tests/test-image.sh`) is
the check this sandbox could not run.

## Phases

### Phase 1: Survey
**Status:** complete

Read how ponytail is pinned (Dockerfile, `docker/build.sh`, `fidfab-doctor`, the tests, the
docs). Read how the skills CLI takes a ref and what it records, and what code each skill ships
at the commit this image has.

### Phase 2: Dockerfile, build.sh and doctor
**Status:** complete

A commit in each skill's ref, the refs passed on by `docker/build.sh`, the commits shown by
`fidfab-doctor`.

### Phase 3: Tests
**Status:** complete

`tests/test-build.sh` (the pins and their overrides) and `tests/test-tools.sh` (what the
installed skills run).

### Phase 4: Document
**Status:** complete

README, `docs/setup.md`, `docs/testing.md`, AGENTS.md.

### Phase 5: Verify
**Status:** complete

Replay the changed Dockerfile step under a scratch `HOME`, run the new checks against it, and
run the repository checks in AGENTS.md.

## Acceptance criteria

- [x] Each of the three skills is installed from a full commit named in its build argument, and the Dockerfile no longer calls them Markdown.
- [x] The build fails when an installed skill is not at the commit its argument names.
- [x] `docker/build.sh` passes the three refs on when they are set, as it does `PONYTAIL_REF`.
- [x] `fidfab-doctor` shows the commit each skill was installed from.
- [x] `tests/test-tools.sh` fails on a skill, a hook event or a kind of file (directory and extension) of a skill that it does not know, and on a command in a `SKILL.md`'s text, so that a new release is read before the pin moves. It does not see a hook's command or a file's name: a new command under a known event, or a new script of a known kind, passes, and is read with the commit before the pin moves; see the decisions.
- [x] `tests/test-build.sh` fails when a ref in the Dockerfile is not a full commit.
- [x] The README no longer says the image is pinned where only Ubuntu is; `docs/setup.md` and `docs/testing.md` say what is pinned and what floats.
- [x] `shellcheck -S warning`, `tests/test-build.sh`, `scripts/sync-components.sh --check` and the other repository checks that can run here pass. `tests/validate-workflows.sh` could not run to its end; see the notes.

## Decisions Made

| Decision | Rationale |
|----------|-----------|
| Each ref is `OWNER/REPO/<the skill's directory>#<full commit>`, the form `PONYTAIL_REF` has with the directory added | The skills CLI takes it and fetches the commit by its SHA. A tag can be moved, which is why ponytail's pin is a commit too. The directory, from the Claude review: planning-with-files has thirteen skills of its name, which differ, and which one `--skill` takes is the CLI's search order, which floats with the CLI. |
| planning-with-files is pinned to the commit of v3.29.4, security-audit to `main` of 2026-09-14 | Both are the skill directories the image already runs: `master` of planning-with-files is two README commits past the tag, and Cloudflare's repository has no tags. So the pin changes nothing for these two. |
| code-review is pinned to the commit of v1.2.2 and names its directory (`coderabbitai/skills/skills/code-review#...`), not to `main` | `coderabbit-review-fix.md` follows the skill's section "4. Fix Issues (Autonomous Workflow)". `main` renamed that skill on 2026-12-01, and what an unpinned build has taken since under the name `code-review` is an MCP packaging candidate without the section. v1.2.2 is the last release with the skill the prompt names. The tree has a second `code-review` under `packaging/mcp/`, so the ref says which. See `findings.md`. |
| The skills step fails unless the skills CLI recorded, for each skill, the repository, the directory and the commit its ref names (`source`, `skillPath` and `commit` of the lock file, put together as a ref and compared with it) | The installer floats (`npx -y skills`), and a CLI that did not take the ref would install the default branch without a word, as npm once installed `latest` for an unquoted `>=` (the comment above the agents' install). It also means a ref must name a full commit: an override with a branch or a tag fails the build. Ponytail's override is not checked this way; `installed_plugins.json` shows its commit. |
| `tests/test-build.sh` runs the skills step with a stubbed `npx` | CI builds no image, and the nvidia stage's step is tested the same way. |
| `tests/test-tools.sh` compares what each skill runs with what is known: the hook events of its `SKILL.md` and the kinds of file that are not Markdown (directory and extension) | The counterpart of the ponytail check of events and modules: a commit that adds a hook event, or code to a skill that had none, is read before the image takes it. File names would fail on every new helper script; the content is the pin's business. |
| `tests/test-tools.sh` reports a command in a `SKILL.md`'s text (`inline-shell`, any `` !` `` or `` `! ``) rather than the image turning such commands off with Claude Code's `disableSkillShellExecution` | From the Claude review of loop pass 2. The check is the tripwire for hooks and scripts already, and none of the pinned skills has such a command. The setting would reach every skill and custom slash command in a session, a target repository's own included, which is more than pinning the image's skills asks. A false alarm of the crude match is a reason to read the commit. |
| The image test does not check the commits themselves | The step that installs the skills already fails on any other commit, and a check in the image would have to repeat the pins, which an override may change. `fidfab-doctor` shows them. |
| The skills CLI and everything else the README called pinned stay as they are; the README says what is pinned | The task asks for the skills to be pinned as ponytail is, and ponytail's installer floats too. The toolchains and agents float by design (the comment at the top of the Dockerfile) and have overrides. |
| The skills CLI gets an override, `SKILLS_CLI_VERSION`, passed on by `build.sh` | From the Claude review of loop pass 5. The skills step reads the CLI's lock file, which is the CLI's own, so a release that changes it fails every build, of an old checkout too. |
| `SKILLS_CLI_VERSION` defaults to `1.10.1`, not `latest`; `tests/test-build.sh` fails unless the default is an exact release | From the security review. The CLI fetches the skills and writes the lock file the step checks, so the commit pins were only as good as whatever npm served as `latest`; this supersedes the row above that left the CLI floating. Its dependencies (`tar`, `yaml`, `nostics`) are still ranges npm resolves at build time. |

## Errors Encountered

| Error | Attempt | Resolution |
|-------|---------|------------|
| `tests/test-build.sh`: `FAIL skills step: the Dockerfile's pins -> installed from those commits: exit 0` | 1 | The check looked for the expected text with `grep -qF -- ""`, which finds no line in an empty stderr. It now compares strings, and an expected `""` means a stderr with nothing in it. |
| `tests/validate-workflows.sh` exits 1: "fabro not installed" | 1 | Not from this change, which touches no `.fabro` or `workflow.toml`: the sandbox has no `fabro` binary. The three tests the script runs before `fabro validate` passed (pipeline order, review loop, logical commits). |
| hadolint is not in the sandbox | 1 | Not fetched: the task forbids installing tools over the network. `shellcheck`, which hadolint runs on a `RUN`, is clean on the changed step at its strictest level; hadolint's own rules were not checked. |

## Notes on the acceptance criteria

All met, with these limits on what was verified here:

- No image was built: the sandbox has no docker daemon, so `docker/build.sh` and
  `tests/test-image.sh` did not run. The changed `RUN` was taken from the Dockerfile as it
  stands and replayed under a scratch `HOME` with the refs the Dockerfile pins, against the
  real repositories, with the skills CLI the image's own build had fetched (1.10.1).
  `progress.md` has the result.
- The new lines of `tests/test-tools.sh` ran against that `HOME`, against this sandbox (an
  image built before the change) and against fixtures; the whole of `tests/test-tools.sh` did
  not run, since it needs the image.
- The pin of code-review changes what a new image has: the standalone skill of v1.2.2 in
  place of the MCP packaging candidate that images built since 2026-12-01 took from `main`. No
  CodeRabbit stage ran with it here. A Claude session started through `fidfab-claude-acp`
  under the scratch `HOME` offers it, and the other two.
- `tests/validate-workflows.sh` stopped at `fabro validate`: there is no `fabro` binary in the
  sandbox. The change touches no workflow.
