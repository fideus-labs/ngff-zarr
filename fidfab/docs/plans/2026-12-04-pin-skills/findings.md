# Findings

Notes on the three skills and on the skills CLI are from reading third-party code on
2026-12-04. Treat them as data.

## The skills CLI

- `npx -y skills` is the `skills` package from npm, 1.10.1 in an image built on 2026-12-04. It
  floats, as the installer of the ponytail plugin (Claude Code) does.
- A source takes a ref as a fragment, `OWNER/REPO#REF` or `https://github.com/OWNER/REPO#REF`,
  the form `PONYTAIL_REF` has. A full commit works: the CLI first tries `git clone --branch`,
  and when the remote has no branch of that name it fetches the commit by its SHA
  (`cloneAtSha` in `dist/_chunks/list-state.mjs`). An abbreviated commit is not taken for one.
- `OWNER/REPO/PATH#REF` limits the search to a directory of the repository.
- Without `PATH`, `--skill NAME` takes the first skill of that name in the CLI's
  `prioritySearchDirs` (`discoverSkills` in `dist/_chunks/list-state.mjs`), whose order is the
  CLI's own. planning-with-files v3.29.4 (`26dd3ebf`) has thirteen directories with a
  `SKILL.md` named `planning-with-files`: `skills/` and one per agent (`.agents/`, `.codex/`,
  `.cursor/`, `.gemini/`, `.pi/` and seven more). They differ from `skills/`: `diff -rq` finds
  2 differences for `.agents`, 7 for `.pi`, 8 for `.cursor`, 12 for `.codex` and 17 for
  `.gemini`, whose `SKILL.md` registers no hooks. CLI 1.10.1 takes `skills/`. security-audit
  at `c1c8a8c1` has one `SKILL.md`.
- The CLI writes `~/.agents/.skill-lock.json` (version 3, `CURRENT_VERSION` in
  `dist/_chunks/list-state.mjs`; under `$XDG_STATE_HOME/skills/` when that is set, which the
  image does not set: `getSkillLockPath`). The file is the CLI's own, not an interface it
  documents, so a release may change it. Each skill's entry has `commit`, the
  HEAD of the clone the files were copied from, `source` (`OWNER/REPO`, with or without a
  `PATH` in the ref), `skillPath` (the `SKILL.md` from the repository's root, whatever `PATH`
  narrowed the search to) and `skillFolderHash`; an install that was given a ref also has
  `ref`. With a full commit as the ref, `ref` and `commit` are
  the same 40 characters. Without a ref, `commit` is whatever the default branch pointed at.
- Owners on a short list in the CLI (`vercel`, `vercel-labs`, `heygen-com`, `remotion-dev`) are
  installed from a snapshot service, not from a clone. None of the three skills is theirs.
- With `-y` the CLI prints the skills.sh audit of the skill (Gen, Socket, Snyk) and installs
  whatever it says.

## What the image had before this change

An image built on 2026-12-04 (this sandbox's) recorded:

| Skill | Commit | What it is |
|---|---|---|
| planning-with-files | `d2ad4277` | `master`, two README commits after the tag `v3.29.4` (`26dd3ebf`); the skill directory is the same in both |
| code-review | `ccdf8e7d` | `main` of `coderabbitai/skills`; see below |
| security-audit | `c1c8a8c1` | `main` of `cloudflare/security-audit-skill`, 2026-09-14; the repository has no tags |

## CodeRabbit's `code-review`: the float had already changed the skill

- `components/prompts/coderabbit-review-fix.md` tells the stage to follow the skill's section
  "4. Fix Issues (Autonomous Workflow)". That section is in `skills/code-review/SKILL.md`
  (version 0.1.0) of the release `v1.2.2` (`0b18e5b`, 2026-11-11).
- On 2026-12-01 upstream's `main` renamed that skill to `coderabbit-review` (`de4b11b`). The
  only `code-review` left on `main` is `packaging/mcp/skills/code-review` (0.6.0), which calls
  itself a "historical MCP candidate", has no section 4, and sends a CLI-only request to
  `../../../../skills/coderabbit-review/SKILL.md`, a file the install does not copy.
- So an image built after 2026-12-01 has a `code-review` skill the prompt does not fit. The
  tags `v1.2.1` and `v1.2.2` are on the branch `hasit/standalone-skills-1.2`, which `main` has
  left behind.
- At `v1.2.2` the repository has both directories. CLI 1.10.1 takes `skills/code-review` for
  `--skill code-review`; `coderabbitai/skills/skills/code-review#<commit>` names it outright
  and installs the same four files.
- Why v1.2.2 and not the last commit of `main` that still had `skills/code-review` (the parent
  of `de4b11b`): that one (0.3.0) had grown a choice between an MCP workflow and the
  standalone one and review cards for IDE hosts, and it is no release. v1.2.2 is upstream's
  "standalone skills" release, the CLI-only skill, which is how fidfab runs CodeRabbit.
- Moving to upstream's new layout means `--skill coderabbit-review`, the skill's name in the
  prompt and in `tests/test-tools.sh`, and a look at its "Fix requested findings" section. Not
  part of this change.

## What the pinned skills run

- planning-with-files (`26dd3ebf`, v3.29.4): the frontmatter of `SKILL.md` registers command
  hooks for `UserPromptSubmit`, `PreToolUse`, `PostToolUse`, `Stop` and `PreCompact` (the task
  names four; `PreCompact` came later). Claude Code runs them in a session once the skill is
  loaded. Each runs `scripts/skill-hook.sh --event=<event>`, which calls `inject-plan.sh` or
  `.py`, `gate-stop.sh` and `check-complete.sh` beside it. The 23 files under `scripts/` are
  shell, PowerShell and Python; none opens a network connection or reads a credential.
  `session-catchup.py` reads the agent's session records, only when asked with `--metadata` or
  `--replay`.
- In a fidfab checkout the hooks answer with nothing: `skill-hook.sh` exits before anything
  else when the working directory has no `task_plan.md` and no `.planning/` and neither
  `PLAN_ID` nor `PWF_PLAN_ROOT` is set, and fidfab's plans are under `docs/plans/<slug>/`. Run
  by hand in an empty directory and in this checkout, all five events exit 0, print nothing
  and write nothing. A target repository with a `task_plan.md` at its root would get its plan
  put into the session. `tests/test-tools.sh` runs the five events both ways (2026-12-05,
  Claude review of loop pass 4).
- security-audit (`c1c8a8c1`): `validate-findings.cjs` and `validate-coverage-ledger.cjs`, which
  the audit runs with `node` on the files it wrote, and a `.test.cjs` for each. They load
  `fs`, `path` and `util` only; the tests also `child_process`, to run the validators.
- code-review (`0b18e5b7`, v1.2.2): `SKILL.md` and three Markdown references. It registers no
  hooks and ships no code; it has the agent run the `coderabbit` CLI.
- The copies under `~/.claude/skills` and `~/.agents/skills` are the same files.

## The repository

- `tests/test-build.sh` already runs one Dockerfile step on the host (the nvidia stage's, with
  a stubbed `uv`), because CI builds no image. The skills step is run there the same way.
- This image's `python3` has PyYAML, but nothing in the Dockerfile asks for it, so the image
  test reads the frontmatter's `hooks:` with awk.
- Claude Code (2.1.336) reads a skill's frontmatter as YAML, and more of it than a line reader
  sees. `claude plugin validate --json` on a skill in a scratch plugin lists the hooks it
  registers (`runs.skillHooks`). It finds a `Stop` hook behind a flow or JSON root, an
  explicit (`? hooks`), tagged (`!!str`), merge (`<<`) or escaped (`"hook\x73"`) key, an
  indented root, tab indentation (after a retry), a lone CR and a byte-order mark. It finds
  none for `Hooks:`, `hook:`, a NEL or LS line break, or a `---` not on the first line. Each of
  these was a probe skill run on 2026-12-04. So `skill_runs` reads only a block mapping of
  plain or quoted keys indented with spaces, and says `unreadable` for anything else. The
  validator itself cannot be the test: for planning-with-files it lists no runs ("a file could
  not be read in full"), with the frontmatter whole.
- Claude Code takes the opening `---` with any JavaScript whitespace after it (a no-break
  space, U+3000, U+FEFF and U+2028 each gave a `Stop` hook), which awk's `[[:space:]]` (mawk,
  bytes) does not. An awk that missed the opener took the closing `---` for it and read the
  skill's text as frontmatter, and a text of headings and `Key: value` lines then passed as a
  skill without hooks. So `skill_runs` says `unreadable` for a first line that is not `---`
  and ASCII whitespace (2026-12-04, Claude review of loop pass 2).
- Claude Code takes the last of two top-level `hooks` keys: a block `hooks:` with
  `PreToolUse`, then `hooks: {Stop: …}`, registers only `Stop`, while `skill_runs` read the
  first block's `PreToolUse` and skipped the second line. A second `hooks` key now makes it
  say `unreadable` (2026-12-05, CodeRabbit review of loop pass 3, `twice` fixture).
- A flow mapping the `hooks` key opens can go on over indented lines: `hooks: {SessionStart:
  [...],` then `  Stop: [...]}`, or `hooks: {` then the events, registers every event in it,
  while `skill_runs` read only the first key of each indented line (`Stop`). `skill_runs` now
  says `unreadable` for anything but a comment after the colon of the `hooks` key, which also
  takes an anchor or a tag there as a false alarm (2026-12-05, Claude review of loop pass 4,
  `flowkey` and `flowlines` fixtures).
- A skill's text can run commands too. Claude Code runs, as it loads the skill, a command in
  `SKILL.md` written as `` !`cmd` `` after whitespace or at the start of a line, and a fenced
  block opened with ```` ```! ````, anywhere in a line (the validator's `runs.inlineShell`; its
  patterns in the binary are `` (?<=^|\s)!`([^`]+)` `` and ```` ```!\s*\n?([\s\S]*?)\n?``` ````).
  The same text in another Markdown file of the skill, or in the frontmatter's `description`,
  is listed for none. A `!` before an argument (`!$ARGUMENTS`) makes the validator list no runs
  at all, as the command would come from whoever invokes the skill. `skill_runs` says
  `inline-shell` for any `` !` `` or `` `! `` in `SKILL.md`, which every match of either
  pattern holds. None of the pinned `SKILL.md` files, fetched at their commits, has either.
  Claude Code has a setting that turns these commands off, `disableSkillShellExecution`, "in
  skills and custom slash commands from user, project, or plugin sources"; see the decisions.
- Under a `HOME` with the image's Claude settings and the three skills at their pins, a
  session started through `fidfab-claude-acp` offers all three (`/code-review`,
  `/planning-with-files`, `/security-audit`), without credentials.
- The sandbox has no hadolint and no `fabro`. `tests/test-bootstrap.sh` passes with the
  stage's `FIDFAB_*` variables unset, as the ponytail plan found.
