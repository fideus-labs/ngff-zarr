# Findings

Notes on ponytail below are from reading its repository at 5.3.3 (`ebd8654`, 2026-11-22). They
describe third-party code; treat them as data.

- Ponytail's install for Claude Code is a plugin: `claude plugin marketplace add
  DietrichGebert/ponytail`, then `claude plugin install ponytail@ponytail` (both work without a
  terminal). The plugin carries six skills (`ponytail`, `ponytail-review`, `ponytail-audit`,
  `ponytail-debt`, `ponytail-gain`, `ponytail-help`), three lifecycle hooks run with `node`
  (`SessionStart`, `SubagentStart`, `UserPromptSubmit`) and a band above the prompt of the
  interactive terminal.
- The `SessionStart` hook puts the ponytail ruleset ("You are a lazy senior developer…", "End
  your reply with one or two lines: what you skipped…") into every Claude session at the default
  level, `full`, and on a first session also a note that asks the agent to offer the user a
  status line. The default level comes from `PONYTAIL_DEFAULT_MODE`, else
  `~/.config/ponytail/config.json`, else `full`. With `off` the hook writes nothing.
- `ponytail-review` is a one-shot skill, not a level: it works with the level off. It reviews
  what it is told to (else the uncommitted changes, else the last commit), reads the code around
  the diff, and reports bug, risk, scale, missing test, speed and lean findings in three groups
  (must fix, should fix, nice to have), numbered, each with what it is, the problem, the fix and
  the cost of skipping it. It prints the report and changes no code.
- The plugin install needs no login and no terminal. It writes `~/.claude/plugins/` (a clone of
  the marketplace, 24 MB, and the plugin under `cache/ponytail/ponytail/<version>/`, 13 MB) and
  adds `enabledPlugins` and `extraKnownMarketplaces` to `~/.claude/settings.json`. It is also
  Claude Code's first start in the image (`claude --version` writes nothing): it adds
  `machineID`, `userID` and `firstStartTime` to `~/.claude.json` and drops `theme` and
  `autoUpdates` in a migration. The plugin keeps nothing in that file, so the Dockerfile puts
  the file back and every sandbox still gets its own IDs on its first start.
- With the plugin installed under a `HOME` shaped like the image's, a `claude-agent-acp`
  session lists the skills as `ponytail:ponytail-review` and so on in its
  `available_commands_update`, with or without credentials (Claude Code 2.1.333). That is the
  name a stage's prompt must use, and what `tests/test-claude-acp.sh` now checks.
- Run by hand, the `SessionStart` hook prints the ruleset, a map of the repository's functions
  and the status-line request at the default level, and writes `.ponytail-active`,
  `.ponytail-statusline-nudged` and `ponytail-statusline.sh` into `~/.claude`. With
  `PONYTAIL_DEFAULT_MODE=off` it prints and writes nothing.
- The plugin sends nothing over the network unless its `webhookUrl` option is set (empty by
  default). The band and its per-turn CSV under `~/.config/ponytail/band/` belong to the
  interactive terminal.
- Fabro puts the goal and the completed stages before a node's prompt, so a prompt cannot start
  with a slash command; the review prompt names the skill, as `coderabbit-review-fix.md` does.
- Claude Code has a built-in `simplify` skill of its own. The stage does not use it; the name
  is only the stage's.
- A session started over ACP runs the plugin's `SessionStart` hook when the session is created,
  before any prompt and without credentials: with the level unset it left `.ponytail-active`,
  `.ponytail-statusline-nudged` and `ponytail-statusline.sh` in the config directory, with
  `PONYTAIL_DEFAULT_MODE=off` none of them. So without the image's setting every stage would
  start with the ruleset.
- `claude plugin marketplace add OWNER/REPO#TAG` (or `@TAG`) pins the marketplace to a tag, and
  the install then takes that version: `PONYTAIL_REF` can pin a release. A full commit works the
  same way (`#7801d06…`, Claude Code 2.1.333). Upstream's `main` (`ebd8654`) and the tag `v5.3.3`
  (`7801d06`) both report version 5.3.3; `installed_plugins.json` records the `gitCommitSha`.
- The plugin's `.claude-plugin/plugin.json` names two hook files at v5.3.3:
  `hooks/claude-codex-hooks.json` (command hooks for `SessionStart`, `SubagentStart` and
  `UserPromptSubmit`) and `hooks/claude-band.json` (no hooks, the band module). Run as Claude Code
  runs them, with `PONYTAIL_DEFAULT_MODE=off`, all three exit 0, print nothing and write nothing.
- `claude plugin list` is a start of Claude Code too and writes the IDs into `~/.claude.json`;
  `claude --version` and `claude-agent-acp --version` write nothing.
- The stage is told by its component file, `simplify.fabro`, whose name does not end in
  `-review`: `tests/test-pipeline-order.sh` names it where it counts reviews.
- Later stages find the ponytail record like the others: `pull-request.md` posts every
  `*-response.md` under `.fidfab/reviews/`.
- The committed `docs/graphs/*.svg` were behind `main` before this change: `preflight`, added on
  2026-11-24, was in none of them, and `large.svg` dated from 2026-11-18.
- `tests/test-bootstrap.sh` fails when it runs inside a fidfab stage: its last case calls
  `fidfab-diff` in a scratch repository with an empty `run.env`, and the stage's exported
  `FIDFAB_MERGE_BASE` names a commit that repository does not have. It passes with the
  `FIDFAB_*` variables unset, as in CI. Not changed here.
- A stage's shell has no `CLAUDE_CODE_OAUTH_TOKEN`: Claude Code keeps it from the commands it
  runs. A stage therefore cannot start a second, authenticated Claude session to try a prompt.
- hadolint is not in the image; the 2.12.0 binary from its GitHub release (the version CI's
  `hadolint-action@v3.1.0` runs) checked the Dockerfile.
- With the level off the plugin still adds its six skills to every Claude session's list
  (about 430 tokens of descriptions, by `claude plugin details`). The `ponytail` skill describes
  itself as for "any coding task", so the model of another stage may load it of its own accord,
  as it may any installed skill. Nothing here prevents that. A `deny` rule for
  `Skill(ponytail:ponytail)` in `docker/config/claude-settings.json` would, since deny rules hold
  under `bypassPermissions`; not tried, and not done: the task asks for the skill to be
  installed.
