# Findings

- Fable ran eight agent nodes, all through the `fable` alias of `fidfab-claude-acp`: `plan` and
  `revise` of `plan-with-files.fabro`, the `review` of `simplify.fabro` and of
  `claude-review.fabro`, `implement` of `small` and `medium`, and `draft`, `revise` and
  `address` of `large`. Beside them the name stood in the wrapper (alias and
  `FIDFAB_MODEL_FABLE`), in the variables `tests/test-image.sh` passes on, in README,
  `docs/workflows.md`, `docs/setup.md` and in three rendered graphs. No prompt names a model,
  and no `workflow.toml` pins one.
- The nodes pass an alias, never an ID (`tests/check-model-aliases.sh`), so "Opus 5.6" is what
  Claude Code makes of `opus`. The image's `claude` is 2.1.354 (read on 2026-12-22): its
  `--help` calls an alias "the latest model", and the newest Opus in its model list is
  `claude-opus-5-6`, "Claude Opus 5.6" (strings of the binary; there is no later Opus in it).
- But that `claude` is not the one a stage ran (found after the Claude review). `claude-agent-acp`
  0.119.0 runs the CLI of its own SDK (`@anthropic-ai/claude-agent-sdk` 0.3.353, pinned by the
  adapter) unless `CLAUDE_CODE_EXECUTABLE` names one, and that CLI is 2.1.353, which has no
  `claude-opus-5-6` in it. Sent to a stub Messages API on `127.0.0.1` (`ANTHROPIC_BASE_URL`, a
  made-up key, nothing leaves the sandbox), `--model opus` through the wrapper, the adapter and
  that CLI asked for `claude-opus-5-5`; with `CLAUDE_CODE_EXECUTABLE=/usr/bin/claude`, for
  `claude-opus-5-6`, at effort `xhigh` and with adaptive thinking both times, and both sessions
  ended `end_turn` with the smoke test's token. This very stage, a node on `--model opus`, ran as
  Opus 5.5. `docker/build.sh` holds only the image's `claude` at the host's version; the
  adapter's CLI moves only when a newer adapter pins a newer SDK. So the wrapper now hands the
  adapter the image's `claude` (the adapter takes any from 2.1.327 on), and a session through
  it still offers the ponytail review skill (`tests/test-claude-acp.sh`, handshake).
- The adapter names that floor in its `package.json` (`minimumClaudeCodeVersion`), and an older
  `CLAUDE_CODE_EXECUTABLE` fails `session/new` (Codex review, pass 2). `build.sh` takes a
  `CLAUDE_CODE_VERSION` by hand, so an image can hold such a `claude`, which before this branch
  the adapter never ran. Seen with the real adapter and a stub `claude` that says 2.1.325 and
  refuses a session's MCP servers over stdin, as the adapter documents for that version: the
  adapter's own error, "too old … Update it to 2.1.327 or newer, or unset
  CLAUDE_CODE_EXECUTABLE". So the wrapper hands over only a `claude` at that minimum or above.
- Only 0.119.0 names that floor in its `package.json`. 0.114.0 to 0.118.1 send a session over
  stdin all the same (`--await-initialize`, and `--initialize-fields=settings`) and give their
  floor only in the README and the error's text: 2.1.328 up to 0.117.1, 2.1.327 in 0.118.x
  (`npm pack` of each, 2026-12-22). Up to 0.113.0 a CLI that `CLAUDE_CODE_EXECUTABLE` names gets
  its settings in flags. With the real 0.118.1, a `session/new` with an MCP server and a stub
  `claude` that says 2.1.325 and refuses those two options failed through the wrapper, which then
  took any `claude` from such an adapter (Codex review, pass 3); with the image's 2.1.354 it
  opened on Opus 5.6. So the wrapper holds an adapter that names no floor, or whose
  `package.json` it cannot read, to 2.1.328, the highest of them.
- On an error answer (the stub's `400`) both CLIs went on down their Opus list, `claude-opus-5-6`
  to `claude-opus-5-5` to `claude-opus-5`, so an account that refused Opus 5.6 would get an older
  one without a failed stage. Not tried with the real API.
- The adapter says which model answered: its `session/prompt` response carries Claude Code's
  `modelUsage` as `_meta.quota.model_usage` (`turnQuotaMeta` in `dist/v1/acp-agent.js` of
  0.119.0). With a stub that refused `claude-opus-5-6` (`400`) and answered `claude-opus-5-5`,
  the image's `claude` sent a `model_fallback` message ("Switched to Opus 5.5 because Opus 5.6
  returned an error that could not be retried", trigger `last_resort`), which the adapter only
  logs on stderr ("Unexpected case"), and the turn ended `end_turn` with the smoke test's token
  and `model_usage` `claude-opus-5-5`, while the session's row said "Opus 5.6" (Claude review,
  pass 4). `tests/test-claude-acp.sh` passed so; with a credential it now fails there.
- A pin with a context size gets a row with it: `FIDFAB_MODEL_OPUS='claude-opus-4-6[1m]'` shows
  `opus` as "Opus 4.6 (1M context)" (adapter 0.119.0, whose `session-model.js` keeps such a
  suffix, `DISPLAY_CONTEXT_SUFFIX_PATTERN`), and `model_usage` names `claude-opus-4-6[1m]`. The
  pin `claude-opus-5-6[1m]` matches the CLI's own `opus` and shows "Opus 5.6" (Codex review,
  pass 5). A pinned ID that the API refuses has no fallback: the prompt fails.
- Not seen: an answer from the model. A stage's shell has no Claude credential (Claude Code
  keeps `CLAUDE_CODE_OAUTH_TOKEN` from the commands a session runs), so `claude -p` with
  `ANTHROPIC_MODEL=opus` says "Not logged in". Whether the alias is Opus 5.6 for the run's
  account is therefore open; the plan's next step has the command for a person.
- An image whose agents' layer is older has an older Claude Code, whose `opus` is an older Opus
  (2.1.353 against 2.1.354, above). `docker/build.sh` rebuilt that layer only when the host's
  `claude` had moved: on a host whose `claude` had not, or that has none, a build reused a
  cached layer and kept the older one (Claude review, pass 3). So `build.sh` now passes a floor
  of 2.1.354 for `claude` where the host's is older or prints no version, which reruns such a
  layer once. `FIDFAB_MODEL_OPUS` in `[run.environment.env]` holds the stages at one ID either
  way.
- The graphs and the image move apart safely. New graphs on an older image: `opus` is an alias
  of every wrapper so far. Older graphs on a new image: `--model fable` is no alias, so it
  goes to Claude Code as it is, which still runs Fable; only a `FIDFAB_MODEL_FABLE` pin is
  lost (tried with a stub adapter: `ANTHROPIC_MODEL=fable`, with and without the pin), and the
  wrapper says so on stderr, as `fidfab-codex-acp` does for `FIDFAB_MODEL_LUNA` (Claude review).
- What the switch changes beyond the name:
  - The ponytail review and the Claude review were Fable reviewing what Fable wrote, with
    Opus verifying. All three are now one model, in separate sessions. The reviews from
    elsewhere stay: Codex (Gemini in its place) and CodeRabbit.
  - Every Claude stage now draws on the subscription's allowance for Opus; how the
    subscription meters the two models was not looked up. The preflight's `claude` node asks
    `opus`, so it now probes the one model the Claude stages run on (a Fable limit was not
    probed before).
  - The efforts stay: `xhigh`, `high` and `medium` are levels of Claude Code's `--effort`
    whatever the model, and Opus nodes already ran at all three.
- Not checked: the benchmarks. The repository measures no model; the reason is the owner's.
- `docs/graphs/{small,medium,large}.svg` were edited by hand (class and label of five nodes),
  as the moves to terra and astra did: `scripts/render-graphs.sh` needs a Fabro server with a
  ready LLM provider. The boxes keep the width drawn for the longer label.
- The sandbox has no `fabro`. AGENTS.md wants `tests/validate-workflows.sh` after a change to a
  `.fabro` file, so the pinned release was installed with `scripts/fabro-version.sh install`
  (0.451.0-nightly.1, checksum as `.github/fabro-version` names it).
- `fidfab-claude-acp --help` printed `set -euo pipefail` as its last line (its `sed -n '2,15p'`
  reached one line past the header), before this change too. The header grew by two lines after
  the Claude review and by one more after the Codex review of the review loop's second pass,
  and the range now ends at its last line (`2,18p`, "stdio, which Fabro drives.").
