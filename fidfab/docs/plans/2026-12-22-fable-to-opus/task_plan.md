# Task plan: run the Fable stages on Opus

## Goal

Every Claude stage of fidfab that ran on the `fable` alias (planning, the roadmap, the
implementation, the ponytail review and the Claude review) runs on `opus`, as the other Claude
stages already do. The owner's reason: Opus 5.6 beats Fable 5.2 on many benchmarks. No
workflow names `fable` afterward, and the lint keeps it that way.

## Current Phase

All phases complete; one acceptance criterion is open (an answer from the model). After the
Claude review the wrapper hands the adapter the image's `claude`: the adapter's own CLI took
`opus` for Opus 5.5 (`findings.md`).

## Next Step

For a person, after `docker/build.sh` (the wrapper is baked into the image, and only an image
with this branch's wrapper runs the image's `claude` in the stages), with the login the runs
use: see which model the alias is in the image.

```bash
docker run --rm -e CLAUDE_CODE_OAUTH_TOKEN fidfab:latest \
  claude -p 'Reply with ok' --model opus --output-format json | jq '.modelUsage | keys'
```

If that is not Opus 5.6 (an account or a Claude Code that takes `opus` for another), pin the
ID with `FIDFAB_MODEL_OPUS` in `[run.environment.env]` (`docs/setup.md`). The graphs need no
rebuild. `CLAUDE_CODE_OAUTH_TOKEN=… tests/test-image.sh fidfab:latest claude-acp` asks the same
through the wrapper and the adapter, as a stage does, and fails when another Opus answers than
the session shows.

## Phases

### Phase 1: Study
**Status:** complete

Find every use of `fable`: nodes, classes, labels, the wrapper, tests, documentation and the
rendered graphs. Find out what the image's Claude Code makes of the `opus` alias.

### Phase 2: Implement
**Status:** complete

Move the nodes to `--model opus` (command, class, label, comments), sync the component
copies, take the `fable` alias out of `fidfab-claude-acp`, and bring the tests, the
documentation and the graphs along.

### Phase 3: Verify
**Status:** complete

Run the checks AGENTS.md requires for a change to a `.fabro` file and to a `fidfab-*-acp`
wrapper. All ran and pass (`progress.md`); the image test did not run, for want of a docker
daemon.

## Acceptance criteria

- [x] No agent node passes `--model fable`: the nodes `plan` and `revise` of
      `plan-with-files.fabro`, `review` of `simplify.fabro` and of `claude-review.fabro`,
      `implement` of `small` and `medium`, and `draft`, `revise` and `address` of `large` pass
      `--model opus`, at the effort they had, with `opus` in class and label.
- [x] `tests/check-model-aliases.sh` rejects a node that names `fable`, and
      `tests/test-model-aliases.sh` has a case for it.
- [x] `fidfab-claude-acp` has no `fable` alias and resolves nothing with `FIDFAB_MODEL_FABLE`,
      which it reports as ignored on stderr; it still passes `--model fable` on to Claude Code,
      like any name it has no alias for (`tests/test-model-aliases.sh` runs the wrapper with a
      stub adapter).
- [x] A stage on `--model opus` asks for `claude-opus-5-6` in this image: the wrapper hands the
      adapter the image's `claude` (2.1.354) as `CLAUDE_CODE_EXECUTABLE`, not the adapter's own
      2.1.353, which asked for `claude-opus-5-5`. Seen in the requests to a stub Messages API,
      through the wrapper, the real adapter and the CLI (`findings.md`);
      `tests/test-model-aliases.sh` holds the variable, `tests/test-claude-acp.sh` (handshake)
      passes with it.
- [x] README, `docs/workflows.md`, `docs/setup.md` and `docs/graphs/*.svg` name opus where
      they named fable, and AGENTS.md says why the lint rejects `fable`. Earlier plan records
      keep theirs.
- [x] `scripts/sync-components.sh --check`, `tests/test-effort-levels.sh`,
      `tests/test-model-aliases.sh`, `tests/test-logical-commits.sh`,
      `tests/test-pipeline-order.sh`, `tests/test-pr-summary.sh`, `tests/test-pr-steward.sh`,
      `tests/test-fork-state.sh`, `shellcheck -S warning` and `tests/validate-workflows.sh`
      pass, or the plan says which did not run and why. All pass.
- [ ] The `opus` alias answers as Opus 5.6 on the run's account.
      Not met: no prompt could be sent from the stage (no credential in its shell). The
      request names `claude-opus-5-6` (above), but a CLI that gets an error for a model goes on
      to an older Opus (`findings.md`), so only an answer shows the account's; the next step is
      the check for a person, and `tests/test-claude-acp.sh` with a credential fails on such an
      answer (seen with a stub API).

Not run: `docker/build.sh && tests/test-image.sh`. The sandbox has the docker CLI but no
daemon.

## Decisions Made

| Decision | Rationale |
|----------|-----------|
| Pass the alias `opus`, not the ID of Opus 5.6 | Workflows name aliases only (`tests/check-model-aliases.sh`), and the other Claude stages already pass `opus`. Claude Code resolves it to its latest Opus, so the stages follow the next Opus as they followed this one; `FIDFAB_MODEL_OPUS` holds them at one ID. |
| Take the `fable` alias out of the wrapper | The wrapper's `case "$model"` block is the list of names the lint lets a workflow use. Without `fable` in it, a node that names `fable` fails `tests/check-model-aliases.sh`, as one that names `luna` does: the switch is held by a check that exists. The cost: a `FIDFAB_MODEL_FABLE` pin no longer holds anything. |
| The lint takes `opus` alone of a Claude node, and the wrapper keeps `sonnet` | The alias block alone let a node on `sonnet` pass, which would run Sonnet under an opus label (Codex review). No workflow names `sonnet`, but a direct caller of the wrapper may, and `FIDFAB_MODEL_SONNET` pins it for one; the lint narrows what the workflows take instead. |
| No exit 64 for `--model fable`, unlike `luna` and `terra` in `fidfab-codex-acp` | `fable` is still a name Claude Code knows, so passing it on runs what it says. And the wrapper is in the image while the graphs are in the checkout: an older checkout on a newer image would fail at its first Claude stage. A `FIDFAB_MODEL_FABLE` it is given gets a warning on stderr, as `FIDFAB_MODEL_LUNA` does there (Claude review): the pin no longer holds anything. |
| The wrapper hands the adapter the image's `claude` (`CLAUDE_CODE_EXECUTABLE`, unless the caller set it) | The alias is only as new as the CLI that resolves it, and the adapter's own lagged: its 2.1.353 took `opus` for Opus 5.5, the image's 2.1.354 for Opus 5.6 (Claude review, `findings.md`). `build.sh` holds the image's `claude` at the host's version or newer and has no hold on the adapter's, and the doctor, the image tests and the ponytail install already speak of the image's. The adapter supports the variable and takes any CLI from 2.1.327 on, which its `package.json` names (`minimumClaudeCodeVersion`): an older `claude` (an image built with an old `CLAUDE_CODE_VERSION`) fails every session, so the wrapper leaves the adapter its own then, and warns (Codex review, pass 2). An adapter that names no minimum (0.118.1 and older) or whose `package.json` it cannot read is held to 2.1.328, the highest floor those adapters give in their READMEs (Codex review, pass 3). Pinning `FIDFAB_MODEL_OPUS` in the four `workflow.toml` instead would hold the stages at 5.6 after the next Opus, against the first decision, and hand an ID to a CLI that does not know it. |
| `docker/build.sh` gives `claude` a floor of its own, 2.1.354 | The wrapper hands over whatever `claude` the image has from 2.1.327 on, and a cached agents' layer keeps an older one where the host's `claude` has not moved past it or is missing, so a rebuild left the stages on an older Opus without a failure (Claude review, pass 3). A floor in the build rebuilds that layer once and names the version the goal needs where it is used; npm still installs `latest`. The image test does not assert the model's name, which would fail at the next Opus. |
| Keep the effort of every node | The levels follow the role word of the class (`tests/test-effort-levels.sh`), not the model, and the task does not ask for another. |

## Errors Encountered

| Error | Attempt | Resolution |
|-------|---------|------------|
| `claude -p` with `ANTHROPIC_MODEL=opus` from the stage's shell: "Not logged in" | 1 | Not worked around: Claude Code keeps `CLAUDE_CODE_OAUTH_TOKEN` out of the commands a session runs. Which model the alias answers as is read from Claude Code's own help and model list (`findings.md`). |
