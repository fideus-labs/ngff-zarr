# Progress

## 2026-12-22

- Located every `fable`: eight nodes in six graphs, the wrapper, `tests/test-image.sh`, three
  documents and three rendered graphs (`findings.md`).
- Looked up what the image's Claude Code makes of `opus` (its help and its model list). One
  prompt to the alias from the stage's shell was refused: no credential there (`findings.md`).
- Test first: `tests/test-model-aliases.sh` got the case "claude fable (removed alias)", which
  failed against the unchanged wrapper ("want fail, exit 0").
- Moved the eight nodes to `--model opus` (command, class, label, header comments) and synced
  the component copies. Took the `fable` alias out of `fidfab-claude-acp` and
  `FIDFAB_MODEL_FABLE` out of the variables `tests/test-image.sh` passes on. The case passes.
- README, `docs/workflows.md`, `docs/setup.md` and AGENTS.md name opus; the three graphs were
  edited by hand.
- After the ponytail review: `tests/validate-workflows.sh`, which CI calls, runs
  `tests/test-model-aliases.sh` in place of the bare lint, and the lint fails a Claude node
  without `--model` (case "claude without --model", which failed before the lint changed).
- After the Codex review: the lint takes `opus` alone of a Claude node, so `sonnet`, which the
  wrapper keeps for a direct caller, no longer passes in a workflow (case "claude sonnet (no
  workflow's)", which failed before the lint changed).
- After the Claude review: requests to a stub Messages API showed that a stage ran the adapter's
  own Claude CLI (2.1.353), which took `opus` for `claude-opus-5-5`; the image's `claude`
  (2.1.354) took it for `claude-opus-5-6`. `fidfab-claude-acp` now hands the adapter the image's
  `claude` as `CLAUDE_CODE_EXECUTABLE`, and warns on stderr when `FIDFAB_MODEL_FABLE` is set.
  Test first: the cases "the adapter runs the image's claude" and "FIDFAB_MODEL_FABLE is
  ignored aloud" failed against the unchanged wrapper. `docs/setup.md` says which Claude Code
  resolves the alias and when an image must be built again.
- After the Codex review of the review loop's second pass: the wrapper hands the adapter the
  image's `claude` only where its version is at least the adapter's `minimumClaudeCodeVersion`,
  and warns otherwise. Test first: the cases "one below it leaves the adapter its own",
  "versions compare by number, not text", "a claude of no known version is not run" and "the
  old claude is named aloud" failed against the unchanged wrapper.
- After the Claude review of the second pass: `tests/test-claude-acp.sh` checks in the image
  that a session runs the image's `claude` (a shim first on `PATH` notes the adapter's calls)
  and that the adapter's `package.json`, where the wrapper reads it, names its minimum;
  `acp-smoke.mjs` prints the session's model row. Test first: with the merge base's wrapper
  first on `PATH` the test failed ("the adapter ran its own", `Opus 5.5`). The README says an
  older image runs the stages on an older Opus until it is built again.
- After the Codex review of the third pass: an adapter whose `package.json` names no minimum
  (0.118.1 and older), or one the wrapper cannot read, is held to 2.1.328, not handed any
  `claude`; `tests/test-claude-acp.sh` takes the same floor for such an adapter, and fails only
  where the file is missing or another package's. Test first: "and not 2.1.327", "the floor it
  assumes is named aloud" and "an adapter it cannot read: the same" failed against the
  unchanged wrapper, and the image test failed on adapter 0.118.1 before its handshake.
- After the Claude review of the third pass: `docker/build.sh` passes `claude` a floor of 2.1.354
  where the host's is older or prints no version, so a cached agents' layer with an older
  `claude` is rebuilt, and the README's "until `docker/build.sh` builds it again" holds. Test
  first: "host claude below the image's own floor -> that floor" and "host claude prints no
  version -> the image's own floor" failed against the unchanged `build.sh`.
- After the Claude review of the fourth pass: with a credential, `tests/test-claude-acp.sh`
  prints the model that answered (the adapter's `_meta.quota.model_usage`) and fails where it
  is not the Opus the session's row names (`acp-smoke.mjs --expect-session-model`): a stub API
  that refused Opus 5.6 got its answer from Opus 5.5, and the test had passed. Test first: the
  flag's cases against a fake agent, which run without a credential, failed against the
  unchanged `acp-smoke.mjs`. The two AGENTS.md lines this branch left long are wrapped again.
- After the Codex review of the fifth pass: `acp-smoke.mjs --expect-session-model` takes a row
  with a context size, "Opus 4.6 (1M context)", which a pin such as `claude-opus-4-6[1m]` shows,
  for the version it names; it had failed such a session, "names no model and version", though
  that model answered. Test first: the fake agent's case "Opus 5.6 (1M context)" answered by
  `claude-opus-5-6[1m]` failed against the unchanged `acp-smoke.mjs`; its twin answered by
  `claude-opus-5-5[1m]` still fails.

## Verification

| Check | Result |
|-------|--------|
| `tests/test-model-aliases.sh` | pass, 46 checks (after pass 3's Codex review); before the wrapper changed, the new case failed as it should, and so did the two cases of the Claude review |
| The wrapper, the real adapter and the CLI against a stub Messages API (`ANTHROPIC_BASE_URL` on `127.0.0.1`) | before the Claude review: `claude-opus-5-5`; after: `claude-opus-5-6`, effort `xhigh`, adaptive thinking, the smoke test's token in the answer |
| The wrapper and the real adapter, a client's `session/new` with an MCP server, and a stub `claude` that says 2.1.325 and refuses such a session (pass 2) | before: the adapter's error, the `claude` named "is too old"; after: the session opens on the adapter's own CLI, with the wrapper's warning on stderr; with the image's `claude` 2.1.354 it opens without one |
| `tests/test-claude-acp.sh` (handshake, the repository's wrapper first on `PATH`) | pass: the session offers `ponytail:ponytail-review`, runs the image's `claude` and names `opus (Opus 5.6)`; with the merge base's wrapper it fails, `opus (Opus 5.5)`, and it fails on an adapter without `package.json` two levels above its bin; with a stub `claude` that says 2.1.325 (pass 2's CodeRabbit review) it passes, the adapter running its own CLI, and fails where a wrapper hands that `claude` over all the same; with adapter 0.118.1 (pass 3) it failed before the handshake, "names no minimumClaudeCodeVersion", and now passes on the floor 2.1.328, the session on the image's `claude` (`Opus 5.6`), or with the stub 2.1.325 on the adapter's own (`Opus 5.5`); it fails where no `package.json` is two levels above the bin or one of another package is |
| The wrapper, the real adapter 0.118.1 (no `minimumClaudeCodeVersion`), a `session/new` with an MCP server, and a stub `claude` that says 2.1.325 and refuses `--await-initialize` and `--initialize-fields` (pass 3) | before: `session/new` failed, "needs Claude Code 2.1.326 or newer" (the merge base's wrapper opened it on the adapter's own CLI); after: it opens on the adapter's own CLI with the wrapper's warning, "older than the 2.1.328"; with the image's `claude` 2.1.354 it opens on `Opus 5.6` |
| `tests/test-effort-levels.sh` | pass, 37 agent nodes, every effort as before |
| `scripts/sync-components.sh --check` | pass |
| `tests/validate-workflows.sh` | pass with Fabro 0.451.0-nightly.1: alias check, pipeline order, review loop, logical commits, Fabro version, `workflow.toml`, change summary, and `fabro validate` on the four workflows |
| `tests/test-build.sh` (pass 3's Claude review) | pass; the claude floor's two cases failed before `build.sh` changed |
| `tests/test-pr-steward.sh`, `tests/test-fork-state.sh`, `tests/test-review-wrappers.sh`, `tests/test-build.sh`, `tests/test-setup.sh`, `tests/test-bootstrap.sh`, `tests/test-codex-model.sh` | pass |
| `shellcheck -S warning` on the scripts CI lists, `node --check tests/acp-smoke.mjs` | pass |
| The wrapper with a stub `claude-agent-acp` | `--model opus` gives `ANTHROPIC_MODEL=opus`, with `FIDFAB_MODEL_OPUS` the pinned ID; `--model fable` gives `fable`, with or without `FIDFAB_MODEL_FABLE` |
| No `fable` outside the plan records, the new test case and the three sentences that say it is gone (wrapper, `docs/setup.md`, AGENTS.md) | `grep -rIi fable` |
| `tests/test-claude-acp.sh` with a made-up `ANTHROPIC_API_KEY` and a stub Messages API (pass 4) | the stub answers: pass, `answered by claude-opus-5-6`; it refuses `claude-opus-5-6` (`400`, `CLAUDE_CODE_MAX_RETRIES=0`): fails, "the session shows Opus 5.6, but claude-opus-5-5 answered", where the test before this pass passed; `FIDFAB_MODEL_OPUS=claude-opus-5-5`: pass, row and answer `Opus 5.5` |
| `acp-smoke.mjs --expect-session-model` with `FIDFAB_MODEL_OPUS='claude-opus-4-6[1m]'`, a made-up key and a stub Messages API (pass 5) | row "Opus 4.6 (1M context)", `answered by claude-opus-4-6[1m]`: exit 2 before, "names no model and version"; exit 0 after; the stub refusing the model: the prompt fails (exit 1), no fallback for a pinned ID; unpinned: `opus (Opus 5.6)`, `answered by claude-opus-5-6`, exit 0 |
| A prompt answered by the `opus` alias | not passed: the stage's shell has no Claude credential |
| `docker/build.sh && tests/test-image.sh` | not run: no docker daemon in the sandbox |
