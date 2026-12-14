# Task plan: bump the Codex model to gpt-6.3-astra

## Goal

Every Codex stage in fidfab (preflight probe, review, roadmap critique, personal-data decision)
runs on `gpt-6.3-astra` instead of `gpt-6.2-astra`: the default the `astra` alias of
`fidfab-codex-acp` resolves to, the baked Codex config, the test and the documentation. The
alias and its override variable keep their names.

## Current Phase

All phases complete; one acceptance criterion is open (the prompt on the real Codex).

## Next Step

For a person: renew the Codex login Fabro holds, logging out of the void copy first, else
setup stores it again (`CODEX_HOME=~/.codex-fabro codex logout`, then
`CODEX_HOME=~/.codex-fabro scripts/setup.sh --replace codex`), rebuild the image with a Codex
that bundles the model and test it with that login, and so see `gpt-6.3-astra` answer:

```bash
CODEX_VERSION='>=0.177.3' docker/build.sh
CODEX_AUTH_JSON_B64="$(base64 -w0 ~/.codex-fabro/auth.json)" tests/test-image.sh
```

Setup stores the login in Fabro's vault, not in the shell, and `tests/test-image.sh` passes on
only the credentials the shell has. Without `CODEX_AUTH_JSON_B64` or `OPENAI_API_KEY` there,
`test-codex-acp.sh` checks the handshake alone ("no credentials; handshake only") and passes;
with either it sends a prompt to the `astra` alias. The variable is a copy of
Fabro's login, and a renewal in the test's container voids the stored copy as any renewal does
(`docs/setup.md`); the renewed tokens go with the container. Nothing outside the container
shows whether Codex renewed there, so after a test with the login, renew Fabro's login once
more before the next run, with the same two commands:

```bash
CODEX_HOME=~/.codex-fabro codex logout
CODEX_HOME=~/.codex-fabro scripts/setup.sh --replace codex
```

Else the next run's Codex stages may be refused, and preflight hands the independent review to
Gemini. An API key sends the prompt without that risk and needs no renewal after it: with
`OPENAI_API_KEY` exported and no `CODEX_AUTH_JSON_B64`, run `tests/test-image.sh` as it is.
The test writes the key to `auth.json` in the form setup stores, since the smoke test sends no
`authenticate` and codex-acp refuses `session/new` to a bare key without it (`findings.md`).

The new login does not move the agents' layer: without `CODEX_VERSION`, a host
`codex` that has not moved since a build before 2026-12-11 leaves the cached Codex, which does
not list the model, and `test-codex-acp.sh` fails on it. The rerun layer installs codex-acp's
`latest` as well, whose dependency is then 0.177.3 or newer (`findings.md`).

## Phases

### Phase 1: Study
**Status:** complete

Find every `gpt-6.2-astra` reference and check that the installed Codex knows `gpt-6.3-astra`
and the efforts the nodes pass.

### Phase 2: Implement
**Status:** complete

Change the default ID in `fidfab-codex-acp` and `docker/config/codex-config.toml`, the IDs
`tests/test-codex-model.sh` expects and the default `docs/setup.md` names.

### Phase 3: Verify
**Status:** complete

Run the checks AGENTS.md requires for a change to the wrapper and the Codex config, and ask the
real Codex for the new model through the wrapper. The checks ran and pass; the prompt was sent
and refused for the run's credential, which nothing in the sandbox can renew (`findings.md`).

## Acceptance criteria

- [x] `fidfab-codex-acp --model astra` (and no `--model`) resolves to `gpt-6.3-astra`;
      `FIDFAB_MODEL_ASTRA` still overrides it.
- [x] `docker/config/codex-config.toml` defaults to `gpt-6.3-astra`.
- [x] No `gpt-6.2-astra` remains outside the earlier plan records and this plan.
- [x] `tests/test-codex-model.sh` expects the new ID and passes; it fails against the wrapper
      and config of the image, built before the change.
- [x] `docs/setup.md` names the new default.
- [x] `tests/test-codex-model.sh`, `tests/test-review-wrappers.sh`,
      `tests/test-model-aliases.sh`, `tests/test-fork-state.sh`, `tests/test-effort-levels.sh`,
      `scripts/sync-components.sh --check`, `shellcheck -S warning` and
      `node --check tests/acp-smoke.mjs` pass.
- [x] The installed Codex lists `gpt-6.3-astra` with the efforts the nodes pass
      (`codex debug models --bundled`, codex-cli 0.177.4).
- [x] An image whose Codex does not bundle the model of its config fails
      `tests/test-codex-acp.sh` without credentials (the Codex codex-acp runs is checked), and
      the failure names the build that moves that Codex.
- [ ] The real Codex answers a prompt on `gpt-6.3-astra` through the changed wrapper.
      Not met: Codex refused the run's login before any prompt ("your refresh token was
      revoked"), with the image's unchanged wrapper on `gpt-6.2-astra` as well, so the refusal
      says nothing about the model. See the next step.

Not run in full: `tests/validate-workflows.sh`. Its offline tests pass; its `fabro validate`
step needs `fabro`, which the sandbox does not have, and which AGENTS.md asks for after a
change to a `.fabro` file or a `workflow.toml`, neither of which this change touches.

Not run: `docker/build.sh && tests/test-image.sh`. The sandbox has the docker CLI but no
daemon.

## Decisions Made

| Decision | Rationale |
|----------|-----------|
| Keep the alias `astra` and `FIDFAB_MODEL_ASTRA` | The model family is the same, only its generation moves, so no workflow, class or label changes and nothing is renamed or rejected. |
| Check the model in `tests/test-codex-acp.sh`, not a floor of 0.177.3 in `docker/build.sh` | The check holds for the next bump as well, and it checks the Codex the stages run, codex-acp's dependency, which can differ from the global `codex` a floor pins; `debug models` is a debug command, so it may need care when Codex moves. |
| Fail on a model the Codex does not bundle, with or without credentials | `--bundled` is an offline stand-in for "Codex can run it": a signed-in Codex also fetches the server's catalog, and runs an ID it has no metadata for on fallback metadata, which it warns "can degrade performance and cause issues" (string in the 0.177.4 binary). A prompt need not fail on that (not tried: no login), so it cannot decide instead. The cost: a model the server offers before a Codex release bundles it fails the image test, so the next bump waits for such a release. |
| Do not install `fabro` over the network | The run of 2026-12-04 did, for a change to `.fabro` files. This one changes none, so nothing AGENTS.md requires needs it. |

## Errors Encountered

| Error | Attempt | Resolution |
|-------|---------|------------|
| `tests/acp-smoke.mjs` through the changed wrapper exits 1 at `session/new`: "Your access token could not be refreshed because your refresh token was revoked" | 1 | None in the sandbox. The image's unchanged wrapper is refused in the same words, so it is the credential; left to a person (next step). |
| `tests/validate-workflows.sh` exits 1: "fabro not installed" | 1 | Left as it is: the steps before it pass and the change needs no `fabro validate` (see the decision above). |
