# Progress

## 2026-12-13

- Located the `gpt-6.2-astra` references: the wrapper (usage comment and alias default), the
  Codex config, eight in `tests/test-codex-model.sh` and one in `docs/setup.md`. The earlier
  plan records keep theirs.
- Checked the new ID against the installed Codex's bundled model list (`findings.md`).
- Changed the test first: 8 of its 25 checks failed against the unchanged wrapper and config.
  Then changed the wrapper, the config and `docs/setup.md`: all 25 pass.
- Tried one prompt on the real Codex through the changed wrapper: refused, the run's Codex
  login is revoked (`findings.md`).
- Review loop, pass 2 (Claude review): an image whose agents' layer was cached before Codex
  0.177.3 would put the new ID over a Codex that does not list it, and nothing that runs
  without credentials said so. `tests/test-codex-acp.sh` now checks that the Codex codex-acp
  runs (its own dependency, resolved as codex-acp resolves it) lists the model of the baked
  config. `findings.md` names 0.177.3 as the first release and codex-acp's dependency as the
  Codex the stages run.
- Review loop, pass 2 (CodeRabbit): the next step rebuilt the image with a bare
  `docker/build.sh`, which keeps a cached agents' layer while the host's `codex` has not
  moved; it now sets `CODEX_VERSION='>=0.177.3'`.
- Review loop, pass 3 (Codex review, by Gemini): the next step's `tests/test-image.sh` would
  have passed without a prompt, since setup stores the login in Fabro's vault and the test
  passes on only the host shell's credentials. It now passes the renewed login
  (`CODEX_AUTH_JSON_B64` from `~/.codex-fabro/auth.json`), or an API key, explicitly.
- Review loop, pass 3 (Claude review): a bare `OPENAI_API_KEY` sends no prompt (refused at
  `session/new`), so the next step puts an API key into `CODEX_AUTH_JSON_B64` as `auth.json`
  (`findings.md`). The model check of `tests/test-codex-acp.sh` reads `model` as
  `test-codex-model.sh` accepts it, and a Codex whose `debug models` fails now gets "could not
  list the models", with Codex's own error, not "does not list the model".
- Review loop, pass 3 (CodeRabbit): a test with Fabro's login may renew that copy in the test's
  container (`docker run --rm`), voiding the vault's; the next step now renews Fabro's login
  once more after such a test, and says the API-key form needs no renewal.
- Review loop, pass 4 (Codex review, by Gemini): no findings. Checking it, a nested Codex
  that cannot start at all still ended `tests/test-codex-acp.sh` without a word: its
  `--version`, under `pipefail`, ended the test before "could not list the models". The
  version now reads `?` there, and the test says why it fails.
- Review loop, pass 4 (Claude review): the model check reads the catalog the binary bundles,
  not all Codex can run (a signed-in Codex fetches the server's and runs an unknown ID on
  fallback metadata), so its comment and message now say "bundle", and the plan records why
  it stays a hard failure. The failure names the build that moves the Codex it checked:
  `CODEX_VERSION='>=…'` for the global one, `CODEX_ACP_VERSION` for one nested under
  codex-acp. A bare `OPENAI_API_KEY` failed the test at `session/new`; the test now writes it
  to `auth.json` in the form setup stores, so it sends the prompt `docs/testing.md` promises.

## Verification

| Check | Result |
|-------|--------|
| `tests/test-codex-model.sh` (repository wrapper and config) | pass, 25 checks; against the image's wrapper and config, built before the change, 8 fail as they should |
| `tests/test-review-wrappers.sh` | pass, 43 checks |
| `tests/test-model-aliases.sh` | pass, 21 checks |
| `tests/test-fork-state.sh` | pass |
| `tests/test-effort-levels.sh` | pass, 35 agent nodes |
| `scripts/sync-components.sh --check` | pass |
| `shellcheck -S warning` on the scripts CI lists | pass |
| `node --check tests/acp-smoke.mjs` | pass |
| `tests/validate-workflows.sh` | its offline tests pass (alias check, pipeline order, review loop, logical commits, Fabro version, `workflow.toml`); stops at "fabro not installed" before `fabro validate`, which this change does not need (`findings.md`) |
| `tests/acp-smoke.mjs` through the repository wrapper, `--model astra --effort low`, real credentials | not passed: Codex refused the run's login (refresh token revoked) before any prompt |
| `tests/test-codex-acp.sh` with the repository's wrapper and config in the image's places, no credentials | pass: `gpt-6.3-astra` is listed by `/usr/lib/node_modules/@openai/codex/bin/codex.js` (0.177.4), then the handshake; with a stub Codex 0.177.1 nested under a stub codex-acp it fails and names that Codex, with one that lists the model it passes the check; after the pass-3 Claude review, `model="…"` with a trailing comment passes as well, and a nested Codex without `debug models` or with no model list fails with "could not list the models" (and Codex's own error); after pass 4, so does one that cannot start (`--version` fails too), with the version `?`; after the pass-4 Claude review, a Codex that does not bundle the model names `CODEX_VERSION` when it is the global `codex` and `CODEX_ACP_VERSION` when it is nested, and a placeholder bare `OPENAI_API_KEY` is written to `auth.json` (mode 600) and gets past `session/new`, failing only at `session/prompt` for the placeholder |
| `docker/build.sh && tests/test-image.sh` | not run: no docker daemon in the sandbox |
