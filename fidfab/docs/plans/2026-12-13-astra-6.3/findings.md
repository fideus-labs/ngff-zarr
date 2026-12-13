# Findings

- The model ID is in two places, as the earlier moves found
  (`docs/plans/2026-12-04-astra/findings.md`): the default of the `astra` alias in
  `docker/rootfs/usr/local/bin/fidfab-codex-acp`, which every workflow stage passes, and
  `model =` in `docker/config/codex-config.toml`, for an interactive `codex` in the sandbox.
  `tests/test-codex-model.sh` expects the ID of both, and `docs/setup.md` names the default.
- The alias and `FIDFAB_MODEL_ASTRA` keep their names: the family is the same, only its
  generation moves. So no `.fabro` file, class, label or graph changes, and nothing is
  rejected or warned about as `luna` and `terra` are.
- `gpt-6.3-astra` is in the model list the image's Codex ships with
  (`codex debug models --bundled`, codex-cli 0.177.4, 2026-12-13): "Our most capable and
  intuitive model", while `gpt-6.2-astra` and `gpt-6-astra` are now "Previous generation".
  Its efforts are `low`, `medium`, `high`, `xhigh`, `max`, `ultra` and `persistent`, so the
  `medium` and `high` of the Codex nodes and the `low` of `tests/test-codex-acp.sh` are valid.
  The context window is 272000 tokens, as that of `gpt-6.2-astra`.
- codex-acp 2.14.1 has no model list of its own (no astra ID anywhere in its package): the ID
  goes to the Codex it runs. That is not the `codex` on `PATH`: without `CODEX_PATH`, which the
  wrapper does not set, codex-acp runs `require.resolve("@openai/codex/bin/codex.js")` from its
  own package, its dependency `"@openai/codex": "^0.177.3"` (below 0.178.0). npm takes that
  from the global `@openai/codex` only where the global one is in the range (as in the image,
  0.177.4); otherwise it nests a second Codex under codex-acp, which the stages run and which
  `codex --version` and `fidfab-doctor` do not show.
- 0.177.3 (on npm 2026-12-11T23:31Z) is the first Codex release that lists `gpt-6.3-astra`:
  the linux-x64 binary of 0.177.1 does not contain the ID, that of 0.177.3 does (both contain
  `gpt-6.2-astra`). codex-acp 2.14.1 is the first whose range asks for it (2.14.0 has
  `^0.176.0`), so a build that installs codex-acp 2.14.1 or newer runs such a Codex. An image
  whose agents' layer is older keeps a Codex that does not list it under the new config:
  `docker/build.sh` rebuilds that layer only when the host's `claude` or `codex` has moved.
  What such a Codex does with the ID was not tried: without a login, `codex exec` stops at "Not
  logged in" before it looks the model up. A signed-in Codex also fetches the server's catalog
  (`models_cache.json`), and for an ID it has no metadata for the 0.177.4 binary carries
  "Model metadata for `…` not found. Defaulting to fallback metadata; this can degrade
  performance and cause issues." So such a Codex may well run the model, only not as its own
  release would. `tests/test-codex-acp.sh` now fails on such an image, without credentials: the
  Codex codex-acp runs must bundle the model of the baked config (`debug models --bundled`,
  the catalog shipped in the binary), and the failure names the build that moves that Codex.
- The wrapper and the config are baked into the image, so the bump takes effect with the next
  `docker/build.sh`. An image built before it keeps `gpt-6.2-astra`, which Codex still lists;
  `FIDFAB_MODEL_ASTRA=gpt-6.3-astra` in `[run.environment.env]` moves such an image without a
  rebuild, where its Codex knows the model.
- No prompt reached the model in this run: the run's Codex login is revoked. A prompt through
  the changed wrapper (`tests/acp-smoke.mjs`, `--model astra --effort low`) ended at
  `session/new` with "Your access token could not be refreshed because your refresh token was
  revoked. Please log out and sign in again. You have been logged out." Codex then deletes
  `auth.json`, which is why only `auth.json.lock` was left in `~/.codex` after the preflight,
  and why the preflight recorded `Codex: down`. It is the credential, not the model: the
  image's unchanged wrapper, on `gpt-6.2-astra`, is refused in the same words. A person renews
  it on the host (`CODEX_HOME=~/.codex-fabro codex logout`, then
  `CODEX_HOME=~/.codex-fabro scripts/setup.sh --replace codex`, `docs/setup.md`): while
  `~/.codex-fabro/auth.json` is there, `step_codex` skips the login and stores that void file
  again, `--replace` or not. A run keeps the secret it started with.
- An API key reaches the model through `tests/acp-smoke.mjs` only inside `auth.json`
  (`{"OPENAI_API_KEY":"…"}`, as `scripts/setup.sh` stores it), not as a bare
  `OPENAI_API_KEY`. Without `auth.json` the wrapper leaves codex-acp's `authMethods` in
  place, `tests/acp-smoke.mjs` goes from `initialize` to `session/new` without `authenticate`,
  and codex-acp 2.14.1 throws `auth_required` ("Authentication required but no default auth
  request provided"). Tried with the repository's wrapper, a fresh `CODEX_HOME` and a fake key
  (2026-12-13): bare, `session/new` failed with "Authentication required"; in `auth.json`,
  `session/new` opened a session and only `session/prompt` failed, for the fake key. The test
  now writes a bare key to `auth.json` in that form, so it sends the prompt as its header and
  `docs/testing.md` say (tried the same way after the change: `session/new` opened a session).
- The sandbox image has no `fabro`, so `tests/validate-workflows.sh` stops at its
  `fabro validate` step after its offline tests passed. The change touches no `.fabro` file
  and no `workflow.toml`, for which AGENTS.md requires that script, so Fabro was not installed
  over the network for it.
