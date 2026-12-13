# Findings

- The Codex model is chosen in two places, as it was for the move from luna to terra: the
  alias in `docker/rootfs/usr/local/bin/fidfab-codex-acp` (what every workflow stage passes)
  and the `model =` default in `docker/config/codex-config.toml` (an interactive `codex` in the
  sandbox).
- Astra model ID: `gpt-6.2-astra`. The model list of the installed Codex (codex-cli 0.174.0,
  `~/.codex/models_cache.json` fetched on 2026-12-04) has two astra models: `gpt-6.2-astra`
  ("Our most capable model for complex coding and professional work") and `gpt-6-astra`
  ("Previous generation model ..."). There is no `gpt-6.1-astra`. The task names no generation,
  so the current one is the default; pin another with `FIDFAB_MODEL_ASTRA` in
  `[run.environment.env]`.
- Both astra models list the efforts `low` to `ultra`, so the `medium` and `high` the Codex
  nodes pass are valid. Astra's context window in that list is 272000 tokens, terra's 500000.
- The ChatGPT login of this sandbox may use the model: a prompt through the changed wrapper
  (`--model astra --effort low`) was answered, and the session Codex recorded names
  `gpt-6.2-astra` (2026-12-04).
- An image built before this change must be rebuilt with it. Its wrapper has no `astra` alias
  and hands the name to Codex as a model ID. Codex then does not fail the prompt: the turn
  ends normally with the text "The 'astra' model is not supported when using Codex with a
  ChatGPT account" (the image's wrapper with `--model astra`, same day). The preflight's probe
  then leaves no marker, `fidfab-walls answered codex` records Codex as down, and Gemini does
  the independent reviews of the whole run in its place, without a failed stage to show for it.
- The alias and the override variable were renamed, as luna's were: `--model terra` exits 64
  and `FIDFAB_MODEL_TERRA` is ignored with a warning. Nothing in the repository set the
  variable; `tests/test-image.sh` forwarded it and now forwards `FIDFAB_MODEL_ASTRA`.
- The rejection of the former aliases stays an `if` in a loop, not a second
  `case "$model" in` block: `tests/check-model-aliases.sh` reads every such block of a wrapper
  as its list of aliases, so a `case` there would make `luna` and `terra` valid in workflows.
- `docs/graphs/large.svg` was edited by hand (the class and the label of the critique node).
  `scripts/render-graphs.sh` needs a Fabro server with a ready LLM provider, which the sandbox
  does not have. Both names have five letters, so the node's geometry still fits; render it
  again when convenient.
- The sandbox image has no `fabro`. `tests/validate-workflows.sh` ran to its end after
  installing it into `~/.fabro/bin` the way CI does (the installer gives the stable 0.254.0;
  `fabro upgrade --prerelease` gives the 0.423.0-nightly.0 the workflows are written for).
