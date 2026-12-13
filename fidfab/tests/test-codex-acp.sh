#!/usr/bin/env bash
# Verify the Codex ACP adapter inside the fidfab image.
#
# Without credentials only the protocol handshake is checked. With
# CODEX_AUTH_JSON_B64 (materialised by fidfab-bootstrap) or OPENAI_API_KEY (written to
# auth.json below) a one-line prompt is sent to the configured "astra" alias and the answer checked.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "[codex-acp] adapter: $(command -v codex-acp) ($(codex-acp --version 2>/dev/null || echo '?'))"
echo "[codex-acp] codex:   $(codex --version 2>/dev/null | head -1)"
export CODEX_HOME="${CODEX_HOME:-$HOME/.codex}"

# Alias resolution and the baked config default, checked offline against the installed
# wrapper and config (CI runs the same test against the repository files).
# The Dockerfile bakes docker/config/codex-config.toml at /root/.codex/config.toml; check that
# file even when CODEX_HOME points elsewhere (CODEX_HOME is only used for auth.json below).
"$here/test-codex-model.sh" "$(command -v fidfab-codex-acp)" /root/.codex/config.toml
# That model must be one the Codex the stages run bundles. Without CODEX_PATH, which the wrapper
# does not set, codex-acp runs its own dependency @openai/codex, resolved from its package:
# npm takes it from the global package only where that is in codex-acp's range, and nests
# another otherwise, which `codex --version` does not show. A cached agents' layer keeps an
# older Codex under a newer config (docker/build.sh rebuilds the layer only when the host's
# agents move), and without credentials nothing else here would say so.
# `--bundled` is the catalog shipped in the binary, read offline. A signed-in Codex also fetches
# the server's, and runs an ID it has no metadata for on fallback metadata, which it warns "can
# degrade performance and cause issues"; a prompt need not show that. So bump the model once
# a Codex release bundles it: before, this fails even where the server offers it.
model="$(sed -n 's/^model[[:space:]]*=[[:space:]]*"\([^"]*\)".*/\1/p' /root/.codex/config.toml | head -n1)"
codex_js="$(node -e 'console.log(require("node:module").createRequire(process.argv[1]).resolve("@openai/codex/bin/codex.js"))' \
  "$(readlink -f "$(command -v codex-acp)")")"
# A Codex that cannot start fails here too; under pipefail that would end the test unexplained.
codex_js_version="$(node "$codex_js" --version 2>/dev/null | tail -n1)" || codex_js_version='?'
# `debug models` is a debug command a newer Codex may rename: say so rather than blame the model.
# Its stderr carries a warning on success too, so it is shown only when the list fails.
err="$(mktemp)"; trap 'rm -f "$err"' EXIT
if ! models="$(node "$codex_js" debug models --bundled 2>"$err")" \
  || ! jq -e '.models | type == "array"' >/dev/null 2>&1 <<<"$models"; then
  cat "$err" >&2
  echo "[codex-acp] FAIL could not list the models of $codex_js ($codex_js_version)" >&2
  exit 1
fi
if ! jq -e --arg m "$model" 'any(.models[]; .slug == $m)' >/dev/null <<<"$models"; then
  # A plain build keeps a cached agents' layer (docs/setup.md); a nested Codex moves only with codex-acp.
  if [[ "$codex_js" == "$(readlink -f "$(command -v codex)")" ]]; then
    fix="CODEX_VERSION='>=<a release that bundles it>' docker/build.sh"
  else
    fix="CODEX_ACP_VERSION=<a release whose @openai/codex range takes a Codex that bundles it> docker/build.sh (this Codex is codex-acp's own, not the global codex)"
  fi
  echo "[codex-acp] FAIL the Codex codex-acp runs ($codex_js, $codex_js_version) does not bundle the model '$model': $fix" >&2
  exit 1
fi
echo "[codex-acp] model: $model, bundled by $codex_js"
if [[ -n "${CODEX_AUTH_JSON_B64:-}" && ! -f "$CODEX_HOME/auth.json" ]]; then
  mkdir -p "$CODEX_HOME"; umask 077; printf '%s' "$CODEX_AUTH_JSON_B64" | base64 -d > "$CODEX_HOME/auth.json"
fi
# acp-smoke.mjs does not authenticate as Fabro does for a bare key, and codex-acp refuses
# session/new without it: the key goes into auth.json, in the form scripts/setup.sh stores.
if [[ -n "${OPENAI_API_KEY:-}" && ! -f "$CODEX_HOME/auth.json" ]]; then
  mkdir -p "$CODEX_HOME"; umask 077; jq -n '{OPENAI_API_KEY: env.OPENAI_API_KEY}' > "$CODEX_HOME/auth.json"
fi
if [[ ! -f "$CODEX_HOME/auth.json" ]]; then
  echo "[codex-acp] no credentials; handshake only"
  node "$here/acp-smoke.mjs" --handshake-only --timeout 60 -- fidfab-codex-acp --model astra
else
  node "$here/acp-smoke.mjs" --timeout 240 -- fidfab-codex-acp --model astra --effort low
fi
echo "[codex-acp] OK"
