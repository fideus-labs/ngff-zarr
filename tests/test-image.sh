#!/usr/bin/env bash
# test-image.sh — run the fidfab image test suite from the host.
#
# Usage: tests/test-image.sh [image] [test...]
#   tests/test-image.sh                      # all tests against fidfab:latest
#   tests/test-image.sh fidfab:latest tools  # one test
#
# Credentials are passed through from the host environment when present so the
# authenticated variants of the tests run:
#   CLAUDE_CODE_OAUTH_TOKEN / ANTHROPIC_API_KEY, CODEX_AUTH_JSON_B64 /
#   OPENAI_API_KEY, CODERABBIT_API_KEY / CODERABBIT_REGION.
# UBUNTU_VERSION is passed through too, so an image built with that override
# is checked against the release it was built from.
# An nvidia image runs under Docker's nvidia runtime when the host has one and nvidia-smi
# lists a GPU, as a sandbox does where that runtime is the default, and test-tools.sh is told
# to expect a GPU (FIDFAB_EXPECT_GPU): it then fails unless torch reaches one. Without a GPU
# the runtime cannot create the container of an image that asks for one, so such a host tests
# the image on the CPU, under Docker's default runtime; where that default is nvidia, the run
# fails as the image's sandboxes do on that host (docs/setup.md step 4, "NVIDIA GPU").
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
image="${1:-fidfab:latest}"; shift || true
tests=("$@"); [[ ${#tests[@]} -eq 0 ]] && tests=(tools coderabbit claude-acp codex-acp)

envs=()
for v in UBUNTU_VERSION CLAUDE_CODE_OAUTH_TOKEN ANTHROPIC_API_KEY CODEX_AUTH_JSON_B64 OPENAI_API_KEY CODERABBIT_API_KEY CODERABBIT_REGION FIDFAB_MODEL_OPUS FIDFAB_MODEL_FABLE FIDFAB_MODEL_ASTRA; do
  [[ -n "${!v:-}" ]] && envs+=(-e "$v")
done

runtime=()
if docker image inspect -f '{{.Config.Env}}' "$image" | grep -q 'FIDFAB_TARGET=nvidia' \
  && nvidia-smi -L >/dev/null 2>&1 \
  && docker info -f '{{range $name, $_ := .Runtimes}}{{$name}} {{end}}' | tr ' ' '\n' | grep -qx nvidia; then
  runtime=(--runtime nvidia -e FIDFAB_EXPECT_GPU=1)
fi

status=0
for t in "${tests[@]}"; do
  echo "=== $t ($image)"
  if docker run --rm "${runtime[@]}" "${envs[@]}" -v "$here:/fidfab-tests:ro" -w /tmp "$image" bash "/fidfab-tests/test-$t.sh"; then
    echo "=== $t: PASS"
  else
    echo "=== $t: FAIL"; status=1
  fi
done
exit $status
