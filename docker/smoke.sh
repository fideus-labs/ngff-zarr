#!/usr/bin/env bash
# smoke.sh — check that fidfab:ngff-zarr holds what docker/Dockerfile bakes into it.
#
#   docker/smoke.sh [image]     # default: fidfab:ngff-zarr
#
# On the host it runs itself in the image as a Fabro sandbox has it, with a volume at
# /workspace, and without a network: whatever passes came from the image.
set -euo pipefail

if [[ -z "${FIDFAB_HOME:-}" ]]; then # the image sets it, so this is the host
  exec docker run --rm --network none --mount type=volume,dst=/workspace \
    -v "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/smoke.sh:/smoke.sh:ro" \
    "${1:-fidfab:ngff-zarr}" bash /smoke.sh
fi

step() { printf '=== %s\n' "$*"; }
# baked <directory> <environment> <modules>: `pixi run --as-is`, which installs nothing,
# runs the Python of the image's environment, and that has the modules.
baked() {
  local exe
  exe="$(cd "$1" && pixi run --as-is -e "$2" python -c "import sys, $3; print(sys.executable)")"
  [[ "$exe" == "$FIDFAB_CACHE"/pixi-envs/* ]] || { echo "not a baked environment: $exe" >&2; exit 1; }
}

step "/workspace is empty; Node is 25 or newer, for the Pyodide tests"
[[ -z "$(ls -A /workspace)" ]]
(($(node -p 'process.versions.node.split(".")[0]') >= 25))

step "a checkout at /workspace finds its pixi environments installed"
git clone --quiet "$FIDFAB_REPO" /workspace
cd /workspace
baked py test "ngff_zarr, itk, zarr"
baked mcp dev ngff_zarr_mcp
(cd ts && pixi run --as-is node --version)

step "the prek hooks run from their cache"
pixi run --as-is --manifest-path py/pyproject.toml -e lint \
  prek run --files AGENTS.md py/ngff_zarr/__init__.py

step "npm ci reads npm's cache"
(cd ts && npm ci --offline --loglevel=error >/dev/null)
npm --prefix py/test/pyodide ci --offline --loglevel=error >/dev/null

step "the browsers of the Playwright that ts/package-lock.json names are installed"
google-chrome --version
(cd ts && npx playwright install --dry-run) | sed -n 's/^ *Install location: *//p' |
  while read -r dir; do
    [[ -d "$dir" ]] || { echo "missing: $dir" >&2; exit 1; }
  done

echo "=== OK"
