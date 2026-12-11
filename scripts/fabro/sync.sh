#!/usr/bin/env bash
# sync.sh — regenerate .fabro/workflows/ from the fidfab subtree.
#
# Each of the four workflows is fidfab's workflow.fabro, its components as fidfab's own
# script vendors them, and fidfab's workflow.toml with this repository's environment and
# image (docker/build.sh) in place of fidfab's.
#
# Nothing under .fabro/workflows/ is edited by hand: CI runs this and fails on a difference.
# Run it again after
#   git subtree pull --prefix fidfab https://github.com/fideus-labs/fidfab.git main --squash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

# Whatever the sync does not generate goes: a file fidfab has dropped, a workflow added by
# hand. CI then sees the deletion.
rm -rf .fabro/workflows
for workflow in small medium large verify; do
  dir=".fabro/workflows/$workflow"
  mkdir -p "$dir"
  cp "fidfab/$dir/workflow.fabro" "$dir/"
  fidfab/scripts/sync-components.sh "$dir" >/dev/null
  sed -e 's/--environment fidfab/--environment ngff-zarr/' \
    -e 's/^id = "fidfab"$/id = "ngff-zarr"/' \
    -e 's/\[environments\.fidfab/[environments.ngff-zarr/' \
    -e 's/^docker = "fidfab:latest"$/docker = "fidfab:ngff-zarr"/' \
    "fidfab/$dir/workflow.toml" > "$dir/workflow.toml"
  # The rewrite is by text, so a reworded line upstream would pass through unchanged.
  for line in 'id = "ngff-zarr"' '[environments.ngff-zarr.image]' 'docker = "fidfab:ngff-zarr"'; do
    grep -qxF -- "$line" "$dir/workflow.toml" || {
      echo "sync.sh: $dir/workflow.toml lacks the line: $line (fidfab's file has changed: update the sed above)" >&2
      exit 1
    }
  done
done
echo "synced .fabro/workflows/ from fidfab/"
