#!/usr/bin/env bash
# validate-workflows.sh — offline validation of every fidfab workflow with `fabro validate`,
# plus the model alias, pipeline order, review loop, history rewrite, Fabro pin,
# workflow.toml drift and change summary checks and a check that the vendored component
# copies are in sync.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$HOME/.fabro/bin:$PATH"

# Model aliases first: offline, so it reports even where fabro is not installed. The test, not
# the bare lint: it runs the lint on this repository last, and its cases of the lint and of
# fidfab-claude-acp's resolution reach CI only through this script.
"$here/tests/test-model-aliases.sh" | { grep -v '^ok ' || true; }   # its failures and its last line
# Offline as well: the verification pipeline runs its stages in one order, the review loop
# reviews again only after a pass that changed the code and five times at most, and the
# history rewrite follows the PR steward in every workflow.
"$here/tests/test-pipeline-order.sh"
"$here/tests/test-review-loop.sh"
"$here/tests/test-logical-commits.sh"
# And the script that installs the Fabro release CI is pinned to, and moves the pin.
"$here/tests/test-fabro-version.sh"
# And the workflow.toml files, which are one text but for each workflow's name, description
# and plans_dir: the checks below read a few of their settings, this one compares all of them.
"$here/tests/test-workflow-toml.sh"
# And the change summary of a pull request: its helper against throwaway repositories and a
# stub of gh, and its place in the graphs. Here, since CI calls this script and a run cannot
# push a change to CI's own workflow files.
"$here/tests/test-pr-summary.sh" | { grep -v '^ok ' || true; }   # its failures and its last line
# A failed stage must end the run, not hand on to the next stage (Fabro's default).
for wf in "$here"/.fabro/workflows/*/workflow.fabro; do
  grep -qE '^ *graph \[.*on_failure="exit"' "$wf" || { echo "$wf: graph [...] lacks on_failure=\"exit\"" >&2; exit 1; }
done
# bootstrap is every workflow's first stage: it writes .fidfab/run.env before any helper reads it, so a
# new run never restores the .fidfab/ of the run its branch came from, whether or not Fabro makes a
# checkpoint for the start node.
for wf in "$here"/.fabro/workflows/*/workflow.fabro; do
  grep -qE '^ *start -> bootstrap( |$)' "$wf" || { echo "$wf: the first stage is not bootstrap" >&2; exit 1; }
done
# .fidfab/ is noted with each checkpoint, so that a fork finds it again.
# Each hook entry is read whole: a stage_complete and a stage_failed hook, each a blocking
# `fidfab-state save`. [run.checkpoint] exclude_globs keeps Fabro's hook context files out, and
# must not name .fidfab: an ignored path in it fails the checkpoint's git add.
python3 - "$here"/.fabro/workflows/*/workflow.toml <<'PY' || exit 1
import sys, tomllib
bad = []
for path in sys.argv[1:]:
    run = tomllib.load(open(path, "rb")).get("run", {})
    saves = {h.get("event") for h in run.get("hooks", [])
             if str(h.get("script", "")).startswith("fidfab-state save") and h.get("blocking") is True}
    globs = run.get("checkpoint", {}).get("exclude_globs", [])
    if not {"stage_complete", "stage_failed"} <= saves:
        bad.append(f"{path}: lacks a blocking `fidfab-state save` hook on {sorted({'stage_complete', 'stage_failed'} - saves)}")
    if ".fabro-hook-context-*.json" not in globs or any(".fidfab" in g for g in globs):
        bad.append(f"{path}: [run.checkpoint] exclude_globs must hold .fabro-hook-context-*.json and never .fidfab")
print("\n".join(bad), file=sys.stderr)
sys.exit(1 if bad else 0)
PY
command -v fabro >/dev/null || { echo "fabro not installed: curl -fsSL https://fabro.sh/install.sh | sh"; exit 1; }
"$here/scripts/sync-components.sh" --check
status=0
for wf in "$here"/.fabro/workflows/*/workflow.toml; do
  echo "=== $wf"
  fabro validate --no-upgrade-check "$wf" || status=1
done
exit $status
