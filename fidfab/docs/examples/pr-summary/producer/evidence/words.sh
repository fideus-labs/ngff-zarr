#!/bin/sh
# words.sh — an evidence producer for the change summary (docs/pr-summary.md): how much text
# the Markdown files under a directory hold, in the checkout it is started in.
#
# A producer measures the commit it is started in and writes $FIDFAB_EVIDENCE_OUT/evidence.json.
# What it prints is kept out of every report. Its conditions are the same at both commits:
# the helper records which commit each run measured, and sets no two runs side by side whose
# conditions, data set or inputs differ.
set -eu
dir="${FIDFAB_EVIDENCE_PARAM_DIR:-docs}"
[ -d "$dir" ] || { echo "words.sh: $dir is no directory of this commit" >&2; exit 1; }
files="$(find "$dir" -type f -name '*.md' | wc -l)"
words="$(find "$dir" -type f -name '*.md' -exec cat {} + | wc -w)"
# jq writes the object, so that a directory's name with a quote or a line break in it is
# still a JSON string.
jq -n --arg dir "$dir" --argjson files "$((files))" --argjson words "$((words))" \
  '{metrics: [{name: "Markdown files", value: $files, unit: "files"},
              {name: "Markdown words", value: $words, unit: "words"}],
    conditions: "every *.md under \($dir), counted with wc -w",
    dataset: $dir}' > "$FIDFAB_EVIDENCE_OUT/evidence.json"
