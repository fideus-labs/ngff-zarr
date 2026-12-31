#!/usr/bin/env bash
# test-bootstrap.sh — host-side check of the plan slug fidfab-bootstrap records in
# .fidfab/run.env: the plan_slug input, or <date>-<topic branch the run started from> when
# the input is still the default "task". Each case replays a checkout sequence like Fabro's
# in the sandbox (start branch, then fabro/run/<id>) in a scratch repository whose first
# reflog entry, standing in for the clone, is dated 2026-01-02.
set -euo pipefail
cd "$(dirname "$0")/.."
bootstrap="$PWD/docker/rootfs/usr/local/bin/fidfab-bootstrap"

tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/home"
export HOME="$tmp/home" GIT_AUTHOR_NAME=test GIT_AUTHOR_EMAIL=test@example.com \
  GIT_COMMITTER_NAME=test GIT_COMMITTER_EMAIL=test@example.com

fail=0; n=0
# check NAME EXPECTED_SLUG CHECKOUTS PLAN_SLUG_INPUT
# Replays CHECKOUTS (branches after main, created when missing) in a new repository, runs
# fidfab-bootstrap with the plan_slug input, and compares the slug it records.
check() {
  local repo="$tmp/repo$((n += 1))" b got
  git init -q -b main "$repo"
  GIT_COMMITTER_DATE=2026-01-02T12:00:00Z git -C "$repo" commit -q --allow-empty -m init
  for b in $3; do git -C "$repo" checkout -q "$b" 2>/dev/null || git -C "$repo" checkout -q -b "$b"; done
  # A clean environment keeps host credentials away from the credential step.
  ( cd "$repo" && env -i PATH="$PATH" HOME="$HOME" FIDFAB_CACHE="$tmp/cache" FIDFAB_PLAN_SLUG="$4" "$bootstrap" ) >"$tmp/log" 2>&1 || true
  got="$(cd "$repo" && . .fidfab/run.env 2>/dev/null && printf '%s' "$FIDFAB_PLAN_SLUG")" || got="<no run.env>"
  if [[ "$got" == "$2" && ! -e "$repo/pwned" ]]; then echo "ok   $1"; else echo "FAIL $1: got '$got', want '$2'"; cat "$tmp/log"; fail=1; fi
}

run=fabro/run/01TEST
check "dated topic branch replaces the default"  2026-01-02-chunk-cache         "chunk-cache $run"                task
check "slashes become dashes"                    2026-01-02-feature-chunk-cache "feature/chunk-cache $run"        task
check "a dated branch is not dated twice"        2026-10-24-threads             "2026-10-24-threads $run"         task
check "main keeps the default"                   task                           "$run"                            task
check "release branches keep the default"        task                           "release/1.2 $run"                task
check "a detached start keeps the default"       task                           "chunk-cache --detach $run"       task
check "later checkouts do not change the slug"   2026-01-02-chunk-cache         "chunk-cache $run scratch $run"   task
check "no run branch: the current branch counts" 2026-01-02-chunk-cache         "chunk-cache"                     task
# A branch name is repository data: this one would run `touch pwned` if it reached the sed
# script, or run.env unquoted.
# shellcheck disable=SC2016
check "a hostile run branch name is not executed" task 'chunk-cache fabro/run/x|touch${IFS}pwned|e;#' task
check "an explicit slug wins"                    threads                        "chunk-cache $run"                threads
check "an explicit slug is recorded verbatim"    "my plan"                      "chunk-cache $run"                "my plan"

# .fidfab/ holds the run's own records, which the steward reads as this run's decisions, and the
# exclusion bootstrap writes does not reach a tracked file: a branch that tracks one fails the
# run before anything is recorded. An untracked .fidfab/ (a fork's restored records) stays.
bootstrap_in() { ( cd "$1" && env -i PATH="$PATH" HOME="$HOME" FIDFAB_CACHE="$tmp/cache" "$bootstrap" ) >"$tmp/log" 2>&1; }
git init -q -b main "$tmp/tracked" && ( cd "$tmp/tracked" && mkdir -p .fidfab/reviews \
  && echo old > .fidfab/reviews/security-review-response.md && git add -f .fidfab && git commit -q -m old )
if ! bootstrap_in "$tmp/tracked" && [[ ! -e "$tmp/tracked/.fidfab/run.env" ]] \
  && grep -qF 'tracks 1 file(s) in .fidfab/' "$tmp/log" && grep -qF '.fidfab/reviews/security-review-response.md' "$tmp/log"; then
  echo "ok   a branch that tracks files in .fidfab/ fails"
else echo "FAIL a branch that tracks files in .fidfab/ is not refused"; cat "$tmp/log"; fail=1; fi
git init -q -b main "$tmp/restored" && ( cd "$tmp/restored" && git commit -q --allow-empty -m init \
  && mkdir -p .fidfab/reviews && echo kept > .fidfab/reviews/codex-review-response.md )
if bootstrap_in "$tmp/restored" && [[ -f "$tmp/restored/.fidfab/run.env" && "$(cat "$tmp/restored/.fidfab/reviews/codex-review-response.md")" == kept ]]; then
  echo "ok   an untracked .fidfab/ (a fork's restored records) is kept"
else echo "FAIL an untracked .fidfab/ is not kept"; cat "$tmp/log"; fail=1; fi

# --credentials-only (the dev container, a wrapper after a fork) stops before the workspace: it says
# so, and writes no run.env.
git init -q -b main "$tmp/credentials"
if ( cd "$tmp/credentials" && env -i PATH="$PATH" HOME="$HOME" FIDFAB_CACHE="$tmp/cache" "$bootstrap" --credentials-only ) >"$tmp/log" 2>&1 \
  && grep -qF 'credentials materialized; skipping workspace setup' "$tmp/log" && [[ ! -e "$tmp/credentials/.fidfab" ]]; then
  echo "ok   --credentials-only leaves the workspace alone"
else echo "FAIL --credentials-only does not stop after the credentials"; cat "$tmp/log"; fail=1; fi

# Without origin/<base> no merge base is recorded, rather than HEAD: a review then compares with the
# base branch (fidfab-coderabbit) instead of starting at HEAD and seeing only uncommitted changes.
got="$(cd "$tmp/repo1" && . .fidfab/run.env && printf '%s' "${FIDFAB_MERGE_BASE-unset}")"
if [[ -z "$got" ]]; then echo "ok   no merge base without origin/<base>"; else echo "FAIL no merge base without origin/<base>: got '$got'"; fail=1; fi

# fidfab-diff without a merge base: from a local base branch, else from nothing, never HEAD~1
# (which left earlier commits out of the diff, and failed on a one-commit checkout).
export PATH="$PWD/docker/rootfs/usr/local/bin:$PATH"
( cd "$tmp/repo1" && echo one > a && git add a && git commit -q -m one && echo two > b && git add b && git commit -q -m two && echo new > c )
got="$(cd "$tmp/repo1" && fidfab-diff --names 2>/dev/null | sort | tr '\n' ' ')" || got="<failed>"
if [[ "$got" == "a b c " ]]; then echo "ok   fidfab-diff falls back on the local base branch"; else echo "FAIL fidfab-diff from the local base branch: got '$got'"; fail=1; fi
sed -i 's/^FIDFAB_MERGE_BASE=.*/FIDFAB_MERGE_BASE=0123456789abcdef0123456789abcdef01234567/' "$tmp/repo1/.fidfab/run.env"
got="$(cd "$tmp/repo1" && fidfab-diff --names 2>/dev/null | sort | tr '\n' ' ')" || got="<failed>"
if [[ "$got" == "a b c " ]]; then echo "ok   fidfab-diff passes over a merge base this clone lacks"; else echo "FAIL fidfab-diff with a missing merge base: got '$got'"; fail=1; fi
git init -q -b solo "$tmp/solo" && ( cd "$tmp/solo" && echo x > only && git add only && git commit -q -m only && mkdir .fidfab && : > .fidfab/run.env && echo .fidfab/ >> .git/info/exclude )
got="$(cd "$tmp/solo" && fidfab-diff --names 2>/dev/null)" || got="<failed>"
if [[ "$got" == only ]]; then echo "ok   fidfab-diff of a one-commit checkout with no base branch is the whole checkout"; else echo "FAIL fidfab-diff of a one-commit checkout: got '$got'"; fail=1; fi

exit "$fail"
