#!/usr/bin/env bash
# test-logical-commits.sh — offline check of the history rewrite stage (logical-commits).
#
# Policy: every workflow that imports the PR steward hands over to the logical-commits
# component and to nothing else, so no pull request keeps its per-stage checkpoint history.
# The stage is Claude opus at medium effort, gets no earlier stage output in its preamble
# (fidelity="truncate"), and its prompt keeps the commands that make the rewrite safe.
# The run_complete hook in the workflow.toml of each of these workflows then takes the
# checkpoints of the stages after the rewrite off the pushed branch (fidfab-history-tree trim).
# Every way through the component takes the steward-in-progress label off the pull request,
# which the steward's first stage put on (fidfab-pr-label; tests/test-pr-steward.sh has the
# helper and that stage).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$here"

component=components/logical-commits.fabro
prompt=components/prompts/logical-commits.md

# AWK_UNCOMMENT: uncomment cuts a // comment off a line (a // inside a quoted string stays),
# like tests/test-effort-levels.sh.
AWK_UNCOMMENT='
  function uncomment(s,    i, c, q) {
    for (i = 1; i <= length(s); i++) {
      c = substr(s, i, 1)
      if (q && c == "\\") i++
      else if (c == "\"") q = !q
      else if (!q && c == "/" && substr(s, i + 1, 1) == "/") return substr(s, 1, i - 1)
    }
    return s
  }
'

# strip_comments <file>: the file without // comments, for attribute checks on code only.
strip_comments() { awk "$AWK_UNCOMMENT"' { print uncomment($0) }' "$1"; }

# check_wiring <dot files...>: prints "seen <file>" for every file that imports the steward
# and a "FAIL: ..." line for every steward placeholder whose only successor is not a
# logical-commits placeholder, for every logical-commits placeholder that leads nowhere or
# back to a steward, for every statement that names either component but is not an import
# the scanner reads, and for every edge outside quotes it does not read (a quoted node id),
# so a layout it does not understand fails instead of passing.
# feed() reads DOT statements: one ends at ";" or at the end of a line, but not inside a
# quoted string or an attribute list (both carry over to the next line) and not after a
# trailing "->". // comments are dropped.
# shortcut: no /* */ comments, and an edge chain continued by a line that starts with "->"
# loses its link (the check then fails, it does not pass); handle both if a workflow uses them.
check_wiring() {
  awk '
    function trim(s) { gsub(/^[[:space:]]+|[[:space:]]+$/, "", s); return s }
    function feed(s,    i, c) {
      for (i = 1; i <= length(s); i++) {
        c = substr(s, i, 1)
        if (inq) {
          if (c == "\\") { buf = buf c substr(s, i + 1, 1); i++; continue }
          if (c == "\"") inq = 0
        } else if (c == "\"") inq = 1
        else if (c == "/" && substr(s, i + 1, 1) == "/") break
        else if (c == "[") depth++
        else if (c == "]") depth--
        else if (c == ";" && depth <= 0) { flush(); continue }
        buf = buf c
      }
      if (inq || depth > 0 || buf ~ /->[[:space:]]*$/) buf = buf " "
      else flush()
    }
    function flush() { if (buf ~ /[^[:space:]]/) statement(buf); buf = ""; depth = 0; inq = 0 }
    function finish(   s, r, n, next_ids, i) {
      for (s in stewards) {
        print "seen " file
        n = split(trim(succ[s]), next_ids, " ")
        if (n != 1 || !(next_ids[1] in rewrites))
          print "FAIL: " file ": " s " (pr-steward) must lead to logical-commits only, not to: " (n ? trim(succ[s]) : "nothing")
      }
      for (r in rewrites) {
        n = split(trim(succ[r]), next_ids, " ")
        if (!n) print "FAIL: " file ": " r " (logical-commits) leads nowhere"
        for (i = 1; i <= n; i++)
          if (next_ids[i] in stewards) print "FAIL: " file ": " r " (logical-commits) leads back to " next_ids[i]
      }
      split("", stewards); split("", rewrites); split("", succ)
    }
    function statement(st,    path, id, chain, n, ids, i, imported, bare) {
      imported = ""
      if (st ~ /^[[:space:]]*[A-Za-z_][A-Za-z0-9_]*[[:space:]]*\[/ && match(st, /import[[:space:]]*=[[:space:]]*"[^"]*"/)) {
        path = substr(st, RSTART, RLENGTH); sub(/^[^"]*"/, "", path); sub(/"$/, "", path)
        id = st; sub(/[[:space:]]*\[.*$/, "", id); id = trim(id)
        if (path ~ /(^|\/)pr-steward\.fabro$/) { stewards[id] = 1; imported = "pr-steward" }
        if (path ~ /(^|\/)logical-commits\.fabro$/) { rewrites[id] = 1; imported = "logical-commits" }
      } else if (st ~ /^[[:space:]]*[A-Za-z_][A-Za-z0-9_.]*[[:space:]]*->/) {
        chain = st; sub(/[[:space:]]*\[.*$/, "", chain)
        n = split(chain, ids, /[[:space:]]*->[[:space:]]*/)
        for (i = 1; i <= n; i++)
          if (trim(ids[i]) !~ /^[A-Za-z_][A-Za-z0-9_.]*$/) {  # a {group}, "quoted" id or port
            st = trim(st); gsub(/[[:space:]]+/, " ", st); print "FAIL: " file ": an edge the scanner cannot read: " st
            return
          }
        for (i = 1; i < n; i++) succ[trim(ids[i])] = succ[trim(ids[i])] " " trim(ids[i + 1])
      } else {
        bare = st; gsub(/"([^"\\]|\\.)*"/, "", bare)
        if (bare ~ /->/) { st = trim(st); gsub(/[[:space:]]+/, " ", st); print "FAIL: " file ": an edge the scanner cannot read: " st }
      }
      if ((st ~ /pr-steward\.fabro/ && imported != "pr-steward") || (st ~ /logical-commits\.fabro/ && imported != "logical-commits")) {
        st = trim(st); gsub(/[[:space:]]+/, " ", st)
        print "FAIL: " file ": not an import the scanner reads: " st
      }
    }
    FNR == 1 { if (file != "") { flush(); finish() }; file = FILENAME }
    { feed($0) }
    END { if (file != "") { flush(); finish() } }
  ' "$@"
}

# Self-test of the scanner on fixtures with the cases it must tell apart.
fix="$(mktemp -d)"; trap 'rm -rf "$fix"' EXIT
fixture() { printf 'digraph T {\n%s\n}\n' "$2" > "$fix/$1.fabro"; }
fixture ok '  steward [import="components/pr-steward.fabro"]
  history [import = "components/logical-commits.fabro"]
  ship -> steward -> history -> done  // steward -> done
  done -> exit'
fixture missing '  steward [import="components/pr-steward.fabro"]
  ship -> steward -> done'
fixture extra '  steward [import="components/pr-steward.fabro"]
  history [import="components/logical-commits.fabro"]
  steward -> history
  steward -> done [label="skip"]'
fixture before '  steward [import="components/pr-steward.fabro"]
  history [import="components/logical-commits.fabro"]
  ship -> history -> steward -> done'
fixture dangling '  s [import="vendor/fidfab/components/pr-steward.fabro"]
  ship -> s'
fixture none '  // steward [import="components/pr-steward.fabro"]
  ship [import="components/commit-and-pr.fabro"]
  ship -> done'
fixture deadend '  steward [import="components/pr-steward.fabro"]
  history [import="components/logical-commits.fabro"]
  ship -> steward -> history'
fixture oneline '  steward [import="components/pr-steward.fabro"]; history [import="components/logical-commits.fabro"]
  steward -> history [label="a;b"]; steward -> done
  history -> done'
fixture commented '  steward [shape=diamond] // import="components/pr-steward.fabro"
  real [import="components/pr-steward.fabro"]
  history [import="components/logical-commits.fabro"]
  real -> done  // real -> history
  history -> real'
# Node statements wrapped over lines, the layout the workflows use for agent nodes.
fixture wrapped '  steward [label="Steward",
           import="components/pr-steward.fabro"]
  history [label="History";
           import="components/logical-commits.fabro"]
  ship -> steward ->
    history -> done'
fixture wrappedbad '  steward [label="x",
           import="components/pr-steward.fabro"]
  history [import="components/logical-commits.fabro"]
  ship -> steward -> done
  history -> done'
fixture multiline '  steward [label="two
  lines // not a comment", import="components/pr-steward.fabro"]
  history [import="components/logical-commits.fabro"]
  steward -> history -> done'
fixture unread '  steward
    [import="components/pr-steward.fabro"]
  ship -> steward -> done'
fixture quoted '  steward [import="components/pr-steward.fabro"]
  history [import="components/logical-commits.fabro", label="steward -> history"]
  steward -> history -> done
  "steward" -> done'
fixture grouped '  steward [import="components/pr-steward.fabro"]
  history [import="components/logical-commits.fabro"]
  steward -> history -> done
  history -> {steward}'
got="$(cd "$fix" && check_wiring ok.fabro missing.fabro extra.fabro before.fabro dangling.fabro none.fabro \
  deadend.fabro oneline.fabro commented.fabro wrapped.fabro wrappedbad.fabro multiline.fabro unread.fabro \
  quoted.fabro grouped.fabro)"
want="seen ok.fabro
seen missing.fabro
FAIL: missing.fabro: steward (pr-steward) must lead to logical-commits only, not to: done
seen extra.fabro
FAIL: extra.fabro: steward (pr-steward) must lead to logical-commits only, not to: history done
FAIL: extra.fabro: history (logical-commits) leads nowhere
seen before.fabro
FAIL: before.fabro: steward (pr-steward) must lead to logical-commits only, not to: done
FAIL: before.fabro: history (logical-commits) leads back to steward
seen dangling.fabro
FAIL: dangling.fabro: s (pr-steward) must lead to logical-commits only, not to: nothing
seen deadend.fabro
FAIL: deadend.fabro: history (logical-commits) leads nowhere
seen oneline.fabro
FAIL: oneline.fabro: steward (pr-steward) must lead to logical-commits only, not to: history done
seen commented.fabro
FAIL: commented.fabro: real (pr-steward) must lead to logical-commits only, not to: done
FAIL: commented.fabro: history (logical-commits) leads back to real
seen wrapped.fabro
seen wrappedbad.fabro
FAIL: wrappedbad.fabro: steward (pr-steward) must lead to logical-commits only, not to: done
seen multiline.fabro
FAIL: unread.fabro: not an import the scanner reads: [import=\"components/pr-steward.fabro\"]
FAIL: quoted.fabro: an edge the scanner cannot read: \"steward\" -> done
seen quoted.fabro
FAIL: grouped.fabro: an edge the scanner cannot read: history -> {steward}
seen grouped.fabro"
[[ "$got" == "$want" ]] || { echo "FAIL: scanner self-test; got:" >&2; echo "$got" >&2; exit 1; }

# has_trim_hook <workflow.toml>: one [[run.hooks]] table sets event "run_complete", script
# "fidfab-history-tree trim" and blocking true. Each table becomes one line of its settings
# ("key = value;"), with comment lines and trailing comments dropped, so the three settings
# must be live ones of the same hook, and each must be a whole key.
# shortcut: no multi-line strings or arrays in a hook table; a "#" after a space inside a
# string cuts it short (the check then fails, it does not pass).
has_trim_hook() {
  awk '/^[[:space:]]*\[/ { if (on) print ""; on = /^[[:space:]]*\[\[[[:space:]]*run\.hooks[[:space:]]*\]\]/; next }
       on && !/^[[:space:]]*(#|$)/ {
         sub(/[[:space:]]+#.*$/, ""); sub(/^[[:space:]]+/, ""); gsub(/[[:space:]]+/, " "); printf "%s;", $0
       }
       END { if (on) print "" }' "$1" |
    grep -E '(^|;)event = "run_complete";' | grep -E '(^|;)script = "fidfab-history-tree trim";' |
    grep -qE '(^|;)blocking = true;'
}
# check_hooks <workflow.fabro...>: a "FAIL: ..." line for every workflow whose workflow.toml
# lacks the hook.
check_hooks() {
  local f
  for f in "$@"; do
    f="$(dirname "$f")/workflow.toml"
    has_trim_hook "$f" 2>/dev/null || echo "FAIL: $f lacks the blocking run_complete hook fidfab-history-tree trim"
  done
}
# Self-test on fixtures: the layout the workflows use passes, and so does the hook among other
# tables; a setting commented out, a key that only ends in the name, settings split over two
# hooks or put in another table, and a missing workflow.toml fail.
toml() { mkdir -p "$fix/hooks/$1"; printf '%s\n' "$2" > "$fix/hooks/$1/workflow.toml"; }
toml ok '[run.clone]
enabled = true

# Fabro checkpoints the stages after the rewrite.
[[run.hooks]]
id       = "fidfab-trim-checkpoints"
event    = "run_complete"
script   = "fidfab-history-tree trim"
blocking = true  # the push must be through before the sandbox goes'
toml among '[[run.hooks]]
event = "stage_complete"
script = "true"

  [[run.hooks]]  # indented, as TOML allows
  event = "run_complete"
  script = "fidfab-history-tree trim"
  blocking = true

[run.environment.env]
blocking = false'
toml offblocking '[[run.hooks]]
event = "run_complete"
script = "fidfab-history-tree trim"
# blocking = true
blocking = false'
toml offscript '[[run.hooks]]
event = "run_complete"
  # script = "fidfab-history-tree trim"
script = "true"
blocking = true'
toml suffix '[[run.hooks]]
event = "run_complete"
script = "fidfab-history-tree trim"
nonblocking = true'
toml suffixevent '[[run.hooks]]
on_event = "run_complete"
event = "stage_complete"
script = "fidfab-history-tree trim"
blocking = true'
toml suffixscript '[[run.hooks]]
event = "run_complete"
prescript = "fidfab-history-tree trim"
script = "true"
blocking = true'
toml split '[[run.hooks]]
event = "run_complete"
script = "fidfab-history-tree trim"
  [[run.hooks]]
event = "stage_complete"
blocking = true'
toml othertable '[[run.hooks]]
event = "run_complete"
script = "fidfab-history-tree trim"
[run.hooks.options]
blocking = true'
mkdir -p "$fix/hooks/missing"
got="$(cd "$fix/hooks" && check_hooks ok/workflow.fabro among/workflow.fabro offblocking/workflow.fabro \
  offscript/workflow.fabro suffix/workflow.fabro suffixevent/workflow.fabro \
  suffixscript/workflow.fabro split/workflow.fabro othertable/workflow.fabro \
  missing/workflow.fabro)"
want="FAIL: offblocking/workflow.toml lacks the blocking run_complete hook fidfab-history-tree trim
FAIL: offscript/workflow.toml lacks the blocking run_complete hook fidfab-history-tree trim
FAIL: suffix/workflow.toml lacks the blocking run_complete hook fidfab-history-tree trim
FAIL: suffixevent/workflow.toml lacks the blocking run_complete hook fidfab-history-tree trim
FAIL: suffixscript/workflow.toml lacks the blocking run_complete hook fidfab-history-tree trim
FAIL: split/workflow.toml lacks the blocking run_complete hook fidfab-history-tree trim
FAIL: othertable/workflow.toml lacks the blocking run_complete hook fidfab-history-tree trim
FAIL: missing/workflow.toml lacks the blocking run_complete hook fidfab-history-tree trim"
[[ "$got" == "$want" ]] || { echo "FAIL: hook check self-test; got:" >&2; echo "$got" >&2; exit 1; }

# check_workflows <workflow.fabro...>: check_wiring, then check_hooks on every workflow it saw
# import the steward. The stages after the rewrite are checkpointed and pushed too, and
# workflow.toml is per workflow, so each one that imports the steward carries the hook.
check_workflows() {
  local line stewarded=()
  while read -r line; do
    [[ "$line" == "seen "* ]] && stewarded+=("${line#seen }")
    printf '%s\n' "$line"
  done < <(check_wiring "$@")
  check_hooks ${stewarded[@]+"${stewarded[@]}"}
}
# Self-test: a workflow of any name that imports the steward needs the hook; one that does not
# import it needs no workflow.toml.
mkdir -p "$fix/wf/hooked" "$fix/wf/mine" "$fix/wf/plain"
cp "$fix/ok.fabro" "$fix/wf/hooked/workflow.fabro"; cp "$fix/hooks/ok/workflow.toml" "$fix/wf/hooked/"
cp "$fix/ok.fabro" "$fix/wf/mine/workflow.fabro"
cp "$fix/none.fabro" "$fix/wf/plain/workflow.fabro"
got="$(cd "$fix/wf" && check_workflows hooked/workflow.fabro mine/workflow.fabro plain/workflow.fabro)"
want="seen hooked/workflow.fabro
seen mine/workflow.fabro
FAIL: mine/workflow.toml lacks the blocking run_complete hook fidfab-history-tree trim"
[[ "$got" == "$want" ]] || { echo "FAIL: workflow check self-test; got:" >&2; echo "$got" >&2; exit 1; }

status=0
fail() { echo "FAIL: $*" >&2; status=1; }

# Every workflow that stewards a pull request rewrites its history afterwards, and each
# built-in workflow does both.
workflows=0; seen=""
while read -r line; do
  case "$line" in
    "seen "*) workflows=$((workflows + 1)); seen="$seen ${line#seen } " ;;
    *) fail "${line#FAIL: }" ;;
  esac
done < <(check_workflows .fabro/workflows/*/workflow.fabro)
for w in small medium large verify; do
  [[ "$seen" == *" .fabro/workflows/$w/workflow.fabro "* ]] || fail "$w: the workflow does not import the PR steward"
done

# The stage: one agent node, Claude opus at medium effort, no preamble from earlier stages.
# Comments are dropped first (whole lines and trailing ones): the component's header
# describes these attributes.
code="$(strip_comments "$component")"
[[ "$(grep -c 'prompt="' <<<"$code")" == 1 ]] || fail "$component: expected exactly one agent node"
for want in 'acp.command="fidfab-claude-acp --model opus --effort medium"' \
  'fidelity="truncate"' \
  'prompt="@prompts/logical-commits.md"'; do
  grep -qF -- "$want" <<<"$code" || fail "$component: the rewrite node lacks $want"
done
# The rewrite runs only when the steward's last status check said "done" (fidfab-pr-status
# records its label as pr_status; tests/test-pr-steward.sh checks that side). Every other way
# out of the steward (no-pr, an incomplete reply preview) and a missing key take the
# unconditional edge past it.
edges() { grep -E -- "$1" <<<"$code" | sed -E 's/^[[:space:]]+|[[:space:]]+$//g'; }
[[ "$(edges '^[[:space:]]*start[[:space:]]*->')" == 'start -> green' ]] ||
  fail "$component: start must lead to green only, not: $(edges '^[[:space:]]*start[[:space:]]*->')"
[[ "$(edges '->[[:space:]]*record([^A-Za-z0-9_.]|$)')" == 'green -> record [condition="context.pr_status=done"]' ]] ||
  fail "$component: record must be reached only from green on context.pr_status=done, not: $(edges '->[[:space:]]*record([^A-Za-z0-9_.]|$)')"
[[ "$(edges '->[[:space:]]*rewrite([^A-Za-z0-9_.]|$)')" == 'record -> rewrite' ]] ||
  fail "$component: rewrite must be reached only from record, not: $(edges '->[[:space:]]*rewrite([^A-Za-z0-9_.]|$)')"
[[ "$(edges '^[[:space:]]*record[[:space:]]*->' | sort)" == $'record -> rewrite\nrecord -> unmark [condition="outcome=failed"]' ]] ||
  fail "$component: record must lead to rewrite, and to unmark when it fails, not: $(edges '^[[:space:]]*record[[:space:]]*->')"
# The tree check around the agent: record before it, verify after it on every outcome (an
# unconditional edge, and one on failure, since a failed stage otherwise ends the run), and a
# failed verify stops at the human gate instead of passing.
for want in 'script="fidfab-history-tree record"' 'script="fidfab-history-tree verify"'; do
  grep -qF -- "$want" <<<"$code" || fail "$component: lacks the node $want"
done
[[ "$(edges '^[[:space:]]*rewrite[[:space:]]*->' | sort)" == $'rewrite -> verify\nrewrite -> verify  [condition="outcome=failed"]' ]] ||
  fail "$component: rewrite must lead to verify only, on success and on failure, not: $(edges '^[[:space:]]*rewrite[[:space:]]*->')"
[[ "$(edges '^[[:space:]]*verify[[:space:]]*->' | sort)" == $'verify -> alarm  [condition="outcome=failed"]\nverify -> unmark' ]] ||
  fail "$component: verify must lead to alarm on failure and to unmark otherwise, not: $(edges '^[[:space:]]*verify[[:space:]]*->')"
grep -qE '^[[:space:]]*alarm[[:space:]]*\[shape=hexagon' <<<"$code" || fail "$component: alarm must be a human gate"
[[ "$(edges '^[[:space:]]*green[[:space:]]*->[[:space:]]*[A-Za-z_]+[[:space:]]*$')" == 'green -> unmark' ]] ||
  fail "$component: green needs its unconditional edge to unmark"
# The steward-in-progress label comes off on every way to the end: unmark alone leads to done,
# and to nothing else, on success and on failure (a failed stage otherwise ends the run, and
# the label is not worth one), and done alone to exit. A history left as it was takes that
# way (green and record, above), and so does an alarm a person acknowledged.
grep -E '^[[:space:]]*unmark[[:space:]]*\[' <<<"$code" | grep -qF 'script="fidfab-pr-label remove"' ||
  fail "$component: unmark must run fidfab-pr-label remove"
want=$'unmark -> done\nunmark -> done   [condition="outcome=failed"]'
[[ "$(edges '->[[:space:]]*done([^A-Za-z0-9_.]|$)' | sort)" == "$want" && "$(edges '^[[:space:]]*unmark[[:space:]]*->' | sort)" == "$want" ]] ||
  fail "$component: unmark, and nothing else, must lead to done, on success and on failure, not: $(edges '->[[:space:]]*done([^A-Za-z0-9_.]|$)') / $(edges '^[[:space:]]*unmark[[:space:]]*->')"
[[ "$(edges '->[[:space:]]*exit([^A-Za-z0-9_.]|$)')" == 'done -> exit' ]] ||
  fail "$component: done alone must lead to exit, not: $(edges '->[[:space:]]*exit([^A-Za-z0-9_.]|$)')"
[[ "$(edges '^[[:space:]]*alarm[[:space:]]*->[[:space:]]*unmark')" == 'alarm -> unmark  [label="[A] Acknowledge and end the run"]' ]] ||
  fail "$component: an acknowledged alarm must lead to unmark, not: $(edges '^[[:space:]]*alarm[[:space:]]*->')"

# The prompt: the commands that keep the rewrite from changing code or discarding commits.
for want in 'git config merge.conflictstyle diff3' \
  'gh api "repos/{owner}/{repo}/pulls?head={owner}:<branch>&state=open"' \
  'If `gh` exits non-zero' \
  'unless `<prs>` holds exactly one pull request' \
  'git merge-base "origin/<target>" HEAD' \
  'If the fetch fails, change nothing' \
  '`git rev-parse "<remote>^{tree}"` and' \
  'git merge-base --is-ancestor <remote> HEAD' \
  '`<recorded>`, what GitHub had for the branch' \
  '`git merge-base --is-ancestor <recorded> <remote>`' \
  'one of the two lines of' \
  "c=\"\$(git rev-parse HEAD)\" && printf '%s\n' \"<remote>\" \"\$c\" > .fidfab/reviews/history-pushed" \
  'If this command fails, do not push' \
  '`git rev-parse "<before>^{tree}"` and' \
  'outside the work tree (`mktemp -d`)' \
  'git push --force-with-lease="<branch>:<remote>" origin "HEAD:refs/heads/<branch>"' \
  'keep exactly one, `Fabro-Run: <run id>`' \
  '{% include "partials/workspace.md" %}'; do
  grep -qF -- "$want" "$prompt" || fail "$prompt: lacks $want"
done
# Both clean-work-tree checks list untracked files whatever status.showUntrackedFiles says.
[[ "$(grep -c 'git status --porcelain --untracked-files=all' "$prompt")" == 2 &&
  "$(grep -c 'git status --porcelain' "$prompt")" == 2 ]] ||
  fail "$prompt: both work-tree checks must use git status --porcelain --untracked-files=all"
[[ "$(grep -c 'succeeds and prints nothing' "$prompt")" == 2 ]] || fail "$prompt: both status checks must also succeed"

# The prompt's safety commands behave as it says, on a scratch repository with a bare remote
# standing in for GitHub. Offline: git only.
g() { git -C "$fix/work" -c user.name=t -c user.email=t@example.com -c commit.gpgsign=false "$@"; }
git init -q --bare "$fix/remote.git"
git init -q -b main "$fix/work"
g remote add origin "$fix/remote.git"
echo .fidfab/ >> "$fix/work/.git/info/exclude"  # as fidfab-bootstrap does
g config status.showUntrackedFiles no  # the prompt's status check must not depend on it
porcelain() { g status --porcelain --untracked-files=all; }
# The prompt's check: git status succeeds and prints nothing (clean) or something (dirty).
clean() { local out; out="$(porcelain)" && [[ -z "$out" ]]; }
dirty() { local out; out="$(porcelain)" && [[ -n "$out" ]]; }
g commit -q --allow-empty -m base
g push -q origin main
g checkout -q -b topic
echo a > "$fix/work/a"; g add a; g commit -q -m 'fabro(r): implement (success)'
g commit -q --allow-empty -m 'fabro(r): coverage (success)'
echo b > "$fix/work/b"; g add b; g commit -q -m 'fabro(r): review (success)'
g push -q origin topic
g fetch -q origin
base="$(g merge-base origin/main HEAD)"; remote="$(g rev-parse origin/topic)"; before="$(g rev-parse HEAD)"
same_tree() { [[ "$(g rev-parse "$1^{tree}")" == "$(g rev-parse "$2^{tree}")" ]]; }
lease=(push -q --force-with-lease="topic:$remote" origin HEAD:refs/heads/topic)

g merge-base --is-ancestor "$remote" HEAD || fail "rewrite: is-ancestor rejects an up-to-date checkout"
same_tree "$remote" HEAD || fail "rewrite: the tree check against <remote> rejects an up-to-date checkout"
# An empty checkpoint not pushed yet: the trees still match (Step 1.4 lets it through).
g commit -q --allow-empty -m 'fabro(r): steward.done (success)'
same_tree "$remote" HEAD || fail "rewrite: the tree check against <remote> rejects an unpushed empty checkpoint"
g reset -q --hard "$before"
# A commit with code GitHub never received (an unapproved steward draft): is-ancestor alone
# lets it through, the tree check stops it (Step 1.4).
echo draft > "$fix/work/d"; g add d; g commit -q -m 'Address review comment'
g merge-base --is-ancestor "$remote" HEAD || fail "rewrite: is-ancestor rejects a checkout ahead of GitHub"
same_tree "$remote" HEAD && fail "rewrite: the tree check against <remote> misses unpushed code"
g reset -q --hard "$before"
# Step 2 by soft reset: regroup by file, then the tree must still equal <before>.
g reset -q --soft "$base"
g commit -q -m 'Add a' -- a
g commit -q -m 'Add b'
same_tree "$before" HEAD || fail "rewrite: the tree check against <before> fails after a code-preserving rewrite"
[[ "$(g log --format=%s "$base..HEAD")" == $'Add b\nAdd a' ]] || fail "rewrite: soft-reset regrouping gave $(g log --oneline "$base..HEAD")"
# A rewrite that changes code is caught.
echo changed > "$fix/work/b"; g commit -q -am tweak
same_tree "$before" HEAD && fail "rewrite: the tree check against <before> misses a code change"
g reset -q --hard HEAD~1
# A message file left in the work tree: the tree check passes, but Fabro's checkpoint after
# the stage (add everything, commit) would push it. Only the clean-work-tree check sees it.
echo 'Add b' > "$fix/work/msg"
same_tree "$before" HEAD || fail "rewrite: the tree check against <before> sees the work tree"
dirty || fail "rewrite: the status check misses a file left in the work tree"
clean && fail "rewrite: the status check passes a file left in the work tree"
g add -A; g commit -q -m 'fabro(r): history.rewrite (success)'
same_tree "$before" HEAD && fail "rewrite: the checkpoint after the stage did not pick up the file"
g reset -q --hard HEAD~1
clean || fail "rewrite: the status check rejects a clean work tree"
GIT_DIR="$fix/missing" clean 2>/dev/null && fail "rewrite: a failed git status passes as a clean work tree"
# Step 2 by interactive rebase without an editor: a todo list through GIT_SEQUENCE_EDITOR.
rewritten="$(g rev-parse HEAD)"
g reset -q --hard "$before"
mapfile -t picks < <(g rev-list --reverse "$base..HEAD")
printf 'pick %s\nfixup %s\nfixup %s\n' "${picks[@]}" > "$fix/todo"
TODO="$fix/todo" GIT_SEQUENCE_EDITOR='cp "$TODO"' g rebase -q -i "$base" || fail "rewrite: rebase with GIT_SEQUENCE_EDITOR failed"
[[ "$(g rev-list --count "$base..HEAD")" == 1 ]] || fail "rewrite: scripted rebase did not squash to one commit"
same_tree "$before" HEAD || fail "rewrite: scripted squash changed the tree"
g reset -q --hard "$rewritten"

# Someone pushed to GitHub meanwhile: the lease rejects the force-push and keeps their commit.
git clone -q -b topic "$fix/remote.git" "$fix/other"
echo theirs > "$fix/other/c"; git -C "$fix/other" add c
git -C "$fix/other" -c user.name=o -c user.email=o@example.com -c commit.gpgsign=false \
  commit -q -m theirs
git -C "$fix/other" push -q origin HEAD:refs/heads/topic
theirs="$(git -C "$fix/other" rev-parse HEAD)"
g "${lease[@]}" 2>/dev/null && fail "rewrite: --force-with-lease overwrote a commit pushed meanwhile"
[[ "$(git -C "$fix/remote.git" rev-parse topic)" == "$theirs" ]] || fail "rewrite: the commit pushed meanwhile was lost"
g fetch -q origin
g merge-base --is-ancestor origin/topic HEAD && fail "rewrite: is-ancestor misses a commit pushed meanwhile"
same_tree origin/topic HEAD && fail "rewrite: a foreign commit looks like an earlier rewrite"
# Step 1.5: who moved GitHub since the record node saw <recorded>. Fabro's checkpoints and
# this stage's own recorded attempts pass; a push, rewording or rewind by someone else stops it.
recorded="$remote"
pushed="$fix/work/.fidfab/reviews/history-pushed"
may_continue() {
  local r; r="$(g rev-parse origin/topic)"
  { g merge-base --is-ancestor "$recorded" "$r" && g merge-base --is-ancestor "$r" HEAD; } ||
    grep -qxF "$r" "$pushed" 2>/dev/null
}
git -C "$fix/remote.git" update-ref refs/heads/topic "$remote"
g fetch -q --force origin
g reset -q --hard "$before"
may_continue || fail "rewrite: step 1.5 rejects GitHub as recorded"
g commit -q --allow-empty -m 'fabro(r): history.record (success)'
g push -q origin topic; g fetch -q origin
may_continue || fail "rewrite: step 1.5 rejects a Fabro checkpoint pushed after the record"
# Someone rewinds GitHub to a same-tree ancestor of the recorded head.
recorded="$(g rev-parse HEAD)"
git -C "$fix/remote.git" update-ref refs/heads/topic "$remote"; g fetch -q --force origin
{ same_tree origin/topic HEAD && g merge-base --is-ancestor origin/topic HEAD; } || fail "rewrite: the rewind is not a same-tree ancestor"
may_continue && fail "rewrite: step 1.5 accepts a rewind behind the recorded head"
recorded="$remote"
# An attempt records the lease and its candidate (Step 3.3) and stops before pushing: the
# retry starts from the candidate, and GitHub still holds what the attempt found.
g reset -q --hard "$rewritten"
may_continue && fail "rewrite: step 1.5 accepts a rewritten checkout without a record"
mkdir -p "$(dirname "$pushed")"; c="$(g rev-parse HEAD)" && printf '%s\n' "$remote" "$c" > "$pushed"
may_continue || fail "rewrite: step 1.5 rejects a retry whose earlier attempt never pushed"
# The push: the lease on the examined commit lets the rewrite through.
g "${lease[@]}" || fail "rewrite: --force-with-lease rejected the expected remote"
[[ "$(git -C "$fix/remote.git" rev-parse topic)" == "$(g rev-parse HEAD)" ]] || fail "rewrite: GitHub does not hold the rewrite"
clean || fail "rewrite: the history-pushed record shows up in the work tree"
# Retry after the earlier attempt pushed, from the checkout before it: not an ancestor, the
# same tree, and recorded.
g reset -q --hard "$before"
g fetch -q origin
g merge-base --is-ancestor origin/topic HEAD && fail "rewrite: is-ancestor accepts a pushed rewrite as ancestor"
same_tree origin/topic HEAD || fail "rewrite: an earlier pushed rewrite does not have the tree"
may_continue || fail "rewrite: step 1.5 rejects the rewrite an earlier attempt pushed"
# Someone rewords the branch on GitHub: same tree, not an ancestor, not recorded.
git -C "$fix/other" fetch -q origin; git -C "$fix/other" reset -q --hard origin/topic
git -C "$fix/other" -c user.name=o -c user.email=o@example.com -c commit.gpgsign=false \
  commit -q --amend -m reworded
git -C "$fix/other" push -q --force origin HEAD:refs/heads/topic
g fetch -q origin
same_tree origin/topic HEAD || fail "rewrite: the reworded branch should keep the tree"
may_continue && fail "rewrite: step 1.5 accepts a foreign rewording of the branch"

# fidfab-history-tree on the same repository: record needs GitHub to have moved only forward
# from the head the steward cleared, along this checkout; then a code-preserving rewrite
# passes and changed code on either side fails.
ht="$here/docker/rootfs/usr/local/bin/fidfab-history-tree"
h() { (cd "$fix/work" && PATH="${ht%/*}:$PATH" "$ht" "$@"); }
cleared="$fix/work/.fidfab/reviews/pr-head"
g checkout -q -B topic "$before"; g push -q --force origin topic
h verify >/dev/null 2>&1 && fail "history-tree: verify passes without a recorded tree"
h trim >/dev/null || fail "history-tree: trim fails when no rewrite was recorded"
rm -f "$cleared"
h record >/dev/null 2>&1 && fail "history-tree: record passes without the steward's head"
# The steward cleared <before>; Fabro then pushed an empty checkpoint.
echo "$before" > "$cleared"
g commit -q --allow-empty -m 'fabro(r): steward.done (success)'; g push -q origin topic
h record >/dev/null || fail "history-tree: record rejects a Fabro checkpoint after the steward's check"
[[ "$(cat "$fix/work/.fidfab/reviews/history-tree")" == "$(g rev-parse "HEAD^{tree}")"$'\ntopic\n'"$(g rev-parse origin/topic)" ]] || fail "history-tree: recorded the wrong tree, branch or GitHub commit"
# Someone rewinds GitHub to a same-tree ancestor of the cleared head before record runs.
g rev-parse HEAD > "$cleared"
git -C "$fix/remote.git" update-ref refs/heads/topic "$before"
h record >/dev/null 2>&1 && fail "history-tree: record passes a rewind behind the steward's head"
# ... or pushes a same-tree commit this checkout lacks.
g push -q --force origin "$(g commit-tree -p HEAD -m theirs "HEAD^{tree}"):refs/heads/topic"
h record >/dev/null 2>&1 && fail "history-tree: record passes a commit pushed after the steward's check"
g push -q --force origin topic
h record >/dev/null || fail "history-tree: record failed"
g reset -q --soft "$base"; g commit -q -m 'Add a and b'; g push -q --force origin topic
h verify >/dev/null || fail "history-tree: verify rejects a code-preserving rewrite"
echo changed > "$fix/work/b"; g commit -q -am tweak
h verify >/dev/null 2>&1 && fail "history-tree: verify misses changed code in HEAD"
g push -q origin topic; g reset -q --hard HEAD~1
h verify >/dev/null 2>&1 && fail "history-tree: verify misses changed code on GitHub"
g push -q --force origin topic
h verify >/dev/null || fail "history-tree: verify rejects the branch put back"
# trim (the run_complete hook) takes the empty checkpoints Fabro pushed for the stages after
# a verified rewrite off GitHub, and nothing else.
rewritten="$(g rev-parse HEAD)"
on_github() { git -C "$fix/remote.git" rev-parse topic; }
h trim >/dev/null || fail "history-tree: trim fails on a branch without checkpoints"
[[ "$(on_github)" == "$rewritten" ]] || fail "history-tree: trim moved a branch without checkpoints"
# Checkpoints that changed the code and put it back are not empty: they stay.
echo changed > "$fix/work/b"; g commit -q -am 'fabro(r): history.rewrite (success)'
echo b > "$fix/work/b"; g commit -q -am 'fabro(r): history.verify (success)'
g push -q origin topic
h trim >/dev/null || fail "history-tree: trim fails on checkpoints that hold changes"
[[ "$(on_github)" == "$(g rev-parse HEAD)" ]] || fail "history-tree: trim dropped a checkpoint that holds changes"
g reset -q --hard "$rewritten"; g push -q --force origin topic
# An empty commit that is not Fabro's stays; the two checkpoints after it go.
g commit -q --allow-empty -m 'Empty on purpose'; kept="$(g rev-parse HEAD)"
g commit -q --allow-empty -m 'fabro(r): history.verify (success)'
g commit -q --allow-empty -m 'fabro(r): exit (success)'
g push -q origin topic
# Someone pushed on top meanwhile (the same tree, so verify passes): trim refuses.
theirs="$(g commit-tree -p HEAD -m theirs "HEAD^{tree}")"
g push -q origin "$theirs:refs/heads/topic"
h trim >/dev/null 2>&1 && fail "history-tree: trim passes over a commit pushed meanwhile"
[[ "$(on_github)" == "$theirs" ]] || fail "history-tree: trim lost a commit pushed meanwhile"
# ... or pushes it between trim's fetch and its own push: the lease refuses.
realgit="$(command -v git)"; mkdir -p "$fix/race"
printf '#!/usr/bin/env bash\n[[ "$1" == push ]] && %q --git-dir=%q update-ref refs/heads/topic "$RACE"\nexec %q "$@"\n' \
  "$realgit" "$fix/remote.git" "$realgit" > "$fix/race/git"
chmod +x "$fix/race/git"
g push -q --force origin topic
(cd "$fix/work" && RACE="$theirs" PATH="$fix/race:$PATH" "$ht" trim) >/dev/null 2>&1 &&
  fail "history-tree: trim passes over a commit pushed after its fetch"
[[ "$(on_github)" == "$theirs" ]] || fail "history-tree: trim lost a commit pushed after its fetch"
# GitHub is behind the last commit trim keeps (the same tree): that is not one of the
# checkpoints it drops, so trim refuses.
g push -q --force origin "$rewritten:refs/heads/topic"
h trim >/dev/null 2>&1 && fail "history-tree: trim passes when GitHub is behind the commit it keeps"
[[ "$(on_github)" == "$rewritten" ]] || fail "history-tree: trim moved a branch GitHub has behind the commit it keeps"
# Fabro's last checkpoint push did not land: GitHub holds HEAD~1, one of the checkpoints trim
# drops, and the lease is on that commit.
g push -q --force origin "HEAD~1:refs/heads/topic"
out="$(h trim)" || fail "history-tree: trim fails when GitHub lags behind HEAD by a checkpoint"
[[ "$(on_github)" == "$kept" ]] || fail "history-tree: trim left a lagging GitHub at '$(git -C "$fix/remote.git" log -1 --format=%s topic)', not at the last commit that is no empty checkpoint"
[[ "$out" == "history trimmed: 1 empty checkpoint dropped, topic is $kept on GitHub" ]] ||
  fail "history-tree: trim of one checkpoint on GitHub reports: $out"
# trim runs again (or Fabro did not push its checkpoints): GitHub already ends on the commit
# trim keeps, so there is nothing to push, and trim says so.
out="$(h trim)" || fail "history-tree: trim fails when GitHub already ends on the commit it keeps"
[[ "$(on_github)" == "$kept" ]] || fail "history-tree: trim moved a branch already trimmed"
[[ "$out" == "nothing to trim: GitHub already ends on $kept" ]] ||
  fail "history-tree: trim of a branch already trimmed reports: $out"
g push -q --force origin topic
out="$(h trim)" || fail "history-tree: trim failed"
[[ "$(on_github)" == "$kept" ]] || fail "history-tree: trim left GitHub at '$(git -C "$fix/remote.git" log -1 --format=%s topic)', not at the last commit that is no empty checkpoint"
[[ "$out" == "history trimmed: 2 empty checkpoints dropped, topic is $kept on GitHub" ]] ||
  fail "history-tree: trim of two checkpoints reports: $out"
# A merge is never a checkpoint, whatever its subject and tree: dropping it would drop the
# commits it merged.
g reset -q --hard "$kept"
g merge -q --no-ff -s ours -m 'fabro(r): merge (success)' "$before"; g push -q origin topic
h trim >/dev/null || fail "history-tree: trim fails on a merge"
[[ "$(on_github)" == "$(g rev-parse HEAD)" ]] || fail "history-tree: trim dropped a merge commit"
g reset -q --hard "$kept"
# Code changed after the rewrite: verify fails, so does trim, and GitHub keeps what it has.
g push -q --force origin topic
echo changed > "$fix/work/b"; g commit -q -am tweak; g commit -q --allow-empty -m 'fabro(r): exit (success)'
g push -q origin topic
h trim >/dev/null 2>&1 && fail "history-tree: trim passes on changed code"
[[ "$(on_github)" == "$(g rev-parse HEAD)" ]] || fail "history-tree: trim moved a branch that fails verify"
g reset -q --hard HEAD~2; g push -q --force origin topic
# The rewritten head is itself an empty checkpoint from before the rewrite: a net-zero branch
# collapsed onto its base, which an earlier run left ending on a checkpoint. trim drops what
# Fabro added after the rewrite and stops there; the scan never goes past the history GitHub
# had at record time.
g commit -q --allow-empty -m 'fabro(old): exit (success)'; onto="$(g rev-parse HEAD)"
g push -q origin "$onto:refs/heads/main"; g fetch -q origin
echo c > "$fix/work/c"; g add c; g commit -q -m 'fabro(r): implement (success)'
g rm -q c; g commit -q -m 'fabro(r): fix (success)'; g push -q --force origin topic
g rev-parse HEAD > "$cleared"
h record >/dev/null || fail "history-tree: record failed"
g reset -q --hard "$onto"; g push -q --force origin topic
g commit -q --allow-empty -m 'fabro(r): history.rewrite (success)'
g commit -q --allow-empty -m 'fabro(r): exit (success)'; g push -q origin topic
# Without the commit GitHub had at record time the boundary is unknown: trim fails and
# leaves the branch.
recorded="$(cat "$fix/work/.fidfab/reviews/history-tree")"
printf '%s\n%s\n%s\n' "$(g rev-parse "HEAD^{tree}")" topic "$(printf '0%.0s' {1..40})" > "$fix/work/.fidfab/reviews/history-tree"
pushed="$(on_github)"
h trim >/dev/null 2>&1 && fail "history-tree: trim passes without the commit GitHub had before the rewrite"
[[ "$(on_github)" == "$pushed" ]] || fail "history-tree: trim moved the branch without knowing where the rewrite began"
printf '%s\n' "$recorded" > "$fix/work/.fidfab/reviews/history-tree"
h trim >/dev/null || fail "history-tree: trim fails on a rewrite onto an empty checkpoint"
[[ "$(on_github)" == "$onto" ]] || fail "history-tree: trim left GitHub at '$(git -C "$fix/remote.git" log -1 --format=%s topic)', not at the rewritten head (an empty checkpoint from before the rewrite)"
g reset -q --hard "$onto"; g push -q --force origin topic
# The rewrite left the history as it was (the commit GitHub had at record time is still in
# HEAD): the checkpoints stay as well.
g rev-parse HEAD > "$cleared"
h record >/dev/null || fail "history-tree: record failed"
g commit -q --allow-empty -m 'fabro(r): history.rewrite (failure)'; g push -q origin topic
h trim >/dev/null || fail "history-tree: trim fails when the history was not rewritten"
[[ "$(on_github)" == "$(g rev-parse HEAD)" ]] || fail "history-tree: trim moved a branch the rewrite left as it was"
g checkout -q -b elsewhere
h verify >/dev/null 2>&1 && fail "history-tree: verify passes on a branch other than the recorded one"
pushed="$(on_github)"
h trim >/dev/null 2>&1 && fail "history-tree: trim passes on a branch other than the recorded one"
[[ "$(on_github)" == "$pushed" ]] || fail "history-tree: trim moved the recorded branch from another one"
g checkout -q topic
g push -q origin --delete topic
h verify >/dev/null 2>&1 && fail "history-tree: verify passes when the pushed branch disappeared"
h record >/dev/null 2>&1 && fail "history-tree: record passes a branch not on GitHub"
g rev-parse "HEAD^{tree}" > "$fix/work/.fidfab/reviews/history-tree"
h verify >/dev/null 2>&1 && fail "history-tree: verify accepts a record without branch and remote"
rc=0; h bogus >/dev/null 2>&1 || rc=$?; [[ $rc -eq 2 ]] || fail "history-tree: unknown command not rejected with 2"
[[ "$(h bogus 2>&1)" == *'record | verify | trim'* ]] || fail "history-tree: usage does not name trim"

[[ $status -eq 0 ]] && echo "logical commits: $workflows workflows OK"
exit $status
