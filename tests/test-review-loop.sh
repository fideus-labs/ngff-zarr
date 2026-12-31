#!/usr/bin/env bash
# test-review-loop.sh — offline check of the review loop: the Codex, Claude and CodeRabbit
# reviews run again while a pass still changed the code, five passes at most.
#
# fidfab-review-loop, in scratch git checkouts: another pass only when the branch diff is no
# longer the one the pass began with, and never a sixth; each pass's records kept; a pass
# nobody can compare reviewed again; the passes counted from Fabro's checkpoints, so that a fork
# or a rewind, a new run, counts on.
# components/review-loop.fabro: a pass begins by recording the diff and ends with the helper,
# and each label the helper prints has its edge, the exit with the weight that makes it Fabro's
# fallback.
# codex-review.fabro and coderabbit-review.fabro: once a person went on without the review, no
# later pass calls the tool that failed.
# scripts/sync-components.sh: the loop graph is vendored beside the workflow graph.
# The order of the three reviews inside the loop is tests/test-pipeline-order.sh's.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$here"
bin="$here/docker/rootfs/usr/local/bin"
loop=components/review-loop.fabro
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT

status=0
fail() { echo "FAIL: $*" >&2; status=1; }
check() { [[ "$2" == "$3" ]] || fail "$1: got '$2', want '$3'"; }

# --- fidfab-review-loop -----------------------------------------------------------------------
records="codex-review.md codex-review-response.md claude-review.md claude-review-response.md coderabbit.md coderabbit-response.md"
commit() { git -C "$1" -c user.name=t -c user.email=t@t commit -q "${@:2}"; }
# ckpt <dir> <node> [run]: Fabro's checkpoint of a node, which takes what the node left in the
# work tree (.fidfab/ is out of git).
ckpt() {
  git -C "$1" add -A
  commit "$1" --allow-empty -m "fabro(${3:-01RUN}): $2 (success)" -m "Fabro-Run: ${3:-01RUN}"
}
# sandbox <name>: a workspace after bootstrap: a run branch off main, the merge base in run.env,
# .fidfab/ kept out of git, and the checkpoint of the stage before the loop. Not on fabro/run/<id>,
# where fidfab-state would save to an origin there is none of.
sandbox() {
  local d="$tmp/$1"
  mkdir -p "$d/.fidfab/reviews"
  git -C "$d" init -q -b main && echo '.fidfab/' >> "$d/.git/info/exclude"
  echo one > "$d/code" && git -C "$d" add code && commit "$d" -m base
  git -C "$d" checkout -q -b run
  echo "FIDFAB_MERGE_BASE=$(git -C "$d" rev-parse HEAD)" > "$d/.fidfab/run.env"
  ckpt "$d" coverage.done
  echo "$d"
}
helper() { (cd "$1" && shift && PATH="$bin:$PATH" fidfab-review-loop "$@"); }
# pass <dir> <change|same|unrecorded> [tag] [run]: one pass, with its checkpoints. It begins (the
# helper records nothing when unrecorded, an image without it), its stages write their records
# and, for change, a fix; the helper ends it. Prints the helper's last line.
pass() {
  local f
  [[ "$2" == unrecorded ]] || helper "$1" begin >/dev/null
  ckpt "$1" review_loop.begin "${4:-}"
  for f in $records; do echo "$f of ${3:-a pass}" > "$1/.fidfab/reviews/$f"; done
  if [[ "$2" == change ]]; then echo "fix of ${3:-a pass}" >> "$1/code"; fi
  ckpt "$1" review_loop.coderabbit.done "${4:-}"
  helper "$1" | tail -n 1
  ckpt "$1" review_loop.next "${4:-}"
}
again() { printf '{"preferred_next_label":"again","context_updates":{"review_pass":%d}}' "$1"; }
ended() { printf '{"preferred_next_label":"done","context_updates":{"review_pass":%d}}' "$1"; }

# A change: another pass, and the records of this one are kept apart from the next's.
d="$(sandbox findings)"
echo kept > "$d/.fidfab/reviews/ponytail-review-response.md"
check "a first pass that changed the code" "$(pass "$d" change "pass 1")" "$(again 2)"
check "the records of the pass have moved" "$(ls "$d/.fidfab/reviews-1" | sort | tr '\n' ' ')" \
  "$(printf '%s\n' $records | sort | tr '\n' ' ')"
check "what the stages before the loop wrote stays" "$(ls "$d/.fidfab/reviews")" "ponytail-review-response.md"
check "a moved record is the pass's own" "$(cat "$d/.fidfab/reviews-1/codex-review-response.md")" "codex-review-response.md of pass 1"

# No change: the loop ends, its last records stay where the later stages read them.
check "a second pass that changed nothing" "$(pass "$d" same "pass 2")" "$(ended 2)"
check "the last pass's records stay" "$(cat "$d/.fidfab/reviews/claude-review.md")" "claude-review.md of pass 2"
[[ ! -e "$d/.fidfab/reviews-2" ]] || fail "the last pass's records were moved away"
check "the record of the loop" "$(cat "$d/.fidfab/reviews/review-loop.md")" \
  "Review loop: 2 of at most 5 passes ran; the last left the code as it found it."

# A loop entered again (a workflow that reviews several versions) counts from one, compares
# with its own start, overwrites no folder, and first keeps the records the last loop left.
ckpt "$d" review_loop.done; ckpt "$d" implement
check "a second loop counts from one" "$(pass "$d" change "pass 3")" "$(again 2)"
check "a second loop keeps the first's folder" "$(cat "$d/.fidfab/reviews-1/coderabbit.md")" "coderabbit.md of pass 1"
check "a second loop keeps the first's last records" "$(cat "$d/.fidfab/reviews-2/coderabbit.md")" "coderabbit.md of pass 2"
check "a second loop takes the next folder" "$(cat "$d/.fidfab/reviews-3/coderabbit.md")" "coderabbit.md of pass 3"
[[ -e "$d/.fidfab/reviews/review-loop.md" && ! -e "$d/.fidfab/reviews-2/review-loop.md" ]] ||
  fail "a second loop moved the record of the first loop with its pass records"

# A clean first pass is the only one: the records it wrote are no change.
d="$(sandbox clean)"
check "a first pass that changed nothing" "$(pass "$d" same)" "$(ended 1)"
check "the record of a single pass" "$(cat "$d/.fidfab/reviews/review-loop.md")" \
  "Review loop: 1 of at most 5 passes ran; the last left the code as it found it."
[[ ! -e "$d/.fidfab/reviews-1" ]] || fail "a clean first pass moved its records"

# Only the branch diff counts: Fabro's checkpoint commits, a fix taken back in the same pass and
# unrelated objects are no change; a new file, a staged change and a deleted file are.
d="$(sandbox diffonly)"
helper "$d" begin >/dev/null
commit "$d" --allow-empty -m checkpoint
echo two >> "$d/code" && git -C "$d" add code && commit "$d" -m fix
git -C "$d" revert -n HEAD
check "checkpoints, and a fix taken back" "$(helper "$d" | tail -n 1)" "$(ended 1)"
i=0
for change in 'echo new > new.txt' 'echo two >> code && git add code' 'git rm -q code'; do
  i=$((i + 1)); d="$(sandbox "diff$i")"
  helper "$d" begin >/dev/null
  (cd "$d" && eval "$change")
  check "the change '$change' is reviewed again" "$(helper "$d" | tail -n 1)" "$(again 2)"
done
# Objects the branch does not use (a fetch, a gc) are no change either, even when there are
# enough of them for git to abbreviate object names to more digits.
d="$(sandbox packed)"
echo two >> "$d/code"
git -C "$d" config core.abbrev auto # a developer's fixed core.abbrev would hide the lengthening
short="$(git -C "$d" rev-parse --short HEAD)"
helper "$d" begin >/dev/null
for ((i = 0; i < 16400; i++)); do printf 'blob\ndata <<E\n%d\nE\n' "$i"; done | git -C "$d" fast-import --quiet
[[ "${#short}" -lt "$(git -C "$d" rev-parse --short HEAD | tr -d '\n' | wc -c)" ]] ||
  fail "16400 objects did not lengthen git's abbreviated names: the next check proves nothing"
check "unrelated objects, packed" "$(helper "$d" | tail -n 1)" "$(ended 1)"

# A pass nobody can compare is reviewed again: its start was not recorded, or the diff could not
# be read at its start or its end.
d="$(sandbox unrecorded)"
check "a pass without a recorded start is reviewed again" "$(pass "$d" unrecorded)" "$(again 2)"
check "and the next, with one, can end the loop" "$(pass "$d" same)" "$(ended 2)"
broken="$tmp/broken"; mkdir -p "$broken"
printf '#!/bin/sh\nexit 1\n' > "$broken/fidfab-diff"; chmod +x "$broken/fidfab-diff"
d="$(sandbox brokendiff)"
helper "$d" begin >/dev/null; ckpt "$d" review_loop.begin
check "a diff that cannot be read at the end is reviewed again" \
  "$(cd "$d" && PATH="$broken:$bin:$PATH" fidfab-review-loop | tail -n 1)" "$(again 2)"
ckpt "$d" review_loop.next
helper "$d" begin >/dev/null
(cd "$d" && PATH="$broken:$bin:$PATH" fidfab-review-loop begin >/dev/null); ckpt "$d" review_loop.begin
check "a diff that cannot be read at the start is reviewed again" "$(helper "$d" | tail -n 1)" "$(again 3)"

# Five passes at most: the fifth is the last whatever it changed, and the record says that its
# changes were not reviewed.
d="$(sandbox limit)"
for n in 2 3 4 5; do check "pass $((n - 1)) of a loop that changes the code every time" "$(pass "$d" change)" "$(again "$n")"; done
check "the fifth pass is the last" "$(pass "$d" change "pass 5")" "$(ended 5)"
check "four passes were moved, the fifth stays" "$(ls -d "$d"/.fidfab/reviews* | wc -l | tr -d ' ') $(cat "$d/.fidfab/reviews/codex-review.md")" \
  "5 codex-review.md of pass 5"
check "the record of a loop at its limit" "$(cat "$d/.fidfab/reviews/review-loop.md")" \
  "Review loop stopped at its limit of 5 passes: the last changed the code, and no review has seen those changes."
d="$(sandbox limitclean)"
for n in 2 3 4 5; do pass "$d" change >/dev/null; done
check "a clean fifth pass" "$(pass "$d" same)" "$(ended 5)"
check "the record of a clean fifth pass" "$(cat "$d/.fidfab/reviews/review-loop.md")" \
  "Review loop: 5 of at most 5 passes ran; the last left the code as it found it."
d="$(sandbox limitunknown)"
for n in 2 3 4 5; do pass "$d" change >/dev/null; done
check "a fifth pass nobody can compare" "$(pass "$d" unrecorded)" "$(ended 5)"
check "the record of a fifth pass nobody can compare claims no change" "$(cat "$d/.fidfab/reviews/review-loop.md")" \
  "Review loop stopped at its limit of 5 passes: the last may have changed the code (the branch diff at its start or end could not be read), and no review has seen those changes."

# A pass that left only some records (a review skipped, or the built-in review's response in
# place of CodeRabbit's) moves those it has, and the next pass finds none of them.
d="$(sandbox partial)"
helper "$d" begin >/dev/null
echo "codex of pass 1" > "$d/.fidfab/reviews/codex-review-response.md"
echo fix >> "$d/code"
check "a pass with some records missing" "$(helper "$d" | tail -n 1)" "$(again 2)"
check "only the records it has move" "$(ls "$d/.fidfab/reviews-1" | tr '\n' ' ')" "codex-review-response.md "
check "nothing of that pass stays" "$(ls "$d/.fidfab/reviews")" ""

# A record that cannot be moved stops the helper before it counts a pass or routes, at the end
# of a pass and at the start of a loop entered again: the next pass would overwrite it.
mkdir -p "$tmp/nomv"; printf '#!/bin/sh\nexit 1\n' > "$tmp/nomv/mv"; chmod +x "$tmp/nomv/mv"
d="$(sandbox nomove)"
helper "$d" begin >/dev/null
echo "codex of pass 1" > "$d/.fidfab/reviews/codex-review-response.md"; echo fix >> "$d/code"
check "a record that cannot be moved at the end of a pass" \
  "$(cd "$d" && PATH="$tmp/nomv:$bin:$PATH" fidfab-review-loop 2>/dev/null | grep -c preferred_next_label; echo "exit ${PIPESTATUS[0]}")" "$(printf '0\nexit 1')"
check "a record that cannot be moved at the start of a loop" \
  "$(cd "$d" && PATH="$tmp/nomv:$bin:$PATH" fidfab-review-loop begin 2>&1 | grep -c records; echo "exit ${PIPESTATUS[0]}")" "$(printf '0\nexit 1')"

# The count an older helper kept in .fidfab/ (which a fork may restore) is not read, and goes.
d="$(sandbox oldcount)"
echo 4 > "$d/.fidfab/review-loop-pass"
check "an older helper's count is not read" "$(pass "$d" change)" "$(again 2)"
[[ ! -e "$d/.fidfab/review-loop-pass" ]] || fail "an older helper's count was left in .fidfab/"
check "begin is the only argument" "$(helper "$d" end 2>&1 >/dev/null; echo "exit $?")" \
  "$(printf 'usage: fidfab-review-loop [begin]\nexit 64')"

# The passes are the loop's begin checkpoints since it was entered, past an agent's commits and
# by the id the workflow imports the loop by.
d="$(sandbox count)"
helper "$d" begin >/dev/null; ckpt "$d" reviews.begin
commit "$d" --allow-empty -m "an agent's commit"
echo fix >> "$d/code"; ckpt "$d" reviews.claude.address
check "a loop imported under another id" "$(helper "$d" | tail -n 1)" "$(again 2)"
ckpt "$d" reviews.next
check "the next pass begins as the second" "$(helper "$d" begin | tail -n 1)" "Review loop: pass 2 of at most 5 begins."

# A fork whose restore fails still ends: a pass nobody can compare is reviewed again, from the
# first.
mkdir -p "$tmp/norestore/stub" "$tmp/norestore/ws"
printf '#!/bin/sh\nexit 1\n' > "$tmp/norestore/stub/fidfab-state"; chmod +x "$tmp/norestore/stub/fidfab-state"
check "a failed restore outside a run starts from the first pass" \
  "$(cd "$tmp/norestore/ws" && PATH="$tmp/norestore/stub:$bin:$PATH" fidfab-review-loop 2>/dev/null | tail -n 1)" "$(again 2)"
[[ -d "$tmp/norestore/ws/.fidfab/reviews-1" ]] || fail "a failed restore: the pass's folder was not made"

# A fork or a rewind is a new run, cloned at a checkpoint, without .fidfab/ (Fabro 0.444: a new
# run ID for a rewind too, whose stages run no hook). The helper restores .fidfab/ before it reads
# the start, like every helper that reads it; a stub stands in for fidfab-state. The count comes
# from the checkpoints of every run before: pass N+1 follows pass N, and the fifth is the last.
d="$(sandbox fork)"
for n in 1 2 3; do pass "$d" change "pass $n" >/dev/null; done
helper "$d" begin >/dev/null; ckpt "$d" review_loop.begin; ckpt "$d" review_loop.codex.done
rewind() {   # rewind <dir> <run>: a fresh workspace of a new run at HEAD, .fidfab/ kept aside
  rm -rf "$tmp/fork-saved"; mv "$1/.fidfab" "$tmp/fork-saved"; git -C "$1" checkout -q -b "fabro/run/$2"
}
rewind "$d" 01REWIND
mkdir -p "$tmp/fork-stub"
printf '#!/bin/sh\ncase "$1" in stage|restore) [ -f .fidfab/run.env ] || cp -R %s .fidfab ;; *) exit 2 ;; esac\n' "$tmp/fork-saved" > "$tmp/fork-stub/fidfab-state"
chmod +x "$tmp/fork-stub/fidfab-state"
ckpt "$d" review_loop.coderabbit.done 01REWIND
check "a rewind in the fourth pass: the fourth ends the loop" \
  "$(cd "$d" && PATH="$tmp/fork-stub:$bin:$PATH" fidfab-review-loop | tail -n 1)" "$(ended 4)"
check "a rewind keeps the records of the passes before it" "$(cat "$d/.fidfab/reviews-3/codex-review.md")" "codex-review.md of pass 3"
# A second rewind, at the fourth pass's end, whose restore finds nothing: the pass cannot be
# compared, so the fifth follows, and is the last.
git -C "$d" reset -q --hard HEAD~1   # back to the fourth pass's codex.done
echo fix >> "$d/code"; ckpt "$d" review_loop.coderabbit.done 01REWIND
rewind "$d" 01AGAIN; rm -rf "$tmp/fork-saved"; mkdir -p "$tmp/fork-saved"
check "a second rewind without .fidfab/: the fifth pass follows the fourth" \
  "$(cd "$d" && PATH="$tmp/norestore/stub:$bin:$PATH" fidfab-review-loop 2>/dev/null | tail -n 1)" "$(again 5)"
ckpt "$d" review_loop.next 01AGAIN
check "the fifth pass begins as the fifth" \
  "$(cd "$d" && PATH="$tmp/norestore/stub:$bin:$PATH" fidfab-review-loop begin 2>/dev/null | tail -n 1)" "Review loop: pass 5 of at most 5 begins."
ckpt "$d" review_loop.begin 01AGAIN
echo fix >> "$d/code"; ckpt "$d" review_loop.coderabbit.done 01AGAIN
check "and the fifth is the last" \
  "$(cd "$d" && PATH="$tmp/norestore/stub:$bin:$PATH" fidfab-review-loop 2>/dev/null | tail -n 1)" "$(ended 5)"

# --- components/review-loop.fabro -------------------------------------------------------------
# edges <dot file>: "<from> <to> <attribute list>" for every edge, chains taken apart. An edge
# the scanner cannot read (a quoted id, a {group}) prints "? ?", and readable fails on it: such
# an edge could be a way out of a node that the checks below would not see.
# shortcut: statements are read line by line, like tests/test-pipeline-order.sh.
edges() {
  awk '
    function uncomment(s,    i, c, q) {
      for (i = 1; i <= length(s); i++) {
        c = substr(s, i, 1)
        if (q && c == "\\") i++
        else if (c == "\"") q = !q
        else if (!q && c == "/" && substr(s, i + 1, 1) == "/") return substr(s, 1, i - 1)
      }
      return s
    }
    function trim(s) { gsub(/^[[:space:]]+|[[:space:]]+$/, "", s); return s }
    {
      line = uncomment($0); attrs = ""
      at = index(line, "[")
      if (at) { attrs = trim(substr(line, at)); line = substr(line, 1, at - 1) }
      if (line !~ /->/) next
      k = split(line, ids, /->/)
      for (i = 1; i <= k; i++) if (trim(ids[i]) !~ /^[A-Za-z_][A-Za-z0-9_.]*$/) { print "? ?"; next }
      for (i = 1; i < k; i++) print trim(ids[i]), trim(ids[i + 1]), attrs
    }
  ' "$1" | sed 's/ *$//'
}
readable() { if grep -qxF '? ?' <<<"$2"; then fail "$1: an edge the scanner cannot read"; fi; }
# script_of <dot file> <node>: the script of the node, as a shell would get it.
# shortcut: the attribute is read from one line, up to the quote that ends it.
script_of() {
  awk -v node="$2" '
    $0 ~ "^[[:space:]]*" node "[[:space:]]*\\[" { on = 1 }
    on && match($0, /script="([^"\\]|\\.)*"/) { s = substr($0, RSTART + 8, RLENGTH - 9); gsub(/\\"/, "\"", s); print s; exit }
    on && /\][[:space:]]*$/ { exit }
  ' "$1"
}
check "edges: a chain is taken apart, comments and labels read" \
  "$(printf 'a -> b -> c [label="x -> y"]  // c -> d\n  "q" -> a\n' > "$tmp/e.fabro"; edges "$tmp/e.fabro" | tr '\n' ';')" \
  'a b [label="x -> y"];b c [label="x -> y"];? ?;'
[[ -n "$(readable self-test "$(edges "$tmp/e.fabro")" 2>&1)" ]] || fail "readable: passes an edge with a quoted id"

# The ids that import the first and the last review: a pass begins before the one and ends
# after the other.
codex="$(sed -n 's/^ *\([A-Za-z_][A-Za-z0-9_]*\) *\[import="components\/codex-review\.fabro"\].*/\1/p' "$loop")"
coderabbit="$(sed -n 's/^ *\([A-Za-z_][A-Za-z0-9_]*\) *\[import="components\/coderabbit-review\.fabro"\].*/\1/p' "$loop")"
[[ -n "$codex" && -n "$coderabbit" ]] || fail "$loop: does not import the Codex and CodeRabbit reviews from components/"
all="$(edges "$loop")"
readable "$loop" "$all"
# A pass begins by recording the diff, the first and every later one, and the Codex review
# follows; the helper follows the last review.
check "$loop: a pass begins at the start and on the way back, nowhere else" \
  "$(awk '$2 == "begin"' <<<"$all" | sort)" "$(printf 'next begin [label="again"]\nstart begin' | sort)"
check "$loop: the Codex review follows the record of the diff, and only it" "$(awk '$1 == "begin"' <<<"$all")" "begin $codex"
check "$loop: the helper follows the last review, and only it" "$(awk '$2 == "next"' <<<"$all")" "$coderabbit next"
# Each label the helper prints has its edge. The exit carries a weight: where no label
# matches, Fabro takes the heaviest edge without a condition, then the first target by name,
# which without the weight is the way back.
check "$loop: again leads back to the start of a pass, done leaves, and nothing else leaves the helper" \
  "$(awk '$1 == "next"' <<<"$all" | sort)" "$(printf 'next begin [label="again"]\nnext done [label="done", weight=1]' | sort)"
check "$loop: the loop leaves through done alone" "$(awk '$2 == "exit"' <<<"$all")" "done exit"
grep -qE '^ *next +\[' "$loop" && sed -n '/^ *next *\[/,/\]$/p' "$loop" | grep -qF 'output_schema="routing"' \
  || fail "$loop: next is not a routing node"

# The nodes' own scripts: the helper when the image has it; else begin records nothing and next
# prints the label that ends the loop (a routing node that prints no routing object fails).
begin="$(script_of "$loop" begin)"
script="$(script_of "$loop" next)"
[[ "$begin" == *"fidfab-review-loop begin"* ]] || fail "$loop: begin does not run fidfab-review-loop begin (script: $begin)"
[[ "$script" == *fidfab-review-loop* ]] || fail "$loop: next does not run fidfab-review-loop (script: $script)"
mkdir -p "$tmp/old/bin"
for tool in bash sh; do ln -s "$(command -v "$tool")" "$tmp/old/bin/$tool"; done
check "$loop: an image without the helper begins a pass" \
  "$(cd "$tmp/old" && env -i PATH="$tmp/old/bin" sh -c "$begin" && echo ok)" ok
check "$loop: an image without the helper reviews once" \
  "$(cd "$tmp/old" && env -i PATH="$tmp/old/bin" sh -c "$script")" '{"preferred_next_label":"done"}'
d="$(sandbox node)"
ckpt "$d" review_loop.begin; ckpt "$d" review_loop.coderabbit.done
check "$loop: an image with the helper ends a pass nobody recorded" \
  "$(cd "$d" && PATH="$bin:$PATH" sh -c "$script" | tail -n 1)" "$(again 2)"
ckpt "$d" review_loop.next
(cd "$d" && PATH="$bin:$PATH" sh -c "$begin" >/dev/null)
ckpt "$d" review_loop.begin; ckpt "$d" review_loop.coderabbit.done
check "$loop: an image with the helper ends a pass that changed nothing" \
  "$(cd "$d" && PATH="$bin:$PATH" sh -c "$script" | tail -n 1)" "$(ended 2)"

# --- components/codex-review.fabro ------------------------------------------------------------
# Fabro ends a run whose node fails three times with the same error, so once a person went on
# without the independent review, the later passes must not call Gemini again.
cx=components/codex-review.fabro
all="$(edges "$cx")"
readable "$cx" "$all"
check "$cx: the review starts by asking whether it was skipped in this run" "$(awk '$1 == "start"' <<<"$all")" "start independent"
check "$cx: skipped in this run goes straight to the record of the skip, else to the reviewers" \
  "$(awk '$1 == "independent"' <<<"$all" | sort)" \
  "$(printf 'independent codex_up\nindependent skipped [condition="context.walls_independent=skipped"]' | sort)"
check "$cx: continuing at the gate goes to the record of the skip" \
  "$(awk '$1 == "blocked" && $2 == "skipped"' <<<"$all")" 'blocked skipped [label="[C] Continue without the independent review"]'
check "$cx: only the gate and that question lead to the skip" \
  "$(awk '$2 == "skipped"' <<<"$all" | cut -d' ' -f1 | sort | tr '\n' ' ')" "blocked independent "
d="$tmp/skip"; mkdir -p "$d/.fidfab"; : > "$d/.fidfab/run.env"
skip="$(script_of "$cx" skipped)"
check "$cx: the record of the skip sets the context key the review reads" \
  "$(cd "$d" && PATH="$bin:$PATH" sh -c "$skip")" '{"context_updates":{"walls_independent":"skipped"}}'
grep -q '^Independent review skipped' "$d/.fidfab/reviews/codex-review-response.md" \
  || fail "$cx: the skip is not in the review's response record"
sed -n '/^ *skipped *\[/,/\]$/p' "$cx" | grep -qF 'output_schema="routing"' \
  || fail "$cx: skipped is not a routing node, so its context update is not read"

# --- components/coderabbit-review.fabro -------------------------------------------------------
# Fabro ends a run whose node fails three times with the same error, over the whole run, so the
# nodes that call CodeRabbit route when it is down instead of failing: a retry at the gate, in
# any pass, spends nothing. And once a person went on without CodeRabbit, the later passes go
# straight to the built-in review.
cr=components/coderabbit-review.fabro
all="$(edges "$cr")"
readable "$cr" "$all"
# <node> <label when CodeRabbit is fine> <label when not> <next when fine> <next when not>
for spec in "check available down run wait" "recheck available down run blocked" "run complete blocked review blocked"; do
  read -r node fine notfine to_fine to_notfine <<<"$spec"
  sed -n "/^ *$node *\\[/,/\\]\$/p" "$cr" | grep -qF 'output_schema="routing"' \
    || fail "$cr: $node is not a routing node: a CodeRabbit that is down would fail it, and a third failure in the run ends it"
  # Each label has its edge; where none matches, the weight sends Fabro the way that does not
  # trust CodeRabbit; a node that fails anyway goes there too.
  check "$cr: the ways out of $node" "$(awk -v n="$node" '$1 == n' <<<"$all" | sort)" \
    "$(printf '%s %s [label="%s"]\n%s %s [label="%s", weight=1]\n%s %s [condition="outcome=failed"]' \
      "$node" "$to_fine" "$fine" "$node" "$to_notfine" "$notfine" "$node" "$to_notfine" | sort)"
  stub="$tmp/stub-$node"; mkdir -p "$stub"
  for code in 0 1; do
    printf '#!/bin/sh\necho "what CodeRabbit printed"\nexit %d\n' "$code" > "$stub/fidfab-coderabbit"; chmod +x "$stub/fidfab-coderabbit"
    if [[ $code == 0 ]]; then want="$fine"; else want="$notfine"; fi
    got="$(PATH="$stub:$PATH" sh -c "$(script_of "$cr" "$node")" 2>&1 && echo "exit 0")" || got="$got exit $?"
    check "$cr: $node when fidfab-coderabbit exits $code" "$(tail -n 2 <<<"$got" | tr '\n' ' ')" \
      "{\"preferred_next_label\":\"$want\"} exit 0 "
  done
done
check "$cr: the review starts by asking whether CodeRabbit is down in this run" "$(awk '$1 == "start"' <<<"$all")" "start up"
check "$cr: down in this run goes straight to the built-in review, else to CodeRabbit" \
  "$(awk '$1 == "up"' <<<"$all" | sort)" "$(printf 'up check\nup fallback [condition="context.walls_coderabbit=down"]' | sort)"
check "$cr: continuing at the gate records CodeRabbit down" \
  "$(awk '$1 == "blocked" && $2 == "down"' <<<"$all")" "blocked down [label=\"[C] Continue with Claude's built-in review\"]"
check "$cr: the gate leads to the built-in review only through that record" "$(awk '$2 == "fallback"' <<<"$all" | cut -d' ' -f1 | sort | tr '\n' ' ')" "down up "
check "$cr: the record is the context key the review reads" "$(sh -c "$(script_of "$cr" down)")" \
  '{"context_updates":{"walls_coderabbit":"down"}}'
sed -n '/^ *down *\[/,/\]$/p' "$cr" | grep -qF 'output_schema="routing"' || fail "$cr: down is not a routing node, so its context update is not read"

# --- scripts/sync-components.sh ---------------------------------------------------------------
# The loop graph imports components, so it is vendored beside the workflow graph, where its
# nested imports resolve their prompts, and not among the components.
grep -rnE 'import *= *"[^"]*components/review-loop\.fabro"' .fabro/workflows/*/workflow.fabro components/*.fabro \
  && fail "the review loop is imported from components/: import it as \"review-loop.fabro\", beside the workflow graph"
for w in small medium verify; do
  grep -qE '^ *[A-Za-z_][A-Za-z0-9_]* *\[import="review-loop\.fabro"\]' ".fabro/workflows/$w/workflow.fabro" \
    || fail "$w: does not import review-loop.fabro from beside its graph"
done
t="$tmp/vendored"; mkdir -p "$t"
scripts/sync-components.sh "$t" >/dev/null
cmp -s "$loop" "$t/review-loop.fabro" || fail "sync: the loop graph is not beside the workflow graph"
[[ ! -e "$t/components/review-loop.fabro" ]] || fail "sync: the loop graph is among the vendored components"
[[ -f "$t/components/codex-review.fabro" && -f "$t/components/prompts/partials/earlier-passes.md" ]] || fail "sync: the components or prompts are missing"
scripts/sync-components.sh --check "$t" 2>/dev/null || fail "sync --check: fails on a fresh copy"
stale() { # <what> <command to make the copy stale> <command to undo it>
  eval "$2"
  if scripts/sync-components.sh --check "$t" 2>/dev/null; then fail "sync --check: passes with $1"; fi
  eval "$3"
}
stale "a changed loop graph" 'echo "// edited" >> "$t/review-loop.fabro"' 'cp "$loop" "$t/review-loop.fabro"'
stale "no loop graph" 'rm "$t/review-loop.fabro"' 'cp "$loop" "$t/review-loop.fabro"'
stale "a loop graph among the components" 'cp "$loop" "$t/components/"' 'rm "$t/components/review-loop.fabro"'
stale "a changed component" 'echo "// edited" >> "$t/components/codex-review.fabro"' 'cp components/codex-review.fabro "$t/components/"'
scripts/sync-components.sh --check "$t" 2>/dev/null || fail "sync --check: fails after the copies were put back"

[[ $status -eq 0 ]] && echo "review loop: OK"
exit $status
