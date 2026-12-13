#!/usr/bin/env bash
# test-workflow-toml.sh — offline check that the workflows' workflow.toml files have not drifted
# apart.
#
# Policy: the workflow.toml of every workflow is one text. A workflow has of its own only its
# name, in the title and in the `fabro run` examples of the header, the description on the
# header's second line, and the default of plans_dir: docs/roadmap for `large`, which writes a
# roadmap, and docs/plans for the others. All else (the model, the inputs, the sandbox, the
# credentials, the GitHub permissions, the checkpoints, the hooks, and the comments on each) is
# the same in every file, so a change goes into all of them, and one made to a single file
# fails here. What the settings have to be is for other tests to say (validate-workflows.sh,
# test-logical-commits.sh, test-effort-levels.sh), but for the default of plans_dir, which the
# policy names: each file's [run.inputs] has its workflow's, as tomllib reads the file. And the
# description is the workflow's own: no two files have the same second line. The title and the
# first local and remote examples name the workflow, the directory the file lies in. No file
# has a placeholder of this test's, which would compare equal to the line where common writes
# it.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$here"

# What common puts in place of the default of plans_dir.
mark='<docs/roadmap in large, docs/plans in the others>'

# own_plans <workflow.toml>: the default of plans_dir the policy gives the file's workflow.
own_plans() {
  if [[ "$(basename "$(dirname "$1")")" == large ]]; then echo docs/roadmap; else echo docs/plans; fi
}

# own_line <workflow.toml>: the number of the line that has the file's default of plans_dir as
# the policy has it: a line `plans_dir = "<the workflow's>"`, indented or not, in either
# quotes, whose value, with the mark put in its place, is what tomllib then reads as plans_dir
# in [run.inputs]. A line that reads so in a multiline string or in another table is not it.
# Nothing when no line is, or tomllib cannot read the file (defaults reports that).
own_line() {
  python3 - "$1" "$(own_plans "$1")" "$mark" 2>/dev/null <<'EOF'
import re, sys, tomllib
path, plans, mark = sys.argv[1:]
lines = open(path, encoding="utf-8", newline="").read().split("\n")
key = re.compile("[ \t]*plans_dir[ \t]*=[ \t]*([\"'])" + re.escape(plans) + r"\1")
for i, line in enumerate(lines):
    m = key.match(line)
    if not m:
        continue
    lines[i] = line[:m.end(1)] + mark + line[m.end(1) + len(plans):]
    try:
        if tomllib.loads("\n".join(lines))["run"]["inputs"]["plans_dir"] == mark:
            print(i + 1)
            break
    except Exception:
        pass
EOF
}

# common <workflow.toml>: the file with what is the workflow's own replaced by a placeholder
# that says what belongs there, the workflow being the directory the file lies in. Only what
# is as the policy has it is replaced: a title or an example that names another workflow, a
# second line that is no description and a plans_dir that is not the workflow's, or not the
# default in [run.inputs], stay as they are, and so differ. Of plans_dir only the value
# between its quotes is replaced, on the line own_line names, so its quotes, indentation,
# spacing and comment are compared too, and so is a line that reads like it in a multiline
# string. A key spelled any other way (a quoted name, a dotted key) is not recognised, and so
# differs, never passes. The name is replaced whole (`small`, not the `small` of
# `small-old`), and only in the title and the two examples of the header, the comments and
# blank lines the file begins with: its first `fabro run` that names no repository and its
# first that names fideus-labs/fidfab. Any other `fabro run`, in the header or below it, is
# text like any other, the same in every file, and `medium` is a reasoning effort too. awk
# ends every line it prints with a newline, so a file without one at its end gets a line that
# says so.
common() {
  local name plans
  name="$(basename "$(dirname "$1")")"
  plans="$(own_plans "$1")"
  awk -v name="$name" -v plans="$plans" -v mark="$mark" -v line="$(own_line "$1")" '
    # named replaces the name in a line that begins with <before> and the name, the name
    # whole: a space, a tab or the end of the line after it, not more of a word.
    function named(before,    n, after) {
      n = length(before name)
      after = substr($0, n + 1, 1)
      if (substr($0, 1, n) == before name && (after == "" || after == " " || after == "\t"))
        $0 = before "<the name of the workflow>" substr($0, n + 1)
    }
    NR == 1 && $0 == "# fidfab `" name "`" { $0 = "# fidfab `<the name of the workflow>`" }
    NR == 2 && /^# [^[:space:]]/ { $0 = "# <a description of the workflow>" }
    !/^[ \t]*(#|$)/ { body = 1 }
    !body && /^#   fabro run / {
      if (index($0, "#   fabro run fideus-labs/fidfab:") == 1) { if (!remotes++) named("#   fabro run fideus-labs/fidfab:") }
      else if (!locals++) named("#   fabro run ")
    }
    NR == line + 0 && match($0, /^[ \t]*plans_dir[ \t]*=[ \t]*["\047]/) {
      $0 = substr($0, 1, RLENGTH) mark substr($0, RLENGTH + length(plans) + 1)
    }
    { print }
  ' "$1"
  [[ -z "$(tail -c 1 "$1")" ]] || echo "<no newline at end of file>"
}

# check_same <workflow.toml...>: a "FAIL: ..." line, then the diff of the common texts, for
# every file whose common text is not that of the first. Drift in the first file therefore
# shows as the same diff for each of the others.
check_same() {
  local first="$1" f differs
  shift
  for f in "$@"; do
    differs="$(diff -u --label "$first" --label "$f" <(common "$first") <(common "$f"))" && continue
    echo "FAIL: $f differs from $first beyond its name, its description and its plans_dir:"
    printf '%s\n' "$differs"
  done
}

# defaults <workflow.toml...>: a "FAIL: ..." line for every file whose [run.inputs] does not
# have its workflow's default of plans_dir, as tomllib reads the file, or in which common does
# not replace exactly one line. check_same passes four files with one other default, which
# fail here on the value; a default common does not recognise fails on the count.
defaults() {
  local f plans value n
  for f in "$@"; do
    plans="$(own_plans "$f")"
    if ! value="$(python3 -c 'import json, sys, tomllib
print(json.dumps(tomllib.load(open(sys.argv[1], "rb")).get("run", {}).get("inputs", {}).get("plans_dir")))' "$f")"; then
      echo "FAIL: $f: python3 could not read it with tomllib (its error is above)"
      continue
    fi
    n="$(common "$f" | grep -cF "$mark")" || true
    [[ "$value" == "\"$plans\"" && "$n" == 1 ]] \
      || echo "FAIL: $f: plans_dir in [run.inputs] is $value, on $n lines common replaces; the workflow's is \"$plans\", on one"
  done
}

# described <workflow.toml...>: a "FAIL: ..." line for every file whose second line is that of
# a file before it. common replaces any description, so check_same passes one copied from
# another workflow, and files that all have none.
described() {
  local f g
  for f in "$@"; do
    for g in "$@"; do
      [[ "$g" != "$f" ]] || break
      [[ "$(sed -n 2p "$f")" != "$(sed -n 2p "$g")" ]] || { echo "FAIL: $f: its second line is that of $g"; break; }
    done
  done
}

# titled <workflow.toml...>: a "FAIL: ..." line for every file in which common does not
# replace the name three times: in the title and in its first local and first remote example.
# check_same passes four files that all name another workflow there, or all name none.
titled() {
  local f n
  for f in "$@"; do
    n="$(common "$f" | grep -cF '<the name of the workflow>')" || true
    [[ "$n" == 3 ]] \
      || echo "FAIL: $f: names $(basename "$(dirname "$f")") in $n of the title and its first local and remote examples, not in all three"
  done
}

# placeheld <workflow.toml...>: a "FAIL: ..." line for every file that has a placeholder
# common writes. common leaves the line as it is, so check_same passes a title or an example
# that has the placeholder where the others have their name.
placeheld() {
  local f
  for f in "$@"; do
    if grep -qF -e '<the name of the workflow>' -e '<a description of the workflow>' -e "$mark" \
      -e '<no newline at end of file>' "$f"; then
      echo "FAIL: $f: has a placeholder of test-workflow-toml.sh, which compares equal to what it stands for"
    fi
  done
}

# tomlless <dir>: the name of every workflow in <dir>, a directory with a workflow.fabro, that
# has no workflow.toml.
tomlless() {
  local g
  for g in "$1"/*/workflow.fabro; do
    [[ -f "${g%.fabro}.toml" ]] || basename "$(dirname "$g")"
  done
}

# has_tomllib: nothing when python3 has tomllib (Python 3.11 or later), which own_line and
# defaults run; else Python's error, a "FAIL: ..." line and status 1. own_line discards
# Python's errors, so without this the self-test would fail on its fixtures, not on Python.
has_tomllib() {
  python3 -c 'import tomllib' && return
  echo "FAIL: test-workflow-toml.sh needs python3 with tomllib (Python 3.11 or later; its error is above)"
  return 1
}

# Self-test on fixtures, one case per directory.
fix="$(mktemp -d)"; trap 'rm -rf "$fix"' EXIT
# python3 first: without tomllib the test ends here and says so. A python3 that fails, as
# one without tomllib does, fails has_tomllib.
has_tomllib >&2 || exit 1
mkdir "$fix/bin"; printf '#!/bin/sh\nexit 1\n' > "$fix/bin/python3"; chmod +x "$fix/bin/python3"
if got="$(PATH="$fix/bin:$PATH" has_tomllib 2>/dev/null)" \
  || [[ "$got" != "FAIL: test-workflow-toml.sh needs python3 with tomllib"* ]]; then
  echo "FAIL: self-test of python3; got:" >&2; echo "$got" >&2; exit 1
fi
# toml <case> <workflow> [<sed script>]: a short workflow.toml as <workflow> has it, with the
# lines of its own and the kinds of line the rest is made of, edited by the script.
toml() {
  local plans=docs/plans
  [[ "$2" == large ]] && plans=docs/roadmap
  mkdir -p "$fix/$1/$2"
  sed "${3:-}" > "$fix/$1/$2/workflow.toml" <<EOF
# fidfab \`$2\`
# What $2 does, on a line of its own.
#
# Run it from a checkout, or reference it remotely:
#   fabro run $2 --environment fidfab --goal "task"
#   fabro run fideus-labs/fidfab:$2 --environment fidfab --goal-file task.md
_version = 1

# Gemini runs at medium reasoning effort.
[run.model.controls]
reasoning_effort = "medium"

[run.inputs]
# Directory for planning artifacts.
plans_dir = "$plans"
draft_pr = "false"

[run.integrations.github.permissions]
contents = "write"  # clone, push
checks   = "read"   # check runs

[[run.hooks]]
event  = "run_complete"
script = "fidfab-history-tree trim"
EOF
}
# The files as they are meant to be: each with its name, its description and its plans_dir,
# and `medium` with the reasoning effort that is not its name.
for w in large medium small verify; do toml ok "$w"; done
# A setting, a comment, a line dropped: the file that has it fails.
toml setting medium; toml setting small 's/^checks   = "read" /checks   = "write"/'
toml comment medium; toml comment small 's/^# Directory for planning artifacts\.$/# Directory for the plans./'
toml dropped medium; toml dropped small '/^draft_pr/d'
# A copy of another workflow's file, or of one line of its header that names it.
toml copied medium;  toml copied small  's/small/medium/g'
toml title medium;   toml title small   '1s/small/medium/'
toml example medium; toml example small '5s/fabro run small /fabro run medium /'
toml remote medium;  toml remote small  '6s/fidfab:small /fidfab:medium /'
# Each example with its workflow's name and more after it, the same in every file: it names
# no workflow, so it differs.
for w in large medium small; do toml renamed "$w" "5s/fabro run $w /fabro run $w-old /;6s/fidfab:$w /fidfab:$w-old /"; done
# An example that ends at the name, and one with a tab after it, in every file: the name is
# whole there too, so it passes.
for w in medium small; do toml whole "$w" "5s/fabro run $w .*/fabro run $w/;6s/fidfab:$w /fidfab:$w"$'\t'"/"; done
# A `fabro run` below the header is compared as it is: the same in every file passes, each
# workflow's own name fails, even in files whose header has no example of its kind.
for w in medium small; do toml body "$w" '/^_version/a\
#   fabro run small -I draft_pr=true'; done
for w in medium small; do toml own "$w" "5d
/^_version/a\\
#   fabro run $w -I draft_pr=true"; done
# The title again below the first line, each file with its workflow's: it differs.
for w in medium small; do toml retitled "$w" "/^_version/a\\
# fidfab \`$w\`"; done
# A third example of each kind in the header, the same in every file, is compared as it is
# too: it passes in the workflow it names.
for w in medium verify; do toml third "$w" '6a\
#   fabro run verify -I draft_pr=true\
#   fabro run fideus-labs/fidfab:verify -I draft_pr=true'; done
# The same wrong name in the title and the examples of every file: check_same passes it, titled
# fails it.
for w in large medium small verify; do toml nonexistent "$w" "1s/$w/nonexistent/;5s/run $w /run nonexistent /;6s/fidfab:$w /fidfab:nonexistent /"; done
# The placeholder of the name in place of the name: check_same passes it, placeheld fails it,
# and the other placeholders written into a file.
toml placeholder medium
toml placeholder small '1s/small/<the name of the workflow>/;5s/run small /run <the name of the workflow> /'
toml written large "/^_version/a\\
# $mark"
toml written medium '/^_version/a\
# <a description of the workflow>'
toml written verify '/^_version/a\
# <no newline at end of file>'
# No description.
toml blank medium; toml blank small '2s/.*/#/'
# Another workflow's description, and no description in any file: check_same passes both, and
# described fails them.
toml described medium; toml described small '2s/small/medium/'
for w in large medium small verify; do toml undescribed "$w" '2s/.*/#/'; done
# The plans_dir of another workflow: the roadmap's outside large, and the plans' in large.
toml plans medium;  toml plans small 's|^plans_dir = .*|plans_dir = "docs/roadmap"|'
toml roadmap large 's|^plans_dir = .*|plans_dir = "docs/plans"|'; toml roadmap small; toml roadmap verify
# A plans_dir of no workflow, as long as the workflow's own.
toml notes medium; toml notes small 's|^plans_dir = .*|plans_dir = "docs/notes"|'
# The workflow's own plans_dir with more after it, the same in every file: not the workflow's,
# so it differs.
for w in large medium small; do toml suffix "$w" 's|^plans_dir = "\([^"]*\)"|plans_dir = "\1-old"|'; done
# The spacing and the comment of plans_dir are compared: the same pass, others fail.
for w in large medium; do toml annotated "$w" 's|^plans_dir = \("[^"]*"\)$|plans_dir   = \1  # where the plans go|'; done
toml annotated small 's|^plans_dir = \("[^"]*"\)$|plans_dir = \1  # where the plans go|'
toml annotated verify 's|^plans_dir = \("[^"]*"\)$|plans_dir   = \1  # where plans go|'
# A plans_dir in single quotes, TOML's literal string: the same pass, and the quotes are
# compared.
for w in large medium; do toml quoted "$w" "s|^plans_dir = \"\\(.*\\)\"|plans_dir = '\\1'|"; done
toml quoted small
# A plans_dir outside [run.inputs], each file with its workflow's: not the default, so it differs.
toml outside large '/^\[run\.integrations/a\
plans_dir = "docs/roadmap"'
toml outside medium '/^\[run\.integrations/a\
plans_dir = "docs/plans"'
toml outside small '/^\[run\.integrations/a\
plans_dir = "docs/plans"'
# A plans_dir in a table under [run.inputs], each file with its workflow's: it differs too.
for w in large medium small; do
  p=docs/plans; [[ "$w" == large ]] && p=docs/roadmap
  toml nested "$w" "/^draft_pr/a\\
[run.inputs.extra]\\
plans_dir = \"$p\""
done
# An indented [run.inputs] and plans_dir are found, and their indentation is compared: the
# same passes, another fails.
for w in large medium; do toml indented "$w" 's/^\[run\.inputs\]/  &/;s/^plans_dir/    &/'; done
toml indented small 's/^\[run\.inputs\]/  &/;s/^plans_dir/  &/'
# An indented header ends [run.inputs] too: a plans_dir under it, each file with its
# workflow's, differs.
for w in large medium small; do
  p=docs/plans; [[ "$w" == large ]] && p=docs/roadmap
  toml table "$w" "s/^\[run\.integrations/  &/
/^  \[run\.integrations/a\\
plans_dir = \"$p\""
done
# Blank lines in the header, before the examples, one of them spaces: the header goes on to the
# first line that is neither a comment nor blank, so the same in two files passes, and one
# without them fails.
for w in large medium; do toml spaced "$w" '4s/$/\
\
  /'; done; toml spaced small
# The same multiline string in every file, before the default, with a line that reads like a
# default of plans_dir: it is no default, so it passes.
for w in large medium small verify; do toml verbatim "$w" '/^plans_dir/i\
template = """\
plans_dir = "docs/plans"\
"""'; done
# The default under a key spelled otherwise, here quoted: tomllib reads it, but common does not
# recognise it, so large and the others differ, and defaults fails each file on the count.
for w in large medium; do toml spelled "$w" 's/^plans_dir =/"plans_dir" =/'; done
# No newline at the end of the file.
toml eof medium; toml eof small; printf '%s' "$(cat "$fix/eof/small/workflow.toml")" > "$fix/eof.toml"
mv "$fix/eof.toml" "$fix/eof/small/workflow.toml"
# Drift in the first file: every other file fails.
toml first large 's/^contents = "write"/contents = "read" /'; toml first medium; toml first small
# One other plans_dir in every file, which check_same passes and defaults fails; a copy of each
# workflow's own in a multiline string beside it, which check_same fails and defaults passes;
# and the default moved into one, which both fail.
for w in large medium small verify; do toml same "$w" 's|^plans_dir = .*|plans_dir = "docs/notes"|'; done
for w in large medium small; do
  p=docs/plans; [[ "$w" == large ]] && p=docs/roadmap
  toml string "$w" "/^plans_dir/a\\
template = \"\"\"\\
plans_dir = \"$p\"\\
\"\"\""
done
for w in large medium small; do toml lost "$w" '/^plans_dir/i\
template = """
/^plans_dir/a\
"""'; done
got="$(cd "$fix" && for c in ok setting comment dropped copied title example remote renamed whole body own retitled third nonexistent placeholder blank described undescribed plans roadmap notes suffix annotated quoted outside nested indented table spaced verbatim spelled eof first same string lost; do
  echo "$c:$(check_same "$c"/*/workflow.toml | sed -n 's|^FAIL: [^/]*/\([^/]*\)/workflow.toml differs from .*| \1|p' | tr -d '\n')"
done)"
want="ok:
setting: small
comment: small
dropped: small
copied: small
title: small
example: small
remote: small
renamed: medium small
whole:
body:
own: small
retitled: small
third:
nonexistent:
placeholder:
blank: small
described:
undescribed:
plans: small
roadmap: small verify
notes: small
suffix: medium small
annotated: small verify
quoted: small
outside: medium small
nested: medium small
indented: small
table: medium small
spaced: small
verbatim:
spelled: medium
eof: small
first: medium small
same:
string: medium small
lost: medium small"
[[ "$got" == "$want" ]] || { echo "FAIL: self-test; got:" >&2; echo "$got" >&2; exit 1; }
# defaults fails the file without its workflow's plans_dir, and every file of same, lost and
# spelled.
got="$(cd "$fix" && for c in ok roadmap notes quoted same string lost verbatim spelled; do
  echo "$c:$(defaults "$c"/*/workflow.toml | sed -n 's|^FAIL: [^/]*/\([^/]*\)/workflow.toml: .*| \1|p' | tr -d '\n')"
done)"
want="ok:
roadmap: large
notes: small
quoted:
same: large medium small verify
string:
lost: large medium small
verbatim:
spelled: large medium"
[[ "$got" == "$want" ]] || { echo "FAIL: self-test of the defaults; got:" >&2; echo "$got" >&2; exit 1; }
# A file tomllib cannot read fails as such, not as a wrong plans_dir.
toml broken medium; toml broken small 's/^_version = 1$/_version =/'
got="$(cd "$fix" && defaults broken/*/workflow.toml 2>/dev/null)"
[[ "$got" == "FAIL: broken/small/workflow.toml: python3 could not read it with tomllib"* ]] \
  || { echo "FAIL: self-test of an unreadable file; got:" >&2; echo "$got" >&2; exit 1; }
# titled fails the file whose title or first example of either kind does not name its
# workflow, and every file of nonexistent.
got="$(cd "$fix" && for c in ok title example remote renamed own whole third nonexistent; do
  echo "$c:$(titled "$c"/*/workflow.toml | sed -n 's|^FAIL: [^/]*/\([^/]*\)/workflow.toml: .*| \1|p' | tr -d '\n')"
done)"
want="ok:
title: small
example: small
remote: small
renamed: large medium small
own: medium small
whole:
third:
nonexistent: large medium small verify"
[[ "$got" == "$want" ]] || { echo "FAIL: self-test of the names; got:" >&2; echo "$got" >&2; exit 1; }
# described fails the file with another's description, and every file after the first when
# none has one.
got="$(cd "$fix" && for c in ok blank described undescribed; do
  echo "$c:$(described "$c"/*/workflow.toml | sed -n 's|^FAIL: [^/]*/\([^/]*\)/workflow.toml: .*| \1|p' | tr -d '\n')"
done)"
want="ok:
blank:
described: small
undescribed: medium small verify"
[[ "$got" == "$want" ]] || { echo "FAIL: self-test of the descriptions; got:" >&2; echo "$got" >&2; exit 1; }
# placeheld fails a file with a placeholder, and not one at whose end common writes the last.
got="$(cd "$fix" && for c in ok eof placeholder written; do
  echo "$c:$(placeheld "$c"/*/workflow.toml | sed -n 's|^FAIL: [^/]*/\([^/]*\)/workflow.toml: .*| \1|p' | tr -d '\n')"
done)"
want="ok:
eof:
placeholder: small
written: large medium verify"
[[ "$got" == "$want" ]] || { echo "FAIL: self-test of the placeholders; got:" >&2; echo "$got" >&2; exit 1; }
# The diff says what differs: the line as the first file has it and as the other has it.
got="$(cd "$fix" && check_same setting/*/workflow.toml)"
want='FAIL: setting/small/workflow.toml differs from setting/medium/workflow.toml beyond its name, its description and its plans_dir:
--- setting/medium/workflow.toml
+++ setting/small/workflow.toml
-checks   = "read"   # check runs
+checks   = "write"  # check runs'
[[ "$(grep -E '^(FAIL|---|\+\+\+|[-+]checks)' <<<"$got")" == "$want" ]] \
  || { echo "FAIL: self-test of the diff; got:" >&2; echo "$got" >&2; exit 1; }
# A workflow is a directory with a graph: of a graph with its file, a graph without one and a
# file without a graph, the second is missing its workflow.toml.
toml graphs small; toml graphs medium; mkdir -p "$fix/graphs/huge"
touch "$fix/graphs/small/workflow.fabro" "$fix/graphs/huge/workflow.fabro"
got="$(tomlless "$fix/graphs")"
[[ "$got" == huge ]] || { echo "FAIL: self-test of the missing files; got:" >&2; echo "$got" >&2; exit 1; }

status=0
fail() { echo "FAIL: $*" >&2; status=1; }

# Every workflow has its workflow.toml, the files are one text, and each has its plans_dir, its
# own description, its name and no placeholder.
while read -r w; do fail "$w: the workflow has no workflow.toml"; done < <(tomlless .fabro/workflows)
tomls=(.fabro/workflows/*/workflow.toml)
out="$(check_same "${tomls[@]}"; defaults "${tomls[@]}"; titled "${tomls[@]}"; described "${tomls[@]}"; placeheld "${tomls[@]}")"
[[ -z "$out" ]] || { printf '%s\n' "$out" >&2; status=1; }

[[ $status -eq 0 ]] && echo "workflow.toml: ${#tomls[@]} workflows OK"
exit $status
