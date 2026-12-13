#!/usr/bin/env bash
# test-review-wrappers.sh — host-side check of the Codex and CodeRabbit wrappers. They restore
# their credentials from the secrets when the sandbox lacks them, as after `fabro fork`: the
# fork starts in a fresh sandbox, and fidfab-bootstrap ran in the parent's. And
# `fidfab-coderabbit review` fails unless CodeRabbit finished the review, so that a usage
# limit stops the workflow at a gate. Stubbed codex-acp and coderabbit; the repository's
# fidfab-bootstrap does the restoring.
set -euo pipefail
cd "$(dirname "$0")/.."
bin="$PWD/docker/rootfs/usr/local/bin"
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/stub"

# codex-acp prints the auth.json it finds, or answers one request with $ACP_ANSWER; coderabbit is logged in once
# `auth login` ran.
cat > "$tmp/stub/codex-acp" <<'EOF'
#!/bin/sh
if [ -n "$ACP_SPLIT" ]; then printf '{"t":"\303'; sleep 0.2; printf '\251"}\n'  # one character, two writes
elif [ -n "$ACP_ANSWER" ]; then read -r _; echo "$ACP_ANSWER"
else cat "$CODEX_HOME/auth.json"; fi
EOF
cat > "$tmp/stub/coderabbit" <<'EOF'
#!/bin/sh
case "$1 $2" in
  "auth login") touch "$HOME/logged-in"; echo login >> "$HOME/calls" ;;
  "review --agent") printf '%s\n' "$CR_REVIEW"; echo "$*" > "$HOME/review-args" ;;
  "auth status") if [ -e "$HOME/logged-in" ]; then echo '{"status":"authenticated","authenticated":true}'
                 else echo '{"status":"not_authenticated","authenticated":false}'; fi ;;
esac
EOF
chmod +x "$tmp/stub/codex-acp" "$tmp/stub/coderabbit"

fail=0
check() { if [[ "$2" == "$3" ]]; then echo "ok   $1"; else echo "FAIL $1: got '$2', want '$3'"; fail=1; fi; }
# run HOME [VAR=value...] -- COMMAND...: in HOME, with no host credentials.
run() {
  local home="$1" envs=(); shift
  while [[ "$1" != -- ]]; do envs+=("$1"); shift; done; shift
  (cd "$home" && env -i PATH="$tmp/stub:$bin:$PATH" HOME="$home" "${envs[@]}" "$@" 2>/dev/null)
}
mkdir -p "$tmp"/h{1,2,3,4,5,6,7}/.codex; touch "$tmp/h3/logged-in"
echo renewed > "$tmp/h2/.codex/auth.json"; echo renewed > "$tmp/h5/.codex/auth.json"

secret="$(printf '{"OPENAI_API_KEY":"sk-test"}' | base64 -w0)"
check "codex: auth.json written from the secret, stdout left to ACP" \
  "$(run "$tmp/h1" CODEX_AUTH_JSON_B64="$secret" -- fidfab-codex-acp)" '{"OPENAI_API_KEY":"sk-test"}'
check "codex: auth.json is private" "$(stat -c %a "$tmp/h1/.codex/auth.json")" 600
check "codex: an auth.json Codex renewed is kept" \
  "$(run "$tmp/h5" CODEX_AUTH_JSON_B64="$secret" -- fidfab-codex-acp)" renewed
check "coderabbit: logs in again from the key, Codex's auth.json untouched" \
  "$(run "$tmp/h2" CODERABBIT_API_KEY=cr-test CODEX_AUTH_JSON_B64="$secret" -- fidfab-coderabbit available
     cat "$tmp/h2/calls" "$tmp/h2/.codex/auth.json")" \
  "$(printf 'coderabbit: available\nlogin\nrenewed')"
check "coderabbit: logged in already, no second login" \
  "$(run "$tmp/h3" CODERABBIT_API_KEY=cr-test -- fidfab-coderabbit available; cat "$tmp/h3/calls" 2>/dev/null || true)" \
  "coderabbit: available"
check "coderabbit: not_authenticated without a key is unavailable" \
  "$(run "$tmp/h4" -- fidfab-coderabbit available || echo "exit $?")" "exit 1"

# Fabro authenticates an agent that advertises sign-in methods, by API key only: signed in, Codex advertises none.
answer='{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1,"authMethods":[{"id":"api-key"}]}}'
echo renewed > "$tmp/h6/.codex/auth.json"
check "codex: signed in, initialize advertises no sign-in method" \
  "$(echo '{"id":1,"method":"initialize"}' | run "$tmp/h6" ACP_ANSWER="$answer" -- fidfab-codex-acp)" \
  '{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":1,"authMethods":[]}}'
check "codex: signed in, a character split across two writes arrives whole" \
  "$(run "$tmp/h6" ACP_SPLIT=1 -- fidfab-codex-acp)" '{"t":"é"}'
check "codex: not signed in, initialize keeps its sign-in methods" \
  "$(echo '{"id":1,"method":"initialize"}' | run "$tmp/h7" ACP_ANSWER="$answer" -- fidfab-codex-acp)" "$answer"

done_line='{"type":"complete","status":"review_completed","findings":0}'
check "coderabbit review: a finished review is saved and passes" \
  "$(run "$tmp/h1" CR_REVIEW="$done_line" -- fidfab-coderabbit review >/dev/null && cat "$tmp/h1/.fidfab/reviews/coderabbit.md")" \
  "$done_line"
check "coderabbit review: a review a usage limit ended fails" \
  "$(run "$tmp/h1" CR_REVIEW='{"type":"error","phase":"review","status":"rate_limited"}' -- fidfab-coderabbit review >/dev/null || echo "exit $?")" \
  "exit 1"

# The review starts from run.env's merge base when it is a commit of the branch (a fork has no local fidlab-scored),
# else from the base branch.
git -C "$tmp/h1" init -q && git -C "$tmp/h1" -c user.name=t -c user.email=t@t commit -q --allow-empty -m base
mkdir -p "$tmp/h1/.fidfab" && printf 'FIDFAB_BASE_BRANCH=fidlab-scored\nFIDFAB_MERGE_BASE=%s\n' "$(git -C "$tmp/h1" rev-parse HEAD)" > "$tmp/h1/.fidfab/run.env"
run "$tmp/h1" CR_REVIEW="$done_line" -- fidfab-coderabbit review >/dev/null
check "coderabbit review: from the merge base's commit, beside this branch when the base branch is not here" \
  "$(cat "$tmp/h1/review-args")" "review --agent --base $(git -C "$tmp/h1" branch --show-current) --base-commit $(git -C "$tmp/h1" rev-parse HEAD)"
printf 'FIDFAB_BASE_BRANCH=fidlab-scored\nFIDFAB_MERGE_BASE=%040d\n' 0 > "$tmp/h1/.fidfab/run.env"
run "$tmp/h1" CR_REVIEW="$done_line" -- fidfab-coderabbit review >/dev/null
check "coderabbit review: from the base branch when the merge base is no commit here" \
  "$(cat "$tmp/h1/review-args")" "review --agent --base fidlab-scored"

# fidfab-walls: a wall is down when CodeRabbit is logged out or no independent reviewer answers; Claude down fails the verdict too.
walls() { # HOME WALLS_THAT_ANSWER...: the verdict's exit status and its reviewer line
  local home="$1"; shift
  run "$home" -- fidfab-walls coderabbit >/dev/null
  for w in "$@"; do mkdir -p "$home/.fidfab/walls"; echo ok > "$home/.fidfab/walls/$w"; done
  for w in claude codex gemini; do [[ -f "$home/.fidfab/walls/$w" ]] || run "$home" -- fidfab-walls down "$w" >/dev/null; done
  run "$home" -- fidfab-walls verdict >/dev/null && echo up || echo down
  grep 'Independent review by' "$home/.fidfab/reviews/preflight.md"
}
mkdir -p "$tmp"/w{1,2,3,4,5}; touch "$tmp"/w{1,3,4,5}/logged-in
check "walls: all answer" "$(walls "$tmp/w1" claude codex gemini)" "$(printf 'up\n- Independent review by: Codex')"
check "walls: CodeRabbit logged out is a wall down" "$(walls "$tmp/w2" claude codex gemini | head -1)" "down"
check "walls: Codex down, Gemini reviews in its place" "$(walls "$tmp/w3" claude gemini)" "$(printf 'up\n- Independent review by: Gemini')"
check "walls: no independent reviewer is a wall down" "$(walls "$tmp/w4" claude)" "$(printf 'down\n- Independent review by: none')"
check "walls: Claude not answering fails the verdict, every wall up" "$(walls "$tmp/w5" codex gemini)" "$(printf 'down\n- Independent review by: Codex')"
check "walls: the record says Claude is down" "$(grep Claude "$tmp/w5/.fidfab/reviews/preflight.md")" "- Claude: down"
echo ok > "$tmp/w4/.fidfab/walls/codex"
# Not Gemini: context.walls_gemini says that Gemini failed earlier in the run (preflight.fabro).
check "walls: a fresh check sets Claude and Codex up in the run context, and keeps Gemini's" "$(run "$tmp/w4" -- fidfab-walls coderabbit)" \
  '{"context_updates":{"walls_claude":"up","walls_codex":"up"}}'
check "walls: a re-check never reads an earlier answer" "$(ls "$tmp/w4/.fidfab/walls")" "coderabbit"
check "walls: Codex down is set in the run context, for codex-review.fabro" \
  "$(run "$tmp/w4" -- fidfab-walls down codex)" '{"context_updates":{"walls_codex":"down"}}'
check "walls: Gemini down is set in the run context" \
  "$(run "$tmp/w4" -- fidfab-walls down gemini; cat "$tmp/w4/.fidfab/walls/gemini")" \
  "$(printf '%s\n%s' '{"context_updates":{"walls_gemini":"down"}}' down)"
echo ok > "$tmp/w4/.fidfab/walls/gemini"
check "walls: a Gemini probe that answered with its marker leaves Gemini up" \
  "$(run "$tmp/w4" -- fidfab-walls answered gemini)" '{"context_updates":{"walls_gemini":"up"}}'
echo skipped > "$tmp/w4/.fidfab/walls/gemini"  # preflight's gemini_skipped
check "walls: answered keeps the marker of a Gemini probe a re-check skipped, which routes as down" \
  "$(run "$tmp/w4" -- fidfab-walls answered gemini; cat "$tmp/w4/.fidfab/walls/gemini")" \
  "$(printf '%s\n%s' '{"context_updates":{"walls_gemini":"down"}}' skipped)"
for sub in down answered; do
  run "$tmp/w4" -- fidfab-walls "$sub" deepseek >/dev/null 2>&1 && st=0 || st=$?
  check "walls: $sub rejects the retired DeepSeek wall" "$st" 64
done
# Its usage is a fixed line range of its header comment, which goes stale when the header grows.
check "walls: an unknown subcommand prints the whole header comment" \
  "$(run "$tmp/w4" -- fidfab-walls nonsense; echo "exit $?")" \
  "$(awk 'NR > 1 && !/^#/ { exit } NR > 1' "$bin/fidfab-walls"; echo 'exit 64')"
echo ok > "$tmp/w4/.fidfab/walls/codex"
check "walls: a probe that answered with its marker leaves Codex up" \
  "$(run "$tmp/w4" -- fidfab-walls answered codex)" '{"context_updates":{"walls_codex":"up"}}'
rm "$tmp/w4/.fidfab/walls/codex"
check "walls: a probe that ended well without its marker records Codex down, for the verdict and the routing" \
  "$(run "$tmp/w4" -- fidfab-walls answered codex; cat "$tmp/w4/.fidfab/walls/codex")" \
  "$(printf '%s\n%s' '{"context_updates":{"walls_codex":"down"}}' down)"
run "$tmp/w4" -- fidfab-walls continued
check "walls: running with a wall down is recorded" "$(tail -1 "$tmp/w4/.fidfab/reviews/preflight.md")" \
  "**A person chose to run with the walls above down.**"
# preflight.fabro on an image older than the Gemini wall. Its fidfab-walls is this one with DeepSeek
# in Gemini's place, a fresh check that sets DeepSeek up, an answered that overwrites every marker
# but "ok", and no name for a skipped probe (that, the comments and the usage range are all that changed): it
# exits 64 on gemini, and its verdict reads DeepSeek's marker. gemini_down must not
# fail (the graph's on_failure="exit" would end the run although Codex answers) and must record
# Gemini down, and the verdict must pass on Gemini's answer and name Gemini.
node_script() { # NODE: the script= of that node of components/preflight.fabro, unquoted
  awk -v node="$1" '$0 ~ "^ *" node " *\\[" && match($0, /script="([^"\\]|\\.)*"/) {
    s = substr($0, RSTART + 8, RLENGTH - 9); gsub(/\\"/, "\"", s); print s }' components/preflight.fabro
}
gemini_down="$(node_script gemini_down)" gemini_skipped="$(node_script gemini_skipped)" verdict="$(node_script verdict)"
mkdir -p "$tmp/w6/.fidfab" "$tmp/oldimage"; touch "$tmp/w6/.fidfab/run.env"
sed '/== skipped ]]/d; s/\[\[ -f "\$walls\/\$2" \]\]/[[ "$(state "$2")" == ok ]]/
     s/gemini/deepseek/g; s/Gemini/DeepSeek/g
     s/"walls_codex":"up"}}/"walls_codex":"up","walls_deepseek":"up"}}/' "$bin/fidfab-walls" > "$tmp/oldimage/fidfab-walls"
chmod +x "$tmp/oldimage/fidfab-walls"
check "walls: preflight's gemini_down records Gemini down" \
  "$(run "$tmp/w6" -- sh -c "$gemini_down"; cat "$tmp/w6/.fidfab/walls/gemini")" \
  "$(printf '%s\n%s' '{"context_updates":{"walls_gemini":"down"}}' down)"
echo ok > "$tmp/w6/.fidfab/walls/gemini"  # a probe that failed after it answered
check "walls: preflight's gemini_down routes on an image whose fidfab-walls knows no Gemini, and records Gemini down" \
  "$(run "$tmp/w6" PATH="$tmp/oldimage:$bin:$PATH" -- sh -c "$gemini_down" && echo "exit 0"; cat "$tmp/w6/.fidfab/walls/gemini")" \
  "$(printf '%s\n%s\n%s' '{"context_updates":{"walls_gemini":"down"}}' 'exit 0' down)"
# Fabro ends a run at a node's third failure with the same error, and a project without access to
# Neon fails Gemini's probe in every pass: once it failed in the run, a re-check probes it again only
# while Codex is down too. Both diamonds have one way out on their context key and one without;
# the way past the probe leaves gemini_skipped's marker for the record.
gemini_ways="$(grep -E '^ *[a-z_]+ *-> *(codex_down_too|gemini_failed|gemini)( |$)|^ *(codex_down_too|gemini_failed|gemini_skipped) *->' components/preflight.fabro | tr -s ' ' | sed 's/^ //')"
check "walls: preflight probes Gemini again only while Codex is down, once Gemini failed in the run" "$gemini_ways" \
  "$(printf '%s\n' 'codex_seen -> codex_down_too' 'codex_down -> codex_down_too' \
      'codex_down_too -> gemini [condition="context.walls_codex=down"]' 'codex_down_too -> gemini_failed' \
      'gemini_failed -> gemini_skipped [condition="context.walls_gemini=down"]' 'gemini_failed -> gemini' \
      'gemini_skipped -> verdict')"
check "walls: gemini_down is a routing node, so that walls_gemini reaches the run context" \
  "$(sed -n '/^ *gemini_down *\[/,/\]$/p' components/preflight.fabro | grep -qF 'output_schema="routing"' && echo yes)" yes
# Fabro ends a run at a node's third failure, also at a verdict's with an outcome=failed edge: the
# verdict routes instead, while a wall is down too. Each label has its edge, the gate the weighted one.
check "walls: preflight's verdict is a routing node with an edge for each label" \
  "$(sed -n '/^ *verdict *\[/,/\]$/p' components/preflight.fabro | grep -cF 'output_schema="routing"'
     grep -E '^ *verdict *->' components/preflight.fabro | tr -s ' ' | sed 's/^ //')" \
  "$(printf '%s\n' 1 'verdict -> done [label="up"]' 'verdict -> gate [label="down", weight=1]' \
      'verdict -> gate [condition="outcome=failed"]')"
preflight() { # HOME IMAGE_BIN CODEX GEMINI: preflight's walls with Claude up, Codex ok or down, and
  # Gemini ok, down or skipped as its nodes leave it; prints the verdict node's output and status
  local home="$1" path="$2:$tmp/stub:$bin:$PATH"
  run "$home" PATH="$path" -- fidfab-walls coderabbit >/dev/null
  echo ok > "$home/.fidfab/walls/claude"
  if [[ "$3" == ok ]]; then echo ok > "$home/.fidfab/walls/codex"
  else run "$home" PATH="$path" -- fidfab-walls down codex >/dev/null; fi
  case "$4" in
    ok) echo ok > "$home/.fidfab/walls/gemini" ;;
    down) run "$home" PATH="$path" -- sh -c "$gemini_down" >/dev/null ;;
    skipped) run "$home" PATH="$path" -- sh -c "$gemini_skipped" ;;
  esac
  run "$home" PATH="$path" -- sh -c "$verdict" && echo "exit 0" || echo "exit $?"
}
mkdir -p "$tmp"/w{7,8,9,10,11}; touch "$tmp"/w{7,8,10,11}/logged-in
record="$(printf '# Walls before the run\n\n- Claude: ok\n- CodeRabbit: ok\n- Codex: down\n- Gemini: ok\n- Independent review by: Gemini')"
want="$(printf '%s\n%s\n%s' "$record" '{"preferred_next_label":"up"}' 'exit 0')"
check "walls: preflight's verdict passes on Gemini with Codex down" "$(preflight "$tmp/w7" "$tmp/stub" down ok)" "$want"
check "walls: ... on an image whose fidfab-walls knows no Gemini too, and names Gemini" \
  "$(preflight "$tmp/w8" "$tmp/oldimage" down ok)" "$want"
check "walls: ... in its record as well" "$(cat "$tmp/w8/.fidfab/reviews/preflight.md")" "$record"
check "walls: ... and a re-check there does not read Gemini's earlier answer, and routes to the gate" \
  "$(preflight "$tmp/w8" "$tmp/oldimage" down down | tail -3)" \
  "$(printf '%s\n%s\n%s' '- Independent review by: none' '{"preferred_next_label":"down"}' 'exit 0')"
check "walls: preflight's verdict routes to the gate without failing while CodeRabbit is logged out" \
  "$(preflight "$tmp/w9" "$tmp/stub" ok ok | tail -2; grep CodeRabbit "$tmp/w9/.fidfab/reviews/preflight.md")" \
  "$(printf '%s\n%s\n%s' '{"preferred_next_label":"down"}' 'exit 0' '- CodeRabbit: down')"
check "walls: a re-check that skips Gemini's probe says so in the record, and passes on Codex" \
  "$(preflight "$tmp/w10" "$tmp/stub" ok skipped | grep -v '^- C')" \
  "$(printf '%s\n' '# Walls before the run' '' '- Gemini: not probed again (it failed earlier in this run)' \
      '- Independent review by: Codex' '{"preferred_next_label":"up"}' 'exit 0')"
check "walls: ... and on an image whose fidfab-walls knows no Gemini, records it down" \
  "$(preflight "$tmp/w11" "$tmp/oldimage" ok skipped | grep -v '^- C')" \
  "$(printf '%s\n' '# Walls before the run' '' '- Gemini: down' \
      '- Independent review by: Codex' '{"preferred_next_label":"up"}' 'exit 0')"
exit $fail
