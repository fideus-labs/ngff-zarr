#!/usr/bin/env bash
# test-model-aliases.sh — host-side check of the offline model alias lint
# (tests/check-model-aliases.sh) against scratch repositories, using the real wrappers, and of
# fidfab-claude-acp's own resolution of a model name, with a stub adapter. Run by
# tests/validate-workflows.sh, which CI calls.
set -euo pipefail
cd "$(dirname "$0")/.."
repo="$PWD"
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT

fail=0; n=0
# check NAME EXPECT(pass|fail) ACP_COMMAND
check() {
  local r="$tmp/r$((n += 1))" rc=0
  mkdir -p "$r/components" "$r/.fabro/workflows/w" "$r/docker/rootfs/usr/local/bin"
  cp "$repo"/docker/rootfs/usr/local/bin/fidfab-*-acp "$r/docker/rootfs/usr/local/bin/"
  printf 'digraph G {\n  a [backend="acp", acp.command="%s"]\n}\n' "$3" > "$r/components/c.fabro"
  "$repo/tests/check-model-aliases.sh" "$r" >"$tmp/log" 2>&1 || rc=$?
  if { [[ $2 == pass && $rc -eq 0 ]] || [[ $2 == fail && $rc -ne 0 ]]; }; then
    echo "ok   $1"
  else
    echo "FAIL $1: want $2, exit $rc"; cat "$tmp/log"; fail=1
  fi
}

check "codex astra"                     pass 'fidfab-codex-acp --model astra'
check "codex astra after --effort"      pass 'fidfab-codex-acp --effort medium --model astra'
check "codex without --model"           pass 'fidfab-codex-acp --effort low'
check "claude opus"                     pass 'fidfab-claude-acp --model opus --effort max'
check "claude without --model"          fail 'fidfab-claude-acp --effort low'
check "codex luna (removed alias)"      fail 'fidfab-codex-acp --model luna'
check "codex terra (removed alias)"     fail 'fidfab-codex-acp --model terra'
check "claude fable (removed alias)"    fail 'fidfab-claude-acp --model fable --effort xhigh'
check "claude sonnet (no workflow's)"   fail 'fidfab-claude-acp --model sonnet --effort high'
check "luna after --effort"             fail 'fidfab-codex-acp --effort medium --model luna'
check "--model missing its value"       fail 'fidfab-codex-acp --model --effort medium'
check "--model at end without value"    fail 'fidfab-codex-acp --model'
check "option name is not an alias"     fail 'fidfab-codex-acp --model --help'
check "regex metachars are literal"     fail 'fidfab-codex-acp --model a.tra'
check "claude o.us"                     fail 'fidfab-claude-acp --model o.us'
check "--model= form"                   fail 'fidfab-codex-acp --model=astra'
check "unknown wrapper"                 fail 'fidfab-nope-acp --model astra'
check "empty acp.command"               fail ''
check "whitespace-only acp.command"     fail '   '
check "path-qualified wrapper"          fail '/usr/local/bin/fidfab-codex-acp --model astra'
check "path-qualified luna"             fail '/usr/local/bin/fidfab-codex-acp --model luna'
check "slash inside wrapper name"       fail 'fidfab-../../foo-acp --model astra'
check "non-fidfab command is ignored"   pass '/usr/bin/other-agent --model whatever'
# The Claude wrapper's own resolution, offline: a stub claude-agent-acp prints the model it got
# and writes down the Claude CLI it was told to run; it lies as npm installs the adapter, its bin
# a link to dist/index.js beside the package.json that names the oldest Claude Code it takes. A
# stub claude stands for the image's, of the version STUB_CLAUDE_VERSION says (2.1.354 unset).
stub="$tmp/stub"; mkdir -p "$stub/adapter/dist"
cat > "$stub/adapter/dist/index.js" <<EOF
#!/bin/sh
printf '%s\n' "\${ANTHROPIC_MODEL-<unset>}"
printf '%s\n' "\${CLAUDE_CODE_EXECUTABLE-<unset>}" >"$tmp/cli"
EOF
ln -s adapter/dist/index.js "$stub/claude-agent-acp"
printf '{\n  "name": "@agentclientprotocol/claude-agent-acp",\n  "minimumClaudeCodeVersion": "2.1.327"\n}\n' \
  > "$stub/adapter/package.json"
printf '#!/bin/sh\nexit 0\n' > "$stub/fidfab-state"
cat > "$stub/claude" <<'EOF'
#!/bin/sh
[ "$1" = --version ] && echo "${STUB_CLAUDE_VERSION-2.1.354} (Claude Code)"
exit 0
EOF
chmod +x "$stub"/fidfab-state "$stub"/claude "$stub"/adapter/dist/index.js
# expect NAME out|err|cli WANT [VAR=value...] -- ARGS...: runs fidfab-claude-acp without the
# caller's pins and compares the model the adapter got (out), what the wrapper said on stderr
# (err) or the CLI it handed the adapter (cli) with WANT.
expect() {
  local name="$1" what="$2" want="$3" got envs=(); shift 3
  while [[ $1 != -- ]]; do envs+=("$1"); shift; done; shift
  : >"$tmp/cli"
  (cd "$stub" && env -u ANTHROPIC_MODEL -u FIDFAB_MODEL_OPUS -u FIDFAB_MODEL_SONNET -u FIDFAB_MODEL_FABLE \
    -u CLAUDE_CODE_EXECUTABLE PATH="$stub:$PATH" "${envs[@]}" "$repo/docker/rootfs/usr/local/bin/fidfab-claude-acp" "$@") \
    >"$tmp/out" 2>"$tmp/err" || echo "<exit $?>" >"$tmp/out"
  got="$(cat "$tmp/$what")"
  if [[ $got == "$want" ]]; then echo "ok   $name"; else echo "FAIL $name: $what '$got', want '$want'"; cat "$tmp/err"; fail=1; fi
}
# resolves NAME WANT [VAR=value...] -- ARGS...: the model the adapter got
resolves() { local name="$1"; shift; expect "$name" out "$@"; }
resolves "claude opus alias"               opus                                  -- --model opus --effort xhigh
resolves "FIDFAB_MODEL_OPUS pins opus"      pinned-opus FIDFAB_MODEL_OPUS=pinned-opus -- --model opus
resolves "empty FIDFAB_MODEL_OPUS falls back" opus     FIDFAB_MODEL_OPUS=          -- --model opus
resolves "fable is passed through as is"    fable                                 -- --model fable
resolves "FIDFAB_MODEL_FABLE is not read"   fable       FIDFAB_MODEL_FABLE=pinned-fable -- --model fable
resolves "FIDFAB_MODEL_FABLE leaves opus"   opus        FIDFAB_MODEL_FABLE=pinned-fable -- --model opus
resolves "sonnet alias still resolves"      pinned-sonnet FIDFAB_MODEL_SONNET=pinned-sonnet -- --model sonnet
resolves "no --model sets no model"         "<unset>"                             --
# The adapter's own CLI lags the image's claude, which build.sh keeps at the host's version: on
# 2026-12-22 the one took `opus` for claude-opus-5-5, the other for claude-opus-5-6.
expect "the adapter runs the image's claude" cli "$stub/claude"                    -- --model opus
expect "a caller's CLAUDE_CODE_EXECUTABLE stays" cli /opt/claude CLAUDE_CODE_EXECUTABLE=/opt/claude \
  STUB_CLAUDE_VERSION=2.1.325 -- --model opus
# A claude older than the adapter's minimumClaudeCodeVersion fails every session (an image built
# with an old CLAUDE_CODE_VERSION): the adapter keeps the CLI it brings then, and the wrapper says so.
expect "a claude at the adapter's minimum runs" cli "$stub/claude" STUB_CLAUDE_VERSION=2.1.327 -- --model opus
expect "one below it leaves the adapter its own" cli "<unset>"     STUB_CLAUDE_VERSION=2.1.325 -- --model opus
expect "versions compare by number, not text" cli "<unset>"       STUB_CLAUDE_VERSION=2.1.40 -- --model opus
expect "a claude of no known version is not run" cli "<unset>"    STUB_CLAUDE_VERSION= -- --model opus
expect "the old claude is named aloud" err \
  "fidfab-claude-acp: warning: $stub/claude is Claude Code 2.1.325, older than the 2.1.327 claude-agent-acp needs; the adapter runs its own" \
  STUB_CLAUDE_VERSION=2.1.325 -- --model opus
# 0.114.0 to 0.118.1 name no minimum and fail a session with a claude below 2.1.326 to 2.1.328
# all the same: the wrapper holds them to the highest, 2.1.328, and so an adapter it cannot read.
printf '{\n  "name": "@agentclientprotocol/claude-agent-acp"\n}\n' > "$stub/adapter/package.json"
expect "an adapter without a minimum takes 2.1.328" cli "$stub/claude" STUB_CLAUDE_VERSION=2.1.328 -- --model opus
expect "and not 2.1.327"                    cli "<unset>"            STUB_CLAUDE_VERSION=2.1.327 -- --model opus
expect "the floor it assumes is named aloud" err \
  "fidfab-claude-acp: warning: $stub/claude is Claude Code 2.1.325, older than the 2.1.328 claude-agent-acp needs; the adapter runs its own" \
  STUB_CLAUDE_VERSION=2.1.325 -- --model opus
rm "$stub/adapter/package.json"
expect "an adapter it cannot read: the same" cli "<unset>"           STUB_CLAUDE_VERSION=2.1.327 -- --model opus
expect "and a newer claude runs"            cli "$stub/claude"                                 -- --model opus
expect "FIDFAB_MODEL_FABLE is ignored aloud" err \
  "fidfab-claude-acp: warning: FIDFAB_MODEL_FABLE is ignored since fable's stages moved to opus; pin opus with FIDFAB_MODEL_OPUS" \
  FIDFAB_MODEL_FABLE=pinned-fable -- --model fable
expect "no warning without it"              err ""                                -- --model opus
if "$repo/tests/check-model-aliases.sh"; then echo "ok   repository workflows"
else echo "FAIL repository workflows use unknown aliases"; fail=1; fi
(( fail )) || echo "model aliases: OK"
exit $fail
