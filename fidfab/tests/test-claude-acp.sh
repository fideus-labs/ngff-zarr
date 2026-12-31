#!/usr/bin/env bash
# Verify the Claude Code ACP adapter inside the fidfab image.
#
# Without credentials only the protocol handshake is checked. With
# CLAUDE_CODE_OAUTH_TOKEN (or ANTHROPIC_API_KEY) a one-line prompt is sent to
# the configured "opus" alias and the answer is checked, and the model that
# answered must be the Opus the session shows: where the API refuses that one,
# Claude Code goes on to an older Opus, and the turn succeeds. Either way a session
# must offer the ponytail review skill the simplify stage runs: the adapter
# loads the plugin the image installs for Claude Code. And it must run the
# image's claude, not the CLI the adapter brings, which takes `opus` for an older
# Opus: fidfab-claude-acp hands it over (CLAUDE_CODE_EXECUTABLE), unless that claude is older
# than the adapter takes, when the session must run the adapter's own.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "[claude-acp] adapter: $(command -v claude-agent-acp) ($(claude-agent-acp --version 2>/dev/null || echo '?'))"
echo "[claude-acp] claude:  $(claude --version 2>/dev/null | head -1)"
# The wrapper reads the oldest claude the adapter takes (minimumClaudeCodeVersion) from the
# package.json two levels above the adapter's resolved bin, as npm lays it out, and holds an
# adapter that names none (0.118.1 and older) to 2.1.328: so must the test. That file must be the
# adapter's, else the wrapper would hold a newer adapter to that guess, not to its own floor.
adapter="$(readlink -f "$(command -v claude-agent-acp)")"
pkg="${adapter%/*/*}/package.json"
min="$(jq -er 'select(.name == "@agentclientprotocol/claude-agent-acp")
  | .minimumClaudeCodeVersion // "2.1.328" | strings' "$pkg")" \
  || { echo "[claude-acp] FAIL: $pkg is not the adapter's package.json, where the wrapper reads its floor"; exit 1; }
echo "[claude-acp] the adapter takes claude $min or newer"
# A claude first on PATH that notes each call but the wrapper's --version, then runs the image's.
shim="$(mktemp -d)"; trap 'rm -rf "$shim"' EXIT
cat > "$shim/claude" <<EOF
#!/bin/sh
[ "\$1" = --version ] || echo "\$*" >>"$shim/calls"
exec "$(command -v claude)" "\$@"
EOF
chmod +x "$shim/claude"
# acp-smoke's --expect-session-model, without credentials: a fake agent whose session shows the
# row $ROW and whose answer names the models $ANSWERED.
cat > "$shim/agent.mjs" <<'EOF'
import { createInterface } from "node:readline";
const send = (o) => process.stdout.write(JSON.stringify(o) + "\n");
const models = (process.env.ANSWERED ?? "").split(",").filter(Boolean);
createInterface({ input: process.stdin }).on("line", (line) => {
  const m = JSON.parse(line);
  const reply = (result) => send({ jsonrpc: "2.0", id: m.id, result });
  if (m.method === "initialize") reply({ protocolVersion: 1 });
  if (m.method === "session/new") reply({ sessionId: "s", configOptions: [{ category: "model",
    currentValue: "opus", options: [{ value: "opus", name: process.env.ROW }] }] });
  if (m.method !== "session/prompt") return;
  send({ jsonrpc: "2.0", method: "session/update", params: { sessionId: "s", update: {
    sessionUpdate: "agent_message_chunk", content: { type: "text", text: "FIDFAB_ACP_OK" } } } });
  reply({ stopReason: "end_turn", _meta: { quota: { model_usage: models.map((model) => ({ model })) } } });
});
EOF
answered() { # <exit status acp-smoke must give> <row> <models that answered, comma separated>
  local got=0
  ROW="$2" ANSWERED="$3" node "$here/acp-smoke.mjs" --expect-session-model --timeout 30 \
    -- node "$shim/agent.mjs" >/dev/null 2>&1 || got=$?
  [[ $got == "$1" ]] || { echo "[claude-acp] FAIL: acp-smoke exits $got, not $1, where the session shows '$2' and '$3' answered"; exit 1; }
}
answered 0 "Opus 5.6" claude-opus-5-6
answered 0 "Opus 5.6" "claude-opus-5-6[1m],claude-haiku-5-5"
answered 0 "Opus 5.6" claude-opus-5-6-20261201
answered 0 "Opus 5.5" claude-opus-5-5
answered 0 "Opus 5.6 (1M context)" "claude-opus-5-6[1m]"
answered 2 "Opus 5.6 (1M context)" "claude-opus-5-5[1m]"
answered 2 "Opus 5.6" claude-opus-5-5
answered 2 "Opus 5.6" claude-opus-5-6,claude-opus-5-5
answered 2 "Opus 5.6" claude-haiku-5-5
answered 2 "Opus 5.6" ""
answered 2 "Opus" claude-opus-5-6
echo "[claude-acp] acp-smoke fails where another model answered than the session shows"
smoke=(env -u CLAUDE_CODE_EXECUTABLE PATH="$shim:$PATH" node "$here/acp-smoke.mjs")
if [[ -z "${CLAUDE_CODE_OAUTH_TOKEN:-}${ANTHROPIC_API_KEY:-}" ]]; then
  echo "[claude-acp] no credentials; handshake only"
  "${smoke[@]}" --handshake-only --expect-command ponytail:ponytail-review --timeout 60 -- fidfab-claude-acp --model opus
else
  "${smoke[@]}" --expect-command ponytail:ponytail-review --expect-session-model --timeout 240 \
    -- fidfab-claude-acp --model opus
fi
# Below the adapter's minimum the wrapper keeps the adapter's own CLI on purpose (an image built
# with an old CLAUDE_CODE_VERSION): then the session must not have run the image's.
have="$(claude --version 2>/dev/null)" || have=""
[[ $have =~ ^[0-9]+(\.[0-9]+)+ ]] && have="${BASH_REMATCH[0]}" || have=""
if [[ -n "$have" ]] && printf '%s\n' "$min" "$have" | sort -VC; then
  [[ -s "$shim/calls" ]] \
    || { echo "[claude-acp] FAIL: the session did not run the image's claude; the adapter ran its own"; exit 1; }
  echo "[claude-acp] the session ran the image's claude"
else
  [[ ! -s "$shim/calls" ]] \
    || { echo "[claude-acp] FAIL: the session ran the image's claude ${have:-of no known version}, below $min"; exit 1; }
  echo "[claude-acp] the image's claude ${have:-of no known version} is below $min; the adapter ran its own"
fi
echo "[claude-acp] OK"
