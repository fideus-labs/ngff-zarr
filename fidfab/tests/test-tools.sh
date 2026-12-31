#!/usr/bin/env bash
# Verify the base toolchain inside the fidfab image.
set -euo pipefail
fail=0
check() { if "$@" >/dev/null 2>&1; then echo "[tools] ok   $*"; else echo "[tools] FAIL $*"; fail=1; fi; }
# UBUNTU_VERSION mirrors the docker/build.sh override (the ubuntu image tag, so a release
# number or a codename); tests/test-image.sh passes it through.
check bash -c '. /etc/os-release && want="${UBUNTU_VERSION:-26.04}" && { [ "$VERSION_ID" = "$want" ] || [ "$VERSION_CODENAME" = "$want" ]; }'
check pixi --version
check rustc --version
check cargo --version
check cargo nextest --version
check sccache --version
check cargo llvm-cov --version
check cargo deny --version
check cargo audit --version
check wasm-pack --version
check bash -c '[ "$RUSTC_WRAPPER" = sccache ] && [ "$SCCACHE_CACHE_SIZE" = 25G ]'
# The build of the Rust tools is not in the image (3.2 GB of release build, 735 MB of
# registry): the Dockerfile builds them in a target dir of their own, removes it with the
# registry, and fails if the target dir the sandboxes share exists after the install. A
# generic image compiles nothing later, so that dir and the registry are still empty; a
# baked-in repository's warm build fills both with its own crates, the tools' among them
# when it is one of them or depends on one, so such an image has only the build's check.
check bash -c '[ "$CARGO_TARGET_DIR" = "$FIDFAB_CACHE/target" ]'
if [ ! -d "${FIDFAB_REPO:-/opt/fidfab/repo}/.git" ]; then
  check bash -c '[ -z "$(find "$CARGO_TARGET_DIR" "$CARGO_HOME/registry" -mindepth 1 -print -quit 2>/dev/null)" ]'
fi
check node --version
check vp --version
check uv --version
check serena --version
check ccc version
# The image is built for one target (docker/build.sh --nvidia or --cpu). nvidia has a torch
# built for CUDA under cocoindex-code and asks the NVIDIA container runtime for the host's
# GPUs. Under that runtime a GPU is in the container because the image asked, and that torch
# must reach it, which one built for a newer CUDA than the driver supports does not; the
# runtime has then set the variable to "void" (toolkit 1.20.2) for this test, the container's
# own process, but not for a process exec'd into it, as a Fabro stage is, which keeps "all":
# nvidia-smi, not the variable, says whether a GPU arrived. test-image.sh takes the
# runtime where the host has it and a GPU, and says so (FIDFAB_EXPECT_GPU), so that a GPU that
# did not arrive fails the check and does not skip it. cpu has the CPU-only torch and asks for
# no GPU.
ccc_python="$(uv tool dir)/cocoindex-code/bin/python"
if [ "${FIDFAB_TARGET:-}" = nvidia ]; then
  check "$ccc_python" -c 'import sys, torch; sys.exit(torch.version.cuda is None)'
  if [ -n "${FIDFAB_EXPECT_GPU:-}" ] || nvidia-smi -L >/dev/null 2>&1; then
    check "$ccc_python" -c 'import sys, torch; sys.exit(not torch.cuda.is_available())'
  else
    check test "${NVIDIA_VISIBLE_DEVICES:-}" = all
  fi
else
  check test "${FIDFAB_TARGET:-}" = cpu
  check "$ccc_python" -c 'import sys, torch; sys.exit(torch.version.cuda is not None)'
  check test -z "${NVIDIA_VISIBLE_DEVICES:-}"
fi
# fidfab-doctor says which target the image is.
check bash -c 'fidfab-doctor | grep -qx "target  *${FIDFAB_TARGET:?}"'
check gh --version
check docker --version
check docker buildx version
check docker compose version
# The Docker CE apt suite follows the base image release, so UBUNTU_VERSION overrides work.
check bash -c '. /etc/os-release && grep -Eq " ${VERSION_CODENAME} stable\$" /etc/apt/sources.list.d/docker.list'
check claude --version
check codex --version
check coderabbit --version
check claude-agent-acp --version
check codex-acp --version
check test -f "$HOME/.claude/skills/planning-with-files/SKILL.md"
check test -f "$HOME/.claude/skills/code-review/SKILL.md"
check test -f "$HOME/.claude/skills/security-audit/SKILL.md"
check test -f "$HOME/.agents/skills/planning-with-files/SKILL.md"
# The skills are pinned to a commit each (the *_REF arguments in the Dockerfile, whose step
# fails unless the skills CLI recorded those directories and commits); fidfab-doctor names
# the commits.
check bash -c 'out="$(fidfab-doctor)"; for s in planning-with-files code-review security-audit; do
  grep -Eq "^skills \(commits\) .*\b$s @ [0-9a-f]{12}\b" <<<"$out" || exit 1; done'
# A skill is more than Markdown: its SKILL.md can register hooks, which Claude Code runs in a
# session that has loaded the skill, its text can hold commands that Claude Code runs as it
# loads the skill (a `!` before a command in backticks, or a fenced block opened with ```!),
# and it can ship scripts for the agent to run, all with the stage's credentials. skill_runs
# <skill> prints the three on one line: the events of the `hooks:` in the SKILL.md's
# frontmatter, every key at its first indent whatever follows the colon, and `inline-shell`
# where the SKILL.md has a `!` beside a backtick (crude on purpose: a false alarm is a reason
# to read the commit), then the kinds of file that are not Markdown, each a directory and an
# extension. It reads a block mapping of plain or quoted keys indented with spaces, and says
# `unreadable` for anything else: hooks it finds no event in, a first line that is not ---
# (Claude Code takes one with any Unicode space after it, or a byte-order mark before it), a
# line at the left margin that is no such key, an indented line before the first key, anything
# but a comment after the colon of the `hooks` key (a flow mapping it opens can go on over
# indented lines, an anchor or a tag), a second `hooks` key (Claude Code takes the last), a tab
# in an indentation or a lone CR (a YAML line break, not an awk one). An event or a kind not
# known here fails, and so does a command, so that a commit that adds one is read before the
# image takes it.
skill_runs() {
  local dir="$HOME/.claude/skills/$1"
  { awk '/\r./ || NR == 1 && !/^---[[:space:]]*$/ { bad = 1 }
    /^---[[:space:]]*$/ { if (++n == 2) exit; next }
    n != 1 || /^[[:space:]]*(#|$)/ { next }
    /^([A-Za-z0-9_][A-Za-z0-9_.-]*|"[^"\\]*"|\047[^\047]*\047)[[:space:]]*:([[:space:]]|$)/ {
      keys = 1; hooks = /^["\047]?hooks["\047]?[[:space:]]*:/
      if (hooks) { if (seen || !/^["\047]?hooks["\047]?[[:space:]]*:[[:space:]]*(#.*)?$/) bad = 1; seen = 1 }; next }
    !keys || !/^ / || /^ *\t/ { bad = 1; next }
    hooks && match($0, /^ +/) { if (!ind) ind = RLENGTH
      if (RLENGTH == ind) { sub(/^ +/, ""); sub(/[[:space:]]*:.*$/, ""); gsub(/["\047]/, ""); print; events++ } }
    END { if (bad || seen && !events) print "unreadable" }' "$dir/SKILL.md"
    if LC_ALL=C grep -qF -e '!`' -e '`!' "$dir/SKILL.md"; then echo inline-shell; fi
  } | LC_ALL=C sort | tr '\n' ' '
  printf '| '
  (cd "$dir" && find . -type f ! -name '*.md' | sed -E 's|^\./||; s|[^/]*\.([^./]*)$|*.\1|' | LC_ALL=C sort -u | tr '\n' ' ')
}
# These three are all the skills: Claude Code would load one that a later step or the skills
# CLI added, its hooks and commands read by nothing below.
check test "$(ls -A "$HOME/.claude/skills" | tr '\n' ' ')" = "code-review planning-with-files security-audit "
# planning-with-files: the hooks run its scripts/skill-hook.sh --event=<event>, which answers
# with nothing where the working directory has no plan of its own (fidfab's are under
# docs/plans/).
check test "$(skill_runs planning-with-files)" = "PostToolUse PreCompact PreToolUse Stop UserPromptSubmit | evals/*.yaml scripts/*.ps1 scripts/*.py scripts/*.sh "
check test "$(grep -o -- '--event=[a-z]*' "$HOME/.claude/skills/planning-with-files/SKILL.md" | LC_ALL=C sort -u | tr '\n' ' ')" \
  = "--event=posttool --event=precompact --event=pretool --event=stop --event=userprompt "
# pwf_hook_output <event> [plan]: runs skill-hook.sh for the event in a scratch directory, which
# is also its HOME, with a hook's input and a task_plan.md there if asked; prints its output and
# the files it left, and fails if it fails.
pwf_hook_output() {
  local dir rc=0
  dir="$(mktemp -d)"
  if [[ -n "${2:-}" ]]; then echo '# Plan' > "$dir/task_plan.md"; fi
  (cd "$dir" && env -u XDG_CACHE_HOME HOME="$dir" sh "$HOME/.claude/skills/planning-with-files/scripts/skill-hook.sh" \
    --event="$1" <<<'{"session_id":"s","prompt_id":"p","prompt":"Goal: add a stage"}') || rc=1
  ls -A "$dir"; rm -rf "$dir"; return "$rc"
}
pwf_hook_silent() { local out; out="$(pwf_hook_output "$1")" && [[ -z "$out" ]]; }
pwf_hook_active() { local out; out="$(pwf_hook_output userprompt plan)" && [[ "$out" == *"ACTIVE PLAN"* ]]; }
for event in userprompt pretool posttool stop precompact; do check pwf_hook_silent "$event"; done
check pwf_hook_active
check test "$(skill_runs code-review)" = "| "
# security-audit: the validators the audit runs with node, their tests and a JSON schema.
check test "$(skill_runs security-audit)" = "| *.cjs *.json "
# Codex has the same files.
check diff -r "$HOME/.claude/skills" "$HOME/.agents/skills"
# skill_runs itself, on made-up skills: hooks in a form it cannot read (flow style) are
# `unreadable`, so they fail a check above rather than pass as none; an event is read whatever
# follows its colon, quoted (either quote, the `hooks` key too), and after a comment line at the
# left margin, all valid YAML; and a `hooks:` after the frontmatter, in the skill's text, is not
# one.
skill_fixtures="$(mktemp -d)"
mkdir -p "$skill_fixtures/.claude/skills/"{flow,forms,quoted,body}
printf -- '---\nname: flow\nhooks: { Stop: [] }\n---\n' > "$skill_fixtures/.claude/skills/flow/SKILL.md"
printf -- '---\nname: forms\nhooks:\n  PreToolUse:\n    - hooks: []\n# a comment\n\n  SessionStart: [{hooks: []}]\n  Stop: # a comment\n    - hooks: []\n  "Notification":\n    - hooks: []\n---\n' \
  > "$skill_fixtures/.claude/skills/forms/SKILL.md"
printf -- "---\nname: quoted\n'hooks':\n  'Stop':\n    - hooks: []\n---\n" > "$skill_fixtures/.claude/skills/quoted/SKILL.md"
printf -- '---\nname: body\n---\nhooks:\n  Stop:\n' > "$skill_fixtures/.claude/skills/body/SKILL.md"
check test "$(HOME="$skill_fixtures" skill_runs flow)" = "unreadable | "
check test "$(HOME="$skill_fixtures" skill_runs forms)" = "Notification PreToolUse SessionStart Stop | "
check test "$(HOME="$skill_fixtures" skill_runs quoted)" = "Stop | "
check test "$(HOME="$skill_fixtures" skill_runs body)" = "| "
# Claude Code reads a Stop hook from each of these (the skill's runs in `claude plugin validate
# --json`, Claude Code 2.1.336), whose lines are not the ones skill_runs reads; it says
# `unreadable` for each: a flow root, an explicit, tagged, merge or escaped key, an indented
# root, a flow mapping that the `hooks` key opens and indented lines go on with (one event on the
# key's line and one after, or all after), a second `hooks` key after one in the block form, an
# event indented with a tab, a lone CR, a byte-order mark and a no-break space after the opening
# --- (whose skill's text an awk that missed the opener would read as frontmatter).
skill_stop='[{hooks: [{type: command, command: "true"}]}]'
skill_unreadable() { [[ "$(HOME="$skill_fixtures" skill_runs "$1")" == *unreadable* ]]; }
skill_fixture() { mkdir -p "$skill_fixtures/.claude/skills/$1"; cat > "$skill_fixtures/.claude/skills/$1/SKILL.md"; }
printf -- '---\n{name: root, hooks: {Stop: %s}}\n---\n' "$skill_stop" | skill_fixture root
printf -- '---\nname: explicit\n? hooks\n: {Stop: %s}\n---\n' "$skill_stop" | skill_fixture explicit
printf -- '---\nname: tagged\n!!str hooks:\n  Stop: %s\n---\n' "$skill_stop" | skill_fixture tagged
printf -- '---\nname: merge\n<<: {hooks: {Stop: %s}}\n---\n' "$skill_stop" | skill_fixture merge
printf -- '---\nname: escaped\n"hook\\x73":\n  Stop: %s\n---\n' "$skill_stop" | skill_fixture escaped
printf -- '---\n  name: indented\n  hooks:\n    Stop: %s\n---\n' "$skill_stop" | skill_fixture indented
printf -- '---\nname: flowkey\nhooks: {SessionStart: %s,\n  Stop: %s}\n---\n' "$skill_stop" "$skill_stop" | skill_fixture flowkey
printf -- '---\nname: flowlines\nhooks: {\n  Stop: %s, SessionStart: %s }\n---\n' "$skill_stop" "$skill_stop" | skill_fixture flowlines
printf -- '---\nname: twice\nhooks:\n  PreToolUse: %s\nhooks: {Stop: %s}\n---\n' "$skill_stop" "$skill_stop" | skill_fixture twice
printf -- '---\nname: tab\nhooks:\n  PreToolUse: %s\n\tStop: %s\n---\n' "$skill_stop" "$skill_stop" | skill_fixture tab
printf -- '---\nname: cr\rhooks:\r  Stop: %s\n---\n' "$skill_stop" | skill_fixture cr
printf -- '\xef\xbb\xbf---\nname: bom\nhooks:\n  Stop: %s\n---\n# A rule\n---\n' "$skill_stop" | skill_fixture bom
printf -- '---\xc2\xa0\nname: nbsp\nhooks:\n  Stop: %s\n---\n# A rule\n\nNote: a line like a key.\n' "$skill_stop" | skill_fixture nbsp
for s in root explicit tagged merge escaped indented flowkey flowlines twice tab cr bom nbsp; do check skill_unreadable "$s"; done
# Claude Code runs the command of each of these as it loads the skill (`runs.inlineShell` of the
# validator): an inline one and a fenced block.
printf -- '---\nname: inline\n---\nToday: !`date`\n' | skill_fixture inline
printf -- '---\nname: block\n---\n```!\ndate\n```\n' | skill_fixture block
for s in inline block; do check test "$(HOME="$skill_fixtures" skill_runs "$s")" = "inline-shell | "; done
rm -rf "$skill_fixtures"
# fidfab-doctor says MISSING for the skills' commits where the lock file is gone or empty.
check bash -c 'h="$(mktemp -d)"; mkdir -p "$h/.agents"; echo "{\"skills\":{}}" > "$h/.agents/.skill-lock.json";
  HOME="$h" fidfab-doctor | grep -Eq "^skills \(commits\) +MISSING$" && rm "$h/.agents/.skill-lock.json" &&
  HOME="$h" fidfab-doctor | grep -Eq "^skills \(commits\) +MISSING$"; s=$?; rm -rf "$h"; exit $s'
check test -f "$HOME/.claude/settings.json"
check test -f "$HOME/.codex/config.toml"
check grep -q serena "$HOME/.claude.json"
check grep -q cocoindex-code "$HOME/.codex/config.toml"
# Installing the ponytail plugin started Claude Code during the build; the machine and user ID
# that start wrote are not in the image. Checked before this test starts Claude Code itself.
check bash -c '! grep -Eq "machineID|userID" "$HOME/.claude.json"'
# The ponytail plugin is installed and enabled for Claude Code, with the review skill the
# simplify stage runs.
ponytail="$(claude plugin list --json 2>/dev/null | jq -r '.[] | select(.id == "ponytail@ponytail" and .enabled) | .installPath' || true)"
check test -f "$ponytail/skills/ponytail-review/SKILL.md"
# The image keeps ponytail's level off (PONYTAIL_DEFAULT_MODE): no hook the plugin registers
# adds to a stage's session or leaves state behind, while at a level the SessionStart hook puts
# the ponytail ruleset into every Claude session. The hooks are those of the files the plugin's
# plugin.json names and of hooks/hooks.json, which Claude Code reads unnamed; one line each,
# <event> <type> <command>. An event, hook type or module not known here fails, so that a
# release that adds one is read before the image takes it (PONYTAIL_REF in the Dockerfile).
ponytail_hook_files="$(cd "$ponytail" && { jq -r '.hooks // [] | if type == "array" then .[] else . end
    | if type == "string" then . else error("inline hooks") end' .claude-plugin/plugin.json || exit 1
  if [[ -f hooks/hooks.json ]]; then echo hooks/hooks.json; fi; } | sort -u)" || ponytail_hook_files=""
ponytail_hooks="$(cd "$ponytail" && xargs -r jq -r '.hooks | to_entries[] | .key as $e | .value[].hooks[]
  | [$e, .type, .command // ""] | @tsv' <<<"$ponytail_hook_files")" || ponytail_hooks=""
check test "$(cut -f1,2 <<<"$ponytail_hooks" | sort -u | tr '\t\n' ': ')" \
  = "SessionStart:command SubagentStart:command UserPromptSubmit:command "
# The one module (band/register.tsx) writes a row per turn to a ledger and to webhookUrl; the
# Dockerfile installs with ledger=false and sets no webhook.
check test "$(cd "$ponytail" && xargs -r jq -r '.modules // [] | .[]' <<<"$ponytail_hook_files" | sort -u | tr '\n' ' ')" \
  = "./band/register.tsx "
check test "$(jq -c '.pluginConfigs["ponytail@ponytail"].options' "$HOME/.claude/settings.json")" = '{"ledger":false}'
# ponytail_hook_output <level> <event>: runs every hook the plugin registers for the event as
# Claude Code would, with a stage's first prompt, in a scratch config directory (a level writes
# its state there); prints their output and the files they left, and fails if one fails.
ponytail_hook_output() {
  local dir event cmd rc=0
  dir="$(mktemp -d)"
  while IFS=$'\t' read -r event _ cmd; do
    [[ "$event" == "$2" ]] || continue
    (cd "$dir" && printf '{"hook_event_name":"%s","source":"startup","prompt":"Goal: add a stage","agent_type":"general-purpose"}' "$2" \
      | PONYTAIL_DEFAULT_MODE="$1" CLAUDE_CONFIG_DIR="$dir" CLAUDE_PLUGIN_ROOT="$ponytail" bash -c "$cmd") || rc=1
  done <<<"$ponytail_hooks"
  ls -A "$dir"; rm -rf "$dir"; return "$rc"
}
# The image itself sets the level off (ENV in the Dockerfile); the checks below then run the
# hooks at a level of their own choosing.
check test "${PONYTAIL_DEFAULT_MODE-unset}" = off
ponytail_hook_silent() { local out; out="$(ponytail_hook_output off "$1")" && [[ -z "$out" ]]; }
ponytail_hook_active() { local out; out="$(ponytail_hook_output full SessionStart)" && [[ "$out" == *"PONYTAIL MODE ACTIVE"* ]]; }
for event in SessionStart SubagentStart UserPromptSubmit; do check ponytail_hook_silent "$event"; done
check ponytail_hook_active
# Vite+ ships node/npm shims in its fallback-bin; the system Node must win.
check bash -c '[ "$(command -v node)" = /usr/bin/node ]'
# The build-time manifest is written by fidfab-doctor; every tool must be found.
check bash -c 'test -s /opt/fidfab/manifest.json && ! grep -q MISSING /opt/fidfab/manifest.json'
# GitHub's host keys are pinned so private target repos can be cloned over SSH.
check ssh-keygen -F github.com -f /etc/ssh/ssh_known_hosts
check ssh-keygen -F '[ssh.github.com]:443' -f /etc/ssh/ssh_known_hosts
# A baked clone must fetch with GITHUB_TOKEN at run time, so its origin is HTTPS
# on a host that serves git over HTTPS (ssh.github.com does not).
if [[ -d /opt/fidfab/repo/.git ]]; then
  check bash -c 'u="$(git -C /opt/fidfab/repo remote get-url origin)" && [[ $u == https://* && $u != https://ssh.github.com/* ]]'
fi
# With a Fabro stage's empty credential store in place, gh still answers for github.com
# (GIT_CONFIG_PARAMETERS in the Dockerfile), and for no other host. A stage has only
# GITHUB_TOKEN; gh would prefer a GH_TOKEN from the caller.
fabro_git='unset GH_TOKEN; export GITHUB_TOKEN=probe GIT_TERMINAL_PROMPT=0 GIT_CONFIG_COUNT=2 \
  GIT_CONFIG_KEY_0=credential.https://github.com.helper GIT_CONFIG_VALUE_0= \
  GIT_CONFIG_KEY_1=credential.https://github.com.helper GIT_CONFIG_VALUE_1="store --file=/nonexistent"'
check bash -c "$fabro_git"'; printf "url=https://github.com/o/r\n\n" | git credential fill | grep -qx password=probe'
check bash -c "$fabro_git"'; ! printf "url=https://example.com/o/r\n\n" | git credential fill'
# gh is fidfab's wrapper: in a Fabro stage it takes the renewed token from Fabro's credential
# store (percent-encoded there) over the GITHUB_TOKEN the stage started with, and elsewhere it
# keeps GITHUB_TOKEN.
check bash -c '[ "$(command -v gh)" = /usr/local/bin/gh ]'
tmp="$(mktemp -d)"; mkdir "$tmp/fabro-git-credentials.x"
git -C "$tmp" init -q && git -C "$tmp" remote add origin https://github.com/o/r.git
printf 'https://x-access-token:ghs%%5Ffresh@github.com/o/r.git\n' > "$tmp/fabro-git-credentials.x/store"
fabro_stage="cd $tmp && unset GH_TOKEN; export GITHUB_TOKEN=stale GIT_CONFIG_COUNT=3 \
  GIT_CONFIG_KEY_0=credential.https://github.com.useHttpPath GIT_CONFIG_VALUE_0=true \
  GIT_CONFIG_KEY_1=credential.https://github.com.helper GIT_CONFIG_VALUE_1= \
  GIT_CONFIG_KEY_2=credential.https://github.com.helper GIT_CONFIG_VALUE_2='store --file=$tmp/fabro-git-credentials.x/store'"
check bash -c "$fabro_stage"'; [ "$(gh auth token)" = ghs_fresh ]'
check bash -c "$fabro_stage"'; git remote set-url origin https://github.com/o/other.git; [ "$(gh auth token)" = stale ]'
# Another host's helper is never asked: gh would send its password to GitHub.
check bash -c "$fabro_stage"'; git remote set-url origin https://example.com/o/r.git
  git config credential.helper "!f() { echo username=u; echo password=other-host; }; f"; [ "$(gh auth token)" = stale ]'
check bash -c "cd $tmp"' && unset GH_TOKEN && [ "$(GITHUB_TOKEN=stale gh auth token)" = stale ]'
rm -rf "$tmp"
for s in fidfab-bootstrap fidfab-claude-acp fidfab-codex-acp fidfab-coderabbit fidfab-diff fidfab-pr-status fidfab-pr-reply fidfab-pr-commits fidfab-pr-wait fidfab-pr-label fidfab-pr-unpushable fidfab-doctor fidfab-warm-cache fidfab-walls fidfab-state fidfab-review-loop fidfab-pr-summary; do check command -v "$s"; done
# fidfab-pr-summary is Python beside the helpers: it starts, and finds its schema, with the
# image's own python3 (tomllib, for a repository's .fidfab-evidence.toml, needs 3.11).
check bash -c '[ "$(cd /tmp && fidfab-pr-summary schema | jq -r ".[\"\$id\"]")" = "fidfab.pr-summary/1" ]'
check python3 -c 'import tomllib'
# pixi can create an environment offline-free (uses the warm cache if present)
tmp="$(mktemp -d)"; ( cd "$tmp" && pixi init -q . >/dev/null && pixi --version >/dev/null ) && echo "[tools] ok   pixi init" || { echo "[tools] FAIL pixi init"; fail=1; }
rm -rf "$tmp"
# A Rust checkout warmed by fidfab-warm-cache is served from sccache afterward:
# rebuilding into an empty target dir must hit the cache for the library crate.
tmp="$(mktemp -d)"
( cd "$tmp" && export CARGO_TARGET_DIR="$tmp/target" \
  && cargo new -q --lib dep && cargo new -q app && cargo add -q --manifest-path app/Cargo.toml --path dep \
  && fidfab-warm-cache "$tmp/app" >/dev/null 2>&1 \
  && rm -rf "$tmp/target" && sccache --zero-stats >/dev/null && cargo build -q --manifest-path app/Cargo.toml \
  && sccache --show-stats | grep -Eq 'Cache hits +[1-9]' ) \
  && echo "[tools] ok   sccache warm cache" || { echo "[tools] FAIL sccache warm cache"; fail=1; }
rm -rf "$tmp"
fidfab-doctor || true
exit $fail
