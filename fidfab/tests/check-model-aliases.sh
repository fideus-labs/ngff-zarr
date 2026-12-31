#!/usr/bin/env bash
# check-model-aliases.sh — every `acp.command="fidfab-<agent>-acp ... --model <alias>"` in the
# workflows and components must name an alias the wrapper's `case "$model" in ... esac` block
# resolves. An unknown name is passed to the agent as a literal model ID and the stage fails
# only at run time. Literal model IDs are deliberately rejected too, although the wrappers
# accept them: workflows name aliases, and exact IDs are pinned per run with FIDFAB_MODEL_*
# in [run.environment.env], so a typo such as `gpt-5.6-tera` cannot slip through.
# A command without --model is checked as the empty name, which only a wrapper with a `""`
# alias takes (Codex's): a Claude stage without one would run the account's default model.
# Of Claude's aliases the workflows take opus alone: the wrapper keeps sonnet for a direct
# caller, but a stage on it would run Sonnet under an opus label and class.
# Offline; no fabro needed.
#
# Usage: tests/check-model-aliases.sh [repo-root]   (default: this repository)
set -euo pipefail
root="$(cd "${1:-$(dirname "${BASH_SOURCE[0]}")/..}" && pwd)"
bin="$root/docker/rootfs/usr/local/bin"
cd "$root"

# aliases <wrapper>: the patterns of the `case "$model"` block, one per line ("" -> empty line).
aliases() {
  sed -n '/^case "\$model" in$/,/^esac$/p' "$1" \
    | sed -nE 's/^[[:space:]]*([^)[:space:]]+)\).*/\1/p' | tr '|' '\n' | sed 's/^""$//'
}

status=0
fail() { echo "$1: $2"; status=1; }
check() { # <file:line> <command>
  local where="$1" words wrapper i model=""
  read -ra words <<<"$2"
  (( ${#words[@]} )) || { fail "$where" "empty acp.command"; return; }
  wrapper="${words[0]}"
  # Workflows call wrappers by bare name (they are on PATH in the image). A path would dodge
  # the fidfab-*-acp match below, and a `/` inside the name would escape $bin.
  if [[ "$wrapper" == */* ]]; then
    if [[ "$wrapper" == *fidfab-* ]]; then
      fail "$where" "use the bare wrapper name, not the path '$wrapper'"
    fi
    return 0
  fi
  [[ "$wrapper" == fidfab-*-acp ]] || return 0
  [[ -f "$bin/$wrapper" ]] || { fail "$where" "unknown wrapper $wrapper"; return; }
  for ((i = 1; i < ${#words[@]}; i++)); do
    case "${words[i]}" in
      --model)
        if (( i + 1 >= ${#words[@]} )) || [[ "${words[i+1]}" == -* ]]; then
          fail "$where" "$wrapper --model has no value"; return
        fi
        model="${words[i+1]}"; i=$((i + 1)) ;;
      --model=*) fail "$where" "$wrapper takes '--model <alias>', not '${words[i]}'"; return ;;
    esac
  done
  if ! aliases "$bin/$wrapper" | grep -qxF -- "$model"; then
    if [[ -z "$model" ]]; then fail "$where" "$wrapper has no default model: pass --model <alias>"
    else fail "$where" "$wrapper has no model alias '$model'"; fi
  elif [[ "$wrapper" == fidfab-claude-acp && "$model" != opus ]]; then
    fail "$where" "every Claude stage runs on opus, not '$model'"
  fi
}

# Paths are relative to the repository root, so `file:line:` splits cleanly.
while IFS= read -r hit; do
  file="${hit%%:*}"; rest="${hit#*:}"; line="${rest%%:*}"; ref="${rest#*:}"
  ref="${ref#acp.command=\"}"; check "$file:$line" "${ref%\"}"
done < <(grep -rnoE --include='*.fabro' 'acp\.command="[^"]*"' components .fabro/workflows 2>/dev/null || true)
exit $status
