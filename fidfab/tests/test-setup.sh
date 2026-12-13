#!/usr/bin/env bash
# test-setup.sh — host-side check that `scripts/setup.sh fabro` skips Fabro's LLM wizard
# step (and with it the "OpenAI (Codex) detected" device-login prompt) whenever gh is
# logged in, and falls back to the interactive wizard otherwise, and that the environment
# step writes its settings.toml block exactly once, and not when the server's catalog already
# has the image, and that a secret already in the vault
# is not requested again, and that the author step copies git config user.name/email into
# [run.git.author]. Stubs fabro, gh, claude and codex.
set -euo pipefail
cd "$(dirname "$0")/.."

tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/bin" "$tmp/home"
cat > "$tmp/bin/fabro" <<'STUB'
#!/usr/bin/env bash
[[ "$1" == install || "$1 ${2:-}" == "secret set" || "$1 ${2:-}" == "secret rm" || "$1 ${2:-}" == "server restart" ]] && printf '%s\n' "$*" >> "$FIDFAB_TEST_LOG"
[[ "$*" == *--value-stdin* ]] && cat >/dev/null # else the writer can die of SIGPIPE under pipefail
[[ "$1 ${2:-}" == "secret list" ]] && for n in ${FABRO_STUB_SECRETS:-}; do printf '    "name": "%s",\n' "$n"; done
[[ "$*" == *--non-interactive* && -n "${FABRO_STUB_FAIL_SCRIPTED:-}" ]] && exit 2
[[ "$1 ${2:-}" == "secret set" && -n "${FABRO_STUB_FAIL_SECRET:-}" ]] && exit 1
[[ "$1 ${2:-}" == "server restart" && -n "${FABRO_STUB_FAIL_RESTART:-}" ]] && exit 1
[[ "$1" == --version ]] && echo "fabro 0.0.0-stub"
exit 0
STUB
cat > "$tmp/bin/gh" <<'STUB'
#!/usr/bin/env bash
# github-app's lookup of an existing App is the one call that asks for client_id
[[ "$*" == *client_id* ]] && { [[ -n "${GH_STUB_APP:-}" ]] && echo "$GH_STUB_APP"; exit; }
[[ -n "${GH_STUB_LOGIN:-}" ]] && { echo "$GH_STUB_LOGIN"; exit 0; }
exit 1
STUB
printf '#!/usr/bin/env bash\necho "${SQLITE_STUB_IMAGE:-}"\n' > "$tmp/bin/sqlite3" # the server's environment catalog
for cli in claude codex; do
  printf '#!/usr/bin/env bash\necho "%s $*" >> "$FIDFAB_TEST_LOG"\n' "$cli" > "$tmp/bin/$cli"
done
# like the real one, a codex login leaves an auth.json behind
echo '[[ "$1" == login && -n "${CODEX_HOME:-}" ]] && echo "{}" > "$CODEX_HOME/auth.json"; exit 0' >> "$tmp/bin/codex"
chmod +x "$tmp/bin/"*
export PATH="$tmp/bin:$PATH" HOME="$tmp/home" FIDFAB_TEST_LOG="$tmp/calls"

fail=0
check() { # name, expected install args
  if [[ "$(cat "$FIDFAB_TEST_LOG")" == "$2" ]]; then echo "ok   $1"; else echo "FAIL $1: $(cat "$FIDFAB_TEST_LOG")"; fail=1; fi
  : > "$FIDFAB_TEST_LOG"
}

GH_STUB_LOGIN=octocat scripts/setup.sh fabro >/dev/null
check "gh logged in -> scripted install skips the LLM step" \
  "install --no-upgrade-check --non-interactive --skip-llm --github-strategy token --github-username octocat"

scripts/setup.sh fabro >/dev/null
check "gh unavailable -> interactive wizard" "install"

GH_STUB_LOGIN=octocat FABRO_STUB_FAIL_SCRIPTED=1 scripts/setup.sh fabro >/dev/null
check "scripted flags rejected -> falls back to the wizard" \
  "install --no-upgrade-check --non-interactive --skip-llm --github-strategy token --github-username octocat
install"

mkdir -p "$tmp/home/.fabro"; : > "$tmp/home/.fabro/settings.toml"
scripts/setup.sh fabro >/dev/null
check "settings.toml present -> no install" ""

# ensure_toml_block must match its marker literally: as a regex, "[environments.fidfab]" is
# a bracket expression that matches almost any line, which made the step a silent no-op.
scripts/setup.sh environment >/dev/null; scripts/setup.sh environment >/dev/null
n="$(grep -cF '[environments.fidfab]' "$tmp/home/.fabro/settings.toml")"
if [[ "$n" == 1 ]]; then echo "ok   environment step appends its block once"; else echo "FAIL environment step: $n blocks"; fail=1; fi
# The server moves the block into its catalog on start-up (and backs up both), so a catalog
# that already has the image gets neither the block nor a restart; another image gets both.
mkdir -p "$tmp/catalog/.fabro"; : > "$FIDFAB_TEST_LOG"
HOME="$tmp/catalog" FIDFAB_IMAGE=fidfab:latest SQLITE_STUB_IMAGE=fidfab:latest scripts/setup.sh environment >/dev/null
check "environment step leaves a catalog that has fidfab alone" ""
HOME="$tmp/catalog" FIDFAB_IMAGE=fidfab:latest SQLITE_STUB_IMAGE=fidfab:old scripts/setup.sh environment >/dev/null
check "environment step re-registers fidfab with another image" "server restart --no-upgrade-check"
grep -qF '[environments.fidfab]' "$tmp/catalog/.fabro/settings.toml" \
  && echo "ok   ... and appends its block" || { echo "FAIL environment step: no block for another image"; fail=1; }

# The Gemini catalog rows must declare reasoning and its effort levels, or Fabro refuses the
# medium effort the workflows request. Run before the secret checks below; its own secret call is discarded.
FIDFAB_LITELLM_DIR="$tmp/nolitellm" scripts/setup.sh litellm >/dev/null 2>&1 </dev/null || true
# Each model section must carry both lines (not just the file as a whole).
n="$(awk '/^\[llm\.providers\.litellm\.models\./ { m = $0 }
          m != "" && /^capabilities = .*reasoning = true, reasoning_effort = \{/ { c[m] = 1 }
          m != "" && /^protocol_options = \{ reasoning_effort_levels = true \}/ { p[m] = 1 }
          END { for (k in c) if (k in p) n++; print n + 0 }' "$tmp/home/.fabro/settings.toml")"
if [[ "$n" == 2 ]]; then echo "ok   litellm step declares reasoning effort on both Gemini models"; else echo "FAIL litellm step: $n models declare reasoning effort"; fail=1; fi
# A settings.toml from before Neon has a Carbon row, quoted or as Fabro rewrites it: the step renames it.
mkdir -p "$tmp/carbonhome/.fabro"
sed -e 's/models\."vertex-gemini-4-neon"/models.vertex-gemini-4-carbon/; s/"gemini-4-neon"/"gemini-4-carbon"/; s/Gemini 4 Neon/Gemini 4 Carbon/' \
  "$tmp/home/.fabro/settings.toml" > "$tmp/carbonhome/.fabro/settings.toml"
# The user's own row and other providers' Carbon stay, their api_model and display_name included.
printf '\n%s\n%s\n\n%s\n%s\n%s\n\n%s\n%s\n' '[llm.providers.litellm.models."vertex-gemini-4-carbon-eu"]' \
  'api_model = "gemini-4-carbon-eu"' '[llm.providers.gemini.models."gemini-4-carbon"]' 'display_name = "Gemini 4 Carbon"' \
  'api_model = "gemini-4-carbon"' '[llm.providers.other.models.vertex-gemini-4-carbon]' 'api_model = "gemini-4-carbon"' \
  | tee -a "$tmp/home/.fabro/settings.toml" >> "$tmp/carbonhome/.fabro/settings.toml"
cp "$tmp/carbonhome/.fabro/settings.toml" "$tmp/carbon.before"; echo mine > "$tmp/carbonhome/.fabro/settings.toml.bak"
out="$(HOME="$tmp/carbonhome" FIDFAB_LITELLM_DIR="$tmp/nolitellm" scripts/setup.sh litellm 2>&1 </dev/null || true)"
if diff <(grep -v '^$' "$tmp/home/.fabro/settings.toml") <(grep -v '^$' "$tmp/carbonhome/.fabro/settings.toml") >/dev/null &&
   [[ "$out" == *'renamed vertex-gemini-4-carbon'* && "$out" != *'lacks'* ]]; then
  echo "ok   litellm step renames a Carbon row to Neon"
else echo "FAIL litellm step left a Carbon row: $out"; diff "$tmp/home/.fabro/settings.toml" "$tmp/carbonhome/.fabro/settings.toml" || true; fail=1; fi
# The file before goes under a name of the step's own: settings.toml.bak is what people call their copy.
if cmp -s "$tmp/carbon.before" "$tmp/carbonhome/.fabro/settings.toml.before-neon" &&
   [[ "$(cat "$tmp/carbonhome/.fabro/settings.toml.bak")" == mine && "$out" == *'(the file before: '*'/settings.toml.before-neon)'* ]]; then
  echo "ok   litellm step keeps the file before the rename, and leaves the user's settings.toml.bak"
else echo "FAIL litellm step: no settings.toml.before-neon, or the user's settings.toml.bak overwritten: $out"; fail=1; fi
# The quoted table name, as the step itself wrote it, is renamed too.
mkdir -p "$tmp/carbonq/.fabro"
sed -e 's/models\."vertex-gemini-4-neon"/models."vertex-gemini-4-carbon"/; s/"gemini-4-neon"/"gemini-4-carbon"/; s/Gemini 4 Neon/Gemini 4 Carbon/' \
  "$tmp/home/.fabro/settings.toml" > "$tmp/carbonq/.fabro/settings.toml"
out="$(HOME="$tmp/carbonq" FIDFAB_LITELLM_DIR="$tmp/nolitellm" scripts/setup.sh litellm 2>&1 </dev/null || true)"
if diff <(grep -v '^$' "$tmp/home/.fabro/settings.toml") <(grep -v '^$' "$tmp/carbonq/.fabro/settings.toml") >/dev/null &&
   [[ "$out" == *'renamed vertex-gemini-4-carbon'* ]]; then
  echo "ok   litellm step renames a quoted Carbon row to Neon"
else echo "FAIL litellm step left a quoted Carbon row: $out"; fail=1; fi
# A default_model of the litellm provider set to Carbon by hand follows the row, either quoting of
# its key and value, its comment untouched; another provider's default_model stays.
other=$'[llm.providers.other]\ndefault_model = "vertex-gemini-4-carbon"'
for form in 'default_model = "ID"' "'default_model' = 'ID'  # was \"vertex-gemini-4-carbon\""; do
  { sed -e 's/models\."vertex-gemini-4-neon"/models."vertex-gemini-4-carbon"/; s/"gemini-4-neon"/"gemini-4-carbon"/; s/Gemini 4 Neon/Gemini 4 Carbon/' \
      -e "s/^default_model = .*/${form//ID/vertex-gemini-4-carbon}/" "$tmp/home/.fabro/settings.toml"; printf '%s\n' "$other"; } \
    > "$tmp/carbonq/.fabro/settings.toml"
  out="$(HOME="$tmp/carbonq" FIDFAB_LITELLM_DIR="$tmp/nolitellm" scripts/setup.sh litellm 2>&1 </dev/null || true)"
  if diff <({ sed "s/^default_model = .*/${form//ID/vertex-gemini-4-neon}/" "$tmp/home/.fabro/settings.toml"; printf '%s\n' "$other"; } | grep -v '^$') \
          <(grep -v '^$' "$tmp/carbonq/.fabro/settings.toml") >/dev/null &&
     [[ "$out" == *'renamed vertex-gemini-4-carbon'* ]]; then
    echo "ok   litellm step points the provider's default_model at Neon ($form)"
  else echo "FAIL litellm step left default_model on Carbon ($form): $out"; diff "$tmp/home/.fabro/settings.toml" "$tmp/carbonq/.fabro/settings.toml" || true; fail=1; fi
done
# Another provider's Carbon row alone is no LiteLLM row from before Neon: nothing is renamed.
mkdir -p "$tmp/otherhome/.fabro"
printf '%s\n%s\n' '[llm.providers.other.models.vertex-gemini-4-carbon]' 'api_model = "gemini-4-carbon"' \
  | tee "$tmp/other.before" > "$tmp/otherhome/.fabro/settings.toml"
out="$(HOME="$tmp/otherhome" FIDFAB_LITELLM_DIR="$tmp/nolitellm" scripts/setup.sh litellm 2>&1 </dev/null || true)"
if [[ "$(head -2 "$tmp/otherhome/.fabro/settings.toml")" == "$(cat "$tmp/other.before")" && "$out" != *'renamed'* ]]; then
  echo "ok   litellm step leaves another provider's Carbon row alone"
else echo "FAIL litellm step renamed another provider's Carbon row: $out"; fail=1; fi
# A quoted row name that goes on with a dot is one key, a row of the user's own: beside a Carbon
# row it stays as it is and is not taken for Neon, and alone it starts no rename.
mkdir -p "$tmp/dothome/.fabro"
for mine in vertex-gemini-4-carbon.1 vertex-gemini-4-neon.1; do
  row="[llm.providers.litellm.models.\"$mine\"]"$'\napi_model = "gemini-4-carbon"\ndisplay_name = "Gemini 4 Carbon pinned"'
  { sed -e 's/models\."vertex-gemini-4-neon"/models."vertex-gemini-4-carbon"/; s/"gemini-4-neon"/"gemini-4-carbon"/; s/Gemini 4 Neon/Gemini 4 Carbon/' \
      "$tmp/home/.fabro/settings.toml"; printf '%s\n' "$row"; } > "$tmp/dothome/.fabro/settings.toml"
  out="$(HOME="$tmp/dothome" FIDFAB_LITELLM_DIR="$tmp/nolitellm" scripts/setup.sh litellm 2>&1 </dev/null || true)"
  if diff <(grep -v '^$' "$tmp/home/.fabro/settings.toml"; printf '%s\n' "$row") <(grep -v '^$' "$tmp/dothome/.fabro/settings.toml") >/dev/null &&
     [[ "$out" == *'renamed vertex-gemini-4-carbon'* ]]; then
    echo "ok   litellm step renames a Carbon row beside a row \"$mine\", which stays"
  else echo "FAIL litellm step beside a row \"$mine\": $out"; diff "$tmp/home/.fabro/settings.toml" "$tmp/dothome/.fabro/settings.toml" || true; fail=1; fi
  printf '%s\n' "$row" | tee "$tmp/dot.before" > "$tmp/dothome/.fabro/settings.toml"
  out="$(HOME="$tmp/dothome" FIDFAB_LITELLM_DIR="$tmp/nolitellm" scripts/setup.sh litellm 2>&1 </dev/null || true)"
  if [[ "$(head -3 "$tmp/dothome/.fabro/settings.toml")" == "$(cat "$tmp/dot.before")" && "$out" != *'renamed'* ]]; then
    echo "ok   litellm step leaves a row \"$mine\" alone"
  else echo "FAIL litellm step renamed a row \"$mine\": $out"; fail=1; fi
done
# A file that already has the Neon row keeps a Carbon row of its own: renaming would duplicate the table.
mkdir -p "$tmp/bothhome/.fabro"
{ cat "$tmp/home/.fabro/settings.toml"; printf '\n[llm.providers.litellm.models."vertex-gemini-4-carbon"]\napi_model = "gemini-4-carbon"\n'; } \
  > "$tmp/bothhome/.fabro/settings.toml"
cp "$tmp/bothhome/.fabro/settings.toml" "$tmp/both.before"
out="$(HOME="$tmp/bothhome" FIDFAB_LITELLM_DIR="$tmp/nolitellm" scripts/setup.sh litellm 2>&1 </dev/null || true)"
if cmp -s "$tmp/both.before" "$tmp/bothhome/.fabro/settings.toml" && [[ "$out" != *'renamed'* ]]; then
  echo "ok   litellm step leaves a Carbon row beside an existing Neon row"
else echo "FAIL litellm step renamed Carbon although Neon was there: $out"; fail=1; fi
# Single quotes are TOML too: a Neon row under 'name' counts as there, and a Carbon row under
# 'name' is renamed, its single-quoted api_model with it.
sed 's/models\."vertex-gemini-4-neon"/models.'\''vertex-gemini-4-neon'\''/' "$tmp/both.before" > "$tmp/bothhome/.fabro/settings.toml"
cp "$tmp/bothhome/.fabro/settings.toml" "$tmp/both1.before"
out="$(HOME="$tmp/bothhome" FIDFAB_LITELLM_DIR="$tmp/nolitellm" scripts/setup.sh litellm 2>&1 </dev/null || true)"
if cmp -s "$tmp/both1.before" "$tmp/bothhome/.fabro/settings.toml" && [[ "$out" != *'renamed'* ]]; then
  echo "ok   litellm step leaves a Carbon row beside a single-quoted Neon row"
else echo "FAIL litellm step renamed Carbon although a single-quoted Neon was there: $out"; fail=1; fi
# A Neon defined with dotted keys or an inline table counts as there too: a [table] header for it
# beside them would be invalid TOML, so the Carbon row stays and the step says so.
carbon=$'[llm.providers.litellm.models."vertex-gemini-4-carbon"]\napi_model = "gemini-4-carbon"'
for neon in 'models.vertex-gemini-4-neon.api_model = "gemini-4-neon"' \
    $'\n[llm.providers.litellm.models]\nvertex-gemini-4-neon.api_model = "gemini-4-neon"' \
    $'\n[llm.providers.litellm.models]\n"vertex-gemini-4-neon" = { api_model = "gemini-4-neon" }'; do
  printf '[llm.providers.litellm]\n%s\n\n%s\n' "$neon" "$carbon" | tee "$tmp/both2.before" > "$tmp/bothhome/.fabro/settings.toml"
  out="$(HOME="$tmp/bothhome" FIDFAB_LITELLM_DIR="$tmp/nolitellm" scripts/setup.sh litellm 2>&1 </dev/null || true)"
  if cmp -s "$tmp/both2.before" "$tmp/bothhome/.fabro/settings.toml" &&
     [[ "$out" != *'renamed vertex'* && "$out" == *'WARNING: '*'the Carbon row is not renamed'* ]]; then
    echo "ok   litellm step leaves a Carbon row beside a Neon of ${neon##*$'\n'}"
  else echo "FAIL litellm step renamed Carbon beside a Neon of ${neon##*$'\n'}: $out"; fail=1; fi
done
mkdir -p "$tmp/carbons/.fabro"
sed -e "s/models\.\"vertex-gemini-4-neon\"/models.'vertex-gemini-4-carbon'/; s/\"gemini-4-neon\"/'gemini-4-carbon'/; s/Gemini 4 Neon/Gemini 4 Carbon/" \
  "$tmp/home/.fabro/settings.toml" > "$tmp/carbons/.fabro/settings.toml"
out="$(HOME="$tmp/carbons" FIDFAB_LITELLM_DIR="$tmp/nolitellm" scripts/setup.sh litellm 2>&1 </dev/null || true)"
if diff <(grep -v '^$' "$tmp/home/.fabro/settings.toml" | sed "s/\"gemini-4-neon\"/'gemini-4-neon'/") \
        <(grep -v '^$' "$tmp/carbons/.fabro/settings.toml") >/dev/null &&
   [[ "$out" == *'renamed vertex-gemini-4-carbon'* ]]; then
  echo "ok   litellm step renames a single-quoted Carbon row to Neon"
else echo "FAIL litellm step left a single-quoted Carbon row: $out"; diff "$tmp/home/.fabro/settings.toml" "$tmp/carbons/.fabro/settings.toml" || true; fail=1; fi
# TOML allows quoted keys: "api_model" and 'display_name' of a Carbon row are renamed too, quotes kept.
sed -e 's/models\."vertex-gemini-4-neon"/models."vertex-gemini-4-carbon"/; s/^api_model = "gemini-4-neon"/"api_model" = "gemini-4-carbon"/' \
  -e "s/^display_name = \"Gemini 4 Neon/'display_name' = \"Gemini 4 Carbon/" \
  "$tmp/home/.fabro/settings.toml" > "$tmp/carbons/.fabro/settings.toml"
out="$(HOME="$tmp/carbons" FIDFAB_LITELLM_DIR="$tmp/nolitellm" scripts/setup.sh litellm 2>&1 </dev/null || true)"
if diff <(grep -v '^$' "$tmp/home/.fabro/settings.toml" | sed -e 's/^api_model = "gemini-4-neon"/"api_model" = "gemini-4-neon"/' \
          -e "s/^display_name = \"Gemini 4 Neon/'display_name' = \"Gemini 4 Neon/") \
        <(grep -v '^$' "$tmp/carbons/.fabro/settings.toml") >/dev/null &&
   [[ "$out" == *'renamed vertex-gemini-4-carbon'* ]]; then
  echo "ok   litellm step renames a Carbon row with quoted keys to Neon"
else echo "FAIL litellm step left a Carbon row with quoted keys: $out"; diff "$tmp/home/.fabro/settings.toml" "$tmp/carbons/.fabro/settings.toml" || true; fail=1; fi
# A rename that fails (disk full, an I/O error) names the backup to restore from and stops the step.
mkdir -p "$tmp/failawk/bin"
printf '#!/usr/bin/env bash\n[[ "$*" == *"carbon="* ]] && exit 2\nexec %q "$@"\n' "$(command -v awk)" > "$tmp/failawk/bin/awk"
chmod +x "$tmp/failawk/bin/awk"
cp "$tmp/carbon.before" "$tmp/carbons/.fabro/settings.toml"
out="$(PATH="$tmp/failawk/bin:$PATH" HOME="$tmp/carbons" FIDFAB_LITELLM_DIR="$tmp/nolitellm" scripts/setup.sh litellm 2>&1 </dev/null)" && rc=0 || rc=$?
if [[ $rc -ne 0 && "$out" == *'restore '*'/settings.toml from '*'/settings.toml.before-neon'* && "$out" != *'renamed vertex-gemini-4-carbon'* ]] &&
   cmp -s "$tmp/carbon.before" "$tmp/carbons/.fabro/settings.toml.before-neon"; then
  echo "ok   litellm step names the backup when the Carbon rename fails"
else echo "FAIL litellm step did not name the backup after a failed rename (rc $rc): $out"; fail=1; fi
# TOML allows blanks around the dots of a table name: such a Neon row is there too, and such a
# Carbon row is renamed.
sed 's/models\."vertex-gemini-4-neon"/models . "vertex-gemini-4-neon"/' "$tmp/both.before" > "$tmp/bothhome/.fabro/settings.toml"
cp "$tmp/bothhome/.fabro/settings.toml" "$tmp/both2.before"
out="$(HOME="$tmp/bothhome" FIDFAB_LITELLM_DIR="$tmp/nolitellm" scripts/setup.sh litellm 2>&1 </dev/null || true)"
if cmp -s "$tmp/both2.before" "$tmp/bothhome/.fabro/settings.toml" && [[ "$out" != *'renamed'* && "$out" != *'lacks'* ]]; then
  echo "ok   litellm step leaves a Carbon row beside a Neon row with blanks around its dots"
else echo "FAIL litellm step renamed Carbon although a Neon row with blanks was there: $out"; fail=1; fi
sed -e 's/models\."vertex-gemini-4-neon"/models  .  "vertex-gemini-4-carbon"/; s/"gemini-4-neon"/"gemini-4-carbon"/; s/Gemini 4 Neon/Gemini 4 Carbon/' \
  "$tmp/home/.fabro/settings.toml" > "$tmp/carbons/.fabro/settings.toml"
out="$(HOME="$tmp/carbons" FIDFAB_LITELLM_DIR="$tmp/nolitellm" scripts/setup.sh litellm 2>&1 </dev/null || true)"
if diff <(grep -v '^$' "$tmp/home/.fabro/settings.toml") <(grep -v '^$' "$tmp/carbons/.fabro/settings.toml") >/dev/null &&
   [[ "$out" == *'renamed vertex-gemini-4-carbon'* ]]; then
  echo "ok   litellm step renames a Carbon row with blanks around its dots to Neon"
else echo "FAIL litellm step left a Carbon row with blanks around its dots: $out"; diff "$tmp/home/.fabro/settings.toml" "$tmp/carbons/.fabro/settings.toml" || true; fail=1; fi
# A block written before the reasoning_effort keys existed is left alone, but the step says so.
mkdir -p "$tmp/oldhome/.fabro"
grep -vF 'protocol_options = ' "$tmp/home/.fabro/settings.toml" > "$tmp/oldhome/.fabro/settings.toml"
out="$(HOME="$tmp/oldhome" FIDFAB_LITELLM_DIR="$tmp/nolitellm" scripts/setup.sh litellm 2>&1 </dev/null || true)"
n="$(grep -cF 'protocol_options = ' "$tmp/oldhome/.fabro/settings.toml" || true)"
if [[ "$out" == *'models."vertex-gemini-3.8-flash"] lacks protocol_options.reasoning_effort_levels = true'* &&
      "$out" == *'models."vertex-gemini-4-neon"] lacks protocol_options.reasoning_effort_levels = true'* &&
      "$out" != *"lacks capabilities.reasoning"* && "$out" != *'does not support reasoning'* && "$n" == 0 ]]; then
  echo "ok   litellm step warns about an existing block without reasoning effort"
else echo "FAIL litellm step: no warning for an old block (or block rewritten: $n): $out"; fail=1; fi
# Only one model updated by hand: the other is still reported, for each key.
awk '/^\[llm\.providers\.litellm\.models\."vertex-gemini-4-neon"\]/ { neon = 1 }
     neon && /^capabilities = / { print "capabilities = { text = true, tools = true }"; next }
     neon && /^protocol_options = / { next }
     { print }' "$tmp/home/.fabro/settings.toml" > "$tmp/oldhome/.fabro/settings.toml"
out="$(HOME="$tmp/oldhome" FIDFAB_LITELLM_DIR="$tmp/nolitellm" scripts/setup.sh litellm 2>&1 </dev/null || true)"
if [[ "$out" == *'models."vertex-gemini-4-neon"] lacks capabilities.reasoning = true'* &&
      "$out" == *'models."vertex-gemini-4-neon"] lacks capabilities.reasoning_effort'* &&
      "$out" == *'models."vertex-gemini-4-neon"] lacks protocol_options.reasoning_effort_levels = true'* &&
      "$out" != *'models."vertex-gemini-3.8-flash"] lacks'* ]]; then
  echo "ok   litellm step checks each Gemini model section"
else echo "FAIL litellm step: partly updated block not reported per model: $out"; fail=1; fi
# Sub-table and dotted forms count; an effort table without medium does not.
awk '/^\[llm\.providers\.litellm\.models\."vertex-gemini-4-neon"\]/ { neon = 1 }
     neon && /^capabilities = / { next }
     neon && /^protocol_options = / { next }
     { print }
     END { print "[llm.providers.litellm.models.\"vertex-gemini-4-neon\".capabilities]"
           print "text = true"
           print "reasoning = true"
           print "reasoning_effort = { low = true, high = true }   # no medium"
           print "[llm.providers.litellm.models.\"vertex-gemini-4-neon\".protocol_options]"
           print "reasoning_effort_levels = true"
           print "[llm.providers.litellm.models.\"vertex-gemini-3.8-flash\".capabilities]"
           print "reasoning = true"
           print "[llm.providers.litellm.models.\"vertex-gemini-3.8-flash\".capabilities.reasoning_effort]"
           print "medium = true" }' "$tmp/home/.fabro/settings.toml" > "$tmp/oldhome/.fabro/settings.toml"
sed -i '/^\[llm\.providers\.litellm\.models\."vertex-gemini-3\.8-flash"\]/,/^$/{/^capabilities = /d}' "$tmp/oldhome/.fabro/settings.toml"
out="$(HOME="$tmp/oldhome" FIDFAB_LITELLM_DIR="$tmp/nolitellm" scripts/setup.sh litellm 2>&1 </dev/null || true)"
if [[ "$out" == *'models."vertex-gemini-4-neon"] lacks capabilities.reasoning_effort'* &&
      "$out" != *'models."vertex-gemini-4-neon"] lacks protocol_options'* &&
      "$out" != *'lacks capabilities.reasoning = true'* &&
      "$out" != *'models."vertex-gemini-3.8-flash"] lacks'* ]]; then
  echo "ok   litellm step reads sub-table forms and requires medium"
else echo "FAIL litellm step: sub-table forms or missing medium misread: $out"; fail=1; fi
# Fabro refuses every effort of a row without reasoning = true, whatever levels it lists: the
# step says so, and does not take reasoning_effort for it, in either inline form.
for row in 'capabilities = { text = true, tools = true, reasoning_effort = { low = true, medium = true, high = true } }' \
           'capabilities.reasoning_effort = { low = true, medium = true, high = true }'; do
  awk -v row="$row" '/^\[llm\.providers\.litellm\.models\."vertex-gemini-4-neon"\]/ { neon = 1 }
       neon && /^capabilities = / { print row; next }
       { print }' "$tmp/home/.fabro/settings.toml" > "$tmp/oldhome/.fabro/settings.toml"
  out="$(HOME="$tmp/oldhome" FIDFAB_LITELLM_DIR="$tmp/nolitellm" scripts/setup.sh litellm 2>&1 </dev/null || true)"
  if [[ "$out" == *'models."vertex-gemini-4-neon"] lacks capabilities.reasoning = true, so every node'*'does not support reasoning'* &&
        "$out" != *'lacks capabilities.reasoning_effort'* && "$out" != *'models."vertex-gemini-3.8-flash"] lacks'* ]]; then
    echo "ok   litellm step requires reasoning itself of a row that lists the levels: ${row%% =*}"
  else echo "FAIL litellm step: a Neon row without reasoning not reported in '$row': $out"; fail=1; fi
done
# reasoning = true is read first or after the nested table in an inline table, and dotted beside
# the model's keys, each key bare or quoted; false, or the string "true", is not true. awk -v turns
# each \n into a line break.
for case in 'quiet|capabilities = { reasoning = true, text = true, reasoning_effort = { low = true, medium = true, high = true } }' \
            'quiet|capabilities = { text = true, reasoning_effort = { low = true, medium = true, high = true }, reasoning = true }' \
            'quiet|capabilities.reasoning = true\ncapabilities.reasoning_effort = { low = true, medium = true, high = true }' \
            "quiet|capabilities = { text = true, \"reasoning\" = true, 'reasoning_effort' = { low = true, 'medium' = true, \"high\" = true } }" \
            "quiet|\"capabilities\".'reasoning' = true\n'capabilities'.\"reasoning_effort\" = { low = true, medium = true, high = true }" \
            'warn|capabilities = { text = true, reasoning = false, reasoning_effort = { low = true, medium = true, high = true } }' \
            'warn|capabilities.reasoning = false\ncapabilities.reasoning_effort = { low = true, medium = true, high = true }' \
            'warn|capabilities = { text = true, reasoning = "true", reasoning_effort = { low = true, medium = true, high = true } }'; do
  want="${case%%|*}"; row="${case#*|}"
  awk -v row="$row" '/^\[llm\.providers\.litellm\.models\."vertex-gemini-4-neon"\]/ { neon = 1 }
       neon && /^capabilities = / { print row; next }
       { print }' "$tmp/home/.fabro/settings.toml" > "$tmp/oldhome/.fabro/settings.toml"
  out="$(HOME="$tmp/oldhome" FIDFAB_LITELLM_DIR="$tmp/nolitellm" scripts/setup.sh litellm 2>&1 </dev/null || true)"
  got=quiet; [[ "$out" == *'models."vertex-gemini-4-neon"] lacks capabilities.reasoning = true'* ]] && got=warn
  if [[ "$got" == "$want" && "$out" != *'lacks capabilities.reasoning_effort'* ]]; then
    echo "ok   litellm step reads reasoning in '${row%%\\n*}': $want"
  else echo "FAIL litellm step: '$row' should $want: $out"; fail=1; fi
done
# The workflows ask Neon for high too (the review that stands in for Codex): a row without it is reported.
awk '/^\[llm\.providers\.litellm\.models\."vertex-gemini-4-neon"\]/ { neon = 1 }
     neon && /^capabilities = / { print "capabilities = { text = true, reasoning_effort = { low = true, medium = true } }"; next }
     { print }' "$tmp/home/.fabro/settings.toml" > "$tmp/oldhome/.fabro/settings.toml"
out="$(HOME="$tmp/oldhome" FIDFAB_LITELLM_DIR="$tmp/nolitellm" scripts/setup.sh litellm 2>&1 </dev/null || true)"
if [[ "$out" == *'models."vertex-gemini-4-neon"] lacks capabilities.reasoning_effort.high = true'* &&
      "$out" != *'lacks capabilities.reasoning_effort.medium'* && "$out" != *'models."vertex-gemini-3.8-flash"] lacks'* ]]; then
  echo "ok   litellm step requires high of Neon"
else echo "FAIL litellm step: a Neon row without high not reported: $out"; fail=1; fi
# xhigh is not high, in either inline form.
for row in 'capabilities = { text = true, reasoning_effort = { low = true, medium = true, xhigh = true } }' \
           'capabilities.reasoning_effort = { low = true, medium = true, xhigh = true }'; do
  awk -v row="$row" '/^\[llm\.providers\.litellm\.models\."vertex-gemini-4-neon"\]/ { neon = 1 }
       neon && /^capabilities = / { print row; next }
       { print }' "$tmp/home/.fabro/settings.toml" > "$tmp/oldhome/.fabro/settings.toml"
  out="$(HOME="$tmp/oldhome" FIDFAB_LITELLM_DIR="$tmp/nolitellm" scripts/setup.sh litellm 2>&1 </dev/null || true)"
  if [[ "$out" == *'models."vertex-gemini-4-neon"] lacks capabilities.reasoning_effort.high = true'* &&
        "$out" != *'lacks capabilities.reasoning_effort.medium'* ]]; then
    echo "ok   litellm step does not take xhigh for high: ${row%% =*}"
  else echo "FAIL litellm step: xhigh taken for high in '$row': $out"; fail=1; fi
done
# A complete Neon row whose table name has no quotes, as Fabro writes a bare key, is no warning.
sed 's/models\."vertex-gemini-4-neon"/models.vertex-gemini-4-neon/' "$tmp/home/.fabro/settings.toml" > "$tmp/oldhome/.fabro/settings.toml"
out="$(HOME="$tmp/oldhome" FIDFAB_LITELLM_DIR="$tmp/nolitellm" scripts/setup.sh litellm 2>&1 </dev/null || true)"
if grep -q '^\[llm\.providers\.litellm\.models\.vertex-gemini-4-neon\]' "$tmp/oldhome/.fabro/settings.toml" && [[ "$out" != *WARNING*lacks* ]]; then
  echo "ok   litellm step reads a Neon table name without quotes"
else echo "FAIL litellm step warns about an unquoted Neon row: $out"; fail=1; fi
# base_url is compared as a whole line, a comment after it aside: another path on the proxy's
# port is not the one Fabro needs.
for url in 'v1"  # the proxy' v1beta\" v1/\"; do
  sed "s|localhost:4000/v1\"|localhost:4000/$url|" "$tmp/home/.fabro/settings.toml" > "$tmp/oldhome/.fabro/settings.toml"
  out="$(HOME="$tmp/oldhome" FIDFAB_LITELLM_DIR="$tmp/nolitellm" scripts/setup.sh litellm 2>&1 </dev/null || true)"
  warned=no; [[ "$out" == *'lacks base_url = "http://localhost:4000/v1";'* ]] && warned=yes
  if [[ "$warned" == "$([[ $url == v1\"* ]] && echo no || echo yes)" && "$out" != *"lacks ["* ]]; then
    echo "ok   litellm step reads base_url .../$url: warned $warned"
  else echo "FAIL litellm step misreads base_url .../$url: $out"; fail=1; fi
done
# CRLF line ends, as a file edited on Windows has: the Carbon row is renamed, its line ends kept,
# and every check reads the row as current.
sed -e 's/models\."vertex-gemini-4-neon"/models."vertex-gemini-4-carbon"/; s/"gemini-4-neon"/"gemini-4-carbon"/; s/Gemini 4 Neon/Gemini 4 Carbon/' \
  -e 's/$/\r/' "$tmp/home/.fabro/settings.toml" > "$tmp/carbons/.fabro/settings.toml"
out="$(HOME="$tmp/carbons" FIDFAB_LITELLM_DIR="$tmp/nolitellm" scripts/setup.sh litellm 2>&1 </dev/null || true)"
if cmp -s <(sed 's/$/\r/' "$tmp/home/.fabro/settings.toml") "$tmp/carbons/.fabro/settings.toml" &&
   [[ "$out" == *'renamed vertex-gemini-4-carbon'* && "$out" != *WARNING* ]]; then
  echo "ok   litellm step reads a settings.toml with CRLF line ends"
else echo "FAIL litellm step misreads a settings.toml with CRLF line ends: $out"; fail=1; fi
out="$(FIDFAB_LITELLM_DIR="$tmp/nolitellm" scripts/setup.sh litellm 2>&1 </dev/null || true)"
if [[ "$out" != *WARNING*lacks* ]]; then echo "ok   litellm step is quiet about a current block"
else echo "FAIL litellm step warns about a current block: $out"; fail=1; fi
: > "$FIDFAB_TEST_LOG"

# author: git config user.name/email land in [run.git.author] once, TOML-escaped.
author_cfg() { GIT_CONFIG_COUNT=2 GIT_CONFIG_KEY_0=user.name GIT_CONFIG_VALUE_0="$1" \
  GIT_CONFIG_KEY_1=user.email GIT_CONFIG_VALUE_1="$2" scripts/setup.sh author; }
: > "$FIDFAB_TEST_LOG" # drop the environment step's restarts
author_cfg Ada '' >/dev/null
if grep -qF '[run.git.author]' "$tmp/home/.fabro/settings.toml"; then echo "FAIL author step: wrote a block without user.email"; fail=1; else echo "ok   author step skips when user.email is unset"; fi
author_cfg 'Ada "A\B" Lovelace' ada@example.com >/dev/null
author_cfg 'Ada "A\B" Lovelace' ada@example.com >/dev/null
check "author step restarts the server only when it adds the block" "server restart --no-upgrade-check"
# The matching lines must be exactly these, once each: a second block repeats them, wrong
# escaping drops the name line.
want="$(printf '%s\n' '[run.git.author]' 'name = "Ada \"A\\B\" Lovelace"' 'email = "ada@example.com"')"
got="$(grep -xF -f <(printf '%s\n' "$want") "$tmp/home/.fabro/settings.toml" || true)"
if [[ "$got" == "$want" ]]; then echo "ok   author step writes git config identity once, TOML-escaped"; else echo "FAIL author step: $got"; fail=1; fi
if [[ "$(author_cfg Other other@example.com)" == *WARNING* ]]; then echo "ok   author step warns when git config changed"; else echo "FAIL author step: no warning"; fail=1; fi
: > "$FIDFAB_TEST_LOG"

FABRO_STUB_SECRETS="BRAVE_SEARCH_API_KEY CLAUDE_CODE_OAUTH_TOKEN" scripts/setup.sh brave claude >/dev/null
check "secrets already in the vault -> not requested again" ""

FABRO_STUB_SECRETS="BRAVE_SEARCH_API_KEY_OLD" scripts/setup.sh brave >/dev/null
check "secret missing -> requested" \
  "secret set --no-upgrade-check --description Brave Search API key for Fabro web_search BRAVE_SEARCH_API_KEY"

# Codex: no login on this host and the secret is set -> nothing asked; with an auth.json the
# secret is refreshed from it, which asks nothing either.
export CODEX_HOME="$tmp/codex"; mkdir -p "$CODEX_HOME"
FABRO_STUB_SECRETS=CODEX_AUTH_JSON_B64 scripts/setup.sh codex >/dev/null
check "codex secret set, no auth.json -> no login, no prompt" ""

echo '{}' > "$CODEX_HOME/auth.json"
FABRO_STUB_SECRETS=CODEX_AUTH_JSON_B64 scripts/setup.sh codex >/dev/null
check "codex secret set, auth.json present -> refreshed from it" \
  "secret set --no-upgrade-check --value-stdin --description base64 of ~/.codex/auth.json (ChatGPT login or API key) CODEX_AUTH_JSON_B64"
rm "$CODEX_HOME/auth.json"
FABRO_STUB_SECRETS=CODEX_AUTH_JSON_B64 scripts/setup.sh --replace codex </dev/null >/dev/null
check "--replace: codex secret set, no auth.json -> a new login, stored" \
  "codex login --device-auth
secret set --no-upgrade-check --value-stdin --description base64 of ~/.codex/auth.json (ChatGPT login or API key) CODEX_AUTH_JSON_B64"
FABRO_STUB_SECRETS=CODERABBIT_API_KEY scripts/setup.sh coderabbit </dev/null >/dev/null
check "coderabbit secret set -> kept" ""
FABRO_STUB_SECRETS=CODERABBIT_API_KEY scripts/setup.sh --replace coderabbit </dev/null >/dev/null
check "--replace: coderabbit secret set -> asked again" \
  "secret set --no-upgrade-check --description CodeRabbit agentic API key for coderabbit review --agent CODERABBIT_API_KEY"

# github-app registers an App for the organization typed in (or the user's own account) unless
# Fabro already uses one, and then gives the App's own addresses for its permissions.
mkdir -p "$tmp/apphome/.fabro"
# Only [server.integrations.github] counts, not a key of the same name in another table.
printf '[server.integrations.slack]\nstrategy = "app"\n[server.integrations.github]\nstrategy = "token"\n' \
  > "$tmp/apphome/.fabro/settings.toml"
printf '\nacme\n' | HOME="$tmp/apphome" scripts/setup.sh github-app >/dev/null
check "github-app registers an organization's App" \
  "install github --no-upgrade-check --non-interactive --strategy app --owner org:acme"
echo | HOME="$tmp/apphome" scripts/setup.sh github-app >/dev/null
check "... or one for the user's own account" \
  "install github --no-upgrade-check --non-interactive --strategy app --owner personal"
if ! printf '\nacme; rm -rf /\n' | HOME="$tmp/apphome" scripts/setup.sh github-app >/dev/null 2>&1; then
  echo "ok   github-app refuses an invalid organization name"; else echo "FAIL github-app accepted an invalid name"; fail=1; fi
check "... without registering" ""
# A slug at the first prompt adopts that App instead of registering one: its IDs and owner from
# GitHub, a key and secrets into the vault, then the settings table (comments and other tables
# kept). Unless gh can read the App and the file is a private key, Fabro is left as it was.
# The header has the spaces TOML allows inside its brackets: missing it would add a second table.
printf -- '-----BEGIN RSA PRIVATE KEY-----\nx\n-----END RSA PRIVATE KEY-----\n' > "$tmp/key.pem"
token_settings() {
  printf '# kept\n[ server.integrations.github ] # token\nstrategy = "token"\n\n# web\n[server.web]\nenabled = true\n' \
    > "$tmp/apphome/.fabro/settings.toml"
}
token_settings
adopt() { printf '%s\n%s\n' "${2:-acme-bot}" "$1" | HOME="$tmp/apphome" scripts/setup.sh github-app 2>&1; }
on_token() { grep -qxF 'strategy = "token"' "$tmp/apphome/.fabro/settings.toml"; }
if ! adopt "$tmp/key.pem" >/dev/null && ! GH_STUB_APP="123456 Iv1.abc acme" adopt /dev/null >/dev/null &&
   ! GH_STUB_APP="123456  acme" adopt "$tmp/key.pem" >/dev/null && # an App that shows no client ID
   ! GH_STUB_APP="123456 Iv1.abc acme" adopt "$tmp/key.pem" 'acme bot;' >/dev/null && on_token; then
  echo "ok   github-app refuses an App gh cannot read, a bad slug and a file that is not a private key"
else echo "FAIL github-app adopted an App it could not read, a bad slug or a bad key file"; fail=1; fi
check "... storing nothing" ""
# The settings change last: a secret that fails to store leaves Fabro on the token strategy.
if ! FABRO_STUB_FAIL_SECRET=1 GH_STUB_APP="123456 Iv1.abc acme" adopt "$tmp/key.pem" >/dev/null && on_token; then
  echo "ok   github-app keeps the token strategy when a secret fails to store"
else echo "FAIL github-app switched strategy although a secret failed to store"; fail=1; fi
: > "$FIDFAB_TEST_LOG"
out="$(GH_STUB_APP="123456 Iv1.abc acme" adopt "$tmp/key.pem")"
stored="secret set --no-upgrade-check --type file --value-stdin --description private key of the GitHub App acme-bot GITHUB_APP_PRIVATE_KEY
secret set --no-upgrade-check --description client secret of the GitHub App acme-bot GITHUB_APP_CLIENT_SECRET
secret set --no-upgrade-check --value-stdin --description random: fidfab takes no GitHub webhooks GITHUB_APP_WEBHOOK_SECRET
server restart --no-upgrade-check"
check "github-app adopts an existing App: key and secrets in, a restart, then the gh token out, no registration" \
  "$stored
secret rm --no-upgrade-check GITHUB_TOKEN"
want=$'# kept\n[server.integrations.github]\nstrategy = "app"\napp_id = "123456"\nclient_id = "Iv1.abc"\nslug = "acme-bot"\n\n# web\n[server.web]\nenabled = true'
if [[ "$(cat "$tmp/apphome/.fabro/settings.toml")" == "$want" &&
      "$out" == *"https://github.com/organizations/acme/settings/apps/acme-bot and"* &&
      "$out" == *"https://github.com/apps/acme-bot/installations/new"* && "$out" != *WARNING* ]]; then
  echo "ok   github-app points the settings at the adopted App and names its pages"
else echo "FAIL github-app adopted settings: $(cat "$tmp/apphome/.fabro/settings.toml") / $out"; fail=1; fi
# A restart that fails may mean the server could not read the settings: the gh token stays.
token_settings
out="$(FABRO_STUB_FAIL_RESTART=1 GH_STUB_APP="123456 Iv1.abc acme" adopt "$tmp/key.pem")"
check "github-app keeps the gh token when the server does not restart" "$stored"
if [[ "$out" == *"WARNING: fabro server restart failed"* ]]; then echo "ok   ... and says so"
else echo "FAIL github-app restart failure went unreported: $out"; fail=1; fi
# The switch is meant to take the gh token out of the vault: one still listed is reported.
token_settings
out="$(FABRO_STUB_SECRETS=GITHUB_TOKEN GH_STUB_APP="123456 Iv1.abc acme" adopt "$tmp/key.pem")"
if [[ "$out" == *"WARNING: could not confirm that GITHUB_TOKEN left the vault"* ]]; then
  echo "ok   github-app says when the gh token is still in the vault"
else echo "FAIL github-app left the gh token in the vault unreported: $out"; fail=1; fi
: > "$FIDFAB_TEST_LOG"
# Settings without the table get it appended; a personal App's page; a key path under ~.
printf '[server.web]\nenabled = true\n' > "$tmp/apphome/.fabro/settings.toml"
cp "$tmp/key.pem" "$tmp/apphome/key.pem"
# shellcheck disable=SC2088  # the literal ~ is what the step has to expand
out="$(GH_STUB_APP="123456 Iv1.abc " adopt '~/key.pem')"
want=$'[server.web]\nenabled = true\n\n[server.integrations.github]\nstrategy = "app"\napp_id = "123456"\nclient_id = "Iv1.abc"\nslug = "acme-bot"'
if [[ "$(cat "$tmp/apphome/.fabro/settings.toml")" == "$want" &&
      "$out" == *"https://github.com/settings/apps/acme-bot and"* ]]; then
  echo "ok   github-app appends the table when there is none, for a personal App and a ~ key path"
else echo "FAIL github-app appended settings: $(cat "$tmp/apphome/.fabro/settings.toml") / $out"; fail=1; fi
: > "$FIDFAB_TEST_LOG"
printf '[server.integrations.github]\nstrategy = \047app\047  # set by hand\nslug = "fabro-acme"\n' \
  > "$tmp/apphome/.fabro/settings.toml"
out="$(HOME="$tmp/apphome" scripts/setup.sh github-app </dev/null)"
check "github-app keeps an App already set up" ""
if [[ "$out" == *"https://github.com/settings/apps/fabro-acme/permissions"* &&
      "$out" == *"https://github.com/apps/fabro-acme/installations/new"* ]]; then
  echo "ok   github-app names the App's permission and installation pages"
else echo "FAIL github-app pages: $out"; fail=1; fi
out="$(GH_STUB_LOGIN=acme HOME="$tmp/apphome" scripts/setup.sh github-app </dev/null)"
if [[ "$out" == *"https://github.com/organizations/acme/settings/apps/fabro-acme/permissions"* ]]; then
  echo "ok   github-app gives an organization's App its organization's settings page"
else echo "FAIL github-app organization page: $out"; fail=1; fi
: > "$FIDFAB_TEST_LOG"
# Fabro's App install leaves only GitHub sign-in, which locks out the CLI's dev token: the step
# adds it back once (restarting the server), whatever a comment says, and leaves
# [server.auth.github] alone.
printf '[server.auth]\nmethods = ["github"]  # dev-token off\n\n[server.auth.github]\nallowed_usernames = ["octocat"]\n' \
  >> "$tmp/apphome/.fabro/settings.toml"
HOME="$tmp/apphome" scripts/setup.sh github-app </dev/null >/dev/null
HOME="$tmp/apphome" scripts/setup.sh github-app </dev/null >/dev/null
check "github-app restarts the server only when it adds the dev-token login" "server restart --no-upgrade-check"
got="$(grep -E '^(methods|allowed_usernames) =' "$tmp/apphome/.fabro/settings.toml")"
if [[ "$got" == $'methods = ["dev-token", "github"]  # dev-token off\nallowed_usernames = ["octocat"]' ]]; then
  echo "ok   github-app keeps the dev-token login next to GitHub sign-in"
else echo "FAIL github-app auth methods: $got"; fail=1; fi

exit "$fail"
