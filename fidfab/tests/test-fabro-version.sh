#!/usr/bin/env bash
# test-fabro-version.sh — host-side check of scripts/fabro-version.sh, the Fabro release CI
# is pinned to: `install` puts the release the pin names into ~/.fabro/bin, and nothing when
# the download is another tarball; `bump` moves the pin to the newest release and its digest;
# `propose` opens one pull request per release and branch proposed to, without overwriting a
# branch. A copy of the script runs in a scratch repository with a local bare origin,
# releases made up here, and stubbed `gh` and `uname`.
set -euo pipefail
cd "$(dirname "$0")/.."
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1
export GIT_AUTHOR_NAME=t GIT_AUTHOR_EMAIL=t@t GIT_COMMITTER_NAME=t GIT_COMMITTER_EMAIL=t@t
unset GITHUB_RUN_ID GITHUB_SERVER_URL GITHUB_REPOSITORY # CI's own, which `propose` reads
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
fail() { echo "FAIL: $*" >&2; exit 1; }
asset="fabro-x86_64-unknown-linux-gnu.tar.gz"
old=v1.0.0-nightly.0 new=v1.1.0-nightly.0

# The repository's own pin is one line the script takes.
[[ "$(cat .github/fabro-version)" =~ ^v[0-9][0-9A-Za-z.+-]*\ [0-9a-f]{64}$ ]] \
  || fail ".github/fabro-version is not one line, '<release tag> <sha256>'"

# It is a pin only while the workflow files use the script. A warning (an annotation on the
# run, in GitHub Actions), not a failure: a fidfab run cannot push a workflow file, so their
# change lands apart from the script's, by hand.
if ! grep -qsF 'scripts/fabro-version.sh install' .github/workflows/ci.yml || [[ ! -f .github/workflows/fabro-version.yml ]]; then
  echo "::warning::CI does not install the Fabro release .github/fabro-version names, or no weekly job moves it: docs/plans/2026-12-07-fabro-ci-version/workflows.patch has both"
  # Until it is applied, the patch must still apply to the workflow files as they are.
  git apply --check docs/plans/2026-12-07-fabro-ci-version/workflows.patch \
    || fail "docs/plans/2026-12-07-fabro-ci-version/workflows.patch no longer applies to .github/workflows/"
fi

mkdir -p "$tmp/bin" "$tmp/home"
cat > "$tmp/bin/gh" <<'STUB'
#!/usr/bin/env bash
# A release is a folder of $GH_STUB_RELEASES: its tarball, and `release.json` as GitHub's API
# has it. Pull requests are JSON, as gh's --json has them.
printf '%s\n' "$*" >> "$GH_LOG"
[[ -z "${GH_STUB_FAIL:-}" ]] || exit 1
case "$1 $2" in
  "release list") echo "${GH_STUB_LATEST-}" ;;
  "release download")
    tag="$3"
    while (( $# )); do
      case "$1" in --pattern) pattern="$2" ;; --dir) dir="$2" ;; esac
      shift
    done
    cp "$GH_STUB_RELEASES/$tag/$pattern" "$dir/" ;;
  "api repos/fabro-sh/fabro/releases/tags/"*) # the release through the script's --jq
    json="$GH_STUB_RELEASES/${2##*/}/release.json"
    while (( $# )); do [[ "$1" != --jq ]] || filter="$2"; shift; done
    [[ -f "$json" ]] || { echo "gh: Not Found (HTTP 404)" >&2; exit 1; }
    jq -r "$filter" "$json" ;;
  "pr list") # $GH_STUB_PRS, the pull requests with that head, newest first: as many as
    # --limit says (gh's default is 30), then through the script's --jq
    limit=30
    while (( $# )); do
      case "$1" in --limit|-L) limit="$2" ;; --jq) filter="$2" ;; esac
      shift
    done
    jq -r ".[:$limit] | $filter" <<<"${GH_STUB_PRS:-[]}" ;;
  "pr create") ;;
  *) exit 1 ;;
esac
STUB
printf '#!/bin/sh\necho "${UNAME_STUB:-Linux x86_64}"\n' > "$tmp/bin/uname"
chmod +x "$tmp/bin/"*
export PATH="$tmp/bin:$PATH" HOME="$tmp/home" GH_LOG="$tmp/gh.log" GH_STUB_RELEASES="$tmp/releases"

release() { # tag: a release whose fabro says the version, not yet executable in the tarball;
  # GitHub's API lists another platform's tarball, with its own digest, before it
  local d="$tmp/releases/$1"
  mkdir -p "$d/${asset%.tar.gz}"
  printf '#!/bin/sh\necho "fabro %s (stub)"\n' "${1#v}" > "$d/${asset%.tar.gz}/fabro"
  tar -czf "$d/$asset" -C "$d" "${asset%.tar.gz}"
  jq -n --arg asset "$asset" --arg sum "$(sum "$1")" --arg other "$(sha256sum <<<"$1 other" | cut -d' ' -f1)" \
    '{assets: [{name: "fabro-aarch64-apple-darwin.tar.gz", digest: "sha256:\($other)"},
               {name: $asset, digest: "sha256:\($sum)"}]}' > "$d/release.json"
}
sum() { sha256sum < "$tmp/releases/$1/$asset" | cut -d' ' -f1; }
calls() { cat "$GH_LOG" 2>/dev/null; : > "$GH_LOG"; } # what gh was asked since the last look
next_week() { # the job's next run: a fresh checkout of a main that has moved on, bumped
  git checkout -q main; git commit -q --allow-empty -m "a week of work"; git push -q origin main
  GH_STUB_LATEST="$new" $fv bump >/dev/null; : > "$GH_LOG"
}
release "$old"; release "$new"

git init -q --bare "$tmp/origin.git"
git clone -q "$tmp/origin.git" "$tmp/repo" 2>/dev/null
mkdir -p "$tmp/repo/scripts" "$tmp/repo/.github"
cp scripts/fabro-version.sh "$tmp/repo/scripts/"
cd "$tmp/repo"
git checkout -q -b main
echo "$old $(sum "$old")" > .github/fabro-version
echo text > README.md
git add -A; git commit -q -m start; git push -q origin main
fv=scripts/fabro-version.sh fabro="$HOME/.fabro/bin/fabro"

# install: the release the pin names, by its tag, and no question about a newer one.
out="$($fv install)" || fail "install of the pinned release failed"
[[ "$out" == "fabro ${old#v} (stub)" && "$("$fabro" --version)" == "$out" ]] || fail "install did not leave the pinned fabro in ~/.fabro/bin: $out"
[[ "$(calls)" == "release download $old --repo fabro-sh/fabro --pattern $asset --dir "* ]] || fail "install asked gh for something else than the pinned tarball"

# A download that fails installs nothing: the fabro of before stays.
out="$(GH_STUB_FAIL=1 $fv install 2>&1)" && fail "install succeeded though gh could not download the tarball"
[[ "$("$fabro" --version)" == "fabro ${old#v} (stub)" ]] || fail "a failed download changed the installed fabro: $out"
: > "$GH_LOG"

# A tarball that is not the one the pin names (the release's file replaced, a moved tag) is
# not installed: the fabro of before stays.
echo "$new $(sum "$old")" > .github/fabro-version
out="$($fv install 2>&1)" && fail "install took a tarball with another checksum"
[[ "$out" == *"has sha256 $(sum "$new"), not the $(sum "$old")"* ]] || fail "install does not name the two checksums: $out"
[[ "$("$fabro" --version)" == "fabro ${old#v} (stub)" ]] || fail "a refused tarball replaced the installed fabro"
: > "$GH_LOG"

# A pin that is not one line of a tag and a checksum stops every command before gh is asked.
for bad in "" "$old" "$old $(sum "$old") extra" "$old $(sum "$old" | tr a-f A-F)" "v1/../x $(sum "$old")" \
  "$old $(sum "$old")"$'\n'"$new $(sum "$new")"; do
  printf '%s\n' "$bad" > .github/fabro-version
  for cmd in install bump propose; do
    out="$($fv "$cmd" 2>&1)" && fail "$cmd took the pin '$bad'"
    [[ "$out" == *"expected one line"* && -z "$(calls)" ]] || fail "$cmd with the pin '$bad': $out"
  done
done
git checkout -q .github/fabro-version

# The tarball is for CI's runners: elsewhere install stops and names the command that works.
out="$(UNAME_STUB="Darwin arm64" $fv install 2>&1)" && fail "install ran on another platform"
[[ "$out" == *"fabro upgrade --version $old"* && -z "$(calls)" ]] || fail "install on another platform: $out"

# bump: nothing to do while the pin is the newest release.
out="$(GH_STUB_LATEST="$old" $fv bump)" || fail "bump failed with the pin the newest release"
git diff --quiet || fail "bump changed a pin that is the newest release: $out"
[[ "$(calls)" == "release list --repo fabro-sh/fabro --exclude-drafts --limit 1 --json tagName --jq .[0].tagName" ]] \
  || fail "bump did not ask for the newest release, drafts left out and pre-releases included"

# gh lists releases by the date of the tagged commit: a patch on an older line can come
# first. Its lower version leaves the pin alone, and its digest is not asked for; a release of
# the pin's own X.Y.Z (the stable release after its nightly) is taken.
release v0.9.1; release v1.0.0
out="$(GH_STUB_LATEST=v0.9.1 $fv bump)" || fail "bump failed on a newest release of a lower version: $out"
[[ "$out" == *"has a lower version than the pin, $old: the pin stays"* && "$(calls)" != *"api "* ]] && git diff --quiet \
  || fail "bump took a release of a lower version than the pin: $out"
GH_STUB_LATEST=v1.0.0 $fv bump >/dev/null || fail "bump did not take a release of the pin's version"
[[ "$(cat .github/fabro-version)" == "v1.0.0 $(sum v1.0.0)" ]] || fail "bump to a release of the pin's version wrote: $(cat .github/fabro-version)"
# The order is that of versions, not of bytes: 10 comes after 9, as 0.1000 will after 0.999.
release v0.10.0
echo "v0.9.1 $(sum v0.9.1)" > .github/fabro-version
GH_STUB_LATEST=v0.10.0 $fv bump >/dev/null || fail "bump from v0.9.1 to v0.10.0 failed"
[[ "$(cat .github/fabro-version)" == "v0.10.0 $(sum v0.10.0)" ]] || fail "bump did not take v0.10.0 over a pin of v0.9.1: $(cat .github/fabro-version)"
out="$(GH_STUB_LATEST=v0.9.1 $fv bump)" || fail "bump failed on v0.9.1 with a pin of v0.10.0: $out"
[[ "$out" == *"has a lower version than the pin, v0.10.0: the pin stays"* && "$(cat .github/fabro-version)" == "v0.10.0 $(sum v0.10.0)" ]] \
  || fail "bump took v0.9.1 over a pin of v0.10.0: $out"
git checkout -q .github/fabro-version; : > "$GH_LOG"

# A newest release that cannot be pinned leaves the pin as it is: gh fails, names no release
# or one with a tag that is no version (digest or not), or the release has no digest for the
# tarball (one uploaded before GitHub computed digests, `null`) or no such tarball.
mkdir -p "$tmp/releases/v9.0.0" "$tmp/releases/v9.1.0" "$tmp/releases/nightly"
cp "$tmp/releases/$new/release.json" "$tmp/releases/nightly/"
jq '.assets[1].digest = null' "$tmp/releases/$new/release.json" > "$tmp/releases/v9.0.0/release.json"
jq 'del(.assets[1])' "$tmp/releases/$new/release.json" > "$tmp/releases/v9.1.0/release.json"
for latest in "" "null" "nightly" "v2.0.0 x" "v9.0.0" "v9.1.0"; do
  out="$(GH_STUB_LATEST="$latest" $fv bump 2>&1)" && fail "bump took the newest release '$latest'"
  git diff --quiet || fail "a failed bump changed the pin (newest release '$latest'): $out"
done
out="$(GH_STUB_LATEST="$new" GH_STUB_FAIL=1 $fv bump 2>&1)" && fail "bump succeeded though gh failed"
git diff --quiet || fail "a bump without gh changed the pin: $out"
: > "$GH_LOG"

# propose: an unchanged pin is no pull request.
out="$($fv propose)" || fail "propose failed with the pin as committed"
[[ -z "$(calls)" && -z "$(git ls-remote origin 'refs/heads/fabro-version/*')" ]] || fail "propose pushed or opened something for an unchanged pin: $out"

# bump: the newest release's tag and the digest GitHub reports for the tarball; install then
# takes that release, as the weekly job does before it validates.
GH_STUB_LATEST="$new" $fv bump >/dev/null || fail "bump to a newer release failed"
[[ "$(cat .github/fabro-version)" == "$new $(sum "$new")" ]] || fail "bump wrote: $(cat .github/fabro-version)"
[[ "$($fv install)" == "fabro ${new#v} (stub)" ]] || fail "install after bump did not take the newer release"
: > "$GH_LOG"

# A commit that a hook refuses (a person's pre-commit, say) leaves the checkout on its branch
# with the pin uncommitted too, so that propose runs again once the hook lets it.
echo more >> README.md
branch="fabro-version/main/$new"
printf '#!/bin/sh\necho "commit refused for the test" >&2\nexit 1\n' > .git/hooks/pre-commit
chmod +x .git/hooks/pre-commit
out="$($fv propose 2>&1)" && fail "propose succeeded though the commit was refused"
rm .git/hooks/pre-commit
[[ "$out" == *"commit refused for the test"* && "$out" == *"the commit of the pin failed"* && "$(calls)" != *"pr create"* && -z "$(git ls-remote origin 'refs/heads/fabro-version/*')" ]] \
  || fail "propose with the commit refused: $out"
[[ "$(git rev-parse --abbrev-ref HEAD)" == main && "$(git rev-parse HEAD)" == "$(git rev-parse origin/main)" ]] \
  && ! git rev-parse -q --verify "refs/heads/$branch" >/dev/null \
  && [[ "$(cat .github/fabro-version)" == "$new $(sum "$new")" && "$(git status --porcelain)" == *" M README.md"* ]] \
  || fail "propose with the commit refused changed the checkout: $out"
git checkout --quiet -- README.md

# A push that origin refuses (a token that cannot write, a rule on the branch name) leaves the
# checkout as it was, on its branch with the pin uncommitted, so that the next run proposes it.
echo more >> README.md
branch="fabro-version/main/$new"
printf '#!/bin/sh\necho "refused for the test" >&2\nexit 1\n' > "$tmp/origin.git/hooks/pre-receive"
chmod +x "$tmp/origin.git/hooks/pre-receive"
out="$($fv propose 2>&1)" && fail "propose succeeded though origin refused the push"
rm "$tmp/origin.git/hooks/pre-receive"
[[ "$out" == *"refused for the test"* && "$(calls)" != *"pr create"* && -z "$(git ls-remote origin 'refs/heads/fabro-version/*')" ]] \
  || fail "propose with the push refused: $out"
[[ "$(git rev-parse --abbrev-ref HEAD)" == main && "$(git rev-parse HEAD)" == "$(git rev-parse origin/main)" ]] \
  && ! git rev-parse -q --verify "refs/heads/$branch" >/dev/null \
  && [[ "$(cat .github/fabro-version)" == "$new $(sum "$new")" && "$(git status --porcelain)" == *" M README.md"* ]] \
  || fail "propose with the push refused changed the checkout: $out"

# Another branch checked out (the workflow run by hand on it) is proposed to from a branch
# that names it, cut from it: not the one main's proposal takes, so neither a pull request
# nor a branch already pushed for the one keeps the release from the other, or hands it
# the other's commits.
git switch -q -c other; git commit -q --allow-empty -m "other's work"; git push -q origin other
out="$($fv propose 2>&1)" || fail "propose on another branch failed: $out"
log="$(calls)"
[[ "$log" == *"pr list --head fabro-version/other/$new "* && "$log" == *"pr create --base other --head fabro-version/other/$new "* ]] \
  && [[ "$(git rev-parse "origin/fabro-version/other/$new~1")" == "$(git rev-parse origin/other)" ]] \
  && [[ "$(git rev-parse --abbrev-ref HEAD)" == other && -z "$(git ls-remote origin "refs/heads/$branch")" ]] \
  || fail "propose on another branch did not propose to it from a branch of its own: $out $log"
git switch -q main

# propose: a branch named by the release and the branch checked out, with one commit that
# changes the pin alone, and a pull request for the branch that was checked out, which stays
# checked out, with the pin and the other changes in the checkout uncommitted.
out="$(GITHUB_RUN_ID=42 GITHUB_REPOSITORY=o/r $fv propose 2>&1)" || fail "propose failed: $out"
[[ "$(git rev-parse --abbrev-ref HEAD)" == main && "$(git rev-parse HEAD)" == "$(git rev-parse origin/main)" ]] \
  && ! git rev-parse -q --verify "refs/heads/$branch" >/dev/null \
  && [[ "$(cat .github/fabro-version)" == "$new $(sum "$new")" && "$(git status --porcelain)" == *" M README.md"* ]] \
  || fail "propose did not leave the checkout on main with its changes: $out"
[[ "$(git rev-parse "origin/$branch~1")" == "$(git rev-parse origin/main)" ]] || fail "the proposed branch is not one commit on the branch checked out"
[[ "$(git diff --name-only "origin/main" "origin/$branch")" == .github/fabro-version ]] || fail "the proposed commit changes more than the pin"
[[ "$(git show "origin/$branch:.github/fabro-version")" == "$new $(sum "$new")" ]] || fail "the proposed commit does not hold the new pin"
subject="$(git log -1 --format=%s "origin/$branch")"
[[ "$subject" == "Bump the Fabro pre-release in CI to $new" && -n "$(git log -1 --format=%b "origin/$branch")" ]] || fail "commit message: $subject"
[[ "$(git ls-remote origin refs/heads/main | cut -f1)" == "$(git rev-parse main)" ]] || fail "propose moved main on origin"
log="$(calls)"
[[ "$log" == *"pr list --head $branch --state all "* && "$log" == *"pr create --base main --head $branch --title $subject --body "* ]] \
  || fail "propose did not open the pull request for main: $log"
for want in "from $old to $new" "https://github.com/fabro-sh/fabro/releases/tag/$new" "https://github.com/fabro-sh/fabro/compare/$old...$new" \
  "https://github.com/o/r/actions/runs/42" "Approve workflows to run"; do
  [[ "$log" == *"$want"* ]] || fail "the pull request's text lacks '$want': $log"
done
proposed="$(git rev-parse "origin/$branch")"

# The release has a pull request, open, merged or closed: nothing more.
next_week
out="$(GH_STUB_PRS='[{"number":7,"isCrossRepository":false}]' $fv propose)" || fail "propose failed for a release that has a pull request"
[[ "$out" == *"has a pull request already"* && "$(calls)" != *"pr create"* && "$(git ls-remote origin "refs/heads/$branch" | cut -f1)" == "$proposed" ]] \
  || fail "a release with a pull request was proposed again: $out"

# A pull request from a fork whose branch has the name is anyone's, and does not count.
next_week
out="$(GH_STUB_PRS='[{"number":8,"isCrossRepository":true}]' $fv propose 2>&1)" || fail "propose failed beside a fork's pull request: $out"
[[ "$out" != *"has a pull request already"* && "$(calls)" == *"pr create --base main --head $branch "* ]] \
  || fail "a fork's branch of the same name kept the release from being proposed: $out"

# Nor do they hide the repository's own: gh lists the newest first, 30 unless told, and
# forks' pull requests newer than it are no reason to propose the release again.
next_week
prs="$(jq -c '[range(100; 130) | {number: ., isCrossRepository: true}] + [{number: 9, isCrossRepository: false}]' <<<null)"
out="$(GH_STUB_PRS="$prs" $fv propose)" || fail "propose failed behind 30 forks' pull requests"
[[ "$out" == *"has a pull request already"* && "$(calls)" != *"pr create"* ]] \
  || fail "30 newer forks' pull requests hid the release's own, which was proposed again: $out"

# Whether it has one must be known: a gh that fails is not "no pull request".
out="$(GH_STUB_FAIL=1 $fv propose 2>&1)" && fail "propose went on though gh could not list the pull requests"
[[ "$(calls)" != *"pr create"* ]] || fail "propose opened a pull request without knowing of the others: $out"

# So must whether the branch is on GitHub: an origin that cannot be asked is not "no branch",
# and the checkout stays as it was, on its branch with the pin uncommitted.
next_week
git remote set-url origin "$tmp/nowhere.git"
out="$($fv propose 2>&1)" && fail "propose went on though origin could not be asked for the branch"
git remote set-url origin "$tmp/origin.git"
[[ "$out" == *"cannot ask origin for $branch"* && "$(calls)" != *"pr create"* ]] || fail "propose with origin out of reach: $out"
[[ "$(git rev-parse --abbrev-ref HEAD)" == main ]] && ! git rev-parse -q --verify "refs/heads/$branch" >/dev/null \
  && ! git diff --quiet HEAD -- .github/fabro-version || fail "propose with origin out of reach changed the checkout: $out"

# A branch already on GitHub that pins another tarball of the release (its file replaced
# since an earlier run pushed the branch) is not proposed for the one validated now: propose
# stops, names both, and neither replaces the branch nor opens a pull request.
next_week
echo "$new $(sum "$old")" > .github/fabro-version
out="$($fv propose 2>&1)" && fail "propose took a pushed branch whose pin is not the one validated"
[[ "$out" == *"$branch on origin pins $new $(sum "$new"), not the validated $new $(sum "$old")"* && "$(calls)" != *"pr create"* ]] \
  || fail "propose with a pushed branch of another tarball: $out"
[[ "$(git ls-remote origin "refs/heads/$branch" | cut -f1)" == "$proposed" && "$(git rev-parse --abbrev-ref HEAD)" == main ]] \
  || fail "propose with a pushed branch of another tarball changed the branch or the checkout: $out"
git checkout -q .github/fabro-version

# The branch is on GitHub without a pull request (an earlier run could not open one): the
# pull request is opened for the branch as it is, which no push replaces.
next_week
out="$($fv propose 2>&1)" || fail "propose failed for a branch that is already pushed: $out"
log="$(calls)"
[[ "$log" == *"pr create --base main --head $branch "* && "$log" != *"actions/runs"* && "$log" != *"Approve workflows to run"* ]] \
  || fail "no pull request for a branch pushed before, or the text of an Actions run outside one: $log"
[[ "$(git ls-remote origin "refs/heads/$branch" | cut -f1)" == "$proposed" && "$(git rev-parse --abbrev-ref HEAD)" == main ]] \
  || fail "propose pushed over a branch that was already there, or left the branch checked out for it"

# So it is from CI's checkout, which is shallow: the base the branch was cut from is fetched.
git clone -q --depth 1 --branch main "file://$tmp/origin.git" "$tmp/shallow"
(
  cd "$tmp/shallow"
  [[ "$(git rev-parse --is-shallow-repository)" == true ]] || fail "the test's checkout is not shallow"
  echo "$new $(sum "$new")" > .github/fabro-version
  out="$($fv propose 2>&1)" || fail "propose from a shallow checkout failed for a branch that is already pushed: $out"
  [[ "$(calls)" == *"pr create --base main --head $branch "* ]] || fail "propose from a shallow checkout opened no pull request: $out"
)

# A branch already on GitHub that holds more than the pin (anyone who can push made it, or
# added to it) is not opened as the bot's pull request: neither another file changed beside
# the pin, nor a commit before the one of the pin that is not on main, nor a merge.
extra() { # how: a branch with the validated pin and more, pushed as $branch
  git reset -q --hard; git switch -q --detach "$proposed~1"
  case "$1" in
    file) git checkout -q "$proposed" -- .github/fabro-version; echo evil > README.md; git commit -qam "pin and more" ;;
    before) echo evil > README.md; git commit -qam evil; git checkout -q "$proposed" -- .github/fabro-version; git commit -qm pin ;;
    merge) git switch -q -c side; echo evil > evil; git add evil; git commit -qm evil; git switch -q --detach "$proposed"
      git merge -q --no-edit side; git branch -q -D side ;;
  esac
  git push -qf origin "HEAD:refs/heads/$branch"; git switch -q main
}
for how in file before merge; do
  extra "$how"; next_week; pushed="$(git ls-remote origin "refs/heads/$branch" | cut -f1)"
  out="$($fv propose 2>&1)" && fail "propose opened a pull request for a branch that holds more than the pin ($how)"
  [[ "$out" == *"$branch on origin is not one commit on main that changes the pin alone"* && "$(calls)" != *"pr create"* ]] \
    || fail "propose with a branch that holds more than the pin ($how): $out"
  [[ "$(git ls-remote origin "refs/heads/$branch" | cut -f1)" == "$pushed" && "$(git rev-parse --abbrev-ref HEAD)" == main ]] \
    || fail "propose with a branch that holds more than the pin ($how) changed the branch or the checkout: $out"
done
git checkout -q .github/fabro-version

# Without a branch checked out there is nothing to propose to.
next_week
git checkout -q --detach
git push -q origin ":$branch"
out="$($fv propose 2>&1)" && fail "propose succeeded on a detached HEAD"
[[ "$out" == *"needs a branch checked out"* && -z "$(git ls-remote origin "refs/heads/$branch")" && "$(calls)" != *"pr create"* ]] \
  || fail "propose on a detached HEAD: $out"

# No command, or one the script does not know, is a usage error; --help prints the header.
# Neither reads the pin or asks gh.
git checkout -q main
for args in "" "upgrade"; do
  rc=0; out="$($fv $args 2>&1)" || rc=$?
  (( rc == 64 )) && [[ "$out" == "usage: scripts/fabro-version.sh install|bump|propose" ]] || fail "'$args': exit $rc, $out"
done
out="$($fv --help)" || fail "--help failed"
[[ "$out" == "# fabro-version.sh "* && "$out" == *"scripts/fabro-version.sh propose"* && "$out" == *"fabro upgrade --version"* && "$out" != *"set -euo"* ]] \
  || fail "--help does not print the script's header: $out"
[[ -z "$(calls)" ]] || fail "usage or --help asked gh"

echo "test-fabro-version: ok"
