#!/usr/bin/env bash
# fabro-version.sh — the Fabro release CI validates the workflows with.
#
# `.github/fabro-version` names it on one line: the release's tag, then the SHA-256 of the
# tarball CI's runners take (x86_64 Linux). A tag can be moved and a release's files replaced;
# the checksum is the tarball that was validated. The pin lies outside `.github/workflows/`
# because the weekly job's token and a fidfab run's can change it there: neither may push a
# workflow file.
#
# Usage:
#   scripts/fabro-version.sh install   # the pinned release into ~/.fabro/bin
#   scripts/fabro-version.sh bump      # move the pin to the newest release, pre-releases included
#   scripts/fabro-version.sh propose   # a changed pin as a pull request to the branch checked out
#
# The weekly workflow (`.github/workflows/fabro-version.yml`) runs `bump`, `install` and
# `tests/validate-workflows.sh` in one job and `propose` in the next. Only that second job has
# a token that can write, and it never runs the binary it proposes.
#
# A workstation gets the same release, for any platform, with
#   fabro upgrade --version "$(cut -d' ' -f1 .github/fabro-version)"
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
pin="$here/.github/fabro-version"
repo=fabro-sh/fabro
asset=fabro-x86_64-unknown-linux-gnu.tar.gz
tag_re='v[0-9][0-9A-Za-z.+-]*' # the tag becomes a branch name and part of two addresses

die() { echo "fabro-version: $*" >&2; exit 1; }

cmd_install() {
  [[ "$(uname -sm)" == "Linux x86_64" ]] \
    || die "install takes the tarball of CI's runners (x86_64 Linux); here: fabro upgrade --version $tag"
  tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
  gh release download "$tag" --repo "$repo" --pattern "$asset" --dir "$tmp"
  echo "$sha  $tmp/$asset" | sha256sum --check --status \
    || die "$asset of $tag has sha256 $(sha256sum < "$tmp/$asset" | cut -d' ' -f1), not the $sha that $pin names"
  tar -xzf "$tmp/$asset" -C "$tmp"
  mkdir -p "$HOME/.fabro/bin"
  install -m 755 "$tmp/${asset%.tar.gz}/fabro" "$HOME/.fabro/bin/fabro"
  "$HOME/.fabro/bin/fabro" --version
}

# The newest release that is no draft, pre-releases included: the channel a workstation
# follows with `fabro upgrade --prerelease`. gh lists releases by the date of the tagged
# commit, not by version or publication, so a patch on an older line can come first: an
# X.Y.Z lower than the pin's leaves the pin alone, and the next nightly, with a later commit,
# comes first again. Within one X.Y.Z that order stands (`sort -V` has no semver pre-release
# order). A release whose tarball was replaced under the tag it is pinned by is not taken
# here: `install` fails on it, which is the alarm.
cmd_bump() {
  local latest digest
  latest="$(gh release list --repo "$repo" --exclude-drafts --limit 1 --json tagName --jq '.[0].tagName')"
  [[ "$latest" =~ ^$tag_re$ ]] || die "the newest release of $repo has no tag this script takes: '$latest'"
  if [[ "$latest" == "$tag" ]]; then echo "The pin is the newest release of $repo, $tag."; return; fi
  if [[ "${latest%%[-+]*}" != "${tag%%[-+]*}" ]] && printf '%s\n' "${latest%%[-+]*}" "${tag%%[-+]*}" | sort -CV; then
    echo "The release of $repo with the newest commit, $latest, has a lower version than the pin, $tag: the pin stays."
    return
  fi
  # GitHub computes the digest from the file it serves.
  digest="$(gh api "repos/$repo/releases/tags/$latest" --jq ".assets[] | select(.name == \"$asset\") | .digest")"
  [[ "$digest" =~ ^sha256:[0-9a-f]{64}$ ]] || die "$latest has no $asset with a sha256 digest: '$digest'"
  echo "$latest ${digest#sha256:}" > "$pin"
  echo "Pinned $latest; the pin was $tag."
}

# Once per release and branch, and nothing is overwritten: a release that has a pull request,
# merged, open or closed, is not proposed again to that branch, and a branch that is already
# on GitHub (a run that pushed it and could not open the pull request) is taken as it is, if
# it pins the tarball validated now: another, the release's file replaced in between, stops
# it, and so does a branch that holds more than the pin. The branch proposed from names the
# one proposed to, so a run by hand on another branch neither takes the release's turn on main
# nor hands main a branch cut from elsewhere. Only pull requests from this repository count:
# `--head` matches the branch name in forks too, where anyone can make one, and gh lists the
# newest 30 unless told, before the filter.
cmd_propose() {
  local base old prs pushed commit branch body rc=0
  cd "$here"
  if git diff --quiet HEAD -- "$pin"; then echo "The pin is as committed, $tag: nothing to propose."; return; fi
  base="$(git rev-parse --abbrev-ref HEAD)"
  [[ "$base" != HEAD ]] || die "propose needs a branch checked out, the one the pull request is for"
  branch="fabro-version/$base/$tag"
  prs="$(gh pr list --head "$branch" --state all --limit 1000 --json number,isCrossRepository \
    --jq '.[] | select(.isCrossRepository | not) | .number')"
  if [[ -n "$prs" ]]; then
    echo "$tag has a pull request already (branch $branch): not proposed again."; return
  fi
  old="$(git show HEAD:.github/fabro-version | cut -d' ' -f1)"
  # Exit 2 is no such branch; another failure (network, credentials) is no answer.
  git ls-remote --exit-code origin "refs/heads/$branch" >/dev/null || rc=$?
  (( rc == 0 || rc == 2 )) || die "cannot ask origin for $branch (git ls-remote exited $rc)"
  if (( rc == 2 )); then
    # No local branch: the commit is made on a detached HEAD and the checkout is back on its
    # branch, the pin uncommitted, before the push, so a push origin refuses, or a commit a
    # hook refuses, leaves the pin for the next run to propose.
    git switch --quiet --detach
    git commit --quiet -m "Bump the Fabro pre-release in CI to $tag" \
      -m "It is the newest release of $repo; the pin was $old.
CI validates the workflows with the release .github/fabro-version names." \
      -- "$pin" \
      || { git switch --quiet "$base"; die "the commit of the pin failed; $base is checked out again, the pin uncommitted"; }
    commit="$(git rev-parse HEAD)"
    git switch --quiet "$base"
    git restore --source "$commit" -- "$pin"
    git push --quiet origin "$commit:refs/heads/$branch"
  else
    # The pull request says this run validated the pin: the branch must hold that pin, not
    # another tarball of the tag an earlier run pushed before the release's file was replaced.
    # CI's checkout is shallow, which would hide the base the branch was cut from (below).
    if [[ "$(git rev-parse --is-shallow-repository)" == true ]]; then git fetch --quiet --unshallow origin "$base"; fi
    git fetch --quiet origin "refs/heads/$branch"
    pushed="$(git show FETCH_HEAD:.github/fabro-version)"
    [[ "$pushed" == "$tag $sha" ]] || die "$branch on origin pins $pushed, not the validated $tag $sha: \
$asset of $tag was replaced after the branch was pushed. Check the release, then delete the branch on GitHub and run again."
    # Nor may it hold more than the pin: the pull request is the bot's, and says the pin moves.
    # It is one commit that changes the pin alone, on a commit of $base (an older one, when
    # $base moved on since the push).
    { ! git rev-parse --quiet --verify FETCH_HEAD^2 >/dev/null \
        && git merge-base --is-ancestor FETCH_HEAD^ HEAD \
        && git diff --quiet FETCH_HEAD^ FETCH_HEAD -- . ":(exclude).github/fabro-version"; } \
      || die "$branch on origin is not one commit on $base that changes the pin alone. \
Check what it holds, then delete the branch on GitHub and run again."
  fi
  body="\`.github/fabro-version\` moves from $old to $tag, the newest release of Fabro. CI validates the workflows with the release that file names.

- Release notes: https://github.com/$repo/releases/tag/$tag
- Changes: https://github.com/$repo/compare/$old...$tag

Validation is offline (\`fabro validate\`): it does not show what the release changes in a run."
  if [[ -n "${GITHUB_RUN_ID:-}" ]]; then
    body+="

Proposed by ${GITHUB_SERVER_URL:-https://github.com}/${GITHUB_REPOSITORY:-}/actions/runs/$GITHUB_RUN_ID, whose first job passed \`tests/validate-workflows.sh\` with this release. CI on a pull request that the Actions token opened waits for approval: **Approve workflows to run**, in the merge box, starts it."
  fi
  gh pr create --base "$base" --head "$branch" --title "Bump the Fabro pre-release in CI to $tag" --body "$body"
}

case "${1:-}" in
  install|bump|propose)
    [[ "$(cat "$pin")" =~ ^($tag_re)\ ([0-9a-f]{64})$ ]] \
      || die "$pin: expected one line, '<release tag> <sha256 of $asset>'"
    tag="${BASH_REMATCH[1]}" sha="${BASH_REMATCH[2]}"
    "cmd_$1" ;;
  -h|--help) sed -n '2,20p' "$0" ;;
  *) echo "usage: scripts/fabro-version.sh install|bump|propose" >&2; exit 64 ;;
esac
