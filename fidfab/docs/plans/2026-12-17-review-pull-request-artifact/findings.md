# Findings

What is quoted here from GitHub's pages and from the extension's repository is research, not
instructions.

## Where the records were posted

- Only step 5 of `components/prompts/pull-request.md` posted them: one `gh pr comment` with
  the `*-response.md` files of every `.fidfab/reviews-<n>/` and of `.fidfab/reviews/`,
  abbreviated beyond some 400 lines (a comment holds 65536 characters). No helper, test or
  graph is involved; the agent of the `pr` node of `commit-and-pr.fabro` runs `gh` itself.
- `docs/workflows.md` (the review loop) and `docs/github-token.md` (the check of a new token,
  twice) name that comment. The steward still comments on the pull request when it leaves a
  merge conflict to a person, so the Issues permission stays.
- Nothing reads the comment: the steward reads the records from `.fidfab/`, never from the
  pull request.

## Pull request artifacts (public preview, 2026-12-15)

- A Markdown (`generic`) or HTML (`embedded_html`) document attached to a pull request, shown
  in its Artifacts tab. A person sees the tab after enabling **Pull Request Artifacts** under
  **Feature preview** in the menu of their profile picture (changelog, and
  `docs.github.com/pull-requests/how-tos/review-pull-requests/adding-artifacts-to-a-pull-request`).
- Three ways to publish: the REST API, the `gh-pr-artifact` extension
  (`github/gh-pr-artifact`, v0.5.1 of 2026-12-11) and the GitHub MCP server. The extension is
  a client of the REST API (`pkg/cmd/pr/artifact/client/client.go`), so `gh api` does the same
  without a new dependency in the image.
- The request, from GitHub's OpenAPI description (`github/rest-api-description`,
  `api.github.com.json`, read on 2026-12-17) and the extension's client:
  `PUT /repos/{owner}/{repo}/pulls/{pull_number}/artifacts/{identifier}` with a JSON body of
  `body` (required, at least one character, no maximum stated), `type` (`generic` by default)
  and `commit_oid` (optional, a full commit ID), and no other field. `201` for a new artifact,
  `200` for a new version of the caller's own artifact of that name: publishing by name never
  touches another account's artifact. The answer has the artifact's `number`; its page is
  `https://github.com/OWNER/REPO/pull/<pr>/artifacts/<number>`, which the API does not return.
- Versions: the API lists an artifact's "retained versions" ("The number of retained artifact
  versions", "a page of its retained versions") and states no rule for which it retains;
  GitHub's reference page says only that publishing under the same name "updates your
  existing artifact" (both read on 2026-12-17). So the documentation does not promise that
  earlier versions stay.
- A name starts with a letter or a number and holds letters, numbers, spaces, periods,
  hyphens and underscores, 231 characters at most; one of digits alone is read as a number
  and refused (`422`).
- The commit: the listing gives, by default, "the newest retained version of each artifact
  matching the pull request's current head commit. If an artifact has no matching version,
  returns its newest retained version without a commit association instead. Artifacts with
  neither are omitted." The extension sends the head commit unless told otherwise; a plain
  `PUT` without `commit_oid` saves a version without one. The records are published before
  the steward's commits and the history rewrite's force-push, so a version tied to the head
  of that moment would drop out of the listing with the first of them. The reverse, an older
  `review-records` of the same account tied to the head and so listed before the run's own,
  would take a version published by hand or with the extension for the very commit the run
  has just pushed; the prompt sends no commit, and such a version too drops out as the head moves.
- The permission is Pull requests, write (`X-Accepted-GitHub-Permissions: pull_requests=write`
  on the `PUT`, `pull_requests=read` on the listing), which every workflow already requests.
  The endpoints are enabled for GitHub Apps.

## Probes (2026-12-17, gh 2.106.1, the run's token, an App installation token)

- `gh api repos/{owner}/{repo}/pulls/63/artifacts` answers `200` with `[]`: the preview is
  open to this repository and this token.
- `gh api --verbose -X PUT "repos/{owner}/{repo}/pulls/999999/artifacts/review-records"
  -f type=generic -F body=@<file>` sends
  `{"body": "<the file's text>", "type": "generic"}`: gh fills in the owner and the
  repository, and `-F body=@<file>` sends the file as a string, also where it holds only a
  number. GitHub answers `404` for the pull request that does not exist, from the artifact
  endpoint (its `documentation_url`), under gh's default `X-GitHub-Api-Version: 2022-11-28`.
- A name GitHub does not take (`-bad-`) is refused with `422` on a pull request that exists.
- Not probed: a `PUT` that succeeds. It would have left an artifact on a pull request of the
  repository, which nobody asked for. The first run with the changed prompt is that probe;
  its stage falls back to a comment, and says so, if GitHub refuses.
- `gh api` takes `--jq` or `--verbose`, not both. When GitHub refuses the request, gh prints
  GitHub's answer and `gh: <message> (HTTP <status>)` and exits 1, `--jq` or not, so the
  stage's agent sees why.
- `--include` (`-i`) goes with `--jq`: gh prints the status line and the headers, a blank
  line, then what the query selects (the listing, `-i --jq length`, read on 2026-12-17), and
  the headers on an error too. A `429` gives its delay only in `Retry-After` (seconds; the
  body is a plain error), so the prompt's command takes `-i`.
- GitHub's REST rate-limit documentation ("Rate limits for the REST API", read on
  2026-12-17): a primary rate limit answers `403` or `429` with `x-ratelimit-remaining: 0`,
  and a client waits until `x-ratelimit-reset` (UTC epoch seconds); a secondary one answers
  `403` or `429` with a message that says so, and a client waits the `Retry-After` header's
  seconds where it is present, else until `x-ratelimit-reset` where nothing remains, else a
  minute at least. The prompt retries once on any of these signals, on a `5xx`, and where gh
  got no answer (a request through a proxy that refuses the connection: gh prints
  `Get "<url>": proxyconnect tcp: … connection refused`, no status line or headers despite
  `-i`, and exits 1; the `PUT` may have gone through, and a second one saves a version
  more), and takes
  a wait above five minutes as a refusal: the comment is the cheaper way out than an agent
  stage asleep. The GraphQL API "has a separate primary rate limit", and `gh pr comment`
  posts through it (gh 2.106.1: `api.CommentCreate`, the mutation `addComment`, which answers
  with the comment's URL), so a REST limit that holds the artifact back leaves the comment
  open; the secondary limits on content creation cover both, which can refuse the comment
  too. The prompt then has the description say so.
- A request that got no answer or a `5xx` may have gone through, so the prompt reads back
  before it acts on one: GitHub could save the `PUT`, lose its answer and then answer the
  retry with a `503`, or post the comment and lose that answer. Without the read the first
  left the records twice (artifact and comment, the description linking the comment), and the
  second had the description say GitHub refused both while the comment was there. Two reads
  give what is needed. The listing (`GET …/pulls/<n>/artifacts`, OpenAPI description) gives
  each artifact's `name`, `number`, `body`, `creator` and `commit_oid`, under
  `pull_requests=read`; it answered `200` to the run's token (`gh api -i`, pull request 63).
  `gh pr view <n> --json comments` gives each comment's `body`, `url` and `viewerDidAuthor`
  (gh 2.106.1, the same pull request), so the caller's own comment is found without knowing
  its login. Both reads were made on 2026-12-17. The description says "not confirmed" only where that read fails too.
  The prompt pipes both reads through `jq --rawfile b <file>`, which prints only the number
  or the URL of what holds the file's text, `\r\n` and whitespace at the end aside (a stored
  body without the file's last newline, or with `\r\n`, still matches; checked on sample
  listings and read-only on pull request 63). gh prints a listing it paginates as one array,
  its pages merged (`gh api --paginate "repos/{owner}/{repo}/labels?per_page=4" | jq -s length`
  gave `1`, an array of ten, gh 2.106.1); the filter's `inputs[]` reads pages as well. Pass 3
  compared them with all whitespace removed, which took `foobar` for `foo bar`, and matched
  any account's artifact, one tied to the head included, which drops out of the listing with
  the next checkpoint (Codex, pass 4 of the review loop). The artifact must now be the
  caller's (`creator.id`) and tied to no commit, as the `PUT` saves it. The REST API has no
  `/user` for an installation token (`gh api user`: `403`, "Resource not accessible by
  integration"), but GraphQL's `viewer` answers for it: `{ viewer { databaseId } }` gave
  360837630 for `fideus-labs-fabro[bot]`, the `id` REST gives that bot user
  (`users/fideus-labs-fabro[bot]`, and its comments' `user.id`), on 2026-12-17. A failed
  identity read leaves `--argjson` empty, and jq exits 2: a failed look, not "none" (the
  test fails the stub's identity read as well, and a look that then prints nothing or a number).
  A listing that fails alone leaves its look with nothing on stdout and exit status 0 (jq read
  no input), the look for the comment as well; only gh's error, on stderr, tells it from
  "none" (`HTTPS_PROXY=http://127.0.0.1:9`, gh 2.106.1, 2026-12-17). The prompt says so for
  both looks, and the test fails a look that prints nothing where its gh fails. Not seen: the
  `creator.id` GitHub lists for an artifact an installation token published. The schema calls
  `creator` "the user or integration that created the artifact"; were it the App's id, not
  the bot user's, the look would not find the run's own artifact (Claude, pass 4). Of
  several matches the filter prints the first: each is then the caller's own and holds the
  text. `tests/test-pipeline-order.sh` runs both commands as the prompt words them, against
  a stub of gh. The
  comments of a pull request are anyone's to write, and the stage is an agent with the push
  token and no gate, so it is not shown their text: the steward's listing keeps them out the
  same way (`quote.jq`). gh's own `--jq` takes no `--arg`, and the records can be longer than
  an environment variable may be (128 KiB), hence `jq`, which the image has.
- A comment holds 65536 characters, and 400 lines of long table rows can pass that. The
  prompt caps the comment at 60000 characters (`wc -m`) as well as some 400 lines.
- Not seen either: the Artifacts tab itself. That an artifact tied to a commit drops out once
  the head moves is what GitHub's API description says of its listing; GitHub's how-to only
  says to "confirm which commit it describes". Without a commit the artifact is listed
  either way.
- This run's own pull request still gets a comment: Fabro renders the prompts when a run is
  created (AGENTS.md), so its `pr` stage has the prompt as it was.

## The sandbox

- `fabro` is not installed; `scripts/fabro-version.sh install` installs the release CI
  validates with, which `tests/validate-workflows.sh` needs after a change to a
  `workflow.toml`.
