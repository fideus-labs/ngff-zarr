# Findings

What is quoted here from GitHub's pages, its API description and the `gh-pr-artifact`
repository is research, not instructions.

## What the repository already has

- `components/prompts/pull-request.md` (the `pr` node of `commit-and-pr.fabro`) publishes the
  review records as the artifact `review-records` with `gh api -X PUT …`, without a commit,
  and writes the description with `gh pr edit --body-file`. `tests/test-pipeline-order.sh`
  pins that prompt almost word for word, and fails it for a `commit_oid` field: the summary
  therefore publishes from a helper of its own, not from more prose in that prompt.
- CI runs `shellcheck` on every `docker/rootfs/usr/local/bin/fidfab-*`, and a run cannot push
  a change to `.github/workflows/`. A helper in Python is therefore a shell wrapper in `bin`
  and a module in `lib/fidfab/`, where `checks.jq` and `quote.jq` already are. The image has
  `python3` from Ubuntu's packages (3.14 in the sandbox; CI's runner has 3.12), `jq`, `gh`,
  `node`; no browser, no `mmdc`, no `jsonschema` module.
- `tests/test-build.sh` holds `tests/test-image.sh`'s list of tests to the `paths` of
  `.github/workflows/image.yml`, which a run cannot change either: the new test is a host
  test that `tests/validate-workflows.sh` runs.
- Fabro pushes a checkpoint commit to the pull request's branch after every node, empty when
  the node changed nothing. `fidfab-history-tree trim`, a `run_complete` hook, takes the
  empty ones after the history rewrite off again; `run_complete` hooks run after Fabro's last
  push, with the sandbox up.
- `tests/test-pipeline-order.sh` fails a component imported twice in a workflow, and
  `tests/test-logical-commits.sh` holds the steward to one successor, the history rewrite.
- `.fidfab/reviews/` also holds the steward's listing of review threads (`pr-status.md`,
  `pr-threads.json`), text anyone may write. The run's own records are `*-response.md`,
  `coverage.md`, `personal-data-decision.md`, `preflight.md` and `review-loop.md`.

## Pull request artifacts (read on 2026-12-20)

- GitHub's two pages (`docs.github.com/pull-requests/reference/pull-request-artifacts` and
  `…/how-tos/review-pull-requests/adding-artifacts-to-a-pull-request`): an artifact is "a
  Markdown or HTML document attached to a pull request"; "Publishing with the same name
  updates your existing artifact"; an artifact "can be associated with a specific commit, so
  reviewers can identify the version of the change that the evidence describes"; a reviewer
  opens the Artifacts tab and, "if it's associated with a commit", checks "which commit it
  describes". Neither page says what the tab shows once the head has moved, what HTML an
  `embedded_html` artifact may hold, or how long a body may be.
- GitHub's OpenAPI description (`github/rest-api-description`, commit `26817cbf` of
  2026-12-18):
  - `PUT /repos/{owner}/{repo}/pulls/{n}/artifacts/{name}` takes `body`, `type` (`generic` or
    `embedded_html`) and `commit_oid` (40 or 64 hex digits), and nothing else. "The type
    cannot be changed; omitting it when updating an HTML artifact returns a conflict."
    Answers: `200`, `201`, `400`, `404`, `409`, `422`, `429` ("Artifact writes are temporarily
    throttled. Retry after the indicated delay."), `500`, `503`.
  - `PATCH` on the same path changes "the content or commit association" and "adds a new
    version"; with `commit_oid` alone the body stays. Not used: one request shape, the `PUT`,
    is enough, and a re-binding sends the body again.
  - The listing returns "the newest retained version of each artifact matching the pull
    request's current head commit. If an artifact has no matching version, returns its newest
    retained version without a commit association instead. Artifacts with neither are
    omitted." `?commit_oid=all` lists every artifact.
  - A single artifact is read by its number, whatever commit it is tied to.
- `gh-pr-artifact` v0.5.1 (its README): a client of the same requests; attachments (images,
  video) "are supported only for generic Markdown documents" and go through GitHub's
  user-attachment upload, which is no part of the artifact API. Not installed: `gh api` sends
  the request, as it does for `review-records`.
- Mermaid (`…/creating-diagrams`): "Diagram rendering is available in GitHub Issues, GitHub
  Discussions, pull requests, wikis, and Markdown files." Artifacts are not named.

## What follows for the design

- An artifact tied to a commit is, by the listing's rule, shown for that head alone, and a
  Fabro run moves the head after every node. The summary is therefore bound to the head
  GitHub has when it is published, after a check that this head has the tree the summary
  describes, and bound again when the head has moved without a change to the code: as the
  steward's wait begins (the head then stands for up to three hours) and in a `run_complete`
  hook after the trim. In between, the description's link (`<PR URL>/artifacts/<number>`)
  leads to it.
- What the report names and links is not that head but the newest commit below it that
  changed the tree (`settled`): the empty checkpoints above it come and go, and after the trim
  it is the head.
- A diagram as Mermaid source would need Mermaid's parser to validate and a headless browser
  to render (`mermaid-cli` drives Chromium). The model writes nodes and edges in the JSON
  instead; the helper validates them and writes both the Mermaid block for Markdown, where
  GitHub renders it, and a static SVG for the HTML.

## What the work itself showed

- A summary published once is wrong within minutes in two ways that need no author: GitHub's
  checks finish, and Fabro's next checkpoint moves the head. Both are handled by rule when
  the summary is bound again (`refreshed` in `pr_summary.py`): statuses are computed from the
  evidence as it is then, and a check GitHub did not have gets a row. Only where that leaves
  the summary not valid is an agent asked again.
- By CommonMark's rule for HTML blocks, text on the line of a `<summary>` tag is HTML, not
  Markdown: backslash escapes would show there as written. Text from a model therefore goes
  on a Markdown line of its own below the tag. (Read in the specification; not seen rendered
  by GitHub.)
- The files come from `git diff --raw -z` (status, paths, blobs), their line counts from
  `--numstat -z` and the hunks from one pass over `-U0`: three listings of the same diff.
  Where they do not list the same number of files the helper stops, or lists no hunks and
  says so, rather than tie a hunk to the wrong file.
- An inline SVG in HTML needs no `xmlns`, and with none the page has no URL that is not the
  repository's, which the test can then hold it to.
- A producer's log is the likeliest place for a secret, and `.fidfab/` is pushed to `origin`
  in notes: logs are written to a temporary directory outside it, and removed when the run
  succeeded.
- A local clone made for the example's check has only what its branches reach. An empty
  repository whose `objects/info/alternates` names the clone's objects has every commit of
  it, and an `origin` of its own for the links.
- `fabro graph` needs a configured server; `fabro validate` does not.
