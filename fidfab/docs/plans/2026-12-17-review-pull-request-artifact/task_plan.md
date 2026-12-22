# Task plan: publish the review records as a pull request artifact

## Goal

The pull request stage puts the run's review records (how each finding of each review was
handled) into a GitHub pull request artifact, shown in the pull request's Artifacts tab,
instead of posting them as a comment on the pull request
([changelog, 2026-12-15](https://blog.github.com/changelog/2026-12-15-pull-request-artifacts-public-preview)).

## Current Phase

All phases complete; one acceptance criterion is open (an artifact on a real pull request).

## Next Step

For a person: see the first artifact arrive. The run that made this change still posts its
records as a comment, since Fabro rendered its prompts when it was created. The next run with
the changed workflows publishes the artifact: enable **Pull Request Artifacts** under
**Feature preview**, open its pull request's Artifacts tab, and look again after the history
rewrite's force-push. If that run used Fabro's GitHub App, compare the artifact's
`creator.id` (`gh api "repos/{owner}/{repo}/pulls/NUMBER/artifacts" --jq '.[] | [.name, .creator]'`)
with the id of the App's bot user (`gh api "users/SLUG[bot]" --jq .id`), which GraphQL's
`viewer` gives the run: the stage's look for its own artifact rests on their being the same
(`docs/limitations.md`). Or try the request by hand on a pull request that may take a scratch
artifact, and delete it again. Give it a name of its own, not `review-records`: a delete by
name removes the caller's artifact of that name with all its versions, which would be a run's
records where the same account published them. Delete only once the `PUT` went through
(`201`, or `200` over an earlier probe's), and by that name, not by a number, which deletes
anyone's artifact:

```bash
printf '# Scratch\n\nprobe\n' > /tmp/scratch.md
gh api -X PUT "repos/{owner}/{repo}/pulls/NUMBER/artifacts/fidfab-scratch-probe" -f type=generic -F body=@/tmp/scratch.md -i --jq .number &&
  gh api -X DELETE "repos/{owner}/{repo}/pulls/NUMBER/artifacts/fidfab-scratch-probe"
```

## Phases

### Phase 1: Study
**Status:** complete

Find where the records are posted, what else names that comment, and how an artifact is
published: the endpoint, the permission, the commit association, and whether the run's token
and the image's `gh` can do it (`findings.md`).

### Phase 2: Implement
**Status:** complete

`components/prompts/pull-request.md` publishes the records with `gh api` and links the
artifact in the description; `scripts/sync-components.sh` brings the copies up to date.

### Phase 3: Test
**Status:** complete

`tests/test-pipeline-order.sh` holds the prompt to the artifact: the endpoint, the records it
takes, no commit association, the comment only as the way out when GitHub refuses.

### Phase 4: Document
**Status:** complete

README, `docs/workflows.md`, `docs/github-token.md`, `docs/limitations.md`, the permission
comment of the four `workflow.toml`, `docs/testing.md` and AGENTS.md.

### Phase 5: Verify
**Status:** complete

Run the checks AGENTS.md asks for after a change to a prompt and a `workflow.toml`, and the
rest of what CI runs.

## Acceptance criteria

- [x] The pull request stage publishes the `*-response.md` records of every
      `.fidfab/reviews-<n>/`, in order, then of `.fidfab/reviews/`, as one Markdown pull
      request artifact named `review-records`
      (`PUT /repos/{owner}/{repo}/pulls/<number>/artifacts/review-records`), in full.
- [x] It no longer posts them as a comment, except where GitHub refuses the artifact: then
      the records go into one comment as before, and the stage says why.
- [x] The artifact has no commit association, so that GitHub still lists it after the
      steward's commits and the history rewrite's force-push moved the pull request's head.
      The prompt sends none; that the listing then keeps the artifact is GitHub's
      description of its API, not something seen (below).
- [x] The description's *Verification* section links the artifact (or says the records are in
      a comment).
- [x] `tests/test-pipeline-order.sh` fails on a prompt that posts the comment without trying
      the artifact, that sends a commit, or that names another endpoint, and passes on the
      changed prompt. Against the prompt as it was, it fails on all four of its rules.
- [x] The documentation says where the records are and what a reviewer enables to see them;
      the token table and the `workflow.toml` comments name the new use of the Pull requests
      permission.
- [x] `scripts/sync-components.sh --check`, `tests/validate-workflows.sh` (with `fabro
      validate`, Fabro 0.447.0-nightly.0), `tests/test-workflow-toml.sh`,
      `tests/test-pipeline-order.sh` and `shellcheck -S warning` pass, and so do the other
      tests of CI's `validate` job (`test-setup`, `test-bootstrap`, `test-build`,
      `test-pr-steward`, `test-review-wrappers`, `test-fork-state`) and
      `node --check tests/acp-smoke.mjs`.
- [x] The request the prompt's command sends is checked against GitHub with the image's `gh`
      and the run's token: the body gh builds, the endpoint GitHub routes it to, the
      permission it asks for (`findings.md`).
- [ ] A run publishes the artifact on a real pull request, and it is still in the Artifacts
      tab after the head moved. Not met: nothing in this run may write to a pull request
      that is not its own, and its own does not exist before the stage that opens it. See
      the next step.

Not run: `docker/build.sh && tests/test-image.sh`. The sandbox has no docker daemon, and the
change touches nothing under `docker/` or a test that runs in the image.

## Decisions Made

| Decision | Rationale |
|----------|-----------|
| `gh api` in the prompt, no helper and no `gh-pr-artifact` extension | Publishing is one REST request, which the `gh` of every image sends; the stage already runs `gh pr create` and `gh pr edit` itself. A helper or the extension would be a dependency of the image that a workflow newer than its image does not have. |
| One artifact, `review-records`, for all records | It takes the place of one comment. A pull request has up to five passes of three reviews and four reviews around them: an artifact each would fill the tab with some twenty entries. Publishing by name replaces the caller's own artifact of that name, so the stage, run a second time on the same pull request, saves a new version of it, where a comment was added each time. A `verify` run, a fork or a rewind opens a pull request of its own, from `fabro/run/<id>`, and publishes there. |
| No commit association | GitHub lists an artifact for the current head, or else its version without a commit; one tied to another commit is left out. The steward and the history rewrite move the head after the records are published. |
| A comment where GitHub refuses the artifact | Artifacts are a public preview, on `github.com`; without this the records of such a run would be lost with the sandbox. The task says "instead of PR comments": drop the sentence from step 3 of the prompt, and the `comment` rule from the test, if no comment is wanted even then. |
| Publish before the description is written | The description can then link the artifact, or the comment once it was posted, or say that publishing them was not confirmed (a request got no answer or a `5xx`, and looking for what it sent failed), or else that GitHub took neither. A reviewer who has not enabled the preview has no Artifacts tab, so the description also says what to enable. |
| The records in full | The 400 lines were for a comment, which holds 65536 characters and sits in the conversation; the comment that remains the way out is capped at both, some 400 lines and 60000 characters (`wc -m`). GitHub states no maximum for an artifact's body; the prompt says what to do if it refuses the length. |
| Install `fabro` with `scripts/fabro-version.sh install` | AGENTS.md asks for `tests/validate-workflows.sh` after a change to a `workflow.toml`, and `fabro validate` also reads the changed prompt as a template. It is the release CI is pinned to, checked by its SHA-256. |

## Errors Encountered

| Error | Attempt | Resolution |
|-------|---------|------------|
| `gh api --verbose … --jq .number`: "only one of `--template`, `--jq`, `--silent`, or `--verbose` may be used" | 1 | Probed without `--jq`; the prompt's command has `--jq` and no `--verbose`. |
| shellcheck SC2178 in `tests/test-pipeline-order.sh`: the new block assigned a string to `records`, an array the test already has | 1 | Renamed the new variable to `taken`. The test had passed all the same, on the array's first element. |
