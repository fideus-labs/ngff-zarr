# Publish the review records as a pull request artifact

| | |
|---|---|
| Repository | <https://github.com/fideus-labs/fidfab> |
| Base | [`e95c0311083ceaf0ff134c1bca876842b503d791`](https://github.com/fideus-labs/fidfab/commit/e95c0311083ceaf0ff134c1bca876842b503d791), a base named for this report, not the merge base |
| Head | [`d60397ee72017c38e0312dfcefbddd8a89ca9d59`](https://github.com/fideus-labs/fidfab/commit/d60397ee72017c38e0312dfcefbddd8a89ca9d59), tree `ed39509b2dade1b650728ef44a9e1b5f19c8fb94` |
| Size | 19 files, +956 -53 lines |

## Overview

The pull request stage no longer posts the run's review records as a comment. It publishes them as one pull request artifact, review-records, and the description links it. A comment remains the way out where GitHub refuses the artifact. The change is a prompt, a test that pins what the prompt says, and the documentation of what GitHub's preview needs and what was not verified.

**Why** (interpretation): Give the records of how each review finding was handled a place of their own beside the code, in the pull request's Artifacts tab, replaced by name on each run, instead of one more comment in the conversation. Evidence: `commit:8f1acda62d19`, `file:docs/plans/2026-12-17-review-pull-request-artifact/task_plan.md`.

## What changed

- **[~ changed] One artifact, by name and without a commit** (observed). Step 3 of the prompt concatenates the response records of every review pass and sends them with one PUT to the artifact review-records. It adds no commit to the request, so that the artifact stays listed while the head moves. Evidence: `file:components/prompts/pull-request.md`, `hunk:components/prompts/pull-request.md#1`.
- **[+ added] A request without an answer is looked up** (observed). After no answer or a 5xx, two commands print the number of the run's own artifact or the URL of its own comment, and nothing of their text. The prompt calls them the stage's only reads of the pull request's artifacts and comments. Evidence: `hunk:components/prompts/pull-request.md#1`.
- **[~ changed] The comment becomes the fallback** (observed). The records go into one abbreviated comment only where GitHub refuses the artifact. The description is written after both and links whichever exists, or says that publishing was not confirmed. Evidence: `hunk:components/prompts/pull-request.md#1`, `hunk:components/prompts/pull-request.md#2`.
- **[+ added] A test pins the request and runs the lookups** (observed). The pipeline order test fails the prompt for a commit on the request, a comment named before the request, or a description written before the artifact, and runs both lookups against a stub of gh. Evidence: `file:tests/test-pipeline-order.sh`, `hunk:tests/test-pipeline-order.sh#2`.
- **[~ changed] The preview's needs and limits are documented** (observed). The workflow guide gets a section on the review records; the limitations say that no live run had published an artifact; the token guide and the agent instructions say what the request needs. Evidence: `file:docs/workflows.md`, `file:docs/limitations.md`, `file:docs/github-token.md`, `file:AGENTS.md`.
- **[~ changed] The permission comments name the artifact** (interpretation). One line changes in each workflow.toml: the comment beside the pull\_requests permission. That no permission is added is a reading of that one line, not something the facts state. Evidence: `file:.fabro/workflows/small/workflow.toml`, `hunk:.fabro/workflows/small/workflow.toml#1`.
- **[+ added] The planning record of the task** (observed). The plan, the findings and the progress of the task are added, with one acceptance criterion left open. Evidence: `file:docs/plans/2026-12-17-review-pull-request-artifact/task_plan.md`, `file:docs/plans/2026-12-17-review-pull-request-artifact/findings.md`, `file:docs/plans/2026-12-17-review-pull-request-artifact/progress.md`.

## Change flow: Where the review records go in the pull request stage

```mermaid
flowchart TD
  n_records["Review records of every pass"]:::context
  n_put["#43; PUT the artifact review-records"]:::added
  n_look["#43; Look for the run's own artifact"]:::added
  n_comment["#126; Comment on the pull request"]:::changed
  n_describe["#126; Write the description"]:::changed
  n_records ==>|"#43; concatenated"| n_put
  n_put ==>|"#43; its number, linked"| n_describe
  n_put ==>|"#43; no answer or 5xx"| n_look
  n_put ==>|"#43; refused"| n_comment
  n_look ==>|"#43; found"| n_describe
  n_look ==>|"#43; none"| n_comment
  n_comment -->|"#126; its URL, linked"| n_describe
  n_records -.->|"#45; always"| n_comment
  classDef added stroke-width:3px
  classDef changed stroke-dasharray:6 3
  classDef removed stroke-dasharray:2 3
  classDef context opacity:0.75
```

Before, the stage wrote the description and then always posted the records as a comment. Now the records go to the artifact first. A request that got no answer is looked up. A comment is posted only where GitHub refuses the artifact or the lookup finds none. The description is written last and links whichever exists.

Marks: `+` added, `~` changed, `-` removed, none for unchanged context.

## Where to look

| File | Symbol | Why |
|---|---|---|
| [`components/prompts/pull-request.md`](https://github.com/fideus-labs/fidfab/blob/d60397ee72017c38e0312dfcefbddd8a89ca9d59/components/prompts/pull-request.md) |  | An agent follows this text to the letter. The retry rule and the two lookups decide whether the records are published twice, once or not at all. |
| [`tests/test-pipeline-order.sh`](https://github.com/fideus-labs/fidfab/blob/d60397ee72017c38e0312dfcefbddd8a89ca9d59/tests/test-pipeline-order.sh) | `published` | It pins the prompt by its words. Its own comment says what a text check cannot see: a condition added inside the parenthesis. |
| [`docs/limitations.md`](https://github.com/fideus-labs/fidfab/blob/d60397ee72017c38e0312dfcefbddd8a89ca9d59/docs/limitations.md) |  | It states what was not verified when this was merged: a request that succeeds, and the Artifacts tab after the head has moved. |

## Code tour

1. **The request** [changed] [`components/prompts/pull-request.md:6-14`](https://github.com/fideus-labs/fidfab/blob/d60397ee72017c38e0312dfcefbddd8a89ca9d59/components/prompts/pull-request.md#L6-L14)

   The records of every pass, one PUT by name, and the sentence that keeps a commit off the request.

   ```
   3. Publish the review records as a pull request artifact, so reviewers can see how each
      finding was handled (the pull request's Artifacts tab): concatenate the `*-response.md`
      files from any `.fidfab/reviews-<n>/` in order, then `.fidfab/reviews/`, each under the
      name of its folder, in full, into one Markdown file, and
      `gh api -X PUT "repos/{owner}/{repo}/pulls/<number>/artifacts/review-records" -f type=generic -F body=@<file> -i --jq .number`.
      It prints GitHub's status line and headers, then the artifact's number: its page is
      `<PR URL>/artifacts/<that number>`. Add no
      `commit_oid` field: GitHub's listing leaves out an artifact tied to a commit once the
      pull request's head moves, as it will. Where no folder has such a file, publish nothing.
   ```

2. **Retry, then look** [changed] [`components/prompts/pull-request.md:15-29`](https://github.com/fideus-labs/fidfab/blob/d60397ee72017c38e0312dfcefbddd8a89ca9d59/components/prompts/pull-request.md#L15-L29)

   Which answers pass by themselves and how long to wait, then the lookup that prints only the number of the run's own artifact.

   ```
      If GitHub answers that the file is too long, abbreviate the records of the earlier passes
      and publish again. A `5xx` answer passes by itself, and so does a rate limit: a `429`, or
      a `403` with a `Retry-After` header, with `x-ratelimit-remaining: 0` or with a message
      that names a rate limit; so does no answer at all (gh's error has no status line: a
      timeout, a lost connection), where the request may have gone through and sending it
      again only saves a new version. Then wait as many seconds as `Retry-After` says, else until
      `x-ratelimit-reset` (seconds since the epoch) where `x-ratelimit-remaining` is `0`, else
      a minute, and send the request once more; a wait above 300 seconds counts as a refusal.
      A request that got no answer or a `5xx` may have gone through all the same, so before a
      comment look whether GitHub has it:
      `gh api --paginate "repos/{owner}/{repo}/pulls/<number>/artifacts" | jq -nr --rawfile b <file> --argjson me "$(gh api graphql -f query='{ viewer { databaseId } }' --jq .data.viewer.databaseId)" 'de
      prints the number of your own account's `review-records`, tied to no commit, that holds
      the file's text (`\r\n` and whitespace at the end aside), which is published and needs no
      comment; nothing printed means there is none, and an error from gh or jq that the look
      failed.
   ```

3. **The comment, where the artifact is refused** [changed] [`components/prompts/pull-request.md:30-41`](https://github.com/fideus-labs/fidfab/blob/d60397ee72017c38e0312dfcefbddd8a89ca9d59/components/prompts/pull-request.md#L30-L41)

   The fallback, its own lookup, and the rule that these two filters are the only reads of what anyone may write on a pull request.

   ```
      If it refuses the artifact otherwise, or again (artifacts are a preview on
      `github.com`, which a repository, a token or another host may be without), post the
      records as one PR comment instead (`gh pr comment <number> --body-file <file>`, which
      prints the comment's URL), abbreviated to some 400 lines and fewer than 60000 characters
      (`wc -m`; a comment holds 65536), and quote GitHub's answer in your reply, and the
      comment's where that fails too. Where the comment's request gets no answer or a `5xx`,
      look for it as well, with the file you posted:
      `gh pr view <number> --json comments | jq -r --rawfile b <file> 'def t: gsub("\r\n"; "\n") | sub("\\s+$"; ""); first(.comments[] | select(.viewerDidAuthor and (.body | t) == ($b | t))) | .url'`
      prints the URL of your comment that holds it, which is posted; nothing printed means there
      is none, and an error from gh or jq that the look failed. Read the pull request's
      artifacts and comments only through these two filters, which print a number or a URL and
      none of their text: anyone may comment on a pull request.
   ```

4. **What the description says** [changed] [`components/prompts/pull-request.md:60-66`](https://github.com/fideus-labs/fidfab/blob/d60397ee72017c38e0312dfcefbddd8a89ca9d59/components/prompts/pull-request.md#L60-L66)

   The description is written after the records are published and ends its verification section with where they are.

   ```
        *Verification* ends with where the review records are: a link to the artifact of
        step 3, which GitHub shows to those who enabled **Pull Request Artifacts** under
        **Feature preview**; or a link to the comment, by the URL step 3 printed or found once
        it was posted; else that publishing them was not confirmed where step 3 could not look
        whether a request went through, and otherwise that GitHub took neither, so they are not
        on the pull request (leave this out when step 3 had no records to publish).
   5. Update the PR with `gh pr edit <number> --title ... --body-file <file>`.
   ```

5. **What the test holds the prompt to** [changed] [`tests/test-pipeline-order.sh:512-530`](https://github.com/fideus-labs/fidfab/blob/d60397ee72017c38e0312dfcefbddd8a89ca9d59/tests/test-pipeline-order.sh#L512-L530)

   The request pinned whole, and the four rules a prompt must hold to: the artifact, no commit, the comment only after a refusal, the description last.

   ```
   sent="(-[fF][ =]?|--(raw-)?field[ =])[\"']?commit_oid="
   publish='gh api -X PUT "repos/{owner}/{repo}/pulls/<number>/artifacts/review-records" -f type=generic -F body=@<file> -i --jq .number'
   refused='If it refuses the artifact otherwise, or again ('
   published() {
     local text before said
     text="$(tr -s ' \n' '  ' < "$1")"
     before="${text%%"$publish"*}"
     said="${text#*"$publish"}"
     said="${said%%'gh pr comment'*}"
     said="${said##*. }"
     [[ "$text" == *'`*-response.md`'*'`.fidfab/reviews-<n>/`'*'`.fidfab/reviews/`'*"$publish"* ]] \
       || echo "artifact: does not publish the records of every pass as one pull request artifact (\`*-response.md\`, \`.fidfab/reviews-<n>/\` and \`.fidfab/reviews/\`, then \`$publish\`)"
     [[ ! "$text" =~ $sent && "$text" != *"$publish"[!\`]* && "$text" == *'Add no `commit_oid` field'* ]] \
       || echo "commit: sends a commit with the artifact (\`-f commit_oid=\`), adds to the request after \`--jq .number\` (where gh takes a commit in many forms), or does not say \"Add no \`commit_oid\` 
     [[ "$before" != *'gh pr comment'* && "$(grep -oF 'gh pr comment' <<<"$text" | wc -l)" -eq 1 && "$said" == "$refused"*'), post '* ]] \
       || echo "comment: does not name \`gh pr comment\` once, after the request for the artifact, in a sentence that begins \"$refused…), post\": a comment is the way out where GitHub refuses the artifa
     [[ "$text" == *"$publish"*'a link to the artifact'*'gh pr edit'* && "${text#*'gh pr edit'}" != *"$refused"* ]] \
       || echo "description: does not write the description after the artifact is published, or the comment posted where GitHub refuses it, with \"a link to the artifact\" (then \`gh pr edit\`, after the
   }
   ```


## Verification

A status is what the cited evidence says. A review record shows that a review ran and how its findings were handled; it is no verdict, so such a row is `unknown`.

| Check | Status | Evidence | Note |
|---|---|---|---|
| GitHub's checks of the head commit | **unavailable** | none collected | Not read: this example was rendered from the two commits alone, without asking GitHub. |
| The pipeline order test on this change | **unknown** | `hunk:tests/test-pipeline-order.sh#2`: lines 491-787 of the head | The change adds the test. No result of running it was collected for this report. |
| An artifact published on a real pull request | **unknown** | `hunk:docs/limitations.md#1`: lines 19-36 of the head | The change's own limitations say that no live run had published one. |

## Evidence cited

| Id | What it is |
|---|---|
| `commit:8f1acda62d19` | commit: Publish the review records as a pull request artifact |
| `file:docs/plans/2026-12-17-review-pull-request-artifact/task_plan.md` | added, +124 -0 lines |
| `file:components/prompts/pull-request.md` | modified, +44 -6 lines |
| `hunk:components/prompts/pull-request.md#1` | lines 6-42 of the head |
| `hunk:components/prompts/pull-request.md#2` | lines 60-66 of the head |
| `file:tests/test-pipeline-order.sh` | modified, +299 -0 lines |
| `hunk:tests/test-pipeline-order.sh#2` | lines 491-787 of the head |
| `file:docs/workflows.md` | modified, +58 -5 lines |
| `file:docs/limitations.md` | modified, +18 -0 lines |
| `file:docs/github-token.md` | modified, +20 -10 lines |
| `file:AGENTS.md` | modified, +30 -2 lines |
| `file:.fabro/workflows/small/workflow.toml` | modified, +1 -1 lines |
| `hunk:.fabro/workflows/small/workflow.toml#1` | lines 94-94 of the head |
| `file:docs/plans/2026-12-17-review-pull-request-artifact/findings.md` | added, +149 -0 lines |
| `file:docs/plans/2026-12-17-review-pull-request-artifact/progress.md` | added, +32 -0 lines |
| `hunk:docs/limitations.md#1` | lines 19-36 of the head |

## Limitations

- Written after the merge, as an example, from the two commits alone: the run's review records and GitHub's checks were not at hand.
- The four vendored copies of the prompt under .fabro/workflows/ were not read one by one: the facts mark each as the same content as components/prompts/pull-request.md.
- GitHub's checks were not read (no pull request was read: this was an offline collection).
- The diagram's edges are the author's reading of the code. Checked: each node cites evidence that exists; not checked: that the relation an edge shows holds.

## Provenance

- Facts: collected by fidfab-pr-summary 1 at 2026-12-20T00:00:00Z with `git diff -M e95c0311083c d60397ee7201`, from the commits and not from a work tree.
- Explanation: written by a file given to the dry run; held to the schema `fidfab.pr-summary/1` and to the facts before it was rendered.
- Rendering: by the same helper, the same for the same facts and explanation. No image here is generated; a figure is a file an evidence producer of the repository wrote.
- Freshness: the report describes the two commits above and nothing later. Published as an artifact, it is tied to the pull request's head, and written again when the code or the base changes.
