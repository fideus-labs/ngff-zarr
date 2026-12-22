# Open and refine the pull request

1. Push the current branch: `git push -u origin HEAD`.
2. Create the pull request with `gh pr create --fill --base "$FIDFAB_BASE_BRANCH"`
   (add `--draft` if `{{ inputs.draft_pr }}` is `true`).
3. Publish the review records as a pull request artifact, so reviewers can see how each
   finding was handled (the pull request's Artifacts tab): concatenate the `*-response.md`
   files from any `.fidfab/reviews-<n>/` in order, then `.fidfab/reviews/`, each under the
   name of its folder, in full, into one Markdown file, and
   `gh api -X PUT "repos/{owner}/{repo}/pulls/<number>/artifacts/review-records" -f type=generic -F body=@<file> -i --jq .number`.
   It prints GitHub's status line and headers, then the artifact's number: its page is
   `<PR URL>/artifacts/<that number>`. Add no
   `commit_oid` field: GitHub's listing leaves out an artifact tied to a commit once the
   pull request's head moves, as it will. Where no folder has such a file, publish nothing.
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
   `gh api --paginate "repos/{owner}/{repo}/pulls/<number>/artifacts" | jq -nr --rawfile b <file> --argjson me "$(gh api graphql -f query='{ viewer { databaseId } }' --jq .data.viewer.databaseId)" 'def t: gsub("\r\n"; "\n") | sub("\\s+$"; ""); first(inputs[] | select(.name == "review-records" and .creator.id == $me and .commit_oid == null and (.body | t) == ($b | t))) | .number'`
   prints the number of your own account's `review-records`, tied to no commit, that holds
   the file's text (`\r\n` and whitespace at the end aside), which is published and needs no
   comment; nothing printed means there is none, and an error from gh or jq that the look
   failed.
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
4. Analyse the changes in this branch (`git log origin/$FIDFAB_BASE_BRANCH..HEAD`,
   `fidfab-diff --stat`, the planning artifacts under `{{ inputs.plans_dir }}` and the
   review records under `.fidfab/reviews/`) and write the title and description below.
   The review loop runs the Codex, Claude and CodeRabbit reviews again while a pass still
   changed the code, and moves each earlier pass's records to `.fidfab/reviews-<n>/`
   before the next (`fidfab-review-loop`); so does a workflow that reviews several versions
   (FidLab's research, with `fidlab.py base scored`). Read every such folder too, so that a
   review skipped in an earlier pass or for an earlier version still reaches the description.
   - a concise, descriptive **title** that summarises the change;
   - a **description** with sections: *What changed*, *Why* (based on the task context:
     "{{ goal }}"), *Implementation notes* (important details, trade-offs, follow-ups),
     *Verification* (tests added, review stages that ran: coverage, ponytail review, the
     review loop with its number of passes (`.fidfab/reviews/review-loop.md`: Codex review,
     Claude review, CodeRabbit or built-in review), security review, and the personal-data
     decision with the audit result when it ran). A review record that says the review
     was skipped, or that another reviewer stood in (Claude's built-in review for CodeRabbit,
     Gemini for Codex, for the code or a roadmap's critique), goes first in *Verification*,
     in bold; so does a review loop that stopped at its limit, its last changes unreviewed.
     *Verification* ends with where the review records are: a link to the artifact of
     step 3, which GitHub shows to those who enabled **Pull Request Artifacts** under
     **Feature preview**; or a link to the comment, by the URL step 3 printed or found once
     it was posted; else that publishing them was not confirmed where step 3 could not look
     whether a request went through, and otherwise that GitHub took neither, so they are not
     on the pull request (leave this out when step 3 had no records to publish).
5. Update the PR with `gh pr edit <number> --title ... --body-file <file>`.
6. Print the PR URL on the last line of your reply.

{% include "partials/workspace.md" %}
