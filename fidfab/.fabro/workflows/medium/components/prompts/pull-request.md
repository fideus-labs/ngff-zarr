# Open and refine the pull request

1. Push the current branch: `git push -u origin HEAD`.
2. Create the pull request with `gh pr create --fill --base "$FIDFAB_BASE_BRANCH"`
   (add `--draft` if `{{ inputs.draft_pr }}` is `true`).
3. Analyse the changes in this branch (`git log origin/$FIDFAB_BASE_BRANCH..HEAD`,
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
4. Update the PR with `gh pr edit <number> --title ... --body-file <file>`.
5. Post the review records as one PR comment so reviewers can see how each finding was
   handled: concatenate the `*-response.md` files from any `.fidfab/reviews-<n>/` in order, then
   `.fidfab/reviews/`, each under the name of its folder (abbreviate if
   longer than ~400 lines) and `gh pr comment <number> --body-file <file>`.
6. Print the PR URL on the last line of your reply.

{% include "partials/workspace.md" %}
