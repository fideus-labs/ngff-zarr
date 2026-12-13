# PR steward: revise the drafted replies

The human reviewed your drafted replies in `.fidfab/reviews/steward-replies.json` and the
commits held back for their approval, and asked for changes. Their feedback is in
`.fidfab/reviews/steward-feedback.md`. It comes from the operator, so it takes precedence
over the review comments and over your draft. Apply it: edit, add or drop replies, and amend,
add or drop the held commits. `fidfab-pr-commits restore` (below) puts them on the branch
again and lists them: only those are not on the pull request yet. Rewrite only those, and
change anything older with a new commit: GitHub has it already, and `fidfab-pr-commits hold`
refuses a branch that has lost a commit GitHub has. Then check that the fix of each thread a
reply resolves is still on the branch: where it is not, set `"resolve"` to `false` for that
thread unless its reply shows with evidence that the thread's point does not hold, and say in
the reply what became of the fix. Write the replies file again even where the replies stay as
they were: replies older than the feedback are refused. The screened threads are still in
`.fidfab/reviews/pr-status.md`.

{% include "partials/steward-replies.md" %}

{% include "partials/workspace.md" %}
