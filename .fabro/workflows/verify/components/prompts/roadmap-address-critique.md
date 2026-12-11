# Address the roadmap critique

Read `.fidfab/reviews/roadmap-critique.md`. The roadmap is the directory named in
`.fidfab/reviews/roadmap-dir`, the one the critique read (else
`{{ inputs.plans_dir }}/$FIDFAB_PLAN_SLUG/`). For each finding, verify it against the
roadmap and the code base, then either revise the roadmap documents in that directory or explain in
`.fidfab/reviews/roadmap-critique-response.md` why no change is warranted. Record the
decision and approach per finding in that response file.

If `.fidfab/reviews/roadmap-critique.md` begins with `Roadmap critique skipped`, no critique ran:
revise no roadmap document, write in the response file that no critique was addressed, and why,
and end your reply by saying so, with the directories the critique listed, instead of a README.

Otherwise, end your reply by printing the full contents of the updated `README.md` inside a fenced
markdown block so the human can review the final roadmap.

{% include "partials/workspace.md" %}
