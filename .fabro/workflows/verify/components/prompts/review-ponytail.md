# Ponytail review of the branch changes

Review this branch's changes with the **ponytail-review** skill of the
[ponytail](https://github.com/DietrichGebert/ponytail) plugin (`/ponytail:ponytail-review`).
Follow the skill as written: what it looks for, how it checks a finding before it reports
one, and the form of its report.

- The change to review is the output of `fidfab-diff` (merge base of this branch with the
  base branch → working tree, including uncommitted and untracked files), not only the
  uncommitted changes or the last commit.
- Save the complete report, in the skill's own form, to
  `.fidfab/reviews/ponytail-review.md`: the next stage verifies and addresses its findings
  from that file.
- Do not modify any other file.
- If this session has no ponytail-review skill (an image older than the workflow), do not
  imitate it. Write this line to that file and finish:
  `Ponytail review skipped: the ponytail plugin is not installed in this image.`

{% include "partials/workspace.md" %}
