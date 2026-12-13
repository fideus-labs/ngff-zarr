# Verify and address the ponytail review

Review file: `.fidfab/reviews/ponytail-review.md`
Response file: `.fidfab/reviews/ponytail-review-response.md`

The review groups its findings as must fix, should fix and nice to have: record the group
as the severity. A finding that removes, merges or shortens code is verified like any
other: confirm that what goes is not needed (no caller, no test, no documented behaviour
depends on it) before you change anything, and that behaviour is the same afterwards.
If the review file says the review was skipped, there is nothing to verify: write that line
to the response file and finish.

{% include "partials/verify-and-address.md" %}

{% include "partials/workspace.md" %}
