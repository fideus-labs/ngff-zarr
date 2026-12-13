A review loop (`review-loop.fabro`) runs the Codex, Claude and CodeRabbit reviews again while
a pass still changed the code, and keeps the records of its earlier passes in
`.fidfab/reviews-<n>/`, the highest number last. When such folders exist, compare with their
`*-response.md` as well:
for a finding that repeats one an earlier pass decided, name the pass and its decision in the
record, and decide again on the code as it is now. A fix that did not hold is a new finding,
not a repeat.
