# Task plan: run the Codex, Claude and CodeRabbit reviews in a review loop

## Goal

Run the Codex -> Claude -> CodeRabbit reviews of the verification pipeline in one `review-loop`
node, and repeat the three reviews, at most five passes in all, while a pass still has findings
that hold: findings that were verified and fixed, so that there is a change no review has seen.

## Current Phase

All phases complete

## Next Step

None; hand over to verification.

## Phases

### Phase 1: Survey and probes
**Status:** complete

Read the pipeline graphs, the three review components, their prompts, the helpers and the tests
that pin the order. Probe Fabro 0.423 for nested imports and for how a loop is counted and left.

### Phase 2: Loop graph, helper and workflow graphs
**Status:** complete

`components/review-loop.fabro` imports the three review components and loops; the helper
`fidfab-review-loop` counts the passes and keeps each pass's records; `sync-components.sh` puts
the loop graph beside each workflow graph; `small`, `medium` and `verify` import it as one node.
`coderabbit-review.fabro` stops calling CodeRabbit once a person went on without it.

### Phase 3: Prompts
**Status:** complete

The prompts that address a review and `pull-request.md` learn about the records of earlier
passes. (A verdict prompt for an agent came first; the ponytail review replaced it with the
diff checksum.)

### Phase 4: Tests
**Status:** complete

`tests/test-review-loop.sh` (helper, loop graph, vendoring), `tests/test-pipeline-order.sh`,
`tests/test-review-wrappers.sh`, `tests/test-tools.sh`.

### Phase 5: Document
**Status:** complete

README, `docs/workflows.md`, `docs/testing.md`, `docs/limitations.md`, AGENTS.md; re-render
`docs/graphs/*.svg`.

### Phase 6: Verify
**Status:** complete

Run the repository checks listed in AGENTS.md.

## Acceptance criteria

- [x] `small`, `medium` and `verify` run coverage, simplify, the review loop, the security review and the rest of the pipeline as before; the three reviews are one `review_loop` node of the workflow graph, and `large` is unchanged.
- [x] The loop runs the Codex, Claude and CodeRabbit reviews in that order, each from its own component, which a workflow can still import alone.
- [x] Another pass follows only when the pass changed the code (the branch diff), and never a sixth.
- [x] Every pass's review records are kept, and the pull request reports them and a loop that stopped at its limit.
- [x] A CodeRabbit that a person went on without is not called again in later passes, nor DeepSeek once a person went on without the independent review.
- [x] Tests fail without the loop, with the reviews in another order, with a wrong back edge, with another limit, and when a vendored copy is out of date.
- [x] The vendored copies are in sync (`scripts/sync-components.sh --check`).
- [x] README, `docs/workflows.md`, `docs/testing.md`, `docs/limitations.md`, AGENTS.md and `docs/graphs/{small,medium,verify}.svg` describe the loop.
- [x] `tests/validate-workflows.sh`, `tests/test-effort-levels.sh`, `tests/test-model-aliases.sh`, `tests/test-review-wrappers.sh`, `tests/test-fork-state.sh` and `shellcheck -S warning` pass.

## Decisions Made

| Decision | Rationale |
|----------|-----------|
| The loop is a graph of its own, `review-loop.fabro`, imported as one node (`review_loop`), and it imports the three review components | The task asks for the reviews in one node. Importing keeps one definition of each review, and the components stay importable alone, as README promises and FidLab does. |
| The loop graph lies beside `workflow.fabro`, not in the vendored `components/`; `sync-components.sh` puts it there | Fabro adds a component's directory to the prompt paths of what it imports once per level (`components/components/prompts/...`). From the workflow directory itself the prefix is empty and the nested import resolves (validated and run, see `findings.md`). |
| One canonical `components/review-loop.fabro`, vendored by the sync script | The repository's rule is one source and generated copies; three hand-kept copies would drift. |
| A script decides whether a pass changed the code: `begin` records the checksum of the branch diff (`fidfab-diff`) when a pass starts, `next` compares it when the pass ends, counts and routes | Whether a pass changed the code is a fact git knows; an agent reading six free-text records could get it wrong both ways, cost an opus session per pass, and could not be tested. The first version had an opus `verdict` node read the records; the ponytail review replaced it. The limit of five is the same script's. |
| A pass "has findings" when it changed the branch diff: a finding decided `fixed` or `fixed-differently` changes it; `not-an-issue` and `deferred` findings do not, and start no pass | The task says "if the reviews continue to have findings". A finding that fails verification, or is put off, changes nothing: the next pass would review the same code, and reviewers at high effort nearly always report something, so counting every reported finding would run most loops to the limit on false positives. What needs another review is a change. Anything else a stage leaves in the branch changes the diff too; it is in the pull request as well, so it is reviewed. |
| The prompts that address the loop's reviews are told where the earlier passes' records are | The reviewers stay independent and do not read earlier records, so they raise a rejected finding again; the stage that addresses it should decide it as before, on the evidence, and say so. This extends the rule that such a prompt names the records of the reviews before it. |
| A pass whose diff could not be read at its start or end counts as changed | An unclear pass is reviewed again, bounded by the limit, rather than waved through; the record of a loop at its limit then says the change is not known, not that there was one. |
| Each earlier pass's records move to `.fidfab/reviews-<n>/` | `pull-request.md` already reads these folders for a workflow that reviews several versions; a later pass must not overwrite how the earlier findings were handled. |
| Five passes in all, fixed in the helper | "Iterate up to five times" read as five runs of the three reviews. No input: nothing asks for another number. |
| `[C]` at the CodeRabbit gate records CodeRabbit down for the run, by a node that prints the routing object itself | AGENTS.md: a fallback inside a loop must stop calling the tool that failed, or Fabro's circuit breaker ends the run at the third failure. No helper is involved, so no image is too old for it. |
| `check`, `recheck` and `run` of `coderabbit-review.fabro` print a label instead of failing | The breaker counts a node's failures over the whole run, retries that worked between included (Claude review, probed): a rate limit met in three passes ended the run. A succeeded routing node adds nothing. The scripts wrap `fidfab-coderabbit`'s exit code, so no image is too old for them. |
| `[C]` at the gate of the independent review records the skip for the run (`context.walls_independent`), and a diamond before `codex_up` goes straight to the record | Same reason as CodeRabbit: DeepSeek failing a third time in the third pass would end the run although a person chose twice to go on (ponytail review). The first version left it as a limitation. |
| The `next` node answers `done` itself when the image has no `fidfab-review-loop` | An image older than the workflow then reviews once, as before, instead of failing after the reviews. |
| The loop's exit edge carries its label and `weight=1` | A label without an edge falls back to any edge without a condition, by weight, then by target name: without the weight that is the back edge (see `findings.md`). |

## Errors Encountered

| Error | Attempt | Resolution |
|-------|---------|------------|
| Probe loop ran until `max_node_visits` (50): the label `done` had no edge and fell back to the labelled back edge | 1 | An edge per label, and `weight=1` on the exit edge |
| Probe: a routing script node without output failed (`bad_output`) | 1 | The guard for an image without the helper prints `{"preferred_next_label":"done"}` |

## Notes on the acceptance criteria

All met, with these limits on what was seen:

- The loop ran only as probes: script nodes on a throwaway Fabro 0.423 server with the `local`
  environment, routed by the real helper behind a guard like the `next` node's, and a dry run
  of `small`; the `begin` node came after them. `tests/test-review-loop.sh` runs the `begin`
  and `next` nodes' own scripts. No live run: the nested ACP nodes and gates, and a fork from
  inside the loop have not been seen. `docker/build.sh && tests/test-image.sh` was not run (no docker daemon in
  the sandbox); the image only gains one helper script, which `tests/test-tools.sh` now lists.
- "Has findings" is read as "the pass changed the code", measured on the branch diff (see
  Decisions).
- Two changes reach workflows that import a review component alone: `[C]` at the CodeRabbit
  gate now sends every later CodeRabbit review of the run to Claude's built-in review, and
  `[C]` at the gate of the independent review skips every later one. In this repository only
  the loop imports `codex-review.fabro`.
- `.github/workflows/ci.yml` is untouched: the new test runs from `tests/validate-workflows.sh`.
