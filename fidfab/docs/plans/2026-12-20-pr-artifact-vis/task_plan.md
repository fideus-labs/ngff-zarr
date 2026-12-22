# Task plan: evidence-backed visual pull request summaries

## Goal

A reusable fidfab stage that explains a pull request to its reviewer: what changed and why,
how the flow of the code changes, where to look, what was checked and on what evidence, and
which base and head commits all of that describes. The explanation is a schema-validated
JSON document a model writes from collected facts; everything after it is deterministic: a
compact section in the pull request's description, a full Markdown report and a
self-contained HTML report, published as a pull request artifact tied to the commit it
describes and kept from describing code the pull request no longer has.

## Current Phase

All phases complete.

## Next Step

None in this stage. For a person: a first live publication on a pull request opened for that
purpose, and `scripts/render-graphs.sh` for `docs/graphs/*.svg` (see "Not done here").

## Phases

### Phase 1: Study
**Status:** complete

The pull request stage and its `review-records` artifact, the steward, the history rewrite,
the hooks, the tests that pin them, and GitHub's artifact API as it is documented today
(`findings.md`).

### Phase 2: Helper
**Status:** complete

`fidfab-pr-summary` (a shell wrapper) and `lib/fidfab/pr_summary.py`: `collect`, `check`,
`render`, `publish`, `plan`, `settle`, `dry-run`; the schema of the summary; the evidence
producers of `.fidfab-evidence.toml`.

### Phase 3: Workflow integration
**Status:** complete

`components/pr-summary.fabro` and its prompt, imported after the pull request stage and after
the history rewrite in every workflow; the two inputs and the `run_complete` hook in the four
`workflow.toml`; the steward's wait re-binds the report before it listens; synced copies.

### Phase 4: Tests
**Status:** complete

`tests/test-pr-summary.sh` (validation, rendering fixtures, producers, security, mocked
publication, lifecycle), run from `tests/validate-workflows.sh`; the tests the change touches
(`test-pipeline-order`, `test-pr-steward`, `test-workflow-toml`, `test-tools`).

### Phase 5: Documentation and example
**Status:** complete

`docs/pr-summary.md`, README, `docs/workflows.md`, `docs/testing.md`, `docs/limitations.md`,
`docs/github-token.md`, AGENTS.md; an example report for a merged fidfab change that a test
re-renders.

### Phase 6: Verify
**Status:** complete

Every check AGENTS.md names for what changed, `shellcheck -S warning`, and a dry run (on the
merged change of the example: this stage's own work is not a commit yet, and the helper
reads commits).

## Acceptance criteria

Each is met unless it says otherwise; the checks named are in `tests/test-pr-summary.sh`.

- [x] A fidfab change yields a report with an explanation tied to evidence ids, a diagram
      where one helps, code references pinned to a commit and a verification table.
      `docs/examples/pr-summary/` is that report for pull request #65, and the test renders
      it again.
- [x] The summary is validated before it is rendered or published; tests cover an invalid
      schema, missing evidence, an unsupported status, a malformed diagram and a broken
      reference (the checks named "... is refused").
- [x] Rendering fixtures run without a model, the network, a dataset or a GPU, and cover a
      documentation-only, a deleted-file, a binary-only and a large change, and one with no
      diagram.
- [x] A producer fixture ingests a measurement at base and head, and shows the unavailable,
      failed and not-approved cases; the documented example producer is run as well.
- [x] Security tests: markup injection, unsafe links, traversal and symlink assets, secrets
      and local paths in what is published.
- [x] Mocked publication: a stable name, the commit sent with the artifact, a second run
      that changes nothing, the user's text kept, a moved head detected, retry and refusal.
- [x] Lifecycle: a steward change, a changed base, a history rewrite with the same tree and
      one with another.
- [x] `tests/validate-workflows.sh`, `scripts/sync-components.sh --check` and the tests
      AGENTS.md names for the files changed pass (`progress.md` has the list).
- [x] A documented dry run writes the reports locally and publishes nothing
      (`docs/pr-summary.md`, "A dry run").
- [x] The documentation covers configuration, commands, output locations, permissions,
      failure behaviour, provenance, freshness and limitations (`docs/pr-summary.md`).

## Not done here

- No request was sent to GitHub: the goal asks for an approved test pull request for a live
  check, and this run has none. The publication is tested against a stub of `gh`;
  `docs/limitations.md` says what was therefore not seen.
- `docs/graphs/*.svg` are not rendered again: `fabro graph` needs a configured Fabro server,
  which the sandbox does not have. A person runs `scripts/render-graphs.sh`.
- The HTML page and its drawing were checked by structure and geometry, not by eye: the
  sandbox has no browser and nothing that rasterises SVG.
- `.github/workflows/` is untouched, as a run must leave it: the new test runs from
  `tests/validate-workflows.sh`, which CI calls. In CI's shallow clone its check of the
  example's reports is skipped with a note (the two commits are not there).

## Decisions Made

| Decision | Rationale |
|----------|-----------|
| The model writes JSON (prose, nodes and edges, line ranges), never HTML, Markdown, Mermaid or a link | Everything published is then rendered by a script from validated data: testable offline, and no markup of a model's reaches a reader |
| The diagram is nodes and edges; the helper writes Mermaid for Markdown and draws its own SVG for HTML | Validating Mermaid source needs Mermaid's parser and rendering it a headless browser; GitHub does not say that an artifact renders Mermaid. No dependency was added to the image |
| Python's standard library, in `lib/fidfab/`, behind a shell wrapper | The image and CI's runner have Python; a schema check, HTML and SVG in bash and jq would not be maintainable. A small validator for the schema's own keywords stands in for the `jsonschema` module |
| The artifact is published with `commit_oid`, a version for the pull request's head and one for the commit below it that last changed a file | The goal asks for an explicit commit; GitHub lists the version of the head, so a report of other code is not listed at all. The second version is the head again after the trim |
| Same code is decided by the git tree, not the commit id | Checkpoints and the history rewrite replace commits and keep the tree: such a head is bound again without an agent; any other is written anew |
| `settle` in the steward's `wait` node and in a `run_complete` hook | The two moments the head stands still: for the wait, and after the last push. A stage of its own would push another checkpoint |
| On a re-binding, checks are read again and row statuses recomputed by rule | CI usually finishes after the first publication; the status is a function of the evidence, so no author is needed |
| Review records are `unknown`, and cited by name only | A record shows that a review ran, not its verdict; its text may quote anything |
| Producers run only with `-I summary_evidence=true`, default off | They are repository commands, and the declaration is read from the head commit, which a pull request can change |
| Producer logs stay out of `.fidfab/` | `fidfab-state` saves `.fidfab/` to `origin` in notes with every checkpoint |
| The component is imported twice, and `tests/test-pipeline-order.sh` allows that for it alone | After the pull request exists, and after the steward and the rewrite: one component, two places |
| No stage of it fails the run | An optional aid must not change what verification found or stop the steward |

## Errors Encountered

| Error | Attempt | Resolution |
|-------|---------|------------|
| `tests/test-pipeline-order.sh` failed on the second import | 1 | The order it wants now has the summary twice, and its scanner lets this one component repeat; a fixture pins that |
| Vendored copies of components filled the facts-only summary | 1 | A file with the content of another changed file is recorded as its copy (`same_as`) and listed after its source |
| An explicit `--base` picked up this run's review records | 1 | Records are listed only when the commit compared has the tree of `HEAD` |
| Text inside `<summary>` showed its Markdown escapes | 1 | The diagram's title is on a line of its own below the tag |
| Edges that skip a row ran through boxes in the first SVG layout | 1 | Such edges are led through the gaps and a lane beside the rows; a test checks the geometry |
| One invalid producer hid the valid ones after it | 1 | The refused one is listed as `unavailable` under its id, the others run |
| A rewrite left the report naming commits that no longer exist | 1 | The report names the base and the commit that last changed a file; a cited commit that is gone is dropped or the summary written anew |
| `fabro graph` needs a server | 1 | Not worked around: recorded under "Not done here" |
