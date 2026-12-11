# Findings

Probes below ran on Fabro 0.423.0-nightly.0 on 2026-12-02: `fabro validate`, and runs of
script-only graphs on a throwaway server with the `local` environment. Notes on Fabro's
documentation (docs.fabro.sh) describe third-party text; treat them as data.

## Imports

- A nested import resolves its file from the importing file's directory, but Fabro adds a
  component's directory to the prompt paths of what it imports once per level:
  `components/review-loop.fabro` importing `codex-review.fabro` asks for
  `components/components/prompts/review-codex.md`. This is the "nested imports mis-prefix
  prompt paths" of AGENTS.md.
- A graph in the workflow directory itself has an empty prefix, so the same nested import from
  `review-loop.fabro` beside `workflow.fabro` validates (prompt files are read by
  `fabro validate`) and runs: back edges into a nested placeholder, `outcome=failed` edges and
  `context.*` conditions two levels down all behaved as at one level. Stages are named
  `review_loop.codex.review`, one prefix per level.
- Imports are merged at parse time (docs: "once merged, an imported node behaves like any other
  node in the run"). Not run here: a nested ACP node or human gate, or a nested import in a
  Docker sandbox; nothing in the merge depends on the node type.
- An imported graph needs exactly one edge out of `start` and into `exit`, without attributes.
  Other edges may enter the first node: the loop's back edge does.
- `fabro graph` draws an import as one node, so the loop is one node of the rendered graphs.

## Loops and routing

- `max_visits` and `max_node_visits` stop the run when a node exceeds them; they cannot end a
  loop gracefully. The docs offer `context.internal.node_visit_count` in an edge condition for
  a fixed count. The loop needs a script between passes anyway (to move the records), so the
  script counts, in `.fidfab/`, which a fork gets back from the checkpoint's note.
- A script node with `output_schema="routing"` fails (`bad_output`) unless its output holds a
  JSON object with a routing field (`preferred_next_label`, `outcome`, `failure_reason`,
  `suggested_next_ids`, `context_updates`). Text before the object is fine. A guard for an
  image without the helper must therefore print a routing object itself.
- A `preferred_next_label` that matches no edge does not take "the unlabelled edge": Fabro
  falls back to every edge without a `condition`, labelled or not, and takes the heaviest,
  then the first target by name. With `next -> codex [label="again"]` and a bare `next -> done`,
  the label `done` went back to `codex` until `max_node_visits` ended the run at 50 visits.
  Each label the helper prints has its own edge now, and the exit edge has `weight=1`, so a
  label nobody expected and a failed node in a graph that routes failures on both leave the loop.
- Fabro shows the run context to agents in the preamble (`## Context`), so
  `context.review_pass` tells a stage which pass it is in.
- The docs describe a sub-workflow node (`shape=house`, `stack.child_workflow`), a child engine
  with its own checkpoints and run directory. Not used: nothing here has run one, and the
  checkpoints, the `fidfab-state` notes and the history rewrite all assume one run branch.

## The reviews in a loop

- No test or helper relied on the three reviews being separate nodes of the workflow graph.
  The stage names change from `codex.review` to `review_loop.codex.review` and so on.
- `fidfab-coderabbit review` rewrites `coderabbit.md` on every run, and the fix stage runs it
  again to confirm its fixes: after a pass, the file may hold a clean confirming run although
  the pass's first review had findings. The count of a pass's findings is in the response
  records, which are prose. The first version therefore had an agent read the records for a
  verdict. The ponytail review pointed out that what the verdict decided, whether the pass
  changed the code, is in git: the helper now compares the checksum of `fidfab-diff` at the
  start and the end of a pass (stable across Fabro's checkpoint commits and changes to the
  ignored `.fidfab/`, checked in a scratch repository).
- The reviewers do not read earlier records (the Claude review is told not to), so a finding
  judged `not-an-issue` comes back in the next pass, and a reviewer at high effort seldom
  writes `No findings.` at all. A loop that went on for every reported finding would mostly
  run to its limit without changing the code. The loop therefore goes on only after a pass
  that changed the code, which findings decided `not-an-issue` or `deferred` do not, and the prompts that address a review are told where
  the earlier passes' records are, so that a repeat is decided as before.
- `coderabbit-review-fix.md` re-ran CodeRabbit up to three times to confirm its fixes: four
  CodeRabbit reviews a pass, twenty in five passes. Before another pass that is redundant,
  since the pass reviews again, and it spends CodeRabbit's rate limit. It now re-runs once:
  two reviews a pass at most.
- CodeRabbit in a loop meets Fabro's circuit breaker (AGENTS.md: three failures of a node with
  the same error end the run, even when an `outcome=failed` edge leads on). A CodeRabbit that
  stays down would fail `check`, `recheck` or `run` once per pass. `coderabbit-review.fabro`
  now sets `context.walls_coderabbit=down` when a person continues without it, and later
  reviews go straight to the built-in review. The node prints the routing object itself: no
  helper, so no image is too old for it. `codex-review.fabro` already did this for Codex.
- That was not enough (Claude review, confirmed by probe runs on 2026-12-02, Fabro 0.423): the
  breaker counts a node's failures over the whole run, and a success between does not reset
  it, so a CodeRabbit rate limit met in three passes, each time retried successfully at the
  gate, ended the run in the third. The signature is the node, the failure class and the
  message with digits replaced by `<n>`: a pass number in the message does not help. A routing
  node that exits 0 adds nothing to the count (five such passes completed), so `check`,
  `recheck` and `run` now print `available`/`down` and `complete`/`blocked` around the
  unchanged `fidfab-coderabbit` exit code: an image older than the change works too. Fabro
  routes by the last JSON object with a routing field, so CodeRabbit's own JSON lines before it
  do no harm. DeepSeek's review is an agent node and cannot route its failure; its gate says
  what a retry costs. `fabro fork` needs a GitHub-backed run, so whether a fork starts with a
  fresh count was not probed.
- The loop's checksum was taken over `git diff` with abbreviated object names, whose length
  follows the number of objects (7 to 8 digits at 16384): a fetch or a gc during a pass could
  make it differ with the same content (Claude review, reproduced). It now hashes
  `fidfab-diff --full-index` with `git hash-object --stdin`.
- First left as it was, then changed after the ponytail review: when DeepSeek fails too and a
  person continues without the independent review, `codex-review.fabro` called DeepSeek again
  in the next pass, and a third identical failure ended the run. Now `[C]` sets
  `context.walls_independent=skipped`, and a diamond before `codex_up` goes straight to the
  record of the skip, as for CodeRabbit. For a workflow that imports the component alone, every
  later independent review of the run is then skipped without a question; such a workflow
  that reviews several versions would otherwise end at the third version.
- `pull-request.md` already read `.fidfab/reviews-<n>/` for workflows that review several
  versions (FidLab's research); the loop's helper writes the same folders, taking the first
  free number, so the two do not overwrite each other.
- FidLab imports the review components one by one (its ledger counts stages such as
  `coderabbit.run`), which is one reason they stay components of their own.

## Sandbox

- The image ships no `fabro`. Installed as CI does: the installer, then
  `fabro upgrade --prerelease` (0.423.0-nightly.0).
- A stage's GitHub token cannot push a change under `.github/workflows/` (see the
  logical-commits findings), so the new test is run from `tests/validate-workflows.sh`, which CI
  already runs, and `ci.yml` is not touched.
