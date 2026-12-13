# Progress

- 2026-12-02: Surveyed the pipeline graphs, the review components, prompts, helpers and tests; installed Fabro 0.423.0-nightly.0 as CI does (the image ships none); `tests/validate-workflows.sh` passes before any change.
- 2026-12-02: Probes on a throwaway Fabro server (`local` environment, script-only graphs): a
  nested import works from a graph in the workflow directory, not from `components/`; a routing
  script must print a routing object; a label without an edge falls back to any edge without a
  condition (the first loop graph ran 50 passes). Design fixed in `task_plan.md`.
- 2026-12-02: `fidfab-review-loop`, `components/review-loop.fabro`, the verdict prompt; the
  CodeRabbit component records CodeRabbit down once a person continued without it.
- 2026-12-02: `scripts/sync-components.sh` vendors the loop graph beside each workflow graph;
  `small`, `medium` and `verify` import it as `review_loop`. Probe runs of the helper behind
  the real `next` script: 3 passes when the third is clean, 5 when none is, 1 without the helper.
- 2026-12-02: Prompts: `review-loop-verdict.md`; `partials/earlier-passes.md` in the four
  prompts that address the loop's reviews; `pull-request.md` and `review-claude.md`.
- 2026-12-02: Tests: new `tests/test-review-loop.sh`, run from `validate-workflows.sh`;
  `tests/test-pipeline-order.sh` takes the loop as a stage and checks the order inside it.
  36 mutations on scratch copies of the repository, all caught (graph: reviews imported
  directly, loop moved or removed, reviews reordered in the loop, way back to the Claude review,
  exit edge without its weight or label, no verdict, a second way out (also with a quoted id), a silent guard, not a
  routing node, imported from `components/`, a stale vendored copy; helper: 4 or 6 passes, a
  missing verdict ending the loop, records not moved, a folder overwritten, no fresh count, a
  stale verdict, no restore, no record of the limit; CodeRabbit: no `up`, no record, another
  key, not routing, a quoted way past the record; prompts: a missing include, another verdict
  file or prompt, a verdict without the decisions, a later record named).
- 2026-12-02: A dry run of `small` on the throwaway server walks the merged graph in order,
  with stages `review_loop.codex.review` … `review_loop.next`; a broken include in a nested
  prompt fails `fabro validate`, so the nested prompts' includes are resolved.
- 2026-12-02: README, `docs/workflows.md`, `docs/testing.md`, `docs/limitations.md`, AGENTS.md
  and CONTRIBUTING.md updated; `docs/graphs/*.svg` re-rendered with `scripts/render-graphs.sh`
  (`large.svg` changes too: the committed one lacked the nodes the walls change of 2026-12-01
  added).
- 2026-12-02: The verdict now counts only findings decided `fixed` or `fixed-differently`
  (first version: every reported finding but repeats of earlier rejections); prompt, helper
  messages, tests and docs follow.
- 2026-12-02: Passing with Fabro 0.423.0-nightly.0: `tests/validate-workflows.sh` (4 workflows;
  it runs `check-model-aliases.sh`, `test-pipeline-order.sh`, `test-review-loop.sh`,
  `test-logical-commits.sh` and `sync-components.sh --check`), `test-effort-levels.sh` (36 agent
  nodes), `test-model-aliases.sh`, `test-setup.sh`, `test-build.sh`, `test-codex-model.sh`,
  `test-pr-steward.sh`, `test-review-wrappers.sh`, `test-fork-state.sh`, `test-bootstrap.sh`,
  `shellcheck -S warning` on all scripts, `node --check tests/acp-smoke.mjs`, `git diff --check`.
  Not run: `docker/build.sh && tests/test-image.sh` (no docker daemon), and a live run of the
  loop. The throwaway server and its scratch home are gone; `~/.fabro/bin/fabro` stays for the
  later stages' `validate-workflows.sh`.
- 2026-12-02: Ponytail review addressed. The `verdict` agent node and `review-loop-verdict.md`
  are gone: `begin` (`fidfab-review-loop begin`) records the checksum of the branch diff when
  a pass starts and `next` compares it at the end; a diff it cannot read counts as changed, and
  the record of a loop at its limit says so instead of claiming a change. `[C]` at the gate of
  the independent review now holds for the run (`context.walls_independent`), and
  `docs/limitations.md` no longer lists it. `tests/test-review-loop.sh` runs the helper in
  scratch git checkouts; mutations caught: no checksum comparison, a stale start compared, the
  back edge past `begin`, the Codex gate not remembered.
- 2026-12-02: Claude review addressed. `coderabbit-review.fabro`'s `check`, `recheck` and `run`
  route instead of failing, since Fabro's breaker counts a node's failures over the whole run
  (probed); the DeepSeek gate, `docs/workflows.md`, `docs/limitations.md`, README and AGENTS.md
  say what a retry of DeepSeek costs. The loop's checksum uses whole object names
  (`fidfab-diff --full-index | git hash-object --stdin`). `tests/test-review-loop.sh` covers
  both; mutations caught: `run` failing again, a missing fallback weight, `recheck` routing
  `down` to the review, `run` printing `complete` for an incomplete review, and the checksum
  over abbreviated names.
