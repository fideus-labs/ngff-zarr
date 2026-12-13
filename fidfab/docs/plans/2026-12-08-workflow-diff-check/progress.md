# Progress

- 2026-12-08: Plan written after reading the four `workflow.toml` files and their diffs,
  `tests/validate-workflows.sh`, `scripts/sync-components.sh`, `tests/test-pipeline-order.sh`,
  the hook checks of `tests/test-logical-commits.sh`, `.github/workflows/ci.yml` and
  `docs/testing.md`.
- 2026-12-08: `tests/test-workflow-toml.sh` written: `common` (a file without what is the
  workflow's own), `check_same` (the diff of each file against the first), a self-test on
  twelve fixture cases, then the four files. It passes on them as they are.
- 2026-12-08: Sixteen mutations of the check on a scratch copy (any title, any second line,
  any `plans_dir`, no `large`, no title, no description, no examples, either example left
  out, either example with any name, the name replaced anywhere, no `plans_dir`, a file
  compared with itself, no diff printed, comments left out): each fails the self-test, in the
  case written for it.
- 2026-12-08: Nineteen kinds of drift in the real files on a scratch copy, each failing the
  check: a permission widened, dropped, its comment changed; the trim hook not blocking; a
  `fidfab-state save` hook without `|| true`; the model; an input's default; a new input; a
  secret added; the image; a second exclude glob; a trailing space; a blank line; `plans_dir`
  wrong in `small` and in `large`; the title, the local and the remote example naming another
  workflow; no description. Another description passes; a fifth workflow copied and renamed
  passes, copied as it is fails; a built-in workflow without the file fails.
- 2026-12-08: Called from `tests/validate-workflows.sh`. Fabro 0.423.0-nightly.0 installed
  into `~/.fabro` as CI does; the script passes, and on a scratch copy of the tree with one
  permission changed in `verify` it fails before `fabro validate`, with the diff.
- 2026-12-08: README, `docs/testing.md`, AGENTS.md and `CONTRIBUTING.md` updated.
- 2026-12-08: `scripts/sync-components.sh --check`, `shellcheck -S warning` on all scripts,
  `node --check tests/acp-smoke.mjs` and the host tests (`test-effort-levels`,
  `test-logical-commits`, `test-pipeline-order`, `test-review-loop`, `test-fabro-version`,
  `test-model-aliases`, `test-setup`, `test-bootstrap`, `test-build`, `test-pr-steward`,
  `test-review-wrappers`, `test-fork-state`, `test-codex-model`) pass.
- 2026-12-08: Codex review: the `plans_dir` exception matched the whole line anywhere in the
  file, so a comment on it in every file failed the check and a second `plans_dir` outside
  `[run.inputs]` passed; and a file without a final newline passed, since awk ends every line
  with one. `common` now replaces only the quoted value of the `plans_dir` in `[run.inputs]`,
  and marks a missing final newline; four fixture cases cover them (`notes`, `annotated`,
  `outside`, `eof`), and seven mutations of the new rules each fail the self-test.
- 2026-12-08: Claude review: `common` replaced the name in any line that began like a
  `fabro run` example, so the same such comment below the header in every file failed and one
  naming each file's own workflow passed; and the workflows that must have the file were four
  names, so a fifth workflow with a graph and no `workflow.toml` passed. The name is now
  replaced in the header alone (the comment block the file begins with), and the workflows
  are the directories with a `workflow.fabro` (`tomlless`). Fixture cases `body`, `own` and
  `graphs` cover them; five mutations of the new rules each fail the self-test.
- 2026-12-08: CodeRabbit review: the fixtures appended lines with GNU `sed`'s one-line `a text`,
  which BSD `sed` (macOS, a supported workstation) rejects, so the test failed there before
  checking anything. The five appends now use the portable `a\` form with the text on the next
  line; the fixtures they write are byte-identical to before.
- 2026-12-08: Codex review, second pass: `common` took table headers and the `plans_dir` key
  only in column one, though TOML allows them indented (as a formatter such as taplo may
  indent them). The headers after `[run.inputs]` indented alike in all four files kept the
  `plans_dir` of `[run.environment.env]` in its exception, so a value there that differed in
  `large` passed; the real key indented alike in all four failed. Headers and the key may now
  be indented by spaces or tabs, and the indentation is compared. Fixture cases `indented` and
  `table` cover them; four mutations of the new rules each fail the self-test.
- 2026-12-08: Claude review, second pass: no findings. While checking its notes, the
  closing quote in the `plans_dir` comparison turned out to be unguarded: dropping it passed the
  self-test, and then each workflow's own `plans_dir` with the same suffix in every file
  (`docs/roadmap-old` in `large`, `docs/plans-old` elsewhere) passed the check. Fixture case
  `suffix` covers it; that mutation now fails the self-test in that case alone.
- 2026-12-08: CodeRabbit review, second pass: `named` replaced the name as a prefix only, so
  the header's two `fabro run` examples with each workflow's own name plus the same suffix
  (`small-old` in `small`, `medium-old` in `medium`) passed, though none named its workflow.
  The name is now replaced only whole, with a space, a tab or the end of the line after it.
  Fixture case `renamed` covers it, and putting the prefix match back fails the self-test there.
- 2026-12-08: Codex review, third pass: four files with one other `plans_dir` (`docs/notes`)
  compared equal and passed, and so did a multiline string in `[run.inputs]` holding a line
  `plans_dir = "<own default>"` in each file, which `common` replaced like the key, though
  the strings differed. `defaults` now reads each file's `plans_dir` with `tomllib` (which
  `validate-workflows.sh` already uses) and fails a file whose value is not its workflow's or
  in which `common` replaced other than one line: two files with different defaults that
  compare equal, each with one replaced line, differ only there, so that line holds the
  default. Fixture cases `same`, `string` and `lost` cover it; dropping the value check, the
  count or making it "at least one" each fails the self-test.
- 2026-12-08: Claude review, third pass: a description copied from another workflow passed
  (the gap recorded above, and set aside in the second pass), and so did four files with no
  description at all, since `common` replaces any description and leaves a missing one
  alike. `described` now fails a file whose second line is that of a file before it. Fixture
  cases `described` and `undescribed` cover it; a `described` that never fails, or that also
  compares a file with itself and those after it, fails the self-test. Fixture case `whole`
  covers the end of the line and the tab after the name, which `renamed` did not: dropping
  either from `named` now fails the self-test there. `findings.md` and the plan's errors
  table no longer say the space after the name was dropped.
- 2026-12-08: Codex review, fourth pass: `small` with the placeholder `common` writes for the
  name (`<the name of the workflow>`) in its title or an example passed, since `common` left
  it as it was and it compared equal to the others' replaced line. `placeheld` now fails a
  file that has any of the test's placeholders. Two false failures went too: the name was
  replaced in every `fabro run` of the header, so a third example the same in every file
  failed in the workflow it named (now only the header's first `fabro run` without a
  repository and its first with `fideus-labs/fidfab:` are the examples), and `plans_dir` was
  recognised only in double quotes, so single quotes in all four files failed (now either,
  and the quotes are compared). Fixture cases `placeholder`, `written`, `third` and `quoted`
  cover them; eleven mutations of the new rules each fail the self-test.
- 2026-12-08: Claude review, fourth pass: no findings. Its notes named three rules of
  `common` that had a second rule behind them, so removing one alone left the self-test green:
  `!body` (the header's example is counted first), `NR == 1` in the title, and the closing
  `\]` of `[run.inputs]` (`defaults` fails a `plans_dir` in `[run.inputs.x]`). Now each has
  a fixture. `own` drops the header's local example, so only `!body` keeps its `fabro run`
  from counting as the example. New case `retitled` has the title again below the header,
  and new case `nested` has a `plans_dir` in `[run.inputs.extra]`. Removing any of the three
  rules now fails the self-test, in its own case alone.
- 2026-12-08: CodeRabbit review, fourth pass: one minor finding. A failed `python3` (missing,
  older than 3.11 without `tomllib`, or a file it cannot parse) left `defaults` with an empty
  value, reported as a wrong `plans_dir`. Now such a file fails with its own line ("python3
  could not read it with tomllib"), after Python's error on stderr. New fixture case `broken`
  (invalid TOML in `small`); restoring the old `|| true` fails the self-test.
- 2026-12-08: Codex review, fifth pass: two false failures. A blank line ended the header, so
  the same blank line before the examples in all four files left the examples' names
  unreplaced, and three files failed. The header now runs to the first line that is neither a
  comment nor blank. A line in a multiline string that read like a workflow's default was
  replaced too, so the same multiline string in all four files failed in the three that are
  not `large`. Pass 3 had left that failure on record, since teaching awk TOML's strings was
  the only fix in view. Now `own_line` asks `tomllib` instead. Of the lines that read like
  the default, it names the one whose value, with the mark in its place, `tomllib` then reads
  as `run.inputs.plans_dir`, and `common` replaces only that line. awk no longer tracks
  `[run.inputs]`. A multiline string is compared verbatim. Fixture cases `spaced` and
  `verbatim` cover the two failures. `string` (each workflow's default copied into a
  multiline string) now fails in the comparison rather than in `defaults`. That left the count
  in `defaults` without a fixture, so new case `spelled` (the default under a quoted key)
  covers it, and the claim that such a key differs. Nine mutations of the new rules, the
  count dropped included, each fail the self-test.
- 2026-12-08: Claude review, fifth pass: one minor finding. `own_line`, new in this pass, runs
  Python before `defaults` and discards its errors, so without a `python3` that has `tomllib`
  (none, or one older than 3.11) the test failed in its first self-test, with the fixture
  matrix and no word of Python. The fourth-pass entry above holds since then only for a file
  `tomllib` cannot parse. Now `has_tomllib` runs before the fixtures and ends the test with
  "needs python3 with tomllib (Python 3.11 or later)" after Python's error. Its self-test puts
  a `python3` that fails first on `PATH`; making the function pass it, or changing its line,
  fails that self-test.
- 2026-12-08: Deferred from the loop's last pass, then done: four files that name the same
  wrong workflow in the title and the examples (`# fidfab \`nonexistent\`` in every file)
  compared equal, since `common` replaces only the workflow's own name. That is a uniform
  mistake, not drift, but nothing else caught it. New `titled`, beside `defaults`: `common`
  must replace the name three times in each file, in the title and the first local and remote
  examples. New fixture case `nonexistent` (the comparison passes it, `titled` fails all four),
  and `titled`'s self-test runs over `title`, `example`, `remote`, `renamed` and `own` too.
  Making `titled` always pass fails that self-test; the same wrong title in the four real files
  fails the test.
