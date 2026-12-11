# Findings

- The four `workflow.toml` files are 122 lines each. Against `small`, each of the others
  differs in four comment lines of the header, not three: the title (`# fidfab `<name>``), the
  description on line 2, and the two `fabro run` examples on lines 7 and 8, which name the
  workflow. `large` also has `plans_dir = "docs/roadmap"` where the others have
  `"docs/plans"` (`docs/workflows.md` documents that default). Nothing else differs
  (`diff`, 2026-12-08).
- The description on line 2 stands nowhere else in the repository, so there is nothing to
  hold its text against. But it is the workflow's own, so no two files may share it: that
  catches a description copied from another workflow (a new workflow copied from `small` with
  only its name changed), and files that all have none, which compare equal.
- What checks the files today: `tests/validate-workflows.sh` (the two `fidfab-state save`
  hooks and `exclude_globs`, with `tomllib`), `tests/test-logical-commits.sh` (the
  `run_complete` trim hook) and `tests/test-effort-levels.sh` (`reasoning_effort`). The model,
  the inputs, the environment, the credentials and the permissions table are unchecked.
- A workflow's name also occurs where it is not the name: `reasoning_effort = "medium"` in
  every file. Only the title and the `fabro run` examples may have the name replaced.
- A run cannot push a change under `.github/workflows/` (AGENTS.md), so the check has to run
  from a script CI already calls: `tests/validate-workflows.sh`, ahead of its
  `command -v fabro`, as the other offline tests do.
- The check compares each file with the first (`large`, by the glob's order). Drift in
  `large` therefore prints the same diff three times, once for each of the others.
- A name that only begins like the workflow's (`fabro run smaller`) needs a rule of its own.
  In one file it differs anyway, since the rest of the line stays. But each workflow's own
  name with the same suffix in every file (`small-old` in `small`) compares equal, so the name
  is replaced only whole, with a space, a tab or the end of the line after it.
- `fabro validate` warns that `[run.checkpoint]` and `[run.integrations]` are ignored by the
  standalone runner. The server honours both (AGENTS.md), so the permissions table is live
  where a run reads it, and nothing but this check holds it the same in the four files.
