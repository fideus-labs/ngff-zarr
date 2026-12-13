Read the roadmap documents under `{{ inputs.plans_dir }}/<slug>/`, where `<slug>` is
`FIDFAB_PLAN_SLUG` from `.fidfab/run.env` (the record of this run), else from your shell. With
neither, use the one directory under `{{ inputs.plans_dir }}/` only when there is exactly one; if
there are several, do not pick one: begin `.fidfab/reviews/roadmap-critique.md` with the line
`Roadmap critique skipped: the roadmap of this task could not be identified.` (first, before any
other line a prompt asks for), list the directories you found, and stop. The PR then reports the
critique as skipped. Once you know the directory, write its path, alone on one line, to
`.fidfab/reviews/roadmap-dir`: the address stage revises that one. Read also
the relevant parts of the code base (use `ccc` for semantic search). Critique the roadmap as a
senior research software engineer would:

- Are the work items correctly sequenced and are the dependencies real?
- Are implementation plans concrete enough to execute without re-deriving the design?
- Are acceptance criteria observable and testable? Are reproducibility and
  verification covered?
- What is missing, over-scoped, or technically risky? Which assumptions in
  `research.md` deserve a citation or an experiment?

Write your critique as a markdown findings list to `.fidfab/reviews/roadmap-critique.md`
with `[gap]`, `[risk]`, `[sequence]`, `[criteria]`, `[nit]` prefixes and references to the
specific documents and sections. Do not modify the roadmap files.
