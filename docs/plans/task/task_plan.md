# Task Plan: an OME-Zarr tutorial with lessons that run in the browser

## Goal

The documentation has a tutorial, "Working with OME-Zarr", whose lessons are MyST pages that
show their code, output and matplotlib figures, and each of which opens as a Jupyter notebook
on Pyodide (JupyterLite) and runs there from top to bottom. It updates, improves and extends
the 2023 tutorial at
<https://github.com/InsightSoftwareConsortium/GetYourBrainTogether/tree/main/HCK02_2023_Allen_Institute_Hybrid/Tutorials/WorkingWithOMEZarrNGFF>.

## Next Step

None inside the run: every phase is complete and every acceptance criterion is met, with its
evidence beside it below and in `progress.md`. What is left is for a person: apply
`docs/plans/task/workflows.patch` ("Hand-over: the CI workflow").

## Current Phase

Phase 8, complete

## Review of 2026-12-17

The reviewer answered the three questions of the first plan. Where each answer landed:

| Answer | What the plan does with it |
|--------|----------------------------|
| "yes, write the lessons anew, credit the 2023 tutorial on the index page, and do use MIT SPDX" | Settled, no longer a question. The rule is in "Lesson conventions", the credit in Phase 5 (`index.md`), and three acceptance criteria check it: the SPDX lines, the credit, and that nothing was copied. |
| "the first" (question 2) | Settled: the lessons run when the docs are built, and no executed notebook is committed. The answer reads "the first 2."; see "Open questions", 1, for how it was read. |
| "create a patch to apply manually to update the ci workflow" | New Phase 7 and the "Hand-over" section: a workflow that builds the docs and runs the browser check, delivered as `workflows.patch` beside this file. A CI job for the docs moved from "not in scope" to "in scope". The evidence for how the patch is made is in `findings.md`. |

Nothing in the feedback is contested.

## Context

What the research found; the evidence is in `findings.md`.

- The docs are Sphinx with `myst-parser` and furo, built by Read the Docs from the `docs`
  extra of `py/pyproject.toml`. No page runs code today and no CI job builds the docs.
- The upstream tutorial is four notebooks (structure, storage backends, reading,
  visualization) written against zarr-python 2 store classes that no longer exist, OME-Zarr 0.4
  only, and itkwidgets for display. None of it runs on current libraries or on Pyodide.
- Its data is still there and a browser may read it (`Access-Control-Allow-Origin: *`): the
  AIND SmartSPIM mouse brain (0.4, Zarr v2, 636 GB at full resolution) and the DANDI 000243
  brainstem MRI, which has since become an OME-Zarr 0.6 store on sharded Zarr v3.
- A spike in a real browser (headless Chromium, JupyterLite with the 0.8.8 Pyodide kernel,
  Pyodide 314.0.8) showed that ngff-zarr 0.55.0 installs and that reads of both stores,
  matplotlib, the itkwasm downsampling and writes to a directory, an `.ozx` and a sharded store
  all work there.
- It also found a defect that stops "Run All" at the first `from_ome_zarr`: dask asks the
  Pyodide array adapter for a zero-size block, zarrita rejects it, ngff-zarr recovers, but
  Pyodide reports the rejection through `sys.excepthook` and the notebook kernel marks the cell
  as failed. Answering a zero-size selection in Python removes it. The Node harness reproduces
  it: 3 hook calls before the change, 0 after.
- One MyST-NB Markdown file per lesson can be both the page (myst-nb runs it at build time) and
  the notebook (`jupyterlite-sphinx` converts it for JupyterLite). Tried on a copy of `docs/`:
  22 s to build, no new warning, and the notebook ran to the end in the browser once the site
  carried a wheel with the fix.
- A run's token may not push a change under `.github/workflows/`, and Fabro pushes at every
  checkpoint. The repository's rule (`docs/development.md`, "Run a workflow") is that such a
  change is handed over as a patch in the plan directory, for a person to apply. A trial on
  2026-12-17 showed that a patch which only adds a workflow file applies with `git apply` and
  passes every prek hook untouched, and that a patch which edits an existing workflow is
  rewritten by the `trailing-whitespace` hook.

## Scope

In scope: the fix in `py/ngff_zarr/_js_zarr.py` with its tests; the docs build changes; five
lessons and an index page under `docs/tutorial/`; a script that runs the lessons in a browser;
a CI workflow that builds the docs and runs that script, as a patch for a person to apply; the
contributor documentation that describes all this.

Not in scope: moving the pinned Sphinx, myst-parser or furo lines; replacing `to_ngff_zarr`
with `to_ome_zarr` in the existing pages; any edit in place under `.github/workflows/` (a run
cannot push one); the second zarrita instance a browser loads (`findings.md`), which deserves
an issue of its own; interactive widgets.

Size: this fits one focused session because the spike already settled the build mechanics.
The lessons are the bulk of the work; the patch is one new file of about fifty lines. If the
session runs short, lesson 5 (creating) is the part to split off: lessons 1 to 4 cover
everything the upstream tutorial did, and lesson 5 can follow in a second pull request without
touching the build or the workflow.

## Phases

### Phase 1: Research and plan

- [x] Read the upstream notebooks, exercises and README
- [x] Map the docs build, the Pyodide support and the tests that cover it
- [x] Probe the sample data and the extensions' versions
- [x] Run ngff-zarr in JupyterLite in a browser; find and trace the zero-size read defect
- [x] Build a copy of the docs with myst-nb and jupyterlite-sphinx and one lesson
- [x] Write `findings.md`, this plan and `progress.md`
- [x] Revise the plan after the review of 2026-12-17; try the patch mechanics in a scratch
      clone
- **Status:** complete

### Phase 2: Fix the zero-size read on Pyodide

The tutorial cannot run without this, so it comes first, test first.

- [x] In `py/test/pyodide/test_pyodide.py`, around a store the script has already written:
      record calls of `sys.excepthook`, open the store with `from_ome_zarr` by path and by URL,
      compute a level, read `open_array(...)[0:0, ...]`, yield to the event loop
      (`await asyncio.sleep(...)`), then assert that the hook was never called and that the
      empty read returned an array of the selection's shape and the array's dtype. Restore the
      hook afterwards.
- [x] Build the wheel (`python -m pip wheel py/ -w py/dist --no-deps` from the repository
      root), run `cd py/test/pyodide && npm ci && node run.mjs`, and see the new check fail on
      the unchanged code. Record the output in `progress.md`.
- [x] In `py/test/test_js_zarr.py`, a native test with a `JsArrayAdapter` whose JavaScript side
      fails when called: a selection that is empty along any axis returns an empty array of
      the right shape and dtype (an integer index still drops its axis), and `to_dask()` makes
      no JavaScript call.
- [x] In `JsArrayAdapter._fetch`, return `np.empty(shape, dtype=self.dtype)` for a selection
      with a zero-length axis before anything is sent to JavaScript, with a comment that says
      why (dask's probe, and how Pyodide reports a rejected promise).
- [x] Green: `pixi run --as-is -e test pytest test/test_js_zarr.py` from `py/`; rebuild the
      wheel; `node run.mjs` and `NGFF_ZARR_POOL=1 node run.mjs`.
- **Status:** complete

### Phase 3: Docs build with MyST-NB, JupyterLite and the checkout's wheel

Prove the pipeline on one short lesson before the lessons are written.

- [x] `py/pyproject.toml`, `docs` extra: add `myst-nb>=1.4,<2`,
      `jupyterlite-sphinx[markdown]>=0.23,<0.24`, `jupyterlite-pyodide-kernel>=0.8.8,<0.9`
      (this pin is what selects Pyodide 314.0.8), `ipykernel`, `matplotlib`, and
      `ngff-zarr[remote,validate]` for the build-time run.
- [x] Same file, pixi: the `docs` environment gets the default feature (ngff-zarr itself,
      editable) and a solve group of its own, so that `test` and `lint` resolve as before; the
      `docs` feature gets `pip` (conda), which the wheel build needs. Update `py/pixi.lock`
      (`pixi install -e docs`) and check that the lock's package lists for `test` and `lint`
      are unchanged. The lock must hold the `docs` environment: the CI job of Phase 7 installs
      it with `frozen: true`.
- [x] `docs/requirements.txt`: the new names.
- [x] `docs/conf.py`:
  - `"myst_nb"` in place of `"myst_parser"`, and `"jupyterlite_sphinx"`;
  - `nb_execution_mode = "cache"` (amended from `"auto"` while implementing, see "Amendments
    while implementing"), `nb_execution_cache_path` named after a digest of `py/ngff_zarr`
    (added in review, so that a change to the package runs the lessons again),
    `nb_execution_in_temp = True` (added), `nb_execution_timeout = 300`,
    `nb_execution_raise_on_error = True`, `nb_execution_show_tb = True`,
    `nb_merge_streams = True`, `nb_kernel_rgx_aliases = {"python": "python3"}`;
  - `jupyterlite_bind_ipynb_suffix = False`, `strip_tagged_cells = True`,
    `jupyterlite_content_dir = "_build/jupyterlite_contents"`;
  - `ogp_social_cards = {"enable": False}`, so that matplotlib in the environment does not
    switch on social cards the site has never had;
  - (added) an `env-get-outdated` handler that returns the lessons whose notebook is not
    staged, so that jupyterlite-sphinx stages them again at every build;
  - a `setup(app)` with a `builder-inited` handler that, for an HTML builder, builds the wheel
    of `../py` into a directory under `app.doctreedir`
    (`sys.executable -m pip wheel --no-deps`) and sets
    `jupyterlite_build_command_options = {"piplite-wheels": <that wheel>}`. A failed wheel
    build fails the docs build with pip's output.
- [x] `docs/.gitignore`: `.jupyterlite.doit.db`.
- [x] `docs/tutorial/reading.md` as a first, short lesson in the conventions below, and
      `docs/tutorial/index.md` with a `toctree`; `docs/index.md` lists `tutorial/index.md`
      after the quick start.
- [x] `scripts/docs/check_tutorial.mjs`: serves `docs/_build/html`, and for every
      `lite/files/tutorial/*.ipynb` opens `lite/notebooks/index.html?path=...` in Chromium,
      chooses Run > Run All Cells, waits until no cell is queued or running, reads the
      notebook back through File > Download (amended: the page only holds the cells near the
      viewport), and fails with the cell's text and output when a dialog is open, a code cell
      has no execution count, an output is an error, the lesson shows no image, or the
      ngff-zarr wheel was not requested from the site itself. It exits non-zero when any lesson fails and prints one
      line per lesson either way, so that a CI log says which lesson and which cell.
      Playwright comes from `ts/node_modules` (`createRequire`), installed by
      `cd ts && pixi run --as-is install` (the sandbox has the browsers but not
      `ts/node_modules`); no new dependency. Options for one lesson and for the time limit
      (default five minutes a lesson).
- [x] `cd py && pixi run --as-is -e docs build-docs`, then
      `node scripts/docs/check_tutorial.mjs`: both pass for the one lesson.
- [x] See both checks fail, on temporary edits of the lesson that are reverted afterwards:
      a cell with `raise RuntimeError(...)` makes `build-docs` exit non-zero; a cell that
      raises only when `sys.platform == "emscripten"` passes the build and makes
      `check_tutorial.mjs` exit non-zero with the lesson's name and the cell's text. Record
      both outputs in `progress.md`. A CI job is only worth its minutes if it can go red.
- **Status:** complete

### Phase 4: Lessons 1 to 3 (structure, storage backends, reading)

Each lesson: learning objectives at the top, short sections of prose then code then output,
two exercises with solutions, and a closing "what you learned". Outline:

- [x] `structure.md`, the structure of an OME-Zarr. Make a small image, write it
      (`to_multiscales`, `to_ome_zarr`, OME-Zarr 0.5) and walk what is on disk: the file tree,
      the root `zarr.json` (`ome.multiscales`: axes, datasets, coordinate transformations), an
      array's `zarr.json` (shape, chunk grid, codecs), the size of a chunk file against its
      raw bytes. The same image as 0.4, and which Zarr v2 file holds what. Then the metadata of
      a real store, the AIND mouse brain. Figures: the pyramid levels side by side over the
      same physical extent; the chunk grid drawn over level 0. Exercises: validate a store
      (`validate=True`), break its metadata and read the message, with a link to the OME-NGFF
      validator for the remote store; write with no compression, gzip, zstd and blosc and
      chart the bytes on disk.
- [x] `storage.md`, storage backends. A store maps string keys to bytes: load a written store
      into a `dict`, look at keys and values, and open the `dict` with `from_ome_zarr`. A
      directory, an `.ozx` single file (RFC-9), a sharded store, and the same interface over
      HTTPS on S3. What ngff-zarr writes to and what it does not (URLs, mappings), and what
      differs on Pyodide. Figures: bytes by kind of key (metadata, chunks per level); files
      and bytes for directory, sharded and `.ozx`. Exercises: count the keys of a larger image
      and say why a directory of small files strains a filesystem; choose a layout for sharing
      one file and for writing in parallel, and count the files of each.
- [x] `reading.md`, reading OME-Zarr data (replaces the stub). Open 636 GB in a few seconds;
      `nbytes` and shape per level; the dask array; one slice of the coarsest level; the same
      physical region at three levels; physical coordinates to indices with `scale` and
      `translation`; how many chunks a request touches. Figures: bytes per level on a log
      axis; the slice with axes in micrometers; the three-level zoom. Exercises: the bytes of
      all coarser levels relative to level 0; a reslice across z with a step, and the number
      of chunks it had to fetch.
- [x] After each lesson: build the docs, read the page, run the browser check for that lesson.
- **Status:** complete

### Phase 5: Lessons 4 and 5 and the tutorial index

- [x] `visualization.md`, visualizing OME-Zarr with matplotlib (in place of the upstream's
      itkwidgets notebook). The DANDI brainstem MRI: choose the level that fits the figure,
      three orthogonal slices with axes in millimeters and equal aspect, a histogram and a
      percentile window, a maximum intensity projection, a crop at a finer level. The AIND
      light-sheet slice in its channel colour from the `omero` metadata. A page-only note on
      web viewers for interactive 3D (the validator's viewer links, neuroglancer), since
      matplotlib draws 2D. Exercises: one region at three levels with a scale bar; another
      projection or window.
- [x] `creating.md`, creating a multiscale OME-Zarr (new). An array becomes an `NgffImage`
      (dims, scale, translation, units), then a pyramid (scale factors, per-axis factors), then
      a store (version, chunks, shards). Downsampling methods on an intensity image and on a
      label image, where Gaussian smoothing invents labels and `ITKWASM_LABEL_IMAGE` does not.
      Round trip and validation. Figures: the methods side by side; the label image under
      each method with the count of distinct values. Exercises: anisotropic scale factors for
      thick slices; chunk size against the number of files.
- [x] `index.md`: what the tutorial covers and for whom, the learning outcomes, the lessons,
      how to run a lesson in the browser (which browsers: Chrome and Edge 137+, Firefox 153+,
      Safari 27+; what the page downloads and from where: PyPI, jsDelivr, esm.sh, the two S3
      buckets), how to run it locally (the pip line, jupytext), credits for the two datasets,
      background and references brought up to date, and a "Credits" section for the 2023
      tutorial: its title ("Working with OME-Zarr NGFF"), the event (Get Your Brain Together,
      HCK02, 2023, Allen Institute), its instructor, the link, its licences (code Apache-2.0,
      text CC BY 4.0), and one sentence saying that these lessons follow its outline and were
      written anew for the current libraries.
- [x] After each lesson: build, read the page, run the browser check for that lesson.
- **Status:** complete

### Phase 6: Contributor documentation and cross-links

- [x] `docs/development.md`: building the docs now runs the lessons (needs network; how to
      build without running them, `-D nb_execution_mode=off`), builds a JupyterLite site with
      the checkout's wheel, and how to run `scripts/docs/check_tutorial.mjs`; the lesson
      conventions in a few lines. It says how to run the two checks, not that CI runs them:
      that becomes true only when the patch of Phase 7 is applied ("Hand-over").
- [x] `AGENTS.md`: the same in short, beside the build commands, as that file asks.
- [x] `docs/pyodide.md`: link to the tutorial as a live example, and bring "Downsampling in a
      browser" up to what was observed (the itkwasm pipelines ran in Chromium in JupyterLite;
      the two switches stay as the fallback).
- [x] `docs/index.md`: a feature line for the tutorial.
- **Status:** complete

### Phase 7: The CI workflow, as a patch for a person to apply

After Phases 2 to 6 are committed, so that a scratch checkout of the branch holds all of it.
The workspace's own `.github/` is never written to.

- [x] In a scratch clone of the branch outside the workspace
      (`git clone --no-hardlinks /workspace <scratch>`), write `.github/workflows/docs.yml`,
      a workflow named `Docs`, modelled on `fabro.yml`:
  - a header comment: what the job proves (the docs build, with every lesson run on CPython,
    and every lesson run again in Chromium on Pyodide) and what it reaches over the network
    (PyPI, jsDelivr, esm.sh, the two S3 buckets);
  - triggers: `push` to `main` and `pull_request`, both limited with `paths` to `docs/**`,
    `py/**`, `scripts/docs/**`, `ts/package-lock.json` (the Playwright the check borrows) and
    the workflow file itself; and `workflow_dispatch`;
  - `permissions: contents: read`, and a `concurrency` group that cancels a superseded run;
  - one job on `ubuntu-24.04` with `timeout-minutes: 30`, whose steps are: checkout with
    `persist-credentials: false`; `setup-pixi` with `manifest-path: ./py/pyproject.toml`,
    `environments: docs` and `frozen: true`; `setup-node` 24 with the npm cache keyed on
    `ts/package-lock.json`; `npm ci` in `ts/`; `npx playwright install --with-deps chromium`
    in `ts/`; `pixi run --frozen -e docs build-docs` in `py/`;
    `node scripts/docs/check_tutorial.mjs`;
  - no action and no version the repository's workflows do not already use: each `uses:`
    reference and the `pixi-version` are copied from an existing workflow.
- [x] Make the patch there: `git add -N .github/workflows/docs.yml`, then
      `git diff -- .github/workflows/ > /workspace/docs/plans/$FIDFAB_PLAN_SLUG/workflows.patch`.
      It adds one file, so it has no context lines: nothing for a hook to rewrite, and
      nothing that stops applying when another workflow changes.
- [x] In a second scratch clone, apply the patch (`git apply`) and check the result:
  - `prek run --files .github/workflows/docs.yml` (the `lint` environment's `prek`) passes
    and modifies nothing; this is where `check-yaml` sees the workflow, as it will in CI once
    the patch is applied;
  - each `uses:` reference and the `pixi-version` occur in a workflow that `main` has
    (`grep -F`);
  - the job's `run:` steps, read out of the file with a few lines of Python (not retyped),
    run in order under `bash -e`, each in its `working-directory`, from the clean clone: the
    `docs` environment is installed from the lock, the docs build, the browser check runs the
    five lessons. Record the output, the time each step took, and where the sandbox differs
    from the runner (Node 26 for 24; the browsers are already in the image, so
    `--with-deps` is left off; the three `setup` actions do not run).
- [x] In the workspace: `git status --short -- .github` prints nothing;
      `git apply --check docs/plans/$FIDFAB_PLAN_SLUG/workflows.patch` exits 0;
      `pixi run --as-is lint` leaves the patch as it is.
- [x] Bring the "Hand-over" section below up to the final patch, and say in `progress.md`
      what was and was not shown. Remove the scratch clones.
- **Status:** complete

### Phase 8: Verification

- [x] A clean docs build: `rm -rf docs/_build docs/apidocs`, then
      `cd py && pixi run --as-is -e docs build-docs`. No warning beyond the one `main` has
      (`rfc5.md:76`, `myst.xref_missing`).
- [x] The build Read the Docs will do: a Python 3.11 virtual environment with pip,
      `pip install "./py[docs]"`, `python -m sphinx -T -b html docs <out>`.
- [x] `node scripts/docs/check_tutorial.mjs` over all five lessons.
- [x] `cd py && pixi run --as-is test` and `pixi run --as-is lint` until it changes nothing;
      the Pyodide harness, with and without `NGFF_ZARR_POOL=1`. (The suite ran as
      `pixi run --as-is -e test test`: without an environment the task is ambiguous.)
- [x] The patch against the final head: `git apply --check`, and `fidfab-diff --names` lists
      no path under `.github/workflows/`. If `check_tutorial.mjs`, the `build-docs` task or
      the lock changed after Phase 7, run the job's steps again.
- [x] Written anew: fetch the upstream notebooks, exercises and README into a scratch
      directory of their own (data, never executed) and list every line of code of 30 or more
      characters and every sentence of 60 or more characters that also occurs in
      `docs/tutorial/`. Expected: nothing but the two datasets' URLs.
- [x] The acceptance criteria below, one by one, with the command and its result in
      `progress.md`. `git status` shows no build output.
- **Status:** complete

## Lesson conventions

- The lessons are written anew for the current API: the upstream tutorial gives the outline
  (structure, storage backends, reading, visualization) and the two datasets, and no sentence,
  code cell or figure is copied from it. That is what lets the files carry the repository's
  licence.
- One file per lesson, `docs/tutorial/<name>.md`, in MyST-NB format: front matter with
  `file_format: mystnb` and
  `kernelspec: {name: python, display_name: Python (Pyodide), language: python}` (the
  language was added while implementing: without it a build that does not run the lessons
  has no lexer for their cells and warns once per cell), then
  the two SPDX lines every page of the docs has
  (`<!-- SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC -->`,
  `<!-- SPDX-License-Identifier: MIT -->`) as HTML comments directly under the front matter,
  where they also travel into the notebook a reader opens. If jupytext or myst-nb trips on
  that, they become YAML comments inside the front matter. `index.md` is a plain page and
  starts with the two lines, as the other pages do.
- The first code cell, tagged `remove-cell`, installs on Pyodide only (`findings.md` has the
  form): `piplite.install` of `ngff-zarr`, `matplotlib` and, where the lesson validates,
  `jsonschema`. No `%pip` and no shell magics anywhere: the docs build would run them.
- The button (```` ```{notebooklite} <name>.md ```` with `:new_tab: True`) and anything in
  MyST-only syntax (admonitions, cross-references) go in Markdown cells tagged
  `jupyterlite_sphinx_strip`. Everything else is CommonMark that JupyterLab renders: headings,
  lists, tables, links with full URLs.
- The same code runs on CPython and on Pyodide, with no branch on the platform outside the
  install cell. Writes go to a directory from `tempfile.mkdtemp()` (amended from "a relative
  path in the working directory": in JupyterLite that is the contents manager's drive, see
  "Amendments while implementing").
- `from_ome_zarr` and `to_ome_zarr`, never the historical names. matplotlib only.
- Each lesson stands alone: it makes or opens its own data. Synthetic data comes from numpy
  with a fixed seed. Remote reads stay at the coarse levels, a few megabytes per lesson, so
  that a lesson runs in well under two minutes in a browser and in the docs build.
- Figures: axes in physical units with labels, `cmap="gray"` for intensity, a colorbar where
  the values matter, modest `figsize`. Load the `dataviz` skill before writing the first one.
- An exercise is a question, then its solution as a code cell that runs at build time and is
  collapsed on the page (`hide-cell`) and in JupyterLab (`jupyter: {source_hidden: true}`).
  If JupyterLite does not collapse it, a `<details>` block instead. (It does: Notebook 7
  shows the first line of the cell and opens it on a click.)
- Code cells are in ruff's format at the repository's 88 columns (added while implementing:
  the `ruff-format` hook formats Python blocks in Markdown and leaves `{code-cell}` blocks
  alone, so nothing enforces it).

## Amendments while implementing

What the implementation found wrong in the plan above, and what replaced it. The evidence is
in `findings.md` ("Found while implementing") and the account in `progress.md`.

| The plan said | What is done instead | Why |
|---------------|----------------------|-----|
| `nb_execution_mode = "auto"` | `"cache"`, with an `env-get-outdated` handler in `conf.py` that has the lessons read again at every build | jupyterlite-sphinx 0.23 empties its staging directory when a build starts, so the second build of a tree published no notebook. Reading the lessons again restages them; with `"auto"` that would also run them against S3 at every build. A clean build runs every lesson either way. |
| Lessons write to a relative path in the working directory | They write to a `tempfile` directory, and the build runs them with `nb_execution_in_temp = True` | In JupyterLite the working directory is a drive behind the contents API: one small store made 30 requests answered 404 to the docs host and stayed in the reader's IndexedDB. |
| The check reads prompts and outputs from the page | It reads the notebook that File > Download gives | Notebook 7 keeps only the cells near the viewport in the page. |
| Exercise: no compression, gzip, zstd and blosc | No compression, zstd, and blosc with lz4 and with zstd | ngff-zarr does not write gzip on Pyodide (the codec workers do not encode it). `docs/pyodide.md` now says so. |
| The harness yields with `await asyncio.sleep(...)` | `run_sync(asyncio.sleep(0.1))` | The script is a `.py` file that ruff checks, and the rest of it blocks the same way. |
| `kernelspec: {name: python, display_name: Python (Pyodide)}` | The same with `language: python` | A build with `-D nb_execution_mode=off`, which `docs/development.md` offers, had no lexer for the cells and gave one warning per cell. |
| `cd py && pixi run --as-is test` | `cd py && pixi run --as-is -e test test` | Five environments provide the task `test`, and pixi does not choose in a shell that is not interactive. |
| The written-anew comparison lists sentences of 60 and code lines of 30 characters | It ran twice: on exact sentences of 30 and code lines of 20 characters, and by substring at the plan's thresholds | The stricter run costs nothing and finds nothing either. |

## Hand-over: the CI workflow

The run cannot push a workflow file, so the branch carries the change as
`docs/plans/task/workflows.patch` (beside this file). It adds one file,
`.github/workflows/docs.yml`, and touches nothing else. A person whose credential has the
`workflow` scope applies it, on the pull request's branch or on `main` after the merge:

```shell
git apply docs/plans/task/workflows.patch
git add .github/workflows/docs.yml
git commit -m "ci: build the docs and run the tutorial in a browser"
git push
```

- On the pull request's branch the push itself starts the job, because the workflow file is
  in its own path filter. On `main`, `workflow_dispatch` starts it by hand.
- It also runs every Monday at 06:00 UTC: the notebooks install unpinned packages from PyPI
  and read S3 when they run, so a lesson can break while the repository stays the same.
- That first run is the first time the job runs on an Actions runner. What the run showed
  instead is in `progress.md` (Phase 7): in a clean clone with the patch applied, the job's
  four `run:` steps, read out of the workflow file, all exit 0 (the docs build in 63 s, the
  five lessons in Chromium in 88 s). What it could not show: the three `setup` actions,
  `playwright install --with-deps` on `ubuntu-24.04`, and Node 24 (the sandbox has Node 26;
  the check uses nothing newer than Node 20).
- The job pins pixi v0.70.2, as `python-pixi.yml` does, and this run wrote `py/pixi.lock`
  with pixi 0.86.0 (lock format 7, as before). The `Python Pixi` workflow reads the same
  lock with `frozen: true` on the pull request, before anyone applies the patch: if it is
  green, v0.70.2 reads the lock.
- The job takes the lessons' network with it (PyPI, jsDelivr, esm.sh, two S3 buckets). Its
  header comment says so, and says to run it again when a failure names one of those and
  no cell of a lesson.
- Until the patch is applied, nothing in CI builds the docs or runs the lessons; Read the Docs
  still builds them and fails on a lesson that raises.
- `docs/development.md` says how to run the two checks and does not yet say that CI runs
  them. The commit that applies the patch can add that sentence to the "Testing" list, beside
  the one for the `pyodide` job: "the `Docs` workflow builds the documentation and runs the
  tutorial's lessons in Chromium".
- Once applied, the patch is a record of the run; nothing reads it.

That the patch is applied is not an acceptance criterion of this run: it is outside a run's
reach.

## Acceptance criteria

- [x] `cd py && pixi run --as-is -e docs build-docs` exits 0 from a clean tree with no Sphinx
      warning that `main` does not have, and writes `docs/_build/html/tutorial/index.html` and
      a page for each of `structure`, `storage`, `reading`, `visualization` and `creating`.
      Met: after `rm -rf docs/_build docs/apidocs`, exit 0 in 60 s, `build succeeded, 1
      warning.` (`rfc5.md:76`, the one `main` has); the six pages exist (`progress.md`, Phase
      8, "Clean build" and "The built site").

- [x] `docs/index.md` lists the tutorial, and the built navigation shows it with its five
      lessons.
      Met: the built front page links `tutorial/index.html` and its navigation has the five
      lessons as `toctree-l2` entries (Phase 8, "The built site").

- [x] Every lesson page shows the output of its code, including at least two matplotlib
      figures, and no traceback: the build runs each lesson and stops on an error
      (`nb_execution_raise_on_error`).
      Met: 3, 2, 4, 8 and 4 figures on the pages of structure, storage, reading, visualization
      and creating, no `Traceback` on any (Phase 8, "The built site");
      `nb_execution_raise_on_error = True` in `docs/conf.py`, and Phase 3 shows the build
      failing on a cell that raises.

- [x] Every lesson page has a button that opens
      `lite/notebooks/index.html?path=tutorial/<name>.ipynb`, and the build writes that
      notebook to `docs/_build/html/lite/files/tutorial/`, without the page-only cells.
      Met: each page holds `notebooks/index.html?path=tutorial/<name>.ipynb`, and each
      notebook in `lite/files/tutorial/` has no `notebooklite` or admonition cell and no strip
      tag left (Phase 8, "The built site").

- [x] `docs/_build/html/lite/pypi/` holds an ngff-zarr wheel built from the checkout.
      Met: `ngff_zarr-0.55.0-py3-none-any.whl`, whose `_js_zarr.py` holds this branch's fix
      (Phase 8, "The built site"); the browser check also fails when the wheel served is not
      the site's own.

- [x] `node scripts/docs/check_tutorial.mjs` exits 0: in Chromium, each of the five notebooks
      starts on the Pyodide kernel with no dialog, "Run All Cells" gives every code cell an
      execution count, no output holds a traceback, each notebook shows at least one image,
      and ngff-zarr was installed from the site's own wheel.
      Met: exit 0, five lines `ok`, on the clean build, on the build of the clean clone (Phase
      7) and on the site built the Read the Docs way (Phase 8, "Browser check").

- [x] Both checks can fail, shown on temporary edits that are reverted: a cell that raises
      makes `build-docs` exit non-zero; a cell that raises on Pyodide only passes the build
      and makes `check_tutorial.mjs` exit non-zero, naming the lesson and the cell.
      Met: `progress.md`, Phase 3: `build-docs` exit 2 on a `raise` (`ExecutionError`); a
      raise on Pyodide only passes the build and gives `FAIL reading: raised ...
      RuntimeError`, with the cell, and exit 1.

- [x] The Pyodide harness (`node run.mjs`, and with `NGFF_ZARR_POOL=1`) passes with the new
      check, and `progress.md` shows the same check failing on the code before the fix.
      Met: `pyodide harness: OK` both ways on a wheel rebuilt from the head (Phase 8, "Pyodide
      harness"); the red run on the code before the fix is in Phase 2.

- [x] The new native test in `py/test/test_js_zarr.py` passes; `pixi run --as-is test` shows
      no failure that `main` does not have.
      Met: `2130 passed, 5 skipped` and exit 0 for `pixi run --as-is -e test test`,
      `test/test_js_zarr.py` all dots (Phase 8, "Test suite"); Phase 2 shows the new tests
      failing without the fix.

- [x] `pixi run --as-is lint` passes and modifies no file, `workflows.patch` included.
      Met: every hook `Passed` or `Skipped`, `git status --short` empty afterwards, the
      patch's SHA-256 unchanged (Phase 7 and Phase 8, "Lint").

- [x] In `docs/tutorial/`: no `itkwidgets`, `from_ngff_zarr`, `to_ngff_zarr`, `%pip` or `!pip`
      (`grep`); every lesson has learning objectives and two exercises with solutions.
      Met: the `grep` prints nothing; each lesson has one "Learning objectives", two numbered
      exercises and two "Show the solution" cells (Phase 8, "Greps").

- [x] MIT SPDX: `grep -L "SPDX-License-Identifier: MIT" docs/tutorial/*.md` and
      `grep -L "SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC" docs/tutorial/*.md`
      print nothing.
      Met: both `grep -L` commands print nothing (Phase 8, "Greps").

- [x] Credit: the built `tutorial/index.html` has a "Credits" section that links to the 2023
      tutorial's URL, names it, its event and its instructor, gives its licences, and says the
      lessons here were written anew; it also credits the two datasets.
      Met: link, name, event, instructor, licences, "written anew" and both dataset credits
      found in the built page (Phase 8, "The built site").

- [x] Written anew: the comparison of Phase 8 finds no line of code of 30 or more characters
      and no sentence of 60 or more characters shared with the upstream notebooks, exercises
      and README, the two datasets' URLs aside. Its output is in `progress.md`.
      Met: 0 sentences and 0 lines of code in common, by two comparisons against the 4
      notebooks, 6 solutions and the README fetched as data (Phase 8, "Written anew").

- [x] The tutorial covers the four upstream outcomes (structure, storage backends, reading,
      visualization) and adds Zarr v3 and OME-Zarr 0.5 metadata, sharding, `.ozx`, validation,
      a 0.6 store and creating a pyramid.
      Met: `structure.md` (Zarr v3 and 0.5 metadata, 0.4 beside it, validation), `storage.md`
      (dict, directory, shards, `.ozx`, HTTPS), `reading.md`, `visualization.md` (the 0.6
      store and its coordinate systems), `creating.md` (the pyramid); Phases 4 and 5.

- [x] A Python 3.11 environment made with `pip install "./py[docs]"` builds the docs with
      `python -m sphinx -T -b html`, as Read the Docs will.
      Met: Python 3.11.15, `python -m sphinx -T -b html` exit 0 in 61 s with the one warning
      of `main`, and the site it built passes the browser check (Phase 8, "The Read the Docs
      build").

- [x] `py/pixi.lock` is updated and holds the `docs` environment, and its package lists for
      the `test` and `lint` environments are what they were.
      Met: against the lock before the branch, `docs` changed (358 to 1217 entries) and
      `default`, `test`, `test-py311`, `test-py312`, `test-py313`, `test-zarr2`, `lint` and
      `data` are equal (Phase 8, "Lock").

- [x] `docs/development.md`, `AGENTS.md` and `docs/pyodide.md` say what changed: lessons run at
      build time, how to build without running them, the JupyterLite site and its wheel, the
      browser check. None of them says that CI runs the check.
      Met: Phase 6; a `grep` for CI, workflow or Actions beside the tutorial or the check in
      the three files prints nothing (Phase 8, "Greps").

- [x] The patch: `git apply --numstat docs/plans/task/workflows.patch` prints one line, for
      `.github/workflows/docs.yml`, and `git apply --check` exits 0 at the branch's head.
      Met: `71 0 .github/workflows/docs.yml`, and `git apply --check` exits 0 at the head
      (Phase 8, "The patch").

- [x] The branch changes no workflow file: `fidfab-diff --names | grep '^\.github/workflows/'`
      prints nothing, and `git status --short -- .github` prints nothing.
      Met: both commands print nothing (Phase 8, "The patch").

- [x] In a scratch clone of the head with the patch applied:
      `prek run --files .github/workflows/docs.yml` passes and modifies nothing; each `uses:`
      reference and the `pixi-version` of the file occur in a workflow `main` has; the file
      has `permissions: contents: read`, `persist-credentials: false` and a `timeout-minutes`.
      Met: Phase 7: the hooks pass and leave the file alone; the three `uses:` references and
      the `pixi-version` occur in workflows of `main`; lines 27, 28, 38 and 42 of the file
      hold the permissions, the timeout and `persist-credentials: false`.

- [x] In that clone, the job's `run:` steps, read out of the workflow file and run in order
      under `bash -e`, each in its `working-directory`, all exit 0; the last one is the
      browser check over the five lessons. `progress.md` has the output and lists where the
      sandbox differs from an Actions runner.
      Met: Phase 7 has the log: four steps, each exit 0, the last one five lessons `ok`; and
      the list of differences from a runner.

- [x] `git status` after a build shows nothing under `docs/` but the files this plan names.
      Met: `git status --short` is empty after the clean build and the browser check (Phase
      8), and in the clean clone it listed the applied workflow only (Phase 7).

## Risks

| Risk | What limits it |
|------|----------------|
| The docs build now needs the network: a lesson that cannot reach S3 fails the build, on Read the Docs too. Accepted by the reviewer (2026-12-17). | It fails loudly instead of publishing a traceback. Reads are small. `-D nb_execution_mode=off` builds without running. If it proves flaky, mirror the few chunks the lessons read. |
| Neither sample store is ours. DANDI's has already changed format once. | Lessons 1, 2 and 5 work on data they make themselves; the remote stores are in 3 and 4 and in one section each of 1 and 2. A change shows up as a failed build, not a wrong page. |
| The notebooks need a JSPI browser (Chrome and Edge 137+, Firefox 153+, Safari 27+). | The index page says so and gives the local route. The pages show every output without running anything. |
| At run time a notebook depends on PyPI, jsDelivr and esm.sh. | Inherent to ngff-zarr on Pyodide (`docs/pyodide.md`); ngff-zarr itself comes from the site. |
| Read the Docs cannot be run from the sandbox: Python 3.11, its pip, a 70 MB JupyterLite site per version. | The Python 3.11 build in Phase 8 covers all but the hosting. The first build of the pull request there is the real test. |
| Replacing `myst_parser` with `myst_nb` touches every page. | The spike built all existing pages with the same single warning; Phase 8 compares again. |
| `pixi.lock` churn, or a resolution that moves the `test` environment. | A solve group of its own for `docs`, and a check of the lock. |
| `ngff-zarr[all]` includes `docs`, so it grows by the Jupyter stack. | Accepted; `all` already installs Sphinx. Named in the pull request. |
| Only Chromium is checked. | Firefox and WebKit are in the sandbox; the script can take a browser name if time allows. |
| The itkwasm wrapper prints a deprecation warning on the first downsampling in a browser. | Harmless; filter that one message in the hidden install cell and report it upstream. |
| The workflow has never run on an Actions runner, and the sandbox has no `actionlint`. | `check-yaml` on the applied file, its `run:` steps run from a clean clone, actions and versions copied from workflows that run today, the structure of `fabro.yml`. The first run after the patch is applied is the real test, and the hand-over says so. |
| The patch is applied late or never: CI then neither builds the docs nor runs the lessons. | The hand-over is in this plan and goes into the pull request's description. Read the Docs builds the docs in the meantime. |
| A workflow file left in the workspace would go into the stage's checkpoint, and GitHub would refuse that push and every later one. | The file is only ever written in a scratch clone; `git status --short -- .github` is checked in Phases 7 and 8. |
| The CI job reaches servers that are not ours (S3, PyPI, jsDelivr, esm.sh) and can be red for a reason outside the pull request. | The path filter keeps it to pull requests that can change the tutorial; its log names the lesson and the cell; it is a required check only if a maintainer makes it one. |
| The patch goes stale: the workflow names a pixi task, a script and a lock file. | It is made after everything it names exists, and Phase 8 checks it against the final head. As a new file it cannot conflict with a change to another workflow. |

## Open questions for the reviewer

Each has a default the plan follows, so approval is enough.

1. Your answer to question 2 reads "the first 2." The plan takes it as "the first": the
   lessons run when the docs are built, Read the Docs depends on the two S3 buckets, and no
   executed notebook is committed. If the "2" after it meant something more, say what.
2. "Update the ci workflow": the repository has no single CI workflow, but one file per
   concern (`python.yml`, `python-pixi.yml`, `typescript.yml`, `mcp-ci.yml`, `prek.yml`,
   `fabro.yml`). The plan adds a new one, `docs.yml`, limited by `paths` to changes that can
   affect the tutorial. The alternative is a `docs` job in `python.yml` beside `pyodide`,
   which would run on every pull request, since a job cannot have a path filter of its own.
   Say so if you prefer that; the patch then edits a file instead of adding one.

## Decisions Made

| Decision | Rationale |
|----------|-----------|
| JupyterLite built into the site by `jupyterlite-sphinx`, Pyodide kernel 0.8.x | It is the maintained way to serve Jupyter on Pyodide from Sphinx, it reads MyST notebooks, and 0.8.8 ships Pyodide 314.0.8, the line the Node harness tests. 0.9.0 needs a jupyterlite-core that jupyterlite-sphinx 0.23 excludes. |
| One MyST-NB Markdown file per lesson, run by `myst-nb` at build time | "MyST docs" with Jupyter content is what MyST-NB is for. The page shows real output and figures, nothing is copied by hand, diffs stay text, and every clean docs build runs the code (an incremental build takes unchanged lessons from the cache, see "Amendments while implementing"). Confirmed by the reviewer over committed, executed notebooks (2026-12-17). |
| Lessons written anew, MIT SPDX lines, the 2023 tutorial credited on the index page | The reviewer's answer (2026-12-17). The upstream code no longer runs, so little could have been kept anyway; writing anew is also what makes the MIT notice accurate. |
| Fix the zero-size read in ngff-zarr, in `_fetch` | Without it no notebook gets past its first read. An empty selection needs no I/O, so answering it in Python is also the cheaper path. |
| The site carries a wheel built from the checkout | The notebooks then run the code the docs describe, the fix included, on the day it merges; and this run can verify them. |
| Kernel name `python` in the lessons, aliased to `python3` for the build | JupyterLite starts without asking; verified both ways. |
| The button opens the Notebook app in a new tab; no embedded frame | A lesson is long; a frame inside a page is cramped and loads 70 MB of application on every visit. |
| Staging under `_build/` | Nothing generated lands in the source tree, and one clean removes notebooks and doctrees together. |
| No pytest for the lessons; the docs build and the browser script are the checks | The test suite reaches no third-party server today. |
| Social cards off | Adding matplotlib would otherwise turn them on as a side effect. |
| The browser script borrows Playwright from `ts/` | One Playwright version in the repository, matched to the browsers the sandbox has. |
| Five lessons, the fifth new | Four mirror the upstream's outcomes; creating a pyramid is what ngff-zarr is for and the upstream left to another library. |
| The CI change is `workflows.patch` in the plan directory | The reviewer's request (2026-12-17), and the repository's rule for a change a run cannot push (`docs/development.md`, "Run a workflow"). |
| A new workflow file, `docs.yml`, not a job added to an existing workflow | The workflows are split one file per concern. A file of its own can have a path filter, a name in the checks list and a manual trigger. And a patch that adds a file has no context lines: it applies whatever happens to the other workflows, and the hooks leave it alone (a trial patch that edited `python.yml` was rewritten by `trailing-whitespace`). |
| One job that builds, then checks | The check needs the built site; a second job would build it twice or pass 70 MB between jobs. |
| No action or version that the workflows do not already use | Nothing new to trust or to keep current, and something `grep` can check. |
| The contributor docs do not say that CI runs the check | It is true only once the patch is applied; the hand-over gives the sentence to add then. |
| Both checks are shown failing before they are trusted | A check that cannot go red proves nothing, in the sandbox or in CI. |

## Errors Encountered

| Error | Attempt | Resolution |
|-------|---------|------------|
| `JsException: Error: Input contains an empty iterator.` ends the first read cell in JupyterLite | 1 | Traced to the zero-size probe (`findings.md`); Phase 2 fixes it. |
| "Select Kernel" dialog on a notebook with `kernelspec.name: python3` | 1 | `name: python` and `nb_kernel_rgx_aliases`. |
| `trailing-whitespace` rewrote a trial patch that edits `python.yml` (a blank context line is one space) | 1 | The patch adds a new file only, so it has no context lines. |
| The second docs build of a tree published no notebook | 1 | jupyterlite-sphinx empties its staging directory at every build: an `env-get-outdated` handler has the lessons read again, and the cache keeps that cheap. |
| The browser check waited out its time limit when a cell raised | 1 | The execution indicator stays busy after an error: the end of a run is read from the prompts and the kernel status. |
| A lesson that wrote to the working directory made 30 requests answered 404 in JupyterLite | 1 | Lessons write to `tempfile.mkdtemp()`. |
| A write with the gzip codec raises on Pyodide | 1 | Not fixed here (it belongs to the TypeScript package): the exercise compares zstd and blosc, and `docs/pyodide.md` lists the limit. |
| A build with `nb_execution_mode=off` gave one `myst-nb.lexer` warning per code cell | 1 | `language: python` in each lesson's `kernelspec`. |
| `pixi run --as-is test`: "the task 'test' is ambiguous" | 1 | `-e test`. |
| `gh api` answered 401 when listing the upstream tutorial for the comparison | 1 | The repository is public: the anonymous API and raw URLs with `curl`. |

## Notes

- `findings.md` holds the evidence for every claim in "Context" and the alternatives that were
  dropped. Read it before Phase 2.
- The spikes lived in `/tmp` and are gone with the sandbox; the plan repeats what is needed to
  redo each part.
- Commits, in the repository's convention: `fix(py)` for Phase 2, `build(py)` for the
  dependencies and lock, `docs` for the tutorial and the documentation, `test` or `chore` for
  the browser script, `ci` for the patch.
- The pull request's description repeats the "Hand-over" section, so that the person who
  merges sees the patch without opening this file.
- If a later stage renames this plan directory, the path in "Hand-over" and in the acceptance
  criteria follows it.
