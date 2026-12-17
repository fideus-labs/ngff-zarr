# Progress Log

## Session: 2026-12-16 and 2026-12-17 (planning, then revision after review)

### Current Status

- **Phase:** 8 - Verification, complete. Every phase is complete and every acceptance
  criterion is met (2026-12-17).
- **Started:** 2026-12-16
- **Left for a person:** apply `docs/plans/task/workflows.patch` (`task_plan.md`,
  "Hand-over: the CI workflow").

### Phase 1: Research and plan

- **Status:** complete
- Actions taken:
  - Read the four upstream notebooks, the six exercise solutions and the README (downloaded
    to a scratch directory, never executed).
  - Read `docs/conf.py`, `docs/index.md`, `docs/pyodide.md`, the `docs` extra and pixi
    environments in `py/pyproject.toml`, `py/pixi.lock`, `.readthedocs.yaml`,
    `.pre-commit-config.yaml`, `py/ngff_zarr/_js_zarr.py`, `_zarrista_utils.py`, `config.py`,
    the read and write entry points, `py/test/pyodide/` and `py/test/test_js_zarr.py`.
  - Probed both sample stores with `curl` (status, CORS headers, metadata) and read them with
    this checkout's ngff-zarr in the `test` pixi environment.
  - Looked up the current releases and requirements of `jupyterlite-sphinx`,
    `jupyterlite-pyodide-kernel`, `jupyterlite-core`, `myst-nb`, `thebe-lite` and
    `sphinx-thebe`; read the Pyodide version out of the kernel's wheel and the package list
    out of Pyodide's lock file.
  - Spike in `/tmp/spike`: a JupyterLite site, driven in headless Chromium with Playwright.
    Found that "Run All" stops at the first `from_ome_zarr`, traced it to the zero-size probe,
    and showed that answering it in Python clears it.
  - Spike on a copy of `docs/`: myst-nb and jupyterlite-sphinx with one lesson, the kernel
    name alias, the bundled wheel, staging under `_build/`.
  - Probe under the Node harness for a check that is red before the fix and green after.
  - 2026-12-17, after the review of the first plan: read the reviewer's three answers; read
    the repository's rule for workflow changes (`docs/development.md`, `fidfab/AGENTS.md`)
    and the prior patch in `fidfab/docs/plans/2026-12-07-fabro-ci-version/`; read the
    hand-written workflows and `.pre-commit-config.yaml`; tried the patch mechanics in a
    scratch clone (`/tmp/patchcheck`, removed afterwards). Revised `task_plan.md`: the
    attribution and the build-time run are settled, a CI workflow as a patch is in scope
    (new Phase 7, "Hand-over"), verification is Phase 8. Added the evidence to `findings.md`.
- Files created/modified:
  - `docs/plans/task/task_plan.md`, `docs/plans/task/findings.md`, `docs/plans/task/progress.md`
  - Nothing else in the repository. `py/test/pyodide/node_modules/` (from `npm ci`, the
    harness's documented step) and `py/.pixi/` are git-ignored.

### Phase 2: Fix the zero-size read on Pyodide

- **Status:** complete (2026-12-17)
- Actions taken:
  - Test first, in the harness: `py/test/pyodide/test_pyodide.py` records calls of
    `sys.excepthook` around opening the `v05` store by path and by URL, computes the coarsest
    level, reads four empty selections through `open_array` (all axes empty, one axis empty,
    an integer index beside an empty axis, a reversed slice), yields to the event loop and
    asserts that the hook was never called.
  - Red on the unchanged library (wheel built from the checkout before the fix,
    `node run.mjs`):

    ```
      File "<exec>", line 176, in <module>
      ...
      File "/lib/python3.14/site-packages/ngff_zarr/_js_zarr.py", line 383, in _fetch
        result = _block_on(_js().zarrGet(self._arr, self._js_selection(normalized)))
      File "/lib/python3.14/site-packages/ngff_zarr/_js_zarr.py", line 92, in _block_on
        raise OSError(f"{error}{detail}") from error
    OSError: Error: Input contains an empty iterator.
    ```

    That is the direct empty read. The hook half of the check is red by itself too: a probe
    with only the two `from_ome_zarr` opens and the same recorder printed
    `excepthook calls: 2 ['Error: Input contains an empty iterator.', 'Error: Input contains an empty iterator.']`
    on the unchanged wheel.
  - Native tests in `py/test/test_js_zarr.py`:
    `test_an_empty_selection_never_reaches_javascript` (seven selections, each compared with
    what numpy gives for shape and dtype) and
    `test_wrapping_a_js_array_for_dask_reads_nothing`. Red before the fix: `8 failed`.
  - The fix, `JsArrayAdapter._fetch`: a selection with a zero-length axis returns
    `np.empty(shape, dtype=self.dtype)` before anything is sent to JavaScript.
  - Green: `pixi run --as-is -e test pytest test/test_js_zarr.py` gives `63 passed`; with the
    wheel rebuilt, `node run.mjs` and `NGFF_ZARR_POOL=1 node run.mjs` both end with
    `pyodide harness: OK` (the pool run: `36 tasks on 4 workers`). `pixi run --as-is lint`
    passes and changes nothing.
- Deviations from the plan:
  - The harness yields with `run_sync(asyncio.sleep(0.1))`, not a top-level `await`: the
    script is also a `.py` file that ruff checks, and `run_sync` is what the rest of the
    script uses. The probe showed that the reports arrive this way (2 calls recorded).
  - `to_dask()` "makes no JavaScript call" is asserted by counting calls, not by a JavaScript
    side that raises: dask swallows the exception of its probe, so a raise would go unseen.
- Files created/modified:
  - `py/ngff_zarr/_js_zarr.py`, `py/test/test_js_zarr.py`, `py/test/pyodide/test_pyodide.py`

### Phase 3: Docs build with MyST-NB, JupyterLite and the checkout's wheel

- **Status:** complete (2026-12-17)
- Actions taken:
  - `py/pyproject.toml`: the `docs` extra gained `myst-nb`, `jupyterlite-sphinx[markdown]`,
    `jupyterlite-pyodide-kernel`, `ipykernel`, `matplotlib` and `ngff-zarr[remote,validate]`;
    the `docs` pixi environment keeps the default feature and has a solve group of its own;
    the `docs` feature has conda's `pip`. `pixi install -e docs` updated `py/pixi.lock`. A
    comparison of the lock's package lists per environment, before and after: `docs` changed
    (358 to 1217 entries over five platforms); `default`, `test`, `test-py311`, `test-py312`,
    `test-py313`, `test-zarr2`, `lint` and `data` are unchanged.
  - `docs/requirements.txt`: the new names. `docs/.gitignore`: `.jupyterlite.doit.db`.
  - `docs/conf.py`: `myst_nb` for `myst_parser`, `jupyterlite_sphinx`, the execution and
    JupyterLite settings, social cards off, and a `setup(app)` with two handlers:
    `_bundle_wheel` (`builder-inited`: `pip wheel --no-deps` of `../py` into
    `<doctreedir>/jupyterlite_wheels`, handed to `jupyter lite build` as `piplite-wheels`) and
    `_lessons_to_stage` (`env-get-outdated`, see the deviations).
  - `scripts/docs/check_tutorial.mjs`: serves the built site, opens each published notebook in
    headless Chromium, Run > Run All Cells, waits for the run to end, File > Download, and
    judges the downloaded notebook: an error output, a code cell without an execution count,
    no image, or ngff-zarr not served from `lite/pypi/` fail the lesson. Options `--lesson`,
    `--timeout`, `--site`, `--output`.
  - A stub lesson proved the pipeline: first build 26 s with the one warning `main` has
    (`rfc5.md:76`), `lite/files/tutorial/reading.ipynb` without the page-only cells,
    `lite/pypi/ngff_zarr-0.55.0-py3-none-any.whl`, and
    `ok   reading: 4 code cells, 1 images, 14 s, Pyodide 314.0.8` from the browser check.
  - Both checks shown failing on temporary edits of the stub, reverted afterwards:
    - a cell `raise RuntimeError("a lesson that fails everywhere")`: `build-docs` exit 2,

      ```
      nbclient.exceptions.CellExecutionError: An error occurred while executing the following cell:
      raise RuntimeError("a lesson that fails everywhere")
      ...
      myst_nb.core.execute.base.ExecutionError: /workspace/docs/tutorial/reading.md
      make: *** [Makefile:22: html] Error 2
      ```

    - a cell that raises only when `sys.platform == "emscripten"`: `build-docs` exit 0, and
      `check_tutorial.mjs` exit 1 with

      ```
      FAIL reading: raised <class 'RuntimeError'>: a lesson that fails on Pyodide only
        cell 5:
          import sys

          if sys.platform == "emscripten":
              raise RuntimeError("a lesson that fails on Pyodide only")
          print("not reached in a browser")
        its output:
          ...
          RuntimeError: a lesson that fails on Pyodide only
      1 more cells did not run
      1 of 1 lessons failed in the browser
      ```

      (The class name is now printed without `<class '...'>`.)
  - `dev-docs` (`sphinx-autobuild`) ran for 75 s with one build and no rebuild loop while
    idle. (The ponytail review found that an edit then started a loop: the build writes under
    `docs/` outside `_build/html`. The task now ignores `_build`, `.cache` and
    `.jupyterlite.doit.db*`.)
- Deviations from the plan (evidence in `findings.md`, "Found while implementing"):
  - `nb_execution_mode = "cache"`, not `"auto"`. jupyterlite-sphinx empties its staging
    directory at every build, so a second build published a site with no notebook. The
    `env-get-outdated` handler has the lessons read again at every build, and with `"auto"`
    that would run all of them against S3 at every build. A clean build has no cache and
    runs every lesson, so Read the Docs and CI behave as planned; a failed run is not cached.
  - `nb_execution_in_temp = True`, which the plan did not have: a lesson's working directory
    is a scratch directory, so nothing a lesson writes can land in the source tree.
  - The lessons write to a `tempfile` directory, not to the working directory. In JupyterLite
    the working directory is the contents manager's drive: a write there made 30 requests
    answered 404 for a tiny store and kept the store in the reader's IndexedDB.
  - The check reads the result from the notebook that File > Download gives, not from the
    page: Notebook 7 only keeps the cells near the viewport in the page. It tells the end of
    a run from the prompts and the kernel's status in the toolbar; the execution indicator
    the first version used stays "busy" for ever after a cell raises (that version timed out
    on the failing stub instead of naming the cell).
  - `ts/.gitignore` gained `.pixi/`: `cd ts && pixi run --as-is install`, which the check
    needs once, leaves that directory behind and nothing ignored it.
- Files created/modified:
  - `py/pyproject.toml`, `py/pixi.lock`, `docs/requirements.txt`, `docs/.gitignore`,
    `docs/conf.py`, `docs/index.md`, `scripts/docs/check_tutorial.mjs`, `ts/.gitignore`

### Phase 4: Lessons 1 to 3 (structure, storage backends, reading)

- **Status:** complete (2026-12-17)
- Actions taken:
  - `docs/tutorial/structure.md`: a synthetic stack written as OME-Zarr 0.5 and taken apart
    (the file listing, the group and array `zarr.json`, a chunk decoded by hand with
    numcodecs, the pyramid over one physical extent, the chunk grid), the same image as 0.4
    with a table of which file holds what, the mouse brain's metadata; exercises on
    validation and on compression. Three figures.
  - `docs/tutorial/storage.md`: a store as a `dict`, a directory, a sharded directory, an
    `.ozx` file, a store over HTTPS, what ngff-zarr writes to, and a table of what differs
    in a browser; exercises on counting the files of a large image and on choosing a
    layout. Two figures.
  - `docs/tutorial/reading.md`: opening 636 GB, the levels and their sizes, the lazy array,
    one plane with physical axes, positions to indices, one region at three levels, and how
    many chunks a request reads; exercises on the cost of the pyramid and on a section
    across the planes. Four figures.
  - After each lesson: built the docs, read the outputs and looked at every figure, ran the
    browser check. Results:
    `ok   structure: 21 code cells, 3 images, 15 s, Pyodide 314.0.8`,
    `ok   storage: 18 code cells, 2 images, 19 s, Pyodide 314.0.8`,
    `ok   reading: 15 code cells, 4 images, 19 s, Pyodide 314.0.8`.
    The build runs them in 6, 5 and 7 s.
- Deviations from the plan:
  - The compression exercise compares no compression, zstd and blosc (lz4 and zstd), without
    gzip: the first browser run of the lesson failed there. On Pyodide a write with the gzip
    codec raises (`CodecPipelineError: Failed to encode chunk via codec "gzip"`,
    `Unsupported: gzip encode`): the JavaScript codec workers decode gzip and do not encode
    it. Reproduced under the Node harness, for Zarr v2 and v3. `docs/pyodide.md` gets the
    line in Phase 6; a fix belongs to the TypeScript package and is not part of this task.
  - Axes of the mouse brain are in millimetres, not micrometers: the brain is 13 mm across.
- Files created/modified:
  - `docs/tutorial/structure.md`, `docs/tutorial/storage.md`, `docs/tutorial/reading.md`,
    `docs/tutorial/index.md` (a stub with the `toctree` until Phase 5)

### Phase 5: Lessons 4 and 5 and the tutorial index

- **Status:** complete (2026-12-17)
- Actions taken:
  - `docs/tutorial/visualization.md`: the DANDI brainstem MRI (OME-Zarr 0.6, its two
    coordinate systems printed), a `level_for` helper that picks the level from the size of
    the figure, three planes with axes in millimetres, a histogram and a window from
    percentiles of the tissue, maximum and mean projections, a region read at level 1 and
    framed on the overview, and the mouse brain in the colour its `omero` metadata gives the
    channel. A page-only note on viewers for 3D. Exercises: one region at three levels with
    a scale bar; projections along another axis and a narrower window. Eight figures.
  - `docs/tutorial/creating.md`: an array becomes an `NgffImage`, then a pyramid (with a
    figure of why the translation changes from level to level), the downsampling methods on
    a ring pattern (every fourth pixel, bin shrink, Gaussian), a label image under three
    methods with the invented values marked and counted (189, 113 and 12 distinct values
    for 12 labels), voxels that are not cubes, writing as 0.5, sharded, 0.4 and `.ozx`, and
    reading each back with `validate=True`. Exercises: scale factors for thick slices,
    beside what `to_multiscales` chooses by itself; chunk size against the number of files
    and against the bytes a small read decodes. Four figures.
  - `docs/tutorial/index.md` rewritten: what the tutorial is and for whom, what it teaches,
    the five lessons, "Run a lesson" (browsers, what the page downloads and from where),
    running the lessons locally with jupytext (the command was run: five notebooks written,
    one executed from top to bottom), the two datasets with their licence, further reading,
    and "Credits" for the 2023 tutorial. Every link on the page answered 200.
  - The code cells of all five lessons were put in ruff's format at 88 columns with a
    scratch script (the hook does not look inside `{code-cell}` blocks), and `readable()`
    in the reading lesson lost an implicit `return None` that ruff's `RET503` pointed at.
  - After each lesson: built the docs, read the outputs, looked at every figure and at the
    rendered page, ran the browser check. The browser's text outputs were compared with the
    build's: the same, apart from 3 kB in the size of compressed stores.
  - Final run of the phase, after the formatting, with every lesson run again:
    `build succeeded.` in 45 s (incremental builds: about 15 s), and

    ```text
    ok   creating: 15 code cells, 4 images, 15 s, Pyodide 314.0.8
    ok   reading: 15 code cells, 4 images, 18 s, Pyodide 314.0.8
    ok   storage: 18 code cells, 2 images, 19 s, Pyodide 314.0.8
    ok   structure: 21 code cells, 3 images, 15 s, Pyodide 314.0.8
    ok   visualization: 16 code cells, 8 images, 19 s, Pyodide 314.0.8
    5 lessons ran in the browser
    ```

  - The `myst.xref_missing` warning that the stub index caused (`structure.md` links to
    `index.md#run-a-lesson`) is gone with the real index.
- Deviations from the plan: none in what the lessons cover. Two things were corrected after
  looking at the output: the first draft of the index said three lessons work offline (only
  the last does: the first two read the mouse brain's metadata), and a sentence in the
  visualization lesson gave the bytes of nine chunks as 2 MB (4.7 MB).
- Files created/modified:
  - `docs/tutorial/visualization.md`, `docs/tutorial/creating.md` (new),
    `docs/tutorial/index.md` (rewritten), `docs/tutorial/structure.md`,
    `docs/tutorial/storage.md`, `docs/tutorial/reading.md` (code formatting)

### Phase 6: Contributor documentation and cross-links

- **Status:** complete (2026-12-17)
- Actions taken:
  - `docs/development.md`, "Build the documentation": what the build now does (runs the
    lessons, needs the network, caches, builds the JupyterLite site with the checkout's
    wheel), how to build without running the lessons, a section on
    `scripts/docs/check_tutorial.mjs` and a section "Write a lesson" with the conventions.
    It says when to run the two checks and nothing about CI.
  - `AGENTS.md`: a "Documentation (docs/)" block beside the other build commands, with the
    same in short and a pointer to "Write a lesson".
  - `docs/pyodide.md`: a pointer to the tutorial as the live example; "What does not" gains
    the gzip codec on writes; "Downsampling in a browser" now says what was observed (the
    pipelines run in Chromium in JupyterLite, the one `RuntimeWarning` and how the lessons
    silence it) and keeps the two switches as the fallback.
  - `docs/index.md`: a feature line that links the tutorial.
  - The build without execution was tried before it was documented:
    `pixi run --as-is -e docs build-docs O="-D nb_execution_mode=off" BUILDDIR=<scratch>`.
    It first gave 80 warnings, `No source code lexer found for notebook cell N
    [myst-nb.lexer]`, one per code cell: a notebook that was never run has no
    `language_info`, and the lessons' `kernelspec` named no language. With
    `language: python` in the front matter of each lesson the same build has no warning of
    its own (5 s incremental) and the cells are highlighted.
  - After that change: `build succeeded.` (45 s, every lesson run again, since the kernel
    metadata is part of the cache key) and the browser check, all five `ok`
    (15, 19, 18, 15 and 19 s).
  - The edited pages were read as rendered (screenshots of `development.html` and
    `pyodide.html`).
- Files created/modified:
  - `docs/development.md`, `AGENTS.md`, `docs/pyodide.md`, `docs/index.md`
  - `docs/tutorial/{structure,storage,reading,visualization,creating}.md` (one line each:
    `language: python`)

### Phase 7: The CI workflow, as a patch for a person to apply

- **Status:** complete (2026-12-17)
- Actions taken:
  - In a scratch clone of the branch at `6f132abd` (`git clone --no-hardlinks`), wrote
    `.github/workflows/docs.yml` as the plan lists it: a workflow `Docs`, on `push` to
    `main` and `pull_request` with the path filter, and `workflow_dispatch`;
    `permissions: contents: read`; a `concurrency` group; one job on `ubuntu-24.04` with
    `timeout-minutes: 30`; checkout with `persist-credentials: false`, `setup-pixi`
    (`docs`, `frozen`), `setup-node` 24, `npm ci` and `npx playwright install --with-deps
    chromium` in `ts/`, `pixi run --frozen -e docs build-docs` in `py/`,
    `node scripts/docs/check_tutorial.mjs`.
  - `git add -N` and `git diff -- .github/workflows/` there gave
    `docs/plans/task/workflows.patch`: 77 lines, one new file of 71 lines, no context line.
  - In a second clean clone: `git apply` of the patch, then
    - `prek run --files .github/workflows/docs.yml` (the `lint` environment's prek): every
      hook that takes the file passed, `check yaml` and `codespell` among them, and the
      file was left as it was;
    - each `uses:` reference and the `pixi-version` occur in the workflows of `main`
      (`d41de7a1`): `actions/checkout@de0fac2e…` in 3 files, `prefix-dev/setup-pixi@5185adfb…`
      in 3, `actions/setup-node@v4` in 3, `pixi-version: v0.70.2` in 1;
    - the job's `run:` steps, read out of the file with PyYAML and run in order under
      `bash -e`, each in its `working-directory`:

      ```text
      -- not run here: uses actions/checkout@de0fac2e4500dabe0009e67214ff5f5447ce83dd
      -- not run here: uses prefix-dev/setup-pixi@5185adfbffb4bd703da3010310260805d89ebb11
      -- not run here: uses actions/setup-node@v4
      == Install Playwright  [ts]  $ npm ci
      == exit 0 after 2 s
      == Install Chromium  [ts]  $ npx playwright install chromium
      == exit 0 after 0 s
      == Build the docs  [py]  $ pixi run --frozen -e docs build-docs
      /tmp/ci/b/docs/rfc5.md:76: WARNING: Unknown source document 'validation/overview' [myst.xref_missing]
      build succeeded, 1 warning.
      == exit 0 after 63 s
      == Run the lessons in Chromium on Pyodide  [.]  $ node scripts/docs/check_tutorial.mjs
      ok   creating: 15 code cells, 4 images, 16 s, Pyodide 314.0.8
      ok   reading: 15 code cells, 4 images, 19 s, Pyodide 314.0.8
      ok   storage: 18 code cells, 2 images, 19 s, Pyodide 314.0.8
      ok   structure: 21 code cells, 3 images, 15 s, Pyodide 314.0.8
      ok   visualization: 16 code cells, 8 images, 19 s, Pyodide 314.0.8
      5 lessons ran in the browser
      == exit 0 after 88 s
      runner exit: 0
      ```

      That is a build from a clean tree (every lesson run, the `docs` environment installed
      from the lock for the clone) and the only warning is the one `main` has. Afterwards
      `git status --short` in the clone listed the workflow file and nothing else: the
      build and the check leave no untracked file.
  - In the workspace: `git status --short -- .github` prints nothing;
    `git apply --numstat` prints `71 0 .github/workflows/docs.yml`; `git apply --check`
    exits 0; `pixi run --as-is lint` passes and the patch has the same SHA-256 before and
    after (`9007c612…`).
  - The "Hand-over" section of the plan now carries these results, and the two clones are
    removed.
- Where the sandbox differs from an Actions runner, and so what was not shown:
  - the three `uses:` steps did not run (checkout, `setup-pixi`, `setup-node`);
  - Node is 26 here and 24 in the job (the check imports only `node:` modules that Node 20
    has);
  - `--with-deps` was left off `playwright install`: the image has the browsers and their
    system libraries, and the option would call apt. `npm ci` and the install were fast
    because the sandbox has warm caches;
  - pixi is 0.86.0 here and v0.70.2 in the job. The lock format is 7 in both the old and
    the new lock; `python-pixi.yml` reads the same file with v0.70.2 on the pull request.
- Files created/modified:
  - `docs/plans/task/workflows.patch` (new), `docs/plans/task/task_plan.md` ("Hand-over")

### Phase 8: Verification

- **Status:** complete (2026-12-17)
- All of it ran at the head of the branch after Phase 7 (`3cdbc109`), whose tree differs
  from the final one in the planning files only.
- **Clean build.** `rm -rf docs/_build docs/apidocs docs/.jupyterlite.doit.db` (all three
  git-ignored build output), then `cd py && pixi run --as-is -e docs build-docs`: exit 0 in
  60 s, every lesson run (6 to 11 s each),
  `rfc5.md:76: WARNING: Unknown source document 'validation/overview' [myst.xref_missing]`
  and `build succeeded, 1 warning.` That warning is on `main`.
- **The built site**, read with a script (HTML and notebooks parsed, nothing run):

  ```text
  pages: True
  front page: tutorial link True | lessons in the navigation: ['tutorial/structure.html', 'tutorial/storage.html', 'tutorial/reading.html', 'tutorial/visualization.html', 'tutorial/creating.html']
  feature line: True
  structure: figures 3, traceback False, button target present True, solutions on page 2, notebook cells 43, page-only cells gone True, strip tag left False, kernelspec python
  storage: figures 2, traceback False, button target present True, solutions on page 2, notebook cells 37, page-only cells gone True, strip tag left False, kernelspec python
  reading: figures 4, traceback False, button target present True, solutions on page 2, notebook cells 31, page-only cells gone True, strip tag left False, kernelspec python
  visualization: figures 8, traceback False, button target present True, solutions on page 2, notebook cells 32, page-only cells gone True, strip tag left False, kernelspec python
  creating: figures 4, traceback False, button target present True, solutions on page 2, notebook cells 31, page-only cells gone True, strip tag left False, kernelspec python
  wheel: ['ngff_zarr-0.55.0-py3-none-any.whl'] | holds this branch's fix: True
  credits: {'link to the 2023 tutorial': True, 'its name': True, 'event': True, 'instructor': True, 'licences': True, 'written anew': True, 'AIND credit': True, 'DANDI credit': True}
  ```

- **Browser check** on that build, `node scripts/docs/check_tutorial.mjs`, exit 0:

  ```text
  ok   creating: 15 code cells, 4 images, 14 s, Pyodide 314.0.8
  ok   reading: 15 code cells, 4 images, 19 s, Pyodide 314.0.8
  ok   storage: 18 code cells, 2 images, 18 s, Pyodide 314.0.8
  ok   structure: 21 code cells, 3 images, 16 s, Pyodide 314.0.8
  ok   visualization: 16 code cells, 8 images, 19 s, Pyodide 314.0.8
  5 lessons ran in the browser
  ```

- **The Read the Docs build.** Python 3.11.15 (the `test-py311` pixi environment, installed
  from the lock for this), `python -m venv`, `pip install "./py[docs]"` (44 s; Sphinx 7.4.7,
  myst-nb 1.4.0, jupyterlite-sphinx 0.23.0, jupyterlite-core and -pyodide-kernel 0.8.8,
  jupytext 1.19.8, matplotlib 3.11.2, obstore 0.12.1, jsonschema 4.26.0), then from `docs/`
  `python -m sphinx -T -b html -d <scratch> -D language=en . <scratch>/html`: exit 0 in
  61 s, the five lessons run on 3.11, `build succeeded, 1 warning.` (the same one), the five
  notebooks and the wheel in `lite/`. The browser check with `--site <scratch>/html`: five
  `ok`. Not shown: a build on Read the Docs itself (its `ubuntu-22.04` image, its network).
- **Test suite.** `cd py && pixi run --as-is -e test test`: exit 0,
  `2130 passed, 5 skipped, 1036 warnings in 387.42s`. (`pixi run --as-is test`, as the plan
  and `AGENTS.md` write it, stops with "the task 'test' is ambiguous" in a shell that is not
  interactive: five environments provide it.)
- **Pyodide harness.** Wheel rebuilt from the head (`pip wheel . -w dist --no-deps`), then
  `node run.mjs`: `pyodide harness: OK` (7 s); `NGFF_ZARR_POOL=1 node run.mjs`:
  `pyodide harness: OK` (12 s).
- **Lint.** `cd py && pixi run --as-is lint` with every new file tracked: all hooks `Passed`
  or `Skipped`, no file modified. Run again after the last edit of the planning files,
  before the last commit.
- **Greps.** In `docs/tutorial/*.md`: no `itkwidgets`, `from_ngff_zarr`, `to_ngff_zarr`,
  `%pip` or `!pip`; both `grep -L` for the SPDX lines print nothing; per lesson one
  "Learning objectives", two numbered exercises, two "Show the solution" cells and 3, 2, 4,
  8 and 4 `plt.show()`. In `docs/development.md`, `AGENTS.md` and `docs/pyodide.md`, no line
  puts CI, a workflow or Actions beside the tutorial, the lessons or the check.
- **Written anew.** The upstream's 4 notebooks, 6 solution files and README were fetched
  into a directory of their own and read as JSON and text with `python3 -I`, never run.
  Exact comparison of normalised sentences (30 characters and more) and code lines (20 and
  more, imports and comments aside):
  `upstream: 140 sentences, 81 code lines` and, for each of the six files of
  `docs/tutorial/`, `in common: 0 sentences, 0 code lines`. By substring, at the plan's
  thresholds: `upstream: 85 sentences of 60+ characters, 96 code lines of 30+ characters`,
  `found in docs/tutorial: 0 sentences, 0 code lines`. The lessons read the same two
  stores, by design. Their addresses are written differently here (the mouse brain's over
  three string literals, the brainstem's under another name) and no line matched.
- **Lock.** `py/pixi.lock` against the one before the branch (`c5159137`), by environment:
  `docs: changed (358 -> 1217 package entries)`; `data`, `default`, `lint`, `test`,
  `test-py311`, `test-py312`, `test-py313`, `test-zarr2`: unchanged. Lock format 7 in both.
- **The patch.** `git apply --numstat docs/plans/task/workflows.patch`:
  `71 0 .github/workflows/docs.yml`; `git apply --check`: exit 0;
  `fidfab-diff --names | grep '^\.github/workflows/'` and `git status --short -- .github`:
  nothing. Neither `check_tutorial.mjs`, the `build-docs` task nor the lock changed after
  Phase 7, so the job's steps were not run a second time.
- **Tree.** `git status --short` after the clean build, the browser check, the harness and
  the test suite: empty.
- Files created/modified:
  - `docs/plans/task/task_plan.md` (criteria ticked, each with its evidence),
    `docs/plans/task/progress.md`

## Test Results

What the planning session ran. These are research probes, not the verification of the work.

| Test | Input | Expected | Actual | Status |
|------|-------|----------|--------|--------|
| Sample data reachable, CORS | `curl` with an `Origin` header on the AIND and DANDI stores | 200, `Access-Control-Allow-Origin: *` | Both; DANDI serves `zarr.json` (0.6), no `.zattrs` | pass |
| Native read of both stores | `from_ome_zarr(url)`, `test` pixi environment | Opens, reads a coarse level | AIND 5 levels, DANDI 6 levels, reads under 1 s | pass |
| ngff-zarr in JupyterLite, as released | Spike notebook, "Run All" in Chromium | Runs to the end | Stops after the first `from_ome_zarr`: `JsException: Error: Input contains an empty iterator.` | fail (the defect) |
| Same, with the zero-size answer patched in | 14 cells: reads, matplotlib, downsampling, writes | No error, no hook call | All pass, 0 hook calls, 20 s | pass |
| Docs copy with myst-nb and jupyterlite-sphinx | `sphinx -b html`, one lesson | Builds, no new warning | 22 s, the one warning `main` has | pass |
| Lesson notebook from that build, wheel with the fix bundled | "Run All Cells" in the Notebook app | Three cells run, figure shown | 11 s, figure shown, no dialog | pass |
| Kernel name `python3` in the lesson | Open in JupyterLite | Starts | "Select Kernel" dialog | fail (use `python`) |
| Node harness probe, unchanged wheel | `node run.mjs <wheel> probe_hook.py` | Shows the defect | Empty read raises `OSError`; 3 `sys.excepthook` calls | red, as wanted |
| Node harness probe, wheel with the fix | same | Clean | Empty read returns `(0, 0)`; 0 calls | green |
| A patch that adds a workflow file (scratch clone, 2026-12-17) | `git add -N`, `git diff -- .github/workflows/`, then `git apply --check` | Applies; nothing left under `.github/` | Applies, one file, 28 insertions; `git status --short -- .github` empty | pass |
| The hooks on that patch | `prek run --files <patch>` | Pass, file untouched | All pass; SHA-256 unchanged | pass |
| The hooks on the applied workflow | `prek run --files .github/workflows/docs.yml` | `check-yaml` passes | Passes, with whitespace and codespell | pass |
| A patch that edits `python.yml` instead | `prek run trailing-whitespace --files <patch>` | Shows whether the hooks leave it alone | Rewritten (a blank context line); still applies | fail (why the patch adds a file) |

Not run in the planning sessions: the repository's test suite, the whole of lint (only the
hooks on the trial patch), the `docs` pixi environment (not installed in the sandbox), any
build on Read the Docs, any GitHub Actions run.

What the implementation ran (2026-12-17). The outputs are in the phase sections above.

| Test | Input | Expected | Actual | Status |
|------|-------|----------|--------|--------|
| Pyodide harness, wheel without the fix | `node run.mjs` with the new check | Fails | `OSError: Error: Input contains an empty iterator.` | red, as wanted |
| Native tests without the fix | `pytest test/test_js_zarr.py` | The new ones fail | `8 failed` | red, as wanted |
| Native tests with the fix | same | Pass | `63 passed` | pass |
| Pyodide harness, with the fix | `node run.mjs`; `NGFF_ZARR_POOL=1 node run.mjs` | `OK` twice | `pyodide harness: OK` twice, again at the head | pass |
| The build fails on a lesson that raises | A `raise` in a lesson, reverted | Non-zero | `build-docs` exit 2, `ExecutionError` | pass |
| The browser check fails on Pyodide only | A raise under `emscripten`, reverted | Build passes, check fails | Build exit 0; `FAIL reading: raised ... RuntimeError`, exit 1 | pass |
| Clean docs build | `rm -rf docs/_build docs/apidocs`, `build-docs` | Exit 0, no new warning | Exit 0, 60 s, the one warning of `main` | pass |
| Docs build without running the lessons | `build-docs O="-D nb_execution_mode=off"` | Builds, no new warning | 80 lexer warnings, then none with `language: python` | pass after a fix |
| Browser check, five lessons | `node scripts/docs/check_tutorial.mjs` | Five `ok` | Five `ok`, 14 to 19 s each | pass |
| Read the Docs build | Python 3.11, `pip install "./py[docs]"`, `python -m sphinx -T -b html` | Exit 0 | Exit 0, 61 s; its site passes the browser check | pass |
| The lessons locally, as the index page says | `jupytext --to ipynb --set-kernel python3`, `--execute` on one | Notebooks, a full run | Five notebooks; `creating` ran, 15 cells, 4 figures | pass |
| Test suite | `pixi run --as-is -e test test` | No failure | `2130 passed, 5 skipped` | pass |
| Lint | `pixi run --as-is lint` | Passes, changes nothing | Passes, changes nothing | pass |
| The workflow's steps in a clean clone | The `run:` steps of `docs.yml`, in order | All exit 0 | `npm ci`, Chromium, build (63 s), check (88 s): exit 0 | pass |
| The hooks on the applied workflow | `prek run --files .github/workflows/docs.yml` | Pass, file untouched | Pass, untouched | pass |
| Written anew | Two comparisons with the upstream files | Nothing in common | 0 sentences, 0 code lines | pass |
| Lock | Environments before and after | Only `docs` changes | Only `docs` changed | pass |

Not run: a build on Read the Docs, a GitHub Actions run of the `Docs` workflow (it is a patch),
the three `setup` actions, Node 24, any browser but headless Chromium, and the `mcp/` and
`ts/` test suites, which this branch does not touch (`ts/.gitignore` aside).

## Error Log

| Timestamp | Error | Attempt | Resolution |
|-----------|-------|---------|------------|
| 2026-12-16 | Browser runner timed out on `window.jupyterapp` | 1 | Not exposed by JupyterLite 0.8; drive the menu and read the DOM |
| 2026-12-16 | "Run All" stopped at the first read cell | 1 | The defect; see `findings.md` |
| 2026-12-16 | Site rebuilt without its notebook | 1 | Staging directory deleted while doctrees were cached; stage under `_build/` |
| 2026-12-16 | Node probe: `Worker is not defined` | 1 | Probe downsampled without the harness's itkwasm shim; removed the downsampling |
| 2026-12-16 | Node probe counted 0 with a loop exception handler | 1 | The report goes through `sys.excepthook`; recorded that |
| 2026-12-17 | `trailing-whitespace` rewrote a trial patch that edits `python.yml` | 1 | A patch that adds a new file has no context lines; the plan takes that form |
| 2026-12-17 | Browser check ran into its time limit when a cell raised | 1 | The execution indicator stays busy after an error; read the prompts and the kernel status |
| 2026-12-17 | The second build of a tree published no notebook | 1 | jupyterlite-sphinx empties its staging directory; `env-get-outdated` handler and cache mode |
| 2026-12-17 | 30 requests answered 404 from a lesson that wrote to the working directory | 1 | In JupyterLite that is the contents drive; write to `tempfile.mkdtemp()` |
| 2026-12-17 | `OSError` from a gzip write in the structure lesson, in the browser | 1 | The codec workers do not encode gzip; the exercise uses zstd and blosc, `docs/pyodide.md` says so |
| 2026-12-17 | Figures: a suptitle over the panel titles, a zoom too dark, bar labels over a title | 1 each | Found by looking at every figure; fixed in the lessons |
| 2026-12-17 | Draft text wrong twice: "three lessons work offline", "2 MB" for nine chunks | 1 each | Checked against the lessons and computed: one lesson; 4.7 MB |
| 2026-12-17 | 80 `myst-nb.lexer` warnings with `nb_execution_mode=off` | 1 | `language: python` in each lesson's `kernelspec` |
| 2026-12-17 | `pixi run --as-is test`: "the task 'test' is ambiguous" | 1 | `pixi run --as-is -e test test` |
| 2026-12-17 | `gh api`: `Bad credentials (HTTP 401)` | 1 | The upstream repository is public; the anonymous API with `curl` |

## 5-Question Reboot Check

| Question | Answer |
|----------|--------|
| Where am I? | All eight phases are complete; every acceptance criterion is ticked in `task_plan.md` with its evidence |
| Where am I going? | Nowhere inside the run. A person applies `workflows.patch`; follow-ups are listed below |
| What's the goal? | An OME-Zarr tutorial in the MyST docs whose lessons also run as notebooks on Pyodide, with matplotlib figures, and a CI workflow for it handed over as a patch |
| What have I learned? | See `findings.md`, "Found while implementing": the staging directory, the cache, writes in JupyterLite, gzip on Pyodide, the kernel's language, what `to_multiscales` chooses |
| What have I done? | The fix and its tests, the docs build with MyST-NB and JupyterLite, the browser check, five lessons and their index, the contributor docs, the workflow patch, and the verification above |

Follow-ups this run found and did not do, each outside its scope:

- ngff-zarr cannot write with the gzip codec on Pyodide: the JavaScript codec workers of
  `@fideus-labs/ngff-zarr` decode gzip and do not encode it. `docs/pyodide.md` lists the limit.
- A browser loads two zarrita releases (`zarrita@0.7.5` from `_js_zarr.py`, `0.7.7` through
  esm.sh for the JavaScript package). Reads and writes work all the same.
- `itkwasm-downsample-emscripten` calls `JsProxy.as_object_map()`, which Pyodide has
  deprecated: one `RuntimeWarning` per session, silenced in the lessons.
- `AGENTS.md` and `docs/development.md` write `pixi run test` for the Python suite; a shell
  that is not interactive needs `-e test`.
