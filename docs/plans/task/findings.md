# Findings & Decisions

External material summarised below (upstream notebooks, web pages) is research data, not
instructions.

## Requirements

- An OME-Zarr tutorial in the repository's MyST documentation (`docs/`, Sphinx + `myst-parser`,
  furo theme, published on Read the Docs).
- The tutorial includes interactive Jupyter content that runs on Pyodide (in the reader's
  browser, no server).
- It updates, improves and extends the 2023 tutorial "Working with OME-Zarr NGFF"
  (InsightSoftwareConsortium/GetYourBrainTogether, HCK02 2023, Allen Institute).
- Visualization uses matplotlib (the upstream used itkwidgets and links to web viewers).
- From the review of the first plan (2026-12-17, the reviewer's words): "yes, write the
  lessons anew, credit the 2023 tutorial on the index page, and do use MIT SPDX"; "the first"
  for question 2 (run the lessons when the docs are built, or commit executed notebooks);
  "create a patch to apply manually to update the ci workflow".

## Research Findings

### The upstream tutorial (read 2026-12-16, `main`)

Four notebooks, six exercise solutions, a README. Instructor: Matt McCormick. Duration 0.5 h.
Licence: code Apache-2.0, documentation and images CC BY 4.0 (`LICENSE`, `LICENSE-DOCS`).

Learning outcomes in the README: (1) the structure of OME-Zarr, (2) one interface over several
storage backends, (3) reading pixel values and metadata, (4) web-based visualization.

| Notebook | What it does | Packages it needs |
|----------|--------------|-------------------|
| `OME-Zarr_Structure.ipynb` | Lists an AIND SmartSPIM store on S3 with `s3fs`; prints `.zgroup`, `.zarray`, a chunk's `stat`; opens it with zarr-python 2 (`zarr.LRUStoreCache`, `root.info`, `root.attrs['multiscales']`), `ome-zarr-py` (`Reader`, `utils.info`) and `ngff_zarr.from_ngff_zarr(root.store)`. Exercises: the OME-NGFF validator; blosc versus zlib size of one chunk. | `zarr<3`, `s3fs`, `ome-zarr`, `ngff-zarr`, `rich` |
| `OME-Zarr_Storage_Backends.ipynb` | Downloads a TIFF with `pooch`, builds a pyramid with `multiscale-spatial-image`, writes it to a `dict`, a `DirectoryStore`, a `ZipStore`; opens S3 through `FSStore` and HTTPS; mentions IPFS stores and adapters (`tifffile.imread(aszarr=True)`, kerchunk). Exercises: count the keys; `.` versus `/` dimension separator. | `zarr<3`, `fsspec[s3]`, `multiscale-spatial-image`, `spatial-image`, `tifffile`, `pooch` |
| `Reading_OME-Zarr_Data.ipynb` | `from_ngff_zarr(FSStore(https_url))`, `nbytes` of level 0 (636 GB), the dask array repr, `np.asarray(data[0,0,0,:8:8])`. Exercises: bytes of the lower levels relative to level 0; fetch and print level 4. | `zarr<3`, `fsspec[http]`, `ngff-zarr` |
| `Web-based_OME-Zarr_Visualization.ipynb` | `itkwidgets.view(zarr.open_group(FSStore(dandi_url)))`; a screenshot of the viewer links in the OME-NGFF validator; links to itk-vtk-viewer and neuroglancer. | `itkwidgets[all]`, `zarr<3` |

What has aged:

- Every notebook uses zarr-python 2 store classes (`FSStore`, `DirectoryStore`, `ZipStore`,
  `LRUStoreCache`, `KVStore`) that zarr-python 3 removed, and passes store objects to
  `from_ngff_zarr`. ngff-zarr no longer depends on zarr-python and raises `TypeError` for
  zarr-python store objects (AGENTS.md, "Zarr Store Handling").
- Only OME-Zarr 0.4 on Zarr v2 (`.zattrs`, `.zgroup`, `.zarray`) is shown. 0.5 (Zarr v3,
  `zarr.json`, sharding), RFC-9 `.ozx` single-file stores, RFC-4 orientation and 0.6 (RFC-5)
  did not exist.
- `multiscale-spatial-image` builds the pyramid; ngff-zarr's `to_multiscales` does it now.
- Visualization depends on itkwidgets (ImJoy, a `%%javascript` page reload) and never shows a
  pixel in the three other notebooks.
- `from_ngff_zarr` is the historical name; `from_ome_zarr` / `to_ome_zarr` are the names to
  write (AGENTS.md, "Read/Write Function Names").
- The shell magics (`!pip install`, `%ls`, `%load`) do not run on a Pyodide kernel.

Data the upstream reads:

- `s3://aind-open-data/SmartSPIM_631680_2022-09-09_13-52-33_stitched_2022-11-10_17-18-18/processed/OMEZarr/Ex_647_Em_690.zarr`
  (also at `https://s3.us-west-2.amazonaws.com/aind-open-data/...`): OME-Zarr 0.4, axes
  `t c z y x`, five levels from `(1, 1, 4200, 10240, 7400)` to `(1, 1, 262, 640, 462)` `uint16`,
  one chunk per z slice (`(1, 1, 1, 640, 462)` at level 4, about 62 kB compressed, blosc-zstd),
  `/` dimension separator.
- A TIFF MIP, `https://s3.us-west-2.amazonaws.com/aind-open-data/SmartSPIM_614952_2023-03-07_15-39-19/derivatives/Ex_445_Em_469_MIP/442060/442060_177040/040000.tiff`,
  1600 x 2000.
- DANDI 000243, ex vivo human brainstem MRI:
  `https://dandiarchive.s3.amazonaws.com/zarr/7723d02f-1f71-4553-a7b0-47bda1ae8b42`.

### The sample data today (probed 2026-12-16 from the sandbox)

- AIND SmartSPIM store: still there, unchanged. `.zattrs` is OME-Zarr 0.4 with `omero`
  (one channel, label `Ex_647_Em_690`, colour `ff00ff`, window 0 to 1, which is not a usable
  display range). Scales `z 2.0, y 1.8, x 1.8` micrometer at level 0, doubling to
  `32.0, 28.8, 28.8` at level 4. Responses carry `Access-Control-Allow-Origin: *` (GET, HEAD),
  so a browser can read it. One level-4 chunk is 60 to 140 kB.
- DANDI 000243 store: the URL answers, but it is no longer the store the upstream opened.
  `.zattrs` and `.zgroup` are 404; `zarr.json` is an OME-Zarr **0.6** group on **Zarr v3**:
  axes `z y x` in millimeter, two coordinate systems (`intrinsic`, `nifti:sform`) joined by an
  affine, six levels from `(900, 1100, 1800)` to `(29, 35, 57)` `int16`, every level one shard
  with `64^3` inner chunks (blosc-zstd). `Access-Control-Allow-Origin: *`. The upstream's
  `zarr.open_group(FSStore(url))` (zarr-python 2) cannot open it any more.
- ngff-zarr 0.55.0 (this checkout, `test` pixi environment, obstore) reads both with
  `from_ome_zarr(url)`: AIND opens in about 3 s and one level-4 slice reads in 0.6 s; DANDI
  opens in about 1 s and level 5 reads in 0.4 s. Both come back as
  `ngff_zarr.v06.zarr_metadata.Metadata`.
- Neither store is ours. The DANDI one has already changed format once.

### The documentation build

- `docs/conf.py`: Sphinx with `myst_parser`, `autodoc2`, `sphinx_design`, `sphinx_copybutton`,
  `sphinxext.opengraph`, furo. `myst_enable_extensions = ["colon_fence", "fieldlist"]`,
  `myst_heading_anchors = 3`. `exclude_patterns` already leaves out `plans` and `roadmap`.
- Pages are flat Markdown files in `docs/`, each starting with two SPDX comment lines
  (`Copyright (c) Fideus Labs LLC`, `MIT`) and an emoji in the title; `docs/index.md` lists
  them in one `toctree`.
- Dependencies: the `docs` extra in `py/pyproject.toml` (pinned ranges: `sphinx>=7.4.7,<8`,
  `myst-parser>=3.0.1,<4`, `furo>=2024.7.18,<2025`, ...), which is also the pixi feature `docs`
  (environment `docs`, `no-default-feature = true`, so ngff-zarr itself and matplotlib are not
  in it) and what Read the Docs installs (`.readthedocs.yaml`: `pip install py[docs]`,
  Python 3.11, Ubuntu 22.04). `py/pixi.lock` resolves it to Python 3.14.5, Sphinx 7.4.7,
  myst-parser 3.0.1, docutils 0.21.2. `docs/requirements.txt` repeats the names unpinned.
- Tasks: `pixi run build-docs` (`make html` in `docs/`, defined for linux-64 and macOS only)
  and `pixi run dev-docs` (`sphinx-autobuild`). No CI workflow builds the docs; Read the Docs
  does. The `docs` pixi environment is not installed in the sandbox (`test` and `lint` are).
- `docs/pyodide.md` documents ngff-zarr on Pyodide and says JupyterLite's Pyodide kernel
  enters every cell through a promising entry point, "so nothing is needed there". It also
  says the browser configuration of the itkwasm downsampling "has not been exercised end to
  end yet" and names two switches if a browser raises a `Worker` error.
- prek hooks (`.pre-commit-config.yaml`): `check-added-large-files` and `codespell` exclude
  `py/examples/*.ipynb` ("Example notebooks are stored with their outputs, figures
  included"); `ruff-format` also formats Python blocks in Markdown; `check-json`,
  `end-of-file-fixer`, `trailing-whitespace` apply to new files.
- Prior art for a notebook in the repository: `py/examples/itk_elastix_transform_resample_s3.ipynb`
  (1.6 MB, stored with outputs, linked from `docs/itk.md` by its GitHub URL, not rendered).

### ngff-zarr on Pyodide

- `py/ngff_zarr/_js_zarr.py`: zarr I/O goes through the `@fideus-labs/ngff-zarr` JS package,
  imported from `config.js_package_url` (`https://esm.sh/@fideus-labs/ngff-zarr@0.39.0/browser`)
  and `https://esm.sh/zarrita@0.7.5` unless the host registered `ngff_zarr_js`. Blocking on a
  promise uses `pyodide.ffi.run_sync` and raises a `RuntimeError` naming the browsers when
  `can_run_sync()` is false.
- The Node harness (`py/test/pyodide/`) pins `pyodide` 314.0.7 (Python 3.14) and runs in CI.
- PyPI has ngff-zarr 0.55.0, the version of this checkout; `py/` has not changed since the
  bump commit. Its metadata keeps `zarrista` and `psutil` off Emscripten and adds
  `pyodide-pool`.
- esm.sh, the jsDelivr Pyodide CDN and PyPI's simple index all answer with
  `Access-Control-Allow-Origin: *`.

### Sphinx extensions for the interactive part (PyPI metadata, 2026-12-16)

- `jupyterlite-sphinx` 0.23.0 (2026-08-11): needs `jupyterlite-core>=0.2,<0.9`, `sphinx>=4`,
  `docutils`, `jupyter-server`, `jupyterlab-server`, `nbformat`. Directives `jupyterlite`,
  `notebooklite`, `replite`, `voici`, `try_examples`. The directives take an `.ipynb` or a
  MyST Markdown notebook (`.md`); options `:width:`, `:height:`, `:prompt:`, `:new_tab:`,
  `:new_tab_button_text:`. Configuration: `jupyterlite_contents`, `jupyterlite_ignore_contents`,
  `jupyterlite_dir`, `jupyterlite_config`, `jupyterlite_overrides`,
  `jupyterlite_bind_ipynb_suffix` (on by default: it takes over `.ipynb` sources),
  `jupyterlite_silence`, `jupyterlite_build_command_options`, `strip_tagged_cells` (drops
  cells tagged `jupyterlite_sphinx_strip` from the notebooks it publishes).
- `jupyterlite-pyodide-kernel`: 0.9.0 (2026-12-15) needs `jupyterlite-core>=0.9`, which
  jupyterlite-sphinx 0.23.0 excludes. The line that fits is 0.8.x (0.8.8, 2026-12-08, with
  `jupyterlite-core` 0.8.8).
- `myst-nb` 1.4.0 (2026-03-02): `myst-parser>=1.0.0`, `sphinx>=5`, plus `ipykernel`,
  `nbclient`, `jupyter-cache`. Compatible with the pinned Sphinx 7.4 and myst-parser 3.
- Newest elsewhere: Sphinx 9.2.0 (Python >= 3.13), myst-parser 5.2.0 (Sphinx >= 8), furo
  2025.12.19. The repository pins older lines; this task does not need to move them.

### Feasibility spike: ngff-zarr in JupyterLite, in a real browser (2026-12-16)

Done outside the repository, in `/tmp/spike`: a `uv` virtual environment with
`jupyterlite-core` 0.8.8, `jupyterlite-pyodide-kernel` 0.8.8 and `jupyterlite-sphinx` 0.23.0,
a site from `jupyter lite build`, served on localhost and driven with `playwright-core` 1.64.1
and the sandbox's Chromium (headless, Chrome 156). Nothing from it is in the repository.

- The 0.8.8 kernel loads **Pyodide 314.0.8** (Python 3.14.2) from jsDelivr, the release line
  the Node harness tests (314.0.7). Its distribution has matplotlib 3.10.8, numcodecs 0.15.1,
  numpy 2.4.6, scipy, pillow, micropip, jsonschema 4.26.0 and `rpds-py`; it has no dask,
  itkwasm, tifffile or pooch (dask and itkwasm come from PyPI with ngff-zarr).
- `%pip install -q ngff-zarr matplotlib` (piplite) installs ngff-zarr 0.55.0 and its
  dependencies from PyPI in about a second on a warm network. `pyodide.ffi.can_run_sync()` is
  `True` in a cell: JSPI works in the kernel's worker, as `docs/pyodide.md` says.
- **A defect stops "Run All" at the first read.** The cell with the first `from_ome_zarr`
  prints its results and then shows `JsException: Error: Input contains an empty iterator.`;
  the kernel reports the cell as failed and JupyterLab does not run the cells after it.
  Cause, read from the sources:
  1. `JsArrayAdapter.to_dask()` calls `dask.array.from_array(self, ...)`, and dask asks the
     adapter for a zero-size block (`x[0:0, ...]`) to learn the array type, once per level.
  2. `JsArrayAdapter._fetch` passes that to `zarrGet`; zarrita's chunk iterator throws
     `Input contains an empty iterator.` for an empty selection, so the promise rejects.
  3. `_block_on` raises `OSError`, dask catches it and falls back: the data is right.
  4. But Pyodide's event loop (`pyodide/webloop.py`, `_decrement_in_progress`) treats a
     future whose only done-callback is its own as an unhandled exception and calls the loop's
     exception handler. Under Node that prints to stderr. In the kernel it reaches IPython's
     `excepthook`, which records a traceback, and the kernel answers the cell with an error.
  Five calls for the five AIND levels were counted. The Node harness cannot see this: nothing
  there fails on a line of stderr.
- With `_fetch` patched in the notebook to answer a zero-size selection with
  `np.empty(shape, dtype)` and no JavaScript call, the same notebook ran clean, zero calls of
  the hook, in about 20 s:

  | Step | Result |
  |------|--------|
  | AIND (0.4, Zarr v2) from S3 | open 3.2 s, one level-4 slice 0.5 s |
  | matplotlib `imshow` with `extent` from the scale, `plt.show()` | inline PNG, backend `matplotlib_inline` |
  | DANDI (0.6, sharded Zarr v3) from S3 | open 0.7 s, level 4 `(57, 69, 113)` in 0.5 s |
  | `to_multiscales` 256 x 256, `[2, 4]`, `ITKWASM_GAUSSIAN` | 1.5 s, then 1.6 s to compute level 2; one `RuntimeWarning` from `itkwasm_downsample_emscripten` (`JsProxy.as_object_map() is deprecated`) on stderr |
  | `ITKWASM_BIN_SHRINK`, `ITKWASM_LABEL_IMAGE` | work |
  | `to_ome_zarr` to `/tmp/x.ome.zarr` (0.5), read back | 0.2 s, 28 files |
  | `to_ome_zarr` to `/tmp/x.ozx`, read back | 0.15 s |
  | `version="0.4"`; `chunks_per_shard=2` (13 files, not 28) | work |
  | `from_ome_zarr(dict)` of a 0.4 store | works |
  | `to_ome_zarr(dict, ...)` | `TypeError`, by design: writes go to directory paths |
  | `from_ome_zarr(url, validate=True)` | `ModuleNotFoundError: jsonschema`: install it first |

- Requests went to the site itself, jsDelivr (Pyodide and its packages), PyPI, esm.sh (121
  requests for the JS package) and the two S3 buckets. The page needs all of them.
- The browser loads **two** zarrita releases: `zarrita@0.7.5` from `ZARRITA_URL` in
  `_js_zarr.py` and `zarrita@0.7.7`, which esm.sh resolves for the JS package. The comment
  beside the pin says both resolve to one module instance; in a browser they do not. Reads and
  writes worked all the same. Not part of this task; worth an issue.
- `window.jupyterapp` is not exposed by JupyterLite 0.8, so a browser check drives the user
  interface (the Run menu, or Shift+Enter per cell) and reads prompts and outputs from the DOM.
- Installing `jupytext` into the environment that builds the site also adds jupytext's
  JupyterLab extension to it (jupyterlite collects every lab extension it finds).
- A site with one notebook is 70 MB (`lab`, `notebooks`, `repl`, `tree`, `edit`, `consoles`).

### The defect under the Node harness: a test that is red before the fix

`node run.mjs <wheel> <script.py>` runs any script in the harness. A probe that replaced
`sys.excepthook` with a recorder, wrote a one-level store, opened it by path and by URL:

| Wheel | `handle[0:0, 0:0]` | `sys.excepthook` calls |
|-------|--------------------|------------------------|
| this checkout, unchanged | raises `OSError: Error: Input contains an empty iterator.` | 3 (one for the direct read, one for each `from_ome_zarr`) |
| with the zero-size answer in `_fetch` | returns an array of shape `(0, 0)` | 0 |

- The hook is `sys.excepthook`, not the loop's exception handler: a recorder set with
  `loop.set_exception_handler` counted 0 on both wheels. Pyodide reports the rejected promise
  through `sys.excepthook` from a callback of the event loop, so the count is read after the
  script has yielded to the loop (`await asyncio.sleep(...)`; the harness runs the script with
  `runPythonAsync`, so a top-level `await` is allowed).
- Every rejected promise that `_block_on` waits on is reported this way, whether or not Python
  handles the `OSError`. The zero-size read is the one that happens on every open. An
  alternative, settling the promise in JavaScript so that no rejection crosses `run_sync`,
  would cover all of them; it is a wider change to `_block_on` and was not tried.
- Under Node the itkwasm wrapper needs the harness's shim
  (`js_package.config = JsPackageConfig(os.environ["NGFF_ZARR_ITKWASM_MODULE"])`, as
  `test_pyodide.py` sets it); a script without it fails with `Worker is not defined`.
- `py/test/test_js_zarr.py` already tests the bridge natively with subclasses of
  `JsArrayAdapter` that fake the JavaScript side, so the zero-size answer can have a native
  unit test as well.

### Sphinx integration spike (a copy of `docs/` in `/tmp/spike/repo`)

Versions that resolved together on Python 3.14: Sphinx 7.4.7, myst-parser 3.0.1, furo 2024.8.6,
docutils 0.21.2, myst-nb 1.4.0, jupyterlite-sphinx 0.23.0, jupyterlite-core 0.8.8,
jupyterlite-pyodide-kernel 0.8.8, jupytext 1.19.8, nbclient 0.11.0, ipykernel 7.4.0.

- Baseline build of the copy: 15 s, one warning, which `main` already has
  (`rfc5.md:76: Unknown source document 'validation/overview' [myst.xref_missing]`).
- With `"myst_parser"` replaced by `"myst_nb"` and `"jupyterlite_sphinx"` added, plus one
  lesson written as a MyST-NB text notebook: 22 s, the same single warning. Every existing page
  built as before (autodoc2's MyST output included).
- One `.md` file gives both things:
  - the page: prose, code, and the outputs myst-nb got by running it at build time on CPython
    (the dask array's HTML repr and a matplotlib PNG), plus a button from
    ```` ```{notebooklite} reading.md ```` with `:new_tab: True`, which opens
    `../lite/notebooks/index.html?path=tutorial/reading.ipynb`;
  - the notebook in the JupyterLite site (`lite/files/tutorial/reading.ipynb`), converted by
    jupytext.
- `strip_tagged_cells = True` drops Markdown cells delimited with
  `+++ {"tags": ["jupyterlite_sphinx_strip"]}` from the published notebook, so the button and
  MyST-only blocks (admonitions) stay on the page and out of JupyterLite.
- A code cell tagged `remove-cell` is hidden on the page and kept in the notebook. That is
  where the Pyodide-only install goes; this form runs on both interpreters:

  ```python
  import sys

  if sys.platform == "emscripten":
      import piplite

      await piplite.install(["ngff-zarr", "matplotlib"])
  ```

  `%pip install` would also run during the docs build, against the build environment.
- Kernel name: with `kernelspec.name: python3` in the front matter JupyterLite opens a
  "Select Kernel" dialog. With `name: python` (the Pyodide kernel's name) it starts at once,
  and `nb_kernel_rgx_aliases = {"python": "python3"}` in `conf.py` lets myst-nb run the same
  file with ipykernel at build time. Both verified.
- Bundling the checkout: `jupyterlite_build_command_options = {"piplite-wheels": "<wheel>"}`
  puts the wheel in `lite/pypi/` and in piplite's index, and `piplite.install(["ngff-zarr"])`
  takes it from the site even though PyPI has the same version: the browser requested
  `lite/pypi/ngff_zarr-0.55.0-py3-none-any.whl?sha256=...` and no ngff-zarr file from PyPI.
  With a wheel that has the fix, "Run All Cells" in the Notebook app ran the lesson to the end
  in 11 s, figure included, no error.
- `jupyterlite_content_dir = "_build/jupyterlite_contents"` keeps the staged notebooks out of
  the source tree; `make clean` then removes them with the doctrees. Deleting the staging
  directory alone, while Sphinx's doctrees say the page is up to date, publishes a site without
  the notebook ("File Load Error ... does not exist").
- `sphinxext.opengraph` draws social cards when matplotlib is importable. The docs
  environment has no matplotlib today; once the lessons need it, the cards would start to be
  generated, with a font warning for every emoji in a page title.
- The spike's virtual environment had no `pip` (uv does not seed it); the wheel there was
  built with `uv build --wheel`. AGENTS.md's command for the harness is
  `pip wheel py/ -w py/dist --no-deps`. The pixi `lint` feature adds `pip` explicitly, which
  suggests the pixi environments do not have it by default.

### How jupyterlite-sphinx 0.23.0 builds (read from its source)

- At `build-finished`, for an HTML builder, it runs `jupyter lite build` into
  `<outdir>/lite` with `--lite-dir <srcdir>` and all six apps.
- A directive argument ending in `.md` is read with `jupytext` (an `ImportError` asks for
  `jupyterlite-sphinx[markdown]` when it is missing) and written as `.ipynb` under
  `<srcdir>/_contents/`, the staging directory; an `.ipynb` is copied there. So `docs/_contents/`
  and `docs/.jupyterlite.doit.db` appear in the source tree during a build.
- With `jupyterlite_bind_ipynb_suffix` left on it registers `.ipynb` as a Sphinx source suffix.
- In-page live cells are not an option: `thebe-lite` 0.5.0 (2025-01-28) pins
  `@jupyterlite/pyodide-kernel` 0.4.7, and `sphinx-thebe`'s last release is 0.3.1 (2024-02-07).

### The API the lessons use (this checkout, 0.55.0)

- `to_ngff_image(data, dims=, scale=, translation=, name=, axes_units=, channel_names=)`.
- `to_multiscales(data, scale_factors=128 | [2, 4] | [{"x": 2, ...}], method=, chunks=, orientation=, ...)`;
  default method `ITKWASM_GAUSSIAN`, default chunks 128 (3D) or 256 (2D). On Pyodide the
  `ITKWASM_GAUSSIAN`, `ITKWASM_BIN_SHRINK` and `ITKWASM_LABEL_IMAGE` methods work; `ITK_*` do not.
- `to_ome_zarr(store, multiscales, version=None, chunks_per_shard=None, **kwargs)`: writes
  OME-Zarr 0.5 by default (`zarr.json`, chunks under `scale0/image/c/...`); a path ending in
  `.ozx` writes the RFC-9 zip; `compressor=` (Zarr v2) and `compressors=` (v3) take gzip, zstd
  or blosc; a `dict` or a URL is not a write target.
- `from_ome_zarr(store, validate=False, version=None, ...)`: a path, a URL, an `.ozx` or a
  key-to-bytes mapping. `validate=True` needs `jsonschema` (the `validate` extra; in the
  Pyodide distribution as 4.26.0 with `rpds-py`).
- `NgffImage`: `data` (dask), `dims`, `scale`, `translation`, `axes_units`, `axes_orientations`.
  `NgffMultiscales`: `images`, `metadata` (`axes`/`coordinateSystems`, `datasets`, `omero`),
  `method`, `scale_factors`.
- `codec_from_name`, `get_available_codecs` in `ngff_zarr.codecs` give numcodecs compressors.
- Names to write: `from_ome_zarr`, `to_ome_zarr` (AGENTS.md). `docs/quick_start.md` and
  `docs/python.md` still show `to_ngff_zarr`; not this task's to change.

### The review of the first plan (2026-12-17)

- Question 1 (attribution): confirmed as planned. Lessons written anew, the 2023 tutorial
  credited on the index page, the repository's MIT SPDX lines on the lesson files. The other
  pages carry them as two HTML comments at the top
  (`<!-- SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC -->`,
  `<!-- SPDX-License-Identifier: MIT -->`); `docs/conf.py` and `test_pyodide.py` carry them
  as `#` comments; `py/test/pyodide/run.mjs` and `scripts/fabro/sync.sh` have none.
- Question 2 (run the lessons at build time, or commit executed notebooks): the answer reads
  "the first 2." Read as "the first", the option the plan already took. No reading of it
  selects the second option; the plan's open questions name the reading so that the reviewer
  can correct it.
- Question 3 (the browser check in CI): "create a patch to apply manually to update the ci
  workflow". Researched below.

### Handing a workflow change over as a patch (2026-12-17)

The rule and its reason:

- `docs/development.md`, "Run a workflow": "A run pushes with a token that may not change
  files under `.github/workflows/`. A task that needs a workflow file changed hands the change
  over as a patch in its plan directory, for a person to apply."
- `fidfab/AGENTS.md` ("Fabro constraints we have learned"): GitHub rejects such a push from a
  token without the Workflows permission, and Fabro pushes with every checkpoint, so a
  workflow file left in the tree blocks that push and every later one. "Leave those files
  alone in a run." Prior art: `fidfab/docs/plans/2026-12-07-fabro-ci-version/workflows.patch`
  (a `git diff` of `.github/workflows/`, applied with `git apply`), whose plan has a
  hand-over section, shows the patched job by "running the patched job's steps on a scratch
  copy, not by an Actions run", and lists "the patch is applied" as outside a run's reach.

The workflows the repository has (hand-written ones; the `*.lock.yml` files and
`agentics-maintenance.yml` are generated by gh-aw):

| File | What it runs | Notes |
|------|--------------|-------|
| `python.yml` | pytest on a pip install, four systems by two Pythons; the `pyodide` job (Node 26, the wheel, `node run.mjs`, then with `NGFF_ZARR_POOL=1`) | No path filter. `actions/checkout@v4`, `setup-python@v6`, `setup-node@v4`. |
| `python-pixi.yml` | `pixi run -e <env> test` for the locked environments | `prefix-dev/setup-pixi@5185adf...` with `pixi-version: v0.70.2`, `manifest-path: ./py/pyproject.toml`, `environments:`, `frozen: true`. |
| `typescript.yml` | `npm ci`, build, `npx playwright install --with-deps`, `npm run test:all` in `ts/` | Node 24, npm cache keyed on `ts/package-lock.json`, `upload-artifact@v4` on failure. |
| `mcp-ci.yml` | MCP tests and type check | `pixi run --frozen -e <env> <task>`. |
| `prek.yml` | every prek hook on all files | `permissions: contents: read`, a `concurrency` group, checkout pinned by SHA (`de0fac2e...`, v6.0.2) with `persist-credentials: false`. |
| `fabro.yml` | the `.fabro/` sync and validation | The one with a path filter (`paths: &paths` on `push`, `*paths` on `pull_request`, its own file in the list), `permissions`, `concurrency`, a header comment that says why the job exists. The model for a single-purpose workflow. |

- None of them builds the docs or runs anything in `docs/`. There is no `ci.yml`: "the ci
  workflow" has no single file to mean.
- `docs/development.md`, "Testing", says of the harness that "the `pyodide` job of the Python
  workflow runs it in CI". A like sentence for the tutorial would be true only once the patch
  is applied.

A trial in a scratch clone (`git clone --no-hardlinks /workspace /tmp/patchcheck`, removed
afterwards; the workspace was not touched):

| Step | Result |
|------|--------|
| New file `.github/workflows/docs.yml`, `git add -N`, `git diff -- .github/workflows/` to a file under `docs/plans/task/`, `git reset`, remove the file | A patch with `new file mode 100644`, `--- /dev/null`, one hunk of `+` lines; `git status --short -- .github` empty afterwards |
| `git apply --check`, `--stat`, `--numstat` on it | Applies; one file, 28 insertions |
| `prek run --files <the patch>` (the `lint` environment's `prek`) | Every hook that takes the file passes (large files, merge conflicts, private key, end of file, line endings, trailing whitespace, codespell); the file's SHA-256 is unchanged. `check-yaml` does not take a `.patch` file |
| The patch applied, `prek run --files .github/workflows/docs.yml` | `check-yaml` passes (the file uses a YAML anchor for `paths`, as `fabro.yml` does), with whitespace, end of file and codespell |
| For contrast, a patch that inserts a job in the middle of `python.yml` | One context line is a single space (a blank line of the file). `trailing-whitespace` fails and rewrites the patch. `git apply --check` still accepts the rewritten patch, but `pixi run lint` would modify a file on its first pass |

What follows from it:

- A patch that only adds a file has no context lines: no hook rewrites it, and it applies as
  long as the file does not exist, whatever happens to the other workflows.
- The patch can be made in a scratch clone and written into the workspace's plan directory,
  so the workspace's `.github/` is never written to.
- The YAML is only checked once the patch is applied, so that check belongs in a scratch
  clone.

What the sandbox has for checking a workflow: `shellcheck`, `prek` (in the `lint`
environment), Node 26.15.0, the Playwright browsers (`~/.cache/ms-playwright`: chromium-1248,
firefox, webkit). It has no `actionlint`, `zizmor` or `yamllint`, and `ts/node_modules` is not
installed (`ts/package.json` asks for `@playwright/test` `^1.58.1`). The `py` pixi
environments present are `test` and `lint`; `docs` is not.

### Found while implementing (2026-12-17)

- **jupyterlite-sphinx 0.23.0 empties its staging directory at every build.** Its
  `config-inited` handler (`inited`) removes `jupyterlite_content_dir` and creates it again;
  the `notebooklite` directive fills it while a page is read. A page Sphinx finds up to date
  is not read, so a second `make html` with no change published a site with no notebook at
  all: `docs/_build/html/lite/files/` did not exist after it (tried with the stub lesson).
  The planning spike only saw this after deleting the directory by hand. `docs/conf.py` now
  has an `env-get-outdated` handler that returns the lessons whose notebook is not staged, so
  that they are read again.
- That makes every build read every lesson, and with `nb_execution_mode = "auto"` reading is
  running: every build, incremental ones and each rebuild of `dev-docs` included, would run
  all the lessons against S3. `"cache"` (jupyter-cache under `_build/.jupyter_cache`) runs a
  lesson when its code cells changed and otherwise takes the outputs from the cache: the
  second build of the stub took 5 s, with `Using cached notebook`. A clean build has no cache
  and runs everything, which is what Read the Docs and the CI job do. A failed run is not
  cached. jupyter-cache keys a lesson on its code cells and kernelspec only, so it does not
  see a change in ngff-zarr itself. Found in review: `docs/conf.py` now names the cache
  `_build/.jupyter_cache/<digest of py/ngff_zarr>` (`nb_execution_cache_path`) and removes
  the others. A change to the package changes the setting, Sphinx reads every page again,
  and every lesson runs in the empty cache.
- **A write to the working directory of a JupyterLite kernel goes through the contents
  manager.** The kernel's working directory is `/drive/<the notebook's directory>`, a
  filesystem backed by JupyterLite's contents API. `to_ome_zarr("stub.ome.zarr", ...)` there
  worked, but every directory was made as "Untitled Folder N" and renamed, and each step
  asked the server for an `api/contents/.../all.json` that does not exist: 30 requests
  answered 404 for a three-level 64 x 64 image, and the store stays in the reader's
  IndexedDB. On Read the Docs those would be requests to the documentation host. A directory
  from `tempfile` is `/tmp/...` on Pyodide, in memory, with no request, and the same call on
  CPython. The lessons write there.
- myst-nb runs a notebook in the directory of its source file unless
  `nb_execution_in_temp = True`. With it the stub ran in `/tmp/tmp...` and the source tree
  stayed clean.
- The browser check can tell when a run is over without looking at every cell: Notebook 7
  shows `.jp-Notebook-ExecutionIndicator` with `data-status` `busy` or `idle` and the text
  "Executed n/m cells". The stub lesson (S3 read, figure, downsampling, write, read back) ran
  in 16 s in headless Chromium, the page load included.
- The page's button opens `../lite/tree/../notebooks/index.html?path=tutorial/reading.ipynb`
  (the form jupyterlite-sphinx writes); it resolves to `lite/notebooks/index.html?path=...`.
- `pixi install -e docs` with the new extra resolved Python 3.12.16 (the default feature
  brings conda's matplotlib, which holds Python back), Sphinx 7.4.7, myst-parser 3.0.1,
  myst-nb 1.4.0, jupyterlite-sphinx 0.23.0, jupyterlite-core and the Pyodide kernel 0.8.8.
  In `py/pixi.lock` only the `docs` environment changed (358 to 1217 package entries over the
  five platforms); `default`, `test`, the three `test-py3xx`, `test-zarr2`, `lint` and `data`
  list the same packages as before.

- **ngff-zarr does not write gzip on Pyodide.** `to_ome_zarr(..., compressors={"name": "gzip", ...})`
  and `version="0.4", compressor={"id": "gzip", ...}` raise
  `OSError: ... zarrSet worker-accelerated write failed`; the JavaScript cause is
  `CodecPipelineError: Failed to encode chunk via codec "gzip"` from `Unsupported: gzip encode`.
  No compression, zstd and blosc write and read back. Seen in Chromium (the structure
  lesson's first run) and under the Node harness. Reading gzip is unaffected.
  `docs/pyodide.md` did not list it under "What does not". `py/test/pyodide/test_pyodide.py`
  now checks both halves: the write raises, and a gzip store reads back by path and by URL.
- ruff's Markdown formatting (the `ruff-format` hook) leaves ```` ```{code-cell} python ````
  blocks alone, and `prek run --all-files` only sees tracked files: the lessons' code is not
  checked by the hooks.
- `numcodecs.Zstd().decode` works on Pyodide, so a chunk can be decoded by hand in a lesson.
  `from_ome_zarr` reads a `dict` of a Zarr v3 store there too, and `zipfile` reads an `.ozx`.
- DANDI 000243 is "MRI of human ex vivo brainstem" (Johnson, Calabrese, Ghosh, 2022), CC BY
  4.0. The AIND bucket is "Allen Institute for Neural Dynamics - Mouse Neuroanatomy and
  Physiology Data" in the Registry of Open Data on AWS, CC BY 4.0.
- The AIND store keeps one chunk per `z` plane at every level (`(1, 1, 1, 2560, 1850)` at
  level 2), so a read along `z` fetches a whole plane per pixel: the reading lesson's example
  of why the chunk shape matters. Its translations are all zero.
- The DANDI brainstem at level 3 is `(113, 138, 225)` `int16`, 7 MB, read in under a second.
  Background sits near 1000 and tissue (`> 3000`) is a quarter of the voxels, from about
  4000 to 30000: a window from the 2nd to the 99.5th percentile of the tissue is 4,897 to
  29,050. Its chunks are cubes of 64 voxels, so a 160 by 160 region of one plane at level 1
  touches nine. Its metadata names two coordinate systems, `intrinsic` and `nifti:sform`,
  joined by an affine, and no anatomical orientation.
- `to_multiscales` with no scale factors (or an integer) reads the scale: it leaves an axis
  with coarse spacing alone until the others have caught up, and it stops when a level is
  down to one chunk. A list of integers scales every axis alike. The translation of each
  level moves by half the growth of a voxel (0, 0.25, 0.75, 1.75 for a scale of 0.5 and
  factors 2, 4, 8), which keeps the levels over the same extent.
- On a label image with ids 20 to 240, a factor of 4 leaves 189 distinct values with
  `ITKWASM_GAUSSIAN`, 113 with `ITKWASM_BIN_SHRINK` and the original 12 with
  `ITKWASM_LABEL_IMAGE`, natively and on Pyodide alike.
- Notebook 7 in JupyterLite honours `jupyter: {source_hidden: true}`: a solution shows as a
  placeholder with the first line of the cell and "Click to expand".
- `jupytext --to ipynb --set-kernel python3 <lesson>.md` turns a lesson into a notebook for
  a local Jupyter, and `--execute` ran one from top to bottom: the recipe on the tutorial's
  index page.
- `-D nb_execution_mode=off` (through `make html O="..."`) builds the site without running a
  lesson, in seconds. MyST-NB then takes the lexer of the cells from
  `kernelspec.language`, so the lessons declare it; otherwise every cell warns
  (`myst-nb.lexer`). The kernel metadata is part of jupyter-cache's key: changing it runs
  every lesson again.

## Technical Decisions

The decisions and their reasons are in `task_plan.md` ("Decisions Made"). Alternatives that
were looked at and dropped:

| Alternative | Why not |
|-------------|---------|
| In-page live cells with `sphinx-thebe` / `thebe-lite` | `thebe-lite` pins a Pyodide kernel from early 2025; ngff-zarr needs Pyodide 314 and JSPI. |
| Notebooks committed as `.ipynb` with their outputs, rendered without execution | Deterministic builds, but megabytes of base64 figures in git that every re-run rewrites, and JSON diffs nobody reviews. The repository's one stored notebook (`py/examples/`) is 1.6 MB. |
| Plain MyST pages plus separately written notebooks | Two copies of every code block to keep in step. |
| No build-time execution (jupyterlite-sphinx only, pages without outputs) | A tutorial about visualization whose pages show no figure, and nothing that runs the code when the docs are built. |
| Wait for a release with the fix and install from PyPI | The notebooks could not be verified in this run, and the `latest` docs would be broken until a release. |
| A pytest that runs the lessons | The suite makes no request to a third-party server today (`test_remote_zarrista.py` serves its own data); the docs build already runs every lesson and fails on an error. |
| The migration to mystmd (`myst.yml`) | The site is Sphinx on Read the Docs with autodoc2 API pages; a different project. |
| Editing `.github/workflows/` on the branch | GitHub refuses the push of a run's token, at this checkpoint and every later one. |
| A `docs` job added to `python.yml`, beside `pyodide` | It would run on every pull request (a job has no path filter of its own), and the patch would carry context lines: it stops applying when `python.yml` changes near them, and the `trailing-whitespace` hook rewrites it. Left to the reviewer as an open question. |
| Two jobs, one to build and one to check | The check needs the built site (70 MB with JupyterLite): either it is built twice or passed between jobs as an artifact. |
| Installing `actionlint` to lint the workflow | Not in the sandbox, and the workspace rule is not to install tools over the network. `check-yaml` and running the job's steps stand in for it. |
| The CI sentence in `docs/development.md` now, or as a hunk of the patch | Now, it would be false until the patch is applied. In the patch, it would add context lines on files this branch changes. The hand-over gives the sentence instead. |

## Issues Encountered

| Issue | Resolution |
|-------|------------|
| First browser run timed out waiting for `window.jupyterapp` | JupyterLite 0.8 does not expose it; drive the Run menu and read the DOM. |
| "Run All" stopped after the first `from_ome_zarr` cell | The zero-size read defect above; traced to `JsArrayAdapter._fetch`. |
| Notebook opened with a "Select Kernel" dialog | `kernelspec.name` must be `python` for JupyterLite; alias it to `python3` for the build. |
| Rebuilt site had no notebook after the staging directory was deleted by hand | Stage under `_build/` so that one clean removes both. |
| Node probe failed with `Worker is not defined` | The probe downsampled without the harness's itkwasm shim; not a finding about the fix. |
| A loop exception handler recorded nothing under Node | The report goes through `sys.excepthook`; record that instead. |
| `trailing-whitespace` rewrote a trial patch that edits an existing workflow | A blank context line is one space. A patch that adds a new file has none. |

## Resources

- Upstream tutorial: <https://github.com/InsightSoftwareConsortium/GetYourBrainTogether/tree/main/HCK02_2023_Allen_Institute_Hybrid/Tutorials/WorkingWithOMEZarrNGFF>
- jupyterlite-sphinx: <https://jupyterlite-sphinx.readthedocs.io/en/stable/configuration.html>,
  <https://jupyterlite-sphinx.readthedocs.io/en/stable/directives/notebooklite.html>
- MyST-NB: <https://myst-nb.readthedocs.io/>
- Pyodide 314.0.8 lock file: <https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide-lock.json>
- OME-Zarr specification: <https://ngff.openmicroscopy.org/>; validator:
  <https://ome.github.io/ome-ngff-validator/>
- In the repository: `docs/pyodide.md`, `py/ngff_zarr/_js_zarr.py`, `py/test/pyodide/run.mjs`,
  `py/test/pyodide/test_pyodide.py`, `py/test/test_js_zarr.py`, `docs/conf.py`,
  `py/pyproject.toml` (`docs` extra, pixi `docs` environment), `.readthedocs.yaml`.
- For the workflow patch: `docs/development.md` ("Run a workflow"), `fidfab/AGENTS.md`
  ("Fabro constraints we have learned"), `fidfab/docs/github-token.md`,
  `fidfab/docs/plans/2026-12-07-fabro-ci-version/` (the prior patch and its plan),
  `.github/workflows/fabro.yml`, `python.yml`, `python-pixi.yml`, `typescript.yml`,
  `.pre-commit-config.yaml`.
- Spike scripts, not in the repository and gone with the sandbox: the browser runner
  (`/tmp/spike/pw/run_nb.cjs`, about 100 lines: static server, Chromium, Run All from the
  menu, prompts and outputs read from the DOM) is the model for the check the plan adds.

## Visual/Browser Findings

- Screenshot of the JupyterLite Notebook app after "Run All Cells" on the spike lesson
  (`/lite/notebooks/index.html?path=tutorial/reading.ipynb`): the title and prose render, the
  three code cells carry execution counts 1 to 3, and the last one shows the matplotlib figure,
  a grey-scale coronal section of the mouse brain titled "level 4" with pixel axes. No dialog,
  no error output.
- The same lesson as a docs page: heading, the "Run this lesson in your browser" button, the
  page-only note, the dask array table (147.76 MiB, 262 chunks, `uint16`) and the figure.
