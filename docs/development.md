<!-- SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC -->
<!-- SPDX-License-Identifier: MIT -->
# 🔨 Development

Welcome! 👋 We're glad you're interested in contributing to ngff-zarr. Whether
you're fixing bugs, adding features, improving documentation, or helping with
testing, your contributions are greatly appreciated. 🎉

## 📜 Code of Conduct

Please read and follow our [Code of Conduct]. We are committed to providing a
welcoming and inclusive environment for everyone.

## 🗂️ Project overview

ngff-zarr is a multi-language implementation of the OME-NGFF Zarr
specification:

```text
ngff-zarr/
├── py/          # Python package (ngff-zarr)
├── mcp/         # Model Context Protocol server (ngff-zarr-mcp)
├── ts/          # TypeScript package (@fideus-labs/ngff-zarr)
├── docs/        # Documentation
├── fidfab/      # fidfab subtree: agentic development workflows (see below)
└── docker/      # Sandbox image for the fidfab workflows
```

### 🏛️ Core architecture

The central workflow follows this pattern across all implementations:

1. **Input → NgffImage** - Convert various formats to `NgffImage`
2. **NgffImage → NgffMultiscales** - Generate resolution levels via
   `to_multiscales()`
3. **NgffMultiscales → OME-Zarr** - Write to Zarr stores via `to_ome_zarr()`
4. **OME-Zarr → NgffMultiscales** - Read back via `from_ome_zarr()`

## 🚀 Getting started

### Prerequisites

Install [pixi] for environment management.

### Get the source code

```shell
git clone https://github.com/fideus-labs/ngff-zarr
cd ngff-zarr
```

### ⚙️ Install dependencies

Each package directory (`py/`, `ts/`, `mcp/`) carries its own pixi manifest.
Install the Python environments and the Git hooks, which are managed by
[prek]:

```shell
cd py
pixi install -a
pixi run prek-install
```

`prek install` reads `default_install_hook_types` from
`.pre-commit-config.yaml`, so it installs shims for both `pre-commit`
(linting and formatting) and `commit-msg` (commit message validation).

## 🔄 Contributing workflow

We use the standard [GitHub flow]:

1. 💬 **Open an issue first** - For significant changes, open a GitHub issue to
   discuss your proposal before starting work
2. 🍴 **Fork the repository** - Create your own fork
3. 🌿 **Create a branch** - Create a feature branch from `main`
4. ✏️ **Make changes** - Implement your changes with tests
5. 💾 **Commit** - Use Conventional Commit messages
6. 📤 **Push** - Push to your fork
7. 📬 **Open a pull request** - Submit a PR against `main`

### 📋 Pull request guidelines

- ✅ **CI must pass** - All checks must be green before merge
- 💬 **Be responsive** - Please respond to review comments in a timely manner
- ⏳ **Be patient** - Reviews may take time; we appreciate your patience
- 🤖 **Copilot reviews** - GitHub Copilot may flag false positives; if you
  believe a suggestion is incorrect, leave a comment explaining why and
  resolve as appropriate

## 📝 Commit messages

We follow the [Conventional Commits] standard. All commit messages are
validated by Commitizen hooks, which run via prek.

### 📐 Format

```text
<type>(<scope>): <description>

[optional body]

[optional footer]
```

### 🏷️ Types

- ✨ `feat` - New feature
- 🐛 `fix` - Bug fix
- 📖 `docs` - Documentation changes
- 🎨 `style` - Code style changes (formatting, etc.)
- ♻️ `refactor` - Code refactoring
- ⚡ `perf` - Performance improvements
- 🧪 `test` - Adding or updating tests
- 🏗️ `build` - Build system changes
- 🔧 `ci` - CI/CD changes
- 🧹 `chore` - Maintenance tasks

### 🎯 Scopes (optional but recommended)

- 🐍 `py` - Python package (ngff-zarr)
- 🔌 `mcp` - MCP server package (ngff-zarr-mcp)
- 🟦 `ts` - TypeScript package (@fideus-labs/ngff-zarr)

### 💡 Examples

```bash
feat(py): add support for zarr v3 sharding
fix(mcp): handle missing metadata gracefully
docs: update installation instructions
chore(ts): update dependencies
```

### 🧙 Interactive commit helper

If you need help writing compliant commit messages, use the interactive CLI:

```bash
# From the repository root, for whichever package you are committing:
(cd py && pixi run commit)
(cd ts && pixi run commit)
(cd mcp && pixi run commit)
```

This will guide you through creating a properly formatted commit message.

### 🛡️ Commit message validation

The Git hooks automatically validate your commit messages. If a commit message
doesn't follow the Conventional Commits format, the commit is rejected with a
helpful error message.

### 🏷️ Version management

Each package is versioned independently. Check the current version of a
package with:

```bash
(cd py && pixi run version-check)   # Python package version
(cd ts && pixi run version-check)   # TypeScript package version
(cd mcp && pixi run version-check)  # MCP package version
```

## 🛠️ Development commands

All development uses pixi for consistent environments. Run the commands from
the corresponding package directory.

### 🐍 Python (`py/`)

```bash
cd py
pixi install -a                 # Install all environments
pixi run test                   # Run the test suite
pixi run lint                   # Run the prek hooks (ruff, codespell, ...)
pixi run build-docs             # Build the documentation
```

Run a single test with pytest directly, once `pixi run test` or
`pixi run download-test-data` has fetched the test data:

```bash
pixi run -e test pytest test/test_to_multiscales.py::test_downsamples_when_size_is_exactly_double_chunk
```

Run the package inside Pyodide, hosted by Node 25 or newer (JSPI on by
default; Node 24 needs `--experimental-wasm-jspi`). The harness installs the
built wheel with micropip, registers the `@fideus-labs/ngff-zarr` npm package
as the `ngff_zarr_js` module and runs `py/test/pyodide/test_pyodide.py`:

```bash
pip wheel py/ -w py/dist --no-deps        # from the repository root
cd py/test/pyodide && npm ci && node run.mjs
```

To run the downsampling and the reads of URL inputs on a
[pyodide-pool](https://github.com/fideus-labs/python-wasm-parallelism)
worker pool as well, set `NGFF_ZARR_POOL`: `NGFF_ZARR_POOL=1 node run.mjs`
(`NGFF_ZARR_POOL_SIZE` sets the worker count, default 4). The pool is the
JavaScript bundle in the `pyodide-pool` wheel that micropip installs with
`ngff-zarr`.

### 🔌 MCP server (`mcp/`)

```bash
cd mcp
pixi install -e dev             # Install the development environment
pixi run test                   # Run tests
pixi run typecheck              # Type checking (mypy)
pixi run format                 # Format code
pixi run lint                   # Run linting
```

### 🟦 TypeScript (`ts/`)

```bash
cd ts
pixi run install                # npm ci (once, and after lockfile changes)
pixi run test                   # Vitest suite
pixi run lint                   # Oxlint
pixi run fmt                    # Oxfmt
pixi run check                  # Format + lint + type check
pixi run build                  # Emit dist/
pixi run test-node              # Node tests against the built package
pixi run test-browser           # Playwright browser tests
```

The pixi tasks alias the npm scripts in `ts/package.json`, which run
[Vite+](https://viteplus.dev) (`vp`); `npm run <script>` works equally well,
except that the `test` and `test-all` tasks first download the test data
into _py/test/data_.

The browser tests that read from the Hugging Face Hub
(`ts/test/browser-npm/hf-network.test.js`) are skipped unless asked for, since
they need the network and repositories this project does not all own:

```bash
NGFF_ZARR_NETWORK_TESTS=1 pixi run test-browser
```

With `HF_TOKEN` set as well, one more test reads with the token and checks
that it is sent to the Hub alone. It reads `NGFF_ZARR_HF_PRIVATE_STORE`, the
`hf://` URI of a private OME-Zarr store the token may read, or else a public
store. Run them after a change to `ts/src/io/hf_store.ts`. Without the
network, `ts/test/browser-npm/hf-token.test.js` checks, in every browser, that
the token is not sent on to the CDN the Hub redirects to.

## 🧪 Testing

- 🐍 **Python**: pytest, with fixtures in `py/test/conftest.py`
- 🟦 **TypeScript**: Vitest (`vp test`), plus `node --test` against the built
  package and Playwright in real browsers
- 🔌 **MCP**: pytest with async patterns
- 🌐 **Pyodide**: `py/test/pyodide/run.mjs` runs `test_pyodide.py` in Pyodide
  under Node against the JavaScript package; the `pyodide` job of the Python
  workflow runs it in CI

Run the tests before submitting a pull request to ensure nothing is broken. ✅

## 🎨 Code style

### 🐍 Python

- 📏 **Line length**: 88 characters (Ruff standard)
- 📦 **Imports**: Absolute imports, grouped by standard/third-party/local
- 🔤 **Types**: Use type hints for public APIs
- 🏷️ **Naming**: `snake_case` for functions/variables, `PascalCase` for classes
- 📝 **Docstrings**: Required for public functions and classes
- 📚 **Examples**: In the documentation and in docstring examples,
  `import ngff_zarr as nz` and call `nz.from_ome_zarr`, `nz.to_multiscales`
  and so on, so that a reader can tell ngff-zarr from NumPy or matplotlib.
  Imports from a submodule, such as
  `from ngff_zarr.v06.zarr_metadata import Axis`, stay as they are.

Ruff, via the prek hooks, enforces the style automatically. Run
`cd py && pixi run lint` before committing.

### 🟦 TypeScript

- 🎨 **Style**: Oxfmt (80 char width, 2 space indent, semicolons, double
  quotes); `pixi run fmt` applies it
- 🔤 **Types**: Strict TypeScript compiler options, with `erasableSyntaxOnly`
  so Node can run the `.ts` sources directly
- 📦 **Imports**: relative imports keep their `.ts` extension; bare package
  names for dependencies; `node:` prefix for Node built-ins

## 📖 Build the documentation

If needed, build and update the documentation. This serves the docs locally
and rebuilds them as you edit:

```shell
cd py
pixi run dev-docs
```

To build the HTML once, without the auto-reloading server:

```shell
cd py
pixi run build-docs
```

The build does more than render the pages:

- It **runs the lessons** of the [tutorial](./tutorial/index.md) and puts
  their output and figures in the pages. A lesson that raises fails the build.
  Four of the five lessons read from public S3 buckets, so the build needs the
  network. The results are cached in _docs/\_build/.jupyter_cache_: a lesson
  runs again when its code changes, and every lesson runs again after a change
  to _py/ngff\_zarr_.
- It **builds a JupyterLite site** in _docs/\_build/html/lite_, with the wheel
  of your checkout in it. The **Run this lesson in your browser** button of a
  lesson opens the lesson there, so it runs the code you are working on and
  not the release on PyPI.

Read the Docs builds from a fresh clone, so it runs every lesson too, and an
error from a bucket fails its build. That is on purpose: the site never shows
a lesson that did not run. A failed build does not replace the pages Read the
Docs serves; build the version again from its dashboard once the bucket
answers.

To build without running the lessons, when you are offline or working on
other pages:

```shell
cd py
pixi run build-docs O="-D nb_execution_mode=off"
```

The lessons then show their code and no output.

### Check the lessons in a browser

The build runs the lessons on CPython. _scripts/docs/check_tutorial.mjs_ runs
them where a reader does: for every lesson in _docs/tutorial_, it opens the
lesson's page of the site you just built in headless Chromium, follows its
button **Run this lesson in your browser** and runs the notebook from top to
bottom on Pyodide. It fails when a lesson has no notebook or its button opens
another, when a cell raises or does not run, when a lesson draws no figure, or
when the notebook installed an ngff-zarr other than the wheel of the checkout.

```shell
cd ts
pixi run install                         # once: Playwright comes from ts/
pixi run npx playwright install chromium # once
pixi run node ../scripts/docs/check_tutorial.mjs                    # every lesson
pixi run node ../scripts/docs/check_tutorial.mjs --lesson reading   # one lesson
```

Node comes from the pixi environment of _ts/_, hence `pixi run`.

Run both after a change to a lesson, and after a change to the package that a
lesson could notice: the lessons are also a test of ngff-zarr on Pyodide in a
real browser.

### Write a lesson

A lesson is one MyST-NB file, _docs/tutorial/\<name\>.md_, listed in the
`toctree` of _docs/tutorial/index.md_. Start from an existing lesson. What
they have in common:

- The same code runs on CPython, when the docs are built, and on Pyodide, in
  the reader's browser. The first cell, tagged `remove-cell`, installs the
  packages with `piplite` on Pyodide only. No `%pip` and no shell commands:
  the build would run them.
- The button and everything in MyST-only syntax (admonitions, links to other
  pages) go in a Markdown cell tagged `jupyterlite_sphinx_strip`, which is
  left out of the notebook. The rest is plain Markdown, with full URLs for
  links, so that it reads well in Jupyter.
- A lesson writes to a scratch directory, never to the working directory: in
  JupyterLite that is the reader's notebook storage. Keep the
  `tempfile.TemporaryDirectory()` in a variable, `scratch`, and write to
  `Path(scratch.name)`. Python deletes the directory when the variable is
  replaced or the kernel stops. A directory from `tempfile.mkdtemp()` would
  stay in the system's temporary directory after every build.
- Remote reads stay at the coarse resolution levels, a few megabytes per
  lesson.
- ngff-zarr is imported as `nz` and called as `nz.to_multiscales`, in the
  code and in the text.
- Figures are made with matplotlib, with axes in physical units.
- A result the text relies on, such as pixels that come back unchanged, is
  checked with `assert` as well as printed: the build and the browser check
  fail only when a cell raises. Pair the levels of two images with
  `zip(..., strict=True)`, so that a missing level fails too.
- An exercise is a question followed by its solution in a code cell that is
  collapsed on the page and in the notebook (`hide-cell`, and
  `jupyter: {source_hidden: true}`).
- Code cells follow ruff's format. The `ruff-format` hook does not look
  inside `{code-cell}` blocks, so this is on you.

## 🗃️ Update the test data

The test data lives in the [ngff-zarr-test-data] dataset on Hugging Face,
pinned to a commit by the `download-test-data` task in _py/pyproject.toml_.
The dataset holds the data twice: as a tree of files, which its pull requests
review, and as _ngff-zarr-test-data.tar_, an archive of the tree. The task
downloads the archive with the [`hf` CLI] of the pixi `data` environment and
extracts it into _py/test/data_, then fetches the [oztest] conformance cases
from GitHub. One archive is one request, where the ~8,600 files of the tree
exceed the anonymous Hugging Face rate limit. The `test` tasks of _py/_ and
_ts/_ run it first. It downloads and extracts again only when the pinned
archive changes, so local edits under _py/test/data_, such as regenerated
baselines, stay until then. To download the data without running the tests:

```shell
cd py
pixi run download-test-data
```

New data arrives as a pull request on the dataset, then a pull request here
that pins it:

1. Put the new files under _py/test/data_, at the path they will take in the
   dataset (`input/` for inputs, `baseline/` for expected outputs, which
   `store_new_multiscales` in _py/test/\_data.py_ writes), and write the tests
   that read them.

2. Create a [Hugging Face account] if you have none, and log in:

   ```shell
   cd py
   pixi run -e data hf auth login
   ```

3. Open a pull request on the dataset with the new files, each at its path
   under _py/test/data_:

   ```shell
   pixi run -e data hf upload fideus-labs/ngff-zarr-test-data \
     test/data/input/my_image.nrrd input/my_image.nrrd \
     --repo-type dataset --create-pr \
     --commit-message "Add my_image.nrrd"
   ```

   Upload a folder, such as an OME-Zarr store, the same way. The command
   prints the URL of the pull request, which ends in its number `<N>`. Add
   more files to the same pull request with `--revision refs/pr/<N>` in place
   of `--create-pr`.

4. Repack the archive, which now holds the new files, and add it to the
   same pull request:

   ```shell
   pixi run pack-test-data
   pixi run -e data hf upload fideus-labs/ngff-zarr-test-data \
     test/data/ngff-zarr-test-data.tar ngff-zarr-test-data.tar \
     --repo-type dataset --revision refs/pr/<N> \
     --commit-message "Repack ngff-zarr-test-data.tar"
   ```

   The tests read only the archive, so without it CI tests the old data. The
   task packs everything under _py/test/data/input_ and
   _py/test/data/baseline_: remove any other new files there first.

5. Pin the dataset pull request: get its commit,

   ```shell
   pixi run -e data hf datasets info fideus-labs/ngff-zarr-test-data \
     --revision refs/pr/<N> --expand sha
   ```

   and put it in `TEST_DATA_REVISION` of the `download-test-data` task in
   _py/pyproject.toml_. Open the pull request here with a link to the dataset
   pull request, so that CI tests against the new data.

6. A maintainer reviews both pull requests and merges the dataset one. Then
   set `TEST_DATA_REVISION` to the new commit on the dataset's `main`, given
   by the same command without `--revision refs/pr/<N>`, before this pull
   request merges.

   Reviewers read the tree, and the tests read the archive. So before merging
   the dataset pull request, the maintainer repacks the archive from the tree
   in a git clone of the dataset. Packing is deterministic, so the clone must
   stay unchanged:

   ```shell
   git -C <clone> fetch origin refs/pr/<N>:pr/<N>
   git -C <clone> checkout pr/<N>
   pixi run -e data python test/_archive.py pack <clone>
   git -C <clone> status --short  # prints nothing when they match
   ```

## 🏭 Agentic development with fidfab

[fidfab] is a set of [Fabro] workflows that turn a goal into a planned,
verified and reviewed pull request, in a Docker sandbox on your own
workstation. This repository carries it as a git subtree at _fidfab/_, its four
workflows in _.fabro/workflows/_, and a sandbox image of its own in _docker/_.
fidfab's [README][fidfab README] and [workflows page][fidfab workflows]
describe the pipeline, the human gates and the pull request steward; this
section covers what differs here.

### Set up a workstation

1. Install Fabro, the LiteLLM proxy and the agent credentials as
   [fidfab's setup page][fidfab setup] describes, with the scripts of the
   subtree, from the repository root:

   ```shell
   fidfab/scripts/litellm-proxy.sh init PROJECT_ID
   fidfab/scripts/litellm-proxy.sh start
   fidfab/scripts/setup.sh
   ```

2. Build this repository's sandbox image and register its environment, then
   restart the server so that it loads the environment:

   ```shell
   docker/build.sh
   fabro server restart
   ```

### Run a workflow

```shell
fabro run small  --environment ngff-zarr --goal "Add a --threads flag to the CLI"
fabro run medium --environment ngff-zarr --goal-file task.md
fabro run large  --environment ngff-zarr --goal "Roadmap for streaming writes"
fabro run verify --environment ngff-zarr --goal "Verify the current branch"
```

`--environment ngff-zarr` is required on every run. Fabro ignores the
environment a workflow names for itself, and without the flag it runs in its
default image, where the first stage fails with
`fidfab-bootstrap: command not found`.

`small`, `medium` and `verify` write their plan to _docs/plans/\<slug\>/_ and
`large` writes its roadmap to _docs/roadmap/_. Both are committed with the
work. They are records, not pages of this site: _docs/conf.py_ excludes the two
directories.

A run pushes with a token that may not change files under
_.github/workflows/_. A task that needs a workflow file changed hands the
change over as a patch in its plan directory, for a person to apply.

### The sandbox image

`docker/build.sh` does three things:

1. It builds fidfab's image from the subtree, tagged `fidfab:ngff-zarr-base`.
   The tag is not `fidfab:latest`, which other repositories on the same
   workstation run in: the workflows under _.fabro/_ and the helpers inside the
   image are then of one fidfab commit.
2. It builds _docker/Dockerfile_ on top, tagged `fidfab:ngff-zarr`: Node 26 for
   the Pyodide tests, a clone of `main`, the pixi environments a run uses
   (`test` and `lint` in _py/_, `dev` in _mcp/_, the default one in _ts/_), the
   Playwright browsers of the TypeScript browser tests, and the npm and prek
   caches.
3. It adds the environment `ngff-zarr` to the Fabro server's settings, unless
   the server's catalog already has it. The server loads it when it next
   starts. The script leaves the restart to you, since a restart interrupts the
   runs in progress, of every repository the server works on: once `fabro ps`
   lists none, run `fabro server restart`.

`docker/build.sh --cpu` and `--nvidia` choose fidfab's two image targets;
without either the host's `nvidia-smi` decides. Build again after a
`git subtree pull` of fidfab, and whenever the lock files on `main` have moved
far enough that a run spends its first minutes installing.

`docker/smoke.sh` checks a built image: it runs in the image without a network,
with a volume at _/workspace_ as a sandbox has one, and fails unless a checkout
there finds its pixi environments, prek hooks, npm packages and browsers in the
image.

### Update fidfab

_.fabro/workflows/_ is generated, never edited by hand: `scripts/fabro/sync.sh`
copies fidfab's four workflows, lets fidfab's own script vendor the components
they import, and names this repository's environment and image in each
_workflow.toml_. A change to fidfab itself goes [upstream][fidfab] and comes
back with the pull:

```shell
git subtree pull --prefix fidfab https://github.com/fideus-labs/fidfab.git main --squash
scripts/fabro/sync.sh
docker/build.sh
```

The `Fabro workflows` job of CI runs the sync and fails when _.fabro/_ differs
from what it generates, then validates the four workflows with the Fabro
release fidfab pins in _fidfab/.github/fabro-version_.

`fabro validate`, `fabro graph` and `fabro preflight` are not read-only: on a
branch whose head `origin` does not have yet, each of them first pushes that
branch to `origin`, without saying so (Fabro 0.423). To validate by hand, do it
from a detached head, which they leave alone:

```shell
git switch --detach
for workflow in .fabro/workflows/*/workflow.toml; do fabro validate "$workflow"; done
git switch -
```

## ❓ Questions?

If you have questions, please open a [GitHub issue].

Thank you for contributing! 💖

[Code of Conduct]: https://github.com/fideus-labs/ngff-zarr/blob/main/CODE_OF_CONDUCT.md
[Conventional Commits]: https://www.conventionalcommits.org/
[Fabro]: https://fabro.sh
[fidfab]: https://github.com/fideus-labs/fidfab
[fidfab README]: https://github.com/fideus-labs/ngff-zarr/blob/main/fidfab/README.md
[fidfab setup]: https://github.com/fideus-labs/ngff-zarr/blob/main/fidfab/docs/setup.md
[fidfab workflows]: https://github.com/fideus-labs/ngff-zarr/blob/main/fidfab/docs/workflows.md
[GitHub flow]: https://docs.github.com/en/get-started/using-github/github-flow
[GitHub issue]: https://github.com/fideus-labs/ngff-zarr/issues
[`hf` CLI]: https://huggingface.co/docs/huggingface_hub/guides/cli
[Hugging Face account]: https://huggingface.co/join
[ngff-zarr-test-data]: https://huggingface.co/datasets/fideus-labs/ngff-zarr-test-data
[oztest]: https://github.com/German-BioImaging/oztest
[pixi]: https://pixi.sh
[prek]: https://prek.j178.dev/
